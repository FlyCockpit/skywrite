//! On-device face detection using OpenCV Zoo's YuNet (`face_detection_yunet_2023mar.onnx`, MIT)
//! executed in-process through pure-Rust `tract-onnx`.
//!
//! Weights are never embedded in the binary. They live in the shared cache under
//! `ondevice/yunet-2023mar/` and are verified against their pinned size and
//! SHA-256 before every load.
use crate::ondevice::{self, Spec, VerifiedBytes};
use anyhow::{Context, Result, bail, ensure};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::{Cursor, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tract_onnx::prelude::*;

/// Bump whenever the model, preprocessing or decoding changes in a way that
/// can alter detected boxes or scores. Included in every detector cache key.
pub const DETECTOR_VERSION: &str = "yunet-2023mar-v1";
pub const DEFAULT_SCORE_THRESHOLD: f32 = 0.6;
pub const DEFAULT_NMS_THRESHOLD: f32 = 0.3;
pub const MIN_SCORE_THRESHOLD: f32 = 0.05;
pub const MAX_SCORE_THRESHOLD: f32 = 0.99;
const INPUT_SIZE: usize = 640;
/// Cap upscaling for tiny images while still scaling typical 352x288 video up to 640x524.
const MAX_UPSCALE: f32 = 2.0;
const STRIDES: [usize; 3] = [8, 16, 32];
const MAX_IMAGE_BYTES: usize = 32 * 1024 * 1024;
const MAX_IMAGE_PIXELS: u64 = 32 * 1024 * 1024;
const MAX_CANDIDATES: usize = 5000;

/// How `describe frames --focus` uses the on-device face detector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum DetectorMode {
    /// Use the on-device detector when available (prompting on a TTY or
    /// downloading with --yes); fall back to vision-model estimates otherwise.
    #[default]
    Auto,
    /// Require the on-device detector; fail if unavailable or declined instead
    /// of falling back to model estimates.
    On,
    /// Disable the on-device detector; always use vision-model estimates.
    Off,
}

impl DetectorMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }
}

/// One detected face in normalized upright frame coordinates (`0..1`, top-left origin).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectedFace {
    #[serde(rename = "box")]
    pub bbox: [f64; 4],
    pub confidence: f64,
    pub source: String,
}

/// One detected face paired with its 5 YuNet facial landmarks in source image
/// pixel coordinates (`[right_eye, left_eye, nose_tip, right_mouth, left_mouth]`).
///
/// Intentionally does NOT implement `Serialize`, and its `Debug` implementation
/// redacts the landmark coordinates so face geometry is never emitted to logs
/// or JSON outputs.
#[derive(Clone, PartialEq)]
pub struct DetectedFaceWithLandmarks {
    pub face: DetectedFace,
    pub landmarks_px: [[f64; 2]; 5],
}

impl std::fmt::Debug for DetectedFaceWithLandmarks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DetectedFaceWithLandmarks")
            .field("face", &self.face)
            .field("landmarks_px", &"[redacted; 5]")
            .finish()
    }
}

/// Outcome of preparing the on-device face detector for a command.
pub enum PreparedDetector {
    Ready(FaceDetector),
    Unavailable {
        reason: &'static str,
        message: String,
    },
    Off,
}

/// Loaded, optimized YuNet model; immutable and `Send + Sync` so worker threads
/// share one instance across all frames of a command.
pub struct FaceDetector {
    model: Arc<TypedRunnableModel>,
    spec: &'static Spec,
    path: PathBuf,
}

impl FaceDetector {
    pub fn spec(&self) -> &'static Spec {
        self.spec
    }

    pub fn model_reference(&self) -> String {
        ondevice::reference(self.spec)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Verify the cached weights by size and SHA-256 and compile the runnable plan.
    pub fn load(cache_dir: Option<&Path>) -> Result<Self> {
        let spec = ondevice::face_detector_spec();
        match ondevice::try_read_verified_bytes(spec, cache_dir)? {
            VerifiedBytes::Missing => bail!(
                "on-device face detector {} is not downloaded ({}, {} license). Pre-fetch it once with `{}` or pass --yes on `describe frames --focus faces` when online; after that face detection works offline",
                ondevice::reference(spec),
                ondevice::format_size(spec.bytes),
                spec.license,
                prefetch_command()
            ),
            VerifiedBytes::Ready { path, bytes } => Self::from_onnx_bytes(&bytes, spec, path),
        }
    }

    /// Compile a runnable YuNet plan from already-verified ONNX bytes.
    pub fn from_onnx_bytes(bytes: &[u8], spec: &'static Spec, path: PathBuf) -> Result<Self> {
        let mut reader = Cursor::new(bytes);
        let model = tract_onnx::onnx()
            .model_for_read(&mut reader)
            .with_context(|| format!("parsing ONNX face detector {}", path.display()))?
            .with_input_fact(
                0,
                InferenceFact::dt_shape(
                    f32::datum_type(),
                    tvec!(1, 3, INPUT_SIZE as i64, INPUT_SIZE as i64),
                ),
            )
            .context("setting YuNet 1x3x640x640 input shape")?
            .into_optimized()
            .context("optimizing YuNet ONNX graph")?
            .into_runnable()
            .context("building runnable YuNet plan")?;
        ensure!(
            model.model().outputs.len() == 12,
            "expected 12 YuNet output tensors (cls/obj/bbox/kps across 3 strides), got {}",
            model.model().outputs.len()
        );
        Ok(Self { model, spec, path })
    }

    /// Detect faces in a JPEG or PNG image buffer.
    pub fn detect_image_bytes(
        &self,
        bytes: &[u8],
        score_threshold: f32,
        nms_threshold: f32,
    ) -> Result<Vec<DetectedFace>> {
        let (width, height, rgb) = decode_image_rgb(bytes)?;
        self.detect_rgb(width, height, &rgb, score_threshold, nms_threshold)
    }

    /// Detect faces and their 5 source-pixel landmarks in a JPEG or PNG image buffer.
    pub fn detect_image_bytes_with_landmarks(
        &self,
        bytes: &[u8],
        score_threshold: f32,
        nms_threshold: f32,
    ) -> Result<Vec<DetectedFaceWithLandmarks>> {
        let (width, height, rgb) = decode_image_rgb(bytes)?;
        self.detect_rgb_with_landmarks(width, height, &rgb, score_threshold, nms_threshold)
    }

    /// Detect faces in an interleaved 8-bit RGB image (`width * height * 3` bytes).
    ///
    /// Keeps box-only detection independent of keypoint tensors (`kps_*`) so
    /// malformed landmarks never alter or drop detected bounding boxes.
    pub fn detect_rgb(
        &self,
        width: usize,
        height: usize,
        rgb: &[u8],
        score_threshold: f32,
        nms_threshold: f32,
    ) -> Result<Vec<DetectedFace>> {
        let score_threshold = validate_threshold(score_threshold)?;
        let nms_threshold = validate_nms_threshold(nms_threshold)?;
        let expected_len = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .context("image dimensions overflow")?;
        ensure!(
            width > 0 && height > 0 && rgb.len() == expected_len,
            "RGB buffer length {} does not match {width}x{height}x3",
            rgb.len()
        );
        let (tensor, scaled_w, scaled_h) = preprocess_bgr_640(width, height, rgb)?;
        let outputs = self
            .model
            .run(tvec!(tensor.into()))
            .context("running on-device YuNet inference")?;
        ensure!(
            outputs.len() == 12,
            "YuNet returned {} output tensors instead of 12",
            outputs.len()
        );
        let mut views = Vec::with_capacity(9);
        for output in outputs.iter().take(9) {
            views.push(
                output
                    .to_plain_array_view::<f32>()
                    .context("reading YuNet f32 output tensor")?,
            );
        }
        let slice = |index: usize| -> Result<&[f32]> {
            views[index]
                .as_slice()
                .context("YuNet output tensor is not contiguous")
        };
        let cls = [slice(0)?, slice(1)?, slice(2)?];
        let obj = [slice(3)?, slice(4)?, slice(5)?];
        let bbox = [slice(6)?, slice(7)?, slice(8)?];
        decode_yunet_outputs(
            cls,
            obj,
            bbox,
            scaled_w,
            scaled_h,
            score_threshold,
            nms_threshold,
        )
    }

    /// Detect faces and their 5 source-pixel YuNet landmarks in an interleaved
    /// 8-bit RGB image (`width * height * 3` bytes).
    pub fn detect_rgb_with_landmarks(
        &self,
        width: usize,
        height: usize,
        rgb: &[u8],
        score_threshold: f32,
        nms_threshold: f32,
    ) -> Result<Vec<DetectedFaceWithLandmarks>> {
        let score_threshold = validate_threshold(score_threshold)?;
        let nms_threshold = validate_nms_threshold(nms_threshold)?;
        let expected_len = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .context("image dimensions overflow")?;
        ensure!(
            width > 0 && height > 0 && rgb.len() == expected_len,
            "RGB buffer length {} does not match {width}x{height}x3",
            rgb.len()
        );
        let (tensor, scaled_w, scaled_h) = preprocess_bgr_640(width, height, rgb)?;
        let outputs = self
            .model
            .run(tvec!(tensor.into()))
            .context("running on-device YuNet inference")?;
        ensure!(
            outputs.len() == 12,
            "YuNet returned {} output tensors instead of 12",
            outputs.len()
        );
        let mut views = Vec::with_capacity(12);
        for output in outputs.iter().take(12) {
            views.push(
                output
                    .to_plain_array_view::<f32>()
                    .context("reading YuNet f32 output tensor")?,
            );
        }
        let slice = |index: usize| -> Result<&[f32]> {
            views[index]
                .as_slice()
                .context("YuNet output tensor is not contiguous")
        };
        let cls = [slice(0)?, slice(1)?, slice(2)?];
        let obj = [slice(3)?, slice(4)?, slice(5)?];
        let bbox = [slice(6)?, slice(7)?, slice(8)?];
        let kps = [slice(9)?, slice(10)?, slice(11)?];
        decode_yunet_outputs_with_landmarks(
            cls,
            obj,
            bbox,
            kps,
            width,
            height,
            scaled_w,
            scaled_h,
            score_threshold,
            nms_threshold,
        )
    }
}

pub fn prefetch_command() -> String {
    format!(
        "skywrite models download {}",
        ondevice::reference(ondevice::face_detector_spec())
    )
}

pub fn validate_threshold(score: f32) -> Result<f32> {
    ensure!(
        score.is_finite() && (MIN_SCORE_THRESHOLD..=MAX_SCORE_THRESHOLD).contains(&score),
        "--face-threshold must be between {MIN_SCORE_THRESHOLD} and {MAX_SCORE_THRESHOLD}"
    );
    Ok(score)
}

pub fn validate_nms_threshold(nms: f32) -> Result<f32> {
    ensure!(
        nms.is_finite() && (0.05..=0.95).contains(&nms),
        "NMS threshold must be between 0.05 and 0.95"
    );
    Ok(nms)
}

/// Prepare the on-device face detector according to `mode` and download consent.
///
/// A present file whose size or SHA-256 fails verification ALWAYS returns an
/// error (never silently falls back on checksum mismatch). When the weights are
/// missing:
/// - `--yes` downloads and verifies them;
/// - an interactive TTY prompts on stderr/stdin (`[y/N]`);
/// - non-interactive without `--yes` does not block or access the network:
///   `Auto` returns `Unavailable` (model-estimate fallback), while `On` returns
///   an offline-friendly error naming the pre-fetch command.
pub fn prepare(
    mode: DetectorMode,
    yes: bool,
    cache_dir: Option<&Path>,
) -> Result<PreparedDetector> {
    prepare_with(mode, yes, cache_dir, prompt_tty, |spec, dir| {
        ondevice::download(spec, dir)
    })
}

/// Testable core of [`prepare`] with injectable prompt and downloader.
pub(crate) fn prepare_with(
    mode: DetectorMode,
    yes: bool,
    cache_dir: Option<&Path>,
    mut prompt: impl FnMut(&Spec, &Path) -> Result<Option<bool>>,
    mut downloader: impl FnMut(&Spec, Option<&Path>) -> Result<Value>,
) -> Result<PreparedDetector> {
    if mode == DetectorMode::Off {
        return Ok(PreparedDetector::Off);
    }
    let spec = ondevice::face_detector_spec();
    // Always verify an existing file first: a size/checksum mismatch or symlink
    // is refused immediately rather than silently falling back.
    match ondevice::try_read_verified_bytes(spec, cache_dir)? {
        VerifiedBytes::Ready { path, bytes } => {
            return Ok(PreparedDetector::Ready(FaceDetector::from_onnx_bytes(
                &bytes, spec, path,
            )?));
        }
        VerifiedBytes::Missing => {}
    }

    let path = ondevice::model_path(spec, cache_dir)?;
    let approved = if yes {
        true
    } else {
        match prompt(spec, &path)? {
            Some(true) => true,
            Some(false) => {
                let message = format!(
                    "on-device face detector download declined; pre-fetch anytime with `{}` or pass --yes",
                    prefetch_command()
                );
                if mode == DetectorMode::On {
                    bail!("{message}");
                }
                return Ok(PreparedDetector::Unavailable {
                    reason: "declined",
                    message,
                });
            }
            None => {
                let message = format!(
                    "on-device face detector {} ({}, {} license) is not downloaded and stdin is not interactive; pre-fetch once with `{}` or pass --yes when online (works offline once cached)",
                    ondevice::reference(spec),
                    ondevice::format_size(spec.bytes),
                    spec.license,
                    prefetch_command()
                );
                if mode == DetectorMode::On {
                    bail!("{message}");
                }
                return Ok(PreparedDetector::Unavailable {
                    reason: "not_downloaded",
                    message,
                });
            }
        }
    };

    if approved {
        if let Err(error) = downloader(spec, cache_dir) {
            let network_error = error
                .downcast_ref::<ondevice::NetworkDownloadError>()
                .is_some();
            // Only fall back in Auto mode for explicitly typed network/availability
            // errors; size/SHA-256/symlink/range refusals always fail loudly.
            if !network_error || mode == DetectorMode::On {
                return Err(error).with_context(|| {
                    format!(
                        "downloading on-device face detector {} (offline? pre-fetch on a connected machine with `{}`)",
                        ondevice::reference(spec),
                        prefetch_command()
                    )
                });
            }
            return Ok(PreparedDetector::Unavailable {
                reason: "download_failed",
                message: format!(
                    "could not download on-device face detector {} ({error:#}); pre-fetch when online with `{}`",
                    ondevice::reference(spec),
                    prefetch_command()
                ),
            });
        }
        return Ok(PreparedDetector::Ready(FaceDetector::load(cache_dir)?));
    }
    unreachable!("approved is always true here")
}

fn consent_prompt(spec: &Spec, path: &Path) -> String {
    format!(
        "Download on-device face detector {} ({}, {} license) from {} to {:?}? [y/N] ",
        ondevice::reference(spec),
        ondevice::format_size(spec.bytes),
        spec.license,
        spec.url,
        path
    )
}

/// Returns `Ok(None)` when stdin/stderr are not interactive terminals, or
/// `Ok(Some(true/false))` for the user's answer.
fn prompt_tty(spec: &Spec, path: &Path) -> Result<Option<bool>> {
    if !std::io::stdin().is_terminal() || !std::io::stderr().is_terminal() {
        return Ok(None);
    }
    let mut err = std::io::stderr().lock();
    write!(err, "{}", consent_prompt(spec, path))?;
    err.flush()?;
    drop(err);
    let mut line = String::new();
    let read = std::io::stdin().read_line(&mut line)?;
    if read == 0 {
        return Ok(Some(false));
    }
    let answer = line.trim().to_ascii_lowercase();
    Ok(Some(matches!(answer.as_str(), "y" | "yes")))
}

/// `skywrite doctor` capability summary (verifies cached 233 KB weights by
/// descriptor, size and SHA-256; never downloads).
pub fn doctor_report(cache_dir: Option<&Path>) -> Value {
    let spec = ondevice::face_detector_spec();
    let path = match ondevice::model_path(spec, cache_dir) {
        Ok(path) => path,
        Err(error) => {
            return json!({
                "model": ondevice::reference(spec),
                "detector_version": DETECTOR_VERSION,
                "engine": "tract-onnx",
                "available": false,
                "downloaded": false,
                "verified": false,
                "error": format!("{error:#}"),
                "prefetch": prefetch_command(),
            });
        }
    };
    let mut report = json!({
        "model": ondevice::reference(spec),
        "detector_version": DETECTOR_VERSION,
        "engine": "tract-onnx",
        "available": true,
        "downloaded": false,
        "verified": false,
        "path": path,
        "bytes": spec.bytes,
        "sha256": spec.sha256,
        "license": spec.license,
        "prefetch": prefetch_command(),
    });
    match ondevice::try_read_verified_bytes(spec, cache_dir) {
        Ok(VerifiedBytes::Ready { .. }) => {
            report["downloaded"] = json!(true);
            report["verified"] = json!(true);
        }
        Ok(VerifiedBytes::Missing) => {
            report["hint"] = json!(format!(
                "Not downloaded yet ({}, {} license). Pre-fetch with `{}` or pass --yes on `describe frames --focus faces`.",
                ondevice::format_size(spec.bytes),
                spec.license,
                prefetch_command()
            ));
        }
        Err(error) => {
            report["warning"] = json!(format!("{error:#}"));
        }
    }
    report
}

/// Target dimensions inside the 640x640 input tensor, preserving aspect ratio
/// and capping upscaling at `MAX_UPSCALE`.
pub fn scaled_dimensions(width: usize, height: usize) -> (usize, usize) {
    let max_dim = width.max(height).max(1) as f32;
    let scale = (INPUT_SIZE as f32 / max_dim).min(MAX_UPSCALE);
    let rw = ((width as f32 * scale).round() as usize).clamp(1, INPUT_SIZE);
    let rh = ((height as f32 * scale).round() as usize).clamp(1, INPUT_SIZE);
    (rw, rh)
}

/// Decode a bounded JPEG or PNG byte slice into 8-bit RGB `(width, height, pixels)`.
///
/// Dimensions and pixel budgets are checked against the actual decoder's own
/// parsed headers before allocating pixel buffers, so parser disagreements
/// between metadata sniffers and the decoder cannot bypass `MAX_IMAGE_PIXELS`.
pub fn decode_image_rgb(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>)> {
    ensure!(
        !bytes.is_empty() && bytes.len() <= MAX_IMAGE_BYTES,
        "image exceeds {MAX_IMAGE_BYTES}-byte limit or is empty"
    );
    let check_dims = |w: usize, h: usize| -> Result<()> {
        let pixels = (w as u64)
            .checked_mul(h as u64)
            .context("image dimensions overflow")?;
        ensure!(
            w > 0 && h > 0 && pixels <= MAX_IMAGE_PIXELS,
            "image dimensions {w}x{h} exceed {MAX_IMAGE_PIXELS}-pixel limit"
        );
        Ok(())
    };
    if bytes.starts_with(&[0xFF, 0xD8]) {
        let mut decoder = zune_jpeg::JpegDecoder::new(Cursor::new(bytes));
        decoder.decode_headers().context("decoding JPEG headers")?;
        let (w, h) = decoder.dimensions().context("reading JPEG dimensions")?;
        check_dims(w, h)?;
        let raw = decoder.decode().context("decoding JPEG frame")?;
        let info = decoder.info().context("reading decoded JPEG info")?;
        let (w, h) = (info.width as usize, info.height as usize);
        check_dims(w, h)?;
        let rgb = match raw.len() {
            n if n == w * h * 3 => raw,
            n if n == w * h => {
                // Grayscale JPEG -> expand to RGB.
                let mut out = Vec::with_capacity(w * h * 3);
                for g in raw {
                    out.extend_from_slice(&[g, g, g]);
                }
                out
            }
            n if n == w * h * 4 => {
                let mut out = Vec::with_capacity(w * h * 3);
                for px in raw.as_chunks::<4>().0 {
                    out.extend_from_slice(&px[..3]);
                }
                out
            }
            other => bail!("unexpected decoded JPEG buffer size {other} for {w}x{h}"),
        };
        Ok((w, h, rgb))
    } else if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        let mut decoder = png::Decoder::new(Cursor::new(bytes));
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder.read_info().context("reading PNG header")?;
        let header = reader.info();
        check_dims(header.width as usize, header.height as usize)?;
        let output_len = reader
            .output_buffer_size()
            .context("PNG buffer size overflow")?;
        ensure!(
            output_len as u64 <= MAX_IMAGE_PIXELS * 4,
            "PNG decoded buffer ({output_len} bytes) exceeds pixel budget"
        );
        let mut buf = vec![0u8; output_len];
        let info = reader.next_frame(&mut buf).context("decoding PNG frame")?;
        let raw = &buf[..info.buffer_size()];
        let (w, h) = (info.width as usize, info.height as usize);
        check_dims(w, h)?;
        let rgb = match info.color_type {
            png::ColorType::Rgb => raw.to_vec(),
            png::ColorType::Rgba => {
                let mut out = Vec::with_capacity(w * h * 3);
                for px in raw.as_chunks::<4>().0 {
                    out.extend_from_slice(&px[..3]);
                }
                out
            }
            png::ColorType::Grayscale => {
                let mut out = Vec::with_capacity(w * h * 3);
                for &g in raw {
                    out.extend_from_slice(&[g, g, g]);
                }
                out
            }
            png::ColorType::GrayscaleAlpha => {
                let mut out = Vec::with_capacity(w * h * 3);
                for px in raw.as_chunks::<2>().0 {
                    out.extend_from_slice(&[px[0], px[0], px[0]]);
                }
                out
            }
            other => bail!("unsupported PNG color type {other:?}"),
        };
        Ok((w, h, rgb))
    } else {
        bail!("face detector accepts JPEG or PNG images")
    }
}

fn resize_bilinear_rgb(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * 3];
    let scale_x = sw as f32 / dw as f32;
    let scale_y = sh as f32 / dh as f32;
    for dy in 0..dh {
        let sy = (dy as f32 + 0.5) * scale_y - 0.5;
        let y0 = sy.floor().clamp(0.0, (sh - 1) as f32) as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = (sy - y0 as f32).clamp(0.0, 1.0);
        for dx in 0..dw {
            let sx = (dx as f32 + 0.5) * scale_x - 0.5;
            let x0 = sx.floor().clamp(0.0, (sw - 1) as f32) as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = (sx - x0 as f32).clamp(0.0, 1.0);
            let dst = (dy * dw + dx) * 3;
            for c in 0..3 {
                let p00 = src[(y0 * sw + x0) * 3 + c] as f32;
                let p10 = src[(y0 * sw + x1) * 3 + c] as f32;
                let p01 = src[(y1 * sw + x0) * 3 + c] as f32;
                let p11 = src[(y1 * sw + x1) * 3 + c] as f32;
                let v =
                    (p00 * (1.0 - fx) + p10 * fx) * (1.0 - fy) + (p01 * (1.0 - fx) + p11 * fx) * fy;
                out[dst + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Resize preserving aspect ratio into a `1x3x640x640` BGR float32 tensor (0..255,
/// zero-padded on bottom and right).
fn preprocess_bgr_640(width: usize, height: usize, rgb: &[u8]) -> Result<(Tensor, usize, usize)> {
    let (rw, rh) = scaled_dimensions(width, height);
    let owned;
    let pixels: &[u8] = if rw == width && rh == height {
        rgb
    } else {
        owned = resize_bilinear_rgb(rgb, width, height, rw, rh);
        &owned
    };
    let plane = INPUT_SIZE * INPUT_SIZE;
    let mut buf = vec![0.0f32; 3 * plane];
    for y in 0..rh {
        let row_dst = y * INPUT_SIZE;
        let row_src = y * rw;
        for x in 0..rw {
            let p = (row_src + x) * 3;
            let idx = row_dst + x;
            // YuNet expects BGR in 0..255 float32 (no mean/std scaling).
            buf[idx] = pixels[p + 2] as f32;
            buf[plane + idx] = pixels[p + 1] as f32;
            buf[2 * plane + idx] = pixels[p] as f32;
        }
    }
    let tensor = Tensor::from_shape(&[1, 3, INPUT_SIZE, INPUT_SIZE], &buf)
        .context("building YuNet input tensor")?;
    Ok((tensor, rw, rh))
}

fn round6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}

/// Decode YuNet's 3-stride raw outputs (`cls`, `obj`, `bbox` for strides 8, 16, 32)
/// into normalized `0..1` `[x1, y1, x2, y2]` face boxes with NMS applied.
pub fn decode_yunet_outputs(
    cls: [&[f32]; 3],
    obj: [&[f32]; 3],
    bbox: [&[f32]; 3],
    scaled_w: usize,
    scaled_h: usize,
    score_threshold: f32,
    nms_threshold: f32,
) -> Result<Vec<DetectedFace>> {
    let dummy_kps = [
        vec![0.0f32; (INPUT_SIZE / STRIDES[0]) * (INPUT_SIZE / STRIDES[0]) * 10],
        vec![0.0f32; (INPUT_SIZE / STRIDES[1]) * (INPUT_SIZE / STRIDES[1]) * 10],
        vec![0.0f32; (INPUT_SIZE / STRIDES[2]) * (INPUT_SIZE / STRIDES[2]) * 10],
    ];
    Ok(decode_yunet_outputs_with_landmarks(
        cls,
        obj,
        bbox,
        [&dummy_kps[0], &dummy_kps[1], &dummy_kps[2]],
        scaled_w,
        scaled_h,
        scaled_w,
        scaled_h,
        score_threshold,
        nms_threshold,
    )?
    .into_iter()
    .map(|item| item.face)
    .collect())
}

/// Decode YuNet's 3-stride raw outputs (`cls`, `obj`, `bbox`, `kps` for strides
/// 8, 16, 32) into normalized `0..1` boxes and 5 source-pixel landmarks with
/// greedy NMS applied.
#[allow(clippy::too_many_arguments)]
pub fn decode_yunet_outputs_with_landmarks(
    cls: [&[f32]; 3],
    obj: [&[f32]; 3],
    bbox: [&[f32]; 3],
    kps: [&[f32]; 3],
    src_w: usize,
    src_h: usize,
    scaled_w: usize,
    scaled_h: usize,
    score_threshold: f32,
    nms_threshold: f32,
) -> Result<Vec<DetectedFaceWithLandmarks>> {
    let score_threshold = validate_threshold(score_threshold)?;
    let nms_threshold = validate_nms_threshold(nms_threshold)?;
    ensure!(
        src_w > 0 && src_h > 0,
        "source dimensions {src_w}x{src_h} must be positive"
    );
    ensure!(
        scaled_w > 0 && scaled_w <= INPUT_SIZE && scaled_h > 0 && scaled_h <= INPUT_SIZE,
        "scaled dimensions {scaled_w}x{scaled_h} must be within 1..={INPUT_SIZE}"
    );
    let inv_w = 1.0 / scaled_w as f64;
    let inv_h = 1.0 / scaled_h as f64;
    let scale_x = src_w as f64 * inv_w;
    let scale_y = src_h as f64 * inv_h;
    let mut candidates = Vec::new();
    for (si, &stride) in STRIDES.iter().enumerate() {
        let cols = INPUT_SIZE / stride;
        let rows = INPUT_SIZE / stride;
        let cells = rows * cols;
        ensure!(
            cls[si].len() == cells
                && obj[si].len() == cells
                && bbox[si].len() == cells * 4
                && kps[si].len() == cells * 10,
            "stride {stride} tensor lengths ({}, {}, {}, {}) do not match {cells} grid cells",
            cls[si].len(),
            obj[si].len(),
            bbox[si].len(),
            kps[si].len()
        );
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                let cls_score = cls[si][idx];
                let obj_score = obj[si][idx];
                if !cls_score.is_finite() || !obj_score.is_finite() {
                    continue;
                }
                let score = (cls_score.clamp(0.0, 1.0) * obj_score.clamp(0.0, 1.0)).sqrt();
                if score < score_threshold {
                    continue;
                }
                let dx = bbox[si][idx * 4];
                let dy = bbox[si][idx * 4 + 1];
                let dw = bbox[si][idx * 4 + 2];
                let dh = bbox[si][idx * 4 + 3];
                if !dx.is_finite() || !dy.is_finite() || !dw.is_finite() || !dh.is_finite() {
                    continue;
                }
                let mut landmarks_px = [[0.0f64; 2]; 5];
                let mut valid_kps = true;
                for (n, pt) in landmarks_px.iter_mut().enumerate() {
                    let kx = kps[si][idx * 10 + 2 * n];
                    let ky = kps[si][idx * 10 + 2 * n + 1];
                    if !kx.is_finite() || !ky.is_finite() {
                        valid_kps = false;
                        break;
                    }
                    pt[0] = ((kx as f64 + c as f64) * stride as f64) * scale_x;
                    pt[1] = ((ky as f64 + r as f64) * stride as f64) * scale_y;
                }
                if !valid_kps {
                    continue;
                }
                // Guard exp() against overflow on malformed outputs.
                let cx = (c as f64 + dx as f64) * stride as f64;
                let cy = (r as f64 + dy as f64) * stride as f64;
                let bw = (dw.clamp(-20.0, 20.0) as f64).exp() * stride as f64;
                let bh = (dh.clamp(-20.0, 20.0) as f64).exp() * stride as f64;
                let x1 = round6(((cx - bw * 0.5) * inv_w).clamp(0.0, 1.0));
                let y1 = round6(((cy - bh * 0.5) * inv_h).clamp(0.0, 1.0));
                let x2 = round6(((cx + bw * 0.5) * inv_w).clamp(0.0, 1.0));
                let y2 = round6(((cy + bh * 0.5) * inv_h).clamp(0.0, 1.0));
                if x1 < x2 && y1 < y2 {
                    candidates.push(DetectedFaceWithLandmarks {
                        face: DetectedFace {
                            bbox: [x1, y1, x2, y2],
                            confidence: round6(score as f64),
                            source: "detected".to_owned(),
                        },
                        landmarks_px,
                    });
                }
            }
        }
    }
    Ok(nms_with_landmarks(candidates, nms_threshold))
}

fn nms_with_landmarks(
    mut candidates: Vec<DetectedFaceWithLandmarks>,
    iou_threshold: f32,
) -> Vec<DetectedFaceWithLandmarks> {
    candidates.sort_by(|a, b| {
        b.face
            .confidence
            .total_cmp(&a.face.confidence)
            .then_with(|| a.face.bbox[0].total_cmp(&b.face.bbox[0]))
            .then_with(|| a.face.bbox[1].total_cmp(&b.face.bbox[1]))
            .then_with(|| a.face.bbox[2].total_cmp(&b.face.bbox[2]))
            .then_with(|| a.face.bbox[3].total_cmp(&b.face.bbox[3]))
    });
    candidates.truncate(MAX_CANDIDATES);
    let limit = iou_threshold as f64;
    let mut kept: Vec<DetectedFaceWithLandmarks> = Vec::new();
    for candidate in candidates {
        if !kept
            .iter()
            .any(|other| iou(&candidate.face.bbox, &other.face.bbox) > limit)
        {
            kept.push(candidate);
        }
    }
    kept
}

/// Intersection-over-Union of two `[x1, y1, x2, y2]` boxes.
pub fn iou(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

/// Greedy non-maximum suppression, sorted deterministically by descending
/// confidence (tie-breaking on x1, y1, x2, y2).
pub fn nms(mut candidates: Vec<DetectedFace>, iou_threshold: f32) -> Vec<DetectedFace> {
    candidates.sort_by(|a, b| {
        b.confidence
            .total_cmp(&a.confidence)
            .then_with(|| a.bbox[0].total_cmp(&b.bbox[0]))
            .then_with(|| a.bbox[1].total_cmp(&b.bbox[1]))
            .then_with(|| a.bbox[2].total_cmp(&b.bbox[2]))
            .then_with(|| a.bbox[3].total_cmp(&b.bbox[3]))
    });
    candidates.truncate(MAX_CANDIDATES);
    let limit = iou_threshold as f64;
    let mut kept: Vec<DetectedFace> = Vec::new();
    for candidate in candidates {
        if !kept
            .iter()
            .any(|other| iou(&candidate.bbox, &other.bbox) > limit)
        {
            kept.push(candidate);
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::time::Duration;

    #[test]
    fn scaled_dimensions_preserve_aspect_and_cap_upscale() {
        assert_eq!(scaled_dimensions(1920, 1080), (640, 360));
        assert_eq!(scaled_dimensions(1080, 1920), (360, 640));
        assert_eq!(scaled_dimensions(352, 288), (640, 524));
        // Small images are upscaled at most 2x.
        assert_eq!(scaled_dimensions(100, 80), (200, 160));
        assert_eq!(scaled_dimensions(640, 640), (640, 640));
    }

    #[test]
    fn decode_normalizes_clamps_and_filters_by_threshold() {
        let mut cls = [vec![0.0f32; 6400], vec![0.0f32; 1600], vec![0.0f32; 400]];
        let mut obj = [vec![0.0f32; 6400], vec![0.0f32; 1600], vec![0.0f32; 400]];
        let mut bbox = [
            vec![0.0f32; 6400 * 4],
            vec![0.0f32; 1600 * 4],
            vec![0.0f32; 400 * 4],
        ];
        // Stride 32 (20x20 grid): cell (c=5, r=4) -> center (160, 128), size (exp(1)*32 = 86.985)
        let idx = 4 * 20 + 5;
        cls[2][idx] = 0.81;
        obj[2][idx] = 1.0; // score = sqrt(0.81) = 0.9
        bbox[2][idx * 4] = 0.0;
        bbox[2][idx * 4 + 1] = 0.0;
        bbox[2][idx * 4 + 2] = 1.0;
        bbox[2][idx * 4 + 3] = 1.0;

        // Below-threshold cell at (c=1, r=1): score = sqrt(0.25 * 0.25) = 0.25 < 0.6
        let low = 20 + 1;
        cls[2][low] = 0.25;
        obj[2][low] = 0.25;

        // Edge cell (c=0, r=0) whose box overhangs negative x/y: must clamp to 0..1.
        cls[2][0] = 0.64;
        obj[2][0] = 1.0; // score = 0.8
        bbox[2][2] = 1.0;
        bbox[2][3] = 1.0;

        // NaN cell: must be skipped cleanly.
        cls[2][2] = f32::NAN;
        obj[2][2] = 1.0;

        let faces = decode_yunet_outputs(
            [&cls[0], &cls[1], &cls[2]],
            [&obj[0], &obj[1], &obj[2]],
            [&bbox[0], &bbox[1], &bbox[2]],
            640,
            480,
            0.6,
            0.3,
        )
        .unwrap();
        assert_eq!(faces.len(), 2, "{faces:?}");
        // Highest confidence first.
        assert_eq!(faces[0].source, "detected");
        assert!((faces[0].confidence - 0.9).abs() < 1e-5);
        assert!(faces[0].bbox[0] < faces[0].bbox[2] && faces[0].bbox[1] < faces[0].bbox[3]);
        for coord in faces[0].bbox.iter().chain(&faces[1].bbox) {
            assert!((0.0..=1.0).contains(coord), "out of 0..1: {coord}");
        }
        // Clamped edge box starts at (0.0, 0.0).
        assert_eq!(faces[1].bbox[0], 0.0);
        assert_eq!(faces[1].bbox[1], 0.0);
        assert!((faces[1].confidence - 0.8).abs() < 1e-5);

        // Raising threshold above 0.85 drops the second box.
        let strict = decode_yunet_outputs(
            [&cls[0], &cls[1], &cls[2]],
            [&obj[0], &obj[1], &obj[2]],
            [&bbox[0], &bbox[1], &bbox[2]],
            640,
            480,
            0.85,
            0.3,
        )
        .unwrap();
        assert_eq!(strict.len(), 1);
    }

    #[test]
    fn decode_with_landmarks_scales_five_points_to_source_pixels_and_skips_non_finite() {
        let mut cls = [vec![0.0f32; 6400], vec![0.0f32; 1600], vec![0.0f32; 400]];
        let mut obj = [vec![0.0f32; 6400], vec![0.0f32; 1600], vec![0.0f32; 400]];
        let mut bbox = [
            vec![0.0f32; 6400 * 4],
            vec![0.0f32; 1600 * 4],
            vec![0.0f32; 400 * 4],
        ];
        let mut kps = [
            vec![0.0f32; 6400 * 10],
            vec![0.0f32; 1600 * 10],
            vec![0.0f32; 400 * 10],
        ];
        // Stride 32 cell (c=5, r=4): source 1280x960 scaled 2x down to 640x480.
        let idx = 4 * 20 + 5;
        cls[2][idx] = 0.81;
        obj[2][idx] = 1.0;
        bbox[2][idx * 4 + 2] = 1.0;
        bbox[2][idx * 4 + 3] = 1.0;
        for n in 0..5 {
            kps[2][idx * 10 + 2 * n] = 0.25 * n as f32;
            kps[2][idx * 10 + 2 * n + 1] = 0.5 * n as f32;
        }
        // Second cell with NaN landmark must be skipped.
        let bad_idx = 2 * 20 + 2;
        cls[2][bad_idx] = 0.9;
        obj[2][bad_idx] = 1.0;
        bbox[2][bad_idx * 4 + 2] = 1.0;
        bbox[2][bad_idx * 4 + 3] = 1.0;
        kps[2][bad_idx * 10] = f32::NAN;

        let faces = decode_yunet_outputs_with_landmarks(
            [&cls[0], &cls[1], &cls[2]],
            [&obj[0], &obj[1], &obj[2]],
            [&bbox[0], &bbox[1], &bbox[2]],
            [&kps[0], &kps[1], &kps[2]],
            1280,
            960,
            640,
            480,
            0.6,
            0.3,
        )
        .unwrap();
        assert_eq!(faces.len(), 1);
        for (n, pt) in faces[0].landmarks_px.iter().enumerate() {
            let expected_x = ((0.25 * n as f64 + 5.0) * 32.0) * 2.0;
            let expected_y = ((0.5 * n as f64 + 4.0) * 32.0) * 2.0;
            assert!((pt[0] - expected_x).abs() < 1e-6);
            assert!((pt[1] - expected_y).abs() < 1e-6);
        }
        // Landmarks must be redacted in Debug output.
        let dbg = format!("{:?}", faces[0]);
        assert!(dbg.contains("redacted"), "{dbg}");
        assert!(!dbg.contains("320.0"), "{dbg}");

        // Box-only detection remains independent of NaN keypoints and keeps both boxes.
        let box_only = decode_yunet_outputs(
            [&cls[0], &cls[1], &cls[2]],
            [&obj[0], &obj[1], &obj[2]],
            [&bbox[0], &bbox[1], &bbox[2]],
            640,
            480,
            0.6,
            0.3,
        )
        .unwrap();
        assert_eq!(box_only.len(), 2);
    }

    #[test]
    fn nms_suppresses_overlaps_and_preserves_separate_faces() {
        let face = |bbox: [f64; 4], confidence: f64| DetectedFace {
            bbox,
            confidence,
            source: "detected".into(),
        };
        let kept = nms(
            vec![
                face([0.10, 0.10, 0.30, 0.30], 0.70),
                face([0.11, 0.11, 0.31, 0.31], 0.95), // high IoU with first -> wins
                face([0.60, 0.20, 0.80, 0.45], 0.80), // disjoint -> kept
            ],
            0.3,
        );
        assert_eq!(kept.len(), 2, "{kept:?}");
        assert_eq!(kept[0].confidence, 0.95);
        assert_eq!(kept[1].confidence, 0.80);
    }

    #[test]
    fn prepare_handles_off_fallback_decline_and_checksum_refusal() {
        let cache = tempfile::tempdir().unwrap();
        let spec = ondevice::face_detector_spec();

        // Off mode: never prompts or downloads.
        let off = prepare_with(
            DetectorMode::Off,
            false,
            Some(cache.path()),
            |_, _| panic!("off mode must not prompt"),
            |_, _| panic!("off mode must not download"),
        )
        .unwrap();
        assert!(matches!(off, PreparedDetector::Off));

        // Auto + non-interactive + no --yes: falls back cleanly with prefetch hint.
        let auto_missing = prepare_with(
            DetectorMode::Auto,
            false,
            Some(cache.path()),
            |_, _| Ok(None),
            |_, _| panic!("must not download without consent"),
        )
        .unwrap();
        match auto_missing {
            PreparedDetector::Unavailable { reason, message } => {
                assert_eq!(reason, "not_downloaded");
                assert!(message.contains("skywrite models download ondevice:yunet-2023mar"));
                assert!(message.contains("offline"));
            }
            _ => panic!("expected Unavailable fallback"),
        }

        // Auto + prompt declined: falls back cleanly.
        let declined = prepare_with(
            DetectorMode::Auto,
            false,
            Some(cache.path()),
            |_, _| Ok(Some(false)),
            |_, _| panic!("must not download when declined"),
        )
        .unwrap();
        assert!(matches!(
            declined,
            PreparedDetector::Unavailable {
                reason: "declined",
                ..
            }
        ));

        // On + non-interactive + no --yes: fails with offline-friendly prefetch instructions.
        let err = prepare_with(
            DetectorMode::On,
            false,
            Some(cache.path()),
            |_, _| Ok(None),
            |_, _| panic!("must not download without consent"),
        )
        .err()
        .unwrap();
        let text = format!("{err:#}");
        assert!(text.contains("skywrite models download ondevice:yunet-2023mar"));
        assert!(text.contains("--yes"));
        assert!(text.contains("offline"));

        // Auto + --yes + offline/network failure (typed NetworkDownloadError): falls back cleanly.
        let offline_auto = prepare_with(
            DetectorMode::Auto,
            true,
            Some(cache.path()),
            |_, _| panic!("--yes must not prompt"),
            |_, _| {
                Err(anyhow::Error::new(ondevice::NetworkDownloadError(
                    "model download request failed: connection refused".into(),
                )))
            },
        )
        .unwrap();
        assert!(matches!(
            offline_auto,
            PreparedDetector::Unavailable {
                reason: "download_failed",
                ..
            }
        ));

        // Auto + --yes + wrong Content-Length from server: MUST refuse (no fallback).
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let short_url = format!("http://{}/short.onnx", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
            }
            let body = b"short";
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream.write_all(header.as_bytes()).unwrap();
            stream.write_all(body).unwrap();
        });
        let err = prepare_with(
            DetectorMode::Auto,
            true,
            Some(cache.path()),
            |_, _| Ok(None),
            |s, dir| ondevice::download_from_url(s, &short_url, dir),
        )
        .err()
        .unwrap();
        server.join().unwrap();
        assert!(format!("{err:#}").contains("pinned"), "{err:#}");

        // Auto + --yes + checksum mismatch from server: MUST refuse (never silently fall back).
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/yunet.onnx", listener.local_addr().unwrap());
        let expected_len = spec.bytes as usize;
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
            }
            let body = vec![0x42u8; expected_len];
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream.write_all(header.as_bytes()).unwrap();
            stream.write_all(&body).unwrap();
        });
        let err = prepare_with(
            DetectorMode::Auto,
            true,
            Some(cache.path()),
            |_, _| Ok(None),
            |s, dir| ondevice::download_from_url(s, &url, dir),
        )
        .err()
        .unwrap();
        server.join().unwrap();
        assert!(format!("{err:#}").contains("not the pinned"), "{err:#}");

        // Tampered cached file on disk: MUST refuse in Auto mode too (no silent fallback).
        let path = ondevice::model_path(spec, Some(cache.path())).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, vec![0x99u8; spec.bytes as usize]).unwrap();
        let err = prepare_with(
            DetectorMode::Auto,
            false,
            Some(cache.path()),
            |_, _| Ok(None),
            |_, _| panic!("must not download over tampered file"),
        )
        .err()
        .unwrap();
        assert!(format!("{err:#}").contains("SHA-256"), "{err:#}");
    }

    #[test]
    fn decode_image_rgb_supports_jpeg_and_png_fixtures() {
        let closeup =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/faces/ami_closeup_face.jpg");
        let bytes = std::fs::read(&closeup).unwrap();
        let (w, h, rgb) = decode_image_rgb(&bytes).unwrap();
        assert_eq!((w, h), (352, 288));
        assert_eq!(rgb.len(), 352 * 288 * 3);

        // Encode a tiny 4x4 PNG in memory and decode it.
        let mut png_bytes = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut png_bytes, 4, 4);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().unwrap();
            writer.write_image_data(&[128u8; 4 * 4 * 3]).unwrap();
        }
        let (pw, ph, prgb) = decode_image_rgb(&png_bytes).unwrap();
        assert_eq!((pw, ph), (4, 4));
        assert_eq!(prgb.len(), 4 * 4 * 3);

        assert!(decode_image_rgb(b"not an image").is_err());
    }

    #[test]
    fn decode_yunet_outputs_rejects_invalid_thresholds() {
        let cls = [vec![0.0f32; 6400], vec![0.0f32; 1600], vec![0.0f32; 400]];
        let obj = [vec![0.0f32; 6400], vec![0.0f32; 1600], vec![0.0f32; 400]];
        let bbox = [
            vec![0.0f32; 6400 * 4],
            vec![0.0f32; 1600 * 4],
            vec![0.0f32; 400 * 4],
        ];
        for bad_score in [f32::NAN, f32::INFINITY, -0.1, 0.0, 1.0] {
            assert!(
                decode_yunet_outputs(
                    [&cls[0], &cls[1], &cls[2]],
                    [&obj[0], &obj[1], &obj[2]],
                    [&bbox[0], &bbox[1], &bbox[2]],
                    640,
                    480,
                    bad_score,
                    0.3,
                )
                .is_err(),
                "expected error for score={bad_score}"
            );
        }
        for bad_nms in [f32::NAN, f32::NEG_INFINITY, 0.0, 0.99] {
            assert!(
                decode_yunet_outputs(
                    [&cls[0], &cls[1], &cls[2]],
                    [&obj[0], &obj[1], &obj[2]],
                    [&bbox[0], &bbox[1], &bbox[2]],
                    640,
                    480,
                    0.6,
                    bad_nms,
                )
                .is_err(),
                "expected error for nms={bad_nms}"
            );
        }
    }

    #[test]
    fn decode_image_rgb_enforces_pixel_limit_via_decoder_headers() {
        // Minimal JPEG stream with an APP0 payload carrying a fake 16x16 SOF0
        // followed by a real SOF0 declaring 10000x10000 (> MAX_IMAGE_PIXELS).
        let mut jpeg = vec![0xFF, 0xD8];
        // APP0 segment containing a decoy SOF0 marker for 16x16.
        let decoy = [
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x10, 0x00, 0x10, 0x01, 0x01, 0x11, 0x00,
        ];
        let app_len = (decoy.len() + 2) as u16;
        jpeg.extend_from_slice(&[0xFF, 0xE0]);
        jpeg.extend_from_slice(&app_len.to_be_bytes());
        jpeg.extend_from_slice(&decoy);
        // Real SOF0: 10000x10000 (100M pixels > 32M budget), 1 component,
        // followed by a Start of Scan header so decode_headers() finishes and
        // returns dimensions (10000, 10000) to our pixel-budget check.
        let dim = 10_000u16.to_be_bytes();
        jpeg.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x0B, 0x08, dim[0], dim[1], dim[0], dim[1], 0x01, 0x01, 0x11, 0x00,
        ]);
        jpeg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);
        jpeg.extend_from_slice(&[0xFF, 0xD9]);
        let error = decode_image_rgb(&jpeg).unwrap_err();
        assert!(
            format!("{error:#}").contains("pixel limit"),
            "expected pixel limit refusal, got: {error:#}"
        );
    }

    #[test]
    fn doctor_report_verifies_cached_weights_and_flags_tamper_or_symlinks() {
        let cache = tempfile::tempdir().unwrap();
        let missing = doctor_report(Some(cache.path()));
        assert_eq!(missing["model"], "ondevice:yunet-2023mar");
        assert_eq!(missing["available"], true);
        assert_eq!(missing["downloaded"], false);
        assert_eq!(missing["verified"], false);
        assert!(
            missing["hint"]
                .as_str()
                .unwrap()
                .contains("models download")
        );

        let spec = ondevice::face_detector_spec();
        let path = ondevice::model_path(spec, Some(cache.path())).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        // Wrong size -> downloaded false + warning.
        std::fs::write(&path, b"too short").unwrap();
        let short = doctor_report(Some(cache.path()));
        assert_eq!(short["downloaded"], false);
        assert_eq!(short["verified"], false);
        assert!(short["warning"].as_str().unwrap().contains("pinned size"));

        // Exact-sized garbage -> must NOT report downloaded: true; flags SHA-256 mismatch.
        std::fs::write(&path, vec![0u8; spec.bytes as usize]).unwrap();
        let tampered = doctor_report(Some(cache.path()));
        assert_eq!(tampered["downloaded"], false);
        assert_eq!(tampered["verified"], false);
        assert!(tampered["warning"].as_str().unwrap().contains("SHA-256"));

        // Symlinked model directory -> refused with warning.
        let outside = tempfile::tempdir().unwrap();
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(outside.path(), path.parent().unwrap()).unwrap();
        let linked = doctor_report(Some(cache.path()));
        assert_eq!(linked["downloaded"], false);
        assert_eq!(linked["verified"], false);
        assert!(linked["warning"].as_str().unwrap().contains("symlink"));
    }

    #[test]
    fn consent_prompt_names_model_size_license_pinned_url_and_path() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        let spec = ondevice::face_detector_spec();
        let path = Path::new("/tmp/cache/ondevice/yunet-2023mar/face_detection_yunet_2023mar.onnx");
        let prompt = consent_prompt(spec, path);
        assert!(prompt.contains("ondevice:yunet-2023mar"), "{prompt}");
        assert!(prompt.contains("233 KB"), "{prompt}");
        assert!(prompt.contains("MIT license"), "{prompt}");
        assert!(prompt.contains(spec.url), "{prompt}");
        assert!(
            prompt.contains("https://huggingface.co/opencv/face_detection_yunet/resolve/"),
            "{prompt}"
        );
        assert!(prompt.contains(&format!("{path:?}")), "{prompt}");
        assert!(prompt.ends_with("? [y/N] "), "{prompt}");

        // Control characters in a user-supplied cache path must be escaped so they
        // cannot spoof or erase the model URL in the terminal prompt.
        let tricky = Path::new("/tmp/bad\r\n\x1b[2K/face.onnx");
        let tricky_prompt = consent_prompt(spec, tricky);
        assert!(
            !tricky_prompt.chars().any(|c| c.is_control()),
            "prompt contained raw control char: {tricky_prompt:?}"
        );
        assert!(tricky_prompt.contains(spec.url), "{tricky_prompt}");

        // Non-UTF-8 Unix paths must be represented losslessly without U+FFFD.
        let non_utf8 = Path::new(OsStr::from_bytes(b"/tmp/cache-\xff/face.onnx"));
        let non_utf8_prompt = consent_prompt(spec, non_utf8);
        assert!(
            !non_utf8_prompt.contains('\u{FFFD}'),
            "prompt lost non-UTF-8 bytes: {non_utf8_prompt:?}"
        );
        assert!(
            non_utf8_prompt.contains("\\xFF") || non_utf8_prompt.contains("\\xff"),
            "expected hex escape for non-UTF-8 byte: {non_utf8_prompt:?}"
        );
    }

    /// Real YuNet inference on the CC BY 4.0 AMI Meeting Corpus fixture images.
    /// Runs whenever SKYWRITE_TEST_FACE_DETECTOR_CACHE points at a cache holding
    /// the downloaded weights (skipped in offline-only test runs).
    #[test]
    fn real_yunet_detects_known_faces_on_cc_fixtures() {
        let Some(cache) = std::env::var_os("SKYWRITE_TEST_FACE_DETECTOR_CACHE") else {
            eprintln!(
                "skipping real YuNet fixture test: SKYWRITE_TEST_FACE_DETECTOR_CACHE is not set"
            );
            return;
        };
        let detector = FaceDetector::load(Some(Path::new(&cache))).unwrap();

        let closeup_bytes = std::fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/faces/ami_closeup_face.jpg"),
        )
        .unwrap();
        let faces = detector
            .detect_image_bytes(
                &closeup_bytes,
                DEFAULT_SCORE_THRESHOLD,
                DEFAULT_NMS_THRESHOLD,
            )
            .unwrap();
        assert_eq!(faces.len(), 1, "expected 1 closeup face: {faces:?}");
        let face = &faces[0];
        assert_eq!(face.source, "detected");
        assert!(face.confidence > 0.85, "{face:?}");
        // Known face in ami_closeup_face.jpg sits in the lower-right quadrant.
        assert!(
            face.bbox[0] > 0.50
                && face.bbox[1] > 0.45
                && face.bbox[2] < 0.85
                && face.bbox[3] < 0.92,
            "unexpected closeup box: {face:?}"
        );

        let corner_bytes = std::fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/faces/ami_corner_faces.jpg"),
        )
        .unwrap();
        let corner_faces = detector
            .detect_image_bytes(&corner_bytes, 0.5, DEFAULT_NMS_THRESHOLD)
            .unwrap();
        assert!(
            !corner_faces.is_empty(),
            "expected at least 1 detected face in AMI corner fixture"
        );
        for f in &corner_faces {
            assert_eq!(f.source, "detected");
            assert!(f.bbox[0] < f.bbox[2] && f.bbox[1] < f.bbox[3]);
        }

        // Solid blank frame yields zero faces.
        let blank = vec![128u8; 320 * 240 * 3];
        let none = detector
            .detect_rgb(
                320,
                240,
                &blank,
                DEFAULT_SCORE_THRESHOLD,
                DEFAULT_NMS_THRESHOLD,
            )
            .unwrap();
        assert!(none.is_empty(), "blank frame detected faces: {none:?}");
    }
}
