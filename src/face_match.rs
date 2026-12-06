//! On-device face matching using OpenCV Zoo's SFace (`face_recognition_sface_2021dec.onnx`,
//! Apache-2.0) executed in-process through pure-Rust `tract-onnx`, paired with YuNet's
//! 5 facial landmarks (`src/face_detect.rs`).
//!
//! Privacy (biometric face geometry; e.g. Illinois BIPA):
//! - All inference runs strictly on-device in this process; no frames, landmarks,
//!   or embeddings leave the device and no telemetry is sent.
//! - Raw 128-D embeddings are represented by [`FaceEmbedding`], which intentionally
//!   does not implement `Serialize` and redacts its values in `Debug`, so raw
//!   embeddings can never be emitted to stdout or JSON reports.
//! - By default, landmarks and embeddings live strictly in memory for the single
//!   invocation and are never written to disk. Persistent caching under
//!   `<cache>/face-embeddings/` happens only when a caller explicitly invokes
//!   the opt-in embedding cache API, and can be removed at any time with
//!   [`clear_embedding_cache`].
use crate::face_detect::{
    self, DEFAULT_NMS_THRESHOLD, DETECTOR_VERSION, DetectedFace, DetectedFaceWithLandmarks,
};
use crate::ondevice::{self, Spec, VerifiedBytes};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::{Cursor, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tract_onnx::prelude::*;

/// Bump whenever the model, alignment, or embedding normalization changes in a
/// way that alters embeddings or cosine scores. Included in opt-in cache keys.
pub const MATCHER_VERSION: &str = "sface-2021dec-v1";
/// Published OpenCV Zoo SFace default cosine similarity threshold (LFW 0.9940
/// accuracy; equivalent to L2-normalized Euclidean distance 1.128).
/// Citation: OpenCV Zoo `face_recognition_sface` (`sface.py`, `demo.cpp`) and
/// Zhong et al., IEEE TIP 2021 (arXiv:2205.12010).
pub const DEFAULT_SIMILARITY_THRESHOLD: f32 = 0.363;
pub const MIN_SIMILARITY_THRESHOLD: f32 = 0.0;
pub const MAX_SIMILARITY_THRESHOLD: f32 = 1.0;
pub const ALIGNED_SIZE: usize = 112;
pub const EMBEDDING_DIM: usize = 128;
pub const EMBEDDING_CACHE_DIR: &str = "face-embeddings";
const EMBEDDING_CACHE_KEY_VERSION: &str = "face-embed-v1";
const MAX_EMBEDDING_CACHE_ENTRY_BYTES: u64 = 1024 * 1024;
/// Upper bound on total faces clustered in one invocation (O(N^2) pairwise matrix).
pub const MAX_MATCH_FACES: usize = 2000;
const MAX_CLUSTER_PAIRS: usize = 1024;
const MAX_SOURCE_PAIRS: usize = 1024;
const MAX_CLEAR_ENTRIES: usize = 200_000;
const CLEAR_BATCH_SIZE: usize = 4096;

/// Standard 112x112 ArcFace / OpenCV `cv::FaceRecognizerSF::alignCrop` target
/// coordinates for `[right_eye, left_eye, nose_tip, right_mouth, left_mouth]`.
pub const REFERENCE_LANDMARKS: [[f64; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

/// L2-normalized 128-D face embedding held in memory.
///
/// Intentionally does NOT implement `Serialize` so raw embeddings can never be
/// written into command JSON outputs.
#[derive(Clone, PartialEq)]
pub struct FaceEmbedding([f32; EMBEDDING_DIM]);

impl fmt::Debug for FaceEmbedding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FaceEmbedding([redacted; {EMBEDDING_DIM}])")
    }
}

impl FaceEmbedding {
    /// Validate and L2-normalize a raw 128-D SFace output vector.
    pub fn from_raw(raw: &[f32]) -> Result<Self> {
        ensure!(
            raw.len() == EMBEDDING_DIM,
            "expected {EMBEDDING_DIM}-D face embedding, got {}",
            raw.len()
        );
        let mut norm_sq = 0.0f64;
        for &v in raw {
            ensure!(v.is_finite(), "face embedding contains non-finite value");
            let d = f64::from(v);
            norm_sq += d * d;
        }
        let norm = norm_sq.sqrt();
        ensure!(
            norm.is_finite() && norm > 1e-12,
            "face embedding has near-zero norm ({norm})"
        );
        let mut out = [0.0f32; EMBEDDING_DIM];
        for (dst, &src) in out.iter_mut().zip(raw) {
            *dst = (f64::from(src) / norm) as f32;
        }
        Ok(Self(out))
    }

    /// L2 norm of the stored embedding (1.0 within f32 precision).
    pub fn l2_norm(&self) -> f64 {
        self.0
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt()
    }

    /// Cosine similarity between two unit-L2-normalized embeddings, clamped to `[-1.0, 1.0]`.
    pub fn cosine_similarity(&self, other: &Self) -> f64 {
        let dot: f64 = self
            .0
            .iter()
            .zip(&other.0)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        dot.clamp(-1.0, 1.0)
    }

    /// Access raw values exclusively for the explicit opt-in disk cache.
    fn raw_for_opt_in_cache(&self) -> &[f32; EMBEDDING_DIM] {
        &self.0
    }
}

/// Loaded, optimized SFace ONNX model; immutable and `Send + Sync` so worker
/// threads share one instance across all faces of a command.
pub struct FaceMatcher {
    model: Arc<TypedRunnableModel>,
    spec: &'static Spec,
    path: PathBuf,
}

impl FaceMatcher {
    pub fn spec(&self) -> &'static Spec {
        self.spec
    }

    pub fn model_reference(&self) -> String {
        ondevice::reference(self.spec)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Verify cached SFace weights by descriptor, size and SHA-256 and compile
    /// the runnable `tract-onnx` plan.
    pub fn load(cache_dir: Option<&Path>) -> Result<Self> {
        let spec = ondevice::face_matcher_spec();
        match ondevice::try_read_verified_bytes(spec, cache_dir)? {
            VerifiedBytes::Missing => bail!(
                "on-device face matcher {} is not downloaded ({}, {} license). Pre-fetch it once with `{}` when online; after that face matching works offline",
                ondevice::reference(spec),
                ondevice::format_size(spec.bytes),
                spec.license,
                prefetch_command()
            ),
            VerifiedBytes::Ready { path, bytes } => Self::from_onnx_bytes(&bytes, spec, path),
        }
    }

    /// Compile a runnable SFace plan from already-verified ONNX bytes.
    pub fn from_onnx_bytes(bytes: &[u8], spec: &'static Spec, path: PathBuf) -> Result<Self> {
        let mut reader = Cursor::new(bytes);
        let model = tract_onnx::onnx()
            .model_for_read(&mut reader)
            .with_context(|| format!("parsing ONNX face matcher {}", path.display()))?
            .with_input_fact(
                0,
                InferenceFact::dt_shape(
                    f32::datum_type(),
                    tvec!(1, 3, ALIGNED_SIZE as i64, ALIGNED_SIZE as i64),
                ),
            )
            .context("setting SFace 1x3x112x112 input shape")?
            .into_optimized()
            .context("optimizing SFace ONNX graph")?
            .into_runnable()
            .context("building runnable SFace plan")?;
        ensure!(
            model.model().outputs.len() == 1,
            "expected 1 SFace output tensor, got {}",
            model.model().outputs.len()
        );
        Ok(Self { model, spec, path })
    }

    /// Compute a unit-L2-normalized 128-D embedding from an aligned 112x112
    /// interleaved 8-bit RGB crop (`112 * 112 * 3` bytes).
    ///
    /// Matches OpenCV `cv::FaceRecognizerSF::feature`: NCHW RGB float32 in
    /// `0..255` (`blobFromImage(..., scalefactor=1, swapRB=true)`); the ONNX
    /// graph performs internal `(x - 127.5) * 0.0078125` scaling.
    pub fn embed_aligned_112(&self, rgb_112: &[u8]) -> Result<FaceEmbedding> {
        let buf = build_sface_rgb_input(rgb_112)?;
        let tensor = Tensor::from_shape(&[1, 3, ALIGNED_SIZE, ALIGNED_SIZE], &buf)
            .context("building SFace input tensor")?;
        let outputs = self
            .model
            .run(tvec!(tensor.into()))
            .context("running on-device SFace inference")?;
        ensure!(
            outputs.len() == 1,
            "SFace returned {} output tensors instead of 1",
            outputs.len()
        );
        let view = outputs[0]
            .to_plain_array_view::<f32>()
            .context("reading SFace f32 embedding tensor")?;
        let slice = view
            .as_slice()
            .context("SFace output tensor is not contiguous")?;
        FaceEmbedding::from_raw(slice)
    }

    /// Align one detected face using its 5 YuNet source-pixel landmarks and
    /// return its unit-L2-normalized 128-D embedding.
    pub fn embed_face(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
        landmarks_px: &[[f64; 2]; 5],
    ) -> Result<FaceEmbedding> {
        let aligned = align_face_112(rgb, width, height, landmarks_px)?;
        self.embed_aligned_112(&aligned)
    }

    /// Align and embed every detected face in an RGB image.
    pub fn embed_detected_faces(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
        faces: &[DetectedFaceWithLandmarks],
    ) -> Result<Vec<FaceEmbedding>> {
        faces
            .iter()
            .map(|f| self.embed_face(rgb, width, height, &f.landmarks_px))
            .collect()
    }
}

pub fn prefetch_command() -> String {
    format!(
        "skywrite models download {}",
        ondevice::reference(ondevice::face_matcher_spec())
    )
}

/// Convert an aligned 112x112 interleaved 8-bit RGB crop into SFace's NCHW
/// `[1, 3, 112, 112]` RGB `f32` (`0..255`) tensor payload.
pub fn build_sface_rgb_input(rgb_112: &[u8]) -> Result<Vec<f32>> {
    let plane = ALIGNED_SIZE * ALIGNED_SIZE;
    ensure!(
        rgb_112.len() == plane * 3,
        "aligned face RGB buffer length {} does not match {ALIGNED_SIZE}x{ALIGNED_SIZE}x3",
        rgb_112.len()
    );
    let mut buf = vec![0.0f32; 3 * plane];
    for i in 0..plane {
        let p = i * 3;
        buf[i] = rgb_112[p] as f32;
        buf[plane + i] = rgb_112[p + 1] as f32;
        buf[2 * plane + i] = rgb_112[p + 2] as f32;
    }
    Ok(buf)
}

pub fn validate_threshold(score: f32) -> Result<f32> {
    ensure!(
        score.is_finite() && (MIN_SIMILARITY_THRESHOLD..=MAX_SIMILARITY_THRESHOLD).contains(&score),
        "--match-threshold must be between {MIN_SIMILARITY_THRESHOLD} and {MAX_SIMILARITY_THRESHOLD}"
    );
    Ok(score)
}

/// Shortest decimal representation of an `f32` threshold that round-trips
/// cleanly without binary-widening noise (e.g. `0.363f32` -> `0.363`).
pub fn json_threshold(t: f32) -> f64 {
    t.to_string()
        .parse::<f64>()
        .unwrap_or_else(|_| f64::from(t))
}

fn round6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}

// ------------------------------------------------------------------ alignment

/// Analytic 2x2 SVD: `A = U * diag(s0, s1) * Vt`, with `s0 >= s1 >= 0` and
/// orthogonal `U`, `Vt`.
fn svd_2x2(a: [[f64; 2]; 2]) -> ([[f64; 2]; 2], [f64; 2], [[f64; 2]; 2]) {
    let e = (a[0][0] + a[1][1]) * 0.5;
    let f = (a[0][0] - a[1][1]) * 0.5;
    let g = (a[1][0] + a[0][1]) * 0.5;
    let h = (a[1][0] - a[0][1]) * 0.5;
    let q = (e * e + h * h).sqrt();
    let r = (f * f + g * g).sqrt();
    let s0 = q + r;
    let s1 = (q - r).abs();
    let a1 = g.atan2(f);
    let a2 = h.atan2(e);
    let theta = (a2 - a1) * 0.5;
    let phi = (a2 + a1) * 0.5;
    let u = [[phi.cos(), -phi.sin()], [phi.sin(), phi.cos()]];
    let mut vt = [[theta.cos(), -theta.sin()], [theta.sin(), theta.cos()]];
    if q < r {
        vt[1][0] = -vt[1][0];
        vt[1][1] = -vt[1][1];
    }
    (u, [s0, s1], vt)
}

/// Estimate the 2D similarity transform (`scale * R * p + t`, 2x3 matrix)
/// mapping 5 `src` landmarks onto 5 `dst` reference landmarks via the Umeyama
/// method, matching OpenCV `cv::FaceRecognizerSF::getSimilarityTransformMatrix`.
pub fn similarity_transform(src: &[[f64; 2]; 5], dst: &[[f64; 2]; 5]) -> Result<[[f64; 3]; 2]> {
    for pt in src.iter().chain(dst) {
        ensure!(
            pt[0].is_finite() && pt[1].is_finite(),
            "facial landmarks must be finite coordinates"
        );
    }
    let mut src_mean = [0.0; 2];
    let mut dst_mean = [0.0; 2];
    for i in 0..5 {
        src_mean[0] += src[i][0];
        src_mean[1] += src[i][1];
        dst_mean[0] += dst[i][0];
        dst_mean[1] += dst[i][1];
    }
    src_mean[0] /= 5.0;
    src_mean[1] /= 5.0;
    dst_mean[0] /= 5.0;
    dst_mean[1] /= 5.0;

    let mut cov = [[0.0; 2]; 2];
    let mut src_var = 0.0;
    for i in 0..5 {
        let sx = src[i][0] - src_mean[0];
        let sy = src[i][1] - src_mean[1];
        let dx = dst[i][0] - dst_mean[0];
        let dy = dst[i][1] - dst_mean[1];
        cov[0][0] += dx * sx;
        cov[0][1] += dx * sy;
        cov[1][0] += dy * sx;
        cov[1][1] += dy * sy;
        src_var += sx * sx + sy * sy;
    }
    cov[0][0] /= 5.0;
    cov[0][1] /= 5.0;
    cov[1][0] /= 5.0;
    cov[1][1] /= 5.0;
    src_var /= 5.0;

    ensure!(
        src_var.is_finite() && src_var > 1e-6,
        "degenerate facial landmarks (variance too small for alignment)"
    );

    let (u, s, vt) = svd_2x2(cov);
    let det_cov = cov[0][0] * cov[1][1] - cov[0][1] * cov[1][0];
    let det_u = u[0][0] * u[1][1] - u[0][1] * u[1][0];
    let det_vt = vt[0][0] * vt[1][1] - vt[0][1] * vt[1][0];
    let mut d = [1.0, 1.0];
    if det_cov < 0.0 || (det_cov == 0.0 && det_u * det_vt < 0.0) {
        d[1] = -1.0;
    }
    let rot = [
        [
            u[0][0] * d[0] * vt[0][0] + u[0][1] * d[1] * vt[1][0],
            u[0][0] * d[0] * vt[0][1] + u[0][1] * d[1] * vt[1][1],
        ],
        [
            u[1][0] * d[0] * vt[0][0] + u[1][1] * d[1] * vt[1][0],
            u[1][0] * d[0] * vt[0][1] + u[1][1] * d[1] * vt[1][1],
        ],
    ];
    let scale = (s[0] * d[0] + s[1] * d[1]) / src_var;
    ensure!(
        scale.is_finite() && scale > 1e-6,
        "degenerate facial landmarks (non-positive alignment scale)"
    );
    let m00 = scale * rot[0][0];
    let m01 = scale * rot[0][1];
    let m10 = scale * rot[1][0];
    let m11 = scale * rot[1][1];
    let tx = dst_mean[0] - (m00 * src_mean[0] + m01 * src_mean[1]);
    let ty = dst_mean[1] - (m10 * src_mean[0] + m11 * src_mean[1]);
    Ok([[m00, m01, tx], [m10, m11, ty]])
}

fn invert_affine(m: &[[f64; 3]; 2]) -> Result<[[f64; 3]; 2]> {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    ensure!(
        det.is_finite() && det.abs() > 1e-12,
        "alignment transform is singular"
    );
    let inv00 = m[1][1] / det;
    let inv01 = -m[0][1] / det;
    let inv10 = -m[1][0] / det;
    let inv11 = m[0][0] / det;
    let inv02 = -(inv00 * m[0][2] + inv01 * m[1][2]);
    let inv12 = -(inv10 * m[0][2] + inv11 * m[1][2]);
    Ok([[inv00, inv01, inv02], [inv10, inv11, inv12]])
}

/// Warp an interleaved 8-bit RGB image into a 112x112 aligned RGB face crop
/// using bilinear interpolation and constant zero padding outside the source.
pub fn align_face_112(
    rgb: &[u8],
    width: usize,
    height: usize,
    landmarks_px: &[[f64; 2]; 5],
) -> Result<Vec<u8>> {
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .context("image dimensions overflow")?;
    ensure!(
        width > 0 && height > 0 && rgb.len() == expected,
        "RGB buffer length {} does not match {width}x{height}x3",
        rgb.len()
    );
    let mat = similarity_transform(landmarks_px, &REFERENCE_LANDMARKS)?;
    let inv = invert_affine(&mat)?;
    let mut out = vec![0u8; ALIGNED_SIZE * ALIGNED_SIZE * 3];
    let w_i = width as isize;
    let h_i = height as isize;
    let sample = |x: isize, y: isize, c: usize| -> f64 {
        if x < 0 || y < 0 || x >= w_i || y >= h_i {
            0.0
        } else {
            rgb[(y as usize * width + x as usize) * 3 + c] as f64
        }
    };
    for dy in 0..ALIGNED_SIZE {
        let dy_f = dy as f64;
        for dx in 0..ALIGNED_SIZE {
            let dx_f = dx as f64;
            let sx = inv[0][0] * dx_f + inv[0][1] * dy_f + inv[0][2];
            let sy = inv[1][0] * dx_f + inv[1][1] * dy_f + inv[1][2];
            let x0 = sx.floor() as isize;
            let y0 = sy.floor() as isize;
            let fx = sx - x0 as f64;
            let fy = sy - y0 as f64;
            let dst_idx = (dy * ALIGNED_SIZE + dx) * 3;
            for c in 0..3 {
                let top = sample(x0, y0, c) * (1.0 - fx) + sample(x0 + 1, y0, c) * fx;
                let bot = sample(x0, y0 + 1, c) * (1.0 - fx) + sample(x0 + 1, y0 + 1, c) * fx;
                let val = top * (1.0 - fy) + bot * fy;
                out[dst_idx + c] = val.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------- consent

/// Prepare the on-device face matcher with explicit download consent.
///
/// Unlike face detection (which has an optional vision-model fallback), face
/// matching is strictly on-device and opt-in: missing weights declined or
/// requested non-interactively without `--yes`, download failures, and
/// tampered/corrupt files always return an actionable error.
pub fn prepare(yes: bool, cache_dir: Option<&Path>) -> Result<FaceMatcher> {
    prepare_with(yes, cache_dir, prompt_tty, |spec, dir| {
        ondevice::download(spec, dir)
    })
}

/// Testable core of [`prepare`] with injectable prompt and downloader.
pub(crate) fn prepare_with(
    yes: bool,
    cache_dir: Option<&Path>,
    mut prompt: impl FnMut(&Spec, &Path) -> Result<Option<bool>>,
    mut downloader: impl FnMut(&Spec, Option<&Path>) -> Result<Value>,
) -> Result<FaceMatcher> {
    let spec = ondevice::face_matcher_spec();
    // Always verify any existing file first: size/SHA-256 mismatch or symlink
    // fails immediately.
    match ondevice::try_read_verified_bytes(spec, cache_dir)? {
        VerifiedBytes::Ready { path, bytes } => {
            return FaceMatcher::from_onnx_bytes(&bytes, spec, path);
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
                bail!(
                    "on-device face matcher download declined; pre-fetch anytime with `{}` or pass --yes",
                    prefetch_command()
                );
            }
            None => {
                bail!(
                    "on-device face matcher {} ({}, {} license) is not downloaded and stdin is not interactive; pre-fetch once with `{}` or pass --yes when online (works offline once cached)",
                    ondevice::reference(spec),
                    ondevice::format_size(spec.bytes),
                    spec.license,
                    prefetch_command()
                );
            }
        }
    };
    if approved {
        downloader(spec, cache_dir).with_context(|| {
            format!(
                "downloading on-device face matcher {} (offline? pre-fetch on a connected machine with `{}`)",
                ondevice::reference(spec),
                prefetch_command()
            )
        })?;
        return FaceMatcher::load(cache_dir);
    }
    unreachable!("approved is always true here")
}

pub(crate) fn consent_prompt(spec: &Spec, path: &Path) -> String {
    format!(
        "Download on-device face matcher {} ({}, {} license) from {} to {:?}? [y/N] ",
        ondevice::reference(spec),
        ondevice::format_size(spec.bytes),
        spec.license,
        spec.url,
        path
    )
}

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

/// `skywrite doctor` capability summary (verifies cached 39 MB weights by
/// descriptor, size and SHA-256; never downloads).
pub fn doctor_report(cache_dir: Option<&Path>) -> Value {
    let spec = ondevice::face_matcher_spec();
    let path = match ondevice::model_path(spec, cache_dir) {
        Ok(path) => path,
        Err(error) => {
            return json!({
                "model": ondevice::reference(spec),
                "matcher_version": MATCHER_VERSION,
                "engine": "tract-onnx",
                "available": false,
                "downloaded": false,
                "verified": false,
                "metric": "cosine",
                "default_threshold": json_threshold(DEFAULT_SIMILARITY_THRESHOLD),
                "error": format!("{error:#}"),
                "prefetch": prefetch_command(),
            });
        }
    };
    let mut report = json!({
        "model": ondevice::reference(spec),
        "matcher_version": MATCHER_VERSION,
        "engine": "tract-onnx",
        "available": true,
        "downloaded": false,
        "verified": false,
        "path": path,
        "bytes": spec.bytes,
        "sha256": spec.sha256,
        "license": spec.license,
        "metric": "cosine",
        "default_threshold": json_threshold(DEFAULT_SIMILARITY_THRESHOLD),
        "prefetch": prefetch_command(),
    });
    match ondevice::try_read_verified_bytes(spec, cache_dir) {
        Ok(VerifiedBytes::Ready { .. }) => {
            report["downloaded"] = json!(true);
            report["verified"] = json!(true);
        }
        Ok(VerifiedBytes::Missing) => {
            report["hint"] = json!(format!(
                "Not downloaded yet ({}, {} license; opt-in only). Pre-fetch with `{}`.",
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

// ---------------------------------------------------------------- clustering

/// One detected face submitted to in-memory cross-asset clustering.
pub struct MatchFaceInput {
    pub source_index: usize,
    pub source: String,
    pub frame_index: usize,
    pub source_time: f64,
    pub face_index: usize,
    pub bbox: [f64; 4],
    pub confidence: f64,
    pub embedding: FaceEmbedding,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FaceAssignment {
    pub person: String,
    /// Mean cosine similarity to other faces in this person's cluster, or
    /// `null` when this face is the only appearance of the person.
    pub person_similarity: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PersonAppearance {
    pub source_index: usize,
    pub source: String,
    pub frame_index: usize,
    pub source_time: f64,
    pub face_index: usize,
    #[serde(rename = "box")]
    pub bbox: [f64; 4],
    pub confidence: f64,
    pub person_similarity: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PersonCluster {
    pub person: String,
    pub face_count: usize,
    pub sources: Vec<String>,
    pub source_indices: Vec<usize>,
    pub mean_similarity: Option<f64>,
    pub min_similarity: Option<f64>,
    pub max_similarity: Option<f64>,
    pub appearances: Vec<PersonAppearance>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ClusterPairSimilarity {
    pub person_a: String,
    pub person_b: String,
    pub mean_similarity: f64,
    pub max_similarity: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SourcePairSimilarity {
    pub source_index_a: usize,
    pub source_index_b: usize,
    pub source_a: String,
    pub source_b: String,
    pub same_person: bool,
    pub shared_people: Vec<String>,
    pub max_similarity: Option<f64>,
    pub matched_face_pairs: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ClusteringResult {
    pub metric: &'static str,
    pub threshold: f64,
    pub method: &'static str,
    pub face_count: usize,
    pub person_count: usize,
    pub assignments: Vec<FaceAssignment>,
    pub people: Vec<PersonCluster>,
    pub cluster_pairs: Vec<ClusterPairSimilarity>,
    pub cluster_pairs_truncated: bool,
    pub source_pairs: Vec<SourcePairSimilarity>,
    pub source_pairs_truncated: bool,
}

/// Group detected faces into per-run person clusters (`p1`, `p2`, …) using
/// average-linkage (UPGMA) agglomerative clustering on pairwise cosine
/// similarities with threshold `threshold`.
///
/// - Prevents single-linkage chaining across unrelated faces.
/// - For two faces, matches iff `cosine_similarity >= threshold`.
/// - Produces permutation-invariant partitions whenever pairwise similarities
///   are distinct; labels `p1`, `p2`, … are assigned deterministically in order
///   of each cluster's earliest appearance `(source_index, frame_index, face_index)`.
/// - Never includes raw embeddings in the returned structure.
pub fn cluster_faces(
    faces: &[MatchFaceInput],
    sources: &[String],
    threshold: f32,
) -> Result<ClusteringResult> {
    let threshold = validate_threshold(threshold)?;
    ensure!(
        faces.len() <= MAX_MATCH_FACES,
        "face matching supports at most {MAX_MATCH_FACES} detected faces per run (got {}); sample less often or split inputs",
        faces.len()
    );
    for (idx, face) in faces.iter().enumerate() {
        ensure!(
            face.source_index < sources.len(),
            "face {idx} has out-of-range source_index {} (sources length {})",
            face.source_index,
            sources.len()
        );
        ensure!(
            face.source == sources[face.source_index],
            "face {idx} source {:?} does not match sources[{}] ({:?})",
            face.source,
            face.source_index,
            sources[face.source_index]
        );
    }
    let n = faces.len();
    let threshold_f64 = f64::from(threshold);
    // Symmetric pairwise cosine similarity matrix.
    let mut sim = vec![0.0f64; n * n];
    for i in 0..n {
        sim[i * n + i] = 1.0;
        for j in (i + 1)..n {
            let s = faces[i].embedding.cosine_similarity(&faces[j].embedding);
            sim[i * n + j] = s;
            sim[j * n + i] = s;
        }
    }

    // UPGMA agglomerative clustering.
    let mut clusters: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    while clusters.len() > 1 {
        let mut best: Option<(f64, usize, usize)> = None;
        for a in 0..clusters.len() {
            for b in (a + 1)..clusters.len() {
                let mut sum = 0.0;
                for &i in &clusters[a] {
                    for &j in &clusters[b] {
                        sum += sim[i * n + j];
                    }
                }
                let mean = sum / (clusters[a].len() * clusters[b].len()) as f64;
                if mean < threshold_f64 {
                    continue;
                }
                let replace = match best {
                    None => true,
                    Some((best_mean, _, _)) => mean > best_mean,
                };
                if replace {
                    best = Some((mean, a, b));
                }
            }
        }
        let Some((_, a, b)) = best else {
            break;
        };
        let mut right = clusters.remove(b);
        clusters[a].append(&mut right);
    }

    // Sort members within each cluster and sort clusters by first appearance.
    let order_key = |idx: usize| {
        let f = &faces[idx];
        (f.source_index, f.frame_index, f.face_index)
    };
    for cluster in &mut clusters {
        cluster.sort_by_key(|&idx| order_key(idx));
    }
    clusters.sort_by_key(|c| order_key(c[0]));

    let mut assignments = vec![
        FaceAssignment {
            person: String::new(),
            person_similarity: None,
        };
        n
    ];
    let mut cluster_of_face = vec![0usize; n];
    let mut people = Vec::with_capacity(clusters.len());
    for (ci, members) in clusters.iter().enumerate() {
        let label = format!("p{}", ci + 1);
        let (mean_sim, min_sim, max_sim) = if members.len() >= 2 {
            let mut sum = 0.0;
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            let mut pairs = 0usize;
            for a in 0..members.len() {
                for b in (a + 1)..members.len() {
                    let s = sim[members[a] * n + members[b]];
                    sum += s;
                    min_v = min_v.min(s);
                    max_v = max_v.max(s);
                    pairs += 1;
                }
            }
            (
                Some(round6(sum / pairs as f64)),
                Some(round6(min_v)),
                Some(round6(max_v)),
            )
        } else {
            (None, None, None)
        };
        let mut source_map: BTreeMap<usize, String> = BTreeMap::new();
        let mut appearances = Vec::with_capacity(members.len());
        for &idx in members {
            cluster_of_face[idx] = ci;
            let face_sim = if members.len() >= 2 {
                let sum: f64 = members
                    .iter()
                    .filter(|&&other| other != idx)
                    .map(|&other| sim[idx * n + other])
                    .sum();
                Some(round6(sum / (members.len() - 1) as f64))
            } else {
                None
            };
            assignments[idx] = FaceAssignment {
                person: label.clone(),
                person_similarity: face_sim,
            };
            let f = &faces[idx];
            source_map
                .entry(f.source_index)
                .or_insert_with(|| f.source.clone());
            appearances.push(PersonAppearance {
                source_index: f.source_index,
                source: f.source.clone(),
                frame_index: f.frame_index,
                source_time: f.source_time,
                face_index: f.face_index,
                bbox: f.bbox,
                confidence: f.confidence,
                person_similarity: face_sim,
            });
        }
        people.push(PersonCluster {
            person: label,
            face_count: members.len(),
            sources: source_map.values().cloned().collect(),
            source_indices: source_map.keys().copied().collect(),
            mean_similarity: mean_sim,
            min_similarity: min_sim,
            max_similarity: max_sim,
            appearances,
        });
    }

    // Inter-cluster pairwise similarity scores (bounded).
    let mut cluster_pairs = Vec::new();
    let mut cluster_pairs_truncated = false;
    'outer_clusters: for a in 0..clusters.len() {
        for b in (a + 1)..clusters.len() {
            if cluster_pairs.len() >= MAX_CLUSTER_PAIRS {
                cluster_pairs_truncated = true;
                break 'outer_clusters;
            }
            let mut sum = 0.0;
            let mut max_v = f64::NEG_INFINITY;
            for &i in &clusters[a] {
                for &j in &clusters[b] {
                    let s = sim[i * n + j];
                    sum += s;
                    max_v = max_v.max(s);
                }
            }
            let mean_v = sum / (clusters[a].len() * clusters[b].len()) as f64;
            cluster_pairs.push(ClusterPairSimilarity {
                person_a: people[a].person.clone(),
                person_b: people[b].person.clone(),
                mean_similarity: round6(mean_v),
                max_similarity: round6(max_v),
            });
        }
    }

    // Cross-source pairwise summaries (bounded).
    let mut faces_by_source: Vec<Vec<usize>> = vec![Vec::new(); sources.len()];
    for (idx, f) in faces.iter().enumerate() {
        if let Some(slot) = faces_by_source.get_mut(f.source_index) {
            slot.push(idx);
        }
    }
    let mut source_pairs = Vec::new();
    let mut source_pairs_truncated = false;
    'outer_sources: for sa in 0..sources.len() {
        for sb in (sa + 1)..sources.len() {
            if source_pairs.len() >= MAX_SOURCE_PAIRS {
                source_pairs_truncated = true;
                break 'outer_sources;
            }
            let fa = &faces_by_source[sa];
            let fb = &faces_by_source[sb];
            let mut shared_indices: BTreeSet<usize> = BTreeSet::new();
            let mut max_sim: Option<f64> = None;
            let mut matched_face_pairs = 0usize;
            for &i in fa {
                for &j in fb {
                    let s = sim[i * n + j];
                    max_sim = Some(max_sim.map_or(s, |prev| prev.max(s)));
                    if cluster_of_face[i] == cluster_of_face[j] {
                        shared_indices.insert(cluster_of_face[i]);
                        matched_face_pairs += 1;
                    }
                }
            }
            let shared_people: Vec<String> = shared_indices
                .into_iter()
                .map(|ci| people[ci].person.clone())
                .collect();
            source_pairs.push(SourcePairSimilarity {
                source_index_a: sa,
                source_index_b: sb,
                source_a: sources[sa].clone(),
                source_b: sources[sb].clone(),
                same_person: !shared_people.is_empty(),
                shared_people,
                max_similarity: max_sim.map(round6),
                matched_face_pairs,
            });
        }
    }

    Ok(ClusteringResult {
        metric: "cosine",
        threshold: json_threshold(threshold),
        method: "average_linkage_upgma",
        face_count: n,
        person_count: people.len(),
        assignments,
        people,
        cluster_pairs,
        cluster_pairs_truncated,
        source_pairs,
        source_pairs_truncated,
    })
}

// ------------------------------------------------------ opt-in embedding cache

/// Private on-disk representation for opt-in cached face embeddings. Never
/// returned to callers or emitted to stdout.
#[derive(Serialize, Deserialize)]
struct CachedFaceEmbeddingEntry {
    version: u32,
    detector_version: String,
    matcher_version: String,
    source_sha256: String,
    time: f64,
    faces: Vec<CachedFaceRecord>,
}

#[derive(Serialize, Deserialize)]
struct CachedFaceRecord {
    #[serde(rename = "box")]
    bbox: [f64; 4],
    confidence: f64,
    embedding: Vec<f32>,
}

/// Deterministic cache key for opt-in face embeddings of one frame.
pub fn embedding_cache_key(
    source_sha256: &str,
    time: f64,
    frame_tag: &str,
    score_threshold: f32,
) -> String {
    let mut thresholds = [0u8; 8];
    thresholds[..4].copy_from_slice(&score_threshold.to_bits().to_le_bytes());
    thresholds[4..].copy_from_slice(&DEFAULT_NMS_THRESHOLD.to_bits().to_le_bytes());
    crate::digest::cache_key(&[
        EMBEDDING_CACHE_KEY_VERSION.as_bytes(),
        DETECTOR_VERSION.as_bytes(),
        ondevice::face_detector_spec().sha256.as_bytes(),
        MATCHER_VERSION.as_bytes(),
        ondevice::face_matcher_spec().sha256.as_bytes(),
        &thresholds,
        source_sha256.as_bytes(),
        format!("{time:.6}").as_bytes(),
        frame_tag.as_bytes(),
    ])
}

pub fn embedding_cache_dir(cache_dir: Option<&Path>) -> Result<PathBuf> {
    Ok(crate::cache::cache_root(cache_dir)?.join(EMBEDDING_CACHE_DIR))
}

/// Cache keys must be exact 64-character lowercase hexadecimal SHA-256 digests
/// so they can never contain path separators, `..`, or NUL bytes.
fn valid_cache_key(key: &str) -> bool {
    key.len() == 64
        && key
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[cfg(target_os = "linux")]
unsafe fn reset_errno() {
    // SAFETY: `__errno_location` returns the calling thread's errno slot.
    unsafe { *libc::__errno_location() = 0 };
}

#[cfg(target_os = "macos")]
unsafe fn reset_errno() {
    // SAFETY: `__error` returns the calling thread's errno slot.
    unsafe { *libc::__error() = 0 };
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
unsafe fn reset_errno() {}

/// Open `<cache>` and `<cache>/face-embeddings` as verified, non-symlink
/// directory descriptors owned by the current user (`0700` when created).
/// Returns `Ok(None)` when `create` is false and either directory is absent.
fn open_embedding_cache_dirs(
    cache_dir: Option<&Path>,
    create: bool,
) -> Result<Option<(std::os::fd::OwnedFd, std::os::fd::OwnedFd, PathBuf)>> {
    use std::ffi::CString;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::ffi::OsStrExt;

    let root_path = crate::cache::cache_root(cache_dir)?;
    let target_path = root_path.join(EMBEDDING_CACHE_DIR);
    if create {
        crate::cache::private_dir(&root_path)?;
    }

    let c_root = CString::new(root_path.as_os_str().as_bytes())
        .context("cache root path contains NUL byte")?;
    // SAFETY: valid NUL-terminated path; owned descriptor wrapped below.
    let root_fd = unsafe {
        libc::openat(
            libc::AT_FDCWD,
            c_root.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if root_fd < 0 {
        let err = std::io::Error::last_os_error();
        if !create && err.kind() == std::io::ErrorKind::NotFound {
            return Ok(None);
        }
        if err.raw_os_error() == Some(libc::ELOOP) || err.raw_os_error() == Some(libc::ENOTDIR) {
            bail!(
                "cache root {} is a symlink or not a directory; refusing access",
                root_path.display()
            );
        }
        return Err(err).with_context(|| format!("opening cache root {}", root_path.display()));
    }
    // SAFETY: fresh descriptor from openat.
    let root_fd = unsafe { OwnedFd::from_raw_fd(root_fd) };

    let c_sub = CString::new(EMBEDDING_CACHE_DIR).expect("static dir name has no NUL");
    if create {
        // SAFETY: valid parent directory descriptor and static NUL-terminated name.
        if unsafe { libc::mkdirat(root_fd.as_raw_fd(), c_sub.as_ptr(), 0o700) } != 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() != std::io::ErrorKind::AlreadyExists {
                return Err(err).with_context(|| {
                    format!("creating face embedding cache {}", target_path.display())
                });
            }
        }
    }
    // SAFETY: valid parent directory descriptor and static NUL-terminated name.
    let sub_fd = unsafe {
        libc::openat(
            root_fd.as_raw_fd(),
            c_sub.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if sub_fd < 0 {
        let err = std::io::Error::last_os_error();
        if !create && err.kind() == std::io::ErrorKind::NotFound {
            return Ok(None);
        }
        if err.raw_os_error() == Some(libc::ELOOP) || err.raw_os_error() == Some(libc::ENOTDIR) {
            bail!(
                "{} is a symlink or not a directory; remove it by hand",
                target_path.display()
            );
        }
        return Err(err)
            .with_context(|| format!("opening face embedding cache {}", target_path.display()));
    }
    // SAFETY: fresh descriptor from openat.
    let sub_fd = unsafe { OwnedFd::from_raw_fd(sub_fd) };

    // Verify ownership and private permissions on the opened directory descriptor
    // for every path (create, read, and clear) so a foreign-owned or
    // group/world-accessible directory can never forge cache hits or hijack clears.
    // SAFETY: zeroed stat struct filled by fstat on owned sub_fd.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: valid owned descriptor and buffer.
    if unsafe { libc::fstat(sub_fd.as_raw_fd(), &mut st) } != 0 {
        return Err(std::io::Error::last_os_error())
            .context("checking face embedding cache directory permissions");
    }
    // SAFETY: getuid has no preconditions.
    if st.st_uid != unsafe { libc::getuid() } {
        bail!(
            "face embedding cache {} must be owned by the current user",
            target_path.display()
        );
    }
    if (st.st_mode & 0o077) != 0 {
        if create {
            // SAFETY: valid owned descriptor.
            if unsafe { libc::fchmod(sub_fd.as_raw_fd(), 0o700) } != 0 {
                return Err(std::io::Error::last_os_error())
                    .context("tightening face embedding cache permissions to 0700");
            }
        } else {
            bail!(
                "face embedding cache {} has permissive mode {:04o} (expected 0700); fix permissions or remove it by hand",
                target_path.display(),
                st.st_mode & 0o777
            );
        }
    }

    Ok(Some((root_fd, sub_fd, target_path)))
}

/// Read opt-in cached `(DetectedFace, FaceEmbedding)` records for one frame
/// through a verified directory descriptor (`O_NOFOLLOW`). Returns `None` on
/// invalid key, miss, symlink, hard link, oversize, version mismatch, or invalid data.
pub fn read_cached_embeddings(
    cache_dir: Option<&Path>,
    key: &str,
    source_sha256: &str,
) -> Option<Vec<(DetectedFace, FaceEmbedding)>> {
    use std::ffi::CString;
    use std::io::Read;
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::fs::MetadataExt;

    if !valid_cache_key(key) {
        return None;
    }
    let (_, sub_fd, _) = open_embedding_cache_dirs(cache_dir, false).ok()??;
    let file_name = CString::new(format!("{key}.json")).ok()?;
    // SAFETY: valid verified directory descriptor and validated filename.
    let fd = unsafe {
        libc::openat(
            sub_fd.as_raw_fd(),
            file_name.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        return None;
    }
    // SAFETY: fresh descriptor owned by this File.
    let file = unsafe { std::fs::File::from_raw_fd(fd) };
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.nlink() != 1 || meta.len() > MAX_EMBEDDING_CACHE_ENTRY_BYTES {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(MAX_EMBEDDING_CACHE_ENTRY_BYTES + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() as u64 > MAX_EMBEDDING_CACHE_ENTRY_BYTES {
        return None;
    }
    let entry: CachedFaceEmbeddingEntry = serde_json::from_slice(&bytes).ok()?;
    if entry.version != 1
        || entry.detector_version != DETECTOR_VERSION
        || entry.matcher_version != MATCHER_VERSION
        || entry.source_sha256 != source_sha256
        || !entry.time.is_finite()
        || entry.faces.len() > MAX_MATCH_FACES
    {
        return None;
    }
    let mut out = Vec::with_capacity(entry.faces.len());
    for record in entry.faces {
        let b = record.bbox;
        if !b.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c))
            || b[0] >= b[2]
            || b[1] >= b[3]
            || !record.confidence.is_finite()
            || !(0.0..=1.0).contains(&record.confidence)
        {
            return None;
        }
        let emb = FaceEmbedding::from_raw(&record.embedding).ok()?;
        out.push((
            DetectedFace {
                bbox: b,
                confidence: record.confidence,
                source: "detected".to_owned(),
            },
            emb,
        ));
    }
    Some(out)
}

/// Write opt-in face embeddings into `<cache>/face-embeddings/<key>.json`
/// strictly relative to a verified `0700` directory descriptor (`openat` +
/// `O_CREAT | O_EXCL | O_NOFOLLOW` with `0600` mode, then `renameat`).
/// Never called unless the caller explicitly opted into disk caching.
pub fn write_cached_embeddings(
    cache_dir: Option<&Path>,
    key: &str,
    source_sha256: &str,
    time: f64,
    faces: &[(DetectedFace, FaceEmbedding)],
) -> Result<()> {
    use std::ffi::CString;
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    ensure!(
        valid_cache_key(key),
        "invalid face embedding cache key (must be a 64-character lowercase hex digest)"
    );
    let (_, sub_fd, target_path) = open_embedding_cache_dirs(cache_dir, true)?
        .context("face embedding cache directory could not be opened")?;
    let entry = CachedFaceEmbeddingEntry {
        version: 1,
        detector_version: DETECTOR_VERSION.to_owned(),
        matcher_version: MATCHER_VERSION.to_owned(),
        source_sha256: source_sha256.to_owned(),
        time,
        faces: faces
            .iter()
            .map(|(f, emb)| CachedFaceRecord {
                bbox: f.bbox,
                confidence: f.confidence,
                embedding: emb.raw_for_opt_in_cache().to_vec(),
            })
            .collect(),
    };
    let bytes = serde_json::to_vec(&entry)?;
    ensure!(
        bytes.len() as u64 <= MAX_EMBEDDING_CACHE_ENTRY_BYTES,
        "face embedding cache entry exceeds {MAX_EMBEDDING_CACHE_ENTRY_BYTES} bytes"
    );

    // SAFETY: getpid has no preconditions.
    let pid = unsafe { libc::getpid() };
    let mut created: Option<(CString, std::fs::File)> = None;
    for _ in 0..64 {
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_name =
            CString::new(format!(".face-embed-{pid}-{seq}.tmp")).expect("temp filename has no NUL");
        // SAFETY: valid verified directory descriptor, NUL-terminated name, 0600 mode.
        let fd = unsafe {
            libc::openat(
                sub_fd.as_raw_fd(),
                tmp_name.as_ptr(),
                libc::O_RDWR | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        if fd >= 0 {
            // SAFETY: fresh descriptor owned by this File.
            let file = unsafe { std::fs::File::from_raw_fd(fd) };
            // Enforce exact 0600 regardless of process umask.
            // SAFETY: valid owned file descriptor.
            if unsafe { libc::fchmod(file.as_raw_fd(), 0o600) } != 0 {
                let err = std::io::Error::last_os_error();
                drop(file);
                // SAFETY: clean up the temp file we just created in sub_fd.
                unsafe { libc::unlinkat(sub_fd.as_raw_fd(), tmp_name.as_ptr(), 0) };
                return Err(err).context("setting 0600 mode on face embedding cache temp file");
            }
            created = Some((tmp_name, file));
            break;
        }
        let err = std::io::Error::last_os_error();
        if err.kind() != std::io::ErrorKind::AlreadyExists {
            return Err(err).with_context(|| {
                format!(
                    "creating temp embedding cache file in {}",
                    target_path.display()
                )
            });
        }
    }
    let (tmp_name, mut file) = created.context("could not allocate unique temp cache filename")?;
    let write_res = file.write_all(&bytes).and_then(|()| file.sync_all());
    if let Err(err) = write_res {
        drop(file);
        // SAFETY: clean up temp file on write error.
        unsafe { libc::unlinkat(sub_fd.as_raw_fd(), tmp_name.as_ptr(), 0) };
        return Err(err).context("writing face embedding cache entry");
    }
    drop(file);

    let final_name = CString::new(format!("{key}.json")).expect("validated hex key has no NUL");
    // SAFETY: atomic rename strictly within the verified directory descriptor sub_fd.
    if unsafe {
        libc::renameat(
            sub_fd.as_raw_fd(),
            tmp_name.as_ptr(),
            sub_fd.as_raw_fd(),
            final_name.as_ptr(),
        )
    } != 0
    {
        let err = std::io::Error::last_os_error();
        // SAFETY: remove orphaned temp file on rename failure.
        unsafe { libc::unlinkat(sub_fd.as_raw_fd(), tmp_name.as_ptr(), 0) };
        return Err(err).with_context(|| {
            format!(
                "publishing embedding cache entry {}/{key}.json",
                target_path.display()
            )
        });
    }
    // SAFETY: sync directory metadata on verified sub_fd.
    let _ = unsafe { libc::fsync(sub_fd.as_raw_fd()) };
    Ok(())
}

/// Descriptor-safe removal of `<cache>/face-embeddings/` and all cached
/// embedding files inside it. Refuses symlinks so clearing can never delete
/// anything outside the Skywrite cache directory.
pub fn clear_embedding_cache(cache_dir: Option<&Path>) -> Result<Value> {
    use std::ffi::CString;
    use std::os::fd::AsRawFd;

    let target_path = embedding_cache_dir(cache_dir)?;
    let Some((root_fd, sub_fd, target_path)) = open_embedding_cache_dirs(cache_dir, false)? else {
        return Ok(json!({
            "cleared": true,
            "directory_removed": true,
            "truncated": false,
            "cache_dir": target_path,
            "removed_files": 0u64,
            "removed_bytes": 0u64,
        }));
    };

    // Enumerate in bounded batches on the verified directory descriptor so
    // replacing path components cannot redirect enumeration and memory usage
    // stays bounded even for very large caches.
    let mut removed_files = 0u64;
    let mut removed_bytes = 0u64;
    let mut inspected = 0usize;
    let mut truncated = false;

    loop {
        // SAFETY: dup on an owned open directory descriptor.
        let dup_fd = unsafe { libc::fcntl(sub_fd.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 0) };
        if dup_fd < 0 {
            return Err(std::io::Error::last_os_error())
                .context("duplicating face embedding cache directory descriptor");
        }
        // SAFETY: reset directory offset to 0 before enumerating the next batch.
        let _ = unsafe { libc::lseek(dup_fd, 0, libc::SEEK_SET) };
        // SAFETY: fdopendir takes ownership of dup_fd on success.
        let dirp = unsafe { libc::fdopendir(dup_fd) };
        if dirp.is_null() {
            let err = std::io::Error::last_os_error();
            // SAFETY: fdopendir failed so dup_fd is still ours to close.
            unsafe { libc::close(dup_fd) };
            return Err(err).context("reading face embedding cache directory");
        }

        let mut batch: Vec<CString> = Vec::new();
        let mut readdir_err: Option<std::io::Error> = None;
        let mut more_in_dir = false;
        loop {
            // SAFETY: reset errno before readdir to distinguish EOF from I/O errors.
            unsafe { reset_errno() };
            // SAFETY: valid DIR* from fdopendir.
            let entry = unsafe { libc::readdir(dirp) };
            if entry.is_null() {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error().unwrap_or(0) != 0 {
                    readdir_err = Some(err);
                }
                break;
            }
            // SAFETY: d_name is a NUL-terminated C string inside the dirent struct.
            let name = unsafe { std::ffi::CStr::from_ptr((*entry).d_name.as_ptr()) };
            if name.to_bytes() == b"." || name.to_bytes() == b".." {
                continue;
            }
            if inspected >= MAX_CLEAR_ENTRIES {
                truncated = true;
                break;
            }
            if batch.len() >= CLEAR_BATCH_SIZE {
                more_in_dir = true;
                break;
            }
            inspected += 1;
            batch.push(name.to_owned());
        }
        // SAFETY: closes dirp and its owned dup_fd.
        unsafe { libc::closedir(dirp) };
        if let Some(err) = readdir_err {
            return Err(err).with_context(|| {
                format!("enumerating face embedding cache {}", target_path.display())
            });
        }
        if batch.is_empty() {
            break;
        }

        for name in batch {
            // SAFETY: zeroed stat filled by fstatat on verified sub_fd.
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            // SAFETY: valid descriptor and NUL-terminated entry name.
            let rc = unsafe {
                libc::fstatat(
                    sub_fd.as_raw_fd(),
                    name.as_ptr(),
                    &mut st,
                    libc::AT_SYMLINK_NOFOLLOW,
                )
            };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::NotFound {
                    continue;
                }
                return Err(err).context("inspecting face embedding cache entry");
            }
            if st.st_mode & libc::S_IFMT != libc::S_IFREG {
                bail!(
                    "refusing to remove non-regular entry {:?} inside {}; remove it by hand",
                    name,
                    target_path.display()
                );
            }
            // SAFETY: valid descriptor and NUL-terminated regular-file entry name.
            if unsafe { libc::unlinkat(sub_fd.as_raw_fd(), name.as_ptr(), 0) } != 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::NotFound {
                    continue;
                }
                return Err(err).context("removing face embedding cache entry");
            }
            removed_files += 1;
            removed_bytes += st.st_size.max(0) as u64;
        }

        if truncated || !more_in_dir {
            break;
        }
    }
    drop(sub_fd);

    let (cleared, directory_removed, warning) = if truncated {
        (
            false,
            false,
            Some(format!(
                "reached per-call limit of {MAX_CLEAR_ENTRIES} entries while clearing face-embeddings; run clear again to remove remaining files"
            )),
        )
    } else {
        let c_sub = CString::new(EMBEDDING_CACHE_DIR).expect("static dir name has no NUL");
        // SAFETY: valid parent descriptor and NUL-terminated static child name.
        let rmdir_rc =
            unsafe { libc::unlinkat(root_fd.as_raw_fd(), c_sub.as_ptr(), libc::AT_REMOVEDIR) };
        if rmdir_rc == 0 {
            (true, true, None)
        } else {
            let err = std::io::Error::last_os_error();
            match err.raw_os_error() {
                Some(libc::ENOENT) => (true, true, None),
                Some(libc::ENOTEMPTY | libc::EEXIST) => (
                    false,
                    false,
                    Some(
                        "face-embeddings directory was not empty after clearing (entries may have been added concurrently); run clear again"
                            .to_owned(),
                    ),
                ),
                _ => {
                    return Err(err).with_context(|| {
                        format!(
                            "removing face embedding cache directory {}",
                            target_path.display()
                        )
                    });
                }
            }
        }
    };

    let mut reply = json!({
        "cleared": cleared,
        "directory_removed": directory_removed,
        "truncated": truncated,
        "cache_dir": target_path,
        "removed_files": removed_files,
        "removed_bytes": removed_bytes,
    });
    if let Some(warning) = warning {
        reply["warning"] = json!(warning);
    }
    Ok(reply)
}

/// Shared helper to ensure no raw 128-D embedding vector or embedding field
/// appears anywhere in a JSON value. Used in tests and verification.
pub fn contains_embedding_leak(value: &Value) -> bool {
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                let lower = k.to_ascii_lowercase();
                if lower.contains("embedding")
                    || lower.contains("descriptor")
                    || lower.contains("landmark")
                {
                    return true;
                }
                if contains_embedding_leak(v) {
                    return true;
                }
            }
            false
        }
        Value::Array(items) => {
            if items.len() == EMBEDDING_DIM && items.iter().all(|v| v.is_number()) {
                return true;
            }
            items.iter().any(contains_embedding_leak)
        }
        _ => false,
    }
}

/// Helper to check whether a file is an already-verified SFace weights file
/// without prompting or downloading.
pub fn is_weights_downloaded_and_verified(cache_dir: Option<&Path>) -> Result<bool> {
    Ok(matches!(
        ondevice::try_read_verified_bytes(ondevice::face_matcher_spec(), cache_dir)?,
        VerifiedBytes::Ready { .. }
    ))
}

/// Re-export `face_detect::validate_threshold` for callers configuring both models.
pub fn validate_detector_threshold(score: f32) -> Result<f32> {
    face_detect::validate_threshold(score)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_emb(basis_weights: &[(usize, f32)]) -> FaceEmbedding {
        let mut raw = [0.0f32; EMBEDDING_DIM];
        for &(idx, w) in basis_weights {
            raw[idx] = w;
        }
        FaceEmbedding::from_raw(&raw).unwrap()
    }

    fn face_input(
        source_index: usize,
        frame_index: usize,
        face_index: usize,
        embedding: FaceEmbedding,
    ) -> MatchFaceInput {
        MatchFaceInput {
            source_index,
            source: format!("clip_{source_index}.mp4"),
            frame_index,
            source_time: frame_index as f64,
            face_index,
            bbox: [0.1, 0.2, 0.4, 0.6],
            confidence: 0.95,
            embedding,
        }
    }

    #[test]
    fn similarity_transform_recovers_exact_scale_rotation_and_translation() {
        let angle = 0.35f64;
        let scale = 1.75f64;
        let tx = 42.5f64;
        let ty = -18.25f64;
        let (c, s) = (angle.cos(), angle.sin());
        // Construct source landmarks by applying the inverse transform to REFERENCE_LANDMARKS
        // or directly check mapping src -> dst where dst = scale * R * src + t.
        let mut dst = [[0.0; 2]; 5];
        for i in 0..5 {
            let [x, y] = REFERENCE_LANDMARKS[i];
            dst[i] = [scale * (c * x - s * y) + tx, scale * (s * x + c * y) + ty];
        }
        let m = similarity_transform(&REFERENCE_LANDMARKS, &dst).unwrap();
        for i in 0..5 {
            let [x, y] = REFERENCE_LANDMARKS[i];
            let px = m[0][0] * x + m[0][1] * y + m[0][2];
            let py = m[1][0] * x + m[1][1] * y + m[1][2];
            assert!((px - dst[i][0]).abs() < 1e-6, "x mismatch at {i}");
            assert!((py - dst[i][1]).abs() < 1e-6, "y mismatch at {i}");
        }
    }

    #[test]
    fn similarity_transform_rejects_degenerate_and_non_finite_landmarks() {
        let collapsed = [[50.0, 50.0]; 5];
        assert!(similarity_transform(&collapsed, &REFERENCE_LANDMARKS).is_err());

        let mut bad = REFERENCE_LANDMARKS;
        bad[2][0] = f64::NAN;
        assert!(similarity_transform(&bad, &REFERENCE_LANDMARKS).is_err());

        // Reflected landmarks (det(cov) < 0): must produce a proper rotation (det > 0)
        // with positive scale or fail cleanly rather than returning a negative-det reflection.
        let mut mirrored = REFERENCE_LANDMARKS;
        for pt in &mut mirrored {
            pt[0] = 112.0 - pt[0];
        }
        if let Ok(m) = similarity_transform(&mirrored, &REFERENCE_LANDMARKS) {
            let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
            assert!(
                det > 0.0,
                "expected proper similarity transform (det > 0), got {det}"
            );
        }

        // Rank-1 collinear landmarks: must either produce a valid positive-det transform
        // or return an explicit error (never NaN or singular matrix).
        let collinear = [
            [10.0, 10.0],
            [20.0, 20.0],
            [30.0, 30.0],
            [40.0, 40.0],
            [50.0, 50.0],
        ];
        match similarity_transform(&collinear, &REFERENCE_LANDMARKS) {
            Ok(m) => {
                let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
                assert!(det.is_finite() && det > 0.0, "invalid det {det}");
            }
            Err(err) => assert!(!err.to_string().is_empty()),
        }
    }

    #[test]
    fn align_face_112_interpolates_spatially_varying_image_and_zero_pads_border() {
        // High-contrast 160x160 stripes (x even -> R=200, x odd -> R=40; y even -> G=220,
        // y odd -> G=60; B=150 everywhere, including nonzero border at (0, 0)).
        // Half-pixel sampling must yield exact bilinear midpoints (120, 140, 150) —
        // nearest-neighbor would return 40/200 or 60/220 — and out-of-bounds pixels
        // must be zero-padded [0, 0, 0], not edge-clamped [200, 220, 150].
        let w = 160;
        let h = 160;
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                rgb[idx] = if x % 2 == 0 { 200 } else { 40 };
                rgb[idx + 1] = if y % 2 == 0 { 220 } else { 60 };
                rgb[idx + 2] = 150;
            }
        }
        // Shift landmarks by +20.5 in x and +10.5 in y -> output pixel (dx, dy)
        // samples source at exact half-pixel (dx + 20.5, dy + 10.5).
        let mut src_pts = REFERENCE_LANDMARKS;
        for pt in &mut src_pts {
            pt[0] += 20.5;
            pt[1] += 10.5;
        }
        let crop = align_face_112(&rgb, w, h, &src_pts).unwrap();
        assert_eq!(crop.len(), ALIGNED_SIZE * ALIGNED_SIZE * 3);
        let p = (30 * ALIGNED_SIZE + 40) * 3;
        assert_eq!(crop[p], 120, "expected bilinear midpoint R=120");
        assert_eq!(crop[p + 1], 140, "expected bilinear midpoint G=140");
        assert_eq!(crop[p + 2], 150, "expected constant B=150");

        // Shift landmarks negatively so top-left corner of 112x112 falls outside
        // the source image (where (0,0) is [200, 220, 150]) and receives zero padding.
        let mut shifted_out = REFERENCE_LANDMARKS;
        for pt in &mut shifted_out {
            pt[0] -= 20.0;
            pt[1] -= 20.0;
        }
        let padded = align_face_112(&rgb, w, h, &shifted_out).unwrap();
        assert_eq!(&padded[0..3], &[0, 0, 0]);
        let inside = (50 * ALIGNED_SIZE + 50) * 3;
        // (50, 50) -> source (30, 30) (both even) -> [200, 220, 150].
        assert_eq!(&padded[inside..inside + 3], &[200, 220, 150]);
    }

    #[test]
    fn build_sface_rgb_input_packs_nchw_rgb_planes_and_checks_length() {
        let plane = ALIGNED_SIZE * ALIGNED_SIZE;
        let mut rgb = vec![0u8; plane * 3];
        // Pixel 0 = (10, 20, 30), pixel 5 = (101, 152, 203).
        rgb[0] = 10;
        rgb[1] = 20;
        rgb[2] = 30;
        rgb[5 * 3] = 101;
        rgb[5 * 3 + 1] = 152;
        rgb[5 * 3 + 2] = 203;
        let tensor = build_sface_rgb_input(&rgb).unwrap();
        assert_eq!(tensor.len(), 3 * plane);
        assert_eq!(tensor[0], 10.0);
        assert_eq!(tensor[plane], 20.0);
        assert_eq!(tensor[2 * plane], 30.0);
        assert_eq!(tensor[5], 101.0);
        assert_eq!(tensor[plane + 5], 152.0);
        assert_eq!(tensor[2 * plane + 5], 203.0);
        assert!(build_sface_rgb_input(&[0u8; 10]).is_err());
    }

    #[test]
    fn embedding_normalization_and_cosine_validation() {
        let a = FaceEmbedding::from_raw(&[3.0f32; EMBEDDING_DIM]).unwrap();
        assert!((a.l2_norm() - 1.0).abs() < 1e-5);
        assert!((a.cosine_similarity(&a) - 1.0).abs() < 1e-6);

        let neg = FaceEmbedding::from_raw(&[-3.0f32; EMBEDDING_DIM]).unwrap();
        assert!((a.cosine_similarity(&neg) + 1.0).abs() < 1e-6);

        let e0 = unit_emb(&[(0, 1.0)]);
        let e1 = unit_emb(&[(1, 1.0)]);
        assert!(e0.cosine_similarity(&e1).abs() < 1e-6);

        // Reject wrong length, zero vector, and non-finite entries.
        assert!(FaceEmbedding::from_raw(&[1.0; 64]).is_err());
        assert!(FaceEmbedding::from_raw(&[0.0; EMBEDDING_DIM]).is_err());
        let mut nan_vec = [1.0f32; EMBEDDING_DIM];
        nan_vec[7] = f32::NAN;
        assert!(FaceEmbedding::from_raw(&nan_vec).is_err());
    }

    #[test]
    fn threshold_validation_accepts_bounds_and_rejects_invalid() {
        assert_eq!(validate_threshold(0.0).unwrap(), 0.0);
        assert_eq!(
            validate_threshold(DEFAULT_SIMILARITY_THRESHOLD).unwrap(),
            DEFAULT_SIMILARITY_THRESHOLD
        );
        assert_eq!(validate_threshold(1.0).unwrap(), 1.0);
        assert!(validate_threshold(-0.01).is_err());
        assert!(validate_threshold(1.01).is_err());
        assert!(validate_threshold(f32::NAN).is_err());
        assert!(validate_threshold(f32::INFINITY).is_err());
    }

    #[test]
    fn clustering_honors_threshold_and_avoids_single_linkage_chaining() {
        // Two embeddings with cosine exactly ~0.5: merge at 0.363, split at 0.6.
        let a = unit_emb(&[(0, 1.0)]);
        let b = unit_emb(&[(0, 0.5), (1, (1.0 - 0.25f32).sqrt())]);
        let sources = vec!["clip_0.mp4".into(), "clip_1.mp4".into()];
        let inputs = vec![
            face_input(0, 0, 0, a.clone()),
            face_input(1, 0, 0, b.clone()),
        ];

        let merged = cluster_faces(&inputs, &sources, DEFAULT_SIMILARITY_THRESHOLD).unwrap();
        assert_eq!(merged.person_count, 1);
        assert_eq!(merged.assignments[0].person, "p1");
        assert_eq!(merged.assignments[1].person, "p1");
        assert!(merged.source_pairs[0].same_person);
        assert_eq!(merged.source_pairs[0].shared_people, vec!["p1"]);
        assert!((merged.source_pairs[0].max_similarity.unwrap() - 0.5).abs() < 1e-4);

        let split = cluster_faces(&inputs, &sources, 0.6).unwrap();
        assert_eq!(split.person_count, 2);
        assert_eq!(split.assignments[0].person, "p1");
        assert_eq!(split.assignments[1].person, "p2");
        assert_eq!(split.assignments[0].person_similarity, None);
        assert_eq!(split.assignments[1].person_similarity, None);
        assert!(!split.source_pairs[0].same_person);
        assert!(split.source_pairs[0].shared_people.is_empty());

        // Chaining test: A=(1,0,0), B=(0.75, 0.6614, 0), C=(0, 0.75, 0.6614)
        // cos(A,B)=0.75, cos(B,C)=0.496, cos(A,C)=0.0.
        // At threshold 0.45: A+B merge first (0.75); then mean({A,B}, {C}) = (0.0 + 0.496)/2 = 0.248 < 0.45,
        // so UPGMA refuses to chain C into {A,B}!
        let chain_a = unit_emb(&[(0, 1.0)]);
        let chain_b = unit_emb(&[(0, 0.75), (1, (1.0 - 0.75f32 * 0.75).sqrt())]);
        let chain_c = unit_emb(&[(1, 0.75), (2, (1.0 - 0.75f32 * 0.75).sqrt())]);
        let chain_sources = vec![
            "clip_0.mp4".into(),
            "clip_1.mp4".into(),
            "clip_2.mp4".into(),
        ];
        let chain_inputs = vec![
            face_input(0, 0, 0, chain_a),
            face_input(1, 0, 0, chain_b),
            face_input(2, 0, 0, chain_c),
        ];
        let chain_res = cluster_faces(&chain_inputs, &chain_sources, 0.45).unwrap();
        assert_eq!(chain_res.person_count, 2);
        assert_eq!(
            chain_res.assignments[0].person,
            chain_res.assignments[1].person
        );
        assert_ne!(
            chain_res.assignments[0].person,
            chain_res.assignments[2].person
        );
    }

    #[test]
    fn clustering_validates_sources_and_bounds_faces_and_pairs() {
        let emb = unit_emb(&[(0, 1.0)]);
        // Out-of-range source_index is rejected.
        let bad_idx = vec![face_input(2, 0, 0, emb.clone())];
        assert!(
            cluster_faces(
                &bad_idx,
                &["clip_0.mp4".into()],
                DEFAULT_SIMILARITY_THRESHOLD
            )
            .is_err()
        );
        // Mismatched source name is rejected.
        let bad_name = vec![face_input(0, 0, 0, emb.clone())];
        assert!(
            cluster_faces(
                &bad_name,
                &["other.mp4".into()],
                DEFAULT_SIMILARITY_THRESHOLD
            )
            .is_err()
        );
        // Exceeding MAX_MATCH_FACES is rejected.
        let too_many: Vec<MatchFaceInput> = (0..=MAX_MATCH_FACES)
            .map(|i| face_input(0, i, 0, emb.clone()))
            .collect();
        assert!(
            cluster_faces(
                &too_many,
                &["clip_0.mp4".into()],
                DEFAULT_SIMILARITY_THRESHOLD
            )
            .is_err()
        );
        // 47 orthogonal faces across 47 sources -> 1081 pairs (> 1024) triggers both truncation flags.
        let sources: Vec<String> = (0..47).map(|i| format!("clip_{i}.mp4")).collect();
        let distinct: Vec<MatchFaceInput> = (0..47)
            .map(|i| face_input(i, 0, 0, unit_emb(&[(i, 1.0)])))
            .collect();
        let res = cluster_faces(&distinct, &sources, DEFAULT_SIMILARITY_THRESHOLD).unwrap();
        assert_eq!(res.person_count, 47);
        assert_eq!(res.cluster_pairs.len(), MAX_CLUSTER_PAIRS);
        assert!(res.cluster_pairs_truncated);
        assert_eq!(res.source_pairs.len(), MAX_SOURCE_PAIRS);
        assert!(res.source_pairs_truncated);
    }

    #[test]
    fn clustering_partition_is_stable_under_input_permutations() {
        // 3 distinct clusters with slightly distinct pairwise similarities.
        let p1_a = unit_emb(&[(0, 0.99), (1, 0.14)]);
        let p1_b = unit_emb(&[(0, 0.98), (2, 0.19)]);
        let p2_a = unit_emb(&[(10, 0.97), (11, 0.24)]);
        let p2_b = unit_emb(&[(10, 0.96), (12, 0.28)]);
        let p3_a = unit_emb(&[(20, 1.0)]);
        let all = [
            ("a0", p1_a),
            ("a1", p1_b),
            ("b0", p2_a),
            ("b1", p2_b),
            ("c0", p3_a),
        ];

        let partition_of = |order: [usize; 5]| -> BTreeSet<BTreeSet<&'static str>> {
            let sources: Vec<String> = (0..5).map(|i| format!("clip_{i}.mp4")).collect();
            let inputs: Vec<MatchFaceInput> = order
                .iter()
                .enumerate()
                .map(|(pos, &orig)| face_input(pos, 0, 0, all[orig].1.clone()))
                .collect();
            let res = cluster_faces(&inputs, &sources, DEFAULT_SIMILARITY_THRESHOLD).unwrap();
            let mut by_label: BTreeMap<String, BTreeSet<&'static str>> = BTreeMap::new();
            for (pos, &orig) in order.iter().enumerate() {
                by_label
                    .entry(res.assignments[pos].person.clone())
                    .or_default()
                    .insert(all[orig].0);
            }
            by_label.into_values().collect()
        };

        let expected = partition_of([0, 1, 2, 3, 4]);
        for perm in [
            [4, 3, 2, 1, 0],
            [2, 0, 4, 1, 3],
            [1, 3, 0, 4, 2],
            [3, 4, 1, 2, 0],
        ] {
            assert_eq!(partition_of(perm), expected, "permutation {perm:?} drifted");
        }
    }

    #[test]
    fn embeddings_are_redacted_in_debug_and_never_emitted_in_output_json() {
        let emb = unit_emb(&[(0, 0.8), (1, 0.6)]);
        let dbg = format!("{emb:?}");
        assert!(dbg.contains("redacted"), "{dbg}");
        assert!(!dbg.contains("0.8"), "{dbg}");

        let sources = vec!["clip_0.mp4".into(), "clip_1.mp4".into()];
        let inputs = vec![
            face_input(0, 0, 0, emb.clone()),
            face_input(1, 0, 0, unit_emb(&[(0, 0.79), (1, 0.61)])),
        ];
        let res = cluster_faces(&inputs, &sources, DEFAULT_SIMILARITY_THRESHOLD).unwrap();
        let serialized = serde_json::to_value(&res).unwrap();
        assert!(
            !contains_embedding_leak(&serialized),
            "embedding leaked into JSON: {serialized}"
        );
        // Sanity-check leak detector catches a raw 128-element array or key.
        assert!(contains_embedding_leak(&json!({"embedding": [0.1, 0.2]})));
        assert!(contains_embedding_leak(
            &json!({"data": vec![0.1; EMBEDDING_DIM]})
        ));
    }

    #[test]
    fn no_disk_write_without_opt_in_and_opt_in_cache_roundtrips_and_clears_safely() {
        let cache = tempfile::tempdir().unwrap();
        // Default clustering writes nothing at all to cache dir.
        let sources = vec!["clip_0.mp4".into()];
        let inputs = vec![face_input(0, 0, 0, unit_emb(&[(0, 1.0)]))];
        let _ = cluster_faces(&inputs, &sources, DEFAULT_SIMILARITY_THRESHOLD).unwrap();
        assert!(!cache.path().join(EMBEDDING_CACHE_DIR).exists());

        // Clearing when absent is a safe no-op.
        let empty = clear_embedding_cache(Some(cache.path())).unwrap();
        assert_eq!(empty["cleared"], true);
        assert_eq!(empty["removed_files"], 0);
        assert_eq!(empty["removed_bytes"], 0);

        // Opt-in write creates private 0700 dir and 0600 file and round-trips.
        let sha = "a".repeat(64);
        let key = embedding_cache_key(&sha, 1.0, "fit768-w768-q3", 0.6);
        let face = DetectedFace {
            bbox: [0.1, 0.2, 0.5, 0.7],
            confidence: 0.92,
            source: "detected".into(),
        };
        let emb = unit_emb(&[(3, 0.6), (7, 0.8)]);
        write_cached_embeddings(
            Some(cache.path()),
            &key,
            &sha,
            1.0,
            &[(face.clone(), emb.clone())],
        )
        .unwrap();
        let dir = cache.path().join(EMBEDDING_CACHE_DIR);
        let file = dir.join(format!("{key}.json"));
        assert!(file.is_file());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777,
                0o700
            );
            assert_eq!(
                std::fs::metadata(&file).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        let loaded = read_cached_embeddings(Some(cache.path()), &key, &sha).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].0, face);
        assert!((loaded[0].1.cosine_similarity(&emb) - 1.0).abs() < 1e-6);

        // Mismatched source hash is rejected.
        assert!(read_cached_embeddings(Some(cache.path()), &key, &"b".repeat(64)).is_none());

        // Path-traversal / non-hex cache keys are refused on write and return None on read.
        let traversal = write_cached_embeddings(
            Some(cache.path()),
            "../victim",
            &sha,
            1.0,
            &[(face.clone(), emb.clone())],
        );
        assert!(traversal.is_err());
        assert!(!cache.path().join("victim.json").exists());
        assert!(read_cached_embeddings(Some(cache.path()), "../victim", &sha).is_none());

        // Permissive (0755) face-embeddings dir is refused by read and clear.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
            assert!(read_cached_embeddings(Some(cache.path()), &key, &sha).is_none());
            let perm_err = clear_embedding_cache(Some(cache.path())).unwrap_err();
            assert!(
                format!("{perm_err:#}").contains("permissive mode"),
                "{perm_err:#}"
            );
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        }

        // Clear removes the file and empty directory.
        let cleared = clear_embedding_cache(Some(cache.path())).unwrap();
        assert_eq!(cleared["cleared"], true);
        assert_eq!(cleared["directory_removed"], true);
        assert_eq!(cleared["truncated"], false);
        assert_eq!(cleared["removed_files"], 1);
        assert!(cleared["removed_bytes"].as_u64().unwrap() > 0);
        assert!(!file.exists());
        assert!(!dir.exists());

        // Symlinked face-embeddings dir is refused by write, read, and clear without touching target.
        let outside = tempfile::tempdir().unwrap();
        let victim = outside.path().join("keep.json");
        std::fs::write(&victim, b"untouched").unwrap();
        std::os::unix::fs::symlink(outside.path(), &dir).unwrap();
        assert!(
            write_cached_embeddings(
                Some(cache.path()),
                &key,
                &sha,
                1.0,
                &[(face.clone(), emb.clone())],
            )
            .is_err()
        );
        assert!(read_cached_embeddings(Some(cache.path()), &key, &sha).is_none());
        let err = clear_embedding_cache(Some(cache.path())).unwrap_err();
        assert!(format!("{err:#}").contains("symlink"), "{err:#}");
        assert_eq!(std::fs::read(&victim).unwrap(), b"untouched");
        assert!(!outside.path().join(format!("{key}.json")).exists());
    }

    #[test]
    fn consent_prompt_names_model_size_license_pinned_url_and_escaped_path() {
        let spec = ondevice::face_matcher_spec();
        let path =
            Path::new("/tmp/cache/ondevice/sface-2021dec/face_recognition_sface_2021dec.onnx");
        let prompt = consent_prompt(spec, path);
        assert!(prompt.contains("ondevice:sface-2021dec"), "{prompt}");
        assert!(prompt.contains("39 MB"), "{prompt}");
        assert!(prompt.contains("Apache-2.0 license"), "{prompt}");
        assert!(prompt.contains(spec.url), "{prompt}");
        assert!(
            prompt.contains("https://huggingface.co/opencv/face_recognition_sface/resolve/"),
            "{prompt}"
        );
        assert!(prompt.contains(&format!("{path:?}")), "{prompt}");
        assert!(prompt.ends_with("[y/N] "), "{prompt}");

        // Control chars and non-UTF-8 Unix paths are safely escaped via Debug.
        let dirty = Path::new("/tmp/evil\r\n\x1b[2K/cache");
        let dirty_prompt = consent_prompt(spec, dirty);
        assert!(!dirty_prompt.contains('\r'), "{dirty_prompt}");
        assert!(!dirty_prompt.contains('\n'), "{dirty_prompt}");
        assert!(!dirty_prompt.contains('\x1b'), "{dirty_prompt}");
        assert!(dirty_prompt.contains("\\r\\n\\u{1b}[2K"), "{dirty_prompt}");

        #[cfg(unix)]
        {
            use std::ffi::OsStr;
            use std::os::unix::ffi::OsStrExt;
            let non_utf8 = Path::new(OsStr::from_bytes(b"/tmp/bad\xffpath/model.onnx"));
            let non_utf8_prompt = consent_prompt(spec, non_utf8);
            assert!(
                non_utf8_prompt.contains("\\xFF") || non_utf8_prompt.contains("\\xff"),
                "{non_utf8_prompt}"
            );
        }
    }

    #[test]
    fn prepare_with_enforces_consent_and_refuses_tampered_weights() {
        let cache = tempfile::tempdir().unwrap();
        let mut downloads = 0usize;

        // Non-interactive without --yes fails without downloading.
        let err = prepare_with(
            false,
            Some(cache.path()),
            |_, _| Ok(None),
            |_, _| {
                downloads += 1;
                Ok(json!({}))
            },
        )
        .err()
        .expect("missing non-interactive should fail");
        assert_eq!(downloads, 0);
        assert!(format!("{err:#}").contains("skywrite models download ondevice:sface-2021dec"));

        // Interactive decline fails without downloading.
        let err = prepare_with(
            false,
            Some(cache.path()),
            |_, _| Ok(Some(false)),
            |_, _| {
                downloads += 1;
                Ok(json!({}))
            },
        )
        .err()
        .expect("declined should fail");
        assert_eq!(downloads, 0);
        assert!(format!("{err:#}").contains("declined"));

        // Tampered cached file fails loudly even with --yes.
        let spec = ondevice::face_matcher_spec();
        let model_path = ondevice::model_path(spec, Some(cache.path())).unwrap();
        std::fs::create_dir_all(model_path.parent().unwrap()).unwrap();
        std::fs::write(&model_path, b"corrupt bytes").unwrap();
        let err = prepare_with(
            true,
            Some(cache.path()),
            |_, _| Ok(Some(true)),
            |_, _| {
                downloads += 1;
                Ok(json!({}))
            },
        )
        .err()
        .expect("tampered file must fail");
        assert_eq!(downloads, 0);
        assert!(format!("{err:#}").contains("pinned size"), "{err:#}");
    }

    #[test]
    fn doctor_report_checks_missing_and_tampered_weights() {
        let cache = tempfile::tempdir().unwrap();
        let missing = doctor_report(Some(cache.path()));
        assert_eq!(missing["model"], "ondevice:sface-2021dec");
        assert_eq!(missing["matcher_version"], MATCHER_VERSION);
        assert_eq!(missing["engine"], "tract-onnx");
        assert_eq!(missing["available"], true);
        assert_eq!(missing["downloaded"], false);
        assert_eq!(missing["verified"], false);
        assert_eq!(missing["metric"], "cosine");
        assert_eq!(missing["default_threshold"], 0.363);
        assert_eq!(
            missing["prefetch"],
            "skywrite models download ondevice:sface-2021dec"
        );
        assert!(missing["hint"].is_string());

        let spec = ondevice::face_matcher_spec();
        let model_path = ondevice::model_path(spec, Some(cache.path())).unwrap();
        std::fs::create_dir_all(model_path.parent().unwrap()).unwrap();
        std::fs::write(&model_path, b"bad").unwrap();
        let tampered = doctor_report(Some(cache.path()));
        assert_eq!(tampered["downloaded"], false);
        assert_eq!(tampered["verified"], false);
        assert!(
            tampered["warning"]
                .as_str()
                .unwrap()
                .contains("pinned size")
        );
    }

    /// Live model verification (requires network once to download pinned YuNet +
    /// SFace weights; run with `--ignored`). Verifies real same-person matching
    /// and different-person separation on CC BY 4.0 AMI ES2002a fixtures.
    #[test]
    #[ignore = "downloads pinned YuNet (233 KB) and SFace (39 MB) weights from Hugging Face"]
    fn real_sface_matches_same_person_and_separates_different_people_on_cc_fixtures() {
        let cache = tempfile::tempdir().unwrap();
        ondevice::download(ondevice::face_detector_spec(), Some(cache.path())).unwrap();
        ondevice::download(ondevice::face_matcher_spec(), Some(cache.path())).unwrap();
        let detector = face_detect::FaceDetector::load(Some(cache.path())).unwrap();
        let matcher = FaceMatcher::load(Some(cache.path())).unwrap();

        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/faces");
        let fixtures = [
            "ami_closeup_face.jpg",
            "ami_closeup1_b.jpg",
            "ami_closeup2_a.jpg",
            "ami_closeup2_b.jpg",
        ];
        let mut inputs = Vec::new();
        let mut sources = Vec::new();
        for (si, name) in fixtures.iter().enumerate() {
            sources.push((*name).to_owned());
            let bytes = std::fs::read(dir.join(name)).unwrap();
            let (w, h, rgb) = face_detect::decode_image_rgb(&bytes).unwrap();
            let faces = detector
                .detect_rgb_with_landmarks(
                    w,
                    h,
                    &rgb,
                    face_detect::DEFAULT_SCORE_THRESHOLD,
                    face_detect::DEFAULT_NMS_THRESHOLD,
                )
                .unwrap();
            assert_eq!(faces.len(), 1, "expected 1 face in {name}, got {faces:?}");
            let emb = matcher
                .embed_face(&rgb, w, h, &faces[0].landmarks_px)
                .unwrap();
            inputs.push(MatchFaceInput {
                source_index: si,
                source: (*name).to_owned(),
                frame_index: 0,
                source_time: 0.0,
                face_index: 0,
                bbox: faces[0].face.bbox,
                confidence: faces[0].face.confidence,
                embedding: emb,
            });
        }

        let cos_s1 = inputs[0].embedding.cosine_similarity(&inputs[1].embedding);
        let cos_s2 = inputs[2].embedding.cosine_similarity(&inputs[3].embedding);
        let cos_cross_02 = inputs[0].embedding.cosine_similarity(&inputs[2].embedding);
        let cos_cross_03 = inputs[0].embedding.cosine_similarity(&inputs[3].embedding);
        let cos_cross_12 = inputs[1].embedding.cosine_similarity(&inputs[2].embedding);
        let cos_cross_13 = inputs[1].embedding.cosine_similarity(&inputs[3].embedding);
        eprintln!(
            "Measured CC BY 4.0 AMI cosines: s1={cos_s1:.4}, s2={cos_s2:.4}, cross=({cos_cross_02:.4}, {cos_cross_03:.4}, {cos_cross_12:.4}, {cos_cross_13:.4})"
        );
        assert!(
            cos_s1 >= f64::from(DEFAULT_SIMILARITY_THRESHOLD),
            "speaker 1 same-person cosine too low: {cos_s1}"
        );
        assert!(
            cos_s2 >= f64::from(DEFAULT_SIMILARITY_THRESHOLD),
            "speaker 2 same-person cosine too low: {cos_s2}"
        );
        for cross in [cos_cross_02, cos_cross_03, cos_cross_12, cos_cross_13] {
            assert!(
                cross < f64::from(DEFAULT_SIMILARITY_THRESHOLD),
                "different-person cosine unexpectedly high: {cross}"
            );
        }

        let clustered = cluster_faces(&inputs, &sources, DEFAULT_SIMILARITY_THRESHOLD).unwrap();
        assert_eq!(clustered.person_count, 2, "{clustered:?}");
        assert_eq!(clustered.assignments[0].person, "p1");
        assert_eq!(clustered.assignments[1].person, "p1");
        assert_eq!(clustered.assignments[2].person, "p2");
        assert_eq!(clustered.assignments[3].person, "p2");
        assert!(!contains_embedding_leak(
            &serde_json::to_value(&clustered).unwrap()
        ));
        // Default flow wrote no embedding cache to disk.
        assert!(!cache.path().join(EMBEDDING_CACHE_DIR).exists());
    }
}
