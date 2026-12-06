//! On-device face detection integration for `describe frames --focus`.
//!
//! Built-in `--focus faces` runs YuNet locally when available (`source: "detected"`,
//! with `confidence` and normalized `0..1` `[x1, y1, x2, y2]` boxes) without asking
//! the vision model for focus, and falls back to vision-model estimates
//! (`source: "estimated"`, `confidence: null`) when unavailable or declined.
//! Custom `--focus` queries can also pass `--face-detector on` to run the detector
//! and pass exact detected boxes to the vision model.
use super::focus::{self, Focus};
use super::{
    CachedDescription, FRAME_FIT, JPEG_QUALITY, annotate, read_cached, write_cached_checked,
};
use crate::face_detect::{
    self, DEFAULT_NMS_THRESHOLD, DEFAULT_SCORE_THRESHOLD, DETECTOR_VERSION, DetectedFace,
    DetectorMode, FaceDetector, PreparedDetector,
};
use crate::face_match::{
    self, DEFAULT_SIMILARITY_THRESHOLD, FaceEmbedding, FaceMatcher, MATCHER_VERSION,
    MAX_MATCH_FACES, MatchFaceInput,
};
use crate::ondevice::{self, VerifiedBytes};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::io::IsTerminal;
use std::path::Path;

pub const BUILTIN_FACES_PROMPT: &str = "Find the bounding box of every visible human face.";
const DETECTED_KEY_VERSION: &str = "focus-face-detect-v1";
const ESTIMATED_FACES_KEY_VERSION: &str = "focus-faces-estimated-v1";
const CUSTOM_DETECTOR_KEY_VERSION: &str = "focus-custom-detector-v1";

/// Built-in face-box mode: `--focus faces` (case-insensitive) without a custom
/// `--focus-schema`.
pub fn is_builtin_faces(focus: &Focus) -> bool {
    focus.schema.is_none() && focus.text.eq_ignore_ascii_case("faces")
}

/// Strict schema used when built-in `--focus faces` falls back to the vision model.
pub fn builtin_faces_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["faces"],
        "properties": {
            "faces": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["box"],
                    "properties": {
                        "box": {"x-skywrite": "box"}
                    }
                }
            }
        }
    })
}

/// Focus specification sent to the vision model when `--focus faces` falls back
/// to model estimates. Preserves the caller's `instructions_sha256` and `sha256`.
pub fn fallback_focus(original: &Focus) -> Focus {
    let schema = builtin_faces_schema();
    let schema_sha256 = Some(focus::sha256_hex(&focus::canonical(&schema)));
    Focus {
        text: BUILTIN_FACES_PROMPT.to_owned(),
        instructions_sha256: original.instructions_sha256.clone(),
        schema: Some(schema),
        schema_sha256,
        sha256: original.sha256.clone(),
    }
}

/// Annotate every face item returned by the VLM fallback with `source: "estimated"`
/// and `confidence: null` so detected and estimated answers share one shape.
pub fn label_estimated_faces(answer: &Value) -> Value {
    let faces = answer["faces"]
        .as_array()
        .map(|items| {
            items
                .iter()
                .map(|item| {
                    json!({
                        "box": item["box"],
                        "confidence": Value::Null,
                        "source": "estimated",
                    })
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    json!({"faces": faces})
}

/// Validate opt-in face-matching flag combinations on `describe frames`.
pub fn validate_match_args(
    sources_len: usize,
    has_transcript: bool,
    focus: Option<&Focus>,
    mode: DetectorMode,
    match_faces: bool,
    match_threshold: Option<f32>,
    cache_face_embeddings: bool,
) -> Result<f32> {
    if sources_len > 1 {
        ensure!(
            match_faces,
            "multiple sources in `describe frames` require `--focus faces --match-faces` (or use `skywrite faces match <SOURCES>...` for on-device face matching without vision-model descriptions)"
        );
        ensure!(
            !has_transcript,
            "--transcript binds to a single source; omit --transcript when passing multiple sources with --match-faces"
        );
    }
    if !match_faces {
        ensure!(
            match_threshold.is_none(),
            "--match-threshold requires --match-faces"
        );
        ensure!(
            !cache_face_embeddings,
            "--cache-face-embeddings requires --match-faces"
        );
        return Ok(DEFAULT_SIMILARITY_THRESHOLD);
    }
    ensure!(
        focus.is_some_and(is_builtin_faces),
        "--match-faces requires `--focus faces` (without a custom --focus-schema)"
    );
    ensure!(
        mode != DetectorMode::Off,
        "--match-faces cannot be combined with --face-detector off (face matching runs on-device only and never uses vision-model estimates)"
    );
    face_match::validate_threshold(match_threshold.unwrap_or(DEFAULT_SIMILARITY_THRESHOLD))
}

/// Dry-run summary for `--match-faces` (verifies cached SFace weights without
/// prompting or downloading).
pub fn dry_run_matcher_summary(
    yes: bool,
    cache_dir: Option<&Path>,
    match_threshold: f32,
    cache_face_embeddings: bool,
) -> Result<Value> {
    let interactive = std::io::stdin().is_terminal() && std::io::stderr().is_terminal();
    dry_run_matcher_summary_with_tty(
        yes,
        cache_dir,
        match_threshold,
        cache_face_embeddings,
        interactive,
    )
}

pub(crate) fn dry_run_matcher_summary_with_tty(
    yes: bool,
    cache_dir: Option<&Path>,
    match_threshold: f32,
    cache_face_embeddings: bool,
    interactive: bool,
) -> Result<Value> {
    let spec = ondevice::face_matcher_spec();
    let downloaded = face_match::is_weights_downloaded_and_verified(cache_dir)?;
    let (status, would_download, would_prompt, would_fail_without_download, note) = if downloaded {
        ("ready", false, false, false, None)
    } else if yes {
        (
            "would_download",
            true,
            false,
            false,
            Some(
                "Execution will download ondevice:sface-2021dec (39 MB, Apache-2.0) because --yes was passed.",
            ),
        )
    } else if interactive {
        (
            "would_prompt",
            false,
            true,
            false,
            Some(
                "Interactive execution will prompt to download ondevice:sface-2021dec (39 MB, Apache-2.0); declining fails when --match-faces is requested.",
            ),
        )
    } else {
        (
            "missing_required",
            false,
            false,
            true,
            Some(
                "Face matcher weights are not downloaded; non-interactive execution with --match-faces will fail unless you pre-fetch with `skywrite models download ondevice:sface-2021dec` or pass --yes.",
            ),
        )
    };
    Ok(json!({
        "enabled": true,
        "status": status,
        "model": ondevice::reference(spec),
        "matcher_version": MATCHER_VERSION,
        "metric": "cosine",
        "threshold": face_match::json_threshold(match_threshold),
        "max_faces": MAX_MATCH_FACES,
        "downloaded": downloaded,
        "would_download": would_download,
        "would_prompt": would_prompt,
        "would_fail_without_download": would_fail_without_download,
        "matching_on_device_only": true,
        "embeddings_cached_to_disk": cache_face_embeddings,
        "note": note,
        "prefetch": face_match::prefetch_command(),
    }))
}

/// Collects in-memory face embeddings across all frames/sources of a single
/// `describe frames --focus faces --match-faces` run, enforces `MAX_MATCH_FACES`
/// before embedding or paid description requests, isolates per-frame local
/// failures without aborting the invocation, runs UPGMA clustering, and
/// annotates each frame's in-memory JSON (never mutating `focus-answers/`).
pub(crate) struct DescribeFaceMatcher {
    matcher: FaceMatcher,
    score_threshold: f32,
    match_threshold: f32,
    cache_face_embeddings: bool,
    cache_dir: Option<std::path::PathBuf>,
    sources: Vec<String>,
    inputs: Vec<MatchFaceInput>,
    // Cumulative detected faces charged BEFORE embedding and never refunded on
    // per-frame failure, so repeated failures cannot bypass MAX_MATCH_FACES.
    attempted_faces: usize,
    // Per source, per frame: Vec<(DetectedFace, global_face_index)>
    frame_slots: Vec<Vec<Vec<(DetectedFace, usize)>>>,
    // Per source, per frame: optional local matching error string
    slot_errors: Vec<Vec<Option<String>>>,
    frame_errors: Vec<Value>,
    cache_hits: usize,
    cache_misses: usize,
}

enum FrameMatchOutcome {
    Committed(Vec<(DetectedFace, usize)>),
    FrameError(String),
}

/// Charge `face_count` against the cumulative non-refundable face budget BEFORE
/// running SFace embeddings or committing a frame.
fn charge_face_budget(attempted_faces: &mut usize, face_count: usize) -> Result<()> {
    let next = attempted_faces.saturating_add(face_count);
    ensure!(
        next <= MAX_MATCH_FACES,
        "detected faces ({next}) exceed face matching limit ({MAX_MATCH_FACES}); sample less often (--interval/--every), narrow ranges, or split across fewer inputs"
    );
    *attempted_faces = next;
    Ok(())
}

/// Atomic per-frame commit used by `DescribeFaceMatcher` and unit-tested
/// directly without requiring ONNX weights. Assumes `charge_face_budget` was
/// called before running embeddings (so failed frames do NOT refund the budget).
fn commit_frame_outcome(
    inputs: &mut Vec<MatchFaceInput>,
    source_index: usize,
    source_display: &str,
    frame_index: usize,
    time: f64,
    result: Result<Vec<(DetectedFace, FaceEmbedding)>>,
) -> Result<FrameMatchOutcome> {
    match result {
        Ok(pairs) => {
            ensure!(
                inputs.len() + pairs.len() <= MAX_MATCH_FACES,
                "detected faces ({}) exceed face matching limit ({MAX_MATCH_FACES}); sample less often (--interval/--every), narrow ranges, or split across fewer inputs",
                inputs.len() + pairs.len()
            );
            let mut slot = Vec::with_capacity(pairs.len());
            for (face_index, (face, embedding)) in pairs.into_iter().enumerate() {
                let global_idx = inputs.len();
                inputs.push(MatchFaceInput {
                    source_index,
                    source: source_display.to_owned(),
                    frame_index,
                    source_time: time,
                    face_index,
                    bbox: face.bbox,
                    confidence: face.confidence,
                    embedding,
                });
                slot.push((face, global_idx));
            }
            Ok(FrameMatchOutcome::Committed(slot))
        }
        Err(err) => Ok(FrameMatchOutcome::FrameError(format!("{err:#}"))),
    }
}

impl DescribeFaceMatcher {
    pub(crate) fn new(
        matcher: FaceMatcher,
        score_threshold: f32,
        match_threshold: f32,
        cache_face_embeddings: bool,
        cache_dir: Option<std::path::PathBuf>,
    ) -> Self {
        Self {
            matcher,
            score_threshold,
            match_threshold,
            cache_face_embeddings,
            cache_dir,
            sources: Vec::new(),
            inputs: Vec::new(),
            attempted_faces: 0,
            frame_slots: Vec::new(),
            slot_errors: Vec::new(),
            frame_errors: Vec::new(),
            cache_hits: 0,
            cache_misses: 0,
        }
    }

    pub(crate) fn process_source_frames(
        &mut self,
        detector: &FaceDetector,
        source_display: String,
        source_sha256: &str,
        width: u32,
        frames: &[(f64, &Path)],
    ) -> Result<()> {
        let source_index = self.sources.len();
        self.sources.push(source_display.clone());
        let frame_tag = format!("fit{FRAME_FIT}-w{width}-q{JPEG_QUALITY}");
        let mut per_source = Vec::with_capacity(frames.len());
        let mut per_source_errors = Vec::with_capacity(frames.len());
        for (frame_index, &(time, fresh_path)) in frames.iter().enumerate() {
            let cached = if self.cache_face_embeddings {
                let key = face_match::embedding_cache_key(
                    source_sha256,
                    time,
                    &frame_tag,
                    self.score_threshold,
                );
                face_match::read_cached_embeddings(self.cache_dir.as_deref(), &key, source_sha256)
            } else {
                None
            };
            let frame_result: Result<Vec<(DetectedFace, FaceEmbedding)>> = match cached {
                Some(entries) => {
                    charge_face_budget(&mut self.attempted_faces, entries.len())?;
                    self.cache_hits += 1;
                    Ok(entries)
                }
                None => {
                    if self.cache_face_embeddings {
                        self.cache_misses += 1;
                    }
                    // Detect faces and charge the cumulative budget BEFORE running SFace
                    // embeddings so excess faces abort preflight immediately, and failed
                    // embedding/cache writes never refund the budget.
                    let detected_res = (|| -> Result<(
                        usize,
                        usize,
                        Vec<u8>,
                        Vec<crate::face_detect::DetectedFaceWithLandmarks>,
                    )> {
                        let bytes = std::fs::read(fresh_path)?;
                        let (w, h, rgb) = face_detect::decode_image_rgb(&bytes)?;
                        let with_kps = detector.detect_rgb_with_landmarks(
                            w,
                            h,
                            &rgb,
                            self.score_threshold,
                            DEFAULT_NMS_THRESHOLD,
                        )?;
                        Ok((w, h, rgb, with_kps))
                    })();
                    match detected_res {
                        Ok((w, h, rgb, with_kps)) => {
                            charge_face_budget(&mut self.attempted_faces, with_kps.len())?;
                            (|| -> Result<Vec<(DetectedFace, FaceEmbedding)>> {
                                let mut out = Vec::with_capacity(with_kps.len());
                                for item in with_kps {
                                    let emb =
                                        self.matcher.embed_face(&rgb, w, h, &item.landmarks_px)?;
                                    out.push((item.face, emb));
                                }
                                if self.cache_face_embeddings {
                                    let key = face_match::embedding_cache_key(
                                        source_sha256,
                                        time,
                                        &frame_tag,
                                        self.score_threshold,
                                    );
                                    face_match::write_cached_embeddings(
                                        self.cache_dir.as_deref(),
                                        &key,
                                        source_sha256,
                                        time,
                                        &out,
                                    )?;
                                }
                                Ok(out)
                            })()
                        }
                        Err(err) => Err(err),
                    }
                }
            };
            match commit_frame_outcome(
                &mut self.inputs,
                source_index,
                &source_display,
                frame_index,
                time,
                frame_result,
            )? {
                FrameMatchOutcome::Committed(slot) => {
                    per_source.push(slot);
                    per_source_errors.push(None);
                }
                FrameMatchOutcome::FrameError(message) => {
                    self.frame_errors.push(json!({
                        "source_index": source_index,
                        "source": source_display,
                        "frame_index": frame_index,
                        "source_time": time,
                        "error": message,
                    }));
                    per_source.push(Vec::new());
                    per_source_errors.push(Some(message));
                }
            }
        }
        self.frame_slots.push(per_source);
        self.slot_errors.push(per_source_errors);
        Ok(())
    }

    pub(crate) fn finalize_and_annotate(
        self,
        per_source_frames: &mut [Vec<Value>],
        vision_image_upload_state: Option<bool>,
    ) -> Result<Value> {
        let clustering =
            face_match::cluster_faces(&self.inputs, &self.sources, self.match_threshold)?;
        for (si, frames_json) in per_source_frames.iter_mut().enumerate() {
            let slots = self
                .frame_slots
                .get(si)
                .context("missing face matching slots for source")?;
            let errors = self
                .slot_errors
                .get(si)
                .context("missing face matching error slots for source")?;
            for (fi, frame_val) in frames_json.iter_mut().enumerate() {
                let Some(slot) = slots.get(fi) else {
                    continue;
                };
                if let Some(Some(err_msg)) = errors.get(fi) {
                    frame_val["face_matching_error"] = json!(err_msg);
                    continue;
                }
                if let Some(focus_obj) = frame_val.get_mut("focus").and_then(Value::as_object_mut)
                    && focus_obj.get("error").is_none()
                {
                    let annotated_faces: Vec<Value> = slot
                        .iter()
                        .map(|(face, global_idx)| {
                            let assign = &clustering.assignments[*global_idx];
                            json!({
                                "box": face.bbox,
                                "confidence": face.confidence,
                                "source": face.source,
                                "person": assign.person,
                                "person_similarity": assign.person_similarity,
                            })
                        })
                        .collect();
                    focus_obj.insert("answer".into(), json!({"faces": annotated_faces}));
                }
            }
        }
        let embedding_cache_dir = if self.cache_face_embeddings {
            Some(face_match::embedding_cache_dir(self.cache_dir.as_deref())?)
        } else {
            None
        };
        Ok(json!({
            "enabled": true,
            "model": ondevice::reference(ondevice::face_matcher_spec()),
            "matcher_version": MATCHER_VERSION,
            "metric": clustering.metric,
            "threshold": clustering.threshold,
            "max_faces": MAX_MATCH_FACES,
            "method": clustering.method,
            "counts": {
                "sources": self.sources.len(),
                "faces": clustering.face_count,
                "people": clustering.person_count,
                "frame_errors": self.frame_errors.len(),
            },
            "privacy": {
                "matching_on_device_only": true,
                "frame_images_sent_to_vision_provider": vision_image_upload_state,
                "embeddings_emitted": false,
                "embeddings_cached_to_disk": self.cache_face_embeddings,
                "embedding_cache_dir": embedding_cache_dir,
                "embedding_cache_hits": if self.cache_face_embeddings { json!(self.cache_hits) } else { Value::Null },
                "embedding_cache_misses": if self.cache_face_embeddings { json!(self.cache_misses) } else { Value::Null },
                "clear_cache_command": "skywrite faces clear-cache",
            },
            "people": clustering.people,
            "source_pairs": clustering.source_pairs,
            "source_pairs_truncated": clustering.source_pairs_truncated,
            "cluster_pairs": clustering.cluster_pairs,
            "cluster_pairs_truncated": clustering.cluster_pairs_truncated,
            "frame_errors": self.frame_errors,
        }))
    }
}

/// Validate face-detector CLI flag combinations before doing any media or API work.
pub fn validate_args(
    focus: Option<&Focus>,
    mode: DetectorMode,
    threshold: Option<f32>,
    yes: bool,
) -> Result<f32> {
    if focus.is_none() {
        ensure!(
            mode != DetectorMode::On,
            "--face-detector on requires --focus (for example --focus faces)"
        );
        ensure!(
            !yes,
            "--yes applies to on-device face detection with --focus (for example --focus faces --yes)"
        );
        ensure!(
            threshold.is_none(),
            "--face-threshold requires --focus (for example --focus faces --face-threshold 0.5)"
        );
        return Ok(DEFAULT_SCORE_THRESHOLD);
    }
    if mode == DetectorMode::Off {
        ensure!(!yes, "--yes cannot be combined with --face-detector off");
        ensure!(
            threshold.is_none(),
            "--face-threshold cannot be combined with --face-detector off"
        );
        return Ok(DEFAULT_SCORE_THRESHOLD);
    }
    let score = threshold.unwrap_or(DEFAULT_SCORE_THRESHOLD);
    face_detect::validate_threshold(score)
}

/// Cache key for detector-backed `--focus faces` answers. Includes the detector
/// version, pinned weights SHA-256, thresholds, source content hash, frame time
/// and fitted frame size; independent of the vision model so switching VLMs
/// reuses cached face detections.
pub fn detected_cache_key(
    source_sha256: &str,
    time: f64,
    width: u32,
    focus: &Focus,
    score_threshold: f32,
) -> String {
    detected_cache_key_for(
        DETECTOR_VERSION,
        ondevice::face_detector_spec().sha256,
        source_sha256,
        time,
        width,
        focus,
        score_threshold,
    )
}

fn threshold_key_bytes(score_threshold: f32) -> [u8; 8] {
    // Hash exact IEEE-754 f32 bits so distinct accepted thresholds
    // (for example 0.60001 vs 0.60004) never collide in the cache.
    let mut out = [0u8; 8];
    out[..4].copy_from_slice(&score_threshold.to_bits().to_le_bytes());
    out[4..].copy_from_slice(&DEFAULT_NMS_THRESHOLD.to_bits().to_le_bytes());
    out
}

pub(crate) fn detected_cache_key_for(
    detector_version: &str,
    weights_sha256: &str,
    source_sha256: &str,
    time: f64,
    width: u32,
    focus: &Focus,
    score_threshold: f32,
) -> String {
    let thresholds = threshold_key_bytes(score_threshold);
    crate::digest::cache_key(&[
        DETECTED_KEY_VERSION.as_bytes(),
        detector_version.as_bytes(),
        weights_sha256.as_bytes(),
        &thresholds,
        source_sha256.as_bytes(),
        format!("{time:.6}").as_bytes(),
        format!("fit{FRAME_FIT}-w{width}-q{JPEG_QUALITY}").as_bytes(),
        focus.sha256.as_bytes(),
    ])
}

/// Cache key for VLM fallback answers of `--focus faces` (`source: "estimated"`),
/// kept distinct from detector-backed entries so installing the detector
/// immediately yields detected boxes instead of stale model estimates.
pub fn estimated_faces_cache_key(general_key: &str, focus: &Focus) -> String {
    crate::digest::cache_key(&[
        ESTIMATED_FACES_KEY_VERSION.as_bytes(),
        focus::FOCUS_PROMPT_VERSION.as_bytes(),
        general_key.as_bytes(),
        focus.sha256.as_bytes(),
    ])
}

/// Cache key for custom `--focus` answers grounded with `--face-detector on`.
pub fn custom_with_detector_cache_key(
    general_key: &str,
    focus: &Focus,
    score_threshold: f32,
) -> String {
    custom_with_detector_cache_key_for(
        DETECTOR_VERSION,
        ondevice::face_detector_spec().sha256,
        general_key,
        focus,
        score_threshold,
    )
}

pub(crate) fn custom_with_detector_cache_key_for(
    detector_version: &str,
    weights_sha256: &str,
    general_key: &str,
    focus: &Focus,
    score_threshold: f32,
) -> String {
    let thresholds = threshold_key_bytes(score_threshold);
    crate::digest::cache_key(&[
        CUSTOM_DETECTOR_KEY_VERSION.as_bytes(),
        focus::FOCUS_PROMPT_VERSION.as_bytes(),
        detector_version.as_bytes(),
        weights_sha256.as_bytes(),
        &thresholds,
        general_key.as_bytes(),
        focus.sha256.as_bytes(),
    ])
}

fn valid_box(value: &Value) -> bool {
    let Some(items) = value.as_array().filter(|items| items.len() == 4) else {
        return false;
    };
    let nums: Option<Vec<f64>> = items
        .iter()
        .map(|v| {
            v.as_f64()
                .filter(|n| n.is_finite() && (0.0..=1.0).contains(n))
        })
        .collect();
    let Some(n) = nums else {
        return false;
    };
    n[0] < n[2] && n[1] < n[3]
}

/// Validate an array of detected face items (`[{box, confidence, source: "detected"}]`).
pub fn valid_detected_faces_array(value: &Value) -> bool {
    let Some(faces) = value.as_array() else {
        return false;
    };
    faces.iter().all(|item| {
        let Some(obj) = item.as_object() else {
            return false;
        };
        obj.len() == 3
            && obj.get("box").is_some_and(valid_box)
            && obj
                .get("confidence")
                .and_then(Value::as_f64)
                .is_some_and(|c| c.is_finite() && (0.0..=1.0).contains(&c))
            && obj.get("source").and_then(Value::as_str) == Some("detected")
    })
}

/// Validate a cached detected-faces answer (`{"faces": [{box, confidence, source: "detected"}]}`).
pub fn valid_detected_answer(answer: &Value) -> bool {
    let Some(object) = answer.as_object().filter(|o| o.len() == 1) else {
        return false;
    };
    object.get("faces").is_some_and(valid_detected_faces_array)
}

/// Validate a cached VLM-estimated `--focus faces` answer (`{"faces": [{box, confidence: null, source: "estimated"}]}`).
pub fn valid_estimated_faces_answer(answer: &Value) -> bool {
    let Some(object) = answer.as_object().filter(|o| o.len() == 1) else {
        return false;
    };
    let Some(faces) = object.get("faces").and_then(Value::as_array) else {
        return false;
    };
    faces.iter().all(|item| {
        let Some(obj) = item.as_object() else {
            return false;
        };
        obj.len() == 3
            && obj.get("box").is_some_and(valid_box)
            && obj.get("confidence").is_some_and(Value::is_null)
            && obj.get("source").and_then(Value::as_str) == Some("estimated")
    })
}

pub fn detected_answer_json(faces: &[DetectedFace]) -> Value {
    json!({"faces": faces})
}

/// Shortest decimal representation of an `f32` threshold that round-trips
/// identically back to the original `f32` without binary-widening noise
/// (e.g. `0.6f32` -> `0.6`, `0.6000001f32` -> `0.6000001`).
fn json_threshold(t: f32) -> f64 {
    t.to_string()
        .parse::<f64>()
        .unwrap_or_else(|_| f64::from(t))
}

pub fn detected_focus_value(
    focus: &Focus,
    answer: Value,
    cached: bool,
    score_threshold: f32,
) -> Value {
    json!({
        "instructions_sha256": focus.instructions_sha256,
        "schema_sha256": focus.schema_sha256,
        "source": "detected",
        "detector": ondevice::reference(ondevice::face_detector_spec()),
        "detector_version": DETECTOR_VERSION,
        "score_threshold": json_threshold(score_threshold),
        "nms_threshold": json_threshold(DEFAULT_NMS_THRESHOLD),
        "answer": answer,
        "cached": cached,
    })
}

/// Context appended to custom `--focus` prompts when `--face-detector on` runs.
pub fn format_detected_context(faces: &[DetectedFace]) -> String {
    let model = ondevice::reference(ondevice::face_detector_spec());
    if faces.is_empty() {
        return format!(
            "On-device face detector ({model}) detected 0 visible human faces in this frame.\n"
        );
    }
    let mut text = format!(
        "On-device face detector ({model}) detected {} face(s) in normalized 0..1 [x1, y1, x2, y2] upright coordinates (use these measured boxes instead of guessing positions):\n",
        faces.len()
    );
    for (i, face) in faces.iter().enumerate() {
        text.push_str(&format!(
            "- face {}: box [{:.4}, {:.4}, {:.4}, {:.4}], confidence {:.3}\n",
            i + 1,
            face.bbox[0],
            face.bbox[1],
            face.bbox[2],
            face.bbox[3],
            face.confidence
        ));
    }
    text
}

/// Top-level `face_detector` report section for `describe frames`.
pub fn summary_used(mode: DetectorMode, score_threshold: f32) -> Value {
    let spec = ondevice::face_detector_spec();
    json!({
        "mode": mode.as_str(),
        "used": true,
        "source": "detected",
        "model": ondevice::reference(spec),
        "detector_version": DETECTOR_VERSION,
        "score_threshold": json_threshold(score_threshold),
        "nms_threshold": json_threshold(DEFAULT_NMS_THRESHOLD),
    })
}

pub fn summary_fallback(mode: DetectorMode, reason: &'static str, message: &str) -> Value {
    let spec = ondevice::face_detector_spec();
    json!({
        "mode": mode.as_str(),
        "used": false,
        "source": "estimated",
        "reason": reason,
        "message": message,
        "model": ondevice::reference(spec),
        "detector_version": DETECTOR_VERSION,
        "prefetch": face_detect::prefetch_command(),
    })
}

pub fn summary_unused(mode: DetectorMode, reason: &'static str) -> Value {
    json!({
        "mode": mode.as_str(),
        "used": false,
        "source": "estimated",
        "reason": reason,
    })
}

/// Active face-detection plan for one `describe frames` run.
pub(crate) enum FacePlan {
    /// No `--focus`, or custom `--focus` without `--face-detector on`.
    CustomEstimated,
    /// Built-in `--focus faces` served locally by the on-device YuNet detector.
    Detected {
        detector: Option<FaceDetector>,
        score_threshold: f32,
        mode: DetectorMode,
    },
    /// Built-in `--focus faces` falling back to the vision model (`source: "estimated"`).
    EstimatedFaces {
        fallback_focus: Focus,
        summary: Value,
    },
    /// Custom `--focus` grounded by `--face-detector on` detected boxes.
    CustomWithDetector {
        detector: Option<FaceDetector>,
        score_threshold: f32,
        mode: DetectorMode,
    },
}

impl FacePlan {
    /// Prepare the plan for a dry run (never prompts or downloads; still refuses
    /// tampered/corrupt cached weights).
    pub(crate) fn for_dry_run(
        focus: Option<&Focus>,
        mode: DetectorMode,
        score_threshold: f32,
        yes: bool,
        cache_dir: Option<&Path>,
    ) -> Result<(Self, Value)> {
        let interactive = std::io::stdin().is_terminal() && std::io::stderr().is_terminal();
        Self::for_dry_run_with_tty(focus, mode, score_threshold, yes, cache_dir, interactive)
    }

    pub(crate) fn for_dry_run_with_tty(
        focus: Option<&Focus>,
        mode: DetectorMode,
        score_threshold: f32,
        yes: bool,
        cache_dir: Option<&Path>,
        interactive: bool,
    ) -> Result<(Self, Value)> {
        let Some(focus) = focus else {
            return Ok((Self::CustomEstimated, Value::Null));
        };
        let builtin = is_builtin_faces(focus);
        let wants_detector = (builtin && mode != DetectorMode::Off) || mode == DetectorMode::On;
        if !wants_detector {
            return if builtin {
                let summary = summary_unused(mode, "disabled");
                Ok((
                    Self::EstimatedFaces {
                        fallback_focus: fallback_focus(focus),
                        summary: summary.clone(),
                    },
                    summary,
                ))
            } else {
                Ok((Self::CustomEstimated, summary_unused(mode, "custom_focus")))
            };
        }
        let spec = ondevice::face_detector_spec();
        let downloaded = matches!(
            ondevice::try_read_verified_bytes(spec, cache_dir)?,
            VerifiedBytes::Ready { .. }
        );
        let (
            plan,
            status,
            would_download,
            would_prompt,
            would_fail_without_download,
            would_fallback,
            note,
        ) = if downloaded {
            let plan = if builtin {
                Self::Detected {
                    detector: None,
                    score_threshold,
                    mode,
                }
            } else {
                Self::CustomWithDetector {
                    detector: None,
                    score_threshold,
                    mode,
                }
            };
            (plan, "ready", false, false, false, false, None)
        } else if yes {
            let plan = if builtin {
                Self::Detected {
                    detector: None,
                    score_threshold,
                    mode,
                }
            } else {
                Self::CustomWithDetector {
                    detector: None,
                    score_threshold,
                    mode,
                }
            };
            let note = if mode == DetectorMode::Auto {
                "Execution will download ondevice:yunet-2023mar because --yes was passed; if the download fails offline, --face-detector auto falls back to vision-model estimates (adding one focus request per frame without a cached focus answer)."
            } else {
                "Execution will download ondevice:yunet-2023mar because --yes was passed."
            };
            (
                plan,
                "would_download",
                true,
                false,
                false,
                false,
                Some(note),
            )
        } else if mode == DetectorMode::On {
            let plan = if builtin {
                Self::Detected {
                    detector: None,
                    score_threshold,
                    mode,
                }
            } else {
                Self::CustomWithDetector {
                    detector: None,
                    score_threshold,
                    mode,
                }
            };
            if interactive {
                (
                    plan,
                    "would_prompt",
                    false,
                    true,
                    false,
                    false,
                    Some(
                        "Interactive execution will prompt to download ondevice:yunet-2023mar; declining fails under --face-detector on.",
                    ),
                )
            } else {
                (
                    plan,
                    "missing_required",
                    false,
                    false,
                    true,
                    false,
                    Some(
                        "Detector weights are not downloaded; non-interactive execution with --face-detector on will fail unless you pre-fetch with `skywrite models download ondevice:yunet-2023mar` or pass --yes.",
                    ),
                )
            }
        } else if interactive {
            (
                Self::Detected {
                    detector: None,
                    score_threshold,
                    mode,
                },
                "would_prompt",
                false,
                true,
                false,
                false,
                Some(
                    "Interactive execution will prompt to download ondevice:yunet-2023mar (0 vision-model focus requests if approved; falls back to vision-model estimates if declined).",
                ),
            )
        } else {
            (
                Self::EstimatedFaces {
                    fallback_focus: fallback_focus(focus),
                    summary: Value::Null,
                },
                "would_fallback",
                false,
                false,
                false,
                true,
                Some(
                    "Detector weights are not downloaded and stdin is not interactive; execution will fall back to vision-model estimates unless you pre-fetch with `skywrite models download ondevice:yunet-2023mar` or pass --yes.",
                ),
            )
        };
        let detector_role = match &plan {
            Self::Detected { .. } => Some("focus_answer"),
            Self::CustomWithDetector { .. } => Some("grounding"),
            Self::EstimatedFaces { .. } | Self::CustomEstimated => None,
        };
        let dry_summary = json!({
            "mode": mode.as_str(),
            "status": status,
            "model": ondevice::reference(spec),
            "detector_version": DETECTOR_VERSION,
            "score_threshold": json_threshold(score_threshold),
            "nms_threshold": json_threshold(DEFAULT_NMS_THRESHOLD),
            "downloaded": downloaded,
            "detector_role": detector_role,
            "would_download": would_download,
            "would_prompt": would_prompt,
            "would_fail_without_download": would_fail_without_download,
            "would_fallback": would_fallback,
            "would_detect_locally": !would_fail_without_download && !would_fallback,
            "note": note,
            "prefetch": face_detect::prefetch_command(),
        });
        let plan = match plan {
            Self::EstimatedFaces { fallback_focus, .. } => Self::EstimatedFaces {
                fallback_focus,
                summary: dry_summary.clone(),
            },
            other => other,
        };
        Ok((plan, dry_summary))
    }

    /// Refine a dry-run `face_detector` summary once cache lookup tells us how
    /// many frames still need focus work.
    pub(crate) fn finalize_dry_run_summary(
        &self,
        mut summary: Value,
        pending_focus: usize,
    ) -> Value {
        if let Some(obj) = summary.as_object_mut() {
            let uses_detector = matches!(
                self,
                Self::Detected { .. } | Self::CustomWithDetector { .. }
            );
            let blocked = obj
                .get("would_fail_without_download")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let frames_to_detect = if uses_detector && !blocked {
                pending_focus
            } else {
                0
            };
            obj.insert("frames_to_detect".into(), json!(frames_to_detect));
            obj.insert("would_detect_locally".into(), json!(frames_to_detect > 0));
        }
        summary
    }

    /// Prepare the plan for a real run (verifying or downloading weights as consented).
    pub(crate) fn prepare(
        focus: Option<&Focus>,
        mode: DetectorMode,
        score_threshold: f32,
        yes: bool,
        cache_dir: Option<&Path>,
    ) -> Result<Self> {
        let Some(focus) = focus else {
            return Ok(Self::CustomEstimated);
        };
        let builtin = is_builtin_faces(focus);
        let wants_detector = (builtin && mode != DetectorMode::Off) || mode == DetectorMode::On;
        if !wants_detector {
            return if builtin {
                Ok(Self::EstimatedFaces {
                    fallback_focus: fallback_focus(focus),
                    summary: summary_unused(mode, "disabled"),
                })
            } else {
                Ok(Self::CustomEstimated)
            };
        }
        match face_detect::prepare(mode, yes, cache_dir)? {
            PreparedDetector::Ready(detector) => {
                if builtin {
                    Ok(Self::Detected {
                        detector: Some(detector),
                        score_threshold,
                        mode,
                    })
                } else {
                    Ok(Self::CustomWithDetector {
                        detector: Some(detector),
                        score_threshold,
                        mode,
                    })
                }
            }
            PreparedDetector::Unavailable { reason, message } => {
                eprintln!(
                    "On-device face detector unavailable ({reason}): {message}; falling back to vision-model estimates"
                );
                Ok(Self::EstimatedFaces {
                    fallback_focus: fallback_focus(focus),
                    summary: summary_fallback(mode, reason, &message),
                })
            }
            PreparedDetector::Off => {
                if builtin {
                    Ok(Self::EstimatedFaces {
                        fallback_focus: fallback_focus(focus),
                        summary: summary_unused(DetectorMode::Off, "disabled"),
                    })
                } else {
                    Ok(Self::CustomEstimated)
                }
            }
        }
    }

    pub(crate) fn detector_ref(&self) -> Option<&FaceDetector> {
        match self {
            Self::Detected { detector, .. } | Self::CustomWithDetector { detector, .. } => {
                detector.as_ref()
            }
            Self::EstimatedFaces { .. } | Self::CustomEstimated => None,
        }
    }

    pub(crate) fn uses_vlm_focus(&self) -> bool {
        !matches!(self, Self::Detected { .. })
    }

    pub(crate) fn vlm_focus<'a>(&'a self, original: Option<&'a Focus>) -> Option<&'a Focus> {
        match self {
            Self::Detected { .. } => None,
            Self::EstimatedFaces { fallback_focus, .. } => Some(fallback_focus),
            Self::CustomEstimated | Self::CustomWithDetector { .. } => original,
        }
    }

    pub(crate) fn source_label(&self) -> &'static str {
        match self {
            Self::Detected { .. } => "detected",
            Self::EstimatedFaces { .. }
            | Self::CustomEstimated
            | Self::CustomWithDetector { .. } => "estimated",
        }
    }

    pub(crate) fn detector_version(&self) -> Option<&'static str> {
        match self {
            Self::Detected { .. } | Self::CustomWithDetector { .. } => Some(DETECTOR_VERSION),
            Self::EstimatedFaces { .. } | Self::CustomEstimated => None,
        }
    }

    pub(crate) fn report_summary(&self, focus_present: bool, mode: DetectorMode) -> Value {
        if !focus_present {
            return Value::Null;
        }
        match self {
            Self::Detected {
                score_threshold,
                mode,
                ..
            }
            | Self::CustomWithDetector {
                score_threshold,
                mode,
                ..
            } => summary_used(*mode, *score_threshold),
            Self::EstimatedFaces { summary, .. } => summary.clone(),
            Self::CustomEstimated => summary_unused(
                mode,
                if mode == DetectorMode::Off {
                    "disabled"
                } else {
                    "custom_focus"
                },
            ),
        }
    }

    /// Cache key filename stem for one frame's focus entry.
    pub(crate) fn cache_key(
        &self,
        source_sha256: &str,
        time: f64,
        width: u32,
        general_key: &str,
        focus: &Focus,
    ) -> String {
        match self {
            Self::Detected {
                score_threshold, ..
            } => detected_cache_key(source_sha256, time, width, focus, *score_threshold),
            Self::EstimatedFaces { .. } => estimated_faces_cache_key(general_key, focus),
            Self::CustomWithDetector {
                score_threshold, ..
            } => custom_with_detector_cache_key(general_key, focus, *score_threshold),
            Self::CustomEstimated => super::focus_cache_key(general_key, focus),
        }
    }

    /// Decorate listing metadata for `describe cache`.
    pub(crate) fn decorate_meta(&self, meta: &mut Value) {
        meta["focus_source"] = json!(self.source_label());
        match self {
            Self::Detected {
                score_threshold, ..
            } => {
                let model_ref = ondevice::reference(ondevice::face_detector_spec());
                meta["provider"] = json!(ondevice::PROVIDER);
                meta["model"] = json!(model_ref);
                meta["prompt_version"] = json!(DETECTOR_VERSION);
                meta["cast_sha256"] = Value::Null;
                meta["detector"] = json!(model_ref);
                meta["detector_version"] = json!(DETECTOR_VERSION);
                meta["score_threshold"] = json!(json_threshold(*score_threshold));
                meta["nms_threshold"] = json!(json_threshold(DEFAULT_NMS_THRESHOLD));
            }
            Self::CustomWithDetector {
                score_threshold, ..
            } => {
                meta["detector"] = json!(ondevice::reference(ondevice::face_detector_spec()));
                meta["detector_version"] = json!(DETECTOR_VERSION);
                meta["score_threshold"] = json!(json_threshold(*score_threshold));
                meta["nms_threshold"] = json!(json_threshold(DEFAULT_NMS_THRESHOLD));
            }
            Self::EstimatedFaces { fallback_focus, .. } => {
                meta["schema_sha256"] = json!(fallback_focus.schema_sha256);
            }
            Self::CustomEstimated => {}
        }
    }

    /// Read a valid cached focus entry for this plan, returning `(answer, optional detected_faces)`.
    pub(crate) fn read_cached_focus(
        &self,
        path: &Path,
        original: &Focus,
        meta: &Value,
    ) -> Option<(Value, Option<Value>)> {
        let entry = read_cached(path)?;
        let valid = match self {
            Self::Detected { .. } => valid_detected_answer(&entry.description),
            Self::EstimatedFaces { .. } => valid_estimated_faces_answer(&entry.description),
            Self::CustomWithDetector { .. } => {
                let checked = focus::validate(original.schema.as_ref(), &entry.description);
                checked.errors.is_empty()
                    && checked.clamped == 0
                    && entry
                        .detected_faces
                        .as_ref()
                        .is_some_and(valid_detected_faces_array)
            }
            Self::CustomEstimated => {
                let checked = focus::validate(original.schema.as_ref(), &entry.description);
                checked.errors.is_empty() && checked.clamped == 0
            }
        };
        if !valid {
            return None;
        }
        let annotated = annotate(path, entry, meta);
        Some((annotated.description, annotated.detected_faces))
    }

    /// Format a cached focus entry into the frame's `focus` JSON object.
    pub(crate) fn cached_focus_json(
        &self,
        original: &Focus,
        answer: Value,
        detected_faces: Option<Value>,
    ) -> Value {
        match self {
            Self::Detected {
                score_threshold, ..
            } => detected_focus_value(original, answer, true, *score_threshold),
            Self::EstimatedFaces { fallback_focus, .. } => json!({
                "instructions_sha256": original.instructions_sha256,
                "schema_sha256": fallback_focus.schema_sha256,
                "source": "estimated",
                "answer": answer,
                "cached": true,
            }),
            Self::CustomWithDetector {
                score_threshold, ..
            } => json!({
                "instructions_sha256": original.instructions_sha256,
                "schema_sha256": original.schema_sha256,
                "source": "estimated",
                "detector": ondevice::reference(ondevice::face_detector_spec()),
                "detector_version": DETECTOR_VERSION,
                "score_threshold": json_threshold(*score_threshold),
                "nms_threshold": json_threshold(DEFAULT_NMS_THRESHOLD),
                "detected_faces": detected_faces.unwrap_or_else(|| json!([])),
                "answer": answer,
                "cached": true,
            }),
            Self::CustomEstimated => json!({
                "instructions_sha256": original.instructions_sha256,
                "schema_sha256": original.schema_sha256,
                "source": "estimated",
                "answer": answer,
                "cached": true,
            }),
        }
    }

    /// Run local face detection for one fresh frame (used by `Detected` and `CustomWithDetector`).
    pub(crate) fn detect_fresh(&self, fresh_path: &Path) -> Result<Option<Vec<DetectedFace>>> {
        match self {
            Self::Detected {
                detector: Some(detector),
                score_threshold,
                ..
            }
            | Self::CustomWithDetector {
                detector: Some(detector),
                score_threshold,
                ..
            } => {
                let bytes = std::fs::read(fresh_path)?;
                Ok(Some(detector.detect_image_bytes(
                    &bytes,
                    *score_threshold,
                    DEFAULT_NMS_THRESHOLD,
                )?))
            }
            _ => Ok(None),
        }
    }

    /// Execute and cache local face detection for `FacePlan::Detected`.
    pub(crate) fn serve_detected(
        &self,
        original: &Focus,
        fresh_path: &Path,
        cache_path: Option<&Path>,
        meta: Option<&Value>,
    ) -> Result<Value> {
        let Self::Detected {
            score_threshold, ..
        } = self
        else {
            anyhow::bail!("serve_detected called on non-detected plan");
        };
        let detected = self.detect_fresh(fresh_path)?.unwrap_or_default();
        let answer = detected_answer_json(&detected);
        let mut out = detected_focus_value(original, answer.clone(), false, *score_threshold);
        if let (Some(path), Some(meta)) = (cache_path, meta)
            && let Err(error) = write_cached_checked(
                path,
                &CachedDescription {
                    version: 1,
                    model: ondevice::reference(ondevice::face_detector_spec()),
                    description: answer,
                    usage: json!({"cost_usd": 0.0, "detector_version": DETECTOR_VERSION}),
                    meta: Some(super::with_created(meta)),
                    detected_faces: None,
                },
                |existing| valid_detected_answer(&existing.description),
            )
        {
            out["cache_error"] = json!(format!("{error:#}"));
        }
        Ok(out)
    }

    /// Finalize and cache a fresh VLM focus result (`EstimatedFaces`, `CustomWithDetector`, `CustomEstimated`).
    pub(crate) fn finalize_vlm_focus(
        &self,
        mut result: Value,
        model: &str,
        spend: Value,
        detected: Option<&[DetectedFace]>,
        cache: Option<(&Path, &Value)>,
        original: &Focus,
    ) -> Value {
        result["source"] = json!("estimated");
        let mut detected_json = None;
        if let Self::CustomWithDetector {
            score_threshold, ..
        } = self
        {
            let value = json!(detected.unwrap_or(&[]));
            result["detector"] = json!(ondevice::reference(ondevice::face_detector_spec()));
            result["detector_version"] = json!(DETECTOR_VERSION);
            result["score_threshold"] = json!(json_threshold(*score_threshold));
            result["nms_threshold"] = json!(json_threshold(DEFAULT_NMS_THRESHOLD));
            result["detected_faces"] = value.clone();
            detected_json = Some(value);
        }
        if result.get("answer").is_some() {
            if matches!(self, Self::EstimatedFaces { .. }) {
                result["answer"] = label_estimated_faces(&result["answer"]);
            }
            if let Some((path, meta)) = cache {
                let entry = CachedDescription {
                    version: 1,
                    model: model.to_owned(),
                    description: result["answer"].clone(),
                    usage: json!({"cost_usd": spend}),
                    meta: Some(super::with_created(meta)),
                    detected_faces: detected_json,
                };
                let write_res = match self {
                    Self::EstimatedFaces { .. } => write_cached_checked(path, &entry, |existing| {
                        valid_estimated_faces_answer(&existing.description)
                    }),
                    Self::CustomWithDetector { .. } => {
                        write_cached_checked(path, &entry, |existing| {
                            let checked =
                                focus::validate(original.schema.as_ref(), &existing.description);
                            checked.errors.is_empty()
                                && checked.clamped == 0
                                && existing
                                    .detected_faces
                                    .as_ref()
                                    .is_some_and(valid_detected_faces_array)
                        })
                    }
                    _ => super::write_cached(path, &entry, Some(original)),
                };
                if let Err(error) = write_res {
                    result["cache_error"] = json!(format!("{error:#}"));
                }
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_faces_matches_exact_keyword_without_custom_schema() {
        let f1 = focus::load(&["faces".into()], None, None).unwrap().unwrap();
        let f2 = focus::load(&["  Faces \n".into()], None, None)
            .unwrap()
            .unwrap();
        let other = focus::load(&["hands".into()], None, None).unwrap().unwrap();
        assert!(is_builtin_faces(&f1));
        assert!(is_builtin_faces(&f2));
        assert!(!is_builtin_faces(&other));

        let dir = tempfile::tempdir().unwrap();
        let schema_path = dir.path().join("s.json");
        std::fs::write(
            &schema_path,
            serde_json::to_vec(&builtin_faces_schema()).unwrap(),
        )
        .unwrap();
        let with_schema = focus::load(&["faces".into()], None, Some(&schema_path))
            .unwrap()
            .unwrap();
        assert!(!is_builtin_faces(&with_schema));
        assert!(focus::strict_compatible(&focus::wire_schema(
            &builtin_faces_schema()
        )));
    }

    #[test]
    fn cache_keys_change_with_detector_version_weights_and_threshold() {
        let f = focus::load(&["faces".into()], None, None).unwrap().unwrap();
        let k1 = detected_cache_key_for("yunet-2023mar-v1", "aaa", "src1", 1.0, 768, &f, 0.6);
        let k_ver = detected_cache_key_for("yunet-2023mar-v2", "aaa", "src1", 1.0, 768, &f, 0.6);
        let k_sha = detected_cache_key_for("yunet-2023mar-v1", "bbb", "src1", 1.0, 768, &f, 0.6);
        let k_thr = detected_cache_key_for("yunet-2023mar-v1", "aaa", "src1", 1.0, 768, &f, 0.5);
        let k_near_a =
            detected_cache_key_for("yunet-2023mar-v1", "aaa", "src1", 1.0, 768, &f, 0.60001);
        let k_near_b =
            detected_cache_key_for("yunet-2023mar-v1", "aaa", "src1", 1.0, 768, &f, 0.60004);
        let k_est = estimated_faces_cache_key("general-key", &f);
        assert_ne!(k1, k_ver);
        assert_ne!(k1, k_sha);
        assert_ne!(k1, k_thr);
        assert_ne!(k_near_a, k_near_b);
        assert_ne!(k1, k_est);

        let c1 = custom_with_detector_cache_key_for("yunet-2023mar-v1", "aaa", "gk", &f, 0.6);
        let c_ver = custom_with_detector_cache_key_for("yunet-2023mar-v2", "aaa", "gk", &f, 0.6);
        let c_thr = custom_with_detector_cache_key_for("yunet-2023mar-v1", "aaa", "gk", &f, 0.5);
        let c_near_a =
            custom_with_detector_cache_key_for("yunet-2023mar-v1", "aaa", "gk", &f, 0.60001);
        let c_near_b =
            custom_with_detector_cache_key_for("yunet-2023mar-v1", "aaa", "gk", &f, 0.60004);
        assert_ne!(c1, c_ver);
        assert_ne!(c1, c_thr);
        assert_ne!(c_near_a, c_near_b);

        // JSON threshold formatting preserves exact f32 round-trip without widening noise.
        assert_eq!(json_threshold(0.6_f32), 0.6_f64);
        assert_eq!(json_threshold(0.3_f32), 0.3_f64);
        let a = json_threshold(0.6000001_f32);
        let b = json_threshold(0.6000004_f32);
        assert_ne!(a, b);
        assert_eq!((a as f32).to_bits(), 0.6000001_f32.to_bits());
        assert_eq!((b as f32).to_bits(), 0.6000004_f32.to_bits());
    }

    #[test]
    fn dry_run_plan_models_yes_strict_on_and_custom_grounding_explicitly() {
        let dir = tempfile::tempdir().unwrap();
        let faces = focus::load(&["faces".into()], None, None).unwrap().unwrap();
        let custom = focus::load(&["who is smiling?".into()], None, None)
            .unwrap()
            .unwrap();

        // Missing weights + --yes in auto selects Detected (0 VLM focus requests, would_download: true).
        let (plan, summary) = FacePlan::for_dry_run_with_tty(
            Some(&faces),
            DetectorMode::Auto,
            0.6,
            true,
            Some(dir.path()),
            false,
        )
        .unwrap();
        assert!(!plan.uses_vlm_focus());
        assert_eq!(summary["status"], "would_download");
        assert_eq!(summary["would_download"], true);
        let finalized = plan.finalize_dry_run_summary(summary, 3);
        assert_eq!(finalized["would_detect_locally"], true);
        assert_eq!(finalized["frames_to_detect"], 3);

        // Missing weights + non-TTY + --face-detector on does NOT pretend fallback.
        let (plan_on, summary_on) = FacePlan::for_dry_run_with_tty(
            Some(&faces),
            DetectorMode::On,
            0.6,
            false,
            Some(dir.path()),
            false,
        )
        .unwrap();
        assert!(!plan_on.uses_vlm_focus());
        assert_eq!(summary_on["status"], "missing_required");
        assert_eq!(summary_on["would_fail_without_download"], true);
        let finalized_on = plan_on.finalize_dry_run_summary(summary_on, 3);
        assert_eq!(finalized_on["would_detect_locally"], false);
        assert_eq!(finalized_on["frames_to_detect"], 0);

        // Missing weights + non-TTY + auto falls back to EstimatedFaces.
        let (plan_auto, summary_auto) = FacePlan::for_dry_run_with_tty(
            Some(&faces),
            DetectorMode::Auto,
            0.6,
            false,
            Some(dir.path()),
            false,
        )
        .unwrap();
        assert!(plan_auto.uses_vlm_focus());
        assert_eq!(summary_auto["status"], "would_fallback");
        assert_eq!(summary_auto["would_fallback"], true);

        // Interactive (TTY) dry runs without --yes report would_prompt for both Auto and On.
        let (plan_tty_auto, summary_tty_auto) = FacePlan::for_dry_run_with_tty(
            Some(&faces),
            DetectorMode::Auto,
            0.6,
            false,
            Some(dir.path()),
            true,
        )
        .unwrap();
        assert!(!plan_tty_auto.uses_vlm_focus());
        assert_eq!(summary_tty_auto["status"], "would_prompt");
        assert_eq!(summary_tty_auto["would_prompt"], true);
        assert_eq!(summary_tty_auto["would_download"], false);
        assert_eq!(summary_tty_auto["would_fail_without_download"], false);
        assert_eq!(summary_tty_auto["would_fallback"], false);

        let (plan_tty_on, summary_tty_on) = FacePlan::for_dry_run_with_tty(
            Some(&faces),
            DetectorMode::On,
            0.6,
            false,
            Some(dir.path()),
            true,
        )
        .unwrap();
        assert!(!plan_tty_on.uses_vlm_focus());
        assert_eq!(summary_tty_on["status"], "would_prompt");
        assert_eq!(summary_tty_on["would_prompt"], true);
        assert_eq!(summary_tty_on["would_fail_without_download"], false);

        // Custom focus + --face-detector on + --yes reports would_detect_locally for grounding.
        let (plan_custom, summary_custom) = FacePlan::for_dry_run_with_tty(
            Some(&custom),
            DetectorMode::On,
            0.6,
            true,
            Some(dir.path()),
            false,
        )
        .unwrap();
        assert!(plan_custom.uses_vlm_focus());
        assert_eq!(summary_custom["detector_role"], "grounding");
        let finalized_custom = plan_custom.finalize_dry_run_summary(summary_custom, 2);
        assert_eq!(finalized_custom["would_detect_locally"], true);
        assert_eq!(finalized_custom["frames_to_detect"], 2);
        let finalized_cached = plan_custom.finalize_dry_run_summary(finalized_custom, 0);
        assert_eq!(finalized_cached["would_detect_locally"], false);
        assert_eq!(finalized_cached["frames_to_detect"], 0);
    }

    #[test]
    fn answer_labeling_and_cache_validators_enforce_shape() {
        let est = label_estimated_faces(&json!({"faces":[{"box":[0.1,0.2,0.4,0.8]}]}));
        assert_eq!(
            est,
            json!({"faces":[{"box":[0.1,0.2,0.4,0.8],"confidence":null,"source":"estimated"}]})
        );
        assert!(valid_estimated_faces_answer(&est));
        assert!(!valid_detected_answer(&est));

        let det =
            json!({"faces":[{"box":[0.1,0.2,0.4,0.8],"confidence":0.92,"source":"detected"}]});
        assert!(valid_detected_answer(&det));
        assert!(!valid_estimated_faces_answer(&det));

        // Inverted box, wrong source, out-of-range confidence rejected.
        assert!(!valid_detected_answer(
            &json!({"faces":[{"box":[0.5,0.2,0.4,0.8],"confidence":0.9,"source":"detected"}]})
        ));
        assert!(!valid_detected_answer(
            &json!({"faces":[{"box":[0.1,0.2,0.4,0.8],"confidence":1.5,"source":"detected"}]})
        ));
        assert!(!valid_detected_answer(
            &json!({"faces":[{"box":[0.1,0.2,0.4,0.8],"confidence":0.9,"source":"estimated"}]})
        ));
        assert!(!valid_estimated_faces_answer(
            &json!({"faces":[{"box":[0.1,0.2,0.4,0.8],"confidence":0.5,"source":"estimated"}]})
        ));
    }

    #[test]
    fn flag_validation_refuses_incompatible_combinations() {
        let f = focus::load(&["faces".into()], None, None).unwrap().unwrap();
        assert!(validate_args(None, DetectorMode::Auto, None, false).is_ok());
        assert!(validate_args(None, DetectorMode::On, None, false).is_err());
        assert!(validate_args(None, DetectorMode::Auto, None, true).is_err());
        assert!(validate_args(None, DetectorMode::Auto, Some(0.5), false).is_err());
        assert!(validate_args(Some(&f), DetectorMode::Off, None, true).is_err());
        assert!(validate_args(Some(&f), DetectorMode::Off, Some(0.5), false).is_err());
        assert!(validate_args(Some(&f), DetectorMode::Auto, Some(0.01), false).is_err());
        assert_eq!(
            validate_args(Some(&f), DetectorMode::Auto, Some(0.5), true).unwrap(),
            0.5
        );

        let custom = focus::load(&["hands".into()], None, None).unwrap().unwrap();
        // Multiple sources require --match-faces and disallow --transcript.
        assert!(
            validate_match_args(2, false, Some(&f), DetectorMode::Auto, false, None, false)
                .is_err()
        );
        assert!(
            validate_match_args(2, true, Some(&f), DetectorMode::Auto, true, None, false).is_err()
        );
        // --match-faces requires built-in --focus faces and cannot use --face-detector off.
        assert!(
            validate_match_args(1, false, None, DetectorMode::Auto, true, None, false).is_err()
        );
        assert!(
            validate_match_args(
                1,
                false,
                Some(&custom),
                DetectorMode::Auto,
                true,
                None,
                false
            )
            .is_err()
        );
        assert!(
            validate_match_args(1, false, Some(&f), DetectorMode::Off, true, None, false).is_err()
        );
        // --match-threshold and --cache-face-embeddings require --match-faces.
        assert!(
            validate_match_args(
                1,
                false,
                Some(&f),
                DetectorMode::Auto,
                false,
                Some(0.4),
                false
            )
            .is_err()
        );
        assert!(
            validate_match_args(1, false, Some(&f), DetectorMode::Auto, false, None, true).is_err()
        );
        // Valid combinations pass.
        assert_eq!(
            validate_match_args(
                2,
                false,
                Some(&f),
                DetectorMode::Auto,
                true,
                Some(0.4),
                true
            )
            .unwrap(),
            0.4
        );
    }

    #[test]
    fn commit_frame_outcome_isolates_frame_error_and_enforces_face_budget() {
        let mut raw = [0.0f32; face_match::EMBEDDING_DIM];
        raw[0] = 1.0;
        let emb = FaceEmbedding::from_raw(&raw).unwrap();
        let face = DetectedFace {
            bbox: [0.1, 0.1, 0.4, 0.4],
            confidence: 0.9,
            source: "detected".to_owned(),
        };
        let mut inputs = Vec::new();
        let mut attempted_faces = 0usize;

        // A frame whose embedding/cache write fails after detection keeps its charged
        // budget (never refunded) while committing zero partial inputs.
        charge_face_budget(&mut attempted_faces, 500).unwrap();
        let outcome = commit_frame_outcome(
            &mut inputs,
            0,
            "clip.mp4",
            0,
            0.0,
            Err(anyhow::anyhow!("cache write failed")),
        )
        .unwrap();
        assert!(matches!(outcome, FrameMatchOutcome::FrameError(msg) if msg.contains("cache")));
        assert!(inputs.is_empty());
        assert_eq!(attempted_faces, 500);

        // Remaining budget is MAX_MATCH_FACES - 500; charging more fails BEFORE embedding.
        let remaining = MAX_MATCH_FACES - 500;
        assert!(charge_face_budget(&mut attempted_faces, remaining + 1).is_err());
        assert_eq!(attempted_faces, 500);

        charge_face_budget(&mut attempted_faces, remaining).unwrap();
        let fill: Vec<(DetectedFace, FaceEmbedding)> = (0..remaining)
            .map(|_| (face.clone(), emb.clone()))
            .collect();
        let ok = commit_frame_outcome(&mut inputs, 0, "clip.mp4", 1, 1.0, Ok(fill)).unwrap();
        assert!(matches!(ok, FrameMatchOutcome::Committed(slot) if slot.len() == remaining));
        assert_eq!(inputs.len(), remaining);
        assert_eq!(attempted_faces, MAX_MATCH_FACES);

        // Any further face fails the non-refundable budget even though inputs.len() < MAX_MATCH_FACES.
        assert!(charge_face_budget(&mut attempted_faces, 1).is_err());
    }
}
