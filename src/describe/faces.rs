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
use crate::ondevice::{self, VerifiedBytes};
use anyhow::{Result, ensure};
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
    }
}
