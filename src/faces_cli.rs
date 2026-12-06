//! Opt-in on-device face matching CLI (`skywrite faces match|compare|clear-cache`).
//!
//! Runs 100% locally in-process using OpenCV Zoo YuNet (`ondevice:yunet-2023mar`)
//! for face + 5-landmark detection and OpenCV Zoo SFace (`ondevice:sface-2021dec`)
//! for 128-D face embeddings, grouped with UPGMA average-linkage clustering on
//! cosine similarity (published default threshold `0.363`).
//!
//! Biometric privacy (Illinois BIPA):
//! - Nothing leaves the device; no vision model, API key, or telemetry is used.
//! - Raw embeddings and landmarks are never emitted in JSON output or logs.
//! - By default, landmarks and embeddings live strictly in memory for the single
//!   invocation and are never written to disk. Persistent caching under
//!   `<cache>/face-embeddings/` requires explicit `--cache-face-embeddings`, and
//!   `skywrite faces clear-cache` removes it.
use crate::{
    face_detect::{
        self, DEFAULT_NMS_THRESHOLD, DEFAULT_SCORE_THRESHOLD, DETECTOR_VERSION, DetectedFace,
        DetectorMode, FaceDetector, PreparedDetector,
    },
    face_match::{
        self, ClusteringResult, DEFAULT_SIMILARITY_THRESHOLD, FaceEmbedding, FaceMatcher,
        MATCHER_VERSION, MAX_MATCH_FACES, MatchFaceInput,
    },
    media,
    ondevice::{self},
    process,
    review::{self, FrameSelection},
};
use anyhow::{Result, bail, ensure};
use clap::{Args, Subcommand};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::Duration;

const FRAME_FIT: u32 = 768;
const DEFAULT_VIDEO_INTERVAL: f64 = 1.0;
const DEFAULT_MAX_FRAMES: usize = 600;
const HARD_MAX_FRAMES: usize = 6000;

pub const FACES_ABOUT: &str = "Match or compare faces across video clips and still images on-device (opt-in; never sends data off-device; no API key needed).";
pub const FACES_LONG_ABOUT: &str = "On-device face matching across video clips and still images (opt-in).

Use `skywrite faces match <SOURCES>...` to group faces across one or more clips/images into per-run person labels (`p1`, `p2`, ...) with similarity scores. Use `skywrite faces compare <SOURCE_A> <SOURCE_B>` to check whether the same person appears in two specific assets. Use `skywrite faces clear-cache` to delete any opt-in cached face embeddings.

What is computed and where it stays (biometric privacy / Illinois BIPA):
- Skywrite computes 5 facial landmarks (YuNet `ondevice:yunet-2023mar`, 233 KB, MIT) and 128-D face-geometry embeddings (SFace `ondevice:sface-2021dec`, 39 MB, Apache-2.0) solely to measure cosine similarity and assign per-run `p1`, `p2`, ... labels.
- Everything runs 100% on this device with zero network inference, no API key, and no telemetry. Raw embeddings and landmarks are NEVER written to stdout or JSON output.
- By default, landmarks and embeddings stay in memory only for the duration of the command and are NEVER written to disk. Only if you explicitly pass `--cache-face-embeddings` are embeddings stored locally under `<cache>/face-embeddings/` (`~/.cache/skywrite/face-embeddings` or `$SKYWRITE_CACHE_DIR/face-embeddings`, mode 0700/0600).
- Clear cached embeddings anytime with `skywrite faces clear-cache` (add `--cache-dir DIR` if using a custom cache). Remove the downloaded model weights with `skywrite models remove ondevice:sface-2021dec` and `skywrite models remove ondevice:yunet-2023mar`.";

const MATCH_ABOUT: &str = "Group detected faces across one or more video clips or still images into per-run person labels (p1, p2, ...) on-device.";
const MATCH_LONG_ABOUT: &str = "Detect and group faces across one or more video clips and/or still images in a single invocation, producing per-run person labels (`p1`, `p2`, ...) and pairwise/cluster cosine similarity scores. Runs 100% on-device with no vision model and no API key.

How it works:
- Single-frame still images (JPEG, PNG, WebP, etc.) are decoded upright (EXIF rotation applied) as one frame (`source_time: 0.0`, downscaled to fit within 768x768 without upscaling). Multi-frame streams (videos, multi-frame MJPEG, animated images) use video sampling.
- Video clips sample one frame per `--interval SECONDS` (default 1.0 s) or every Nth frame on the source's average-frame-rate grid (`--every N`; for variable-frame-rate clips, prefer `--interval`), upright after display rotation.
- Each face is detected with YuNet (`ondevice:yunet-2023mar`, default `--face-threshold 0.6`), aligned to 112x112 via its 5 landmarks, embedded with SFace (`ondevice:sface-2021dec`), and grouped with UPGMA average-linkage clustering using cosine similarity (default `--match-threshold 0.363`, from OpenCV Zoo SFace LFW evaluation at 0.9940 accuracy; up to 2000 detected faces per run).
- Output attaches `person` (`p1`, `p2`, ..., stable within this run) and `person_similarity` (mean cosine to other faces in the cluster, or `null` for a singleton) to every detected face, plus `people[]` clusters (with `sources`, `face_count`, `mean_similarity`, `min_similarity`, `max_similarity`, `appearances`), `source_pairs[]` (`same_person`, `shared_people`, `max_similarity`), and `cluster_pairs[]`. Raw embeddings are NEVER emitted.

Model download & offline use:
- Pre-fetch both pinned models once with `skywrite models download ondevice:yunet-2023mar` and `skywrite models download ondevice:sface-2021dec`, pass `--yes` on first use when online, or confirm the interactive TTY prompt (each model has its own prompt naming model ID, size, license, pinned URL, and cache path). Check status with `skywrite doctor` (`face_detector`, `face_matcher`). Once cached, matching works completely offline.

Privacy (biometric data / Illinois BIPA):
- All computation stays on-device; nothing is uploaded and no telemetry is sent.
- By default, face embeddings are held only in memory and are NEVER written to disk. Pass `--cache-face-embeddings` only if you explicitly want to cache embeddings in `<cache>/face-embeddings/`. Clear cached embeddings anytime with `skywrite faces clear-cache`.";

const MATCH_AFTER_HELP: &str = "Examples:
  # Group faces across multiple video clips (1 frame/sec default, auto-approving first-use model download)
  skywrite faces match clip1.mp4 clip2.mp4 clip3.mp4 --yes
  # Group faces across still images and clips with custom sampling and threshold
  skywrite faces match portrait.jpg interview_a.mp4 interview_b.mp4 --interval 2 --match-threshold 0.4
  # Offline pre-fetch once, then run without --yes
  skywrite models download ondevice:yunet-2023mar && skywrite models download ondevice:sface-2021dec
  skywrite faces match clip1.mp4 clip2.mp4 -o people.json
  # Opt in to local embedding cache, and clear it afterwards
  skywrite faces match clip1.mp4 clip2.mp4 --cache-face-embeddings
  skywrite faces clear-cache";

const COMPARE_ABOUT: &str = "Compare two video clips or still images on-device to check whether the same person appears in both.";
const COMPARE_LONG_ABOUT: &str = "Compare two specific assets (video clips and/or still images) on-device and report whether the same person appears in both (`same_person`, `best_similarity`, `shared_people`, `matched_face_pairs`), along with per-run `p1`, `p2`, ... person labels, `people[]` clusters, and per-asset face boxes.

Uses YuNet (`ondevice:yunet-2023mar`) + SFace (`ondevice:sface-2021dec`) with L2-normalized cosine similarity (default `--match-threshold 0.363`, OpenCV Zoo SFace LFW evaluation). Still images decode as one upright frame; video clips sample with `--interval` (default 1.0 s) or `--every N`.

Privacy (biometric data / Illinois BIPA):
- 100% on-device; zero network inference, no API key, no telemetry. Raw embeddings are NEVER emitted.
- By default, embeddings stay strictly in memory and are never written to disk. Pass `--cache-face-embeddings` to opt in to local caching under `<cache>/face-embeddings/`, and clear it anytime with `skywrite faces clear-cache`.";

const COMPARE_AFTER_HELP: &str = "Examples:
  # Check if two photos show the same person
  skywrite faces compare photo_a.jpg photo_b.jpg --yes
  # Check if the person in a reference still appears in a video clip
  skywrite faces compare reference.jpg interview.mp4 --interval 1 --yes
  # Compare two clips offline after pre-fetching weights
  skywrite faces compare clip_a.mp4 clip_b.mp4 --match-threshold 0.4 -o compare.json";

const CLEAR_CACHE_ABOUT: &str =
    "Delete opt-in cached face embeddings from the Skywrite cache directory.";
const CLEAR_CACHE_LONG_ABOUT: &str = "Safely delete all cached face embedding files under `<cache>/face-embeddings/` (`~/.cache/skywrite/face-embeddings`, `$XDG_CACHE_HOME/skywrite/face-embeddings`, `$SKYWRITE_CACHE_DIR/face-embeddings`, or `--cache-dir`).

Only files inside `<cache>/face-embeddings/` are removed (symlinks are refused so deletion never leaves the cache directory). Model weights (`ondevice:yunet-2023mar`, `ondevice:sface-2021dec`) are kept; delete weights separately with `skywrite models remove ondevice:sface-2021dec`.";

const CLEAR_CACHE_AFTER_HELP: &str = "Examples:
  skywrite faces clear-cache
  skywrite faces clear-cache --cache-dir /path/to/cache";

#[derive(Subcommand)]
pub enum FacesCommand {
    #[command(
        about = MATCH_ABOUT,
        long_about = MATCH_LONG_ABOUT,
        after_long_help = MATCH_AFTER_HELP
    )]
    Match(MatchArgs),
    #[command(
        about = COMPARE_ABOUT,
        long_about = COMPARE_LONG_ABOUT,
        after_long_help = COMPARE_AFTER_HELP
    )]
    Compare(CompareArgs),
    #[command(
        about = CLEAR_CACHE_ABOUT,
        long_about = CLEAR_CACHE_LONG_ABOUT,
        after_long_help = CLEAR_CACHE_AFTER_HELP
    )]
    ClearCache(ClearCacheArgs),
}

#[derive(Args, Clone)]
pub struct SharedMatchOptions {
    /// Video inputs only: range start in source seconds (ignored for still images).
    #[arg(long, default_value_t = 0.0)]
    pub start: f64,
    /// Video inputs only: range length in seconds; defaults to the rest of each video (ignored for still images).
    #[arg(long)]
    pub duration: Option<f64>,
    /// Video inputs only: sample every Nth frame on the source's average-frame-rate grid instead of --interval (for variable-frame-rate clips, prefer --interval).
    #[arg(long, conflicts_with = "interval")]
    pub every: Option<u32>,
    /// Video inputs only: sample one frame per this many seconds (default 1.0 when neither --interval nor --every is set; ignored for still images).
    #[arg(long)]
    pub interval: Option<f64>,
    /// Minimum YuNet face-detection confidence (0.05..0.99, default 0.6).
    #[arg(long, value_name = "SCORE")]
    pub face_threshold: Option<f32>,
    /// Minimum SFace cosine similarity to group faces as the same person (0.0..1.0, default 0.363 from OpenCV Zoo SFace LFW evaluation).
    #[arg(long, value_name = "SCORE")]
    pub match_threshold: Option<f32>,
    /// Maximum total sampled frames across all inputs in one run (default 600, max 6000).
    #[arg(long, default_value_t = DEFAULT_MAX_FRAMES)]
    pub max_frames: usize,
    /// Auto-approve downloading pinned on-device models (ondevice:yunet-2023mar 233 KB MIT, ondevice:sface-2021dec 39 MB Apache-2.0) on first use without prompting.
    #[arg(long)]
    pub yes: bool,
    /// Explicitly opt in to caching face embeddings on disk under `<cache>/face-embeddings/` (mode 0700/0600). Off by default: without this flag, embeddings stay strictly in memory and are never written to disk. Clear with `skywrite faces clear-cache`.
    #[arg(long)]
    pub cache_face_embeddings: bool,
    /// Shared cache root (overrides SKYWRITE_CACHE_DIR, XDG_CACHE_HOME/skywrite, ~/.cache/skywrite).
    #[arg(long)]
    pub cache_dir: Option<PathBuf>,
    /// Also save the emitted JSON to this file.
    #[arg(short, long)]
    pub output: Option<PathBuf>,
    /// Explicitly permit replacing an existing output file.
    #[arg(long)]
    pub overwrite: bool,
}

#[derive(Args)]
pub struct MatchArgs {
    /// One or more video clips and/or still images (JPEG, PNG, WebP) to match faces across.
    #[arg(required = true, num_args = 1..)]
    pub sources: Vec<PathBuf>,
    #[command(flatten)]
    pub opts: SharedMatchOptions,
}

#[derive(Args)]
pub struct CompareArgs {
    /// First video clip or still image.
    pub source_a: PathBuf,
    /// Second video clip or still image.
    pub source_b: PathBuf,
    #[command(flatten)]
    pub opts: SharedMatchOptions,
}

#[derive(Args)]
pub struct ClearCacheArgs {
    /// Shared cache root containing `face-embeddings/`.
    #[arg(long)]
    pub cache_dir: Option<PathBuf>,
}

pub fn execute(command: FacesCommand) -> Result<Value> {
    match command {
        FacesCommand::Match(args) => run_match(&args.sources, &args.opts, false),
        FacesCommand::Compare(args) => run_match(&[args.source_a, args.source_b], &args.opts, true),
        FacesCommand::ClearCache(args) => {
            face_match::clear_embedding_cache(args.cache_dir.as_deref())
        }
    }
}

struct ExtractedFrame {
    path: PathBuf,
    time: f64,
    frame_tag: String,
}

struct PreparedSource {
    path: PathBuf,
    display: String,
    kind: &'static str,
    sampling: Value,
    source_sha256: Option<String>,
    frames: Vec<ExtractedFrame>,
}

/// Probe up to 2 video packets to establish whether an image-like file is truly
/// a single-frame still image or a multi-frame stream (such as multi-frame raw
/// MJPEG or animated WebP/GIF).
fn classify_is_still_image(info: &media::MediaInfo) -> Result<bool> {
    let image_demuxer = info.format_name.split(',').any(|f| {
        matches!(
            f,
            "image2"
                | "jpeg_pipe"
                | "png_pipe"
                | "webp_pipe"
                | "bmp_pipe"
                | "tiff_pipe"
                | "mjpeg"
                | "gif"
                | "apng"
        )
    });
    if !image_demuxer && imagesize::size(&info.path).is_err() {
        return Ok(false);
    }
    let args = process::args(&[
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-read_intervals",
        "%+#2",
        "-count_packets",
        "-show_entries",
        "stream=nb_read_packets",
        "-of",
        "json",
    ]);
    let out = crate::ffmpeg::probe(&args, &info.path, Duration::from_secs(15), 1024 * 1024)?;
    let raw: Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| anyhow::anyhow!("ffprobe packet count returned invalid JSON: {e}"))?;
    let packets = raw["streams"]
        .as_array()
        .and_then(|s| s.first())
        .and_then(|s| {
            s["nb_read_packets"]
                .as_str()
                .and_then(|v| v.parse::<u64>().ok())
                .or_else(|| s["nb_read_packets"].as_u64())
        })
        .unwrap_or(0);
    Ok(packets == 1)
}

/// Compute target `(width, height)` fitting within `max_side x max_side` while
/// preserving aspect ratio, never upscaling either axis, and never exceeding
/// `max_side` on either axis (including odd sizes and extreme aspect ratios).
fn still_target_dimensions(display_w: u32, display_h: u32, max_side: u32) -> (u32, u32) {
    let w = display_w.max(1);
    let h = display_h.max(1);
    let longest = w.max(h);
    if longest <= max_side {
        return (w, h);
    }
    let scale = max_side as f64 / longest as f64;
    let tw = ((w as f64 * scale).floor() as u32).clamp(1, w.min(max_side));
    let th = ((h as f64 * scale).floor() as u32).clamp(1, h.min(max_side));
    (tw, th)
}

fn video_fit_width(info: &media::MediaInfo) -> u32 {
    let (w, h) = info
        .video()
        .and_then(|v| v.display_size())
        .unwrap_or((16, 9));
    let (tw, _) = still_target_dimensions(w, h, FRAME_FIT);
    // Video frame extraction uses `scale={width}:-2`, which requires even width >= 2.
    (tw & !1).max(2)
}

/// Decode one upright still image fitted within 768x768 (never upscaled) via the
/// shared FFmpeg boundary so EXIF orientation is applied and JPEG/PNG/WebP work.
fn extract_still_frame(info: &media::MediaInfo, out_path: &Path) -> Result<ExtractedFrame> {
    let (display_w, display_h) = info
        .video()
        .and_then(|v| v.display_size())
        .ok_or_else(|| anyhow::anyhow!("still image {} has no dimensions", info.path.display()))?;
    let (tw, th) = still_target_dimensions(display_w, display_h, FRAME_FIT);
    let scale = format!("scale={tw}:{th}");
    let mut args = process::args(&["-hide_banner", "-nostdin", "-loglevel", "error", "-n"]);
    crate::ffmpeg::Input::file(&info.path)?.append(&mut args);
    args.extend(process::args(&[
        "-map",
        "0:v:0",
        "-vf",
        &scale,
        "-frames:v",
        "1",
        "-q:v",
        "3",
    ]));
    args.push(out_path.as_os_str().to_os_string());
    crate::ffmpeg::run(&args, Duration::from_secs(60), 4 * 1024 * 1024)?;
    ensure!(
        out_path.is_file(),
        "failed to decode still image {}",
        info.path.display()
    );
    Ok(ExtractedFrame {
        path: out_path.to_owned(),
        time: 0.0,
        frame_tag: format!("still-fit{FRAME_FIT}-{tw}x{th}-q3"),
    })
}

/// Parse a rational or decimal frame rate string (`"30000/1001"`, `"25/1"`, `"24"`),
/// matching `review::extract_frames`'s `avg_frame_rate` predicate.
fn parse_valid_avg_fps(raw: Option<&str>) -> Option<f64> {
    let s = raw?.trim();
    let fps = if let Some((n, d)) = s.split_once('/') {
        let n = n.trim().parse::<f64>().ok()?;
        let d = d.trim().parse::<f64>().ok()?;
        if d > 0.0 { n / d } else { return None }
    } else {
        s.parse::<f64>().ok()?
    };
    (fps.is_finite() && fps > 0.0).then_some(fps)
}

fn describe_video_sampling(
    every: Option<u32>,
    interval: Option<f64>,
    avg_fps: Option<f64>,
) -> Value {
    match (every, interval) {
        (Some(n), _) => match avg_fps {
            Some(fps) => json!({
                "mode": "every",
                "every": n,
                "grid": "avg_frame_rate",
                "avg_fps": (fps * 1e6).round() / 1e6,
            }),
            None => json!({
                "mode": "every",
                "every": n,
                "grid": "decoded_frame_index",
            }),
        },
        (_, Some(s)) => json!({"mode": "interval", "interval_seconds": s}),
        _ => json!({"mode": "interval", "interval_seconds": DEFAULT_VIDEO_INTERVAL}),
    }
}

/// Bounded frame extraction for multi-frame streams that lack container duration
/// metadata (for example raw `.mjpeg` bitstreams) when the user supplies an
/// explicit `--duration`. Always caps decoded output at `limit` frames and 120 s.
fn extract_unknown_duration_frames(
    info: &media::MediaInfo,
    selection: &FrameSelection,
    dir: &Path,
    limit: usize,
) -> Result<(Vec<ExtractedFrame>, Value)> {
    let FrameSelection {
        start,
        duration,
        every,
        interval,
        width,
    } = *selection;
    ensure!(limit > 0, "frame budget exhausted");
    let (select, sampling) = match (every, interval) {
        (Some(n), None) => {
            ensure!((1..=10_000).contains(&n), "--every must be 1..10000");
            (
                format!("select='not(mod(n\\,{n}))'"),
                json!({"mode": "every", "every": n, "grid": "decoded_frame_index"}),
            )
        }
        (None, Some(s)) => {
            ensure!(s.is_finite() && s > 0.0, "--interval must be positive");
            let bucket_of = |time: &str| format!("floor(({time}+0.000001)/{s:.9})");
            (
                format!(
                    "select='isnan(prev_t)+gt({}\\,{})'",
                    bucket_of("t"),
                    bucket_of("prev_t")
                ),
                json!({"mode": "interval", "interval_seconds": s}),
            )
        }
        _ => bail!("choose --every or --interval, not both"),
    };
    let end = start + duration;
    let mut args = process::args(&["-hide_banner", "-nostdin", "-loglevel", "info", "-n"]);
    crate::ffmpeg::Input::file(&info.path)?.append(&mut args);
    args.extend(process::args(&[
        "-map",
        "0:v:0",
        // Cut off decode at `end` BEFORE `select` (so sparse intervals like
        // `--interval 3600` still stop at `end`), select on the source grid, then
        // trim `start` BEFORE `showinfo` so only emitted JPEGs are logged.
        "-vf",
        &format!("trim=end={end:.9},{select},trim=start={start:.9},showinfo,scale={width}:-2"),
        "-fps_mode",
        "passthrough",
        "-frames:v",
        &(limit + 1).to_string(),
        "-q:v",
        "3",
    ]));
    args.push(dir.join("f%04d.jpg").into_os_string());
    let out = crate::ffmpeg::run(&args, Duration::from_secs(120), 16 * 1024 * 1024)?;
    let log = String::from_utf8_lossy(&out.stderr);
    let mut times: Vec<f64> = Vec::new();
    for line in log
        .lines()
        .filter(|l| l.contains("Parsed_showinfo") && l.contains("pts_time:"))
    {
        if let Some(t) = line
            .split("pts_time:")
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|t| t.is_finite())
        {
            times.push((t * 1e6).round() / 1e6);
        }
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("jpg"))
        .collect();
    files.sort();
    ensure!(
        !files.is_empty(),
        "no frames decoded in requested range from {} (start={start:.3}s, duration={duration:.3}s)",
        info.path.display()
    );
    ensure!(
        files.len() <= limit,
        "sampled frames exceed --max-frames limit ({limit}); narrow --duration, sample less often, or raise --max-frames"
    );
    ensure!(
        times.len() == files.len(),
        "frame timestamp count ({}) did not match extracted frame count ({}) for {}",
        times.len(),
        files.len(),
        info.path.display()
    );
    let frame_tag = format!("fit{FRAME_FIT}-w{width}-q3");
    let frames = files
        .into_iter()
        .zip(times)
        .map(|(path, time)| ExtractedFrame {
            path,
            time,
            frame_tag: frame_tag.clone(),
        })
        .collect();
    Ok((frames, sampling))
}

fn extract_source_frames(
    source: &Path,
    opts: &SharedMatchOptions,
    dir: &Path,
    remaining_budget: usize,
) -> Result<PreparedSource> {
    crate::io::check_plain_file(source)?;
    let info = media::probe_for_timing(source)?;
    ensure!(
        info.has_video(),
        "source {} has no video or image stream",
        info.path.display()
    );
    let display = info.path.display().to_string();
    let source_sha256 = if opts.cache_face_embeddings {
        Some(crate::cache::media_sha256(
            &info.path,
            opts.cache_dir.as_deref(),
        )?)
    } else {
        None
    };

    if classify_is_still_image(&info)? {
        ensure!(
            remaining_budget >= 1,
            "total sampled frames exceed --max-frames {}; narrow ranges, sample less often, or raise --max-frames",
            opts.max_frames
        );
        let frame = extract_still_frame(&info, &dir.join("still.jpg"))?;
        return Ok(PreparedSource {
            path: info.path,
            display,
            kind: "image",
            sampling: json!({"mode": "single_frame"}),
            source_sha256,
            frames: vec![frame],
        });
    }

    ensure!(
        opts.start.is_finite() && opts.start >= 0.0,
        "--start must be finite and nonnegative"
    );
    let duration = match opts.duration {
        Some(d) => {
            ensure!(d.is_finite() && d > 0.0, "--duration must be positive");
            d
        }
        None => {
            ensure!(
                info.duration > 0.0,
                "multi-frame stream {} has no container duration metadata; remux it (for example to MP4) or pass --duration",
                info.path.display()
            );
            let rem = info.duration - opts.start;
            ensure!(
                rem > 0.0,
                "--start ({:.3}s) is at or past end of {} ({:.3}s)",
                opts.start,
                info.path.display(),
                info.duration
            );
            rem
        }
    };
    let (every, interval) = match (opts.every, opts.interval) {
        (Some(n), None) => (Some(n), None),
        (None, Some(s)) => (None, Some(s)),
        (None, None) => (None, Some(DEFAULT_VIDEO_INTERVAL)),
        (Some(_), Some(_)) => bail!("choose --every or --interval, not both"),
    };
    let width = video_fit_width(&info);
    let selection = FrameSelection {
        start: opts.start,
        duration,
        every,
        interval,
        width,
    };
    let (frames, sampling) = if info.duration <= 0.0 {
        extract_unknown_duration_frames(&info, &selection, dir, remaining_budget)?
    } else {
        let extracted = review::extract_frames(&info, &selection, dir, remaining_budget)?;
        let frame_tag = format!("fit{FRAME_FIT}-w{width}-q3");
        let frames = extracted
            .into_iter()
            .map(|f| ExtractedFrame {
                path: f.path,
                time: f.time,
                frame_tag: frame_tag.clone(),
            })
            .collect();
        let avg_fps = info
            .video()
            .and_then(|v| parse_valid_avg_fps(v.avg_frame_rate.as_deref()));
        let sampling = describe_video_sampling(every, interval, avg_fps);
        (frames, sampling)
    };
    Ok(PreparedSource {
        path: info.path,
        display,
        kind: "video",
        sampling,
        source_sha256,
        frames,
    })
}

fn prepare_models(yes: bool, cache_dir: Option<&Path>) -> Result<(FaceDetector, FaceMatcher)> {
    let detector = match face_detect::prepare(DetectorMode::On, yes, cache_dir)? {
        PreparedDetector::Ready(d) => d,
        PreparedDetector::Unavailable { message, .. } => bail!("{message}"),
        PreparedDetector::Off => unreachable!("DetectorMode::On never returns Off"),
    };
    let matcher = face_match::prepare(yes, cache_dir)?;
    Ok((detector, matcher))
}

fn run_match(sources: &[PathBuf], opts: &SharedMatchOptions, compare_mode: bool) -> Result<Value> {
    ensure!(
        !sources.is_empty(),
        "provide at least one media source (video clip or still image)"
    );
    ensure!(
        (1..=HARD_MAX_FRAMES).contains(&opts.max_frames),
        "--max-frames must be 1..{HARD_MAX_FRAMES}"
    );
    ensure!(
        sources.len() <= opts.max_frames,
        "{} sources exceed --max-frames {} (at least one frame per source)",
        sources.len(),
        opts.max_frames
    );
    ensure!(
        opts.start.is_finite() && opts.start >= 0.0,
        "--start must be finite and nonnegative"
    );
    if let Some(d) = opts.duration {
        ensure!(d.is_finite() && d > 0.0, "--duration must be positive");
    }
    if let Some(s) = opts.interval {
        ensure!(
            s.is_finite() && s > 0.0,
            "--interval must be finite and positive"
        );
    }
    if let Some(n) = opts.every {
        ensure!(n >= 1, "--every must be at least 1");
    }
    ensure!(
        !(opts.every.is_some() && opts.interval.is_some()),
        "choose --every or --interval, not both"
    );
    let face_threshold =
        face_detect::validate_threshold(opts.face_threshold.unwrap_or(DEFAULT_SCORE_THRESHOLD))?;
    let match_threshold = face_match::validate_threshold(
        opts.match_threshold.unwrap_or(DEFAULT_SIMILARITY_THRESHOLD),
    )?;
    if let Some(output) = &opts.output {
        crate::io::protect_inputs(output, sources)?;
        ensure!(
            opts.overwrite || !output.exists(),
            "output already exists; pass --overwrite"
        );
    }

    // Validate and extract inputs BEFORE prompting/downloading any model weights
    // so bad paths, invalid flags, or oversized runs fail fast without network.
    let temp = tempfile::Builder::new()
        .prefix("skywrite-faces-")
        .tempdir()?;
    let mut prepared_sources = Vec::with_capacity(sources.len());
    let mut total_frames = 0usize;
    for (si, source) in sources.iter().enumerate() {
        let remaining = opts.max_frames.saturating_sub(total_frames);
        ensure!(
            remaining > 0,
            "total sampled frames exceed --max-frames {}; narrow ranges, sample less often, or raise --max-frames",
            opts.max_frames
        );
        let sub = temp.path().join(format!("s{si:04}"));
        std::fs::create_dir(&sub)?;
        let prepared = extract_source_frames(source, opts, &sub, remaining)?;
        total_frames += prepared.frames.len();
        prepared_sources.push(prepared);
    }

    let (detector, matcher) = prepare_models(opts.yes, opts.cache_dir.as_deref())?;

    let mut source_labels: Vec<String> = Vec::with_capacity(prepared_sources.len());
    let mut all_faces: Vec<MatchFaceInput> = Vec::new();
    // Map (source_index, frame_index) -> Vec<(DetectedFace, global_face_index)>
    let mut frame_faces: Vec<Vec<Vec<(DetectedFace, usize)>>> =
        Vec::with_capacity(prepared_sources.len());
    let mut cache_hits = 0usize;
    let mut cache_misses = 0usize;

    for (si, src) in prepared_sources.iter().enumerate() {
        source_labels.push(src.display.clone());
        let mut per_source_frames = Vec::with_capacity(src.frames.len());
        for (fi, frame) in src.frames.iter().enumerate() {
            let cached = if opts.cache_face_embeddings {
                src.source_sha256.as_deref().and_then(|sha| {
                    let key = face_match::embedding_cache_key(
                        sha,
                        frame.time,
                        &frame.frame_tag,
                        face_threshold,
                    );
                    face_match::read_cached_embeddings(opts.cache_dir.as_deref(), &key, sha)
                })
            } else {
                None
            };

            let detected_and_embedded: Vec<(DetectedFace, FaceEmbedding)> = match cached {
                Some(entries) => {
                    ensure!(
                        all_faces.len() + entries.len() <= MAX_MATCH_FACES,
                        "detected faces ({}) exceed face matching limit ({MAX_MATCH_FACES}); sample less often (--interval), narrow --duration, or split across fewer inputs",
                        all_faces.len() + entries.len()
                    );
                    cache_hits += 1;
                    entries
                }
                None => {
                    if opts.cache_face_embeddings {
                        cache_misses += 1;
                    }
                    let bytes = std::fs::read(&frame.path)?;
                    let (w, h, rgb) = face_detect::decode_image_rgb(&bytes)?;
                    let with_kps = detector.detect_rgb_with_landmarks(
                        w,
                        h,
                        &rgb,
                        face_threshold,
                        DEFAULT_NMS_THRESHOLD,
                    )?;
                    ensure!(
                        all_faces.len() + with_kps.len() <= MAX_MATCH_FACES,
                        "detected faces ({}) exceed face matching limit ({MAX_MATCH_FACES}); sample less often (--interval), narrow --duration, or split across fewer inputs",
                        all_faces.len() + with_kps.len()
                    );
                    let mut pairs = Vec::with_capacity(with_kps.len());
                    for item in with_kps {
                        let emb = matcher.embed_face(&rgb, w, h, &item.landmarks_px)?;
                        pairs.push((item.face, emb));
                    }
                    if opts.cache_face_embeddings
                        && let Some(sha) = src.source_sha256.as_deref()
                    {
                        let key = face_match::embedding_cache_key(
                            sha,
                            frame.time,
                            &frame.frame_tag,
                            face_threshold,
                        );
                        face_match::write_cached_embeddings(
                            opts.cache_dir.as_deref(),
                            &key,
                            sha,
                            frame.time,
                            &pairs,
                        )?;
                    }
                    pairs
                }
            };

            let mut frame_entries = Vec::with_capacity(detected_and_embedded.len());
            for (face_index, (face, embedding)) in detected_and_embedded.into_iter().enumerate() {
                let global_idx = all_faces.len();
                all_faces.push(MatchFaceInput {
                    source_index: si,
                    source: src.display.clone(),
                    frame_index: fi,
                    source_time: frame.time,
                    face_index,
                    bbox: face.bbox,
                    confidence: face.confidence,
                    embedding,
                });
                frame_entries.push((face, global_idx));
            }
            per_source_frames.push(frame_entries);
        }
        frame_faces.push(per_source_frames);
    }

    let clustering: ClusteringResult =
        face_match::cluster_faces(&all_faces, &source_labels, match_threshold)?;

    let mut sources_json = Vec::with_capacity(prepared_sources.len());
    for (si, src) in prepared_sources.iter().enumerate() {
        let mut frames_json = Vec::with_capacity(src.frames.len());
        for (fi, frame) in src.frames.iter().enumerate() {
            let faces_json: Vec<Value> = frame_faces[si][fi]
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
            frames_json.push(json!({
                "frame_index": fi,
                "source_time": frame.time,
                "faces": faces_json,
            }));
        }
        sources_json.push(json!({
            "source_index": si,
            "source": src.path,
            "kind": src.kind,
            "sampling": src.sampling,
            "frame_count": src.frames.len(),
            "frames": frames_json,
        }));
    }

    let embedding_cache_dir = if opts.cache_face_embeddings {
        Some(face_match::embedding_cache_dir(opts.cache_dir.as_deref())?)
    } else {
        None
    };
    let privacy = json!({
        "on_device_only": true,
        "embeddings_emitted": false,
        "embeddings_cached_to_disk": opts.cache_face_embeddings,
        "embedding_cache_dir": embedding_cache_dir,
        "embedding_cache_hits": if opts.cache_face_embeddings { json!(cache_hits) } else { Value::Null },
        "embedding_cache_misses": if opts.cache_face_embeddings { json!(cache_misses) } else { Value::Null },
        "clear_cache_command": "skywrite faces clear-cache",
    });
    let detector_json = json!({
        "model": ondevice::reference(ondevice::face_detector_spec()),
        "detector_version": DETECTOR_VERSION,
        "score_threshold": face_match::json_threshold(face_threshold),
        "nms_threshold": face_match::json_threshold(DEFAULT_NMS_THRESHOLD),
    });
    let matcher_json = json!({
        "model": ondevice::reference(ondevice::face_matcher_spec()),
        "matcher_version": MATCHER_VERSION,
        "metric": clustering.metric,
        "threshold": clustering.threshold,
        "method": clustering.method,
    });
    let notes = vec![
        "Face detection (YuNet) and face matching (SFace) ran 100% on-device with zero network inference and no API key.",
        "Person labels (p1, p2, ...) are stable only within this invocation; raw face embeddings and landmarks are never emitted.",
        if opts.cache_face_embeddings {
            "Opt-in face embedding cache was enabled (--cache-face-embeddings) under <cache>/face-embeddings/; clear anytime with `skywrite faces clear-cache`."
        } else {
            "No face embeddings were written to disk (in-memory only; pass --cache-face-embeddings only if you explicitly want local caching)."
        },
    ];

    let value = if compare_mode {
        let pair = clustering.source_pairs.first();
        json!({
            "version": 1,
            "same_person": pair.is_some_and(|p| p.same_person),
            "best_similarity": pair.and_then(|p| p.max_similarity),
            "shared_people": pair.map(|p| p.shared_people.clone()).unwrap_or_default(),
            "matched_face_pairs": pair.map_or(0, |p| p.matched_face_pairs),
            "metric": clustering.metric,
            "threshold": clustering.threshold,
            "detector": detector_json,
            "matcher": matcher_json,
            "privacy": privacy,
            "counts": {
                "sources": prepared_sources.len(),
                "frames": total_frames,
                "faces": clustering.face_count,
                "people": clustering.person_count,
            },
            "sources": sources_json,
            "people": clustering.people,
            "cluster_pairs": clustering.cluster_pairs,
            "cluster_pairs_truncated": clustering.cluster_pairs_truncated,
            "notes": notes,
        })
    } else {
        json!({
            "version": 1,
            "detector": detector_json,
            "matcher": matcher_json,
            "privacy": privacy,
            "counts": {
                "sources": prepared_sources.len(),
                "frames": total_frames,
                "faces": clustering.face_count,
                "people": clustering.person_count,
            },
            "sources": sources_json,
            "people": clustering.people,
            "source_pairs": clustering.source_pairs,
            "source_pairs_truncated": clustering.source_pairs_truncated,
            "cluster_pairs": clustering.cluster_pairs,
            "cluster_pairs_truncated": clustering.cluster_pairs_truncated,
            "notes": notes,
        })
    };

    if let Some(output) = &opts.output {
        crate::io::write_json(output, &value, opts.overwrite)?;
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct TestCli {
        #[command(subcommand)]
        cmd: FacesCommand,
    }

    #[test]
    fn faces_cli_parses_match_compare_and_clear_cache() {
        let m = TestCli::try_parse_from([
            "faces",
            "match",
            "a.mp4",
            "b.jpg",
            "--interval",
            "2",
            "--match-threshold",
            "0.4",
            "--yes",
        ])
        .unwrap();
        match m.cmd {
            FacesCommand::Match(args) => {
                assert_eq!(args.sources.len(), 2);
                assert_eq!(args.opts.interval, Some(2.0));
                assert_eq!(args.opts.match_threshold, Some(0.4));
                assert!(args.opts.yes);
                assert!(!args.opts.cache_face_embeddings);
            }
            _ => panic!("expected Match"),
        }

        let c = TestCli::try_parse_from([
            "faces",
            "compare",
            "a.jpg",
            "b.mp4",
            "--cache-face-embeddings",
        ])
        .unwrap();
        match c.cmd {
            FacesCommand::Compare(args) => {
                assert_eq!(args.source_a, PathBuf::from("a.jpg"));
                assert_eq!(args.source_b, PathBuf::from("b.mp4"));
                assert!(args.opts.cache_face_embeddings);
            }
            _ => panic!("expected Compare"),
        }

        let cl =
            TestCli::try_parse_from(["faces", "clear-cache", "--cache-dir", "/tmp/c"]).unwrap();
        match cl.cmd {
            FacesCommand::ClearCache(args) => {
                assert_eq!(args.cache_dir, Some(PathBuf::from("/tmp/c")));
            }
            _ => panic!("expected ClearCache"),
        }
    }

    #[test]
    fn clear_cache_executes_safely_on_empty_dir() {
        let dir = tempfile::tempdir().unwrap();
        let res = execute(FacesCommand::ClearCache(ClearCacheArgs {
            cache_dir: Some(dir.path().to_owned()),
        }))
        .unwrap();
        assert_eq!(res["cleared"], true);
        assert_eq!(res["removed_files"], 0);
        assert_eq!(
            res["cache_dir"],
            json!(dir.path().join(face_match::EMBEDDING_CACHE_DIR))
        );
    }

    #[test]
    fn still_target_dimensions_never_upscales_and_bounds_both_axes() {
        assert_eq!(still_target_dimensions(321, 241, 768), (321, 241));
        assert_eq!(still_target_dimensions(100, 80, 768), (100, 80));
        assert_eq!(still_target_dimensions(4000, 3000, 768), (768, 576));
        assert_eq!(still_target_dimensions(3000, 4000, 768), (576, 768));
        // Narrow images must not exceed max_side on either axis or upscale narrow axis.
        let (tw, th) = still_target_dimensions(1, 1000, 768);
        assert_eq!((tw, th), (1, 768));
        let (tw2, th2) = still_target_dimensions(1000, 1, 768);
        assert_eq!((tw2, th2), (768, 1));
    }

    #[test]
    fn classify_is_still_image_distinguishes_odd_still_from_multiframe_mjpeg() {
        let dir = tempfile::tempdir().unwrap();
        let still = dir.path().join("single_odd.png");
        let multi = dir.path().join("multi.mjpeg");
        // Single-frame RGB24 PNG with genuine odd dimensions (321x241) across ALL FFmpeg
        // builds (5.1..9.1): generate even source inside lavfi, convert to rgb24, then crop.
        let st = std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=blue:s=322x242:d=0.04,format=rgb24,crop=321:241:0:0",
                "-frames:v",
                "1",
            ])
            .arg(&still)
            .status()
            .unwrap();
        assert!(st.success());
        let src_dim = imagesize::size(&still).unwrap();
        assert_eq!(
            (src_dim.width, src_dim.height),
            (321, 241),
            "test fixture itself must have odd 321x241 dimensions"
        );
        let still_info = media::probe_for_timing(&still).unwrap();
        assert!(classify_is_still_image(&still_info).unwrap());

        // Decoded still frame must preserve 321x241 (never upscaling to 322).
        let out_still = dir.path().join("decoded.jpg");
        extract_still_frame(&still_info, &out_still).unwrap();
        let dim = imagesize::size(&out_still).unwrap();
        assert_eq!((dim.width, dim.height), (321, 241));

        // 60-frame raw MJPEG stream (~2.4 s at FFmpeg's default 25 fps raw MJPEG demuxer rate)
        // must NOT be misclassified as a single still image.
        let st2 = std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=red:s=160x120:r=25:d=2.4",
                "-frames:v",
                "60",
                "-f",
                "mjpeg",
            ])
            .arg(&multi)
            .status()
            .unwrap();
        assert!(st2.success());
        let multi_info = media::probe_for_timing(&multi).unwrap();
        assert!(
            !classify_is_still_image(&multi_info).unwrap(),
            "multi-frame raw MJPEG must not be treated as a single still image"
        );

        // Without --duration, unknown-duration raw MJPEG fails clearly instead of reading 1 frame.
        let opts_base = SharedMatchOptions {
            start: 0.0,
            duration: None,
            every: None,
            interval: None,
            face_threshold: None,
            match_threshold: None,
            max_frames: 100,
            yes: false,
            cache_face_embeddings: false,
            cache_dir: None,
            output: None,
            overwrite: false,
        };
        let no_dur_dir = dir.path().join("mjpeg_nodur");
        std::fs::create_dir(&no_dur_dir).unwrap();
        let err = extract_source_frames(&multi, &opts_base, &no_dur_dir, 100)
            .err()
            .expect("unknown-duration multi-frame MJPEG without --duration should error");
        assert!(err.to_string().contains("--duration"), "{err}");

        // Default interval (1.0 s) on 2.4 s raw MJPEG must yield 3 bucketed frames (not 1!).
        let mut opts_default_interval = opts_base.clone();
        opts_default_interval.duration = Some(2.4);
        let int_dir = dir.path().join("mjpeg_int_default");
        std::fs::create_dir(&int_dir).unwrap();
        let prep_int =
            extract_source_frames(&multi, &opts_default_interval, &int_dir, 100).unwrap();
        assert_eq!(prep_int.kind, "video");
        assert_eq!(
            prep_int.frames.len(),
            3,
            "expected 3 frames at 1.0s interval"
        );
        let full_times: Vec<f64> = prep_int.frames.iter().map(|f| f.time).collect();
        assert_eq!(full_times, vec![0.0, 1.0, 2.0]);
        assert_eq!(prep_int.sampling["mode"], "interval");

        // Nonzero `--start 0.5 --duration 1.6 --interval 1.0` must report true source
        // timestamps [1.0, 2.0] (never shifted to 0.5) and match overlapping cache keys.
        let mut opts_offset = opts_base.clone();
        opts_offset.start = 0.5;
        opts_offset.duration = Some(1.6);
        let off_dir = dir.path().join("mjpeg_int_offset");
        std::fs::create_dir(&off_dir).unwrap();
        let prep_off = extract_source_frames(&multi, &opts_offset, &off_dir, 100).unwrap();
        let off_times: Vec<f64> = prep_off.frames.iter().map(|f| f.time).collect();
        assert_eq!(off_times, vec![1.0, 2.0]);
        assert_eq!(
            face_match::embedding_cache_key(
                "abc",
                prep_off.frames[0].time,
                &prep_off.frames[0].frame_tag,
                0.6
            ),
            face_match::embedding_cache_key(
                "abc",
                prep_int.frames[1].time,
                &prep_int.frames[1].frame_tag,
                0.6
            ),
            "overlapping nonzero-start range must produce identical embedding cache keys"
        );

        // Explicit 0.5 s interval on 2.4 s raw MJPEG yields 5 bucketed frames.
        let mut opts_half = opts_base.clone();
        opts_half.duration = Some(2.4);
        opts_half.interval = Some(0.5);
        let half_dir = dir.path().join("mjpeg_int_half");
        std::fs::create_dir(&half_dir).unwrap();
        let prep_half = extract_source_frames(&multi, &opts_half, &half_dir, 100).unwrap();
        assert_eq!(
            prep_half.frames.len(),
            5,
            "expected 5 frames at 0.5s interval"
        );

        // `--every 20` on 60 frames yields 3 frames with decoded_frame_index provenance.
        let mut opts_every = opts_base.clone();
        opts_every.duration = Some(2.4);
        opts_every.every = Some(20);
        let every_dir = dir.path().join("mjpeg_every");
        std::fs::create_dir(&every_dir).unwrap();
        let prep_every = extract_source_frames(&multi, &opts_every, &every_dir, 100).unwrap();
        assert_eq!(prep_every.frames.len(), 3);
        assert_eq!(prep_every.sampling["grid"], "decoded_frame_index");

        // Sparse sampling (`--duration 1.0 --interval 3600`) must terminate cleanly at
        // `end` (via leading `trim=end`) and return the single frame at 0.0 s.
        let mut opts_sparse = opts_base.clone();
        opts_sparse.duration = Some(1.0);
        opts_sparse.interval = Some(3600.0);
        let sparse_dir = dir.path().join("mjpeg_sparse");
        std::fs::create_dir(&sparse_dir).unwrap();
        let prep_sparse = extract_source_frames(&multi, &opts_sparse, &sparse_dir, 100).unwrap();
        assert_eq!(prep_sparse.frames.len(), 1);
        assert_eq!(prep_sparse.frames[0].time, 0.0);

        // Past-EOF range on unknown-duration stream must fail (empty extraction rejected)
        // BEFORE model preparation.
        let mut opts_eof = opts_base;
        opts_eof.start = 10.0;
        opts_eof.duration = Some(1.0);
        let eof_err = run_match(&[multi], &opts_eof, false)
            .expect_err("past-EOF unknown-duration extraction must fail before model loading");
        assert!(
            eof_err.to_string().contains("no frames decoded"),
            "{eof_err}"
        );
    }

    #[test]
    fn sampling_provenance_distinguishes_avg_rate_and_missing_rate_fallback() {
        assert_eq!(
            parse_valid_avg_fps(Some("30000/1001")).map(|f| f.round()),
            Some(30.0)
        );
        assert_eq!(parse_valid_avg_fps(Some("0/0")), None);
        assert_eq!(parse_valid_avg_fps(Some("N/A")), None);
        assert_eq!(parse_valid_avg_fps(None), None);

        let with_rate = describe_video_sampling(Some(10), None, Some(29.97));
        assert_eq!(with_rate["mode"], "every");
        assert_eq!(with_rate["grid"], "avg_frame_rate");
        assert_eq!(with_rate["avg_fps"], json!(29.97));

        let fallback = describe_video_sampling(Some(10), None, None);
        assert_eq!(fallback["mode"], "every");
        assert_eq!(fallback["grid"], "decoded_frame_index");
        assert!(fallback.get("avg_fps").is_none());
    }

    #[test]
    fn extract_still_frame_bounds_extreme_aspect_ratio() {
        let dir = tempfile::tempdir().unwrap();
        let narrow = dir.path().join("narrow.png");
        let st = std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=green:s=4x1000:d=0.04",
                "-frames:v",
                "1",
            ])
            .arg(&narrow)
            .status()
            .unwrap();
        assert!(st.success());
        let info = media::probe_for_timing(&narrow).unwrap();
        assert!(classify_is_still_image(&info).unwrap());
        let out = dir.path().join("narrow_out.jpg");
        extract_still_frame(&info, &out).unwrap();
        let dim = imagesize::size(&out).unwrap();
        assert!(dim.width <= 4 && dim.height <= 768, "{dim:?}");
    }
}
