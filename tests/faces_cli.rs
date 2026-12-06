//! Integration tests for `skywrite faces match|compare|clear-cache`.
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

struct TestEnv {
    dir: tempfile::TempDir,
}

impl TestEnv {
    fn new() -> Self {
        Self {
            dir: tempfile::tempdir().unwrap(),
        }
    }

    fn home(&self) -> PathBuf {
        self.dir.path().join("home")
    }

    fn cache(&self) -> PathBuf {
        self.dir.path().join("cache")
    }

    fn run(&self, args: &[&str]) -> std::process::Output {
        Command::new(env!("CARGO_BIN_EXE_skywrite"))
            .args(args)
            .env("SKYWRITE_HOME", self.home())
            .env("SKYWRITE_CACHE_DIR", self.cache())
            .stdin(Stdio::null())
            .output()
            .unwrap()
    }

    fn ok(&self, args: &[&str]) -> Value {
        let out = self.run(args);
        assert!(
            out.status.success(),
            "args={args:?}\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }

    fn fail(&self, args: &[&str]) -> String {
        let out = self.run(args);
        assert!(
            !out.status.success(),
            "expected failure for {args:?}, got stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let parsed: Value = serde_json::from_slice(&out.stderr).unwrap_or_else(|_| {
            panic!(
                "expected JSON error on stderr, got stdout={} stderr={}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            )
        });
        parsed["error"]["message"]
            .as_str()
            .unwrap_or_else(|| panic!("missing error.message in {parsed}"))
            .to_owned()
    }
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/faces")
        .join(name)
}

fn make_clip_from_image(img: &Path, out: &Path) {
    let status = Command::new("ffmpeg")
        .args(["-v", "error", "-loop", "1", "-i"])
        .arg(img)
        .args(["-t", "1", "-r", "30", "-pix_fmt", "yuv420p"])
        .arg(out)
        .status()
        .unwrap();
    assert!(status.success(), "ffmpeg failed for {}", img.display());
}

fn assert_no_raw_biometric_fields(value: &Value) {
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                assert_ne!(k, "embedding", "raw embedding leaked in JSON");
                assert_ne!(k, "embeddings", "raw embeddings leaked in JSON");
                assert_ne!(k, "vector", "raw vector leaked in JSON");
                assert_ne!(k, "landmarks", "raw landmarks leaked in JSON");
                assert_ne!(k, "landmarks_px", "raw landmarks_px leaked in JSON");
                assert_no_raw_biometric_fields(v);
            }
        }
        Value::Array(items) => {
            assert!(
                items.len() != 128 || !items.iter().all(|v| v.is_number()),
                "found 128-element numeric array in output JSON"
            );
            for item in items {
                assert_no_raw_biometric_fields(item);
            }
        }
        _ => {}
    }
}

#[test]
fn faces_match_fails_noninteractively_without_weights_and_writes_no_embedding_cache() {
    let env = TestEnv::new();
    let img = fixture("ami_closeup_face.jpg");
    let err = env.fail(&["faces", "match", img.to_str().unwrap()]);
    assert!(
        err.contains("ondevice:yunet-2023mar") && err.contains("skywrite models download"),
        "{err}"
    );
    assert!(
        !env.cache().join("face-embeddings").exists(),
        "must never create face-embeddings dir without opt-in"
    );
}

#[test]
fn faces_match_refuses_tampered_sface_weights_even_with_yes() {
    let env = TestEnv::new();
    let yunet = skywrite::ondevice::face_detector_spec();
    let yunet_path = env.cache().join("ondevice").join(yunet.id).join(yunet.file);
    std::fs::create_dir_all(yunet_path.parent().unwrap()).unwrap();
    std::fs::write(&yunet_path, b"corrupt yunet bytes").unwrap();

    let img = fixture("ami_closeup_face.jpg");
    let err = env.fail(&["faces", "match", img.to_str().unwrap(), "--yes"]);
    assert!(
        err.contains("pinned size")
            || err.contains("SHA-256")
            || err.contains("corrupt")
            || err.contains("mismatch"),
        "{err}"
    );
    assert!(!env.cache().join("face-embeddings").exists());
}

#[test]
fn faces_match_validates_thresholds_sampling_and_output_protection() {
    let env = TestEnv::new();
    let img = fixture("ami_closeup_face.jpg");
    let img_str = img.to_str().unwrap();

    let err = env.fail(&["faces", "match", img_str, "--match-threshold", "1.5"]);
    assert!(err.contains("threshold"), "{err}");

    let err = env.fail(&["faces", "match", img_str, "--face-threshold", "0.0"]);
    assert!(err.contains("threshold"), "{err}");

    let err = env.fail(&["faces", "match", img_str, "--interval", "0"]);
    assert!(err.contains("--interval"), "{err}");

    let err = env.fail(&["faces", "match", img_str, "--every", "0"]);
    assert!(err.contains("--every"), "{err}");

    let err = env.fail(&["faces", "match", img_str, "--max-frames", "0"]);
    assert!(err.contains("--max-frames"), "{err}");

    // Refuses to overwrite an existing output file without --overwrite.
    let existing = env.dir.path().join("out.json");
    std::fs::write(&existing, "{}").unwrap();
    let err = env.fail(&["faces", "match", img_str, "-o", existing.to_str().unwrap()]);
    assert!(err.contains("--overwrite"), "{err}");

    // Refuses to overwrite an input file.
    let copy_img = env.dir.path().join("in.jpg");
    std::fs::copy(&img, &copy_img).unwrap();
    let err = env.fail(&[
        "faces",
        "match",
        copy_img.to_str().unwrap(),
        "-o",
        copy_img.to_str().unwrap(),
        "--overwrite",
    ]);
    assert!(err.contains("input") || err.contains("same"), "{err}");
}

#[test]
fn faces_clear_cache_handles_empty_populated_and_refuses_symlinks() {
    let env = TestEnv::new();

    // Empty cache: succeeds cleanly with removed_files == 0.
    let empty = env.ok(&["faces", "clear-cache"]);
    assert_eq!(empty["cleared"], true);
    assert_eq!(empty["removed_files"], 0);

    // Populated cache (mode 0700): removes regular files and the face-embeddings directory.
    let emb_dir = env.cache().join("face-embeddings");
    std::fs::create_dir_all(&emb_dir).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&emb_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    std::fs::write(emb_dir.join("deadbeef.json"), "{}").unwrap();
    std::fs::write(emb_dir.join("cafebabe.json"), "{}").unwrap();
    let cleared = env.ok(&["faces", "clear-cache"]);
    assert_eq!(cleared["cleared"], true);
    assert_eq!(cleared["removed_files"], 2);
    assert!(!emb_dir.exists());

    // Symlinked face-embeddings directory is refused without touching target.
    let outside = env.dir.path().join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    let sentinel = outside.join("keep.txt");
    std::fs::write(&sentinel, "do not delete").unwrap();
    std::os::unix::fs::symlink(&outside, &emb_dir).unwrap();
    let err = env.fail(&["faces", "clear-cache"]);
    assert!(err.contains("symlink"), "{err}");
    assert!(sentinel.exists(), "symlink target must not be modified");
}

fn seed_live_weights(env: &TestEnv) {
    let Ok(src_cache) = std::env::var("SKYWRITE_TEST_FACE_MATCH_CACHE") else {
        panic!("set SKYWRITE_TEST_FACE_MATCH_CACHE to a cache dir holding YuNet + SFace weights");
    };
    for spec in [
        skywrite::ondevice::face_detector_spec(),
        skywrite::ondevice::face_matcher_spec(),
    ] {
        let src = Path::new(&src_cache)
            .join("ondevice")
            .join(spec.id)
            .join(spec.file);
        let dst = env.cache().join("ondevice").join(spec.id).join(spec.file);
        std::fs::create_dir_all(dst.parent().unwrap()).unwrap();
        std::fs::copy(&src, &dst)
            .unwrap_or_else(|e| panic!("failed to copy {}: {e}", src.display()));
    }
}

#[test]
#[ignore = "requires SKYWRITE_TEST_FACE_MATCH_CACHE with pinned YuNet + SFace weights"]
fn live_faces_match_and_compare_group_cc_fixtures_and_enforce_privacy() {
    let env = TestEnv::new();
    seed_live_weights(&env);

    let s1a = fixture("ami_closeup_face.jpg");
    let s1b = fixture("ami_closeup1_b.jpg");
    let s2a = fixture("ami_closeup2_a.jpg");
    let s2b = fixture("ami_closeup2_b.jpg");

    // 1. `faces match` on all 4 CC BY 4.0 still images (default: NO disk embedding cache).
    let out_file = env.dir.path().join("match-stills.json");
    let matched = env.ok(&[
        "faces",
        "match",
        s1a.to_str().unwrap(),
        s1b.to_str().unwrap(),
        s2a.to_str().unwrap(),
        s2b.to_str().unwrap(),
        "-o",
        out_file.to_str().unwrap(),
    ]);
    assert_no_raw_biometric_fields(&matched);
    assert!(out_file.is_file());
    assert_eq!(matched["counts"]["sources"], 4);
    assert_eq!(matched["counts"]["faces"], 4);
    assert_eq!(matched["counts"]["people"], 2, "{matched}");
    assert_eq!(matched["privacy"]["on_device_only"], true);
    assert_eq!(matched["privacy"]["embeddings_emitted"], false);
    assert_eq!(matched["privacy"]["embeddings_cached_to_disk"], false);
    assert!(
        !env.cache().join("face-embeddings").exists(),
        "must not write face-embeddings without --cache-face-embeddings"
    );

    let p_s1a = matched["sources"][0]["frames"][0]["faces"][0]["person"]
        .as_str()
        .unwrap();
    let p_s1b = matched["sources"][1]["frames"][0]["faces"][0]["person"]
        .as_str()
        .unwrap();
    let p_s2a = matched["sources"][2]["frames"][0]["faces"][0]["person"]
        .as_str()
        .unwrap();
    let p_s2b = matched["sources"][3]["frames"][0]["faces"][0]["person"]
        .as_str()
        .unwrap();
    assert_eq!(p_s1a, p_s1b, "Speaker 1 stills must share one person label");
    assert_eq!(p_s2a, p_s2b, "Speaker 2 stills must share one person label");
    assert_ne!(p_s1a, p_s2a, "Different speakers must get distinct labels");

    // 2. `faces compare` same-person vs different-person stills.
    let same = env.ok(&[
        "faces",
        "compare",
        s1a.to_str().unwrap(),
        s1b.to_str().unwrap(),
    ]);
    assert_no_raw_biometric_fields(&same);
    assert_eq!(same["same_person"], true, "{same}");
    assert!(same["best_similarity"].as_f64().unwrap() > 0.363, "{same}");
    assert_eq!(same["shared_people"], json!(["p1"]));

    let diff = env.ok(&[
        "faces",
        "compare",
        s1a.to_str().unwrap(),
        s2a.to_str().unwrap(),
    ]);
    assert_no_raw_biometric_fields(&diff);
    assert_eq!(diff["same_person"], false, "{diff}");
    assert!(diff["best_similarity"].as_f64().unwrap() < 0.363, "{diff}");
    assert_eq!(diff["shared_people"], json!([]));

    // 3. `faces match` across generated MP4 video clips + still image in one run.
    let clip1a = env.dir.path().join("clip_s1a.mp4");
    let clip1b = env.dir.path().join("clip_s1b.mp4");
    let clip2a = env.dir.path().join("clip_s2a.mp4");
    make_clip_from_image(&s1a, &clip1a);
    make_clip_from_image(&s1b, &clip1b);
    make_clip_from_image(&s2a, &clip2a);

    let clips_match = env.ok(&[
        "faces",
        "match",
        clip1a.to_str().unwrap(),
        clip1b.to_str().unwrap(),
        clip2a.to_str().unwrap(),
        "--every",
        "30",
    ]);
    assert_no_raw_biometric_fields(&clips_match);
    assert_eq!(clips_match["counts"]["sources"], 3);
    assert_eq!(clips_match["counts"]["people"], 2, "{clips_match}");
    assert_eq!(clips_match["sources"][0]["kind"], "video");
    assert_eq!(
        clips_match["sources"][0]["frames"][0]["faces"][0]["person"],
        clips_match["sources"][1]["frames"][0]["faces"][0]["person"]
    );
    assert_ne!(
        clips_match["sources"][0]["frames"][0]["faces"][0]["person"],
        clips_match["sources"][2]["frames"][0]["faces"][0]["person"]
    );
    assert!(!env.cache().join("face-embeddings").exists());

    // 4. Opt-in `--cache-face-embeddings` writes cache, hits on rerun, and `clear-cache` deletes it.
    let cached_run1 = env.ok(&[
        "faces",
        "compare",
        s1a.to_str().unwrap(),
        clip1b.to_str().unwrap(),
        "--every",
        "30",
        "--cache-face-embeddings",
    ]);
    assert_no_raw_biometric_fields(&cached_run1);
    assert_eq!(cached_run1["same_person"], true);
    assert_eq!(cached_run1["privacy"]["embeddings_cached_to_disk"], true);
    assert_eq!(cached_run1["privacy"]["embedding_cache_hits"], 0);
    assert!(
        cached_run1["privacy"]["embedding_cache_misses"]
            .as_u64()
            .unwrap()
            >= 2
    );
    assert!(env.cache().join("face-embeddings").is_dir());

    let cached_run2 = env.ok(&[
        "faces",
        "compare",
        s1a.to_str().unwrap(),
        clip1b.to_str().unwrap(),
        "--every",
        "30",
        "--cache-face-embeddings",
    ]);
    assert_eq!(cached_run2["same_person"], true);
    assert!(
        cached_run2["privacy"]["embedding_cache_hits"]
            .as_u64()
            .unwrap()
            >= 2
    );
    assert_eq!(cached_run2["privacy"]["embedding_cache_misses"], 0);

    let cleared = env.ok(&["faces", "clear-cache"]);
    assert_eq!(cleared["cleared"], true);
    assert!(cleared["removed_files"].as_u64().unwrap() >= 2);
    assert!(!env.cache().join("face-embeddings").exists());
}
