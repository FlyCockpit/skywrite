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
    let path = Path::new("/tmp/cache/ondevice/sface-2021dec/face_recognition_sface_2021dec.onnx");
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
