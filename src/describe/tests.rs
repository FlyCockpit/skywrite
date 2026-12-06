use super::*;
use std::time::Duration;

#[test]
fn frames_send_fresh_extraction_after_cache_image_is_replaced() {
    use std::io::{Read, Write};
    let dir = tempfile::tempdir().unwrap();
    let video = dir.path().join("v.mp4");
    let output = std::process::Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=red:s=160x90:r=30:d=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&video)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let cache = dir.path().join("cache");
    let image = cache
        .join("assets")
        .join(media::file_sha256(&video).unwrap())
        .join("exact-frames")
        .join(format!("{:015.6}-w{FRAME_FIT}.jpg", 0.0));
    let args = FrameArgs {
        source: vec![video],
        start: 0.0,
        duration: None,
        around: None,
        window: 1.0,
        every: Some(30),
        interval: None,
        cast: None,
        transcript: None,
        focus: FocusArgs::default(),
        face_detector: crate::face_detect::DetectorMode::Auto,
        face_threshold: None,
        match_faces: false,
        match_threshold: None,
        cache_face_embeddings: false,
        yes: false,
        model: Some("fixture/frames".into()),
        max_frames: 1,
        concurrency: 1,
        dry_run: false,
        cache_dir: Some(cache),
        output: None,
        overwrite: false,
    };
    let private = dir.path().join("private.txt");
    std::fs::write(&private, b"private input must never be sent").unwrap();
    let mut fixture = None;
    let mut expected = Vec::new();
    let result = frames_with_api(&args, |_| {
        expected = std::fs::read(&image)?;
        assert!(expected.starts_with(b"\xff\xd8"));
        // Swap the published cache after extraction. Reading it for the
        // request would disclose the private file even with atomic publication.
        #[cfg(unix)]
        {
            std::fs::remove_file(&image)?;
            std::os::unix::fs::symlink(&private, &image)?;
        }
        #[cfg(not(unix))]
        std::fs::write(&image, b"private input must never be sent")?;
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        listener.set_nonblocking(true)?;
        let base = format!("http://{}", listener.local_addr()?);
        fixture = Some(std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            let mut stream = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        assert!(std::time::Instant::now() < deadline, "no loopback request");
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(error) => panic!("accepting loopback request: {error}"),
                }
            };
            // Accepted sockets inherit O_NONBLOCK from the listener on macOS, not Linux.
            stream.set_nonblocking(false).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut headers = Vec::new();
            let mut byte = [0];
            while !headers.ends_with(b"\r\n\r\n") {
                stream.read_exact(&mut byte).unwrap();
                headers.push(byte[0]);
                assert!(headers.len() < 8192);
            }
            let headers = String::from_utf8(headers).unwrap().to_ascii_lowercase();
            let length: usize = headers
                .lines()
                .find_map(|line| {
                    line.strip_prefix("content-length:")
                        .map(|n| n.trim().parse().unwrap())
                })
                .unwrap();
            assert!(length < 1024 * 1024);
            let mut body = vec![0; length];
            stream.read_exact(&mut body).unwrap();
            let request: Value = serde_json::from_slice(&body).unwrap();
            let url = request["messages"][0]["content"][1]["image_url"]["url"]
                .as_str()
                .unwrap();
            let sent = STANDARD
                .decode(url.strip_prefix("data:image/jpeg;base64,").unwrap())
                .unwrap();
            let reply = serde_json::to_vec(&json!({"choices":[{"message":{"content":"{\"summary\":\"red frame\"}"}}],"usage":{"cost":0}})).unwrap();
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                reply.len()
            )
            .unwrap();
            stream.write_all(&reply).unwrap();
            sent
        }));
        Ok(openrouter::Client::for_test(
            base,
            None,
            Duration::from_secs(5),
        ))
    });
    let sent = fixture.unwrap().join().unwrap();
    let report = result.unwrap();
    assert_eq!(report["counts"]["described"], 1);
    assert_eq!(sent, expected);
    assert_eq!(
        std::fs::read(&private).unwrap(),
        b"private input must never be sent"
    );
}

#[test]
fn cache_keys_depend_on_frame_provider_model_and_cast_only() {
    let cast = Cast {
        version: 1,
        people: vec![CastMember {
            name: "Ralph".into(),
            description: "grey suit".into(),
        }],
    };
    let target = |reference: &str| {
        crate::providers::resolve(
            reference,
            &std::collections::BTreeMap::from([(
                "local".to_owned(),
                crate::providers::ProviderConfig {
                    base_url: crate::providers::OPENROUTER_BASE.into(),
                    key_env: None,
                    headers: Default::default(),
                    timeout_seconds: None,
                },
            )]),
        )
        .unwrap()
    };
    let m = target("m");
    let a = frame_cache_key("ab", 1.0, 768, &m, None).unwrap();
    assert_eq!(a, frame_cache_key("ab", 1.0000001, 768, &m, None).unwrap());
    assert_ne!(a, frame_cache_key("ab", 1.04, 768, &m, None).unwrap());
    assert_ne!(
        a,
        frame_cache_key("ab", 1.0, 768, &target("n"), None).unwrap()
    );
    assert_ne!(a, frame_cache_key("ab", 1.0, 768, &m, Some(&cast)).unwrap());
    // A differently fitted frame (rotated footage) is a different request.
    assert_ne!(a, frame_cache_key("ab", 1.0, 432, &m, None).unwrap());
    // Same model name and base URL on another provider never shares entries.
    assert_ne!(
        a,
        frame_cache_key("ab", 1.0, 768, &target("local:m"), None).unwrap()
    );
    assert!(frame_prompt(Some(&cast)).contains("- Ralph: grey suit"));
}

#[test]
fn general_cache_keys_are_pinned_and_focus_keys_extend_them() {
    // Computed independently from the key layout; a change here orphans
    // every existing description cache, focus or not.
    let target = crate::providers::resolve("vendor/model", &Default::default()).unwrap();
    let sha = "ab".repeat(32);
    let frame = frame_cache_key(&sha, 1.5, 768, &target, None).unwrap();
    assert_eq!(
        frame,
        "d8ac6a36988281ca233b50059b4093cd583236ac230292384610a9308498737b"
    );
    let video = video_cache_key(
        &sha,
        2.0,
        3.0,
        "h264-crf28-upright-h480-noaudio",
        &target,
        None,
    )
    .unwrap();
    assert_eq!(
        video,
        "ca843918427bebc0419bcc3bea421f747652c3a8632c989d541f8619df6b6cad"
    );
    let faces = focus::load(&["faces".into()], None, None).unwrap().unwrap();
    let hands = focus::load(&["hands".into()], None, None).unwrap().unwrap();
    let a = focus_cache_key(&frame, &faces);
    assert_ne!(a, frame);
    assert_ne!(a, focus_cache_key(&frame, &hands));
    assert_ne!(a, focus_cache_key(&video, &faces));
    let other = frame_cache_key(&sha, 2.0, 768, &target, None).unwrap();
    assert_ne!(a, focus_cache_key(&other, &faces));
}

#[test]
fn need_follows_what_is_cached() {
    assert_eq!(need(true, false, false), Need::Nothing);
    assert_eq!(need(true, true, true), Need::Nothing);
    assert_eq!(need(true, true, false), Need::FocusOnly);
    assert_eq!(need(false, true, false), Need::Combined);
    assert_eq!(need(false, true, true), Need::Plain);
    assert_eq!(need(false, false, false), Need::Plain);
}

#[test]
fn image_upload_state_distinguishes_none_confirmed_and_transport_uncertainty() {
    assert_eq!(classify_image_upload_state(0, 0), Some(false));
    assert_eq!(classify_image_upload_state(1, 1), Some(true));
    assert_eq!(classify_image_upload_state(2, 1), Some(true));
    assert_eq!(classify_image_upload_state(1, 0), None);

    let with_img = json!([
        {"role": "user", "content": [
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAA"}}
        ]}
    ]);
    let text_only = json!([
        {"role": "user", "content": [{"type": "text", "text": "describe"}]}
    ]);
    assert!(messages_contain_image(&with_img));
    assert!(!messages_contain_image(&text_only));
}

#[test]
fn asker_tracks_pre_send_closed_socket_and_http_error_upload_outcomes() {
    use std::io::{Read, Write};
    let image_msg = json!([
        {"role": "user", "content": [
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAA"}}
        ]}
    ]);

    // 1. Pre-send failure (>24 MiB or refused port) must report Some(false), NOT true.
    let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let dead_port = closed.local_addr().unwrap().port();
    drop(closed);
    let dead_provider = crate::providers::Provider {
        name: "dead".into(),
        base_url: format!("http://127.0.0.1:{dead_port}/v1"),
        key_env: None,
        headers: Default::default(),
        timeout: Duration::from_secs(5),
    };
    let dead_client = openrouter::Client::new(&dead_provider, None).unwrap();
    let dead_asker = Asker::new(Some(&dead_client), "m");
    let mut spend = Spend::default();
    assert!(
        dead_asker
            .ask(
                image_msg.clone(),
                json!({"type": "json_object"}),
                64,
                &mut spend
            )
            .is_err()
    );
    assert_eq!(dead_asker.image_upload_state(), Some(false));

    // 1b. Invalid request header (newline in header value) fails at build time -> NotSent (Some(false)).
    let bad_hdr_provider = crate::providers::Provider {
        name: "badhdr".into(),
        base_url: "http://127.0.0.1:9/v1".into(),
        key_env: None,
        headers: std::collections::BTreeMap::from([("X-Test".to_owned(), "bad\nvalue".to_owned())]),
        timeout: Duration::from_secs(5),
    };
    let bad_hdr_client = openrouter::Client::new(&bad_hdr_provider, None).unwrap();
    let bad_hdr_asker = Asker::new(Some(&bad_hdr_client), "m");
    assert!(
        bad_hdr_asker
            .ask(
                image_msg.clone(),
                json!({"type": "json_object"}),
                64,
                &mut spend
            )
            .is_err()
    );
    assert_eq!(bad_hdr_asker.image_upload_state(), Some(false));

    // 2. Server accepts socket and closes immediately without an HTTP response -> Uncertain (None).
    let drop_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let drop_port = drop_listener.local_addr().unwrap().port();
    let drop_server = std::thread::spawn(move || {
        let (mut stream, _) = drop_listener.accept().unwrap();
        let mut buf = [0u8; 512];
        let _ = stream.read(&mut buf);
        drop(stream);
    });
    let drop_provider = crate::providers::Provider {
        name: "drop".into(),
        base_url: format!("http://127.0.0.1:{drop_port}/v1"),
        key_env: None,
        headers: Default::default(),
        timeout: Duration::from_secs(5),
    };
    let drop_client = openrouter::Client::new(&drop_provider, None).unwrap();
    let drop_asker = Asker::new(Some(&drop_client), "m");
    assert!(
        drop_asker
            .ask(
                image_msg.clone(),
                json!({"type": "json_object"}),
                64,
                &mut spend
            )
            .is_err()
    );
    drop_server.join().unwrap();
    assert_eq!(drop_asker.image_upload_state(), None);

    // 3. Server responds with HTTP 500 -> Confirmed upload (Some(true)).
    let err_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let err_port = err_listener.local_addr().unwrap().port();
    let err_server = std::thread::spawn(move || {
        let (mut stream, _) = err_listener.accept().unwrap();
        let mut buf = [0u8; 4096];
        let _ = stream.read(&mut buf);
        let body = r#"{"error":{"message":"boom"}}"#;
        let resp = format!(
            "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(resp.as_bytes()).unwrap();
    });
    let err_provider = crate::providers::Provider {
        name: "err".into(),
        base_url: format!("http://127.0.0.1:{err_port}/v1"),
        key_env: None,
        headers: Default::default(),
        timeout: Duration::from_secs(5),
    };
    let err_client = openrouter::Client::new(&err_provider, None).unwrap();
    let err_asker = Asker::new(Some(&err_client), "m");
    assert!(
        err_asker
            .ask(image_msg, json!({"type": "json_object"}), 64, &mut spend)
            .is_err()
    );
    err_server.join().unwrap();
    assert_eq!(err_asker.image_upload_state(), Some(true));
}
