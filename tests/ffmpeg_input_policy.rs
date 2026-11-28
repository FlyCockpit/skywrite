//! Exercise decoders directly: none of these tests relies on an earlier probe.
use skywrite::media::{self, MediaInfo};
use std::{
    io::{Read, Write},
    net::TcpListener,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

fn synthetic(path: &Path) {
    let mut args = skywrite::process::args(&[
        "-v",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=32x32:rate=10:duration=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=1",
        "-threads",
        "1",
        "-c:v",
        "mpeg2video",
        "-c:a",
        "mp2",
        "-f",
        "mpegts",
    ]);
    args.push(path.into());
    skywrite::process::run("ffmpeg", &args, Duration::from_secs(15), 1024 * 1024).unwrap();
}

/// Deliberately caller-constructed metadata: low-level APIs must check the actual
/// input themselves, even if the caller claims it was already inspected.
fn claimed_media(path: &Path) -> MediaInfo {
    serde_json::from_value(serde_json::json!({
        "path":path, "duration":1.0, "start_time":0.0, "size_bytes":0,
        "format_name":"mpegts", "streams":[
            {"index":0,"codec_type":"video","width":32,"height":32},
            {"index":1,"codec_type":"audio","sample_rate":48000,"channels":1}
        ]
    }))
    .unwrap()
}

fn reject_decoders(path: &Path, root: &Path, expected: &str) {
    let info = claimed_media(path);
    let errors = [
        media::sample_frames(&info, &root.join("frames"), 1, 0.0, 0.25).unwrap_err(),
        media::extract_audio(&info, &root.join("extracted.wav"), 0.0, 0.25).unwrap_err(),
        skywrite::capture::measure(path).unwrap_err(),
        skywrite::color::report(path, "mpegts").unwrap_err(),
        media::picture_start_at_or_before(path, 0.25).unwrap_err(),
    ];
    for error in errors {
        let text = format!("{error:#}");
        // Some builds label this error with the input index rather than the
        // rejected demuxer. Require the policy refusal, not a log prefix.
        assert!(
            text.contains("Format not on whitelist"),
            "expected {expected} refusal for {}: {text}",
            path.display()
        );
    }
    assert!(media::decode_still(path).is_none());
    assert!(!root.join("extracted.wav").exists());
}

#[test]
fn low_level_decoders_reject_manifests_before_reading_valid_outside_media() {
    let root = tempfile::tempdir().unwrap();
    let outside = root.path().join("outside.ts");
    synthetic(&outside);
    // Prove that the target is valid for the same direct APIs.
    let info = claimed_media(&outside);
    assert_eq!(
        media::sample_frames(&info, &root.path().join("normal-frames"), 1, 0.0, 0.25)
            .unwrap()
            .len(),
        1
    );
    media::extract_audio(&info, &root.path().join("normal.wav"), 0.0, 0.25).unwrap();
    assert!(skywrite::capture::measure(&outside).is_ok());
    assert!(media::decode_still(&outside).is_some());

    let project = root.path().join("project");
    std::fs::create_dir(&project).unwrap();
    #[cfg(target_os = "linux")]
    let watch = OpenWatch::new(&outside);
    for (name, content, demuxer) in [
        (
            "list.ffconcat",
            "ffconcat version 1.0\nfile '../outside.ts'\n",
            "concat",
        ),
        (
            "list.m3u8",
            "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:1\n#EXTINF:1.0,\n../outside.ts\n#EXT-X-ENDLIST\n",
            "hls",
        ),
    ] {
        let path = project.join(name);
        std::fs::write(&path, content).unwrap();
        reject_decoders(&path, &project, demuxer);
    }
    #[cfg(target_os = "linux")]
    watch.assert_unopened();
}

/// Detect even an attempted secondary read of the valid local target on Linux.
#[cfg(target_os = "linux")]
struct OpenWatch(std::os::fd::OwnedFd);
#[cfg(target_os = "linux")]
impl OpenWatch {
    fn new(path: &Path) -> Self {
        use std::os::{fd::FromRawFd, unix::ffi::OsStrExt};
        // SAFETY: no borrowed pointers; OwnedFd takes ownership of the returned descriptor.
        let fd = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
        assert!(fd >= 0, "{}", std::io::Error::last_os_error());
        // SAFETY: init returned a new descriptor, now transferred exactly once.
        let owned = unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) };
        let path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: path is NUL terminated and the descriptor is still owned above.
        assert!(unsafe { libc::inotify_add_watch(fd, path.as_ptr(), libc::IN_OPEN) } >= 0);
        Self(owned)
    }
    fn assert_unopened(self) {
        use std::os::fd::AsRawFd;
        let mut events = [0u8; 4096];
        // SAFETY: a live descriptor and writable buffer of the supplied length.
        let count =
            unsafe { libc::read(self.0.as_raw_fd(), events.as_mut_ptr().cast(), events.len()) };
        assert_eq!(count, -1, "a decoder opened the outside media target");
        assert_eq!(
            std::io::Error::last_os_error().kind(),
            std::io::ErrorKind::WouldBlock
        );
    }
}

struct HttpTrap {
    url: String,
    count: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}
impl HttpTrap {
    fn new() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let url = format!("http://{}/outside.ts", listener.local_addr().unwrap());
        let count = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let (seen, done) = (count.clone(), stop.clone());
        let worker = std::thread::spawn(move || {
            while !done.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        seen.fetch_add(1, Ordering::SeqCst);
                        stream
                            .set_read_timeout(Some(Duration::from_millis(200)))
                            .unwrap();
                        stream
                            .set_write_timeout(Some(Duration::from_millis(200)))
                            .unwrap();
                        let _ = stream.read(&mut [0; 4096]);
                        let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2))
                    }
                    Err(error) => panic!("loopback accept: {error}"),
                }
            }
            // Count connections queued immediately before the decoder returned.
            while listener.accept().is_ok() {
                seen.fetch_add(1, Ordering::SeqCst);
            }
        });
        Self {
            url,
            count,
            stop,
            worker: Some(worker),
        }
    }
    fn finish(mut self) -> usize {
        self.stop.store(true, Ordering::SeqCst);
        self.worker.take().unwrap().join().unwrap();
        self.count.load(Ordering::SeqCst)
    }
}
impl Drop for HttpTrap {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(worker) = self.worker.take() {
            worker.join().unwrap();
        }
    }
}

#[test]
fn low_level_decoders_reject_manifests_before_any_loopback_http_request() {
    let root = tempfile::tempdir().unwrap();
    let trap = HttpTrap::new();
    for (name, content, demuxer) in [
        (
            "http.ffconcat",
            format!("ffconcat version 1.0\nfile '{}'\n", trap.url),
            "concat",
        ),
        (
            "http.m3u8",
            format!(
                "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:1\n#EXTINF:1.0,\n{}\n#EXT-X-ENDLIST\n",
                trap.url
            ),
            "hls",
        ),
    ] {
        let path = root.path().join(name);
        std::fs::write(&path, content).unwrap();
        reject_decoders(&path, root.path(), demuxer);
    }
    assert_eq!(trap.finish(), 0, "a decoder contacted a manifest target");
}

#[test]
fn protocol_looking_local_names_are_canonicalized_before_direct_decode() {
    let root = tempfile::tempdir().unwrap();
    let normal = root.path().join("normal.ts");
    synthetic(&normal);
    for (index, prefix) in ["https:skywrite-", "concat:skywrite-", "-i-skywrite-"]
        .into_iter()
        .enumerate()
    {
        // A relative basename beginning with a protocol is the important case:
        // passing an already absolute path would hide a missing canonicalizer.
        let local = tempfile::Builder::new()
            .prefix(prefix)
            .suffix(".ts")
            .tempfile_in(".")
            .unwrap();
        std::fs::copy(&normal, local.path()).unwrap();
        let relative = Path::new(local.path().file_name().unwrap());
        let info = claimed_media(relative);
        media::extract_audio(
            &info,
            &root.path().join(format!("decoded-{index}.wav")),
            0.0,
            0.25,
        )
        .unwrap();
        assert!(skywrite::capture::measure(relative).is_ok());
    }
}

#[test]
fn renderer_and_python_export_keep_policy_after_source_contents_change() {
    let root = tempfile::tempdir().unwrap();
    // HLS probing requires its usual extension on newer FFmpeg builds. The
    // initial fixture is still MPEG-TS by content, so both phases are valid.
    let source = root.path().join("source.m3u8");
    synthetic(&source);
    std::fs::write(
        root.path().join("captions.vtt"),
        "WEBVTT\n\n00:00:00.000 --> 00:00:00.200\nlocal caption\n",
    )
    .unwrap();
    let edit = skywrite::timeline::parse(serde_json::json!({
        "version":1, "width":32, "height":32, "fps":{"num":10,"den":1},
        "video":[{"clips":[{"start":0,"source":"source.m3u8","duration":0.5}]}],
        "captions":[{"source":"captions.vtt","language":"eng","mode":"soft"}],
        "chapters":[{"start":0,"title":"title=-i"}]
    }))
    .unwrap();
    let edit = skywrite::timeline::validate(&edit, root.path()).unwrap();
    let script = root.path().join("render.py");
    skywrite::export::export(&edit, "ffmpeg", &script, false).unwrap();
    // Both implementations must still render normal media and generated sidecars.
    // Output names are not media input names: peak analysis must finish on the
    // private temporary output before publishing even a percent-named result.
    let output = root.path().join("100%.mp4");
    for overwrite in [false, true] {
        let report = skywrite::export::render(
            &edit,
            &output,
            overwrite,
            skywrite::stretch::StretcherChoice::Atempo,
        )
        .unwrap();
        assert!(report["peak_dbfs"].as_f64().is_some(), "{report}");
        assert!(output.metadata().unwrap().len() > 0);
    }
    let python_args = |name: &str| {
        vec![
            script.as_os_str().to_owned(),
            "--output".into(),
            root.path().join(name).into_os_string(),
        ]
    };
    skywrite::process::run(
        "python3",
        &python_args("normal-python.mp4"),
        Duration::from_secs(30),
        1024 * 1024,
    )
    .unwrap();

    let trap = HttpTrap::new();
    std::fs::write(&source, format!("#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:1\n#EXTINF:1.0,\n{}\n#EXT-X-ENDLIST\n", trap.url)).unwrap();
    let error = skywrite::export::render(
        &edit,
        &root.path().join("blocked.mp4"),
        false,
        skywrite::stretch::StretcherChoice::Atempo,
    )
    .unwrap_err();
    assert!(
        format!("{error:#}").contains("Format not on whitelist"),
        "{error:#}"
    );
    assert!(
        skywrite::process::run(
            "python3",
            &python_args("blocked-python.mp4"),
            Duration::from_secs(30),
            1024 * 1024
        )
        .is_err()
    );
    assert!(!root.path().join("blocked.mp4").exists());
    assert!(!root.path().join("blocked-python.mp4").exists());
    assert_eq!(trap.finish(), 0);
}
