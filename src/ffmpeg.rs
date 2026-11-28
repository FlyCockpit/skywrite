//! Shared FFmpeg input boundary. File inputs always carry the same policy.
//! Input arguments are constructed explicitly, never discovered by scanning argv.
use anyhow::{Context, Result, bail};
use std::{
    ffi::OsString,
    path::{Path, PathBuf},
    process::Output,
    time::Duration,
};

/// These demuxers can follow playlists, manifests, scripts, session descriptions,
/// or sidecar files. The file protocol whitelist alone cannot confine those
/// references to the selected input, so they are not accepted as media sources.
const REJECTED_DEMUXERS: &[&str] = &[
    "hls",
    "dash",
    "imf",
    "concat",
    "webm_dash_manifest",
    "mlv",
    "sdp",
    "rtsp",
    "rtp",
    "sap", // SAP announcements supply SDP descriptions of external RTP streams.
    "avisynth",
    "vapoursynth",
    "dvdvideo",
    "bluray",
    "vobsub", // An IDX subtitle index automatically opens its SUB sidecar.
];

/// libavdevice inputs; FFmpeg before 7 lists them as ordinary demuxers.
const INPUT_DEVICES: &[&str] = &[
    "alsa",
    "android_camera",
    "avfoundation",
    "bktr",
    "decklink",
    "dshow",
    "fbdev",
    "gdigrab",
    "iec61883",
    "jack",
    "kmsgrab",
    "lavfi",
    "libcdio",
    "libdc1394",
    "openal",
    "oss",
    "pulse",
    "sndio",
    "video4linux2",
    "v4l2",
    "vfwcap",
    "x11grab",
    "xcbgrab",
];

pub(crate) fn rejected_container(name: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "unsupported media container '{name}': playlist and manifest formats are not accepted as sources; use the underlying media files"
    )
}

pub(crate) fn reject_external_reference_demuxer(format_name: &str) -> Result<()> {
    for name in format_name.split(',') {
        if REJECTED_DEMUXERS.contains(&name) {
            return Err(rejected_container(name));
        }
    }
    Ok(())
}

/// Parse `ffprobe -demuxers` into a `-format_whitelist` value: every file
/// demuxer this FFmpeg build has, except devices and [`REJECTED_DEMUXERS`].
/// FFmpeg enforces the whitelist after identifying the input and before its
/// demuxer reads the header, and passes it on to nested demuxers, so a rejected
/// playlist never opens the files it names.
///
/// FFmpeg 7+ prints a three-column flag legend ending in `---` and marks
/// devices with `d`; FFmpeg 5.1–6.x prints two columns ending in `--` and does
/// not mark devices, so the known input devices are also dropped by name.
fn demuxer_whitelist(listing: &str) -> Option<String> {
    let mut names = Vec::new();
    for line in listing
        .lines()
        .skip_while(|line| {
            let line = line.trim();
            !(line.len() >= 2 && line.bytes().all(|b| b == b'-'))
        })
        .skip(1)
    {
        let mut tokens = line.split_whitespace();
        let Some(flags) = tokens.next() else {
            continue;
        };
        if !flags.contains('D') || !flags.chars().all(|c| matches!(c, 'D' | 'E' | 'd' | '.')) {
            continue;
        }
        let mut device = flags.contains('d');
        let mut name = tokens.next();
        if name == Some("d") {
            device = true;
            name = tokens.next();
        }
        let Some(name) = name else {
            continue;
        };
        if device {
            continue;
        }
        names.extend(
            name.split(',')
                .filter(|part| {
                    !part.is_empty()
                        && !REJECTED_DEMUXERS.contains(part)
                        && !INPUT_DEVICES.contains(part)
                })
                .map(str::to_owned),
        );
    }
    (!names.is_empty()).then(|| names.join(","))
}

fn format_whitelist() -> Result<&'static str> {
    static WHITELIST: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    if let Some(list) = WHITELIST.get() {
        return Ok(list);
    }
    let out = crate::process::run(
        "ffprobe",
        &crate::process::args(&["-hide_banner", "-demuxers"]),
        Duration::from_secs(10),
        1024 * 1024,
    )?;
    let list = demuxer_whitelist(&String::from_utf8_lossy(&out.stdout))
        .context("ffprobe -demuxers listed no demuxers")?;
    Ok(WHITELIST.get_or_init(|| list))
}

/// Name the demuxer FFmpeg refused because it is not on the whitelist.
pub(crate) fn whitelist_refusal(error: &anyhow::Error) -> Option<String> {
    let message = format!("{error:#}");
    let at = message.find("Format not on whitelist")?;
    let prefix = &message[..at];
    let start = prefix.rfind('[')? + 1;
    let name = prefix[start..].split(" @ ").next()?.trim();
    (!name.is_empty()).then(|| name.to_owned())
}

/// Accept regular local files; canonical absolute paths cannot become flags or URLs.
pub fn canonical_file(path: &Path) -> Result<PathBuf> {
    let resolved = path
        .canonicalize()
        .with_context(|| format!("resolving {}", path.display()))?;
    let meta = std::fs::metadata(&resolved)
        .with_context(|| format!("reading media {}", resolved.display()))?;
    if !meta.is_file() {
        bail!(
            "media input must be a regular local file: {}",
            path.display()
        );
    }
    Ok(resolved)
}

/// An already checked input argument group. Its fields cannot be forged by callers.
pub(crate) struct Input(Vec<OsString>);
impl Input {
    pub(crate) fn file(path: &Path) -> Result<Self> {
        let path = canonical_file(path)?;
        // image2 can expand a literal filename into other local inputs.
        if path.as_os_str().as_encoded_bytes().contains(&b'%') {
            bail!("media input paths containing '%' are not supported");
        }
        let mut args = crate::process::args(&[
            "-protocol_whitelist",
            "file,pipe",
            "-format_whitelist",
            format_whitelist()?,
            "-i",
        ]);
        args.push(path.into_os_string());
        Ok(Self(args))
    }

    /// Deferred private files created by the renderer, never caller-supplied paths.
    /// The explicit format prevents probing generated text as another demuxer.
    pub(crate) fn sidecar(index: usize, format: SidecarFormat) -> Self {
        let format = match format {
            SidecarFormat::WebVtt => "webvtt",
            SidecarFormat::Metadata => "ffmetadata",
        };
        Self(crate::process::args(&[
            "-protocol_whitelist",
            "file,pipe",
            "-format_whitelist",
            format,
            "-f",
            format,
            "-i",
            &format!("__SKYWRITE_SIDECAR_{index}__"),
        ]))
    }

    pub(crate) fn capture(backend: CaptureBackend, name: &str) -> Self {
        Self(crate::process::args(&[
            "-protocol_whitelist",
            "file,pipe",
            "-format_whitelist",
            backend.name(),
            "-f",
            backend.name(),
            "-i",
            name,
        ]))
    }

    #[cfg(test)]
    pub(crate) fn lavfi(graph: &'static str) -> Self {
        Self(crate::process::args(&[
            "-protocol_whitelist",
            "file,pipe",
            "-format_whitelist",
            "lavfi",
            "-f",
            "lavfi",
            "-i",
            graph,
        ]))
    }

    pub(crate) fn into_args(self) -> Vec<OsString> {
        self.0
    }
    pub(crate) fn append(self, args: &mut Vec<OsString>) {
        args.extend(self.0);
    }
    pub(crate) fn append_plan(self, plan: &mut PlannedArgs) -> Result<()> {
        for arg in self.0 {
            plan.args.push(
                arg.into_string()
                    .map_err(|_| anyhow::anyhow!("FFmpeg input path must be UTF-8"))?,
            );
        }
        plan.file_inputs.push(plan.args.len() - 1);
        Ok(())
    }
}

/// Input positions are recorded at construction, never inferred from option values.
#[derive(Debug, serde::Serialize)]
pub(crate) struct PlannedArgs {
    args: Vec<String>,
    file_inputs: Vec<usize>,
}
impl PlannedArgs {
    pub(crate) fn new(args: Vec<String>) -> Self {
        Self {
            args,
            file_inputs: Vec::new(),
        }
    }
    pub(crate) fn arguments(&self) -> &[String] {
        &self.args
    }
    pub(crate) fn options(&mut self, args: &[&str]) {
        self.args.extend(args.iter().map(|arg| (*arg).to_owned()));
    }
    pub(crate) fn canonicalize_inputs(&self, args: &mut [String]) -> Result<()> {
        for &index in &self.file_inputs {
            let path = canonical_file(Path::new(&args[index]))?;
            if path.as_os_str().as_encoded_bytes().contains(&b'%') {
                bail!("media input paths containing '%' are not supported");
            }
            args[index] = path
                .into_os_string()
                .into_string()
                .map_err(|_| anyhow::anyhow!("FFmpeg input path must be UTF-8"))?;
        }
        Ok(())
    }
}

pub(crate) enum SidecarFormat {
    WebVtt,
    Metadata,
}
#[derive(Clone, Copy)]
pub(crate) enum CaptureBackend {
    Avfoundation,
    Dshow,
    Pulse,
    Alsa,
}
impl CaptureBackend {
    pub(crate) fn from_name(name: &str) -> Result<Self> {
        match name {
            "avfoundation" => Ok(Self::Avfoundation),
            "dshow" => Ok(Self::Dshow),
            "pulse" => Ok(Self::Pulse),
            "alsa" => Ok(Self::Alsa),
            _ => bail!("unsupported capture backend: {name}"),
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::Avfoundation => "avfoundation",
            Self::Dshow => "dshow",
            Self::Pulse => "pulse",
            Self::Alsa => "alsa",
        }
    }
}

/// Every input in args must be constructed with Input; the source-boundary test
/// rejects input spellings and subprocess launches outside this module.
pub(crate) fn run(args: &[OsString], timeout: Duration, limit: usize) -> Result<Output> {
    crate::process::run("ffmpeg", args, timeout, limit)
}
/// Probe inputs are attached here, so positional ffprobe inputs cannot bypass policy.
pub(crate) fn probe(
    args: &[OsString],
    path: &Path,
    timeout: Duration,
    limit: usize,
) -> Result<Output> {
    let mut args = args.to_vec();
    Input::file(path)?.append(&mut args);
    crate::process::run("ffprobe", &args, timeout, limit)
}

/// Closed set of input-free capability queries. No caller-controlled argv.
pub enum Query {
    Filters,
    PixelFormats,
    FfmpegVersion,
    FfprobeVersion,
}
pub fn query(query: Query) -> Result<Output> {
    let (program, args, timeout, limit) = match query {
        Query::Filters => (
            "ffmpeg",
            crate::process::args(&["-hide_banner", "-filters"]),
            30,
            1024 * 1024,
        ),
        Query::PixelFormats => (
            "ffprobe",
            crate::process::args(&["-v", "error", "-show_pixel_formats", "-of", "json"]),
            30,
            4 * 1024 * 1024,
        ),
        Query::FfmpegVersion => ("ffmpeg", crate::process::args(&["-version"]), 10, 64 * 1024),
        Query::FfprobeVersion => (
            "ffprobe",
            crate::process::args(&["-version"]),
            15,
            256 * 1024,
        ),
    };
    crate::process::run(program, &args, Duration::from_secs(timeout), limit)
}

pub(crate) fn capture_listing(backend: CaptureBackend) -> Result<Output> {
    let mut args = crate::process::args(&["-hide_banner"]);
    match backend {
        CaptureBackend::Avfoundation | CaptureBackend::Dshow => {
            args.extend(crate::process::args(&["-list_devices", "true"]));
            Input::capture(
                backend,
                if matches!(backend, CaptureBackend::Dshow) {
                    "dummy"
                } else {
                    ""
                },
            )
            .append(&mut args);
        }
        CaptureBackend::Pulse | CaptureBackend::Alsa => {
            args.extend(crate::process::args(&["-sources", backend.name()]))
        }
    }
    crate::process::run_any_status("ffmpeg", &args, Duration::from_secs(20), 256 * 1024)
}

/// Standalone Python uses the same recorded input positions and generated policy.
/// Keep every subprocess launch and the final path check at this shared boundary.
pub(crate) fn python_runner() -> &'static str {
    r#"def run_ffmpeg(args):
    for index in PLAN['file_inputs']:
        path = Path(args[index]).resolve(strict=True)
        if not path.is_file() or '%' in str(path):
            raise ValueError('media input must be a regular local file without % in its path')
        args[index] = str(path)
    child = None
    group_owner = os.name == 'posix'
    if group_owner and not all(hasattr(os, name) for name in ('waitid', 'WNOWAIT', 'WEXITED', 'WNOHANG', 'P_PID')):
        raise RuntimeError('safe process-group ownership requires waitid(WNOWAIT) on this platform')
    try:
        child = subprocess.Popen(['ffmpeg', *args], stdin=subprocess.DEVNULL,
                                 start_new_session=group_owner)
        deadline = time.monotonic() + PLAN['timeout_seconds']
        while True:
            if CANCELLED is not None:
                raise SystemExit(128 + CANCELLED)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(child.args, PLAN['timeout_seconds'])
            if group_owner:
                # Observe without reaping: the leader PID reserves the group
                # identity until every group signal in finally has completed.
                observed = os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                code = None if observed is None else (observed.si_status if observed.si_code == os.CLD_EXITED else -observed.si_status)
            else:
                # Windows Popen retains a process handle, not a recycled PGID.
                code = child.poll()
            if code is not None:
                if CANCELLED is not None:
                    raise SystemExit(128 + CANCELLED)
                if code:
                    raise subprocess.CalledProcessError(code, child.args)
                return
            time.sleep(min(0.01, remaining))
    finally:
        if child is not None:
            # Descendants may still hold the output open after the leader exits.
            # Complete group cleanup before unlinking/publishing private output.
            def terminate(sig):
                try:
                    if group_owner:
                        os.killpg(child.pid, sig)
                    elif child.poll() is None:
                        child.kill() if sig == getattr(signal, 'SIGKILL', None) else child.terminate()
                except ProcessLookupError:
                    pass
                except PermissionError:
                    # macOS reports EPERM, not ESRCH, for a group whose members
                    # are all zombies, as the WNOWAIT-held leader is after exit.
                    if not group_owner:
                        raise
            terminate(signal.SIGTERM)
            if group_owner:
                # Do not call poll/wait before the final group signal: either
                # one can release the leader identity even after normal exit.
                time.sleep(0.05)
            else:
                try:
                    child.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
            terminate(getattr(signal, 'SIGKILL', signal.SIGTERM))
            child.wait()
"#
}

#[cfg(test)]
mod demuxer_tests {
    use super::*;

    #[test]
    fn external_reference_demuxers_are_rejected_in_any_component() {
        for format_name in ["hls", "wav,concat", "concat,wav", "wav,concat,mp3"] {
            let error = reject_external_reference_demuxer(format_name)
                .unwrap_err()
                .to_string();
            assert!(error.contains("unsupported media container"), "{error}");
            assert!(error.contains("use the underlying media files"), "{error}");
        }
        for name in REJECTED_DEMUXERS {
            let error = reject_external_reference_demuxer(name)
                .unwrap_err()
                .to_string();
            assert!(error.contains(&format!("'{name}'")), "{error}");
        }
        for format_name in [
            "mov,mp4,m4a,3gp,3g2,mj2",
            "matroska,webm",
            "wav",
            "mp3",
            "flac",
            "ogg",
            "mpegts",
            "avi",
            "image2",
            "png_pipe",
            "jpeg_pipe",
            "webp_pipe",
            "gif",
        ] {
            reject_external_reference_demuxer(format_name).unwrap();
        }
    }

    #[test]
    fn whitelist_keeps_file_demuxers_and_drops_devices_and_rejected_formats() {
        let listing = "Formats:\n D.. = Demuxing supported\n .E. = Muxing supported\n ..d = Is a device\n ---\n D   3dostr          3DO STR\n D d alsa            ALSA audio input\n D   concat          Virtual concatenation script\n D   dash            Dynamic Adaptive Streaming over HTTP\n D   hls             Apple HTTP Live Streaming\n D   image2          image2 sequence\n D d lavfi           Libavfilter virtual input device\n D   matroska,webm   Matroska / WebM\n D   mov,mp4,m4a,3gp,3g2,mj2 QuickTime / MOV\n D   wav             WAV / WAVE (Waveform Audio)\n";
        let list = demuxer_whitelist(listing).unwrap();
        assert_eq!(
            list,
            "3dostr,image2,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,wav"
        );
        // Older listings have two flag columns and no device column.
        assert_eq!(
            demuxer_whitelist(" ---\n D  dash  DASH\n D  data  raw data\n DE wav   WAV\n").unwrap(),
            "data,wav"
        );
        assert!(demuxer_whitelist("no table").is_none());
        // FFmpeg 5.1-6.x: two flag columns, `--` separator, unmarked devices.
        let legacy = "File formats:\n D. = Demuxing supported\n .E = Muxing supported\n --\n D  3dostr          3DO STR\n D  alsa            ALSA audio input\n D  hls             Apple HTTP Live Streaming\n D  lavfi           Libavfilter virtual input device\n D  matroska,webm   Matroska / WebM\n DE wav             WAV / WAVE\n D  video4linux2,v4l2 Video4Linux2 device grab\n";
        assert_eq!(
            demuxer_whitelist(legacy).unwrap(),
            "3dostr,matroska,webm,wav"
        );
    }

    #[test]
    fn whitelist_refusal_names_the_demuxer() {
        let error = anyhow::anyhow!(
            "ffprobe exited with exit status: 1: [hls @ 0x5b66f101c840] Format not on whitelist '3dostr,wav'"
        );
        assert_eq!(whitelist_refusal(&error).as_deref(), Some("hls"));
        assert!(whitelist_refusal(&anyhow::anyhow!("ffprobe exited: Invalid data")).is_none());
    }
}

#[cfg(test)]
mod input_tests {
    use super::*;

    #[test]
    fn file_input_canonicalizes_relative_protocol_like_names_and_rejects_nonfiles() {
        let dir = tempfile::tempdir_in(".").unwrap();
        let path = dir.path().join("https:clip.raw");
        std::fs::write(&path, [0; 8]).unwrap();
        let args = Input::file(&path).unwrap().into_args();
        assert_eq!(args[0], "-protocol_whitelist");
        assert_eq!(args[1], "file,pipe");
        assert_eq!(args[2], "-format_whitelist");
        assert!(
            !args[3]
                .to_str()
                .unwrap()
                .split(',')
                .any(|f| REJECTED_DEMUXERS.contains(&f) || INPUT_DEVICES.contains(&f))
        );
        assert_eq!(args[4], "-i");
        assert_eq!(args[5], path.canonicalize().unwrap().as_os_str());
        assert!(Input::file(dir.path()).is_err());
        assert!(Input::file(&dir.path().join("missing")).is_err());
        let pattern = dir.path().join("frame%03d.png");
        std::fs::write(&pattern, [0; 8]).unwrap();
        assert!(Input::file(&pattern).is_err());
    }

    #[test]
    fn raw_file_inputs_keep_explicit_formats_and_receive_the_full_policy() {
        let dir = tempfile::tempdir().unwrap();
        for (format, bytes) in [("f32le", 480 * 4), ("s16le", 480 * 2)] {
            let path = dir.path().join(format!("{format}.raw"));
            std::fs::write(&path, vec![0; bytes]).unwrap();
            let mut args = crate::process::args(&[
                "-v", "error", "-nostdin", "-f", format, "-ar", "48000", "-ac", "1",
            ]);
            Input::file(&path).unwrap().append(&mut args);
            args.extend(crate::process::args(&["-f", "null", "-"]));
            run(&args, Duration::from_secs(10), 65536).unwrap();
        }
    }

    #[test]
    fn typed_synthetic_input_runs_without_file_canonicalization() {
        let mut args = crate::process::args(&["-v", "error", "-nostdin"]);
        Input::lavfi("sine=sample_rate=48000:duration=0.01").append(&mut args);
        args.extend(crate::process::args(&["-f", "null", "-"]));
        run(&args, Duration::from_secs(10), 65536).unwrap();
        for (backend, name) in [
            (CaptureBackend::Avfoundation, ":default"),
            (CaptureBackend::Dshow, "audio=x,volume=0;[a]"),
            (CaptureBackend::Pulse, "default"),
            (CaptureBackend::Alsa, "hw:1"),
        ] {
            let args = Input::capture(backend, name).into_args();
            assert_eq!(
                args,
                crate::process::args(&[
                    "-protocol_whitelist",
                    "file,pipe",
                    "-format_whitelist",
                    backend.name(),
                    "-f",
                    backend.name(),
                    "-i",
                    name
                ])
            );
        }
        assert!(CaptureBackend::from_name("concat").is_err());
        assert!(CaptureBackend::from_name("lavfi").is_err());
    }

    #[test]
    fn planned_input_positions_do_not_parse_option_values_as_inputs() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("source.raw");
        std::fs::write(&path, [0; 8]).unwrap();
        let mut plan = PlannedArgs::new(vec!["-metadata".into(), "-i".into()]);
        Input::file(&path).unwrap().append_plan(&mut plan).unwrap();
        assert_eq!(plan.file_inputs, [7]);
        let mut args = plan.args.clone();
        plan.canonicalize_inputs(&mut args).unwrap();
        assert_eq!(args[1], "-i");
        assert_eq!(Path::new(&args[7]), path.canonicalize().unwrap());
    }

    #[test]
    fn private_caption_inputs_have_narrow_formats_and_local_protocols() {
        for (kind, expected) in [
            (SidecarFormat::WebVtt, "webvtt"),
            (SidecarFormat::Metadata, "ffmetadata"),
        ] {
            let args = Input::sidecar(3, kind).into_args();
            assert_eq!(
                args,
                crate::process::args(&[
                    "-protocol_whitelist",
                    "file,pipe",
                    "-format_whitelist",
                    expected,
                    "-f",
                    expected,
                    "-i",
                    "__SKYWRITE_SIDECAR_3__",
                ])
            );
        }
    }
}
