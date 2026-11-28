//! Explicit generation with durable intent, resumable provider jobs, and provenance.
use crate::digest::bytes_sha256;
use anyhow::{Context, Result, bail};
use base64::Engine;
use clap::{Args, Subcommand};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
const BASE: &str = "https://openrouter.ai/api/v1";
const MAX_REQUEST: usize = 64 * 1024 * 1024;
const MAX_JSON: usize = 64 * 1024 * 1024;
const MAX_IMAGE: usize = 32 * 1024 * 1024;
const MAX_VIDEO: u64 = 512 * 1024 * 1024;
const MAX_PIXELS: u64 = 64 * 1024 * 1024;
const MAX_JOINED_AUDIO: u64 = 128 * 1024 * 1024;
/// Published audio bound: an hour of 48-kHz stereo PCM16 WAV fits.
const MAX_PUBLISHED_AUDIO: u64 = 768 * 1024 * 1024;
#[derive(Debug, Args)]
pub struct Common {
    #[arg(long)]
    pub model: Option<String>,
    /// Optional publication path; original result remains in the job folder.
    #[arg(short, long)]
    pub output: Option<PathBuf>,
    #[arg(long)]
    pub overwrite: bool,
    #[arg(long)]
    pub cache_dir: Option<PathBuf>,
    /// Use cached model metadata; generation itself still uses the network.
    #[arg(long)]
    pub offline: bool,
    /// Validate capabilities without making a paid request.
    #[arg(long)]
    pub dry_run: bool,
    /// Intentional variation identity. Reusing the same take resumes its job.
    #[arg(long)]
    pub take: Option<String>,
}
#[derive(Debug, Args)]
pub struct ImageArgs {
    #[arg(long)]
    pub prompt: String,
    #[arg(long)]
    pub reference: Vec<PathBuf>,
    #[arg(long)]
    pub resolution: Option<String>,
    #[arg(long)]
    pub aspect_ratio: Option<String>,
    #[arg(long)]
    pub seed: Option<u64>,
    #[command(flatten)]
    pub common: Common,
}
#[derive(Debug, Args)]
pub struct VideoArgs {
    #[arg(long)]
    pub prompt: String,
    #[arg(long)]
    pub reference: Vec<PathBuf>,
    #[arg(long, conflicts_with = "reference")]
    pub first_frame: Option<PathBuf>,
    #[arg(long, conflicts_with = "reference")]
    pub last_frame: Option<PathBuf>,
    #[arg(long)]
    pub duration: Option<u32>,
    #[arg(long)]
    pub resolution: Option<String>,
    #[arg(long)]
    pub aspect_ratio: Option<String>,
    #[arg(long)]
    pub seed: Option<u64>,
    #[arg(long)]
    pub audio: Option<bool>,
    /// Wait up to this many seconds. Zero returns a resumable job immediately.
    #[arg(long, default_value_t = 0)]
    pub wait: u64,
    #[command(flatten)]
    pub common: Common,
}
#[derive(Debug, Subcommand)]
pub enum GenerateCommand {
    Image(ImageArgs),
    Video(VideoArgs),
    /// Generate narrated speech through OpenRouter.
    Speech(crate::audio_generation::SpeechArgs),
    /// Generate original music through an audio-output model.
    Music(crate::audio_generation::MusicArgs),
}
#[derive(Debug, Args)]
pub struct VideoUpscaleArgs {
    /// Optional local file for integrity/provenance. OpenRouter needs an HTTPS source.
    #[arg(required_unless_present_any=["source_job","source_url"])]
    pub input: Option<PathBuf>,
    /// Completed Skywrite video job; obtains a fresh signed OpenRouter content URL.
    #[arg(long, conflicts_with = "source_url")]
    pub source_job: Option<String>,
    /// Public HTTPS source you host; alternatively opt into the configured S3/R2 uploader.
    #[arg(long, conflicts_with = "source_job")]
    pub source_url: Option<String>,
    /// Upload/reuse the local MP4 in the explicitly configured public S3/R2 bucket.
    #[arg(long, conflicts_with_all=["source_job", "source_url"])]
    pub upload: bool,
    /// Remove the uploaded source after a verified completed result; resume retries cleanup.
    #[arg(long, requires = "upload")]
    pub delete_upload_after: bool,
    #[arg(long, default_value_t = 2.0)]
    pub factor: f64,
    /// 0 precise, 1 creative. Creative processing may invent details.
    #[arg(long, default_value_t = 0)]
    pub creativity: u8,
    #[arg(long)]
    pub prompt: Option<String>,
    #[arg(long, default_value_t = 0)]
    pub wait: u64,
    #[command(flatten)]
    pub common: Common,
}
#[derive(Debug, Subcommand)]
pub enum UpscaleCommand {
    /// Local FFmpeg Lanczos resizing, without AI or invented detail.
    Image {
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value_t = 2.0)]
        factor: f64,
        #[arg(long)]
        overwrite: bool,
    },
    /// Dedicated OpenRouter video upscaling with resumable jobs.
    Video(VideoUpscaleArgs),
}
#[derive(Debug, Subcommand)]
pub enum JobsCommand {
    List,
    /// Read local state; --refresh polls the known job without resubmitting.
    Status {
        id: String,
        #[arg(long)]
        refresh: bool,
    },
    /// Retrieve/wait for an existing job. Never submits an ordinary job; combined narration requests only its missing sections.
    Resume {
        id: String,
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[arg(long)]
        overwrite: bool,
        #[arg(long, default_value_t = 0)]
        wait: u64,
        /// Adopt a known provider video ID after an ambiguous submit outcome.
        #[arg(long)]
        remote_id: Option<String>,
    },
}
/// Durable job states; serialized names are part of the job record format.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum JobStatus {
    Prepared,
    Submitting,
    Received,
    Pending,
    InProgress,
    Ready,
    Completed,
    Failed,
    Rejected,
    Uncertain,
}
impl JobStatus {
    pub(crate) fn from_value(value: &Value) -> Result<Self> {
        serde_json::from_value(value.clone()).context("invalid generation state")
    }
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Prepared => "prepared",
            Self::Submitting => "submitting",
            Self::Received => "received",
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Ready => "ready",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Rejected => "rejected",
            Self::Uncertain => "uncertain",
        }
    }
    fn video_finished(self) -> bool {
        matches!(self, Self::Completed | Self::Failed)
    }
    fn holds_upload(self) -> bool {
        !matches!(self, Self::Completed | Self::Failed | Self::Rejected)
    }
    fn video_active(self) -> bool {
        matches!(self, Self::Pending | Self::InProgress | Self::Ready)
    }
    fn can_adopt_remote(self) -> bool {
        matches!(self, Self::Submitting | Self::Uncertain)
    }
    fn resume_blocked(self) -> bool {
        matches!(self, Self::Uncertain | Self::Rejected | Self::Failed)
    }
}
impl std::fmt::Display for JobStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}
#[derive(Serialize, Deserialize, Debug, Clone)]
struct Artifact {
    file: String,
    sha256: String,
    media_type: String,
    bytes: u64,
    /// Set only after this version actually decodes these hash-identified bytes.
    decode_validation_version: u32,
    /// Decoded sample peak and RMS for audio, measured once at completion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    levels: Option<Value>,
}
#[derive(Serialize, Deserialize, Debug, Clone)]
struct Job {
    version: u32,
    id: String,
    task: String,
    model: String,
    status: JobStatus,
    created_at: u64,
    updated_at: u64,
    request: Value,
    references: Vec<Value>,
    remote_id: Option<String>,
    generation_id: Option<String>,
    usage: Option<Value>,
    artifact: Option<Artifact>,
    error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    output_text: Option<String>,
    /// Long narration: section job IDs, timing and budget. The joined artifact
    /// is assembled locally from those section jobs, never requested directly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    split: Option<Value>,
}
fn timestamp() -> Result<u64> {
    Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs())
}
fn valid_id(id: &str) -> Result<()> {
    if id.len() != 64 || !id.bytes().all(|c| c.is_ascii_hexdigit()) {
        bail!("job ID must be its 64-character request hash");
    }
    Ok(())
}
fn remote_id(id: &str) -> Result<()> {
    if id.is_empty()
        || id.len() > 256
        || !id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
    {
        bail!("invalid provider video job ID");
    }
    Ok(())
}
fn jobs_root() -> Result<PathBuf> {
    Ok(crate::workspace::personal_home()?.join("jobs"))
}
// Unknown job state must never be mistaken for absence. Inspect the entry
// itself so dangling/special records also reach the validating job reader.
fn job_path_exists(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => {
            Err(error).with_context(|| format!("inspecting job state {}", path.display()))
        }
    }
}
fn open_regular(path: &Path, create: bool) -> Result<File> {
    let mut options = OpenOptions::new();
    options
        .read(true)
        .write(create)
        .create(create)
        .truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW)
            .mode(0o600);
    }
    let file = options
        .open(path)
        .with_context(|| format!("opening {}", path.display()))?;
    if !file.metadata()?.is_file() {
        bail!("job inputs must be regular non-symlink files");
    }
    Ok(file)
}
fn limited(reader: impl Read, max: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    reader.take(max as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > max {
        bail!("generation input/response exceeds {max} bytes");
    }
    Ok(bytes)
}
fn locked_job(id: &str) -> Result<(PathBuf, File)> {
    valid_id(id)?;
    let dir = jobs_root()?.join(id);
    fs::create_dir_all(&dir)?;
    if !fs::symlink_metadata(&dir)?.is_dir() {
        bail!("job directory must not be a symlink");
    }
    // Make the newly created directory chain durable before recording intent.
    #[cfg(unix)]
    for ancestor in dir.canonicalize()?.ancestors() {
        File::open(ancestor)?.sync_all()?;
    }
    let lock = open_regular(&dir.join(".lock"), true)?;
    lock.lock().context("locking generation job")?;
    Ok((dir, lock))
}
fn load_job(dir: &Path) -> Result<Job> {
    let record: Value = serde_json::from_slice(&limited(
        open_regular(&dir.join("job.json"), false)?,
        1024 * 1024,
    )?)?;
    if let Some(artifact) = record.get("artifact").filter(|v| !v.is_null())
        && artifact["decode_validation_version"].as_u64() != Some(1)
    {
        bail!(
            "job record {} was written by an unsupported prerelease build; delete that directory and generate again",
            dir.display()
        );
    }
    let job: Job = serde_json::from_value(record)?;
    if job.version != 1 {
        bail!("unsupported generation job version");
    }
    valid_id(&job.id)?;
    if dir.file_name().and_then(|s| s.to_str()) != Some(job.id.as_str()) {
        bail!("job identity does not match its folder");
    }
    if !matches!(
        job.task.as_str(),
        "image-generation"
            | "video-generation"
            | "video-upscaling"
            | "speech-generation"
            | "music-generation"
    ) {
        bail!("invalid generation task");
    }
    if let Some(id) = &job.remote_id {
        remote_id(id)?;
    }
    if job.status == JobStatus::Completed && job.artifact.is_none() {
        bail!("completed job lacks artifact metadata");
    }
    if job.status.video_active() && job.remote_id.is_none() {
        bail!("active video job lacks provider ID");
    }
    Ok(job)
}
fn save_job(dir: &Path, job: &mut Job) -> Result<()> {
    job.updated_at = timestamp()?;
    let bytes = serde_json::to_vec_pretty(job)?;
    if bytes.len() > 1024 * 1024 {
        bail!("job metadata exceeds one MiB");
    }
    crate::io::atomic_write(&dir.join("job.json"), &bytes, true)?;
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    Ok(())
}
fn artifact_path(dir: &Path, a: &Artifact) -> Result<PathBuf> {
    if !matches!(
        a.file.as_str(),
        "result.png" | "result.jpg" | "result.webp" | "result.mp4" | "result.mp3" | "result.wav"
    ) {
        bail!("invalid job artifact name");
    }
    let expected_mime = match a.file.as_str() {
        "result.png" => "image/png",
        "result.jpg" => "image/jpeg",
        "result.webp" => "image/webp",
        "result.mp4" => "video/mp4",
        "result.mp3" => "audio/mpeg",
        "result.wav" => "audio/wav",
        _ => unreachable!(),
    };
    if a.media_type != expected_mime {
        bail!("job artifact filename disagrees with MIME metadata");
    }
    let max_bytes = match a.media_type.as_str() {
        "video/mp4" => MAX_VIDEO,
        // Joined long narration exceeds one response's 32 MiB receipt bound.
        "audio/mpeg" | "audio/wav" => MAX_JOINED_AUDIO,
        _ => MAX_IMAGE as u64,
    };
    if a.bytes > max_bytes {
        bail!("job artifact exceeds its media byte limit");
    }
    let path = dir.join(&a.file);
    let f = open_regular(&path, false)?;
    if f.metadata()?.len() != a.bytes
        || crate::media::file_sha256_limited(&path, a.bytes)? != a.sha256
    {
        bail!("job artifact integrity check failed");
    }
    Ok(path)
}

/// Decode the actual primary media before recording a completed artifact.
fn validate_generated_media(path: &Path, media_type: &str) -> Result<()> {
    let video = media_type == "video/mp4";
    if video {
        if open_regular(path, false)?.metadata()?.len() > MAX_VIDEO {
            bail!("video result exceeds 512 MiB");
        }
        let media = crate::media::probe_for_timing(path)?;
        if !media.has_video()
            || !media
                .format_name
                .split(',')
                .any(|s| matches!(s, "mov" | "mp4"))
            || media.video().is_none_or(|stream| {
                stream.width.unwrap_or(0) == 0
                    || stream.height.unwrap_or(0) == 0
                    || u64::from(stream.width.unwrap_or(0)) * u64::from(stream.height.unwrap_or(0))
                        > MAX_PIXELS
            })
        {
            bail!("video result must be MP4 with valid dimensions up to 64 megapixels");
        }
    } else {
        if !matches!(media_type, "image/png" | "image/jpeg" | "image/webp") {
            bail!("unsupported generated artifact MIME type");
        }
        let bytes = limited(open_regular(path, false)?, MAX_IMAGE)?;
        let (actual, _) = image_type(&bytes)?;
        let dimensions = imagesize::blob_size(&bytes)?;
        if actual != media_type
            || dimensions.width == 0
            || dimensions.height == 0
            || (dimensions.width as u64).saturating_mul(dimensions.height as u64) > MAX_PIXELS
        {
            bail!("image result MIME or dimensions are invalid");
        }
    }
    let mut args = crate::process::args(&[
        "-v",
        "error",
        "-nostdin",
        "-xerror",
        "-err_detect",
        "explode",
        "-threads",
        "1",
    ]);
    crate::ffmpeg::Input::file(path)?.append(&mut args);
    args.extend(crate::process::args(&["-map", "0:v:0"]));
    if video {
        args.extend(crate::process::args(&["-map", "0:a:0?"]));
    } else {
        args.extend(crate::process::args(&["-frames:v", "1", "-an"]));
    }
    args.extend(crate::process::args(&[
        "-progress",
        "pipe:1",
        "-nostats",
        "-f",
        "null",
        "-",
    ]));
    let decoded = crate::ffmpeg::run(
        &args,
        Duration::from_secs(if video { 180 } else { 30 }),
        1024 * 1024,
    )
    .context("generated media failed decode validation")?;
    if !String::from_utf8_lossy(&decoded.stdout)
        .lines()
        .filter_map(|line| line.strip_prefix("frame="))
        .any(|value| value.trim().parse::<u64>().is_ok_and(|frames| frames > 0))
    {
        bail!("generated media failed decode validation: no video frame decoded");
    }
    Ok(())
}
fn public_job(dir: &Path, job: &Job) -> Result<Value> {
    let mut out = serde_json::to_value(job)?;
    out["job_file"] = json!(dir.join("job.json"));
    if let Some(a) = &job.artifact {
        out["artifact_path"] = json!(artifact_path(dir, a)?);
    }
    out["resume"] = json!(format!("skywrite jobs resume {}", job.id));
    if let Some(peak) = job
        .artifact
        .as_ref()
        .and_then(|a| a.levels.as_ref())
        .and_then(|l| l["peak_dbfs"].as_f64())
        .filter(|p| *p > 0.0)
    {
        out["warnings"] = json!([format!(
            "decoded peak is {peak:+.2} dBFS, above full scale: it clips in fixed-point formats and mixes. Normalize with `skywrite audio` before use."
        )]);
    }
    if is_audio_task(&job.task)
        && job.status == JobStatus::Completed
        && job.usage.as_ref().is_none_or(Value::is_null)
    {
        out["usage_note"] = json!(if job.generation_id.is_some() || job.split.is_some() {
            format!(
                "Cost unknown, not zero: billing had not settled. Run `skywrite jobs status {} --refresh` later to fetch it.",
                job.id
            )
        } else {
            "Cost unknown, not zero: the provider returned no generation ID to look up. Check OpenRouter activity.".to_owned()
        });
    }
    Ok(out)
}
#[derive(Debug)]
struct HttpRejection {
    status: u16,
    message: String,
}
impl std::fmt::Display for HttpRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "OpenRouter HTTP {}: {}", self.status, self.message)
    }
}
impl std::error::Error for HttpRejection {}
/// A submission whose connection failed before any request byte was written
/// (see `openrouter::connect_failure`): nothing reached the provider.
#[derive(Debug)]
struct NotSent(String);
impl std::fmt::Display for NotSent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "could not connect to OpenRouter ({})", self.0)
    }
}
impl std::error::Error for NotSent {}
fn send_failure(error: reqwest::Error) -> anyhow::Error {
    match crate::openrouter::connect_failure(&error) {
        Some(detail) => NotSent(detail).into(),
        None => error.into(),
    }
}
/// A generation command that ended without a result and is not still running.
/// The CLI prints `{"error":{"code","message","job"}}` and exits 1; `job` is the
/// same receipt `jobs status` shows.
#[derive(Debug)]
pub struct JobOutcome {
    /// `not_sent`, `job_not_submitted`, `job_uncertain`, `job_received`,
    /// `job_rejected` or `job_failed`.
    pub code: &'static str,
    pub message: String,
    pub job: Value,
}
impl std::fmt::Display for JobOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for JobOutcome {}
impl JobOutcome {
    pub(crate) fn status(&self) -> Result<JobStatus> {
        JobStatus::from_value(&self.job["status"])
    }
}
/// The outcome code of a job that has no result, or `None` when it completed
/// or is still running at the provider.
fn outcome_code(status: JobStatus) -> Option<&'static str> {
    match status {
        JobStatus::Completed | JobStatus::Pending | JobStatus::InProgress | JobStatus::Ready => {
            None
        }
        JobStatus::Prepared => Some("job_not_submitted"),
        JobStatus::Received => Some("job_received"),
        JobStatus::Submitting | JobStatus::Uncertain => Some("job_uncertain"),
        JobStatus::Rejected => Some("job_rejected"),
        JobStatus::Failed => Some("job_failed"),
    }
}
/// Ends a generation command: the receipt for completed or still-running jobs,
/// a `JobOutcome` error for every other state.
fn conclude(dir: &Path, job: &Job, message: Option<String>) -> Result<Value> {
    let receipt = public_job(dir, job)?;
    let Some(code) = outcome_code(job.status) else {
        return Ok(receipt);
    };
    let message = message.unwrap_or_else(|| {
        format!(
            "job {} is {}: {}",
            job.id,
            job.status,
            job.error.as_deref().unwrap_or("no further detail recorded")
        )
    });
    Err(JobOutcome {
        code,
        message,
        job: receipt,
    }
    .into())
}
struct Transport {
    client: Client,
    key: String,
    base: String,
}
#[cfg(test)]
thread_local! { static TEST_TRANSPORT: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) }; }
#[cfg(test)]
pub(crate) fn with_test_transport<T>(base: &str, work: impl FnOnce() -> T) -> T {
    struct Restore(Option<String>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_TRANSPORT.with(|cell| {
                *cell.borrow_mut() = self.0.take();
            });
        }
    }
    let old = TEST_TRANSPORT.with(|cell| cell.replace(Some(base.into())));
    let _restore = Restore(old);
    work()
}
impl Transport {
    fn new() -> Result<Self> {
        #[cfg(test)]
        if let Some(base) = TEST_TRANSPORT.with(|cell| cell.borrow().clone()) {
            let parsed = url::Url::parse(&base)?;
            if parsed.scheme() != "http" || parsed.host_str() != Some("127.0.0.1") {
                bail!("test transport must be owned loopback HTTP");
            }
            return Ok(Self {
                client: Self::client()?,
                key: "owned-test-fixture".into(),
                base,
            });
        }
        let key = std::env::var("OPENROUTER_API_KEY")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .context("set OPENROUTER_API_KEY for generation/job retrieval")?;
        Ok(Self {
            client: Self::client()?,
            key,
            base: BASE.into(),
        })
    }
    fn client() -> Result<Client> {
        Self::client_with_deadline(Duration::from_secs(300))
    }
    fn client_with_deadline(deadline: Duration) -> Result<Client> {
        Ok(Self::client_builder(deadline).build()?)
    }
    /// No redirects and no client retries: reqwest otherwise resends a request
    /// after an HTTP/2 GOAWAY or REFUSED_STREAM, so a paid POST could be sent
    /// twice, and a connect failure on that resend would hide the first send
    /// from `openrouter::connect_failure`.
    fn client_builder(deadline: Duration) -> reqwest::blocking::ClientBuilder {
        Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(deadline)
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
    }
    fn diagnostic(&self, raw: &str, body: Option<&Value>) -> String {
        let mut message = raw.to_owned();
        if let Some(body) = body {
            let mut urls = Vec::new();
            collect_reference_urls(body, &mut urls);
            for url in urls {
                if !url.is_empty() {
                    message = message.replace(url, "<redacted reference URL>");
                }
            }
        }
        message
            .replace(&self.key, "<redacted API key>")
            .chars()
            .take(2048)
            .collect()
    }
    fn json(&self, path: &str, body: Option<&Value>) -> Result<Value> {
        let url = format!("{}{path}", self.base);
        let request = if let Some(body) = body {
            let encoded = serde_json::to_vec(body)?;
            if encoded.len() > MAX_REQUEST {
                bail!("generation request exceeds 64 MiB");
            }
            self.client
                .post(url)
                .header("Content-Type", "application/json")
                .body(encoded)
        } else {
            self.client.get(url)
        };
        let response = request
            .bearer_auth(&self.key)
            .header("X-Title", "Skywrite")
            .send()
            .map_err(send_failure)?;
        let status = response.status();
        let bytes = limited(response, MAX_JSON)?;
        if !status.is_success() {
            return Err(HttpRejection {
                status: status.as_u16(),
                message: self.diagnostic(&String::from_utf8_lossy(&bytes), body),
            }
            .into());
        }
        let value: Value = serde_json::from_slice(&bytes)
            .context("OpenRouter generation response was not JSON")?;
        if !value["error"].is_null() {
            bail!(
                "OpenRouter generation error: {}",
                self.diagnostic(&value["error"].to_string(), body)
            );
        }
        Ok(value)
    }
    fn content(&self, id: &str, destination: &Path) -> Result<()> {
        remote_id(id)?;
        let mut url = url::Url::parse(&format!("{}/videos/{id}/content?index=0", self.base))?;
        let origin = url.origin();
        for hop in 0..5 {
            let response = if hop == 0 {
                self.client
                    .get(url.clone())
                    .bearer_auth(&self.key)
                    .send()
                    .map_err(|e| e.without_url())?
            } else {
                if cfg!(test) && url.origin() == origin {
                    self.client
                        .get(url.clone())
                        .send()
                        .map_err(|e| e.without_url())?
                } else {
                    crate::public_access::public_download_client(&url)?
                        .get(url.clone())
                        .send()
                        .map_err(|e| e.without_url())?
                }
            };
            if response.status().is_redirection() {
                let location = response
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .context("video redirect lacks Location")?
                    .to_str()?;
                url = url.join(location)?;
                if url.origin() != origin || !cfg!(test) {
                    crate::public_access::validate_public_url(&url)?;
                }
                continue;
            }
            if !response.status().is_success() {
                bail!("video content download HTTP {}", response.status());
            }
            if response.content_length().is_some_and(|n| n > MAX_VIDEO) {
                bail!("video output exceeds 512 MiB");
            }
            let mut output = File::create(destination)?;
            let count = std::io::copy(&mut response.take(MAX_VIDEO + 1), &mut output)?;
            if count > MAX_VIDEO {
                bail!("video output exceeds 512 MiB");
            }
            output.sync_all()?;
            return Ok(());
        }
        bail!("too many video content redirects")
    }
}
fn prompt_check(prompt: &str) -> Result<()> {
    if prompt.trim().is_empty() || prompt.len() > 32 * 1024 {
        bail!("prompt must contain 1..32768 bytes");
    }
    Ok(())
}
fn image_type(bytes: &[u8]) -> Result<(&'static str, &'static str)> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Ok(("image/png", "png"))
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        Ok(("image/jpeg", "jpg"))
    } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        Ok(("image/webp", "webp"))
    } else {
        bail!("only real PNG/JPEG/WebP raster images are supported");
    }
}
fn image_bytes(path: &Path) -> Result<(Vec<u8>, String)> {
    let bytes = limited(open_regular(path, false)?, 16 * 1024 * 1024)?;
    let (mime, _) = image_type(&bytes)?;
    let size = imagesize::blob_size(&bytes)?;
    if size.width == 0
        || size.height == 0
        || (size.width as u64).saturating_mul(size.height as u64) > MAX_PIXELS
    {
        bail!("image reference exceeds 64 megapixels");
    }
    Ok((bytes, mime.into()))
}
fn add_image(path: &Path, refs: &mut Vec<Value>) -> Result<Value> {
    let (bytes, mime) = image_bytes(path)?;
    let retained: u64 = refs.iter().filter_map(|r| r["bytes"].as_u64()).sum();
    if retained.saturating_add(bytes.len() as u64) > 32 * 1024 * 1024 {
        bail!("combined image references exceed 32 MiB");
    }
    let hash = bytes_sha256(&bytes);
    refs.push(
        json!({"path":path.canonicalize()?,"sha256":hash,"media_type":mime,"bytes":bytes.len()}),
    );
    Ok(
        json!({"type":"image_url","image_url":{"url":format!("data:{mime};base64,{}",base64::engine::general_purpose::STANDARD.encode(bytes))}}),
    )
}
fn image_parameter(model: &Value, body: &mut Value, key: &str, value: Option<Value>) -> Result<()> {
    let Some(value) = value else { return Ok(()) };
    let cap = &model["supported_parameters"][key];
    if cap.is_null() {
        bail!("model does not advertise {key} support");
    }
    match cap["type"].as_str() {
        Some("enum") if !cap["values"].as_array().is_some_and(|v| v.contains(&value)) => {
            bail!("unsupported {key}; model accepts {}", cap["values"])
        }
        Some("range") => {
            let n = value.as_f64().context("numeric model parameter required")?;
            if n < cap["min"].as_f64().unwrap_or(f64::NEG_INFINITY)
                || n > cap["max"].as_f64().unwrap_or(f64::INFINITY)
            {
                bail!("{key} is outside model capability range");
            }
        }
        _ => {}
    }
    body[key] = value;
    Ok(())
}
fn video_enum(
    model: &Value,
    body: &mut Value,
    key: &str,
    field: &str,
    value: Option<Value>,
) -> Result<()> {
    let Some(value) = value else { return Ok(()) };
    if !model[field].as_array().is_some_and(|v| v.contains(&value)) {
        bail!("unsupported {key}; model advertises {}", model[field]);
    }
    body[key] = value;
    Ok(())
}
fn collect_reference_urls<'a>(value: &'a Value, urls: &mut Vec<&'a str>) {
    match value {
        Value::Object(object) => {
            for (key, value) in object {
                if matches!(key.as_str(), "image_url" | "video_url")
                    && let Some(url) = value["url"].as_str()
                {
                    urls.push(url);
                }
                collect_reference_urls(value, urls);
            }
        }
        Value::Array(values) => {
            for value in values {
                collect_reference_urls(value, urls);
            }
        }
        _ => {}
    }
}
fn sanitized_request(body: &Value) -> Value {
    fn hide(value: &mut Value) {
        match value {
            Value::Object(object) => {
                for (key, value) in object {
                    if matches!(key.as_str(), "image_url" | "video_url") && value["url"].is_string()
                    {
                        value["url"] = json!("<content-addressed local reference>");
                    } else {
                        hide(value);
                    }
                }
            }
            Value::Array(values) => {
                for value in values {
                    hide(value);
                }
            }
            _ => {}
        }
    }
    let mut value = body.clone();
    hide(&mut value);
    value
}

struct Prepared {
    task: String,
    model: String,
    body: Value,
    references: Vec<Value>,
    common: Common,
    wait: u64,
}
thread_local! {
    static EXPECTED_PROJECT_JOB: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}
/// Bind a project's durable admission to the exact request assembled by adapters.
/// Rechecking at submit closes input/model changes between planning and execution.
pub(crate) fn execute_generate_planned(command: GenerateCommand, expected: &str) -> Result<Value> {
    struct Restore(Option<String>);
    impl Drop for Restore {
        fn drop(&mut self) {
            EXPECTED_PROJECT_JOB.with(|cell| {
                *cell.borrow_mut() = self.0.take();
            });
        }
    }
    let old = EXPECTED_PROJECT_JOB.with(|cell| cell.replace(Some(expected.into())));
    let _restore = Restore(old);
    execute_generate(command)
}
pub fn execute_generate(command: GenerateCommand) -> Result<Value> {
    let prepared = match command {
        GenerateCommand::Speech(args) => return crate::audio_generation::speech(args),
        GenerateCommand::Music(args) => return crate::audio_generation::music(args),
        GenerateCommand::Image(args) => {
            prompt_check(&args.prompt)?;
            let model =
                crate::models::resolve_model("image-generation", args.common.model.as_deref())?;
            let caps = crate::models::find_model(
                "image-generation",
                &model,
                args.common.cache_dir.as_deref(),
                args.common.offline,
            )?;
            let mut body = json!({"model":model,"prompt":args.prompt,"n":1});
            let mut references = Vec::new();
            image_parameter(
                &caps,
                &mut body,
                "resolution",
                args.resolution.map(Value::String),
            )?;
            image_parameter(
                &caps,
                &mut body,
                "aspect_ratio",
                args.aspect_ratio.map(Value::String),
            )?;
            image_parameter(&caps, &mut body, "seed", args.seed.map(|s| json!(s)))?;
            if !args.reference.is_empty() {
                let cap = &caps["supported_parameters"]["input_references"];
                let max = cap["max"].as_u64().unwrap_or(0);
                if args.reference.len() as u64 > max
                    || (args.reference.len() as u64) < cap["min"].as_u64().unwrap_or(0)
                {
                    bail!("image reference count is outside model capability range");
                }
                body["input_references"] = Value::Array(
                    args.reference
                        .iter()
                        .map(|p| add_image(p, &mut references))
                        .collect::<Result<_>>()?,
                );
            } else if caps["supported_parameters"]["input_references"]["min"]
                .as_u64()
                .unwrap_or(0)
                > 0
            {
                bail!("this image model requires references");
            }
            Prepared {
                task: "image-generation".into(),
                model,
                body,
                references,
                common: args.common,
                wait: 0,
            }
        }
        GenerateCommand::Video(args) => {
            prompt_check(&args.prompt)?;
            wait_check(args.wait)?;
            let model =
                crate::models::resolve_model("video-generation", args.common.model.as_deref())?;
            let caps = crate::models::find_model(
                "video-generation",
                &model,
                args.common.cache_dir.as_deref(),
                args.common.offline,
            )?;
            let mut body = json!({"model":model,"prompt":args.prompt});
            let mut references = Vec::new();
            video_enum(
                &caps,
                &mut body,
                "duration",
                "supported_durations",
                args.duration.map(|v| json!(v)),
            )?;
            video_enum(
                &caps,
                &mut body,
                "resolution",
                "supported_resolutions",
                args.resolution.map(Value::String),
            )?;
            video_enum(
                &caps,
                &mut body,
                "aspect_ratio",
                "supported_aspect_ratios",
                args.aspect_ratio.map(Value::String),
            )?;
            if let Some(seed) = args.seed {
                if caps["seed"] != true {
                    bail!("model does not advertise seed support");
                }
                body["seed"] = json!(seed);
            }
            if let Some(audio) = args.audio {
                if audio && caps["generate_audio"] != true {
                    bail!("model does not advertise audio generation");
                }
                body["generate_audio"] = json!(audio);
            }
            let mut frames = Vec::new();
            for (kind, path) in [
                ("first_frame", args.first_frame),
                ("last_frame", args.last_frame),
            ] {
                if let Some(path) = path {
                    if !caps["supported_frame_images"]
                        .as_array()
                        .is_some_and(|a| a.contains(&json!(kind)))
                    {
                        bail!("model does not advertise {kind} support");
                    }
                    let mut frame = add_image(&path, &mut references)?;
                    frame["frame_type"] = json!(kind);
                    frames.push(frame);
                }
            }
            if model == "minimax/hailuo-3-max" && frames.len() > 1 {
                bail!(
                    "H3 Max supports one keyframe per request: choose --first-frame OR --last-frame"
                );
            }
            if !frames.is_empty() {
                body["frame_images"] = json!(frames);
            }
            if !args.reference.is_empty() {
                if !caps["architecture"]["input_modalities"]
                    .as_array()
                    .is_some_and(|v| v.contains(&json!("image")))
                {
                    bail!("model does not advertise image reference input");
                }
                if args.reference.len() > 10 {
                    bail!("at most ten video reference images are supported");
                }
                body["input_references"] = Value::Array(
                    args.reference
                        .iter()
                        .map(|p| add_image(p, &mut references))
                        .collect::<Result<_>>()?,
                );
            }
            Prepared {
                task: "video-generation".into(),
                model,
                body,
                references,
                common: args.common,
                wait: args.wait,
            }
        }
    };
    submit(prepared)
}
fn wait_check(wait: u64) -> Result<()> {
    if wait > 1800 {
        bail!("wait must be at most 1800 seconds");
    }
    Ok(())
}
fn validate_output(output: Option<&Path>, inputs: &[Value], overwrite: bool) -> Result<()> {
    if let Some(path) = output {
        let absolute = if path.is_absolute() {
            path.to_owned()
        } else {
            std::env::current_dir()?.join(path)
        };
        let mut parent = absolute.parent().context("output lacks parent")?;
        while !parent.exists() {
            parent = parent.parent().context("output lacks existing ancestor")?;
        }
        let root = jobs_root()?;
        if root.exists() && parent.canonicalize()?.starts_with(root.canonicalize()?) {
            bail!(
                "publication cannot overwrite internal generation job files; choose another output folder"
            );
        }
        if path.exists() {
            let actual = path.canonicalize()?;
            if inputs
                .iter()
                .any(|v| v["path"].as_str().is_some_and(|p| Path::new(p) == actual))
            {
                bail!("output would overwrite a reference input");
            }
            if !overwrite {
                bail!("output exists; use --overwrite to replace it");
            }
        }
        let extension = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_lowercase();
        if !["png", "jpg", "jpeg", "webp", "mp4", "mp3", "wav"].contains(&extension.as_str()) {
            bail!("output must have PNG/JPEG/WebP/MP4/MP3/WAV extension");
        }
    }
    Ok(())
}
fn submit(prepared: Prepared) -> Result<Value> {
    submit_with(prepared, None)
}
fn submit_with(prepared: Prepared, transport: Option<&Transport>) -> Result<Value> {
    submit_with_upload(prepared, transport, None)
}
fn submit_with_upload(
    prepared: Prepared,
    transport: Option<&Transport>,
    upload: Option<crate::storage::UploadPlan>,
) -> Result<Value> {
    let Prepared {
        task,
        model,
        body,
        references,
        common,
        wait,
    } = prepared;
    if let Some(take) = &common.take
        && (take.is_empty() || take.len() > 128 || take.chars().any(char::is_control))
    {
        bail!("take identity must be 1..128 printable bytes");
    }
    validate_output(common.output.as_deref(), &references, common.overwrite)?;
    if let Some(output) = &common.output {
        let ext = output
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let compatible = match task.as_str() {
            "image-generation" => matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp"),
            "speech-generation" | "music-generation" => matches!(ext.as_str(), "mp3" | "wav"),
            _ => ext == "mp4",
        };
        if !compatible {
            bail!("output extension does not match requested media kind");
        }
    }

    let mut identity_body = body.clone();
    if task == "video-upscaling" {
        identity_body["input_references"][0]["video_url"]["url"] = references
            .first()
            .and_then(|r| r.get("sha256"))
            .cloned()
            .context("upscale source lacks stable identity")?;
    }
    let encoded = serde_json::to_vec(&body)?;
    if encoded.len() > MAX_REQUEST {
        bail!("generation request exceeds 64 MiB");
    }
    let id = crate::digest::cache_key(&[
        b"skywrite-generation-v1",
        task.as_bytes(),
        &serde_json::to_vec(&identity_body)?,
        common.take.as_deref().unwrap_or("").as_bytes(),
    ]);
    EXPECTED_PROJECT_JOB.with(|cell| -> Result<()> {
        if cell
            .borrow()
            .as_ref()
            .is_some_and(|expected| expected != &id)
        {
            bail!("project planned identity changed before generation; no request submitted");
        }
        Ok(())
    })?;
    let request = sanitized_request(&body);
    if common.dry_run {
        return Ok(
            json!({"dry_run":true,"id":id,"task":task,"model":model,"request":request,"references":references,"paid_request":false,"note":"Pricing comes from selected model catalog/endpoint; this preview is not a quote."}),
        );
    }
    let requested_cleanup = references
        .first()
        .and_then(|r| r["cleanup_requested"].as_bool())
        .unwrap_or(false);
    let (dir, _lock) = locked_job(&id)?;
    let mut job = if job_path_exists(&dir.join("job.json"))? {
        load_job(&dir)?
    } else {
        let now = timestamp()?;
        let mut job = Job {
            version: 1,
            id,
            task,
            model,
            status: JobStatus::Prepared,
            created_at: now,
            updated_at: now,
            request,
            references,
            remote_id: None,
            generation_id: None,
            usage: None,
            artifact: None,
            error: None,
            output_text: None,
            split: None,
        };
        save_job(&dir, &mut job)?;
        job
    };
    let initial_status = job.status;
    // A later explicit cleanup request may strengthen this same upload's policy.
    if let Some(plan) = &upload {
        let mut changed = false;
        if requested_cleanup
            && let Some(reference) = job.references.first_mut()
            && reference["storage_upload"] == serde_json::to_value(&plan.record)?
            && reference["cleanup_requested"] != true
        {
            reference["cleanup_requested"] = json!(true);
            if reference["cleanup_status"] != "deleted" {
                reference["cleanup_status"] = json!("pending");
            }
            changed = true;
        }
        if changed {
            save_job(&dir, &mut job)?;
        }
    }
    if job.status == JobStatus::Prepared {
        let owned;
        let transport = match transport {
            Some(t) => t,
            None => {
                owned = Transport::new()?;
                &owned
            }
        };
        // No remote storage work for completed, active, or uncertain jobs. Intent
        // already exists on disk before uploading, and before the paid POST.
        if let Some(plan) = &upload {
            let _storage_lock = crate::storage::operation_lock()?;
            crate::storage::ensure_uploaded(plan)?;
        }
        job.status = JobStatus::Submitting;
        job.error = None;
        save_job(&dir, &mut job)?;
        match transport.generated_response(&job.task, &body, &dir) {
            Ok(response) => {
                if let Err(error) = record_response(&dir, &mut job, &response) {
                    // An answer that cannot be recorded while still submitting:
                    // the provider may be working on it, so it is uncertain.
                    if job.status != JobStatus::Submitting {
                        return Err(error);
                    }
                    recover_audio_generation_id(&dir, &mut job)?;
                    job.status = JobStatus::Uncertain;
                    job.error = Some(format!(
                        "Submission outcome uncertain: the provider's answer could not be recorded: {error:#}. {}",
                        uncertain_advice(&job)
                    ));
                    save_job(&dir, &mut job)?;
                    let message = format!("{}; job {}", job.error.as_deref().unwrap(), job.id);
                    return conclude(&dir, &job, Some(message));
                }
            }
            Err(error) if error.downcast_ref::<NotSent>().is_some() => {
                // Provably never sent: the job may be submitted again, but only
                // when the user reruns the command.
                job.status = JobStatus::Prepared;
                job.error = Some(format!(
                    "Not sent: {error}. No request reached the provider, so nothing was billed; rerun the same command to submit it. Skywrite does not retry automatically."
                ));
                save_job(&dir, &mut job)?;
                let receipt = public_job(&dir, &job)?;
                return Err(JobOutcome {
                    code: "not_sent",
                    message: format!("{} Job {}.", job.error.as_deref().unwrap(), job.id),
                    job: receipt,
                }
                .into());
            }
            Err(error) => {
                recover_audio_generation_id(&dir, &mut job)?;
                let rejected = error.downcast_ref::<HttpRejection>().is_some_and(|e| {
                    matches!(e.status, 400 | 401 | 402 | 403 | 404 | 413 | 422 | 429)
                });
                job.status = if rejected {
                    JobStatus::Rejected
                } else {
                    JobStatus::Uncertain
                };
                job.error = Some(if rejected {
                    format!(
                        "Submission rejected: {error:#}. Correct the request and use a new --take to explicitly retry this identity."
                    )
                } else {
                    format!(
                        "Submission outcome uncertain: {error:#}. {}",
                        uncertain_advice(&job)
                    )
                });
                save_job(&dir, &mut job)?;
                let message = format!("{}; job {}", job.error.as_deref().unwrap(), job.id);
                return conclude(&dir, &job, Some(message));
            }
        }
    }
    if job.status == JobStatus::Submitting
        && is_synchronous_task(&job.task)
        && dir.join("response.json").is_file()
    {
        job.status = JobStatus::Received;
        save_job(&dir, &mut job)?;
    }
    if job.status == JobStatus::Submitting {
        recover_audio_generation_id(&dir, &mut job)?;
        job.status = JobStatus::Uncertain;
        job.error = Some(format!(
            "Previous process stopped during submission. {}",
            uncertain_advice(&job)
        ));
        save_job(&dir, &mut job)?;
    }
    if job.status == JobStatus::Received {
        let response: Value = serde_json::from_slice(&limited(
            open_regular(&dir.join("response.json"), false)?,
            MAX_JSON,
        )?)?;
        complete_received(&dir, &mut job, &response)?;
    }
    if job.remote_id.is_some() && !job.status.video_finished() {
        let owned;
        let t = match transport {
            Some(t) => t,
            None => {
                owned = Transport::new()?;
                &owned
            }
        };
        refresh_video(&dir, &mut job, t, wait)?;
    }
    if initial_status != JobStatus::Completed {
        settle_audio_billing(&dir, &mut job, transport)?;
    }
    cleanup_job_uploads(&dir, &mut job)?;
    if let Some(output) = common.output.as_deref()
        && job.status == JobStatus::Completed
    {
        publish(&dir, &job, output, common.overwrite)?;
    }
    conclude(&dir, &job, None)
}
fn complete_image(dir: &Path, job: &mut Job, response: &Value) -> Result<()> {
    let data = response["data"]
        .as_array()
        .context("image response lacks data array")?;
    if data.len() != 1 {
        bail!("expected exactly one image result");
    }
    let encoded = data[0]["b64_json"]
        .as_str()
        .context("image response lacks base64 data")?;
    if encoded.len() > MAX_IMAGE * 4 / 3 + 4 {
        bail!("image result exceeds 32 MiB");
    }
    let bytes = base64::engine::general_purpose::STANDARD.decode(encoded)?;
    if bytes.len() > MAX_IMAGE {
        bail!("image result exceeds 32 MiB");
    }
    let (mime, extension) = image_type(&bytes)?;
    let dimensions = imagesize::blob_size(&bytes)?;
    if dimensions.width == 0
        || dimensions.height == 0
        || (dimensions.width as u64).saturating_mul(dimensions.height as u64) > MAX_PIXELS
    {
        bail!("image result exceeds 64 megapixels");
    }
    if let Some(declared) = data[0]["media_type"].as_str()
        && declared != mime
    {
        bail!("provider image MIME disagrees with actual bytes");
    }
    let file = format!("result.{extension}");
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    temp.write_all(&bytes)?;
    temp.as_file().sync_all()?;
    if let Err(error) = validate_generated_media(temp.path(), mime) {
        job.error = Some(format!("Provider image result is not decodable: {error:#}"));
        if let Some(usage) = response.get("usage") {
            job.usage = Some(usage.clone());
        }
        save_job(dir, job)?;
        bail!("{}; job {}", job.error.as_deref().unwrap(), job.id);
    }
    temp.persist(dir.join(&file)).map_err(|e| e.error)?;
    job.artifact = Some(Artifact {
        sha256: crate::media::file_sha256_limited(&dir.join(&file), bytes.len() as u64)?,
        file,
        media_type: mime.into(),
        bytes: bytes.len() as u64,
        decode_validation_version: 1,
        levels: None,
    });
    job.usage = response.get("usage").cloned();
    job.status = JobStatus::Completed;
    job.error = None;
    save_job(dir, job)?;
    Ok(())
}
fn update_video(dir: &Path, job: &mut Job, response: &Value) -> Result<()> {
    let status = response["status"]
        .as_str()
        .context("video response lacks status")?;
    job.status = match JobStatus::from_value(&response["status"])? {
        JobStatus::Pending => JobStatus::Pending,
        JobStatus::InProgress => JobStatus::InProgress,
        JobStatus::Completed => JobStatus::Ready,
        JobStatus::Failed => JobStatus::Failed,
        JobStatus::Prepared
        | JobStatus::Submitting
        | JobStatus::Received
        | JobStatus::Ready
        | JobStatus::Rejected
        | JobStatus::Uncertain => {
            bail!("unknown video job status {status}");
        }
    };
    if let Some(usage) = response.get("usage") {
        job.usage = Some(usage.clone());
    }
    if let Some(id) = response["generation_id"].as_str() {
        job.generation_id = Some(id.chars().take(256).collect());
    }
    if job.status == JobStatus::Failed {
        job.error = Some(response["error"].to_string().chars().take(2048).collect());
    }
    save_job(dir, job)
}
fn refresh_video(dir: &Path, job: &mut Job, transport: &Transport, wait: u64) -> Result<()> {
    wait_check(wait)?;
    let start = Instant::now();
    loop {
        if job.status.video_finished() {
            return Ok(());
        }
        let id = job
            .remote_id
            .clone()
            .context("job has no provider ID; cannot resume an uncertain submission")?;
        remote_id(&id)?;
        if job.status != JobStatus::Ready {
            let response = transport.json(&format!("/videos/{id}"), None)?;
            update_video(dir, job, &response)?;
        }
        if job.status == JobStatus::Ready {
            let temp = tempfile::NamedTempFile::new_in(dir)?;
            transport.content(&id, temp.path())?;
            let media = crate::media::probe(temp.path())?;
            if !media.has_video()
                || !media
                    .format_name
                    .split(',')
                    .any(|s| matches!(s, "mov" | "mp4"))
            {
                bail!("provider output is not an MP4 video");
            }
            if media.video().is_some_and(|s| {
                u64::from(s.width.unwrap_or(0)) * u64::from(s.height.unwrap_or(0)) > MAX_PIXELS
            }) {
                bail!("video output exceeds 64 megapixels per frame");
            }
            if let Err(error) = validate_generated_media(temp.path(), "video/mp4") {
                job.error = Some(format!("Provider video result is not decodable: {error:#}"));
                save_job(dir, job)?;
                bail!("{}; job {}", job.error.as_deref().unwrap(), job.id);
            }
            let sha256 = crate::media::file_sha256_limited(temp.path(), MAX_VIDEO)?;
            let bytes = temp.as_file().metadata()?.len();
            temp.persist(dir.join("result.mp4")).map_err(|e| e.error)?;
            job.artifact = Some(Artifact {
                file: "result.mp4".into(),
                sha256,
                media_type: "video/mp4".into(),
                bytes,
                decode_validation_version: 1,
                levels: None,
            });
            job.status = JobStatus::Completed;
            job.error = None;
            save_job(dir, job)?;
            return Ok(());
        }
        if job.status == JobStatus::Failed || start.elapsed() >= Duration::from_secs(wait) {
            return Ok(());
        }
        std::thread::sleep(
            Duration::from_secs(2).min(Duration::from_secs(wait).saturating_sub(start.elapsed())),
        );
    }
}
/// Persist every directory link, deepest first, including newly created parents.
/// Call after creation/rename and before recording durable dependent state.
pub(crate) fn sync_directory_chain(path: &Path) -> Result<()> {
    #[cfg(unix)]
    for ancestor in path.canonicalize()?.ancestors() {
        File::open(ancestor)?.sync_all()?;
    }
    Ok(())
}
/// Recreate only a genuinely missing publication from an already completed,
/// hash-verified local job. Compare converted bytes before publishing anything.
pub(crate) fn restore_project_publication(id: &str, output: &Path, hash: &str) -> Result<()> {
    let (dir, _lock) = locked_job(id)?;
    let job = load_job(&dir)?;
    if job.status != JobStatus::Completed {
        bail!("completed project publication lacks a completed local job");
    }
    let scratch = tempfile::tempdir()?;
    let expected = scratch
        .path()
        .join(output.file_name().context("output has no filename")?);
    publish(&dir, &job, &expected, false)?;
    if crate::media::file_sha256(&expected)? != hash {
        bail!("local job publication disagrees with completed project hash");
    }
    // publish uses kernel no-clobber even if a file appeared since absence check.
    publish(&dir, &job, output, false)
}
/// Reconcile publication after a project crash without touching the existing output.
/// Conversion can change bytes, so compare against the same publisher's result,
/// rather than the provider artifact hash. The project lock precedes this job lock.
pub(crate) fn verify_project_publication(id: &str, output: &Path) -> Result<Value> {
    let (dir, _lock) = locked_job(id)?;
    let job = load_job(&dir)?;
    if job.status != JobStatus::Completed {
        bail!("existing output belongs to an unfinished job");
    }
    let scratch = tempfile::tempdir()?;
    let expected = scratch
        .path()
        .join(output.file_name().context("output has no filename")?);
    publish(&dir, &job, &expected, false)?;
    if crate::media::file_sha256_limited(output, fs::metadata(&expected)?.len())?
        != crate::media::file_sha256(&expected)?
    {
        bail!("existing output does not match recorded job publication");
    }
    File::open(output)?.sync_all()?;
    sync_directory_chain(output.parent().unwrap_or(Path::new(".")))?;
    public_job(&dir, &job)
}
fn publish(dir: &Path, job: &Job, output: &Path, overwrite: bool) -> Result<()> {
    validate_output(Some(output), &job.references, overwrite)?;
    let artifact = job
        .artifact
        .as_ref()
        .context("completed job lacks artifact")?;
    let source = artifact_path(dir, artifact)?;
    if output.exists() && output.canonicalize()? == source.canonicalize()? {
        bail!("publication path is protected job artifact");
    }
    let extension = output
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();
    if is_audio_task_mime(&artifact.media_type) {
        return publish_audio(&source, output, &extension, overwrite);
    }
    if artifact.media_type == "video/mp4" && extension != "mp4" {
        bail!("video publication requires .mp4");
    }
    if artifact.media_type != "video/mp4" && extension == "mp4" {
        bail!("image publication requires PNG/JPEG/WebP");
    }
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let temp = tempfile::Builder::new()
        .suffix(&format!(".{extension}"))
        .tempfile_in(parent)?;
    let cleanup = crate::process::CleanupGuard::new(temp.path())?;
    let same = matches!(
        (artifact.media_type.as_str(), extension.as_str()),
        ("image/png", "png")
            | ("image/jpeg", "jpg" | "jpeg")
            | ("image/webp", "webp")
            | ("video/mp4", "mp4")
    );
    if same {
        fs::copy(&source, temp.path())?;
    } else {
        let mut args = crate::process::args(&["-v", "error", "-nostdin", "-y"]);
        crate::ffmpeg::Input::file(&source)?.append(&mut args);
        args.extend(crate::process::args(&["-frames:v", "1"]));
        args.push(temp.path().as_os_str().to_owned());
        crate::ffmpeg::run(&args, Duration::from_secs(60), 1024 * 1024)?;
    }
    temp.as_file().sync_all()?;
    if overwrite {
        temp.persist(output).map_err(|e| e.error)?;
    } else {
        crate::io::persist_new(temp, output)?;
    }
    drop(cleanup);
    sync_directory_chain(parent)?;
    Ok(())
}
/// Read atomic job snapshots while holding the storage lock; never take job locks here.
pub fn active_storage_uploads(exclude: Option<&str>) -> Result<std::collections::HashSet<String>> {
    let root = jobs_root()?;
    let mut active = std::collections::HashSet::new();
    if !job_path_exists(&root)? {
        return Ok(active);
    }
    if !fs::symlink_metadata(&root)?.is_dir() {
        bail!("generation jobs root must be a non-symlink directory");
    }
    for (index, entry) in fs::read_dir(root)?.enumerate() {
        if index >= 10000 {
            bail!("active upload scan exceeds 10000 job entries; no objects were deleted");
        }
        let entry = entry?;
        let name = entry.file_name();
        let Some(id) = name.to_str() else { continue };
        if exclude == Some(id) || valid_id(id).is_err() {
            continue;
        }
        let kind = entry.file_type()?;
        if kind.is_symlink() {
            bail!(
                "cannot inspect symlink generation job directory {}",
                entry.path().display()
            );
        }
        if !kind.is_dir() || !job_path_exists(&entry.path().join("job.json"))? {
            continue;
        }
        let job = load_job(&entry.path())?;
        if !job.status.holds_upload() {
            continue;
        }
        for reference in job.references {
            if let Some(value) = reference.get("storage_upload") {
                let record: crate::storage::UploadRecord = serde_json::from_value(value.clone())?;
                record.validate()?;
                active.insert(record.identity()?);
            }
        }
    }
    Ok(active)
}
fn cleanup_job_uploads(dir: &Path, job: &mut Job) -> Result<()> {
    // Even known failures retain uploads: callers can reuse or explicitly purge them.
    if job.status != JobStatus::Completed {
        return Ok(());
    }
    let candidates: Vec<_> = job
        .references
        .iter()
        .enumerate()
        .filter_map(|(index, reference)| {
            (reference["cleanup_requested"] == true && reference["cleanup_status"] != "deleted")
                .then(|| {
                    reference
                        .get("storage_upload")
                        .cloned()
                        .map(|record| (index, record))
                })
                .flatten()
        })
        .collect();
    if candidates.is_empty() {
        return Ok(());
    }
    artifact_path(
        dir,
        job.artifact
            .as_ref()
            .context("completed job lacks artifact")?,
    )?;
    for (index, value) in candidates {
        let result = (|| -> Result<bool> {
            let record: crate::storage::UploadRecord = serde_json::from_value(value)?;
            record.validate()?;
            let _storage_lock = crate::storage::operation_lock()?;
            if active_storage_uploads(Some(&job.id))?.contains(&record.identity()?) {
                return Ok(false);
            }
            crate::storage::delete_upload(&record)?;
            Ok(true)
        })();
        let reference = &mut job.references[index];
        match result {
            Ok(true) => {
                reference["cleanup_status"] = json!("deleted");
                reference.as_object_mut().unwrap().remove("cleanup_error");
            }
            Ok(false) => {
                reference["cleanup_status"] = json!("deferred_active_job");
            }
            Err(error) => {
                reference["cleanup_status"] = json!("failed");
                reference["cleanup_error"] =
                    json!(format!("{error:#}").chars().take(1024).collect::<String>());
            }
        }
        save_job(dir, job)?;
    }
    Ok(())
}
pub fn execute_jobs(command: JobsCommand) -> Result<Value> {
    match command {
        JobsCommand::List => {
            let root = jobs_root()?;
            if !job_path_exists(&root)? {
                return Ok(json!({"jobs":[]}));
            }
            let mut jobs = Vec::new();
            for (n, entry) in fs::read_dir(root)?.enumerate() {
                if n >= 10000 {
                    bail!("job listing exceeds 10000 entries");
                }
                let entry = entry?;
                let name = entry.file_name();
                let Some(id) = name.to_str() else { continue };
                if valid_id(id).is_ok()
                    && entry.file_type()?.is_dir()
                    && job_path_exists(&entry.path().join("job.json"))?
                {
                    let job = load_job(&entry.path())?;
                    jobs.push(json!({"id":job.id,"task":job.task,"model":job.model,"status":job.status,"created_at":job.created_at}));
                }
            }
            jobs.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
            Ok(json!({"jobs":jobs}))
        }
        JobsCommand::Status { id, refresh } => {
            let (dir, _lock) = locked_job(&id)?;
            let mut job = load_job(&dir)?;
            if refresh && job.remote_id.is_some() && !job.status.video_finished() {
                refresh_video(&dir, &mut job, &Transport::new()?, 0)?;
            }
            if refresh
                && job.usage.as_ref().is_none_or(Value::is_null)
                && let Some(split) = &job.split
                && let Some(sections) = split["sections"].as_array()
                && !sections.is_empty()
            {
                let mut total = Some(0.0);
                let mut seen = std::collections::BTreeSet::new();
                for section in sections {
                    let id = section["job_id"].as_str().context("section lacks job ID")?;
                    if !seen.insert(id) {
                        continue;
                    }
                    let receipt = execute_jobs(JobsCommand::Status {
                        id: id.into(),
                        refresh: true,
                    })?;
                    total = total
                        .zip(receipt["usage"]["cost"].as_f64())
                        .map(|(a, b)| a + b);
                }
                if let Some(cost) = total {
                    job.usage =
                        Some(json!({"cost":cost,"source":"sum of section generation metadata"}));
                    save_job(&dir, &mut job)?;
                }
            }
            if refresh
                && is_audio_task(&job.task)
                && job.usage.as_ref().is_none_or(Value::is_null)
                && let Some(id) = &job.generation_id
                // Unsettled billing is often a lookup error; keep the cost unknown.
                && let Some(usage) = Transport::new()?.billing(id).ok().flatten()
            {
                job.usage = Some(usage);
                save_job(&dir, &mut job)?;
            }
            if refresh {
                cleanup_job_uploads(&dir, &mut job)?;
            }
            public_job(&dir, &job)
        }
        JobsCommand::Resume {
            id,
            output,
            overwrite,
            wait,
            remote_id: adopt,
        } => {
            wait_check(wait)?;
            if let Some(plan) = split_plan(&id)? {
                if adopt.is_some() {
                    bail!(
                        "--remote-id applies only to video jobs; this is a combined narration job"
                    );
                }
                return crate::speech_split::resume(&id, plan, output, overwrite);
            }
            let (dir, _lock) = locked_job(&id)?;
            let mut job = load_job(&dir)?;
            let initial_status = job.status;
            validate_output(output.as_deref(), &job.references, overwrite)?;
            if let Some(id) = adopt {
                remote_id(&id)?;
                if is_synchronous_task(&job.task)
                    || job.remote_id.is_some()
                    || !job.status.can_adopt_remote()
                {
                    bail!(
                        "--remote-id adoption applies only to uncertain video submissions without a known provider ID; {} jobs return their result synchronously and cannot be adopted",
                        job.task
                    );
                }
                job.remote_id = Some(id);
                job.status = JobStatus::Pending;
                job.error = None;
                save_job(&dir, &mut job)?;
            }
            if is_synchronous_task(&job.task)
                && job.status == JobStatus::Submitting
                && dir.join("response.json").is_file()
            {
                job.status = JobStatus::Received;
                save_job(&dir, &mut job)?;
            }
            if job.status == JobStatus::Received {
                let value: Value = serde_json::from_slice(&limited(
                    open_regular(&dir.join("response.json"), false)?,
                    MAX_JSON,
                )?)?;
                complete_received(&dir, &mut job, &value)?;
            }
            if job.status == JobStatus::Submitting {
                recover_audio_generation_id(&dir, &mut job)?;
                job.status = JobStatus::Uncertain;
                job.error = Some(format!(
                    "Previous process stopped during paid submission. {}",
                    uncertain_advice(&job)
                ));
                save_job(&dir, &mut job)?;
            }
            if job.status == JobStatus::Prepared {
                let detail = job
                    .error
                    .as_deref()
                    .map(|e| format!(" Last attempt: {e}"))
                    .unwrap_or_default();
                let message = format!(
                    "job {} was never submitted (prepared); nothing was billed. jobs resume never submits: rerun the same generate command to submit it.{detail}",
                    job.id
                );
                return conclude(&dir, &job, Some(message));
            }
            // Without a provider ID there is nothing to poll; an uncertain
            // submission is reported below without needing credentials.
            if !is_synchronous_task(&job.task)
                && job.status.holds_upload()
                && job.remote_id.is_some()
            {
                refresh_video(&dir, &mut job, &Transport::new()?, wait)?;
            }
            if initial_status != JobStatus::Completed {
                settle_audio_billing(&dir, &mut job, None)?;
            }
            cleanup_job_uploads(&dir, &mut job)?;
            if job.status.resume_blocked() {
                let message = format!(
                    "job {} is {} and has no result to resume{}: {}",
                    job.id,
                    job.status,
                    if output.is_some() {
                        "; nothing was written"
                    } else {
                        ""
                    },
                    job.error.as_deref().unwrap_or("no further detail recorded")
                );
                return conclude(&dir, &job, Some(message));
            }
            if let Some(output) = output
                && job.status == JobStatus::Completed
            {
                publish(&dir, &job, &output, overwrite)?;
            }
            conclude(&dir, &job, None)
        }
    }
}
pub fn execute_upscale(command: UpscaleCommand) -> Result<Value> {
    match command {
        UpscaleCommand::Image {
            input,
            output,
            factor,
            overwrite,
        } => resize_image(&input, &output, factor, overwrite),
        UpscaleCommand::Video(args) => {
            wait_check(args.wait)?;
            if !args.factor.is_finite() || args.factor <= 1.0 || args.creativity > 1 {
                bail!("factor must be finite and >1; creativity must be 0 or 1");
            }
            if let Some(prompt) = &args.prompt {
                prompt_check(prompt)?;
            }
            let model =
                crate::models::resolve_model("video-upscaling", args.common.model.as_deref())?;
            let caps = crate::models::find_model(
                "video-upscaling",
                &model,
                args.common.cache_dir.as_deref(),
                args.common.offline,
            )?;
            let range = &caps["upscale_factor"];
            if range.is_null()
                || args.factor < range["min"].as_f64().unwrap_or(f64::INFINITY)
                || args.factor > range["max"].as_f64().unwrap_or(f64::NEG_INFINITY)
            {
                bail!("factor outside selected model capability range");
            }
            if !caps["creativity"]
                .as_array()
                .is_some_and(|v| v.contains(&json!(args.creativity)))
            {
                bail!("model does not support selected creativity");
            }
            let upload = if args.upload {
                Some(crate::storage::plan_upload(
                    args.input
                        .as_deref()
                        .context("--upload requires a local MP4 input")?,
                )?)
            } else {
                None
            };
            let (source_url, references) = if let Some(plan) = &upload {
                plan.protect_output(args.common.output.as_deref())?;
                let config_path = crate::storage::config_path()?.canonicalize()?;
                (
                    plan.record.public_url()?,
                    vec![
                        json!({"path":plan.source,"sha256":plan.record.sha256,"bytes":plan.record.bytes,
                    "media_type":"video/mp4","storage_upload":plan.record,"cleanup_requested":args.delete_upload_after,
                    "cleanup_status":if args.delete_upload_after {"pending"} else {"retained"}}),
                        json!({"path":config_path,"kind":"storage_configuration"}),
                    ],
                )
            } else {
                upscale_source(&args)?
            };
            crate::public_access::validate_public_url(&url::Url::parse(&source_url)?)?;
            let mut body = json!({"model":model,"upscale_factor":args.factor,"creativity":args.creativity,"input_references":[{"type":"video_url","video_url":{"url":source_url}}]});
            if let Some(prompt) = args.prompt {
                body["prompt"] = json!(prompt);
            }
            submit_with_upload(
                Prepared {
                    task: "video-upscaling".into(),
                    model,
                    body,
                    references,
                    common: args.common,
                    wait: args.wait,
                },
                None,
                upload,
            )
        }
    }
}
fn upscale_source(args: &VideoUpscaleArgs) -> Result<(String, Vec<Value>)> {
    let (url, mut reference) = if let Some(id) = &args.source_job {
        let (dir, _lock) = locked_job(id)?;
        let job = load_job(&dir)?;
        let artifact = job
            .artifact
            .as_ref()
            .filter(|a| a.media_type == "video/mp4")
            .context("source job must have a completed MP4 artifact")?;
        if job.status != JobStatus::Completed {
            bail!("source job must be completed");
        }
        let path = artifact_path(&dir, artifact)?;
        let remote = job
            .remote_id
            .as_deref()
            .context("source job has no provider ID")?;
        let status = Transport::new()?.json(&format!("/videos/{remote}"), None)?;
        let url=status["urls"][0].as_str().context("OpenRouter has no signed public URL for this video; use --source-url for a hosted copy")?.to_owned();
        (
            url,
            json!({"source_job":id,"sha256":artifact.sha256,"path":path,"bytes":artifact.bytes,"media_type":"video/mp4"}),
        )
    } else if let Some(url) = &args.source_url {
        let parsed = url::Url::parse(url)?;
        crate::public_access::validate_public_url(&parsed)?;
        if url.len() > 16384 {
            bail!("source URL exceeds 16 KiB");
        }
        let visible = format!("{}{}", parsed.origin().ascii_serialization(), parsed.path());
        (
            url.clone(),
            json!({"source_url":visible,"sha256":bytes_sha256(url.as_bytes()),"identity_kind":"url-sha256","media_type":"video/mp4"}),
        )
    } else {
        bail!(
            "OpenRouter video upscaling accepts HTTPS sources only. Use --source-job ID for generated video or --source-url for your hosted file; or --upload with a configured public S3/R2 bucket for local MP4 files."
        );
    };
    crate::public_access::validate_public_url(&url::Url::parse(&url)?)?;
    if let Some(input) = &args.input {
        let path = crate::ffmpeg::canonical_file(input)?;
        let info = crate::media::probe(&path)?;
        if !info.has_video() {
            bail!("local source must contain video");
        }
        let sha = crate::media::file_sha256(&path)?;
        if args.source_job.is_some() && reference["sha256"] != sha {
            bail!("local file does not match source job artifact");
        }
        reference["path"] = json!(path);
        reference["local_sha256"] = json!(sha);
    }
    Ok((url, vec![reference]))
}
fn resize_image(input: &Path, output: &Path, factor: f64, overwrite: bool) -> Result<Value> {
    if !factor.is_finite() || !(1.0..=8.0).contains(&factor) {
        bail!("local image scale must be between 1 and 8");
    }
    let input = crate::ffmpeg::canonical_file(input)?;
    let (bytes, _) = image_bytes(&input)?;
    let size = imagesize::blob_size(&bytes)?;
    let width = (size.width as f64 * factor).round() as u64;
    let height = (size.height as f64 * factor).round() as u64;
    if width.saturating_mul(height) > MAX_PIXELS {
        bail!("resized image exceeds 64 megapixels");
    }
    let references = vec![json!({"path":input})];
    validate_output(Some(output), &references, overwrite)?;
    let ext = output
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();
    if ext == "mp4" {
        bail!("image resize requires PNG/JPEG/WebP output");
    }
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let temp = tempfile::Builder::new()
        .suffix(&format!(".{ext}"))
        .tempfile_in(parent)?;
    let filter = format!("scale={width}:{height}:flags=lanczos");
    let mut args = crate::process::args(&["-v", "error", "-nostdin", "-y"]);
    crate::ffmpeg::Input::file(&input)?.append(&mut args);
    args.extend(crate::process::args(&["-vf", &filter, "-frames:v", "1"]));
    args.push(temp.path().as_os_str().to_owned());
    crate::ffmpeg::run(&args, Duration::from_secs(60), 1024 * 1024)?;
    temp.as_file().sync_all()?;
    if overwrite {
        temp.persist(output).map_err(|e| e.error)?;
    } else {
        crate::io::persist_new(temp, output)?;
    }
    Ok(
        json!({"input":input,"output":output,"width":width,"height":height,"factor":factor,"method":"ffmpeg-lanczos","ai":false,"paid_request":false,"sha256":crate::media::file_sha256(output)?}),
    )
}

/// Recovery advice after an uncertain paid submission, specific to the task:
/// only video jobs have a provider job ID that can be adopted later.
fn uncertain_advice(job: &Job) -> String {
    if is_synchronous_task(&job.task) {
        let activity = match &job.generation_id {
            Some(id) => format!("Check OpenRouter activity for generation {id}"),
            None => "Check OpenRouter activity".to_owned(),
        };
        format!(
            "{activity}; this synchronous result cannot be retrieved later, so jobs resume cannot recover it. A new --take is a new paid request; do not resubmit automatically."
        )
    } else {
        "Check OpenRouter activity; do not resubmit automatically. Adopt a known provider video ID with jobs resume --remote-id.".to_owned()
    }
}
fn recover_audio_generation_id(dir: &Path, job: &mut Job) -> Result<()> {
    let headers = dir.join("audio-response-headers.json");
    if is_audio_task(&job.task) && job.generation_id.is_none() && headers.exists() {
        let metadata: Value =
            serde_json::from_slice(&limited(open_regular(&headers, false)?, 16 * 1024)?)?;
        if let Some(id) = metadata["generation_id"].as_str().filter(|s| !s.is_empty()) {
            remote_id(id)?;
            job.generation_id = Some(id.into());
        }
    }
    Ok(())
}
fn is_audio_task(task: &str) -> bool {
    matches!(task, "speech-generation" | "music-generation")
}
fn is_audio_task_mime(mime: &str) -> bool {
    matches!(mime, "audio/mpeg" | "audio/wav")
}
fn is_synchronous_task(task: &str) -> bool {
    task == "image-generation" || is_audio_task(task)
}
pub(crate) fn read_bounded_file(path: &Path, max: usize) -> Result<Vec<u8>> {
    limited(open_regular(path, false)?, max)
}
pub(crate) fn audio_image_reference(path: &Path, refs: &mut Vec<Value>) -> Result<Value> {
    let part = add_image(path, refs)?;
    validate_generated_media(
        path,
        refs.last()
            .and_then(|v| v["media_type"].as_str())
            .context("image reference lacks MIME")?,
    )?;
    Ok(part)
}
pub(crate) fn submit_audio(
    task: &str,
    model: String,
    body: Value,
    references: Vec<Value>,
    common: Common,
) -> Result<Value> {
    if !is_audio_task(task) {
        bail!("invalid synchronous audio task");
    }
    submit(Prepared {
        task: task.into(),
        model,
        body,
        references,
        common,
        wait: 0,
    })
}
fn settle_audio_billing(dir: &Path, job: &mut Job, transport: Option<&Transport>) -> Result<()> {
    if is_audio_task(&job.task)
        && job.status == JobStatus::Completed
        && job.usage.as_ref().is_none_or(Value::is_null)
        && let Some(id) = &job.generation_id
    {
        let usage = match transport {
            Some(transport) => transport.billing(id).ok().flatten(),
            None => Transport::new()
                .ok()
                .and_then(|t| t.billing(id).ok().flatten()),
        };
        if let Some(usage) = usage {
            job.usage = Some(usage);
            save_job(dir, job)?;
        }
    }
    Ok(())
}
/// Records the provider's answer to a submission: a synchronous result is saved
/// and completed, a video job ID is saved before polling.
fn record_response(dir: &Path, job: &mut Job, response: &Value) -> Result<()> {
    if is_synchronous_task(&job.task) {
        crate::io::atomic_write(
            &dir.join("response.json"),
            &serde_json::to_vec(response)?,
            true,
        )?;
        job.usage = response.get("usage").cloned();
        job.status = JobStatus::Received;
        save_job(dir, job)?;
        complete_received(dir, job, response)
    } else {
        let remote = response["id"]
            .as_str()
            .context("submit response lacks provider job ID")?;
        remote_id(remote)?;
        job.remote_id = Some(remote.into());
        job.status = JobStatus::Pending;
        save_job(dir, job)?;
        update_video(dir, job, response)
    }
}
/// Completes a saved synchronous response. A failure that leaves the job
/// `received` (the provider answered; its result cannot be completed) becomes a
/// typed outcome with the receipt.
fn complete_received(dir: &Path, job: &mut Job, response: &Value) -> Result<()> {
    complete_synchronous(dir, job, response).map_err(|error| {
        if job.status != JobStatus::Received {
            return error;
        }
        match public_job(dir, job) {
            Ok(receipt) => JobOutcome {
                code: "job_received",
                message: format!(
                    "job {} received a response that could not be completed: {error:#}. The saved response and billing record are kept and never published as a result; no new request is made",
                    job.id
                ),
                job: receipt,
            }
            .into(),
            Err(_) => error,
        }
    })
}
fn complete_synchronous(dir: &Path, job: &mut Job, response: &Value) -> Result<()> {
    if job.task == "image-generation" {
        return complete_image(dir, job, response);
    }
    if !is_audio_task(&job.task) {
        bail!("invalid synchronous result task");
    }
    let audio = crate::audio_generation::audio_data(response)?;
    let mut temp = tempfile::Builder::new()
        .prefix("audio-")
        .suffix(&format!(".{}", audio.extension))
        .tempfile_in(dir)?;
    temp.write_all(&audio.bytes)?;
    temp.as_file().sync_all()?;
    crate::audio_generation::validate_audio(temp.path(), audio.media_type)?;
    let file = format!("result.{}", audio.extension);
    temp.persist(dir.join(&file)).map_err(|e| e.error)?;
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    let levels = audio_levels(&dir.join(&file));
    job.artifact = Some(Artifact {
        file,
        sha256: bytes_sha256(&audio.bytes),
        media_type: audio.media_type.into(),
        bytes: audio.bytes.len() as u64,
        decode_validation_version: 1,
        levels,
    });
    if let Some(id) = response["generation_id"].as_str().filter(|v| !v.is_empty()) {
        remote_id(id)?;
        job.generation_id = Some(id.into());
    }
    if let Some(usage) = response.get("usage").filter(|v| !v.is_null()) {
        job.usage = Some(usage.clone());
    }
    job.output_text = response["text"]
        .as_str()
        .filter(|v| !v.is_empty())
        .map(str::to_owned);
    job.status = JobStatus::Completed;
    job.error = None;
    save_job(dir, job)
}
/// Decoded levels of generated audio, the same measurement as
/// `inspect --exact-audio`. Optional evidence: a failed measurement never
/// fails a paid result that already decoded.
fn audio_levels(path: &Path) -> Option<Value> {
    let info = crate::media::probe(path).ok()?;
    let timing = crate::timing::measure_audio(&info).ok()?;
    Some(json!({"peak_dbfs":timing.peak_dbfs,"rms_dbfs":timing.rms_dbfs}))
}
/// Fails when a project planned a different identity than `id`. Split narration
/// checks its combined job ID here, then runs its section jobs unplanned.
pub(crate) fn check_planned_identity(id: &str) -> Result<()> {
    EXPECTED_PROJECT_JOB.with(|cell| {
        if cell
            .borrow()
            .as_ref()
            .is_some_and(|expected| expected != id)
        {
            bail!("project planned identity changed before generation; no request submitted");
        }
        Ok(())
    })
}
pub(crate) fn without_planned_identity<T>(work: impl FnOnce() -> T) -> T {
    struct Restore(Option<String>);
    impl Drop for Restore {
        fn drop(&mut self) {
            EXPECTED_PROJECT_JOB.with(|cell| {
                *cell.borrow_mut() = self.0.take();
            });
        }
    }
    let old = EXPECTED_PROJECT_JOB.with(|cell| cell.replace(None));
    let _restore = Restore(old);
    work()
}
/// Saved plan that lets `jobs resume` rerun a combined narration job.
pub(crate) const SPLIT_PLAN: &str = "split-plan.json";
/// A locked combined narration job record.
pub(crate) struct SplitJob {
    dir: PathBuf,
    job: Job,
    _lock: File,
}
impl SplitJob {
    /// Opens or creates the combined record. The plan file is written once, before
    /// any section request, so an interrupted run can always be resumed.
    pub(crate) fn open(
        id: &str,
        model: &str,
        request: Value,
        references: Vec<Value>,
        plan: &Value,
    ) -> Result<Self> {
        let (dir, lock) = locked_job(id)?;
        let job = if job_path_exists(&dir.join("job.json"))? {
            let job = load_job(&dir)?;
            if job.split.is_none() || job.model != model || job.task != "speech-generation" {
                bail!("job {id} is not this combined narration job");
            }
            job
        } else {
            crate::io::write_json(&dir.join(SPLIT_PLAN), plan, true)?;
            let now = timestamp()?;
            let mut job = Job {
                version: 1,
                id: id.into(),
                task: "speech-generation".into(),
                model: model.into(),
                status: JobStatus::Prepared,
                created_at: now,
                updated_at: now,
                request,
                references,
                remote_id: None,
                generation_id: None,
                usage: None,
                artifact: None,
                error: None,
                output_text: None,
                split: Some(json!({"sections":[]})),
            };
            save_job(&dir, &mut job)?;
            job
        };
        Ok(Self {
            dir,
            job,
            _lock: lock,
        })
    }
    pub(crate) fn status(&self) -> JobStatus {
        self.job.status
    }
    /// Records a section that blocks completion; the combined job mirrors it.
    pub(crate) fn block(&mut self, status: JobStatus, error: String) -> Result<()> {
        self.job.status = status;
        self.job.error = Some(error);
        save_job(&self.dir, &mut self.job)
    }
    /// Adopts a locally joined MP3 as the artifact and records section timing.
    pub(crate) fn complete(&mut self, joined: &Path, usage: Value, split: Value) -> Result<()> {
        let bytes = fs::read(joined)?;
        if bytes.is_empty() || bytes.len() as u64 > MAX_JOINED_AUDIO {
            bail!("joined narration must contain 1..128 MiB");
        }
        let target = self.dir.join("result.mp3");
        crate::io::atomic_write(&target, &bytes, true)?;
        self.job.artifact = Some(Artifact {
            file: "result.mp3".into(),
            sha256: bytes_sha256(&bytes),
            media_type: "audio/mpeg".into(),
            bytes: bytes.len() as u64,
            // Decoded sample-exactly while joining.
            decode_validation_version: 1,
            levels: audio_levels(&target),
        });
        self.job.usage = Some(usage).filter(|u| !u["cost"].is_null());
        self.job.split = Some(split);
        self.job.status = JobStatus::Completed;
        self.job.error = None;
        save_job(&self.dir, &mut self.job)
    }
    pub(crate) fn publish(&self, output: &Path, overwrite: bool) -> Result<()> {
        publish(&self.dir, &self.job, output, overwrite)
    }
    pub(crate) fn public(&self) -> Result<Value> {
        public_job(&self.dir, &self.job)
    }
    /// The typed outcome of a blocked combined job, with its receipt.
    pub(crate) fn outcome(&self, code: &'static str, message: String) -> anyhow::Error {
        match public_job(&self.dir, &self.job) {
            Ok(job) => JobOutcome { code, message, job }.into(),
            Err(error) => error.context(message),
        }
    }
}
/// The saved plan of a combined narration job, if `id` is one.
pub(crate) fn split_plan(id: &str) -> Result<Option<Value>> {
    valid_id(id)?;
    let path = jobs_root()?.join(id).join(SPLIT_PLAN);
    if !job_path_exists(&path)? {
        return Ok(None);
    }
    Ok(Some(serde_json::from_slice(&limited(
        open_regular(&path, false)?,
        1024 * 1024,
    )?)?))
}
/// Output checks for audio a caller assembles itself (split narration), run
/// before any paid request so a bad path cannot waste generated sections.
pub(crate) fn validate_audio_output(
    output: &Path,
    references: &[Value],
    overwrite: bool,
) -> Result<()> {
    validate_output(Some(output), references, overwrite)?;
    let extension = output
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if !matches!(extension.as_str(), "mp3" | "wav") {
        bail!("output extension does not match requested media kind");
    }
    Ok(())
}
fn publish_audio(source: &Path, output: &Path, extension: &str, overwrite: bool) -> Result<()> {
    if !matches!(extension, "mp3" | "wav") {
        bail!("audio publication requires .mp3 or .wav");
    }
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let temp = tempfile::Builder::new()
        .suffix(&format!(".{extension}"))
        .tempfile_in(parent)?;
    let cleanup = crate::process::CleanupGuard::new(temp.path())?;
    if source.extension().and_then(|v| v.to_str()) == Some(extension) {
        fs::copy(source, temp.path())?;
    } else {
        let mut args = crate::process::args(&["-v", "error", "-nostdin", "-xerror", "-y"]);
        crate::ffmpeg::Input::file(source)?.append(&mut args);
        args.extend(crate::process::args(&["-map", "0:a:0", "-vn"]));
        if extension == "wav" {
            args.extend(crate::process::args(&[
                "-acodec",
                "pcm_s16le",
                "-ar",
                "48000",
                "-ac",
                "2",
            ]));
        }
        args.push(temp.path().as_os_str().to_owned());
        crate::ffmpeg::run(&args, Duration::from_secs(180), 1024 * 1024)?;
    }
    if temp.as_file().metadata()?.len() > MAX_PUBLISHED_AUDIO {
        bail!("published audio exceeds 768 MiB");
    }
    temp.as_file().sync_all()?;
    if overwrite {
        temp.persist(output).map_err(|e| e.error)?;
    } else {
        crate::io::persist_new(temp, output)?;
    }
    drop(cleanup);
    sync_directory_chain(parent)?;
    Ok(())
}
impl Transport {
    fn generated_response(&self, task: &str, body: &Value, dir: &Path) -> Result<Value> {
        if !is_audio_task(task) {
            return self.json(
                if task == "image-generation" {
                    "/images"
                } else {
                    "/videos"
                },
                Some(body),
            );
        }
        let endpoint = if task == "speech-generation" {
            "/audio/speech"
        } else {
            "/chat/completions"
        };
        let encoded = serde_json::to_vec(body)?;
        if encoded.len() > MAX_REQUEST {
            bail!("audio request exceeds 64 MiB");
        }
        let response = self
            .client
            .post(format!("{}{endpoint}", self.base))
            .bearer_auth(&self.key)
            .header("Content-Type", "application/json")
            .header("X-Title", "Skywrite")
            .body(encoded)
            .send()
            .map_err(send_failure)?;
        let status = response.status();
        if !status.is_success() {
            let bytes = limited(response, MAX_JSON)?;
            return Err(HttpRejection {
                status: status.as_u16(),
                message: self.diagnostic(&String::from_utf8_lossy(&bytes), Some(body)),
            }
            .into());
        }
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_owned();
        let generation_id = response
            .headers()
            .get("x-generation-id")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_owned();
        if !generation_id.is_empty() {
            remote_id(&generation_id)?;
        }
        crate::io::write_json(
            &dir.join("audio-response-headers.json"),
            &json!({"generation_id":generation_id,"content_type":content_type}),
            true,
        )?;
        #[cfg(unix)]
        File::open(dir)?.sync_all()?;
        if task == "music-generation" {
            if !content_type
                .to_ascii_lowercase()
                .starts_with("text/event-stream")
            {
                bail!("music response was not the requested event stream");
            }
            return crate::audio_generation::parse_music_stream(response, |id| {
                if generation_id.is_empty() && remote_id(id).is_ok() {
                    crate::io::write_json(
                        &dir.join("audio-response-headers.json"),
                        &json!({"generation_id":id,"content_type":content_type}),
                        true,
                    )?;
                    #[cfg(unix)]
                    File::open(dir)?.sync_all()?;
                }
                Ok(())
            });
        }
        if !content_type.to_ascii_lowercase().starts_with("audio/") {
            bail!("speech response did not contain audio");
        }
        let bytes = limited(response, crate::audio_generation::MAX_AUDIO)?;
        Ok(
            json!({"audio":{"data":base64::engine::general_purpose::STANDARD.encode(bytes)},"generation_id":generation_id,"provider_content_type":content_type,"usage":null}),
        )
    }
    /// Billing lookup is optional metadata only; absence is unknown cost, never zero.
    fn billing(&self, id: &str) -> Result<Option<Value>> {
        remote_id(id)?;
        let result = self.json(&format!("/generation?id={id}"), None)?;
        Ok(result["data"]["total_cost"]
            .as_f64()
            .map(|cost| json!({"cost":cost,"source":"OpenRouter generation metadata"})))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    #[test]
    fn video_redirect_send_errors_omit_signed_urls() {
        let (transport, _, handle) = server(vec![
            b"HTTP/1.1 302 Found\r\nLocation: /download?token=private-signed-token\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec(),
            vec![],
        ], false);
        let output = tempfile::NamedTempFile::new().unwrap();
        let error = transport.content("known-job", output.path()).unwrap_err();
        handle.join().unwrap();
        let message = format!("{error:#}");
        assert!(!message.contains("private-signed-token"), "{message}");
        assert!(!message.contains("/download"), "{message}");
        assert!(!message.contains("127.0.0.1"), "{message}");
    }
    #[test]
    fn job_status_names_and_lifecycle_sets() {
        let statuses = [
            JobStatus::Prepared,
            JobStatus::Submitting,
            JobStatus::Received,
            JobStatus::Pending,
            JobStatus::InProgress,
            JobStatus::Ready,
            JobStatus::Completed,
            JobStatus::Failed,
            JobStatus::Rejected,
            JobStatus::Uncertain,
        ];
        for status in statuses {
            let value = json!(status.as_str());
            assert_eq!(serde_json::to_value(status).unwrap(), value);
            assert_eq!(JobStatus::from_value(&value).unwrap(), status);
            assert_eq!(
                status.video_finished(),
                matches!(status, JobStatus::Completed | JobStatus::Failed)
            );
            assert_eq!(
                status.holds_upload(),
                !matches!(
                    status,
                    JobStatus::Completed | JobStatus::Failed | JobStatus::Rejected
                )
            );
        }
        assert!(JobStatus::from_value(&json!("queued")).is_err());
    }
    fn common() -> Common {
        Common {
            model: None,
            output: None,
            overwrite: false,
            cache_dir: None,
            offline: false,
            dry_run: false,
            take: None,
        }
    }
    fn prepared(task: &str, prompt: &str) -> Prepared {
        Prepared {
            task: task.into(),
            model: "test/model".into(),
            body: json!({"model":"test/model","prompt":prompt}),
            references: vec![],
            common: common(),
            wait: 0,
        }
    }
    fn outcome(result: Result<Value>) -> JobOutcome {
        match result {
            Ok(value) => panic!("expected a job outcome error, got {value}"),
            Err(error) => error
                .downcast::<JobOutcome>()
                .unwrap_or_else(|e| panic!("expected a job outcome error, got {e:#}")),
        }
    }
    /// A loopback port with no listener: connecting is refused.
    fn refused_transport() -> Transport {
        let address = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        Transport {
            client: Transport::client().unwrap(),
            key: "DUMMY-GENERATION-TEST".into(),
            base: format!("http://{address}"),
        }
    }
    #[test]
    fn connect_failure_is_not_sent_and_only_an_explicit_rerun_submits() {
        if std::env::var_os("SKYWRITE_GENERATION_NOT_SENT_CHILD").is_none() {
            let temp = tempfile::tempdir().unwrap();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "generation::tests::connect_failure_is_not_sent_and_only_an_explicit_rerun_submits",
                    "--nocapture",
                ])
                .env("SKYWRITE_GENERATION_NOT_SENT_CHILD", "1")
                .env("SKYWRITE_HOME", temp.path())
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        for task in ["image-generation", "speech-generation", "video-generation"] {
            let refused = outcome(submit_with(
                prepared(task, "not-sent"),
                Some(&refused_transport()),
            ));
            assert_eq!(refused.code, "not_sent", "{task}: {}", refused.message);
            assert_eq!(refused.job["status"], "prepared", "{task}");
            assert!(
                refused.message.contains("nothing was billed"),
                "{}",
                refused.message
            );
            assert!(
                refused.message.contains("rerun the same command"),
                "{}",
                refused.message
            );
            let error = refused.job["error"].as_str().unwrap();
            assert!(error.starts_with("Not sent:"), "{error}");
            assert!(
                error.contains("Connection refused") || error.contains("connect"),
                "{error}"
            );
            // jobs resume never submits a prepared job and exits nonzero.
            let resume = outcome(execute_jobs(JobsCommand::Resume {
                id: refused.job["id"].as_str().unwrap().into(),
                output: None,
                overwrite: false,
                wait: 0,
                remote_id: None,
            }));
            assert_eq!(resume.code, "job_not_submitted", "{task}");
            assert!(resume.message.contains("Not sent:"), "{}", resume.message);
        }
        // A 200 answer without a video job ID cannot be recorded: uncertain.
        let (t, seen, handle) = server(vec![json_http(json!({"status":"pending"}))], true);
        let missing = outcome(submit_with(prepared("video-generation", "no-id"), Some(&t)));
        handle.join().unwrap();
        assert_eq!(missing.code, "job_uncertain", "{}", missing.message);
        assert_eq!(missing.job["status"], "uncertain");
        assert!(
            missing.message.contains("lacks provider job ID"),
            "{}",
            missing.message
        );
        let again = outcome(submit_with(prepared("video-generation", "no-id"), Some(&t)));
        assert_eq!(again.code, "job_uncertain");
        assert_eq!(seen.lock().unwrap().len(), 1);
        // Rerunning the same command submits exactly once and completes.
        let (t, seen, handle) = server(vec![json_http(image_response())], true);
        let done = submit_with(prepared("image-generation", "not-sent"), Some(&t)).unwrap();
        handle.join().unwrap();
        assert_eq!(done["status"], "completed");
        assert!(done["error"].is_null());
        assert_eq!(seen.lock().unwrap().len(), 1);
        let replay = submit_with(
            prepared("image-generation", "not-sent"),
            Some(&refused_transport()),
        );
        assert_eq!(replay.unwrap()["status"], "completed");
        // A request that left but got no reply before the deadline stays uncertain.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let accepted = Arc::new(Mutex::new(0usize));
        let counter = accepted.clone();
        let stall = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            *counter.lock().unwrap() += 1;
            let mut buffer = [0; 4096];
            let _ = socket.read(&mut buffer);
            std::thread::sleep(Duration::from_millis(1500));
            listener.set_nonblocking(true).unwrap();
            assert!(
                listener.accept().is_err(),
                "uncertain job must not resubmit"
            );
        });
        let slow = Transport {
            client: Transport::client_with_deadline(Duration::from_millis(500)).unwrap(),
            key: "DUMMY-GENERATION-TEST".into(),
            base: format!("http://{address}"),
        };
        let timed_out = outcome(submit_with(
            prepared("image-generation", "stalled"),
            Some(&slow),
        ));
        assert_eq!(timed_out.code, "job_uncertain", "{}", timed_out.message);
        assert_eq!(timed_out.job["status"], "uncertain");
        let again = outcome(submit_with(
            prepared("image-generation", "stalled"),
            Some(&slow),
        ));
        assert_eq!(again.code, "job_uncertain");
        stall.join().unwrap();
        assert_eq!(*accepted.lock().unwrap(), 1);
    }
    #[test]
    fn http2_goaway_after_a_sent_post_stays_uncertain() {
        const SELECTOR: &str = "generation::tests::http2_goaway_after_a_sent_post_stays_uncertain";
        if std::env::var_os("SKYWRITE_GENERATION_GOAWAY_CHILD").is_none() {
            let temp = tempfile::tempdir().unwrap();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", SELECTOR, "--nocapture"])
                .env("SKYWRITE_GENERATION_GOAWAY_CHILD", "1")
                .env("SKYWRITE_HOME", temp.path())
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        fn frame(kind: u8, flags: u8, payload: &[u8]) -> Vec<u8> {
            let length = (payload.len() as u32).to_be_bytes();
            [&length[1..], &[kind, flags, 0, 0, 0, 0], payload].concat()
        }
        // A minimal HTTP/2 peer: it reads the POST's HEADERS (request bytes have
        // left the client), stops listening so any resend could only fail to
        // connect, then answers with GOAWAY(NO_ERROR), which reqwest's default
        // retry policy would resend.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let peer = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut preface = [0u8; 24];
            socket.read_exact(&mut preface).unwrap();
            assert_eq!(&preface, b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n");
            socket.write_all(&frame(4, 0, &[])).unwrap();
            loop {
                let mut header = [0u8; 9];
                socket.read_exact(&mut header).unwrap();
                let length = u32::from_be_bytes([0, header[0], header[1], header[2]]) as usize;
                let mut payload = vec![0; length];
                socket.read_exact(&mut payload).unwrap();
                match header[3] {
                    4 if header[4] & 1 == 0 => socket.write_all(&frame(4, 1, &[])).unwrap(),
                    1 => break,
                    _ => {}
                }
            }
            drop(listener);
            socket.write_all(&frame(7, 0, &[0; 8])).unwrap();
            std::thread::sleep(Duration::from_millis(300));
        });
        // Production builder; prior knowledge only selects HTTP/2 without TLS.
        let transport = Transport {
            client: Transport::client_builder(Duration::from_secs(10))
                .http2_prior_knowledge()
                .build()
                .unwrap(),
            key: "DUMMY-GENERATION-TEST".into(),
            base: format!("http://{address}"),
        };
        let result = outcome(submit_with(
            prepared("image-generation", "goaway"),
            Some(&transport),
        ));
        peer.join().unwrap();
        assert_eq!(result.code, "job_uncertain", "{}", result.message);
        assert_eq!(result.job["status"], "uncertain");
    }
    fn fixture_png() -> Vec<u8> {
        base64::engine::general_purpose::STANDARD.decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jQZkAAAAASUVORK5CYII=").unwrap()
    }
    fn image_response() -> Value {
        json!({"data":[{"media_type":"image/png","b64_json":base64::engine::general_purpose::STANDARD.encode(fixture_png())}],"usage":{"cost":0.008}})
    }
    /// Actual HTTP boundary; no paid request, no third-party listener.
    fn server(
        responses: Vec<Vec<u8>>,
        inspect_intent: bool,
    ) -> (
        Transport,
        Arc<Mutex<Vec<String>>>,
        std::thread::JoinHandle<()>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let observed = seen.clone();
        let handle = std::thread::spawn(move || {
            for response in responses {
                let started = Instant::now();
                let (mut socket, _) = loop {
                    match listener.accept() {
                        Ok(v) => break v,
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            assert!(
                                started.elapsed() < Duration::from_secs(15),
                                "fixture missing expected request"
                            );
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        Err(e) => panic!("{e}"),
                    }
                };
                // Accepted sockets inherit O_NONBLOCK from the listener on macOS, not Linux.
                socket.set_nonblocking(false).unwrap();
                socket
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut bytes = Vec::new();
                let mut buffer = [0; 4096];
                let header_end = loop {
                    let n = socket.read(&mut buffer).unwrap();
                    assert!(n > 0);
                    bytes.extend_from_slice(&buffer[..n]);
                    if let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                        break end + 4;
                    }
                };
                let header = String::from_utf8_lossy(&bytes[..header_end]).into_owned();
                let length = header
                    .lines()
                    .find_map(|l| {
                        l.to_lowercase()
                            .strip_prefix("content-length:")
                            .and_then(|s| s.trim().parse::<usize>().ok())
                    })
                    .unwrap_or(0);
                while bytes.len() < header_end + length {
                    let n = socket.read(&mut buffer).unwrap();
                    assert!(n > 0);
                    bytes.extend_from_slice(&buffer[..n]);
                }
                if header.starts_with("GET /download") {
                    assert!(!header.to_lowercase().contains("authorization:"));
                } else {
                    assert!(
                        header
                            .to_lowercase()
                            .contains("authorization: bearer dummy-generation-test")
                    );
                }
                observed
                    .lock()
                    .unwrap()
                    .push(header.lines().next().unwrap().to_owned());
                if inspect_intent && header.starts_with("POST") {
                    let root = jobs_root().unwrap();
                    assert!(
                        fs::read_dir(root).unwrap().filter_map(Result::ok).any(|e| e
                            .path()
                            .join("job.json")
                            .is_file()
                            && load_job(&e.path()).unwrap().status == JobStatus::Submitting),
                        "intent must be durable before observed HTTP POST"
                    );
                }
                if inspect_intent && header.starts_with("GET /generation?id=") {
                    let id = header
                        .split("/generation?id=")
                        .nth(1)
                        .unwrap()
                        .split_whitespace()
                        .next()
                        .unwrap();
                    let job_dir = fs::read_dir(jobs_root().unwrap())
                        .unwrap()
                        .filter_map(Result::ok)
                        .map(|entry| entry.path())
                        .find(|dir| {
                            load_job(dir).is_ok_and(|job| job.generation_id.as_deref() == Some(id))
                        })
                        .expect("billing must follow durable job completion");
                    let job = load_job(&job_dir).unwrap();
                    assert_eq!(job.status, JobStatus::Completed);
                    artifact_path(&job_dir, job.artifact.as_ref().unwrap()).unwrap();
                }
                if !response.is_empty() {
                    socket.write_all(&response).unwrap();
                }
            }
        });
        (
            Transport {
                client: Transport::client().unwrap(),
                key: "DUMMY-GENERATION-TEST".into(),
                base: format!("http://{address}"),
            },
            seen,
            handle,
        )
    }
    fn json_http(value: Value) -> Vec<u8> {
        let body = serde_json::to_vec(&value).unwrap();
        [format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",body.len()).into_bytes(),body].concat()
    }
    #[test]
    fn unsupported_decode_record_names_directory_to_delete() {
        let dir = tempfile::tempdir().unwrap();
        for artifact in [json!({}), json!({"decode_validation_version":2})] {
            crate::io::write_json(
                &dir.path().join("job.json"),
                &json!({"artifact":artifact}),
                true,
            )
            .unwrap();
            let message = load_job(dir.path()).unwrap_err().to_string();
            assert_eq!(
                message,
                format!(
                    "job record {} was written by an unsupported prerelease build; delete that directory and generate again",
                    dir.path().display()
                )
            );
        }
    }

    #[test]
    fn completed_audio_without_usage_replays_without_http() {
        const SELECTOR: &str =
            "generation::tests::completed_audio_without_usage_replays_without_http";
        if std::env::var_os("SKYWRITE_AUDIO_REPLAY_CHILD").is_none() {
            let home = tempfile::tempdir().unwrap();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", SELECTOR, "--nocapture"])
                .env("SKYWRITE_AUDIO_REPLAY_CHILD", "1")
                .env("SKYWRITE_HOME", home.path())
                .env_remove("OPENROUTER_API_KEY")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let wav = tempfile::Builder::new().suffix(".wav").tempfile().unwrap();
        let mut ff = crate::process::args(&[
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.1",
            "-acodec",
            "pcm_s16le",
        ]);
        ff.push(wav.path().as_os_str().to_owned());
        crate::process::run("ffmpeg", &ff, Duration::from_secs(10), 1024 * 1024).unwrap();
        let bytes = fs::read(wav.path()).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let observed = seen.clone();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let done = stop.clone();
        let handle = std::thread::spawn(move || {
            while !done.load(std::sync::atomic::Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut socket, _)) => {
                        // Accepted sockets inherit O_NONBLOCK from the listener on macOS, not Linux.
                        socket.set_nonblocking(false).unwrap();
                        socket
                            .set_read_timeout(Some(Duration::from_secs(2)))
                            .unwrap();
                        let mut buf = [0; 4096];
                        let n = socket.read(&mut buf).unwrap();
                        observed.lock().unwrap().push(
                            String::from_utf8_lossy(&buf[..n])
                                .lines()
                                .next()
                                .unwrap()
                                .to_owned(),
                        );
                        socket
                            .write_all(&json_http(json!({"data":{"total_cost":null}})))
                            .unwrap();
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2))
                    }
                    Err(e) => panic!("{e}"),
                }
            }
        });
        let speech = || prepared("speech-generation", "completed-replay");
        let mut preview = speech();
        preview.common.dry_run = true;
        let id = submit_with(preview, None).unwrap()["id"]
            .as_str()
            .unwrap()
            .to_owned();
        let (dir, lock) = locked_job(&id).unwrap();
        let response = json!({"audio":{"data":base64::engine::general_purpose::STANDARD.encode(bytes),"format":"wav"},"generation_id":"gen-replay"});
        crate::io::write_json(&dir.join("response.json"), &response, false).unwrap();
        let mut job = Job {
            version: 1,
            id: id.clone(),
            task: "speech-generation".into(),
            model: "test/model".into(),
            status: JobStatus::Received,
            created_at: 1,
            updated_at: 1,
            request: speech().body,
            references: vec![],
            remote_id: None,
            generation_id: None,
            usage: None,
            artifact: None,
            error: None,
            output_text: None,
            split: None,
        };
        save_job(&dir, &mut job).unwrap();
        drop(lock);
        // The first call recovers a received response and attempts settlement once.
        // Later calls replay completed audio, even when the provider cost stays null.
        let receipts = with_test_transport(&base, || {
            let first = submit_with(speech(), None);
            let replay = submit_with(speech(), None);
            let resumed = execute_jobs(JobsCommand::Resume {
                id: id.clone(),
                output: None,
                overwrite: false,
                wait: 0,
                remote_id: None,
            });
            let before_refresh = seen.lock().unwrap().len();
            let refreshed = execute_jobs(JobsCommand::Status {
                id: id.clone(),
                refresh: true,
            });
            (first, replay, resumed, before_refresh, refreshed)
        });
        stop.store(true, std::sync::atomic::Ordering::SeqCst);
        handle.join().unwrap();
        for receipt in [receipts.0, receipts.1, receipts.2, receipts.4] {
            let receipt = receipt.unwrap();
            assert_eq!(receipt["status"], "completed");
            assert!(receipt["usage"].is_null());
        }
        assert_eq!(
            receipts.3, 1,
            "completed replays must not make billing requests"
        );
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2, "explicit status refresh can retry billing");
        assert!(
            seen.iter()
                .all(|line| line.starts_with("GET /generation?id=gen-replay ")),
            "{seen:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn interrupted_publication_removes_temporary_outputs() {
        use std::os::unix::{fs::PermissionsExt, process::ExitStatusExt};
        const SELECTOR: &str =
            "generation::tests::interrupted_publication_removes_temporary_outputs";
        if let Ok(kind) = std::env::var("SKYWRITE_PUBLICATION_KIND") {
            let root = PathBuf::from(std::env::var_os("SKYWRITE_PUBLICATION_ROOT").unwrap());
            let bytes = b"owned publication conversion fixture";
            let (file, mime, output) = if kind == "image" {
                ("result.png", "image/png", "result.jpg")
            } else {
                ("result.mp3", "audio/mpeg", "result.wav")
            };
            let source = root.join("source");
            fs::create_dir(&source).unwrap();
            fs::write(source.join(file), bytes).unwrap();
            let job: Job = serde_json::from_value(json!({
                "version":1,"id":bytes_sha256(kind.as_bytes()),"task":"image-generation","model":"test/model",
                "status":"completed","created_at":1,"updated_at":1,"request":{},"references":[],
                "remote_id":null,"generation_id":null,"usage":null,"error":null,
                "artifact":{"file":file,"sha256":bytes_sha256(bytes),"media_type":mime,
                    "bytes":bytes.len(),"decode_validation_version":1}
            })).unwrap();
            publish(&source, &job, &root.join("outputs").join(output), false).unwrap();
            panic!("publication should be interrupted");
        }
        struct ChildGuard(std::process::Child);
        impl Drop for ChildGuard {
            fn drop(&mut self) {
                if self.0.try_wait().unwrap().is_none() {
                    unsafe {
                        libc::kill(self.0.id() as i32, libc::SIGTERM);
                    }
                    let _ = self.0.wait();
                }
            }
        }
        // The shared input builder queries the installed demuxers before
        // starting the conversion shim. Keep the selected FFprobe available
        // while isolating FFmpeg so the signal still interrupts conversion.
        let ffprobe = std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
            .map(|directory| directory.join("ffprobe"))
            .find(|candidate| candidate.is_file())
            .expect("FFprobe is required for publication tests")
            .canonicalize()
            .unwrap();
        for kind in ["image", "audio"] {
            for signal in [libc::SIGINT, libc::SIGTERM] {
                let root = tempfile::tempdir().unwrap();
                let bin = root.path().join("bin");
                fs::create_dir(&bin).unwrap();
                let ffmpeg = bin.join("ffmpeg");
                fs::write(
                    &ffmpeg,
                    "#!/bin/sh\n: > \"$SKYWRITE_PUBLICATION_STARTED\"\nexec /bin/sleep 300\n",
                )
                .unwrap();
                fs::set_permissions(&ffmpeg, fs::Permissions::from_mode(0o700)).unwrap();
                std::os::unix::fs::symlink(&ffprobe, bin.join("ffprobe")).unwrap();
                let outputs = root.path().join("outputs");
                fs::create_dir(&outputs).unwrap();
                fs::write(outputs.join("keep.txt"), b"keep").unwrap();
                let started = root.path().join("started");
                let mut child = ChildGuard(
                    std::process::Command::new(std::env::current_exe().unwrap())
                        .args(["--exact", SELECTOR, "--nocapture"])
                        .env("SKYWRITE_PUBLICATION_KIND", kind)
                        .env("SKYWRITE_PUBLICATION_ROOT", root.path())
                        .env("SKYWRITE_PUBLICATION_STARTED", &started)
                        .env("SKYWRITE_HOME", root.path().join("home"))
                        .env("PATH", &bin)
                        .spawn()
                        .unwrap(),
                );
                let deadline = Instant::now() + Duration::from_secs(10);
                while !started.exists() {
                    assert!(
                        child.0.try_wait().unwrap().is_none(),
                        "publisher exited before conversion"
                    );
                    assert!(Instant::now() < deadline, "publication did not start");
                    std::thread::sleep(Duration::from_millis(5));
                }
                assert_eq!(
                    fs::read_dir(&outputs).unwrap().count(),
                    2,
                    "temporary publication must exist before signal"
                );
                assert_eq!(unsafe { libc::kill(child.0.id() as i32, signal) }, 0);
                let status = loop {
                    if let Some(status) = child.0.try_wait().unwrap() {
                        break status;
                    }
                    assert!(
                        Instant::now() < deadline,
                        "publisher did not exit after signal"
                    );
                    std::thread::sleep(Duration::from_millis(5));
                };
                assert_eq!(status.signal(), Some(signal));
                assert_eq!(
                    fs::read_dir(&outputs).unwrap().count(),
                    1,
                    "publication temp survived {kind} signal {signal}"
                );
                assert_eq!(fs::read(outputs.join("keep.txt")).unwrap(), b"keep");
            }
        }
    }

    #[test]
    fn durable_jobs_boundary() {
        if std::env::var_os("SKYWRITE_GENERATION_TEST_CHILD").is_none() {
            let temp = tempfile::tempdir().unwrap();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "generation::tests::durable_jobs_boundary",
                    "--nocapture",
                ])
                .env("SKYWRITE_GENERATION_TEST_CHILD", "1")
                .env("SKYWRITE_HOME", temp.path())
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let (t, seen, handle) = server(vec![json_http(image_response())], true);
        let t = Arc::new(t);
        let mut threads = Vec::new();
        for _ in 0..6 {
            let t = t.clone();
            threads.push(std::thread::spawn(move || {
                submit_with(prepared("image-generation", "concurrent"), Some(&t)).unwrap()
            }));
        }
        let jobs = threads
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>();
        handle.join().unwrap();
        assert_eq!(
            seen.lock().unwrap().len(),
            1,
            "concurrent identical request charged once"
        );
        assert!(
            jobs.iter()
                .all(|j| j["status"] == "completed" && j["id"] == jobs[0]["id"])
        );
        let id = jobs[0]["id"].as_str().unwrap();
        let dir = jobs_root().unwrap().join(id);
        let mut job = load_job(&dir).unwrap();
        // A saved response can recover even when process died before saving received state.
        job.status = JobStatus::Submitting;
        job.artifact = None;
        save_job(&dir, &mut job).unwrap();
        fs::remove_file(dir.join("result.png")).unwrap();
        assert_eq!(
            submit_with(prepared("image-generation", "concurrent"), Some(&t)).unwrap()["status"],
            "completed"
        );
        // Existing publication and original reference bytes remain unchanged on rejection.
        let output = dir.join("keep.png");
        fs::write(&output, b"original").unwrap();
        assert!(publish(&dir, &load_job(&dir).unwrap(), &output, false).is_err());
        assert_eq!(fs::read(output).unwrap(), b"original");
        // Accept-then-close: the request may have arrived, so it stays uncertain.
        let (t, seen, handle) = server(vec![Vec::new()], true);
        let first = outcome(submit_with(
            prepared("video-generation", "uncertain"),
            Some(&t),
        ));
        assert_eq!(first.code, "job_uncertain", "{}", first.message);
        assert_eq!(first.job["status"], "uncertain");
        handle.join().unwrap();
        let retry = outcome(submit_with(
            prepared("video-generation", "uncertain"),
            Some(&t),
        ));
        assert_eq!(retry.code, "job_uncertain");
        assert_eq!(retry.job["status"], "uncertain");
        assert_eq!(
            seen.lock().unwrap().len(),
            1,
            "ambiguous transport outcome must never automatically resubmit"
        );
        let rejection=b"HTTP/1.1 400 Bad Request\r\nContent-Length: 18\r\nConnection: close\r\n\r\ninvalid parameters".to_vec();
        let (t, seen, handle) = server(vec![rejection], true);
        let first = outcome(submit_with(
            prepared("video-generation", "rejected"),
            Some(&t),
        ));
        assert_eq!(first.code, "job_rejected");
        handle.join().unwrap();
        let again = outcome(submit_with(
            prepared("video-generation", "rejected"),
            Some(&t),
        ));
        assert_eq!(again.code, "job_rejected");
        assert_eq!(again.job["status"], "rejected");
        assert_eq!(seen.lock().unwrap().len(), 1);
    }
    #[test]
    fn video_job_resume_and_redirect_auth() {
        if std::env::var_os("SKYWRITE_GENERATION_VIDEO_CHILD").is_none() {
            let temp = tempfile::tempdir().unwrap();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "generation::tests::video_job_resume_and_redirect_auth",
                    "--nocapture",
                ])
                .env("SKYWRITE_GENERATION_VIDEO_CHILD", "1")
                .env("SKYWRITE_HOME", temp.path())
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let fixture = tempfile::Builder::new().suffix(".mp4").tempfile().unwrap();
        let mut args = crate::process::args(&[
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=orange:s=64x64:r=10:d=0.3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
        ]);
        args.push(fixture.path().as_os_str().to_owned());
        crate::process::run("ffmpeg", &args, Duration::from_secs(15), 1024 * 1024).unwrap();
        let video = fs::read(fixture.path()).unwrap();
        let content=[format!("HTTP/1.1 200 OK\r\nContent-Type: video/mp4\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",video.len()).into_bytes(),video].concat();
        let(t,seen,handle)=server(vec![json_http(json!({"id":"known-job_1","status":"pending","polling_url":"https://ignored.invalid/path"})),json_http(json!({"id":"known-job_1","status":"in_progress"})),json_http(json!({"id":"known-job_1","status":"completed","unsigned_urls":["https://ignored.invalid/path"],"usage":{"cost":0.25}})),b"HTTP/1.1 302 Found\r\nLocation: /download\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec(),content],true);
        let first = submit_with(prepared("video-generation", "video-resume"), Some(&t)).unwrap();
        assert_eq!(first["status"], "in_progress");
        let done = submit_with(prepared("video-generation", "video-resume"), Some(&t)).unwrap();
        assert_eq!(done["status"], "completed");
        handle.join().unwrap();
        let cached = submit_with(prepared("video-generation", "video-resume"), Some(&t)).unwrap();
        assert_eq!(cached["artifact"], done["artifact"]);
        let seen = seen.lock().unwrap();
        assert_eq!(seen.iter().filter(|s| s.starts_with("POST")).count(), 1);
        assert_eq!(seen.len(), 5);
        assert!(seen[3].contains("/videos/known-job_1/content?index=0"));
        let media =
            crate::media::probe(Path::new(done["artifact_path"].as_str().unwrap())).unwrap();
        assert_eq!(media.video().unwrap().width, Some(64));
        assert!((media.duration - 0.3).abs() < 0.03);
    }
    #[test]
    fn signed_upscale_url_expiry_preserves_identity() {
        let mut first = prepared("video-upscaling", "upscale");
        first.common.dry_run = true;
        first.references =
            vec![json!({"sha256":"stable-source-content-hash","source_job":"known"})];
        first.body["input_references"] = json!([{"type":"video_url","video_url":{"url":"https://example.com/video?token=first"}}]);
        let a = submit_with(first, None).unwrap();
        let mut second = prepared("video-upscaling", "upscale");
        second.common.dry_run = true;
        second.references =
            vec![json!({"sha256":"stable-source-content-hash","source_job":"known"})];
        second.body["input_references"] = json!([{"type":"video_url","video_url":{"url":"https://example.com/video?token=second"}}]);
        let b = submit_with(second, None).unwrap();
        assert_eq!(a["id"], b["id"]);
        assert!(!serde_json::to_string(&a).unwrap().contains("token="));
    }
    #[test]
    fn generation_http_header_and_body_deadlines() {
        for body_stall in [false, true] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            let thread = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut buffer = [0; 4096];
                let _ = stream.read(&mut buffer).unwrap();
                if body_stall {
                    stream
                        .write_all(
                            b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{",
                        )
                        .unwrap();
                }
                // Hold the rest until the client's deadline drops the connection.
                // A fixed sleep let a descheduled client find the full response
                // ready and succeed; the read timeout only bounds a broken deadline.
                while matches!(stream.read(&mut buffer), Ok(n) if n > 0) {}
                let _ = stream.write_all(if body_stall {
                    b"}"
                } else {
                    b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"
                });
            });
            let transport = Transport {
                client: Transport::client_with_deadline(Duration::from_millis(80)).unwrap(),
                key: "DUMMY".into(),
                base: format!("http://{address}"),
            };
            let start = Instant::now();
            let error = transport.json("/videos/known", None).unwrap_err();
            assert!(
                format!("{error:#}").to_lowercase().contains("timed out"),
                "{error:#}"
            );
            assert!(start.elapsed() < Duration::from_secs(1));
            thread.join().unwrap();
        }
    }
    #[test]
    fn undecodable_video_remains_ready_and_retry_only_downloads() {
        if std::env::var_os("SKYWRITE_VIDEO_DECODE_TEST_CHILD").is_none() {
            let temp = tempfile::tempdir().unwrap();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "generation::tests::undecodable_video_remains_ready_and_retry_only_downloads",
                    "--nocapture",
                ])
                .env("SKYWRITE_VIDEO_DECODE_TEST_CHILD", "1")
                .env("SKYWRITE_HOME", temp.path())
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source.mp4");
        let mut args = crate::process::args(&[
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=orange:s=32x24:r=24:d=0.25",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ]);
        args.push(source.as_os_str().to_owned());
        crate::process::run("ffmpeg", &args, Duration::from_secs(15), 1024 * 1024).unwrap();
        let healthy = fs::read(&source).unwrap();
        let mut corrupt = healthy.clone();
        let mdat = corrupt.windows(4).position(|p| p == b"mdat").unwrap();
        let size = u32::from_be_bytes(corrupt[mdat - 4..mdat].try_into().unwrap()) as usize;
        corrupt[mdat + 4..mdat - 4 + size].fill(0);
        fs::write(temp.path().join("corrupt.mp4"), &corrupt).unwrap();
        assert!(
            crate::media::probe(&temp.path().join("corrupt.mp4"))
                .unwrap()
                .has_video()
        );
        let binary_response = |bytes: &[u8]| {
            [format!("HTTP/1.1 200 OK\r\nContent-Type: video/mp4\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", bytes.len()).into_bytes(), bytes.to_vec()].concat()
        };
        let (transport, seen, handle) = server(
            vec![
                json_http(json!({"id":"decode-job","status":"completed","usage":{"cost":0.25}})),
                binary_response(&corrupt),
                binary_response(&healthy),
            ],
            true,
        );
        let error = submit_with(
            prepared("video-generation", "decode-recovery"),
            Some(&transport),
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("decode validation"));
        let dir = fs::read_dir(jobs_root().unwrap())
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let retained = load_job(&dir).unwrap();
        assert_eq!(retained.status, JobStatus::Ready);
        assert!(retained.artifact.is_none());
        assert_eq!(retained.usage.unwrap()["cost"], 0.25);
        assert!(!dir.join("result.mp4").exists());
        let done = submit_with(
            prepared("video-generation", "decode-recovery"),
            Some(&transport),
        )
        .unwrap();
        handle.join().unwrap();
        assert_eq!(done["status"], "completed");
        assert_eq!(done["artifact"]["decode_validation_version"], 1);
        let seen = seen.lock().unwrap();
        assert_eq!(
            seen.iter().filter(|line| line.starts_with("POST")).count(),
            1
        );
        assert_eq!(
            seen.iter()
                .filter(|line| line.contains("/content?"))
                .count(),
            2
        );
    }
    #[test]
    fn media_bounds_and_capability_inverse() {
        assert_eq!(limited(&b"1234"[..], 4).unwrap(), b"1234");
        assert!(limited(&b"12345"[..], 4).is_err());
        assert!(remote_id("../escape").is_err());
        assert!(remote_id("gen-vid_123").is_ok());
        assert!(valid_id("../escape").is_err());
        let mut body = json!({});
        let caps = json!({"supported_parameters":{"resolution":{"type":"enum","values":["1K","2K"]},"seed":{"type":"boolean"}}});
        image_parameter(&caps, &mut body, "resolution", Some(json!("2K"))).unwrap();
        assert!(image_parameter(&caps, &mut body, "resolution", Some(json!("4K"))).is_err());
        assert!(image_parameter(&caps, &mut body, "unknown", Some(json!(1))).is_err());
        assert_eq!(image_type(&fixture_png()).unwrap(), ("image/png", "png"));
        assert!(image_type(b"not an image").is_err());
        let t = Transport {
            client: Transport::client().unwrap(),
            key: "SECRET".into(),
            base: BASE.into(),
        };
        let request = json!({"input_references":[{"video_url":{"url":"https://example.com/x?token=private"}}]});
        let message = t.diagnostic("SECRET https://example.com/x?token=private", Some(&request));
        assert!(!message.contains("SECRET"));
        assert!(!message.contains("token=private"));
    }
    #[test]
    fn audio_jobs_http_recovery() {
        if std::env::var_os("SKYWRITE_AUDIO_JOB_CHILD").is_none() {
            let home = tempfile::tempdir().unwrap();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "generation::tests::audio_jobs_http_recovery",
                    "--nocapture",
                ])
                .env("SKYWRITE_AUDIO_JOB_CHILD", "1")
                .env("SKYWRITE_HOME", home.path())
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let wav = tempfile::Builder::new().suffix(".wav").tempfile().unwrap();
        let mut args = crate::process::args(&[
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=660:duration=0.2",
            "-acodec",
            "pcm_s16le",
        ]);
        args.push(wav.path().as_os_str().to_owned());
        crate::process::run("ffmpeg", &args, Duration::from_secs(10), 1024 * 1024).unwrap();
        let bytes = fs::read(wav.path()).unwrap();
        let raw=[format!("HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nx-generation-id: gen-speech-test\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",bytes.len()).into_bytes(),bytes.clone()].concat();
        let (transport, seen, handle) = server(
            vec![raw, json_http(json!({"data":{"total_cost":0.03}}))],
            true,
        );
        let speech = || {
            let mut p = prepared("speech-generation", "speech-http");
            p.body = json!({"model":"test/model","input":"Hello","voice":"test","response_format":"mp3"});
            p
        };
        let first = submit_with(speech(), Some(&transport)).unwrap();
        assert_eq!(first["status"], "completed");
        assert_eq!(first["usage"]["cost"], 0.03);
        let speech_id = first["id"].as_str().unwrap().to_owned();
        handle.join().unwrap();
        assert_eq!(
            seen.lock().unwrap()[0].split_whitespace().nth(1),
            Some("/audio/speech")
        );
        let dir = jobs_root().unwrap().join(first["id"].as_str().unwrap());
        let mut job = load_job(&dir).unwrap();
        job.status = JobStatus::Submitting;
        job.artifact = None;
        save_job(&dir, &mut job).unwrap();
        fs::remove_file(dir.join("result.wav")).unwrap();
        let restored = submit_with(speech(), Some(&transport)).unwrap();
        assert_eq!(restored["status"], "completed");
        assert_eq!(
            seen.lock().unwrap().len(),
            2,
            "savedresponse recovery must not repeat speech POST or settled billing"
        );
        let encoded = base64::engine::general_purpose::STANDARD.encode(&bytes);
        let stream = format!(
            "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
            json!({"id":"gen-music-test","choices":[{"delta":{"audio":{"data":encoded}}}]}),
            json!({"id":"gen-music-test","choices":[],"usage":{"cost":0.04}})
        );
        let response=[format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",stream.len()).into_bytes(),stream.into_bytes()].concat();
        let (transport, seen, handle) = server(vec![response], true);
        let music = || prepared("music-generation", "music-http");
        let first = submit_with(music(), Some(&transport)).unwrap();
        assert_eq!(first["status"], "completed");
        assert_eq!(first["usage"]["cost"], 0.04);
        handle.join().unwrap();
        assert_eq!(
            seen.lock().unwrap()[0].split_whitespace().nth(1),
            Some("/chat/completions")
        );
        assert_eq!(
            submit_with(music(), Some(&transport)).unwrap()["id"],
            first["id"]
        );
        assert_eq!(seen.lock().unwrap().len(), 1);
        // Refresh bills shared child identities once while retaining every
        // playback occurrence in the combined job's section list.
        let music_id = first["id"].as_str().unwrap();
        let parent_id = bytes_sha256(b"billing-refresh-parent");
        let (parent_dir, parent_lock) = locked_job(&parent_id).unwrap();
        let mut parent = load_job(&jobs_root().unwrap().join(music_id)).unwrap();
        parent.id = parent_id.clone();
        parent.task = "speech-generation".into();
        parent.generation_id = None;
        parent.usage = None;
        parent.split = Some(json!({"sections":[
            {"job_id":music_id}, {"job_id":music_id}, {"job_id":speech_id}
        ]}));
        let artifact = parent.artifact.as_ref().unwrap();
        fs::copy(
            jobs_root().unwrap().join(music_id).join(&artifact.file),
            parent_dir.join(&artifact.file),
        )
        .unwrap();
        save_job(&parent_dir, &mut parent).unwrap();
        drop(parent_lock);
        let refreshed = execute_jobs(JobsCommand::Status {
            id: parent_id,
            refresh: true,
        })
        .unwrap();
        assert!((refreshed["usage"]["cost"].as_f64().unwrap() - 0.07).abs() < 1e-9);
        assert_eq!(refreshed["split"]["sections"].as_array().unwrap().len(), 3);
        let partial = b"data: {\"id\":\"gen-partial\",\"choices\":[{\"delta\":{\"audio\":{\"data\":\"SUQz\"}}}]}\n\n";
        let response=[format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",partial.len()).into_bytes(),partial.to_vec()].concat();
        let (transport, seen, handle) = server(vec![response], true);
        let incomplete = || prepared("music-generation", "music-partial");
        assert!(submit_with(incomplete(), Some(&transport)).is_err());
        handle.join().unwrap();
        let only_job = fs::read_dir(jobs_root().unwrap())
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter_map(|dir| load_job(&dir).ok())
            .find(|job| job.request["prompt"] == "music-partial")
            .unwrap();
        assert_eq!(only_job.generation_id.as_deref(), Some("gen-partial"));
        assert_eq!(only_job.status, JobStatus::Uncertain);
        assert_eq!(
            outcome(submit_with(incomplete(), Some(&transport))).job["status"],
            "uncertain"
        );
        assert_eq!(
            seen.lock().unwrap().len(),
            1,
            "incomplete audio stream must not resubmit"
        );
    }
    #[test]
    fn music_reference_blobs_are_not_persisted_or_echoed_in_errors() {
        let body = json!({"model":"google/lyria-test","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":format!("data:image/png;base64,{}","x".repeat(1024*1024))}}]}]});
        let clean = sanitized_request(&body);
        assert!(serde_json::to_vec(&clean).unwrap().len() < 1024);
        let t = Transport {
            client: Transport::client().unwrap(),
            key: "SECRET".into(),
            base: BASE.into(),
        };
        let body = json!({"messages":[{"content":[{"image_url":{"url":"data:image/png;base64,SECRETIMAGE"}}]}]});
        let error = t.diagnostic(
            "bad reference data:image/png;base64,SECRETIMAGE plus SECRET",
            Some(&body),
        );
        assert!(!error.contains("data:image"));
        assert!(!error.contains("SECRET"));
    }
}
