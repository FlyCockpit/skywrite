<p align="center">
  <img src=".github/assets/logo.png" alt="" width="160" height="160">
</p>

<h1 align="center">Skywrite</h1>

<p align="center">A Rust CLI that gives coding agents a structured, JSON-first view of local media and a small edit format they can validate, render, or export.</p>

<p align="center">
  <a href="LICENSE"><img src="https://shieldcn.dev/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://github.com/FlyCockpit/skywrite/releases"><img src="https://shieldcn.dev/github/FlyCockpit/skywrite/release.svg" alt="GitHub release"></a>
  <a href="https://www.rust-lang.org/tools/install"><img src="https://shieldcn.dev/badge/Rust-1.91%2B-orange.svg?logo=rust" alt="Rust 1.91+"></a>
  <a href="https://github.com/FlyCockpit"><img src="https://shieldcn.dev/badge/part%20of-FlyCockpit-0ea5e9.svg" alt="Part of FlyCockpit"></a>
</p>

Skywrite is for coding agents that work with video and audio. It uses FFmpeg/ffprobe directly. OpenRouter powers optional transcription, media understanding, edit suggestions, and image/video/narration/music generation; transcription, understanding and edit suggestions can also use a local or other OpenAI-compatible server (llama.cpp, Ollama, LM Studio). Transcription can also run on the computer itself with NVIDIA Parakeet (free, no key, audio stays local). Hyperframes and Remotion are optional output tools. Upstream Takumi is embedded for native still graphics.

This is an assembly editor: source selection, in points, order, gaps, stills, constant speeds, and audio overlays. Finish detailed transitions, titles, grading, and effects in your NLE or exported composition project.

## Features

- **Media inspection.** `inspect`, frame sampling and descriptions through FFmpeg/ffprobe, with optional OpenRouter analysis and transcription with word timestamps.
- **Multi-recording synchronization.** Align recordings by audio waveform or by transcript, with drift estimates and quality reporting.
- **A small edit format.** A layered edit JSON format (version 1) with validate, lint and review tools, and a native FFmpeg MP4 renderer.
- **Export and import.** Export to FCPXML, Premiere XML (xmeml), Hyperframes, Remotion and an FFmpeg script; import Premiere/FCP 7 XML, and `.prproj` experimentally.
- **Native still graphics.** Embedded upstream Takumi renders HTML or JSON templates to PNG, JPEG or WebP without a browser.
- **Optional generation.** Image, video, narration and music generation and upscaling through OpenRouter, with durable jobs and optional S3/R2 upload.
- **Agent workspace.** Built-in skills, saved style prompts, task model defaults, and `skywrite nit` feedback capture.

## How it works

Skywrite is a single Rust binary. It shells out to FFmpeg and ffprobe for all decoding and encoding, calls OpenRouter only for commands that use a model, and embeds Takumi for raster graphics. All successful commands emit one JSON document on stdout. Progress and errors go to stderr; errors have a JSON `error` object and nonzero exit status. Generation commands exit 0 only for a completed or still-running job; otherwise the error carries a `code` (`not_sent`, `job_uncertain`, `job_rejected`, …) and the job receipt ([generation](docs/generation.md)). `--help` is human-readable. Output files are never replaced without `--overwrite`. Consumed media, edit JSON, transcript, and analysis inputs cannot be used as output destinations, including with `--overwrite`. Paths in an edit are relative to the edit JSON file; exported FCPXML uses absolute file URLs.

## Quick start

Skywrite needs FFmpeg 5.1 or newer with `ffprobe` on your `PATH` (Homebrew installs `ffmpeg` automatically; on Debian or Ubuntu: `apt-get install ffmpeg`; for `libass`/`rubberband` see [Installation](#installation)).

**1. Install.** Once v1.0.0 is published, install with Homebrew on macOS or Linux:

```sh
brew install FlyCockpit/tap/skywrite
```

**Or download a prebuilt archive** from [GitHub releases](https://github.com/FlyCockpit/skywrite/releases), check it against `SHA256SUMS` and put the binary on your `PATH`:

```sh
VERSION=1.0.0
TARGET=x86_64-unknown-linux-musl   # or aarch64-unknown-linux-musl, aarch64-apple-darwin, x86_64-apple-darwin
BASE=https://github.com/FlyCockpit/skywrite/releases/download/v$VERSION
curl -fsSLO "$BASE/skywrite-$VERSION-$TARGET.tar.gz"
curl -fsSLO "$BASE/SHA256SUMS"
sha256sum --check --ignore-missing SHA256SUMS   # macOS: shasum -a 256 --check --ignore-missing SHA256SUMS
tar -xzf "skywrite-$VERSION-$TARGET.tar.gz"
mkdir -p ~/.local/bin
install -m 0755 "skywrite-$VERSION-$TARGET/skywrite" ~/.local/bin/
export PATH="$HOME/.local/bin:$PATH"   # add this line to your shell profile to keep it
```

**Or build from source** (the only option until the first release is published). This needs Rust 1.91 or newer ([rustup](https://rustup.rs)), and cmake and a C++ compiler for the on-device transcription engine that the default build includes (on Debian or Ubuntu: `apt-get install cmake g++`). The first build compiles that engine's C++ and takes several minutes.

```sh
git clone https://github.com/FlyCockpit/skywrite.git
cd skywrite
cargo build --release --locked
mkdir -p ~/.local/bin
install -m 0755 target/release/skywrite ~/.local/bin/
export PATH="$HOME/.local/bin:$PATH"   # add this line to your shell profile to keep it
```

Without cmake or a C++ compiler, build with `cargo build --release --locked --no-default-features`. That build leaves out only on-device transcription: `ondevice:` models then report that the engine is missing.

**2. Try it.** The `ffmpeg` line makes a 3-second test clip with color bars and a tone:

```sh
skywrite doctor
skywrite init
skywrite schema
ffmpeg -f lavfi -i testsrc=d=3 -f lavfi -i sine=d=3 -pix_fmt yuv420p camera-a.mp4
skywrite inspect camera-a.mp4
skywrite skills read technical-explainer
```

## Installation

Skywrite needs FFmpeg 5.1 or newer and ffprobe on your `PATH` (the full test suite passes on 5.1.2, 6.1.1, 7.0.2, 7.1, 7.1.1, 8.0.1, 8.1.2 and 9.1; see [validation](docs/validation.md#ffmpeg-version-compatibility)); for security fixes, use the latest point release of a maintained FFmpeg branch. FFmpeg must include H.264 (`libx264`) and AAC encoding for the built-in MP4 renderer. Linux and macOS are supported. Burned-in captions also need the `subtitles` filter (libass). Homebrew's `ffmpeg` formula lacks libass and rubberband; for burned-in captions or pitch-preserving speed changes on Homebrew (including macOS), install the keg-only `ffmpeg-full` and put `$(brew --prefix ffmpeg-full)/bin` first on your `PATH`.

### Homebrew

Once v1.0.0 is published, install Skywrite on macOS (Apple silicon or Intel) or Linux (x86_64 or arm64) from the FlyCockpit tap:

```sh
brew install FlyCockpit/tap/skywrite
```

The formula installs the prebuilt release binary (and its third-party license notices) and declares Homebrew's `ffmpeg` formula as a runtime dependency so `ffmpeg` and `ffprobe` are available on `PATH`. Run `skywrite doctor` to verify your FFmpeg filters; for burned-in captions (`subtitles`/libass) and `rubberband` time-stretching, install `ffmpeg-full` and prepend `$(brew --prefix ffmpeg-full)/bin` to `PATH`.

### Prebuilt binaries

As a fallback when not using Homebrew, each [GitHub release](https://github.com/FlyCockpit/skywrite/releases) has `skywrite-<version>-<target>.tar.gz` archives for Linux (`x86_64-unknown-linux-musl`, `aarch64-unknown-linux-musl`; static binaries that run on any distribution, with no glibc version requirement) and macOS (`aarch64-apple-darwin`, `x86_64-apple-darwin`), the generated Homebrew formula (`skywrite.rb`), a `SHA256SUMS` file and the third-party license notices. The [Quick start](#quick-start) shows how to download, check and install an archive.

Every release asset, including `skywrite.rb` and `SHA256SUMS`, carries a signed GitHub build provenance attestation. With the [GitHub CLI](https://cli.github.com/) you can check that a file was built by this repository's release workflow. Run it in the directory and shell where you downloaded the archive in the [Quick start](#quick-start), so `VERSION` and `TARGET` are still set:

```sh
gh attestation verify "skywrite-$VERSION-$TARGET.tar.gz" --repo FlyCockpit/skywrite
```

The crate is not published to crates.io.

### Build from source

Rust 1.91 or newer, cmake and a C++ compiler are required (`--no-default-features` builds without cmake and C++ but leaves out on-device transcription). The [Quick start](#quick-start) has the commands.

`doctor` lists model `providers` and checks that each configured custom provider answers its `/models` (no generation; OpenRouter is not contacted; `network_checked` says whether any check ran). It also reports `face_detector` (whether the pinned pure-Rust on-device YuNet face detector `ondevice:yunet-2023mar` is downloaded and how to pre-fetch it), `face_matcher` (whether the pinned pure-Rust on-device SFace face matcher `ondevice:sface-2021dec`, 39 MB, Apache-2.0, cosine default threshold `0.363`, is downloaded and how to pre-fetch it), `audio_stretcher.rubberband_available`: whether this FFmpeg has the `rubberband` filter used for pitch-preserving speed changes (see [edit format](docs/edit-format.md)). It also reports `burned_captions.subtitles_filter_available`: whether this FFmpeg has the libass `subtitles` filter that burned-in captions need. When the filter is missing, a `fix` hint says how to get it (see [Installation](#installation)).

The core is Rust. Direct dependencies include established projects: clap, serde/serde_json, anyhow, reqwest with Rustls (aws-lc-rs, preferring hybrid post-quantum X25519MLKEM768 key exchange), RustCrypto sha2, tempfile, signal-hook, Tokio, and Apache Arrow’s `object_store` S3 backend. `Cargo.lock` records the exact resolved dependency tree. No Python or Node runtime is needed for inspection, synchronization, FCPXML export, or the native FFmpeg renderer.

## Configuration

`skywrite init` creates offline starter preferences without replacing existing choices. `skywrite defaults image` shows saved/effective choices and their origin; `skywrite defaults image set MODEL` changes the saved preference. Environment overrides still apply. See [configuration](docs/configuration.md).

Set `OPENROUTER_API_KEY` only for commands that call a model. Per-task models come from `--model`, `SKYWRITE_<TASK>_MODEL` environment variables, or saved defaults.

**Local and other providers.** `skywrite providers add local --base-url http://127.0.0.1:8080/v1` registers an OpenAI-compatible server (a local `llama-server`, Ollama, LM Studio or another host; `--key-env VAR` names the variable holding its key, which is never stored). Then use `PROVIDER:MODEL` wherever a model is accepted, for example `skywrite describe frames clip.mp4 --every 30 --model local:qwen3.5-0.8b`. A bare ID, or one with `/` before its first `:` (`vendor/model:free`), stays an OpenRouter model. Analysis, frame and video descriptions, transcription (standard multipart, word timestamps still required) and edit suggestions can use any provider; generation stays on OpenRouter. OpenRouter-only fields such as the data policy are never sent elsewhere. `skywrite models list --provider local` lists the server's models and `skywrite doctor` checks that it answers. See [local and other providers](docs/configuration.md#local-and-other-providers). `SKYWRITE_HOME` relocates personal files and `SKYWRITE_CACHE_DIR` or `--cache-dir` relocates the shared cache. S3/R2 credentials are passed explicitly; see [storage setup](docs/storage.md).

## Usage

### First test

```sh
skywrite init
skywrite defaults image
skywrite models list --task image
skywrite skills read technical-explainer
```

Initialization works offline and preserves existing preferences. Model listing is a free catalog request, not generation. Set `OPENROUTER_API_KEY` in the environment inherited by your agent before paid commands. Use `skywrite defaults image set MODEL_ID` to change a preference; the getter also shows environment overrides. See [configuration](docs/configuration.md), [narration and music](docs/audio-generation.md), and [shared outputs](docs/outputs.md).

Record **ALL** frustrations with `skywrite nit 'description'` while testing.

### Understand media

```sh
skywrite inspect camera-a.mp4 camera-b.mp4 recorder.wav
skywrite analyze camera-a.mp4 --local --frames 12 -o camera-a.local.json
```

`inspect` also reports color metadata for video: FFmpeg's decoded `color_transfer`, `color_primaries`, `color_space`, range and pixel format, container tags, and, for MXF, the raw transfer/primaries/coding-equation labels from the header metadata. Private camera labels (for example Canon's) are shown raw and marked as not publicly decodable; Skywrite never guesses an encoding from pixels. When the operator confirms the capture gamma/gamut, declare it as `sources[].color` in the edit with a matching `sources[].lut`. If a camera's labels look wrong or undecodable, record a `skywrite nit` with the raw `inspect` output and the confirmed settings.

Local analysis creates a manifest and persistent JPEG frames under the shared content-addressed `~/.cache/skywrite/assets/` cache (or XDG/app override). An agent with image tools can inspect the listed frame paths directly. Frame times are source playback seconds. Uniform samples are sparse evidence: they do not establish exact shot boundaries or reveal every event in a long recording.

For optional OpenRouter calls, set `OPENROUTER_API_KEY` in the environment. Discover current capabilities with `skywrite models list --task analysis`, then select `--model MODEL_ID`, `SKYWRITE_ANALYSIS_MODEL`, or a saved default (`skywrite defaults analysis set MODEL_ID`). Skywrite does not guess an evolving model ID.

```sh
skywrite transcribe recorder.wav --language en -o recorder.transcript.json
skywrite analyze camera-a.mp4 --model YOUR_VISION_MODEL --prompt 'Find useful interview selects and cutaways' -o camera-a.analysis.json
skywrite analyze recorder.wav --model YOUR_AUDIO_CAPABLE_MODEL --transcript recorder.transcript.json -o recorder.analysis.json
```

Transcription uses `/audio/transcriptions` (OpenRouter's JSON body, or the standard OpenAI multipart form for other providers), requests `verbose_json` with word timestamps, and sends bounded 16-kHz mono WAV chunks (60 seconds by default; adjustable from 10–120). Responses lacking actual word timestamps are rejected instead of estimating word positions. Non-speech events (for example `[laughs]`) are not stored as words. Words whose audio is near silent, or 30 dB below the chunk's typical word level, carry `audio_level_dbfs` and are counted in `usage.low_audio_words`: on ambient audio these are often recognition hallucinations, so listen before using them. Pass `--language` only when all speech is in that language: Whisper models write speech in other languages translated into the hinted one (a tester's Spanish "con la mano" came back as "With my hand" under `--language en`), so omit it for bilingual footage. Chunk timestamps are shifted into source time, preserving any initial audio-stream delay. If a provider returns words out of order, Skywrite sorts them stably by their actual start times, preserving concurrent words and the provider transcript text; stderr and `usage.word_ordering` report any reordering. Generated transcripts include `usage.source_sha256`, the SHA-256 fingerprint of the media bytes. Every transcript attached to media by analysis, edit suggestions, descriptions, review lint or edit caption tracks requires this fingerprint: 64 hex digits, case-insensitive, matching the media content. Byte-identical copies are accepted. Missing, invalid or mismatched fingerprints fail; re-run `skywrite transcribe` on the media, or point the transcript/edit at the media it was made from. Text can lose context at chunk boundaries; inspect important edits around those boundaries.

**On-device transcription (free, private).** `--model ondevice:parakeet-tdt-0.6b-v3` runs NVIDIA Parakeet TDT 0.6B v3 inside Skywrite (transcribe.cpp on ggml): no key, no cost, and the audio never leaves the computer. Its model (740 MB, 8-bit) is downloaded only when you ask: `skywrite models download ondevice:parakeet-tdt-0.6b-v3`, or `--download` on a `transcribe` command. The download comes from a pinned URL, is resumable, must match the pinned size and SHA-256, and is kept in the shared cache under `ondevice/`; after that it works offline. `skywrite models list --provider ondevice` shows whether it is downloaded, its size and its licence (CC BY 4.0: Parakeet TDT 0.6B v3 by NVIDIA, 8-bit GGUF conversion by handy-computer), and `skywrite models remove ondevice:parakeet-tdt-0.6b-v3` deletes it. It needs about 1.5 GB of RAM on CPU (0.3 GB with Metal). A 60-second chunk takes about 2 s on an Apple M4 with Metal and 10–16 s on 4–6 CPU cores; Linux binaries are CPU-only and need an x86-64 CPU with AVX2 (2013 on) or any 64-bit ARM. It transcribes 25 European languages and detects the language itself. Word times are the model's own token timings (80 ms steps), and every guarantee above holds. It keeps fewer fillers and restarts than the default Scribe v2 ([evaluation](docs/model-evaluation.md#on-device-parakeet-2026-11-23-rebuilt-windows-not-the-chunks-above)), which stays the default. `skywrite defaults transcription set ondevice:parakeet-tdt-0.6b-v3` makes it yours. See [on-device transcription](docs/configuration.md#on-device-transcription).

`--start SECONDS --duration SECONDS` limits the selected range for transcription and analysis. Transcription word positions remain relative to the full source, including that starting offset. A transcript supplied to `analyze --transcript` must carry the SHA-256 of the analyzed media bytes in `usage.source_sha256` (`skywrite transcribe` writes it), so it also works for an identical copy of the file. Identity is checked before model requests and, where practical, before other expensive work. Audio-only remote analysis without a transcript sends at most the first 60 seconds of the chosen range and labels that coverage. Video analysis sends sampled frames; include a transcript to supply dialogue.

Explicit remote commands may incur OpenRouter charges. Requests have time, size, frame, and output-token limits, with no automatic paid retries. Exact API request content, model, endpoint, and provider (name, base URL, headers) are hashed into the shared `~/.cache/skywrite/responses/` response cache; repeated identical requests reuse it. `--cache-dir PATH` relocates it and `--no-cache` disables response cache reads/writes. Derived frame files are cached separately by source content and sampling settings, so copied files share artifacts. Contextual frame-batch descriptions are cached together; descriptions are not independent per-frame entries. Media hashes are cached separately in `<cache root>/media-sha256-v1/`, keyed by canonical path and validated against size, mtime, ctime, device and inode; changes require rehashing. Files modified (mtime or ctime) in the last two seconds are hashed without caching. The cache contains private media-derived data; deleting it is always safe. See [cache details](docs/cache-models.md). Cached requests can be used without a key. The CLI does not enforce an account-wide dollar budget; use a capped API key.

### Synchronize recordings

`--reference` is the recording whose clock your timeline follows (usually the camera on V1); `--asset` is the recording you place against it (usually the separate recorder). Synchronize common audio locally, without any API request:

```sh
skywrite sync --reference camera-a.mp4 --asset recorder.wav --method audio -o recorder.sync.json
```

For speech without shared sound, transcribe each recording and match timestamped words (`--method auto` uses transcripts when both inputs are `.json`):

```sh
skywrite transcribe camera-a.mp4 -o camera-a.transcript.json
skywrite transcribe recorder.wav -o recorder.transcript.json
skywrite sync --reference camera-a.transcript.json --asset recorder.transcript.json -o recorder.sync.json
```

The result always maps **asset time into reference time**:

```text
reference_time = offset_seconds + scale * asset_time
playback_rate = 1 / scale        (the edit `speed` for the asset)
```

A negative `offset_seconds` means the asset started recording first.

Place the result with `sync apply` rather than computing it. Put the camera clip on the timeline in an edit, then:

```sh
skywrite sync apply --sync recorder.sync.json --edit edit.json -o edit.synced.json --verify
```

For every clip of the sync reference (or `--clip TRACK:CLIP`), it adds the asset on a new audio track (`--track`, `--role`, default dialogue): `start` on the first output frame where the asset has sound, the sub-frame remainder in `source_in`, `speed` = `playback_rate` (times the reference clip's own speed when that is not 1), duration trimmed to the real overlap, and the reference clip's own sound muted (`--keep-reference-audio` keeps it). It reports each placement, any `uncovered` timeline inside the reference clip, and validates the edit before writing it next to the input. `--verify` renders each placed clip, re-syncs it against the matching stretch of the reference and reports the residual at both ends; `verify.passed` needs one strong, continuous re-sync covering each clip with both ends within 2 ms (clips under 15 s, or against a reference clip not within 3% of speed 1, are skipped and listed). Results that are not `strong` with drift estimated, or use the envelope method, are refused with the reason and next step; `--allow-limited` overrides for a result the user has checked by ear.

Results report `method` (`audio_waveform`, `audio_envelope` or `transcript`), `quality` (`strong` or `limited`), `drift_estimated`, `drift_ppm`, inlier counts, `anchor_span_seconds`, the matched `asset_interval`/`reference_interval`, residuals (`median_error_seconds`, `p95_error_seconds`, and the `strong_p95_limit_seconds` that `strong` requires), `discontinuous`, `segments` and warnings. A match that several passages support equally fails with an "ambiguous synchronization" error rather than returning a guess. When one mapping does not hold for the whole take (a cut, a dropout or a recorder restart), the result is `discontinuous` with one entry per continuous stretch in `segments` (each with its own `asset_range`, offset, scale and quality; boundaries located from the audio to within about 0.3 s, and each segment stops 0.3 s short of a boundary so no sound is placed with the wrong mapping), the top level describes only the best-supported segment and is `limited`, and `sync apply` places every segment. `skywrite skills read synchronization` has the full checklist and low-confidence steps. Transcript matching uses word/phrase anchors and robust affine fitting to tolerate recognition errors and outliers. Audio alignment finds coarse hypotheses from the sound's energy envelope, then measures waveform anchors (2 s windows, sub-sample peak interpolation, pre-emphasis) every 2 s across the overlap (up to 1800 anchors: every 2 s for takes up to an hour, every 8 s at the 4-hour limit). Sound inside a matched stretch that fits no mapping (strong anchors that disagree with it, or 8 s or more of sound with no match) makes the result `limited` with a warning. On synthetic dual-system takes with scratch-mic damage and 20–208 ppm drift, 2- to 60-minute takes end within about 1.5 ms of the truth ([measured validation](docs/validation.md)). A short or repetitive overlap cannot establish a reliable speed correction. Different microphone positions introduce acoustic delays (about 3 ms per metre); synchronizing to scratch audio does not independently certify camera lip sync.

Default audio input limit is one hour per file; `--max-audio-seconds` changes the bounded limit. Other options include `--max-scale-deviation`, `--tolerance-seconds`, `--min-anchors`, and `--min-span-seconds`. `sync --method transcript` compares words without binding transcripts to media, so it does not require a content fingerprint.

### Create an edit

`skywrite schema` prints agent-facing JSON Schema guidance and examples. A layered edit with B-roll over continuous dialogue:

```json
{
  "version": 1,
  "name": "First assembly",
  "width": 1280,
  "height": 720,
  "fps": {"num": 30, "den": 1},
  "video": [
    {"name": "A-roll", "clips": [
      {"start": 0, "source": "camera-a.mp4", "source_in": 2, "duration": 8, "audio": {"volume": 0}},
      {"start": 8, "source": "title.png", "duration": 2, "fade_out": 1}
    ]},
    {"name": "B-roll", "clips": [
      {"start": 3, "source": "camera-b.mp4", "source_in": 20, "duration": 3, "audio": {"volume": 0}}
    ]}
  ],
  "audio": [
    {"name": "Recorder", "clips": [{"start": 0, "source": "recorder.wav", "source_in": 12, "duration": 8, "fade_out": 0.25}]},
    {"name": "Music", "clips": [{"start": 0, "source": "bed.mp3", "duration": 10, "volume": 0.3,
      "volume_keyframes": [{"time": 7.5, "volume": 1}, {"time": 8.5, "volume": 2}], "fade_out": 1.5}]}
  ],
  "master": {"limiter_db": -1}
}
```

Every clip has an explicit timeline `start`. Video track 0 is the bottom layer; upper tracks composite above it with transparent letterboxing, optional `opacity` and picture fades. Empty timeline is black and silent. A video clip's own sound is controlled by its `audio` object; sound-only media go on `audio` tracks. `source_in` and `duration` are seconds; **duration is output duration**, and a clip consumes `duration * speed` source seconds. Volumes are linear gains (0 mutes) with optional keyframes and fades. `sources[]` can declare an operator-confirmed color encoding and a `.cube` LUT for the render. See [edit format](docs/edit-format.md).

Validation checks real source files, source ranges, overlaps within a track, finite positive numbers, supported rates, stream types, LUT files and even dimensions. Starts and durations are rounded to the rational frame grid, with warnings in the validation result. Use `fps={"num":30000,"den":1001}` for NTSC timing. Sources use their presentation timeline; changing a sample-rate label or frame-rate declaration does not itself prove clock drift.

An external agent can write the JSON itself, or request a model draft from saved analyses:

```sh
skywrite edit suggest --analysis camera-a.analysis.json recorder.analysis.json --brief 'Make a concise opening with complete thoughts' --model YOUR_TEXT_MODEL -o edit.json
skywrite edit validate edit.json
```

Suggestions use only analyzed sources and are validated before being written. Models still need editorial review; sparse observations cannot guarantee a good cut. The deterministic renderer never executes generated Python/JavaScript or asks a model to hand-author FCPXML.

### Describe frames and video

```sh
skywrite describe frames camera-a.mp4 --every 30 -o survey.json
skywrite describe frames camera-a.mp4 --around 125.4 --window 1 --cast cast.json -o cut.json
skywrite describe video camera-a.mp4 --start 56 --duration 8 -o moment.json
skywrite describe frames camera-a.mp4 --interval 1 --focus faces -o faces-out.json
skywrite describe frames clip1.mp4 clip2.mp4 --interval 1 --focus faces --match-faces --yes -o matched.json
skywrite describe frames camera-a.mp4 --interval 1 --focus "what is on the sign" --focus-schema sign.json -o signs.json
skywrite describe cache camera-a.mp4
skywrite faces match clip1.mp4 clip2.mp4 photo.jpg --yes -o people.json
skywrite faces compare photo-a.jpg clip-b.mp4 --yes -o compare.json
skywrite faces clear-cache
```

Frame descriptions are cached per exact frame, frame size, model, prompt and cast (frames and clips keep the displayed, upright shape of rotated phone footage), and selected on the source's absolute frame grid, so a dense pass around a candidate cut reuses everything a coarse survey already described. A cast file of text appearance descriptions adds advisory "who is visible" hints (no face recognition). Video descriptions report timed gestures, expressions and shot changes from a short re-encoded range. Defaults (GPT-6 Luna for frames, Gemini 3.1 Flash Lite for video, Scribe v2 for verbatim transcription) come from a measured [model evaluation](docs/model-evaluation.md). Understanding requests use zero-retention providers by default. `describe frames --transcript words.json` requires a matching `usage.source_sha256` before model requests. `--focus faces` runs the pure-Rust on-device YuNet face detector (`ondevice:yunet-2023mar`, 233 KB, MIT, SHA-256 verified) on each extracted frame and returns normalized `0..1` `[x1, y1, x2, y2]` boxes with `confidence` and `source: "detected"` without sending a focus request to the vision model (pre-fetch with `skywrite models download ondevice:yunet-2023mar`, confirm the interactive TTY consent prompt naming the model, size, license, pinned download URL and cache path, or pass `--yes` on first use; when unavailable or declined in `--face-detector auto`, falls back to vision-model boxes labelled `source: "estimated"`, and `--face-detector on` requires the detector or grounds a custom `--focus` with `detected_faces`). Other `--focus TEXT` (with an optional `--focus-schema` JSON Schema) asks each frame or clip for exactly what a task needs, returned under `focus` beside the unchanged description and validated (one corrective retry, then a typed failure); coordinates are normalized 0..1 from the top-left, boxes `[x1, y1, x2, y2]`, and are vision-model estimates (`source: "estimated"`). Focus answers are cached separately (including the detector version and thresholds when on-device detection runs), so a cached description is never paid for again; a valid answer that cannot be written to the cache is still returned with `cache_error`. `describe cache SOURCE` lists what is cached. See [descriptions](docs/describe.md).

#### Opt-in on-device face matching and biometric privacy

Face matching ("is the same person in these assets or frames?") is separate from face detection and **off by default**. Opt in either with `skywrite faces match <SOURCES>...` / `skywrite faces compare <SOURCE_A> <SOURCE_B>` (no vision model, no API key; accepts video clips and still images) or by adding `--match-faces` alongside `skywrite describe frames <SOURCES>... --focus faces`. Matching uses pure-Rust on-device YuNet (`ondevice:yunet-2023mar`, 233 KB, MIT) + OpenCV Zoo SFace (`ondevice:sface-2021dec`, 39 MB, Apache-2.0) with L2-normalized cosine similarity (published default threshold `0.363` from OpenCV Zoo LFW evaluation) and UPGMA average-linkage clustering, emitting per-run `p1`, `p2`, … labels and pairwise/cluster similarity scores.

**Biometric privacy (including Illinois BIPA):** face-geometry embeddings are biometric identifiers in jurisdictions such as Illinois (BIPA).
- **What is computed:** 5 facial landmarks (for 112×112 alignment) and a 128-D SFace embedding per detected face (up to 2,000 faces per run), solely to compare cosine similarity within the invocation.
- **Where it stays:** face matching itself runs 100% on this device — zero telemetry, and raw embeddings and landmarks never leave the device and are **never** emitted in JSON output or logs. With standalone `skywrite faces match` / `skywrite faces compare`, **no frame images leave the device either** (zero network inference, no API key). With `skywrite describe frames --focus faces --match-faces`, face matching remains strictly on-device, while uncached general frame descriptions still send extracted frame images to your configured vision-model provider (just like ordinary `describe frames`).
- **No disk persistence by default:** embeddings live strictly in memory for the single command and are **never** written to disk unless you explicitly pass `--cache-face-embeddings` (which stores them locally under `<cache>/face-embeddings/`, mode `0700`/`0600`).
- **How to clear:** run `skywrite faces clear-cache` (add `--cache-dir DIR` if using a custom cache) to delete cached embeddings anytime. Remove the downloaded model weights separately with `skywrite models remove ondevice:sface-2021dec` and `skywrite models remove ondevice:yunet-2023mar`.

### Review an edit

```sh
skywrite review sheet camera.mp4 --start 120 --duration 1 --every 2 -o around-cut.jpg
skywrite review cuts edit.json --handles 1.5 --output-dir cut-review
skywrite review lint edit.json --transcript presenter.transcript.json
```

Contact sheets tile consecutive exact frames with source times, so expressions and motion around a candidate cut are visible rather than guessed from sparse samples. Cut auditions are short clips of the rendered edit around every cut for watching and listening. Lint reports objective problems: a visible speaker with no audible dialogue, repeated words at or inside a cut, words clipped by a cut, filler words, dialogue that ends mid-sentence or mid-list (`unfinished_ending`), pauses between words longer than 0.6 s on the edited timeline (`dead_air`, `--dead-air-seconds`; deliberate pauses are marked in the edit's `pauses`), sound cut off mid-flow (applause, music tails), beds close to dialogue level, and brief shots that flash on screen between hard cuts (`brief_shot`; fades and dissolves are not checked yet, black gaps only between full-frame pictures). None of these judge taste. After rendering, `skywrite verify out.mp4 --ends-together --loudness --black --frozen` measures the file: picture and sound ending within 50 ms, integrated loudness and true peak against -16 LUFS ±1 and -1 dBTP (flags change them), a black first frame, black spans of 0.5 s or more, and frozen spans of 2 s or more, allowing the edit's own fades and stills with `--edit edit.json` ([verification](docs/verification.md)). Supplied transcripts require `usage.source_sha256` matching their media before level checks. See [reviewing an edit](docs/review.md).

### Export and render

```sh
skywrite edit export edit.json --to premiere -o edit.xml
# made in the cloud for an editor on a Mac: write their media folder into the XML
skywrite edit export edit.json --to premiere -o edit.xml --media-root /Users/sam/Projects/film
skywrite edit export edit.json --to fcpxml -o edit.fcpxml
skywrite edit render edit.json -o preview.mp4
skywrite edit export edit.json --to ffmpeg -o render.py
python3 render.py --output preview.mp4
skywrite edit export edit.json --to hyperframes -o hyperframes-project
skywrite edit export edit.json --to remotion -o remotion-project
```

- **Import:** `skywrite edit import premiere.xml -o edit.json` brings an editor's Premiere/FCP 7 XML timeline back as a layered edit (layers, linked sound, speed, opacity, levels, fades, markers); `.prproj` is read experimentally.
- **Premiere XML:** writes Final Cut Pro 7 XML (xmeml v5), which Premiere Pro imports. Video tracks, linked sound, audio tracks, speed (Time Remap), opacity/fades and gain keyframes (Audio Levels) are carried, and each video clip gets a Basic Motion Scale (omitted when the fit is exactly 100%) that fits it in the sequence like the render (by displayed size, so rotated phone footage fits upright; for square-pixel sources); whole-frame timing rounds subframe in points, with a warning. Structure and timing are checked with OpenTimelineIO's independent reader; import into Premiere Pro 26.5.2 (macOS 26.3.1) was checked for audio tracks, levels, fades, 23.976 timing, `--media-root` links and speed; captions, opacity keyframes and the fit Scale were not part of that check (see [edit format](docs/edit-format.md)), so report results with `skywrite nit`.
- **FCPXML:** generates an FCPXML 1.10 timeline with rational timing, original-media references, a connected storyline per track, constant retiming, blend and volume keyframes. Actual Final Cut/Resolve import must be checked in those applications; generating XML on Linux cannot certify application import fidelity.
- **Native render:** calls installed FFmpeg, composites layers, applies LUTs, opacity, fades, gain keyframes and the optional master limiter, conforms constant speed, mixes audio, and creates an MP4. Creative speed changes keep pitch with FFmpeg's `rubberband` when available (`--stretcher auto|rubberband|atempo`; see [edit format](docs/edit-format.md)). It preserves the originals. The generated Python renderer uses only the Python standard library and FFmpeg, with the same compiled edit operations. Both show every clip on exactly its frames of the edit's grid at integer and NTSC rates, as the FCPXML and Premiere XML exports place it. Each frame shows the source frame on screen at its source time (`source_in + n × speed / fps`), so the picture stays with the sound; Premiere XML rounds a sub-frame `source_in` to a frame ([edit format](docs/edit-format.md), [validation](docs/validation.md#frame-exact-placement)). NLE exports warn about LUTs and the limiter, which must be applied in the NLE to match.
- **Hyperframes:** exports a new HTML composition project and copied assets for the installed CLI. Follow the generated README for lint/preview/render. Existing project directories are never overwritten.
- **Remotion:** exports a new React composition project and copied assets. Install the generated npm dependencies inside that project, then preview/render using its scripts. This optional backend currently requires integer fps; use FCPXML/FFmpeg for rational fps. Remotion's own runtime and licensing apply.

Unsupported target behavior is reported rather than silently discarded. Exported projects are starting points an agent can extend with graphics and effects; the shared assembly format intentionally stays small.

### Native still graphics with upstream Takumi

```sh
skywrite image render --file title.html -o title.png --width 1280 --height 720
skywrite image render --file card.json -o card.webp --quality 90 --font ./Brand.ttf
```

The renderer embeds original upstream `takumi = 2.20.0` with its `from-html` feature, not a CLI fork. No external Takumi executable, browser, FFmpeg, or system fonts are needed for this command. Rust 1.91 or newer is required to build Skywrite. An unmodified Geist variable font is embedded under its [SIL Open Font License](assets/fonts/OFL.txt); use repeated `--font PATH` to register extra local font files. Select their family in your template. Glyph coverage follows the registered fonts.

Templates are `.html`/`.htm` fragments or upstream Takumi JSON nodes, for example `{"type":"text","text":"Hello","style":{"fontSize":48,"color":"white"}}`. HTML supports upstream inline `style` and `tw` attributes. The stable upstream HTML entry point discards stylesheet elements, so Skywrite rejects `<style>`/`<link>` inputs with guidance to use inline styles. HTML error recovery follows upstream; this is a layout renderer with no JavaScript execution. PNG preserves alpha; WebP/JPEG accept `--quality 0..100` (default 75); PNG rejects quality because it is lossless. The format is inferred from the output extension unless supplied explicitly.

Image-node `src` paths resolve relative to the template. Only local raster images are supported; remote URLs, data URIs, inline image buffers and SVG sources are unsupported. CSS background image resources are outside this interface. Rendering makes no network requests. Templates are limited to one MiB, 4096 rendered nodes and depth 64, with at most 16 megapixels on a canvas whose sides are 1..8192. Local images have the same per-image pixel budget and at most 32 megapixels combined; each font/image is at most 16 MiB, with 32 MiB combined resource bytes, at most 64 image resources and sixteen extra fonts. These are input bounds, not a hard operating-system memory or CPU quota.

Native outputs are published atomically, existing files require `--overwrite`, and the template, loaded fonts and loaded images cannot be replaced by the output. Include resulting stills in the edit's primary clips.

### Agent workspace and reusable workflows

Record **ALL** agent frustrations, bugs and missing features with `skywrite nit 'description'`. This temporary feedback command saves local JSON files in `~/.skywrite/nits/`; nothing is uploaded. Your editor can share that folder. Save creative prompts with `skywrite styles create NAME --content 'prompt'` and read/update them later. `skywrite skills list` discovers built-in Hyperframes, Remotion, FCPXML, FFmpeg, Takumi, sync and workflow instructions; personal Markdown skills can shadow them explicitly. `SKYWRITE_HOME` relocates personal files. See [workspace details](docs/workspace.md).

Tools can be composed: render a native HTML graphic, add its PNG to a Resolve/FCPXML edit, and use a Remotion/Hyperframes project for animation. Generation workflows can build a character image, derive reference frames and supply them to a compatible video model; always check actual reference capabilities before requesting a paid job.

Google Fonts are explicit: `skywrite image render --file title.html -o title.png --google-font 'Inter:wght@400;700'`. Downloads are cached and `--offline` uses cached variants. Takumi supports upstream `tw` utilities and inline styles, not a full browser or arbitrary Tailwind stylesheet compiler. See [fonts](docs/fonts.md), and [shared cache, model discovery and task defaults](docs/cache-models.md).

Generation and upscaling are available through `skywrite generate image|video`, `skywrite upscale image|video`, and `skywrite jobs list|status|resume`. Reuse character references, animate a keyframe, then include generated media in the validated edit format. Durable jobs retain provenance/cost and prevent automatic duplicate paid submissions. Choose a task model explicitly or save its default; preview with `--dry-run`.

AI video upscaling needs an accessible HTTPS source: use `--source-job` for generated video, `--source-url` for a hosted source, or `--upload` with your configured public S3/R2 bucket. OpenRouter currently rejects inline local video data URLs for this operation. `upscale image` is explicitly non-AI FFmpeg Lanczos resizing. See [generation and jobs](docs/generation.md) for commands and recovery limits.

Public S3/R2 sources for local video upscaling are implemented behind explicit `--upload`, with hash reuse, optional `--delete-upload-after`, and scoped `skywrite storage purge`. A live Cloudflare R2 pass on 2026-10-30 verified upload reuse, R2-backed upscaling, cleanup recovery, scoped purge, and cross-machine output transfer. Amazon S3 itself and other compatible providers were not tested. See [storage setup and cleanup](docs/storage.md).

### Generated narration and music

Discover voices with `skywrite models list --task speech-generation` and music with `skywrite models list --task music-generation`. Generate narration with `skywrite generate speech --file narration.txt --model hexgrad/kokoro-82m --voice af_heart --output narration.mp3`; create a bed with `skywrite generate music --model google/lyria-3-clip-preview --prompt 'Original gentle electronic music' --instrumental --output bed.mp3`. Audio uses the same durable no-duplicate job system and is fully decoded before completion. Put generated speech on a room-tone bed with `skywrite audio roomtone narration.mp3 --bed room.wav -o narration-room.wav` (speech at -18 LUFS, bed at -58 dBFS, same duration; see [audio finishing](docs/audio-finishing.md)). Duck a music bed under narration with `skywrite audio duck bed.mp3 --sidechain narration.mp3 -o bed-ducked.wav` (the music dips while the voice speaks, with the same samples on every run; a mono bed becomes stereo at -3 dB per channel). With the user's consent, record the bed with `skywrite audio record-bed --seconds 30 -o room.wav --confirm` (devices: `skywrite audio inputs`); it is measured, warns about hum or speech, and is never uploaded. Music token prices of zero are not a free-song offer.

Generate a whole asset graph with `skywrite project init story.json`, then `project validate`, `project run`, `project status`, and `project resume`. [Generation projects](docs/projects.md) freeze models, bound concurrency, preserve inputs and outputs, and recover existing job receipts without resubmitting uncertainty. `project schema` emits the complete JSON contract; [the example](examples/generation-project.json) connects a character image to its video first frame.

Read [audio generation and recovery](docs/audio-generation.md) and `skywrite skills read technical-explainer` for narration, real word timing, deterministic diagrams, animation, and mixing music into an edit. MIDI/text-score rendering is deferred. Transfer finished assets between machines with [shared outputs](docs/outputs.md).

## Development

```sh
cargo fmt --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --locked
cargo deny check   # licenses, bans, sources and RustSec advisories; see deny.toml
```

CI runs these checks on Linux and macOS, plus a compile check with the minimum supported Rust version (1.91).

While iterating, `scripts/verify-fast` is a quicker local check: formatting, Clippy and every test except the slow media tests listed in `scripts/verify-fast.skip`. CI does not run it, and it does not replace `cargo test --locked` before a change lands.

Integration tests require installed FFmpeg/ffprobe and `python3` (local loopback test servers), and exercise actual decoding, rendering, and known timing transformations. Paid network tests are explicit/manual and use a capped OpenRouter key. Dated live checks cover transcription/understanding, image generation, H3/H3 Max video, video upscaling, narration, and Lyria Clip music; R2 checks use a dedicated, explicitly configured test bucket. Do not confuse local/cached protocol tests with a successful provider call.

The public AMI corpus (CC BY 4.0) is suitable for multi-microphone synchronization tests; controlled copies with known trims/rates provide ground truth. `https://groups.inf.ed.ac.uk/ami/download/` lists downloads and attribution. Synthetic fixtures are generated locally for deterministic regression checks. See [measured validation and limits](docs/validation.md). These checks are not production or all-platform certification.

## Documentation

- [Configuration](docs/configuration.md) and [workspace](docs/workspace.md)
- [Edit format](docs/edit-format.md), [validation](docs/validation.md) and [verification](docs/verification.md)
- [Descriptions](docs/describe.md), [reviewing an edit](docs/review.md) and [captions](docs/captions.md)
- [Generation and jobs](docs/generation.md), [generation projects](docs/projects.md), [audio generation](docs/audio-generation.md) and [audio finishing](docs/audio-finishing.md)
- [Shared cache, model discovery and task defaults](docs/cache-models.md) and [model evaluation](docs/model-evaluation.md)
- [Fonts](docs/fonts.md), [storage](docs/storage.md) and [shared outputs](docs/outputs.md)
- Agent skill: [skills/skywrite/SKILL.md](skills/skywrite/SKILL.md); examples: [edit.json](examples/edit.json) and [generation-project.json](examples/generation-project.json)

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for the checks to run and how pull requests are reviewed, and open an issue first for larger changes. Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md). While testing, record frustrations, bugs and missing features with `skywrite nit 'description'`.

## Security

Report vulnerabilities privately through [GitHub private vulnerability reporting](https://github.com/FlyCockpit/skywrite/security/advisories/new) or by email to security@flycockpit.app, not in public issues. See [SECURITY.md](SECURITY.md) for scope and supported versions.

Skywrite decodes untrusted media with your system FFmpeg, so run the latest point release of a maintained FFmpeg branch (FFmpeg lists fixes on its [security page](https://ffmpeg.org/security.html)). Every FFmpeg/ffprobe file input goes through one shared input builder: it resolves the local path to its canonical absolute path and attaches `-protocol_whitelist file,pipe` and a demuxer whitelist before opening the input. Playlist, manifest and other formats that reference further files (such as HLS, DASH, IMF and ffconcat) are rejected before their headers can open another local file or contact the network. The same policy covers lower-level decoding and exported FFmpeg scripts. Explicit capture devices and internally generated synthetic inputs use separate input types. See [input security checks](docs/validation.md#ffmpeg-input-security).

Edit and imported XML files are trusted input, like scripts: they decide which local files are rendered and copied. Exports list every source outside the edit's directory as `external_sources`, and symlinked or special-file sources are refused (see [Source paths and trust](docs/edit-format.md#source-paths-and-trust)).

## License

Copyright (c) 2026 FlyCockpit LLC. Licensed under the [MIT License](LICENSE).

The embedded Geist font is distributed under the [SIL Open Font License 1.1](assets/fonts/OFL.txt). Release archives include the third-party license notices of the compiled Rust dependencies.
