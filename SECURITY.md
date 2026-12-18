# Security Policy

## Reporting a vulnerability

Please report security vulnerabilities **privately** through GitHub private vulnerability reporting (<https://github.com/FlyCockpit/skywrite/security/advisories/new>) or by email to security@flycockpit.app.

Do not open public issues, discussions or pull requests for security problems. We aim to acknowledge reports within 72 hours.

In scope: the `skywrite` binary and release binaries built from this repository; handling of untrusted media, XML, `.prproj` files and HTML templates; OpenRouter API key handling; and S3/R2 credential handling. Leaks of credentials or private media, unsafe input processing and unexpected network access are especially important.

## Supported versions

Only the latest release receives fixes.

## Design stance

Skywrite processes local media using FFmpeg and ffprobe, and renders HTML templates with embedded Takumi. FFmpeg is a system dependency: keep FFmpeg and ffprobe at the latest point release of a maintained FFmpeg branch through your operating system or package manager (FFmpeg lists fixed versions at https://ffmpeg.org/security.html). FFmpeg decoders regularly receive security fixes, and they parse every untrusted input. Treat untrusted files and templates with care and use isolation appropriate to your environment.

Every FFmpeg and ffprobe file input — including probing, lower-level decoding, rendering and exported FFmpeg/Python render scripts — goes through one shared input builder (`src/ffmpeg.rs`) that resolves the path to its canonical regular local file, refuses paths containing `%` (preventing FFmpeg from expanding a literal filename into a numbered image sequence) and attaches `-protocol_whitelist file,pipe` and `-format_whitelist` before opening the input. The format whitelist is built from the installed FFmpeg's demuxers minus input devices and containers that follow references named inside the file: playlists and manifests (`hls`, `dash`, `imf`, `concat`, `webm_dash_manifest`), session descriptions and streams (`sdp`, `sap`, `rtp`, `rtsp`), scripts (`avisynth`, `vapoursynth`), disc structures (`dvdvideo`, `bluray`) and sidecar formats (`mlv`, `vobsub`). FFmpeg enforces that whitelist before the demuxer reads the header or opens any secondary file, and network protocols are blocked throughout by the protocol whitelist. Explicit capture devices and internally generated synthetic or sidecar inputs use separate typed inputs with narrow format whitelists rather than untrusted file paths. Exported FFmpeg/Python render scripts embed those protocol and format whitelist flags and re-verify at execution time that each recorded file input resolves to a regular local file without `%` in its path.

Edit JSON, Premiere XML and `.prproj` files are trusted input, like scripts: they choose which local files are read, rendered and copied, and absolute or `../` source paths are allowed. Their parsing is still hardened (size limits, no external entities), and media, LUT, caption and transcript files must be regular files: symlinks, directories, FIFOs, devices and sockets are refused. Project export opens sources without following symlinks and refuses a source whose path changed after validation; rendering passes the validated paths to FFmpeg, so someone who can rewrite your media directories while a render runs can still substitute files. Every render and export result lists sources outside the edit file's directory as `external_sources`; Hyperframes and Remotion projects copy those files into the deliverable, so check the list before sharing a project built from someone else's edit.

## Security controls

- Model calls require explicit OpenRouter credentials; do not include API keys, S3/R2 credentials or private media in public issues, logs or fixtures.
- Ordinary integration tests use synthetic fixtures and loopback servers. Their TLS certificates are generated per test run (`src/test_tls.rs`) as short-lived **TEST ONLY** credentials; none are checked in.
- Outbound HTTPS uses Rustls on aws-lc-rs with the platform certificate verifier. Every client lists hybrid post-quantum key exchange (X25519MLKEM768) first, with classical P-384, X25519 and P-256 as fallbacks, and sends its key share alongside a classical P-384 share in the first ClientHello to each server. This is the default order of rustls 0.23.49 and later on aws-lc-rs, which a direct `rustls` dependency in `Cargo.toml` requires for the whole process; no client overrides the TLS configuration, and `tests/tls_key_exchange.rs` checks the ClientHello the clients send. Hybrid key exchange protects a connection only when the server supports it too; plain `http://` providers are not encrypted at all.
- SHA-pinned GitHub Actions, and `cargo deny` checks of licenses, sources, bans and RustSec advisories in CI.
