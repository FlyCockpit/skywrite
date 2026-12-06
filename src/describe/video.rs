//! Short-clip video description (`skywrite describe video`).
use super::{
    Asker, CachedDescription, FOCUS_DIR, FocusRun, Need, Spend, Subject, VIDEO_DIR,
    VIDEO_PROMPT_VERSION, VideoArgs, annotate, cast_sha256, finish, focus, focus_cache_key,
    focus_cast_context, focus_report, load_cast, need, read_cached, read_focus, routing, serve,
    structured_outputs, video_cache_key, video_prompt, with_created, write_cached,
};
use crate::{media, openrouter};
use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use std::{sync::atomic::Ordering, time::Duration};

const MAX_VIDEO_SECONDS: f64 = 600.0;
const MAX_VIDEO_BYTES: u64 = 17 * 1024 * 1024;

pub(super) fn video(args: &VideoArgs) -> Result<Value> {
    video_with_api(args, |provider| openrouter::Client::new(provider, None))
}

fn video_with_api(
    args: &VideoArgs,
    api: impl FnOnce(&crate::providers::Provider) -> Result<openrouter::Client>,
) -> Result<Value> {
    ensure!(
        args.duration.is_finite() && args.duration > 0.0 && args.duration <= MAX_VIDEO_SECONDS,
        "--duration must be in (0, {MAX_VIDEO_SECONDS}] seconds"
    );
    ensure!(
        (240..=1080).contains(&args.height),
        "--height must be 240..1080"
    );
    let info = media::probe_for_timing(&args.source)?;
    ensure!(info.has_video(), "source has no video stream");
    media::validate_range(&info, args.start, args.duration)?;
    if let Some(output) = &args.output {
        let mut inputs = vec![info.path.clone()];
        inputs.extend(args.cast.iter().cloned());
        inputs.extend(args.focus.inputs());
        crate::io::protect_inputs(output, &inputs)?;
        ensure!(
            args.overwrite || !output.exists(),
            "output already exists; pass --overwrite"
        );
    }
    let cast = args.cast.as_deref().map(load_cast).transpose()?;
    let focus = args.focus.load()?;
    let target = crate::models::resolve_target("video-description", args.model.as_deref())?;
    let model = target.reference();
    let root = crate::cache::cache_root(args.cache_dir.as_deref())?;
    let source_sha256 = crate::cache::media_sha256(&info.path, args.cache_dir.as_deref())?;
    // Never upscale: the clip is encoded at --height or the displayed height,
    // whichever is smaller, rounded down to an even number for H.264 4:2:0.
    // The encoded height is part of the cache key and the reported encoding;
    // `upright` marks clips sized by their displayed shape, so descriptions of
    // rotated footage encoded from its stored shape are not reused.
    let video_height = info
        .video()
        .and_then(|v| v.display_size())
        .map_or(args.height, |(_, h)| h);
    let height = (args.height.min(video_height) & !1).max(2);
    let encode = format!("h264-crf28-upright-h{height}-noaudio");
    let key = video_cache_key(
        &source_sha256,
        args.start,
        args.duration,
        &encode,
        &target,
        cast.as_ref(),
    )?;
    let cache = root.join(VIDEO_DIR).join(format!("{key}.json"));
    let meta = json!({"kind":"video","source_sha256":source_sha256,"start":args.start,"duration":args.duration,
        "encoding":encode,"provider":target.provider.name,"model":model,"prompt_version":VIDEO_PROMPT_VERSION,
        "cast_sha256":cast_sha256(cast.as_ref())?});
    let focus_cache = focus.as_ref().map(|focus| {
        root.join(FOCUS_DIR)
            .join(format!("{}.json", focus_cache_key(&key, focus)))
    });
    let focus_meta = focus.as_ref().map(|focus| {
        let mut meta = meta.clone();
        meta["kind"] = json!("focus");
        meta["of"] = json!("video");
        meta["focus_prompt_version"] = json!(focus::FOCUS_PROMPT_VERSION);
        meta["focus_sha256"] = json!(focus.sha256);
        meta["instructions_sha256"] = json!(focus.instructions_sha256);
        meta["schema_sha256"] = json!(focus.schema_sha256);
        meta["focus_preview"] = json!(focus::preview(&focus.text));
        meta
    });
    let shift = |mut description: Value| {
        // Model times are clip-relative; add source times alongside them.
        for list in ["shots", "events"] {
            if let Some(items) = description[list].as_array_mut() {
                for item in items {
                    for field in ["start", "end", "time"] {
                        if let Some(t) = item[field].as_f64() {
                            item[format!("source_{field}")] = json!(args.start + t);
                        }
                    }
                }
            }
        }
        description
    };
    let general = read_cached(&cache).map(|entry| annotate(&cache, entry, &meta).description);
    let cached_focus = match (&focus_cache, &focus, &focus_meta) {
        (Some(path), Some(focus), Some(meta)) => read_focus(path, focus, meta),
        _ => None,
    };
    let need = need(general.is_some(), focus.is_some(), cached_focus.is_some());
    let structured = if need != Need::Nothing && !args.dry_run {
        structured_outputs(focus.as_ref(), &target, args.cache_dir.as_deref())?
    } else {
        None
    };
    let (data_policy, routing_note) = routing(&target)?;
    let mut value = json!({"source":info.path,"source_sha256":source_sha256,"model":model,"provider":target.provider.name,"prompt_version":VIDEO_PROMPT_VERSION,
        "range":{"start":args.start,"duration":args.duration},"encoding":encode,"data_policy":data_policy,"routing_note":routing_note,
        "focus_request": focus_report(focus.as_ref(), structured, need != Need::Nothing && !args.dry_run, "estimated", None),
        "notes":["Times in the model output are approximate clip-relative seconds; source_* fields add the range start.","Descriptions are model observations of a reduced-resolution clip; confirm important moments with review sheet.",
            "A focus answer is cached apart from the description: a cached description is reused and only the focus is requested. Times in it are clip-relative (add focus.clip_start); coordinates are model estimates, normalized 0..1 from the top-left."]});
    let focus_value = |answer: Value, cached: bool| {
        let focus = focus.as_ref().expect("focus");
        json!({"instructions_sha256":focus.instructions_sha256,"schema_sha256":focus.schema_sha256,
            "source":"estimated","answer":answer,"cached":cached,"clip_start":args.start})
    };
    if args.dry_run {
        value["cached"] = json!(general.is_some());
        value["focus_cached"] = json!(focus.as_ref().map(|_| cached_focus.is_some()));
        value["would_request"] = json!(usize::from(need != Need::Nothing));
        value["requests"] = json!(0);
        value["note"] = json!(
            "Dry run: no request made. would_request is 1 when this exact command needs a request (a description, a focus answer, or both in one request); a corrective focus retry can add one more."
        );
        return finish(value, args.output.as_deref(), args.overwrite);
    }
    if need == Need::Nothing {
        value["description"] = shift(general.expect("cached"));
        value["cached"] = json!(true);
        value["cost_usd"] = json!(0.0);
        value["requests"] = json!(0);
        if let Some(answer) = cached_focus {
            value["focus"] = focus_value(answer, true);
        }
        return finish(value, args.output.as_deref(), args.overwrite);
    }
    let temp = tempfile::Builder::new()
        .prefix("skywrite-video-")
        .tempdir()?;
    let clip = temp.path().join("clip.mp4");
    let mut command = crate::process::args(&[
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-ss",
        &format!("{:.6}", args.start),
        "-t",
        &format!("{:.6}", args.duration),
    ]);
    crate::ffmpeg::Input::file(&info.path)?.append(&mut command);
    command.extend(crate::process::args(&[
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        &format!("scale=-2:{height}"),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "28",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]));
    command.push(clip.clone().into_os_string());
    crate::ffmpeg::run(&command, Duration::from_secs(600), 1024 * 1024)?;
    let size = std::fs::metadata(&clip)?.len();
    ensure!(
        size <= MAX_VIDEO_BYTES,
        "encoded clip is {size} bytes; inline requests are limited to {MAX_VIDEO_BYTES}. Shorten --duration or lower --height"
    );
    let prompt = video_prompt(cast.as_ref());
    let cast_context = focus_cast_context(cast.as_ref());
    let subject = Subject {
        kind: "clip",
        general_prompt: &prompt,
        context: &cast_context,
        focus_context: "",
        media: json!({"type":"video_url","video_url":{"url":format!("data:video/mp4;base64,{}",STANDARD.encode(std::fs::read(&clip)?))}}),
        max_tokens: 2500,
    };
    let api = api(&target.provider)?;
    let asker = Asker::new(Some(&api), &target.model);
    let run = focus.as_ref().map(|focus| FocusRun { focus, structured });
    let store = |description: &Value, usage: &Value| {
        write_cached(
            &cache,
            &CachedDescription {
                version: 1,
                model: model.clone(),
                description: description.clone(),
                usage: usage.clone(),
                meta: Some(with_created(&meta)),
                detected_faces: None,
            },
            None,
        )
    };
    let mut spend = Spend::default();
    // Known spend and requests without a reported cost, for every error below.
    let spent_text = |asker: &Asker| {
        let (spent, uncosted) = asker.spent();
        format!("completed requests cost ${spent} ({uncosted} more without a reported cost)")
    };
    let served = serve(&asker, need, &subject, run.as_ref(), &store, &mut spend)
        .with_context(|| format!("{}; nothing new was cached", spent_text(&asker)))?;
    let focus_result = match (&focus, cached_focus, served.focus) {
        (None, _, _) => None,
        (Some(_), Some(answer), _) => Some(focus_value(answer, true)),
        (Some(_), None, Some(mut result)) => {
            result["source"] = json!("estimated");
            if result.get("answer").is_some()
                && let (Some(path), Some(meta)) = (&focus_cache, &focus_meta)
                && let Err(error) = write_cached(
                    path,
                    &CachedDescription {
                        version: 1,
                        model: model.clone(),
                        description: result["answer"].clone(),
                        usage: json!({"cost_usd": spend.value()}),
                        meta: Some(with_created(meta)),
                        detected_faces: None,
                    },
                    focus.as_ref(),
                )
            {
                // The answer is valid and paid for (see cost fields); it was not cached.
                result["cache_error"] = json!(format!("{error:#}"));
            }
            result["clip_start"] = json!(args.start);
            Some(result)
        }
        (Some(_), None, None) => bail!("no focus answer was produced"),
    };
    let (description, cached) = match (general, served.description) {
        (Some(description), _) => (description, true),
        (None, Some(description)) => (description, false),
        (None, None) => bail!(
            "{}; {}; the description was not cached{}",
            served
                .description_error
                .as_deref()
                .unwrap_or("no description was produced"),
            spent_text(&asker),
            match focus_result.as_ref() {
                Some(f) if f.get("answer").is_some() => match f["cache_error"].as_str() {
                    None => ", the focus answer was".to_owned(),
                    Some(error) =>
                        format!("; the valid focus answer could not be cached either: {error}"),
                },
                _ => String::new(),
            }
        ),
    };
    value["description"] = shift(description);
    value["cached"] = json!(cached);
    if let Some(error) = &served.description_cache_error {
        // Valid and paid for; it was not written to the cache.
        value["cache_error"] = json!(error);
    }
    let (known, uncosted) = asker.spent();
    value["cost_usd"] = spend.value();
    // cost_usd is null when any request reported no cost; the known part stays visible.
    value["known_cost_usd"] = json!(known);
    value["uncosted_requests"] = json!(uncosted);
    value["requests"] = json!(asker.requests.load(Ordering::SeqCst));
    value["encoded_bytes"] = json!(size);
    if let Some(result) = focus_result {
        if let Some(error) = result.get("error") {
            bail!(
                "the focus answer failed: {error}. {}; {}, the focus answer was not",
                spent_text(&asker),
                match &served.description_cache_error {
                    None => "the description was cached".to_owned(),
                    Some(cache) => format!("the description could not be cached ({cache})"),
                }
            );
        }
        value["focus"] = result;
    }
    finish(value, args.output.as_deref(), args.overwrite)
}
