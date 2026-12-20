//! The media prompt path's pure pieces (`MV1b` slice 6): the extraction, the
//! gates, the splice, the expansion and the fit - everything Python's
//! `Service._prepare` runs around the media encode that needs no pipe and no
//! IO. Basalt @ 0db0a4faa: `serve/frontend.py` 250-253 (`media_of`),
//! `serve/service.py` 1417-1437 (`_splice_videos`), 1446-1470 (the video
//! gates and the state check), 1506-1513 (`_check_images`), 1571-1578 (the
//! request budgets and the ENCV options), 1589-1607 (`_expand_images`),
//! 1609-1628 (`_fit`).
//!
//! The reads, the cache and the ENC pipe are the caller's (`sources`, `cache`,
//! slice 5's encoder); this module is the prompt text and ids between them.

use serde_json::Value;

use flowtilla_models::bpe::Bpe;
use flowtilla_models::pyfmt;

use crate::basalt::session::text_prompt::{overflow_error_text, room_error_text};
use crate::basalt::vision::cache::MediaResult;
use crate::basalt::vision::sources::{IMAGE, VIDEO};
use crate::basalt::vision::video::{Sampling, VideoOptions};
use crate::family::DialectSpec;
use crate::generate::{ChatMessage, ContentPart, Role};
use crate::outcome::EngineError;
use crate::shaping::CTX_SLACK;

/// The dialect's media values, as the media path reads them (basalt @
/// 0db0a4faa `serve/models/__init__.py` 28-31, `serve/models/qwen.py`
/// 16-17, `serve/models/deepseek41.py` 254-255): the image pad and the token
/// its pad run follows, the video pad and marker, the marker's replacement
/// text, and the dialect's own video token budget (`video.rs`'s resolution
/// chain's middle word).
#[derive(Debug, Clone, Copy)]
pub struct MediaDialect {
    /// `Dialect.image_pad`: the prompt token that stands for one row of an
    /// image's embeddings.
    pub image_pad: &'static str,
    /// `Dialect.image_start`: the token an image's pad run follows ("" : every
    /// pad is an image row).
    pub image_start: &'static str,
    /// `Dialect.video_pad`: the prompt token for one row of a video group (""
    /// : the model reads no video).
    pub video_pad: &'static str,
    /// `Dialect.video_marker`: what the template writes for a video, replaced
    /// by [`video_text`](Self::video_text) (`""` : no marker to replace).
    pub video_marker: &'static str,
    /// `Dialect.video_text`: the prompt text for a video in place of the
    /// marker. The `DeepSeek41` family reads no video (its `video_pad` is ""),
    /// so its word is never called; it answers the empty text.
    pub video_text: fn(&[f64], usize) -> String,
    /// The dialect's `video_max_tokens` (0 where the dialect names none).
    pub video_max_tokens: i64,
    /// The dialect's `image_ids` wrap (basalt @ v0.10.0
    /// `serve/models/__init__.py` 87-89 - the base's `image_ids` is `[pad] *
    /// rows`, so `None` here): the start and end token texts an image's pad run
    /// is wrapped in instead of the bare run (`serve/models/museglimmer.py`
    /// 186-190 `image_ids`: `[start] + [pad] * rows + [end]`, the ids looked
    /// up as specials). `None` for the Qwen family, `DeepSeek41` and `Gemma4`
    /// (none overrides `image_ids`).
    pub image_wrap: Option<(&'static str, &'static str)>,
}

impl MediaDialect {
    /// Build the value from Python's dialect attributes, as a [`DialectSpec`].
    #[must_use]
    pub fn of(
        spec: &DialectSpec,
        video_text: fn(&[f64], usize) -> String,
        image_wrap: Option<(&'static str, &'static str)>,
    ) -> Self {
        Self {
            image_pad: spec.image_pad,
            image_start: spec.image_start,
            video_pad: spec.video_pad,
            video_marker: spec.video_marker,
            video_text,
            video_max_tokens: spec.video_max_tokens,
            image_wrap,
        }
    }
}

/// The Qwen dialect's media values (basalt @ 0db0a4faa `serve/models/qwen.py`
/// 16-17, 33-36 over `serve/models/__init__.py` 28-32): the Qwen3.8 family.
pub const QWEN: MediaDialect = MediaDialect {
    image_pad: flowtilla_models::qwen_dialect::IMAGE_PAD,
    image_start: flowtilla_models::qwen_dialect::IMAGE_START,
    video_pad: flowtilla_models::qwen_dialect::VIDEO_PAD,
    video_marker: flowtilla_models::qwen_dialect::VIDEO_MARKER,
    video_text: flowtilla_models::qwen_dialect::video_text,
    video_max_tokens: 0,
    image_wrap: None,
};

/// The Qwen4 dialect's media values (basalt @ 0db0a4faa `serve/models/qwen4.py`
/// 117, 122-124): the Qwen3.8 values with the video processor's own budget and
/// the marker's pad-only replacement.
pub const QWEN4: MediaDialect = MediaDialect {
    video_text: flowtilla_models::qwen4_dialect::video_text,
    video_max_tokens: flowtilla_models::qwen4_dialect::VIDEO_MAX_TOKENS,
    ..QWEN
};

/// The `DeepSeek41` family reads no video (`serve/models/deepseek41.py`
/// 237-255: `video_pad` inherits the base "" ), and its image pad is the
/// encoder's placeholder with every pad an image row (`image_start` "").
pub const DEEPSEEK41: MediaDialect = MediaDialect {
    image_pad: flowtilla_models::deepseek41_encoding::IMAGE_PLACEHOLDER,
    image_start: "",
    video_pad: "",
    video_marker: "",
    video_text: no_video_text,
    video_max_tokens: 0,
    image_wrap: None,
};

/// The Muse Glimmer dialect's media values (basalt @ v0.10.0
/// `serve/models/museglimmer.py` 237-248: `image_pad` `IMAGE_PAD`, `image_start`
/// "" - every pad is an image row, `video_pad`/`video_marker` `VIDEO_PAD`,
/// `video_text` the dialect's own groups' text, no video budget of its own)
/// with the `image_ids` wrap (`museglimmer.py` 186-190, 277-278): an image's
/// pad run is `<|image_start|>`, the rows and `<|image_end|>` - the template's
/// marker carries no start token, so the wrap says which run is an image.
pub const MUSEGLIMMER: MediaDialect = MediaDialect {
    image_pad: flowtilla_models::museglimmer_dialect::IMAGE_PAD,
    image_start: "",
    video_pad: flowtilla_models::museglimmer_dialect::VIDEO_PAD,
    video_marker: flowtilla_models::museglimmer_dialect::VIDEO_MARKER,
    video_text: flowtilla_models::museglimmer_dialect::video_text,
    video_max_tokens: 0,
    image_wrap: Some((
        flowtilla_models::museglimmer_dialect::IMAGE_START,
        flowtilla_models::museglimmer_dialect::IMAGE_END,
    )),
};

/// The `Gemma4` family reads no video (`serve/models/gemma4.py` 388-395:
/// `video_pad` inherits the base "" ); its image pad is `<|image|>` and the
/// token its pad run follows is `<|image>` - the renderer expands the
/// template's `<|image|>` to the `<|image><|image|><image|>` block the
/// expansion reads (serve/models/gemma4.py 362-364, 393-394).
pub const GEMMA4: MediaDialect = MediaDialect {
    image_pad: flowtilla_models::gemma4_dialect::IMAGE_PAD,
    image_start: flowtilla_models::gemma4_dialect::IMAGE,
    video_pad: "",
    video_marker: "",
    video_text: no_video_text,
    video_max_tokens: 0,
    image_wrap: None,
};

/// The `DeepSeek41` family's `video_text`: unreachable - a video part is refused
/// before the splice (`check_videos`, "this model reads no video").
fn no_video_text(_times: &[f64], _rows: usize) -> String {
    String::new()
}

/// One media item of the conversation in prompt order, with the role of its
/// message (basalt @ 0db0a4faa `serve/frontend.py` 250-253 `media_of`).
#[derive(Debug, Clone, PartialEq)]
pub struct MediaItem {
    /// The part: an image or a video with its source and the sampling it asks
    /// for.
    pub kind: MediaKind,
    /// The role of the message that carries it.
    pub role: Role,
}

/// The media part's kind (basalt @ 0db0a4faa `serve/frontend.py` 228-241: the
/// image item carries the source; the video item the source and each of the
/// `VIDEO_OPTIONS` the client set).
#[derive(Debug, Clone, PartialEq)]
pub enum MediaKind {
    /// An image part: its source as the route wrote it.
    Image {
        /// The source: a data: URL, an http(s) URL or a local path.
        source: String,
    },
    /// A video part: its source and the sampling it asks for, as the client
    /// sent them (raw - the gates check the shapes, [`video_options`] builds
    /// the encoder's options from what passes).
    Video {
        /// The source.
        source: String,
        /// The part's `fps`, when it names one.
        fps: Option<Value>,
        /// The part's `max_frames`, when it names one.
        max_frames: Option<Value>,
    },
}

impl MediaItem {
    /// The item's source.
    #[must_use]
    pub fn source(&self) -> &str {
        match &self.kind {
            MediaKind::Image { source } | MediaKind::Video { source, .. } => source,
        }
    }
}

/// `media_of` (basalt @ 0db0a4faa `serve/frontend.py` 250-253): the image and
/// video items of the conversation in prompt order, each with the role of its
/// message.
#[must_use]
pub fn media_of(messages: &[ChatMessage]) -> Vec<MediaItem> {
    let mut out = Vec::new();
    for message in messages {
        for part in &message.content {
            let kind = match part {
                ContentPart::Image { url } => MediaKind::Image { source: url.clone() },
                ContentPart::Video { url, fps, max_frames } => MediaKind::Video {
                    source: url.clone(),
                    fps: fps.clone().filter(|v| !v.is_null()),
                    max_frames: max_frames.clone().filter(|v| !v.is_null()),
                },
                // A document is the render's text (`expand_documents`), never
                // a media item: Python's `_parts_of` expands it before
                // `media_of` reads the message list (serve/frontend.py 223-224).
                ContentPart::Text(_) | ContentPart::Document { .. } => continue,
            };
            out.push(MediaItem {
                kind,
                role: message.role,
            });
        }
    }
    out
}

/// A refusal the request earns before anything is read: the 400
/// `invalid_request_error` Python's `_refuse_images` raises its `ValueError`
/// as (basalt @ 0db0a4faa `serve/service.py` 2725-2728).
fn refuse(why: &str) -> EngineError {
    EngineError::Failed {
        status: Some(400),
        kind: "invalid_request_error".to_string(),
        message: why.to_string(),
    }
}

/// `_check_images` (basalt @ 0db0a4faa `serve/service.py` 1506-1513): refuse,
/// before anything is read, a request whose images cannot reach the prompt.
/// `vision_on` is the engine's `--vision` (Python's `self.vision is None`).
/// Python runs it only `if images` (service.py 1519-1520) - the caller guards
/// the empty list, so an image-free request never meets this gate's words.
///
/// # Errors
/// [`refuse`] with the Python's text.
pub fn check_images(vision_on: bool, messages: &[ChatMessage], images: &[&MediaItem]) -> Result<(), EngineError> {
    if !vision_on {
        return Err(refuse(
            "this server was started without image input (--vision), so it cannot read images",
        ));
    }
    let system_image = messages.iter().any(|message| {
        message.role == Role::System
            && message
                .content
                .iter()
                .any(|part| matches!(part, ContentPart::Image { .. }))
    });
    if system_image {
        return Err(refuse("a system prompt cannot hold an image"));
    }
    if !images.iter().all(|item| !item.source().is_empty()) {
        return Err(refuse(IMAGE.usage));
    }
    Ok(())
}

/// `_check_videos` (basalt @ 0db0a4faa `serve/service.py` 1446-1464): refuse,
/// before anything is read, a request whose videos cannot reach the prompt;
/// the sampling a part asks for must be in range. `dialect` is the model's
/// media values (Python's `self.dialect.video_pad`). Python runs it only
/// `if videos` (service.py 1521-1522) - the caller guards the empty list, so
/// an image-only request never meets this gate's "reads no video" (the
/// `DeepSeek41` family reads no video at all and still reads images).
///
/// # Errors
/// [`refuse`] with the Python's text, the value as Python's `repr` shows it.
pub fn check_videos(vision_on: bool, dialect: &MediaDialect, videos: &[&MediaItem]) -> Result<(), EngineError> {
    if !vision_on {
        return Err(refuse(
            "this server was started without image input (--vision), so it cannot read videos",
        ));
    }
    if dialect.video_pad.is_empty() {
        return Err(refuse("this model reads no video"));
    }
    for item in videos {
        if item.role == Role::System {
            return Err(refuse("a system prompt cannot hold a video"));
        }
        if item.role == Role::Tool {
            return Err(refuse("a tool result cannot hold a video"));
        }
        if item.source().is_empty() {
            return Err(refuse(VIDEO.usage));
        }
        let MediaKind::Video { fps, max_frames, .. } = &item.kind else {
            continue;
        };
        if let Some(fps) = fps {
            let in_range = match fps {
                Value::Number(n) => n.as_f64().is_some_and(|value| value > 0.0 && value <= 60.0),
                Value::Null | Value::Bool(_) | Value::String(_) | Value::Array(_) | Value::Object(_) => false,
            };
            if !in_range {
                return Err(refuse(&format!(
                    "a video's fps must be a number above 0 and at most 60, not {}",
                    py_repr(fps)
                )));
            }
        }
        if let Some(frames) = max_frames {
            let in_range = matches!(frames, Value::Number(n) if n.as_i64().is_some_and(|v| (4..=768).contains(&v)));
            if !in_range {
                return Err(refuse(&format!(
                    "a video's max_frames must be a whole number from 4 to 768, not {}",
                    py_repr(frames)
                )));
            }
        }
    }
    Ok(())
}

/// `_video_state_check` (basalt @ 0db0a4faa `serve/service.py` 1466-1470):
/// refuse the video when the encoder process reads none (no `FFmpeg` found); the
/// reason is its own. `state` is the engine's live `VIDEO ` line (Python's
/// `vision.video_state()`).
///
/// The reason is Python's `state[4:].strip()` - a CHARACTER slice, safe over any
/// text: a state shorter than four characters reads the empty reason, and a
/// multi-byte character straddling the fourth byte is sliced by characters, never
/// by bytes (`state[4..]` on bytes would panic on both).
///
/// # Errors
/// [`refuse`] with the Python's text.
pub fn check_video_state(state: Option<&str>) -> Result<(), EngineError> {
    let state = state.unwrap_or("off its encoder has not said whether it reads video");
    if !state.starts_with("on") {
        let why: String = state.chars().skip(4).collect();
        return Err(refuse(&format!("this server cannot read video: {}", why.trim())));
    }
    Ok(())
}

/// The spliced prompt and its moved spans (the return of [`splice_videos`]).
pub type Spliced = (String, Vec<(usize, usize)>, Vec<usize>);

/// `_splice_videos` (basalt @ 0db0a4faa `serve/service.py` 1417-1437): each of
/// the template's video markers replaced by its video's text, in order; the
/// plain spans and cuts after each move with it. A marker inside message text
/// is plain text, not a video's (the render marked it). The offsets are UTF-8
/// byte offsets, as [`RenderedText`](crate::basalt::render::RenderedText)
/// carries them.
///
/// # Errors
/// [`refuse`] with "the prompt and its videos do not match" when the marker
/// count and the video count disagree.
pub fn splice_videos(
    prompt: &str,
    plain: &[(usize, usize)],
    cuts: &[usize],
    videos: &[String],
    marker: &str,
) -> Result<Spliced, EngineError> {
    let mut found: Vec<usize> = Vec::new();
    let mut at = 0;
    while let Some(offset) = prompt[at..].find(marker).map(|j| j + at) {
        // A marker inside a plain span is message text, not a video's.
        if !plain.iter().any(|&(a, b)| a < offset + marker.len() && offset < b) {
            found.push(offset);
        }
        at = offset + 1;
    }
    if found.len() != videos.len() {
        return Err(refuse("the prompt and its videos do not match"));
    }
    let mut out = String::new();
    let mut at = 0;
    let marker_len = i64::try_from(marker.len()).unwrap_or(i64::MAX);
    let mut growth: Vec<(usize, i64)> = Vec::new();
    for (j, text) in found.iter().zip(videos) {
        out.push_str(&prompt[at..*j]);
        out.push_str(text);
        let text_len = i64::try_from(text.len()).unwrap_or(i64::MAX);
        growth.push((*j, text_len - marker_len));
        at = j + marker.len();
    }
    out.push_str(&prompt[at..]);
    // Python's `moved` (service.py 1435-1436): the growth strictly BEFORE the
    // offset. A negative result is not a shape the Python's tokenizer answers
    // either (a cut before the text's start); this port saturates at 0.
    let moved = |a: usize| -> usize {
        let shift: i64 = growth.iter().filter(|&&(j, _)| j < a).map(|&(_, d)| d).sum();
        let shifted = i64::try_from(a).unwrap_or(i64::MAX).saturating_add(shift);
        usize::try_from(shifted).unwrap_or(0)
    };
    let plain: Vec<(usize, usize)> = plain.iter().map(|&(a, b)| (moved(a), b + moved(a) - a)).collect();
    let cuts: Vec<usize> = cuts.iter().map(|&c| moved(c)).collect();
    Ok((out, plain, cuts))
}

/// `_expand_images` (basalt @ 0db0a4faa `serve/service.py` 1589-1607; v0.10.0
/// `serve/service_prompt.py` 312-330): each image's pad expanded to one per
/// image token; a pad not after the image's
/// start token is message text (it tokenizes as the literal its text spells).
/// A dialect that wraps its runs (`image_wrap`; `image_ids`, basalt @ v0.10.0
/// `serve/models/__init__.py` 87-89 and `serve/models/museglimmer.py`
/// 186-190) grows each run to its wrap's start, the rows and the wrap's end.
/// `counts` is each image's token count in prompt order. Video pads are not
/// expanded here - they arrive pre-expanded in the spliced `video_text`.
///
/// # Errors
/// [`EngineError::Failed`] 500 for a tokenizer refusal (Python's tokenizer
/// error), [`refuse`] with "the prompt and its images do not match" when the
/// pad count and the image count disagree - more markers than images, or
/// markers left over.
pub fn expand_images(
    ids: &[u32],
    counts: &[usize],
    tok: &Bpe,
    dialect: &MediaDialect,
) -> Result<Vec<u32>, EngineError> {
    // The pad's special id, the start token's id (None when the dialect names
    // no start: every pad is an image row) and the pad's literal tokens.
    let pad_ids = tok
        .encode(dialect.image_pad, true, &[], &[])
        .map_err(|error| tokenizer_error(&error))?;
    let pad = first_id(&pad_ids, dialect.image_pad)?;
    let start = if dialect.image_start.is_empty() {
        None
    } else {
        let start_ids = tok
            .encode(dialect.image_start, true, &[], &[])
            .map_err(|error| tokenizer_error(&error))?;
        Some(first_id(&start_ids, dialect.image_start)?)
    };
    let literal = tok
        .encode(dialect.image_pad, false, &[], &[])
        .map_err(|error| tokenizer_error(&error))?;
    // The dialect's `image_ids` wrap, its two texts as special ids (None: the
    // base's bare `[pad] * rows`).
    let wrap = match dialect.image_wrap {
        None => None,
        Some((wrap_start, wrap_end)) => {
            let start_ids = tok
                .encode(wrap_start, true, &[], &[])
                .map_err(|error| tokenizer_error(&error))?;
            let end_ids = tok
                .encode(wrap_end, true, &[], &[])
                .map_err(|error| tokenizer_error(&error))?;
            Some((first_id(&start_ids, wrap_start)?, first_id(&end_ids, wrap_end)?))
        }
    };
    let mut out: Vec<u32> = Vec::with_capacity(ids.len());
    let mut k = 0;
    for (j, t) in ids.iter().enumerate() {
        if *t == pad && (start.is_none() || (j > 0 && ids[j - 1] == start.unwrap_or(u32::MAX))) {
            if k == counts.len() {
                // More markers than images.
                return Err(refuse("the prompt and its images do not match"));
            }
            if let Some((wrap_start, wrap_end)) = wrap {
                // `image_ids` (museglimmer.py 186-190): the wrap's start, the
                // rows and the wrap's end.
                out.push(wrap_start);
                for _ in 0..counts[k] {
                    out.push(pad);
                }
                out.push(wrap_end);
            } else {
                // The base's `image_ids` (`__init__.py` 87-89): the bare run.
                for _ in 0..counts[k] {
                    out.push(pad);
                }
            }
            k += 1;
        } else if *t == pad {
            // A pad the template did not write for an image: message text.
            out.extend_from_slice(&literal);
        } else {
            out.push(*t);
        }
    }
    if k != counts.len() {
        return Err(refuse("the prompt and its images do not match"));
    }
    Ok(out)
}

/// A tokenizer refusal is the 500 `server_error` the render's encode answers
/// (basalt @ 0db0a4faa `serve/service.py`: the tokenizer's own error, not the
/// request's fault).
fn tokenizer_error(error: &flowtilla_models::bpe::BpeError) -> EngineError {
    EngineError::Failed {
        status: Some(500),
        kind: "server_error".to_string(),
        message: error.to_string(),
    }
}

/// One special token's single id: the tokenizer answering its text with
/// anything else is the engine's own failure, the 500 the encode answers.
fn first_id(ids: &[u32], text: &str) -> Result<u32, EngineError> {
    ids.first().copied().ok_or_else(|| EngineError::Failed {
        status: Some(500),
        kind: "server_error".to_string(),
        message: format!("the tokenizer encoded {text:?} to no id"),
    })
}

/// `_fit` (basalt @ 0db0a4faa `serve/service.py` 1609-1628): the answer cap
/// settled against the context, the media path's own fit - the ids exist only
/// here, so the route's unset-cap resolution does not run for them and the
/// backend settles the cap once (no double clamp). `max_new` 0 is Python's
/// unset (or non-positive); `ctx` is the engine's context and `known_ctx` the
/// last context a READY ever named - Python's failed-restart fallback (P436:
/// `known_ctx` survives the reset, and only a context still unknown at the end
/// of the chain raises the starting 503).
///
/// # Errors
/// [`room_error_text`] / [`overflow_error_text`] as the 400
/// `invalid_request_error` (Python's `ValueError`s), the engine's starting 503
/// when the context is not known.
pub fn fit(ids_len: usize, max_new: u32, ctx: i64, known_ctx: i64, fit_max_tokens: bool) -> Result<u32, EngineError> {
    // service.py 1611-1617: the context the engine has not named falls back to
    // the last known one; only a context still unknown raises the starting 503.
    let ctx = if ctx > 0 { ctx } else { known_ctx };
    if ctx <= 0 {
        return Err(EngineError::Failed {
            status: Some(503),
            kind: "server_error".to_string(),
            message: "the engine is starting (a minute or two); try again shortly".to_string(),
        });
    }
    let n = i64::try_from(ids_len).unwrap_or(i64::MAX);
    let room = ctx - CTX_SLACK - n;
    let unset = max_new == 0;
    let asked = i64::from(max_new);
    let settled = if unset || (fit_max_tokens && room < 1) {
        if room < 1 {
            return Err(refuse_text(&room_error_text(n, ctx)));
        }
        room
    } else if asked > room {
        if !fit_max_tokens {
            return Err(refuse_text(&overflow_error_text(n, asked, ctx)));
        }
        // fit_max_tokens: shorten rather than 400.
        room.max(1)
    } else {
        asked
    };
    u32::try_from(settled).map_err(|_| refuse_text(&room_error_text(n, ctx)))
}

/// The 400 `invalid_request_error` of the fit's two refusals.
fn refuse_text(why: &str) -> EngineError {
    refuse(why)
}

/// The request's ENCV options for one video (basalt @ 0db0a4faa
/// `serve/service.py` 1577-1578): the resolved budget plus each of the part's
/// own `fps`/`max_frames` it names. `server` is the request's
/// `--video-max-tokens` option, `dialect` the dialect's own budget; the
/// resolution chain is `video.rs::video_max_tokens`.
#[must_use]
pub fn video_options(item: &MediaItem, server: Option<i64>, dialect: &MediaDialect) -> VideoOptions {
    let MediaKind::Video { fps, max_frames, .. } = &item.kind else {
        return VideoOptions {
            max_tokens: resolved_max_tokens(server, dialect),
            fps: None,
            max_frames: None,
        };
    };
    VideoOptions {
        max_tokens: resolved_max_tokens(server, dialect),
        fps: fps.as_ref().and_then(sampling_of),
        max_frames: max_frames.as_ref().and_then(Value::as_i64),
    }
}

/// The budget resolution (`serve/server.py` 503): the server option first,
/// then the dialect's own, then the module default - `video.rs`'s chain, with
/// the request's option carried as `GenRequest::video_max_tokens`.
#[must_use]
pub fn resolved_max_tokens(server: Option<i64>, dialect: &MediaDialect) -> i64 {
    crate::basalt::vision::video::video_max_tokens(
        server.filter(|value| *value != 0),
        (dialect.video_max_tokens != 0).then_some(dialect.video_max_tokens),
    )
}

/// The client's raw `fps` as the encoder's sampling: a whole number an `Int`,
/// a float a `Float` (the gates have already refused the shapes that are
/// neither).
pub(crate) fn sampling_of(value: &Value) -> Option<Sampling> {
    match value {
        Value::Number(n) => n
            .as_i64()
            .map(Sampling::Int)
            .or_else(|| n.as_f64().map(Sampling::Float)),
        Value::Null | Value::Bool(_) | Value::String(_) | Value::Array(_) | Value::Object(_) => None,
    }
}

/// Python's `repr()` of a JSON value, for the gate refusals' `not {fps!r}`
/// (`serve/service.py` 1462, 1464).
fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(n) => match n.as_i64() {
            Some(int) => int.to_string(),
            None => pyfmt::repr(n.as_f64().unwrap_or(0.0)),
        },
        Value::String(text) => pyfmt::py_repr_str(text),
        Value::Array(_) | Value::Object(_) => value.to_string(),
    }
}

/// The per-item results as the splice's videos, in prompt order (basalt @
/// 0db0a4faa `serve/service.py` 1529: `[self.dialect.video_text(r.times, r.rows)
/// for r in results if not isinstance(r, int)]`), and the expansion's image
/// counts (1534: `[r for r in results if isinstance(r, int)]`).
#[must_use]
pub fn split_results(dialect: &MediaDialect, results: &[MediaResult]) -> (Vec<String>, Vec<usize>) {
    let mut videos = Vec::new();
    let mut counts = Vec::new();
    for result in results {
        match result {
            MediaResult::Image(tokens) => counts.push(*tokens),
            MediaResult::Video(rows) => videos.push((dialect.video_text)(&rows.times, rows.rows)),
        }
    }
    (videos, counts)
}
