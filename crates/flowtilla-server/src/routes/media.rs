//! The image and video faults a request is refused for before its prompt is
//! rendered: Python's `_check_images` and `_check_videos` over the
//! [`GenRequest`] the route built, and the `_video_state_check` its encoder runs
//! when the conversation holds a video.
//!
//! basalt @ 0db0a4faa `serve/service.py` 1506-1513 (`Service._check_images`) and
//! 1446-1464 (`Service._check_videos`), called from `_prepare` 1515-1522 - the
//! images first, then the videos, each only when the conversation holds one at
//! all - and `serve/service.py` 1466-1470 (`_video_state_check`), run by
//! `_encode_media` 1543-1544 for a conversation holding a video, after the
//! checks. Every refusal goes through `_refuse_images` 2725-2728, which logs the
//! reason and raises `ValueError` with it as its whole message. The source
//! refusals are the usage of the two reader modules
//! (`serve/engine/image_source.py` 34 for images, 73 for videos), what a source
//! that reads as empty is answered with.
//!
//! WHY THE CHECKS RUN AT THE GENERATION'S START AND NOT BEFORE THE DISPATCH.
//! `_check_images` and `_check_videos` sit inside `svc.prepare`, which every
//! route reaches only after its request was validated, after `_take_turn` took
//! the turn - the router's own refusals (the busy 409, the RAM 503) and, for a
//! stream, the queue beat that may already have committed the SSE headers - and
//! after `svc.load()`: `serve/handler.py` 1106-1110 (`/v1/chat/completions`),
//! 1607-1611 (`/v1/messages`), 1294-1302 (`/v1/responses`). So a media fault
//! answers AFTER the grant and BEFORE the engine call, never before the request
//! was admitted, and its refusal travels exactly like any other start-time
//! engine refusal: before the headers when no beat committed them, and after
//! the beat as the route's after-beat error frame. `routes::turn`'s
//! `start_generation_inner` is the one place that sits at that point for both
//! answers, so it is what calls this.
//!
//! REPEATING THE RAW VALUE. `fps` and `max_frames` are carried exactly as the
//! client sent them (IR-13), and the two refusals repeat the raw value the way
//! Python's f-string writes its `repr` - through [`py_str_repr`] below, which
//! stands on `flowtilla_models::pyfmt`: a string through its `py_repr_str`, a
//! float through its `repr`, and `py_str_repr`'s list and dict joining - the
//! smallest helper over a `pyfmt` that spells no containers - as `py_str_repr`'s
//! doc states. `routes::turn`'s `py_str` shares the same helper. One raw form
//! cannot be repeated exactly: an INTEGER BEYOND `u64` is not an integer to
//! `serde_json` without its `arbitrary_precision` feature - it reads it as
//! `f64`, and the refusal answers the float's repr. The feature is deliberately
//! NOT enabled: it would change number parsing in every crate.
//!
//! FOLLOWUPS: the fact-gated faults - no vision, the model that reads no video,
//! the encoder that cannot read video - run only on facts the server holds.
//! `vision` is [`crate::facts::Facts::vision`]; since `MV1b` slice 1 `reads_video`
//! is the model's dialect `video_pad` non-empty and `video_encoder` the engine's
//! `VIDEO ` line state, both filled by the start-up wiring into
//! [`crate::facts::EngineFacts`] (`reads_video`/`video_state`) and read here per
//! request: a model or replica with no record still answers `None` and its check
//! skips, as the generic adapter's vision does.

use flowtilla_engine::generate::{ContentPart, GenRequest, Prompt, Role};
use serde_json::Value;

/// The reason `_video_state_check` gives when the engine has not said whether it
/// reads video (`serve/service.py` 1467: the state `or "off its encoder has not
/// said whether it reads video"`, whose `state[4:].strip()` is this text): the
/// encoder's silence reads as an off it has not explained.
const VIDEO_STATE_UNSPOKEN: &str = "its encoder has not said whether it reads video";

/// The encoder's video state as [`check_media`] reads it (`MV1b` slice 1), from
/// the replica's `VIDEO ` line state ([`crate::facts::EngineFacts::video_state`]):
///
/// * `None` - the engine reports no `VIDEO ` line at all (the generic adapter, a
///   replica with no backend): no record, the check skips, as it always has.
/// * `Some(None)` - the watch stands but the engine has not said: Python's
///   `_video_state_check` reads the silence as `off its encoder has not said
///   whether it reads video` and refuses with it (`serve/service.py` 1467-1470).
/// * `Some(Some(text))` - the engine's line: `on...` reads the video
///   (`Ok(())`), anything else refuses with the text after its first four
///   characters, trimmed - Python's `state[4:].strip()` (`serve/service.py`
///   1469), which for the `off <reason>` form is the reason itself.
// The double Option is the record's own shape: the table's `None` (no watch for
// the replica) over the watch's `Option<String>` (the engine has not said).
#[allow(clippy::option_option, reason = "the table's None over the watch's Option")]
pub(super) fn video_encoder_of(state: Option<Option<String>>) -> Option<Result<(), String>> {
    state.map(|state| {
        let state = state.unwrap_or_else(|| format!("off {VIDEO_STATE_UNSPOKEN}"));
        if state.starts_with("on") {
            Ok(())
        } else {
            Err(state.chars().skip(4).collect::<String>().trim().to_string())
        }
    })
}

/// `_check_images`' first refusal (`serve/service.py` 1507-1508): the server
/// knows the model has no vision sidecar, so no image of any request can reach
/// the prompt. A model the server holds no fact for is not refused here.
pub(super) const NO_VISION: &str = "this server was started without image input (--vision), so it cannot read images";

/// `_check_images`' second refusal (`serve/service.py` 1509-1510): the template
/// renders a system turn without media, so a system message's image is dropped
/// before the model sees it, which is a fault of the request.
pub(super) const SYSTEM_IMAGE: &str = "a system prompt cannot hold an image";

/// `image_source.USAGE` (`serve/engine/image_source.py` 34), the third refusal
/// (`serve/service.py` 1511-1512): a source the encoder has nothing to read.
pub(super) const IMAGE_USAGE: &str = "an image must be a data: URL, an http(s) URL or a local file path";

/// `_check_videos`' first refusal (`serve/service.py` 1446-1464): the same
/// vision fact as [`NO_VISION`], in the video words.
pub(super) const NO_VISION_VIDEOS: &str =
    "this server was started without image input (--vision), so it cannot read videos";

/// `_check_videos`' second refusal (`serve/service.py` 1446-1464): the template
/// has no video pad, so a video is dropped before the model sees it. Gated on a
/// fact `Facts` carries no field for - see the module doc.
pub(super) const NO_VIDEO: &str = "this model reads no video";

/// `_check_videos`' per-item refusal for a system turn (`serve/service.py`
/// 1446-1464): the template renders a system turn without media, as for an
/// image.
pub(super) const SYSTEM_VIDEO: &str = "a system prompt cannot hold a video";

/// `_check_videos`' per-item refusal for a tool result (`serve/service.py`
/// 1446-1464): the tool words carry no video.
pub(super) const TOOL_VIDEO: &str = "a tool result cannot hold a video";

/// The usage of `video_source` (`serve/engine/image_source.py` 73), the
/// per-item refusal of an empty source (`serve/service.py` 1446-1464).
pub(super) const VIDEO_USAGE: &str = "a video must be a data: URL, an http(s) URL or a local file path";

/// The start of `fps`' per-item refusal (`serve/service.py` 1446-1464), the raw
/// value's Python `repr` after it.
const FPS_FAULT: &str = "a video's fps must be a number above 0 and at most 60, not ";

/// The start of `max_frames`' per-item refusal (`serve/service.py` 1446-1464),
/// the raw value's Python `repr` after it.
const FRAMES_FAULT: &str = "a video's max_frames must be a whole number from 4 to 768, not ";

/// The start of `_video_state_check`' refusal (`serve/service.py` 1466-1470),
/// the encoder's own reason after it.
const VIDEO_STATE: &str = "this server cannot read video: ";

/// The request's image and video faults in Python's order, its exact messages:
/// `_check_images` first, then `_check_videos`, then the `_video_state_check`
/// `_encode_media` runs after both (`serve/service.py` 1515-1522, 1543-1544).
///
/// The three fact-gated faults take the server's record as `Option`, `None` for
/// the fact it holds no record of at all: `vision` is the answer to Python's
/// `self.vision is not None` (`serve/service.py` 1446-1464, 1507),
/// [`crate::facts::Facts::vision`]; `reads_video` is the answer to
/// `self.dialect.video_pad` (`serve/service.py` 1451-1452), and `video_encoder`
/// is the encoder's video state (`Ok` reads it, `Err(reason)` cannot) - the two
/// checks of `serve/service.py` 1446-1464 and 1466-1470. Since `MV1b` slice 1 the
/// start-up wiring fills the last two per model and per replica
/// ([`crate::facts::EngineFacts::reads_video`],
/// [`crate::facts::EngineFacts::video_state`] through [`video_encoder_of`]); a
/// model or replica with no record still holds `None` and its check skips, as
/// the generic adapter's vision does. The per-item faults ask no fact and always
/// run.
///
/// `Ok` is the request the engine may see: one holding neither image nor video
/// (each check is called only when the conversation holds its media), or one
/// whose media the encoder can read. `Err` carries the message `_refuse_images`
/// raises with, which the caller answers the way an engine refusal at the call
/// is answered.
pub(super) fn check_media(
    request: &GenRequest,
    vision: Option<bool>,
    reads_video: Option<bool>,
    video_encoder: Option<Result<(), String>>,
) -> Result<(), String> {
    check_images(request, vision)?;
    check_videos(request, vision, reads_video, video_encoder)
}

/// `_check_images`' three faults, the first refusal first.
///
/// `vision` is the caller's answer to the check's first question, Python's
/// `self.vision is not None` (`serve/service.py` 1507): the server's record of
/// the model's image input, `crate::facts::Facts::vision` - `Some` is the fact
/// the server holds, `None` that it holds no fact for the model at all.
///
/// Unknown facts: not refused for vision. So (a) fires only on a KNOWN
/// `Some(false)` - a Basalt model's launch vision after the lazy drop; `None`
/// skips it, whether the server holds no facts at all or facts that hold no
/// vision record for the model (the generic adapter's static facts carry none:
/// Flowtilla wires no vision of its own), and the request reaches the engine,
/// where a model without image input answers on its own.
///
/// `Ok` is the request the engine may see: one with no image at all (`_prepare`
/// 1519 calls the check only `if images:`, so a text request is never refused by
/// a server started without `--vision`), or one whose images the encoder can
/// read.
///
/// The order is `_check_images`' own and each fault wins over the ones below it:
/// the model's vision first, then a system message's image, then an empty source.
fn check_images(request: &GenRequest, vision: Option<bool>) -> Result<(), String> {
    // The conversation is the only prompt that can hold an image; a rendered
    // text or token prompt carries none, as Python's `media_of` over a message
    // list has nothing to find.
    let Prompt::Messages(messages) = &request.input else {
        return Ok(());
    };
    let images = messages
        .iter()
        .flat_map(|message| message.content.iter())
        .filter_map(|part| match part {
            ContentPart::Image { url } => Some(url.as_str()),
            // A document is the render's text (TR2), never an image source.
            ContentPart::Text(_) | ContentPart::Video { .. } | ContentPart::Document { .. } => None,
        })
        .collect::<Vec<_>>();
    if images.is_empty() {
        return Ok(());
    }
    if vision == Some(false) {
        return Err(NO_VISION.to_string());
    }
    // `images_of(m for m in messages if m.get("role") == "system")`: the role is
    // read after the route's translation, which is also where a late system turn
    // becomes a user one (`_late_system_to_user`), so this sees the same roles
    // the Python's check does.
    if messages.iter().any(|message| {
        message.role == Role::System
            && message
                .content
                .iter()
                .any(|part| matches!(part, ContentPart::Image { .. }))
    }) {
        return Err(SYSTEM_IMAGE.to_string());
    }
    if images.iter().any(|source| source.is_empty()) {
        return Err(IMAGE_USAGE.to_string());
    }
    Ok(())
}

/// `_check_videos`' faults in Python's order, and after them the
/// `_video_state_check` (`serve/service.py` 1446-1470): the model's vision, the
/// model that reads no video, then one item at a time IN PROMPT ORDER - Python
/// checks each video's own role, source and options before the next video's -
/// and the encoder's state. `vision` and `reads_video` are the same facts as in
/// [`check_media`], gated the same way, and `video_encoder` is the encoder's
/// video state.
///
/// A video item carries its message's role (`media_of`, `serve/frontend.py`
/// 250-253), so the per-item order answers the turn before the part: a system
/// turn's video, a tool result's video, the empty source, then `fps` and
/// `max_frames` - each option present (a JSON `null` is absent, as the mapper
/// and Python's `is not None` both read it) and a bool, no number, or outside
/// the bounds answers the option's fault with the raw value's repr. Python's
/// `isinstance(fps, bool)` comes before the number test, so a bool is refused
/// with the same message and the `True`/`False` repr, never compared.
fn check_videos(
    request: &GenRequest,
    vision: Option<bool>,
    reads_video: Option<bool>,
    video_encoder: Option<Result<(), String>>,
) -> Result<(), String> {
    let Prompt::Messages(messages) = &request.input else {
        return Ok(());
    };
    let videos = messages
        .iter()
        .flat_map(|message| {
            message.content.iter().filter_map(move |part| match part {
                ContentPart::Video { url, fps, max_frames } => {
                    Some((message.role, url, fps.as_ref(), max_frames.as_ref()))
                }
                ContentPart::Text(_) | ContentPart::Image { .. } | ContentPart::Document { .. } => None,
            })
        })
        .collect::<Vec<_>>();
    // `_prepare` calls `_check_videos` only `if videos:` (`serve/service.py`
    // 1515-1522), and `_encode_media` runs `_video_state_check` only for a video it
    // is encoding (1543-1544): a request without a video is met by neither.
    if videos.is_empty() {
        return Ok(());
    }
    if vision == Some(false) {
        return Err(NO_VISION_VIDEOS.to_string());
    }
    if reads_video == Some(false) {
        return Err(NO_VIDEO.to_string());
    }
    for (role, url, fps, max_frames) in videos {
        match role {
            Role::System => return Err(SYSTEM_VIDEO.to_string()),
            Role::Tool => return Err(TOOL_VIDEO.to_string()),
            // Python's video check refuses only the `system` and `tool` roles
            // (serve/service.py 1455-1464); a developer turn is neither, so it
            // passes here like a user or assistant turn.
            Role::User | Role::Assistant | Role::Developer => {}
        }
        if url.is_empty() {
            return Err(VIDEO_USAGE.to_string());
        }
        // A number stands with `0 < fps <= 60`; a bool, a string, a list and a
        // dict are no number. An integer beyond `u64` is an `f64` to `serde_json`
        // (the module doc's repr note) and answers the range test on its float
        // value and the refusal on the float's repr.
        if let Some(fps) = fps.filter(|value| !value.is_null()) {
            if !matches!(fps, Value::Number(n) if n.as_f64().is_some_and(|x| x > 0.0 && x <= 60.0)) {
                return Err(format!("{FPS_FAULT}{}", py_str_repr(fps)));
            }
        }
        // Python's `isinstance(frames, int)` is false for a float the client
        // spelled whole, so only a serde whole number - `i64` or `u64` digits,
        // which is all of the honest `4..=768` - stands.
        if let Some(frames) = max_frames.filter(|value| !value.is_null()) {
            if !matches!(frames, Value::Number(n) if n.as_i64().is_some_and(|x| (4..=768).contains(&x))) {
                return Err(format!("{FRAMES_FAULT}{}", py_str_repr(frames)));
            }
        }
    }
    if let Some(Err(reason)) = video_encoder {
        return Err(format!("{VIDEO_STATE}{reason}"));
    }
    Ok(())
}

/// Python's `repr()` of a `json.loads` value: `True`/`False`/`None`, a whole
/// integer as it stands, a float by [`flowtilla_models::pyfmt::repr`], a string
/// single-quoted by [`flowtilla_models::pyfmt::py_repr_str`], and containers
/// joined with `, ` (`[a, b]`, `{'k': v}`) - the smallest list/dict helper over
/// a `pyfmt` that spells no containers, with the module doc's `u64` limit.
///
/// This is the repr the two option refusals repeat, and the one `routes::turn`'s
/// `py_str` answers a non-string model name with.
pub(super) fn py_str_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        // `json.loads` makes an int for a whole number and a float otherwise;
        // serde keeps that split, so an integer prints as it stands and a float
        // goes through Python's `repr(float)`.
        Value::Number(number) => {
            if number.is_i64() || number.is_u64() {
                number.to_string()
            } else {
                flowtilla_models::pyfmt::repr(number.as_f64().unwrap_or_default())
            }
        }
        Value::String(text) => flowtilla_models::pyfmt::py_repr_str(text),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(py_str_repr).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(fields) => {
            let parts: Vec<String> = fields
                .iter()
                .map(|(key, value)| format!("{}: {}", flowtilla_models::pyfmt::py_repr_str(key), py_str_repr(value)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `MV1b` slice 1: `video_encoder_of` maps the `VIDEO ` line state the way
    /// `_video_state_check` reads it (`serve/service.py` 1466-1470): no record
    /// skips, silence refuses with its own words, `on...` reads and anything
    /// else refuses with the text after its first four characters.
    #[test]
    fn video_encoder_maps_the_line_state() {
        assert_eq!(video_encoder_of(None), None, "no record: the check skips");
        assert_eq!(
            video_encoder_of(Some(None)),
            Some(Err(VIDEO_STATE_UNSPOKEN.to_string())),
            "the engine's silence refuses with its own words"
        );
        assert_eq!(video_encoder_of(Some(Some("on FFmpeg 8".to_string()))), Some(Ok(())));
        assert_eq!(video_encoder_of(Some(Some("on".to_string()))), Some(Ok(())));
        assert_eq!(
            video_encoder_of(Some(Some("off FFmpeg not found".to_string()))),
            Some(Err("FFmpeg not found".to_string()))
        );
        // Python's `state[4:].strip()` reads a state that is neither `on` nor
        // `off ` by its first four characters too.
        assert_eq!(
            video_encoder_of(Some(Some("off  padded reason ".to_string()))),
            Some(Err("padded reason".to_string()))
        );
        assert_eq!(
            video_encoder_of(Some(Some("off".to_string()))),
            Some(Err(String::new()))
        );
    }
}
