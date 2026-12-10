//! The image faults a request is refused for before its prompt is rendered:
//! Python's `_check_images` over the [`GenRequest`] the route built.
//!
//! basalt @ 0db0a4faa `serve/service.py` 1506-1513 (`Service._check_images`),
//! called from `_prepare` 1515-1521 - only when the conversation holds an image
//! at all - and every refusal goes through `_refuse_images` 2725-2728, which
//! logs the reason and raises `ValueError` with it as its whole message. The
//! third refusal is `image_source.USAGE` (`serve/engine/image_source.py` 34),
//! what a source that reads as empty (`not all(images)`) is answered with.
//!
//! WHY THE CHECK RUNS AT THE GENERATION'S START AND NOT BEFORE THE DISPATCH.
//! `_check_images` sits inside `svc.prepare`, which every route reaches only
//! after its request was validated, after `_take_turn` took the turn - the
//! router's own refusals (the busy 409, the RAM 503) and, for a stream, the
//! queue beat that may already have committed the SSE headers - and after
//! `svc.load()`: `serve/handler.py` 1106-1110 (`/v1/chat/completions`),
//! 1607-1611 (`/v1/messages`), 1294-1302 (`/v1/responses`). So an image fault
//! answers AFTER the grant and BEFORE the engine call, never before the request
//! was admitted, and its refusal travels exactly like any other start-time
//! engine refusal: before the headers when no beat committed them, and after
//! the beat as the route's after-beat error frame. `routes::turn`'s
//! `start_generation_inner` is the one place that sits at that point for both
//! answers, so it is what calls this.

use flowtilla_engine::generate::{ContentPart, GenRequest, Prompt, Role};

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

/// The request's three image faults in Python's order, its exact messages.
///
/// `vision` is the caller's answer to the check's first question, Python's
/// `self.vision is not None` (`serve/service.py` 1507): the server's record of
/// the model's image input, `crate::facts::Facts::vision` - `Some` is the fact
/// the server holds, `None` that it holds no fact for the model at all.
///
/// Unknown facts: not refused for vision, because nothing fills the facts for
/// every model yet (followups: tighten once `LC5b` and PK2 fill vision for every
/// model). So (a) fires only on `Some(false)`; `None` skips it and the request
/// reaches the engine, where a model without image input answers on its own.
///
/// `Ok` is the request the engine may see: one with no image at all (`_prepare`
/// 1519 calls the check only `if images:`, so a text request is never refused by
/// a server started without `--vision`), or one whose images the encoder can
/// read. `Err` carries the message `_refuse_images` raises with, which the caller
/// answers the way an engine refusal at the call is answered.
///
/// The order is `_check_images`' own and each fault wins over the ones below it:
/// the model's vision first, then a system message's image, then an empty source.
pub(super) fn check_images(request: &GenRequest, vision: Option<bool>) -> Result<(), String> {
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
            ContentPart::Text(_) | ContentPart::Video { .. } => None,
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
