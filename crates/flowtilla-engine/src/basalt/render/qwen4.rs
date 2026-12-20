//! The Qwen4 chat render (basalt @ 0db0a4faa): the `Qwen4` arm of the
//! render's template match, the segment encoder's `render_spans` over the
//! request's preserve over the template's own default
//! (`serve/frontend.py` 743 + `serve/models/qwen4_encoding.py` 147-151).

use flowtilla_models::qwen4_encoding::{self, EncodeOptions};
use serde_json::Value;

use crate::outcome::EngineError;

use super::RenderModel;

/// The pieces the parent's template match carries on for one render.
type Rendered = (String, Vec<(usize, usize)>, Vec<usize>);

/// The `Qwen4` arm of the render's template match (the parent's
/// [`render_text`](super::render_text)): the segment encoder over the
/// template's own keyword options, with the request's preserve over the
/// template's own default (`serve/frontend.py` 743 +
/// `serve/models/qwen4_encoding.py` 147-151).
///
/// # Errors
///
/// The parent's 400 `invalid_request_error` for the encoder's request errors.
pub(super) fn render(
    _model: &RenderModel,
    base: &EncodeOptions,
    messages: &Value,
    tools: Option<&Value>,
    thinking: bool,
    effort: Option<&str>,
    preserve: Option<bool>,
) -> Result<Rendered, EngineError> {
    let rendered = qwen4_encoding::render_spans(
        messages,
        tools,
        &EncodeOptions {
            add_generation_prompt: base.add_generation_prompt,
            // enable_thinking false when thinking is off, the effort
            // above; an on request names no switch.
            enable_thinking: if thinking { None } else { Some(false) },
            reasoning_effort: effort.map(str::to_string),
            // serve/frontend.py 743 + serve/models/qwen4_encoding.py
            // 147-151: the request's preserve_reasoning over the
            // template's own default (None = absent).
            preserve_thinking: preserve.or(base.preserve_thinking),
        },
    )
    .map_err(|e| super::request_error(e.to_string()))?;
    Ok((rendered.prompt, rendered.plain, rendered.cuts))
}
