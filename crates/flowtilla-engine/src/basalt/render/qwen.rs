//! The Qwen family's Jinja chat render (basalt @ 0db0a4faa): the `Jinja`
//! arm of the render's template match, marking the literal tags before the
//! template and restoring them after (`serve/service.py` 1373-1381).

use flowtilla_models::jinja::{ChatTemplate, TemplateError};
use serde_json::{json, Map, Value};

use crate::outcome::EngineError;

use super::RenderModel;

/// The pieces the parent's template match carries on for one render.
type Rendered = (String, Vec<(usize, usize)>, Vec<usize>);

/// The `Jinja` arm of the render's template match (the parent's
/// [`render_text`](super::render_text)): the marking path over the
/// template (basalt @ 0db0a4faa, `serve/service.py` 1373-1381), with the
/// request's preserve as the template's `preserve_thinking`.
///
/// # Errors
///
/// The parent's 400 `invalid_request_error` for the template's request
/// errors and 500 `server_error` for its other failures.
pub(super) fn render(
    model: &RenderModel,
    template: &ChatTemplate,
    messages: &Value,
    tools: Option<&Value>,
    thinking: bool,
    effort: Option<&str>,
    preserve: Option<bool>,
) -> Result<Rendered, EngineError> {
    let mut kwargs = Map::new();
    if !thinking {
        kwargs.insert("enable_thinking".to_string(), json!(false));
    }
    if let Some(eff) = effort {
        kwargs.insert("reasoning_effort".to_string(), json!(eff));
    }
    // `preserve_reasoning` as the template's own `preserve_thinking`
    // kwarg: Python's `preserve_kwargs` (serve/frontend.py 156-163)
    // answers {} for None but `{"preserve_reasoning": value}` for ANY
    // bool, and `template_kwargs` (serve/models/__init__.py 44-50)
    // renames the PRESENT key to `preserve_thinking`, keeping the value
    // (frontend.py 743 updates the kwargs with it). So a request that
    // names the ask - true OR false - reaches the template with the
    // same bool; only None keeps the kwarg absent. The template reads
    // the word as its own switch: false renders an assistant turn
    // before the last query WITHOUT its think block (a turn after the
    // last query keeps its thinking - the template's own rule; the
    // reasoning stays in the messages the template reads).
    if let Some(preserve) = preserve {
        kwargs.insert("preserve_thinking".to_string(), json!(preserve));
    }
    // Qwen3.8 step 1c: the Jinja render marks the literal tags before
    // the template and restores them after (basalt @ 0db0a4faa,
    // serve/service.py 1373-1381); the Qwen4 arm above never marks.
    let (render_messages, render_tools, changed) = match messages {
        Value::Array(msgs) => {
            let (marked, marked_tools, changed) =
                flowtilla_models::literals::mark_think_literals(msgs, tools, &model.literal_tags);
            (Value::Array(marked), marked_tools, changed)
        }
        other @ (Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Object(_)) => {
            (other.clone(), tools.cloned(), false)
        }
    };
    let text = template
        .render(&render_messages, render_tools.as_ref(), true, &kwargs)
        .map_err(|e| match e {
            TemplateError::Request(message) => super::request_error(message),
            TemplateError::Template(message) => EngineError::Failed {
                status: Some(500),
                kind: "server_error".to_string(),
                message,
            },
        })?;
    let (body, plain) = if changed {
        flowtilla_models::literals::unmark_think_literals(&text, &model.literal_tags)
    } else {
        (text, Vec::new())
    };
    Ok((body, plain, Vec::new()))
}
