//! The Gemma 4 chat render's model-side values (P4): the [`RenderModel`] of
//! the `Gemma4` dialect over the pack's own Jinja template behind the
//! dialect's `_Renderer` (basalt @ 0db0a4faa, serve/models/gemma4.py
//! 356-385, 388-428) - the identity `effort_level` (401-404), the
//! own-token-aware literal tags (422-425), the dialect's `caps` as `/props`'s
//! `chat_template_caps` (398-399) and the render arm of `basalt/render.rs`:
//! the tool-result tying and tool wrapping `_Renderer.render` does around the
//! template, the dialect's kwargs (`template_kwargs`, 407-414) and the
//! image-pad expansion (385).

use flowtilla_models::bpe::Bpe;
use flowtilla_models::gemma4_dialect;
use flowtilla_models::jinja::{ChatTemplate, TemplateError};
use flowtilla_models::literals::control_literals;
use flowtilla_models::qwen4_dialect::EffortInput;
use serde_json::{json, Map, Value};

use crate::outcome::EngineError;

use super::{RenderModel, RenderTemplate};

/// The pieces the parent's template match carries on for one render.
type Rendered = (String, Vec<(usize, usize)>, Vec<usize>);

/// The `Gemma4` dialect's `effort_level` (basalt @ 0db0a4faa,
/// serve/models/gemma4.py 401-404): the identity for a string - every level
/// thinks, `none` is the thinking switch's - and the dialect's `ValueError`
/// for an `int`.
///
/// The engine's seam carries the level as text (the API's `effort_kind`
/// admits a digit 1..=100 through, and the engine's `ReasoningSpec::effort`
/// holds it as text), so a run of digits rides the [`EffortInput::Int`] route
/// the Qwen4 and DeepSeek seams spell and comes back as the dialect's
/// `ValueError`; every other value is the string it is.
///
/// # Errors
///
/// The `unknown reasoning effort` message for a numeric level (the render's
/// 400 `invalid_request_error`).
pub fn effort_level(level: &str) -> Result<String, String> {
    let input = if !level.is_empty() && level.bytes().all(|byte| byte.is_ascii_digit()) {
        match level.parse::<i64>() {
            Ok(number) => EffortInput::Int(number),
            Err(_) => EffortInput::Str(level.to_string()),
        }
    } else {
        EffortInput::Str(level.to_string())
    };
    gemma4_dialect::effort_level(&input)
}

/// The `Gemma4` `caps` (basalt @ 0db0a4faa, serve/models/gemma4.py 398-399)
/// as the JSON object `/props` answers under `chat_template_caps`
/// (`dict(dialect.caps)`), in Python's key order.
#[must_use]
pub fn caps_json() -> Map<String, Value> {
    let caps = gemma4_dialect::CAPS;
    let mut map = Map::new();
    map.insert("supports_tool_calls".to_string(), json!(caps.supports_tool_calls));
    map.insert(
        "supports_parallel_tool_calls".to_string(),
        json!(caps.supports_parallel_tool_calls),
    );
    map.insert(
        "supports_reasoning_effort".to_string(),
        json!(caps.supports_reasoning_effort),
    );
    map.insert("supports_system_role".to_string(), json!(caps.supports_system_role));
    map.insert(
        "supports_preserve_reasoning".to_string(),
        json!(caps.supports_preserve_reasoning),
    );
    map
}

/// Build the `Gemma4` chat render of one model: the pack's own Jinja template
/// behind the dialect's `_Renderer` (basalt @ 0db0a4faa, serve/models/gemma4.py
/// 416-417: `template` hands back a `_Renderer` over the source) over the
/// model's own leaked tokenizer, with the dialect's values - `nothink_lead` ""
/// (the base class), `forced_opening` (427-428), the identity `effort_level`
/// (401-404), `minimal_off` true (the base `minimal_effort = False`,
/// serve/models/__init__.py 38, not overridden) and the own-token-aware literal
/// tags (422-425) over the tokenizer's control literals.
///
/// A template that does not compile gets no render, as the Qwen family's Jinja
/// render does (the server's `basalt_kit` builds it the same way): Python's
/// `frontend.ChatTemplate(source)` compiles at the same point.
#[must_use]
pub fn render_model(tok: &'static Bpe, template_source: &str) -> Option<RenderModel> {
    let template = ChatTemplate::new(template_source).ok()?;
    // serve/service.py 181: `self._literals = dialect.literal_tags(
    // control_literals(tok))`.
    let controls = control_literals(tok);
    let refs: Vec<&str> = controls.iter().map(String::as_str).collect();
    Some(RenderModel {
        template: RenderTemplate::Gemma4(template),
        tok,
        // `nothink_lead` "" (`serve/models/__init__.py` 26): the base class's,
        // which Gemma4 does not set.
        no_think_lead: String::new(),
        // `forced_opening` (`serve/models/gemma4.py` 427-428).
        forced_opening: gemma4_dialect::forced_opening,
        // Python's default; the config cannot set it yet.
        fit_max_tokens: false,
        effort_level,
        minimal_off: true,
        literal_tags: gemma4_dialect::literal_tags(&refs),
        caps: caps_json(),
    })
}

/// Python `_Renderer.render`'s message pass (basalt @ 0db0a4faa,
/// serve/models/gemma4.py 370-382): each tool result is tied to its call -
/// the template names a result after the call whose id it carries, and a
/// result without one takes the id of the turn's n-th call (a call with no id
/// gets `call_{k}` made up, the n-th result of a run counting from the turn's
/// calls). An assistant turn with calls replaces them with the id-filled
/// copies and restarts the count; any other turn clears it.
fn tie_tool_results(messages: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::with_capacity(messages.len());
    let mut calls: Vec<Value> = Vec::new();
    let mut n = 0usize;
    for message in messages {
        match message.get("role").and_then(Value::as_str) {
            Some("tool") => {
                let mut tied = message.clone();
                let has_id = tied
                    .get("tool_call_id")
                    .is_some_and(|id| !id.is_null() && !id.as_str().is_some_and(str::is_empty));
                if !has_id && n < calls.len() {
                    if let (Some(map), Some(id)) = (tied.as_object_mut(), calls[n].get("id")) {
                        map.insert("tool_call_id".to_string(), id.clone());
                    }
                }
                n += 1;
                out.push(tied);
            }
            Some("assistant") => match message.get("tool_calls").filter(|calls| !calls.is_null()) {
                Some(Value::Array(list)) if !list.is_empty() => {
                    let filled: Vec<Value> = list
                        .iter()
                        .enumerate()
                        .map(|(k, call)| {
                            let mut call = call.clone();
                            let has_id = call
                                .get("id")
                                .is_some_and(|id| !id.is_null() && !id.as_str().is_some_and(str::is_empty));
                            if !has_id {
                                if let Some(map) = call.as_object_mut() {
                                    map.insert("id".to_string(), json!(format!("call_{k}")));
                                }
                            }
                            call
                        })
                        .collect();
                    let mut tied = message.clone();
                    if let Some(map) = tied.as_object_mut() {
                        map.insert("tool_calls".to_string(), Value::Array(filled.clone()));
                    }
                    calls = filled;
                    n = 0;
                    out.push(tied);
                }
                _ => {
                    // An assistant turn without calls (or with an empty list:
                    // Python's `m.get("tool_calls")` truthiness) clears the
                    // count like any other turn.
                    calls.clear();
                    n = 0;
                    out.push(message.clone());
                }
            },
            _ => {
                calls.clear();
                n = 0;
                out.push(message.clone());
            }
        }
    }
    out
}

/// Python `_Renderer.render`'s tool wrap (basalt @ 0db0a4faa,
/// serve/models/gemma4.py 383): the server hands the template each tool as its
/// bare function object; this template reads the `OpenAI` wrapper around it,
/// `{"type": "function", "function": {...}}`. `None` and the empty list wrap
/// nothing (Python's `if tools` truthiness).
fn wrap_tools(tools: Option<&Value>) -> Option<Value> {
    let Some(Value::Array(list)) = tools else {
        return tools.cloned();
    };
    if list.is_empty() {
        return tools.cloned();
    }
    Some(Value::Array(
        list.iter()
            .map(|tool| json!({ "type": "function", "function": tool }))
            .collect(),
    ))
}

/// Python `_Renderer.render`'s image-pad expansion (basalt @ 0db0a4faa,
/// serve/models/gemma4.py 362-364, 385): every image the template writes as
/// `<|image|>` becomes the block the model reads, `<|image><|image|><image|>`,
/// which the media path expands to one pad per row.
fn expand_image_pads(text: &str) -> String {
    text.replace(
        gemma4_dialect::IMAGE_PAD,
        &(gemma4_dialect::IMAGE.to_string() + gemma4_dialect::IMAGE_PAD + gemma4_dialect::IMAGE_END),
    )
}

/// The `Gemma4` arm of the render's template match (the parent's
/// [`render_text`](super::render_text)): the literal marking every
/// non-segmented template gets (basalt @ 0db0a4faa, serve/service.py
/// 1373-1381), then Python's `_Renderer.render` behind `template_args` - the
/// tool-result tying and the tool wrap around the template, the dialect's
/// kwargs (`template_kwargs`, serve/models/gemma4.py 407-414: the thinking
/// switch on unless the request turned it off - the template's own default is
/// off - the `bos_token` that opens the prompt, and no `reasoning_effort`: the
/// template has no levels), and the image-pad expansion of the rendered text.
///
/// # Errors
///
/// The parent's 400 `invalid_request_error` for the template's request errors
/// and 500 `server_error` for its own failures, as the Jinja arm answers them.
pub fn render(
    model: &RenderModel,
    template: &ChatTemplate,
    messages: &Value,
    tools: Option<&Value>,
    thinking: bool,
    preserve: Option<bool>,
) -> Result<Rendered, EngineError> {
    let (render_messages, render_tools, changed) = match messages {
        Value::Array(msgs) => {
            let (marked, marked_tools, changed) =
                flowtilla_models::literals::mark_think_literals(msgs, tools, &model.literal_tags);
            (Value::Array(marked), marked_tools, changed)
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Object(_) => {
            (messages.clone(), tools.cloned(), false)
        }
    };
    // The renderer's two passes around the template: the tied messages and the
    // wrapped tools (a non-array messages carries no turns to tie).
    let tied = match &render_messages {
        Value::Array(msgs) => Value::Array(tie_tool_results(msgs)),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Object(_) => {
            render_messages.clone()
        }
    };
    let wrapped = wrap_tools(render_tools.as_ref());
    // `template_kwargs` (serve/models/gemma4.py 407-414) over the seam's
    // kwargs: the thinking switch always named (the template's own default is
    // off), the `bos_token`, `preserve_thinking` when the request names the
    // ask, and no `reasoning_effort` - the dialect drops it.
    let mut kwargs = Map::new();
    kwargs.insert("enable_thinking".to_string(), json!(thinking));
    kwargs.insert("bos_token".to_string(), json!(gemma4_dialect::BOS));
    if let Some(preserve) = preserve {
        kwargs.insert("preserve_thinking".to_string(), json!(preserve));
    }
    let text = template
        .render(&tied, wrapped.as_ref(), true, &kwargs)
        .map_err(|e| match e {
            TemplateError::Request(message) => super::request_error(message),
            TemplateError::Template(message) => EngineError::Failed {
                status: Some(500),
                kind: "server_error".to_string(),
                message,
            },
        })?;
    let text = expand_image_pads(&text);
    if changed {
        let (body, plain) = flowtilla_models::literals::unmark_think_literals(&text, &model.literal_tags);
        Ok((body, plain, Vec::new()))
    } else {
        Ok((text, Vec::new(), Vec::new()))
    }
}
