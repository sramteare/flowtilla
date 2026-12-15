//! The DeepSeek-V4.1 chat render's model-side values (lane E, `PK3b`): the
//! [`RenderModel`] of the `DeepSeek41` dialect over MF2's `DeepseekTemplate`
//! (basalt @ 0db0a4faa, serve/models/deepseek41.py 237-269) - the identity
//! `effort_level` (244-245), the DSML-aware literal tags (267-269) and the
//! dialect's `caps` as `/props`'s `chat_template_caps` (241-242).

use flowtilla_models::bpe::Bpe;
use flowtilla_models::deepseek41_dialect::{self, DeepseekTemplate, EffortInput};
use flowtilla_models::literals::control_literals;
use serde_json::{json, Map, Value};

use crate::outcome::EngineError;

use super::{RenderModel, RenderTemplate};

/// The pieces the parent's template match carries on for one render.
type Rendered = (String, Vec<(usize, usize)>, Vec<usize>);

/// The `DeepSeek41` dialect's `effort_level` (basalt @ 0db0a4faa,
/// serve/models/deepseek41.py 244-245): the identity - the frontend's level
/// reaches the encoder unchanged, `None`, an `int` or a `str` alike.
///
/// The engine's seam carries the level as text (the API's `effort_kind`
/// admits a digit 1..=100 through, and the engine's `ReasoningSpec::effort`
/// holds it as text), so a run of digits rides the same [`EffortInput::Int`]
/// route the Qwen4 seam spells for Qwen4 and comes back as the same text;
/// the render's `DeepSeek41` arm turns it back into the encoder's `int`
/// ([`effort_value`]).
///
/// A digit string with leading zeros is the one text the hook does not return
/// byte-identically (`"007"` -> `"7"`): Python's frontend makes the same
/// number of it (`int("007")` is 7, `effort_kwargs`), so the rendered effort
/// matches, and the API's `effort_kind` normalizes before this seam, so
/// production never sees one.
///
/// # Errors
///
/// Never: the identity refuses nothing (Python's `effort_level` is
/// `return level`); the `Err` is [`RenderModel::effort_level`]'s refusal
/// shape, which the seam carries.
pub fn effort_level(level: &str) -> Result<String, String> {
    let input = match level.parse::<i64>() {
        Ok(number) if level.bytes().all(|byte| byte.is_ascii_digit()) => EffortInput::Int(number),
        _ => EffortInput::Str(level.to_string()),
    };
    Ok(match deepseek41_dialect::effort_level(&input) {
        EffortInput::Int(number) => number.to_string(),
        EffortInput::Str(text) => text,
        EffortInput::Null => String::new(),
    })
}

/// The effort as the V4.1 encoder's template takes it: a run of digits is the
/// `int` Python's frontend already made of it (`effort_kwargs`, basalt @
/// 0db0a4faa, serve/frontend.py 115-127: a run of digits 1..=100 goes as
/// `int(key)`), every other value the string it is.
#[must_use]
pub fn effort_value(effort: &str) -> Value {
    match effort.parse::<i64>() {
        Ok(number) if effort.bytes().all(|byte| byte.is_ascii_digit()) => json!(number),
        _ => json!(effort),
    }
}

/// The `DeepSeek41` `caps` (basalt @ 0db0a4faa, serve/models/deepseek41.py
/// 241-242) as the JSON object `/props` answers under `chat_template_caps`
/// (`dict(dialect.caps)`), in Python's key order.
#[must_use]
pub fn caps_json() -> Map<String, Value> {
    let caps = deepseek41_dialect::CAPS;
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

/// Build the `DeepSeek41` chat render of one model: MF2's `DeepseekTemplate`
/// (basalt @ 0db0a4faa, serve/models/deepseek41.py 260-261: `template` hands
/// back a `DeepseekTemplate` and ignores the pack's Jinja source) over the
/// model's own leaked tokenizer, with the dialect's values - `nothink_lead`
/// `CALLS_GAP` (259), `forced_opening` (271-273), the identity `effort_level`
/// (244-245), `minimal_off` true (the base `minimal_effort = False`,
/// serve/models/__init__.py 38, not overridden) and the DSML-aware literal
/// tags (267-269) over the tokenizer's control literals.
#[must_use]
pub fn render_model(tok: &'static Bpe) -> RenderModel {
    // serve/service.py 181: `self._literals = dialect.literal_tags(
    // control_literals(tok))`.
    let controls = control_literals(tok);
    let refs: Vec<&str> = controls.iter().map(String::as_str).collect();
    RenderModel {
        template: RenderTemplate::DeepSeek41,
        tok,
        no_think_lead: deepseek41_dialect::NOTHINK_LEAD.to_string(),
        forced_opening: deepseek41_dialect::forced_opening,
        // Python's default; the config cannot set it yet.
        fit_max_tokens: false,
        effort_level,
        minimal_off: true,
        literal_tags: deepseek41_dialect::literal_tags(&refs),
        caps: caps_json(),
    }
}

/// The `DeepSeek41` arm of the render's template match (the parent's
/// [`render_text`](super::render_text)): the literal marking every
/// non-segmented template gets (basalt @ 0db0a4faa, serve/service.py
/// 1373-1381), the DSML token in a message being the dialect's own literal
/// tag (serve/models/deepseek41.py 267-269), then MF2's
/// `DeepseekTemplate.render` behind `template_args` - the effort through the
/// identity `effort_level` (244-245) as the encoder's value
/// ([`effort_value`]), and `template_kwargs`'s `preserve_reasoning` as the
/// encoder's `drop_thinking` (247-252): the request's preserve over the
/// encoder's own default (True: drop).
///
/// # Errors
///
/// The parent's 400 `invalid_request_error` for the encoder's request errors
/// (its `ValueError` and `KeyError` texts, as every route answers them).
pub fn render(
    model: &RenderModel,
    messages: &Value,
    tools: Option<&Value>,
    thinking: bool,
    effort: Option<&str>,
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
    let effort_value = effort.map(effort_value);
    let text = DeepseekTemplate
        .render(
            &render_messages,
            render_tools.as_ref(),
            true,
            if thinking { None } else { Some(false) },
            effort_value.as_ref(),
            preserve.is_none_or(|keep| !keep),
        )
        .map_err(|e| super::request_error(e.to_string()))?;
    if changed {
        let (body, plain) = flowtilla_models::literals::unmark_think_literals(&text, &model.literal_tags);
        Ok((body, plain, Vec::new()))
    } else {
        Ok((text, Vec::new(), Vec::new()))
    }
}
