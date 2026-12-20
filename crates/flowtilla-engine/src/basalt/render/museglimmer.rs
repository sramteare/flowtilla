//! The Muse Glimmer chat render's model-side values (`P4a`): the
//! [`RenderModel`] of the `MuseGlimmer` dialect over the pack's Jinja chat
//! template (basalt @ v0.10.0, serve/models/museglimmer.py 237-295) - the
//! effort hook (255-264), the template's kwargs (266-272), the literal tags
//! (286-289) and the dialect's `caps` as `/props`'s `chat_template_caps`
//! (252-253) - and the render arm's `_Renderer` pass (200-233): each tool
//! result named after its turn's n-th call, each call's arguments string as
//! the object the template has no parser for.

use flowtilla_models::bpe::Bpe;
use flowtilla_models::jinja::{ChatTemplate, TemplateError};
use flowtilla_models::literals::control_literals;
use flowtilla_models::museglimmer_dialect;
use flowtilla_models::qwen4_dialect::EffortInput;
use serde_json::{json, Map, Value};

use crate::outcome::EngineError;

use super::{RenderModel, RenderTemplate};

/// The pieces the parent's template match carries on for one render.
type Rendered = (String, Vec<(usize, usize)>, Vec<usize>);

/// The Muse Glimmer dialect's `effort_level` (basalt @ v0.10.0,
/// serve/models/museglimmer.py 255-264): the frontend's level as the template
/// takes it - low, medium and high are its own, max is its xhigh; a number is
/// the level of the nearest reasoning strength (8, 32, 256, 512).
///
/// The engine's seam carries the level as text (the API's `effort_kind`
/// admits a digit 1..=100 through, and the engine's `ReasoningSpec::effort`
/// holds it as text), so a run of digits rides the same [`EffortInput::Int`]
/// route [`qwen4_effort_hook`](super::qwen4_effort_hook) spells for Qwen4.
///
/// # Errors
///
/// Never: the dialect maps every level (its `none` and `minimal` are its
/// `low`), so the `Err` is [`RenderModel::effort_level`]'s refusal shape,
/// which the seam carries.
pub fn effort_hook(level: &str) -> Result<String, String> {
    let typed = if level.bytes().all(|b| b.is_ascii_digit()) && !level.is_empty() {
        match level.parse::<i64>() {
            Ok(number) => EffortInput::Int(number),
            Err(_) => EffortInput::Str(level.to_string()),
        }
    } else {
        EffortInput::Str(level.to_string())
    };
    Ok(museglimmer_dialect::effort_level(&typed))
}

/// The Muse Glimmer `caps` (basalt @ v0.10.0, serve/models/museglimmer.py
/// 252-253) as the JSON object `/props` answers under `chat_template_caps`
/// (`dict(dialect.caps)`), in Python's key order - the same build
/// [`deepseek41::caps_json`](super::deepseek41::caps_json) does for V4.1.
#[must_use]
pub fn caps_json() -> Map<String, Value> {
    let caps = museglimmer_dialect::CAPS;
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

/// Build the Muse Glimmer chat render of one model: the pack's Jinja chat
/// template (basalt @ v0.10.0, serve/models/museglimmer.py 274-275: `template`
/// hands back the pack's template behind `_Renderer`) over the model's own
/// leaked tokenizer, with the dialect's values - `no_think_lead` "" (the base
/// dialect's, serve/models/__init__.py 26; the dialect does not override it),
/// `forced_opening` (291-295), the [`effort_hook`], `minimal_off` true (the
/// base `minimal_effort = False`, serve/models/__init__.py 38, not overridden)
/// and the literal tags (286-289) over the tokenizer's control literals.
///
/// `None` when the template does not compile: Python's `ChatTemplate(source)`
/// raises at `MuseGlimmer.template`, and the server refuses the pack there;
/// the engine carries that as no render model at all.
#[must_use]
pub fn render_model(tok: &'static Bpe, source: &str) -> Option<RenderModel> {
    let template = ChatTemplate::new(source).ok()?;
    // serve/service.py 181: `self._literals = dialect.literal_tags(
    // control_literals(tok))`.
    let controls = control_literals(tok);
    let refs: Vec<&str> = controls.iter().map(String::as_str).collect();
    Some(RenderModel {
        template: RenderTemplate::MuseGlimmer(template),
        tok,
        no_think_lead: String::new(),
        forced_opening: museglimmer_dialect::forced_opening,
        // Python's default; the config cannot set it yet.
        fit_max_tokens: false,
        effort_level: effort_hook,
        minimal_off: true,
        literal_tags: museglimmer_dialect::literal_tags(&refs),
        caps: caps_json(),
    })
}

/// The Muse Glimmer arm of the render's template match (the parent's
/// [`render_text`](super::render_text)): the literal marking exactly as the
/// Jinja arm does (basalt @ 0db0a4faa, serve/service.py 1373-1381), then the
/// `_Renderer` pass over the marked messages (basalt @ v0.10.0,
/// serve/models/museglimmer.py 210-233), then the kwargs the inner template
/// reads: `enable_thinking` false when thinking is off and `reasoning_effort`
/// when the request names one, both through the dialect's `template_kwargs`
/// (266-272: off is the template's lowest strength - `reasoning_effort` low -
/// and `preserve_reasoning` is dropped, the template keeps every message's
/// `reasoning_content`), then `bos_token` the dialect's own (233) and
/// `current_date` the render's today (unless the kwargs already hold one).
///
/// `rust_differs`: Python's `_Renderer` answers `strftime_now` with
/// `datetime.now()` - the LOCAL date - when the template names no
/// `current_date` (museglimmer.py 232). This crate has no time-zone code and
/// forbids unsafe, so the parent's arm passes [`utc_today`]'s UTC date and the
/// template reads `current_date` directly; a server whose local date is not
/// UTC answers the other day around midnight UTC.
///
/// # Errors
///
/// The parent's 400 `invalid_request_error` for the template's request errors
/// (`TemplateError::Request`, Python's `raise_exception` texts) and 500
/// `server_error` for its other failures, as the Jinja arm maps them.
pub fn render(
    model: &RenderModel,
    template: &ChatTemplate,
    messages: &Value,
    tools: Option<&Value>,
    thinking: bool,
    effort: Option<&str>,
    today: &str,
) -> Result<Rendered, EngineError> {
    // The Jinja arm's marking (serve/service.py 1373-1381): the literal tags
    // in the messages and the tools become the dialect's marks, and the marks
    // come back out of the rendered text as plain spans.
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
    // The `_Renderer` pass over the marked messages.
    let out = renderer_pass(&render_messages);
    // The kwargs (museglimmer.py 266-272 over the request's): the switch off
    // is the effort low, `preserve_reasoning` never reaches the template.
    let mut kwargs = Map::new();
    if !thinking {
        kwargs.insert("enable_thinking".to_string(), json!(false));
    }
    if let Some(eff) = effort {
        kwargs.insert("reasoning_effort".to_string(), json!(eff));
    }
    let mut kwargs = museglimmer_dialect::template_kwargs(&kwargs);
    kwargs.insert("bos_token".to_string(), json!(museglimmer_dialect::BOS));
    if !kwargs.contains_key("current_date") {
        kwargs.insert("current_date".to_string(), json!(today));
    }
    let text = template
        .render(&out, render_tools.as_ref(), true, &kwargs)
        .map_err(|e| match e {
            TemplateError::Request(message) => super::request_error(message),
            TemplateError::Template(message) => super::engine_error(message),
        })?;
    let (body, plain) = if changed {
        flowtilla_models::literals::unmark_think_literals(&text, &model.literal_tags)
    } else {
        (text, Vec::new())
    };
    Ok((body, plain, Vec::new()))
}

/// `_Renderer.render`'s pass over the messages (basalt @ v0.10.0,
/// serve/models/museglimmer.py 210-231): the server orders a turn's tool
/// results by their calls and drops the ids, so the n-th result of a run
/// answers the turn's n-th call - an unnamed result takes the n-th call's
/// function name - and each call's arguments string becomes the object (the
/// template has no JSON parser; a string that is not JSON stays the string,
/// Python's `ValueError` pass). A message that is not an object rides
/// untouched: Python's `m.get` would raise on it, and the route's messages are
/// always dicts.
fn renderer_pass(messages: &Value) -> Value {
    let Value::Array(msgs) = messages else {
        return messages.clone();
    };
    let mut out: Vec<Value> = Vec::with_capacity(msgs.len());
    let mut calls: Vec<Value> = Vec::new();
    let mut n = 0usize;
    for m in msgs {
        let Value::Object(map) = m else {
            calls.clear();
            n = 0;
            out.push(m.clone());
            continue;
        };
        let role = map.get("role").and_then(Value::as_str).unwrap_or_default();
        if role == "tool" {
            let mut m = m.clone();
            let unnamed = match map.get("name") {
                None | Some(Value::Null) => true,
                Some(Value::String(s)) => s.is_empty(),
                Some(_) => false,
            };
            if unnamed && n < calls.len() {
                let name = calls[n]
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty());
                if let (Some(name), Some(m)) = (name, m.as_object_mut()) {
                    m.insert("name".to_string(), json!(name));
                }
            }
            n += 1;
            out.push(m);
        } else if role == "assistant" {
            // The turn's calls, rebuilt: the non-empty list the template reads
            // (Python's `m.get("tool_calls")` truthy check); an absent, null or
            // empty one takes the else's reset below.
            let tool_calls = map
                .get("tool_calls")
                .and_then(Value::as_array)
                .filter(|tc| !tc.is_empty());
            if let Some(tool_calls) = tool_calls {
                calls.clear();
                n = 0;
                let mut rebuilt: Vec<Value> = Vec::new();
                for c in tool_calls {
                    let mut call = c.clone();
                    let function = match call.get("function") {
                        Some(Value::Object(f)) => f.clone(),
                        _ => Map::new(),
                    };
                    let mut function = function;
                    if let Some(Value::String(args)) = function.get("arguments") {
                        // Python's `json.loads(fn["arguments"] or "{}")`: the empty
                        // string is `{}`; a string that is not JSON stays as it is.
                        let text = if args.is_empty() { "{}" } else { args.as_str() };
                        if let Ok(parsed) = serde_json::from_str::<Value>(text) {
                            function.insert("arguments".to_string(), parsed);
                        }
                    }
                    if let Some(call_map) = call.as_object_mut() {
                        call_map.insert("function".to_string(), Value::Object(function));
                    }
                    rebuilt.push(call);
                }
                calls = rebuilt;
                let mut m = m.clone();
                if let Some(m_map) = m.as_object_mut() {
                    m_map.insert("tool_calls".to_string(), Value::Array(calls.clone()));
                }
                out.push(m);
            } else {
                calls.clear();
                n = 0;
                out.push(m.clone());
            }
        } else {
            calls.clear();
            n = 0;
            out.push(m.clone());
        }
    }
    Value::Array(out)
}

/// Today's UTC date as `YYYY-MM-DD` (the `_Renderer`'s `strftime_now` word,
/// `rust_differs`: Python's is the LOCAL date - see [`render`]).
#[must_use]
pub fn utc_today() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let days = i64::try_from(secs).unwrap_or(i64::MAX).div_euclid(86_400);
    civil_from_days(days)
}

/// Days since 1970-01-01 as `YYYY-MM-DD` (Howard Hinnant's `civil_from_days`;
/// no new dependency, no unsafe).
fn civil_from_days(days: i64) -> String {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    if month <= 2 {
        year += 1;
    }
    format!("{year:04}-{month:02}-{day:02}")
}
