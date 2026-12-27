use std::collections::BTreeMap;
use std::sync::Arc;

use crate::inkling2::blocks::BlockState;
use crate::inkling2::dialect;
use crate::inkling2::parser::Inkling2Parser;
use crate::kit::{self, template_of};
use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::basalt::vision::prompt::MediaDialect;
use flowtilla_engine::family::{Claim, DialectSpec, Family, KitError, KitSettings, RenderInput, Rendered, Renderer};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::shaping::{PState, ShapeDialect, ShapeModel, ShapeParser};
use flowtilla_models::bpe::Bpe;
use flowtilla_models::effort::EffortInput;
use flowtilla_models::jinja::ChatTemplate;
use flowtilla_models::parse::Event;
use serde_json::{json, Map, Value};

pub use super::super::INKLING2_STOP_TEXTS;

#[derive(Debug)]
pub struct Inkling2Renderer {
    template: ChatTemplate,
}

impl Renderer for Inkling2Renderer {
    fn render(&self, model: &RenderModel, input: &RenderInput<'_>) -> Result<Rendered, EngineError> {
        render_input(model, &self.template, input)
    }

    fn source(&self) -> &str {
        self.template.source()
    }

    fn media(&self) -> MediaDialect {
        media()
    }
}

fn render_input(
    model: &RenderModel,
    template: &ChatTemplate,
    input: &RenderInput<'_>,
) -> Result<Rendered, EngineError> {
    render(
        model,
        template,
        input.messages,
        input.tools,
        input.thinking,
        input.effort,
        input.preserve,
    )
}

#[must_use]
pub fn render_model(tok: &'static Bpe, source: &str) -> Option<RenderModel> {
    let template = ChatTemplate::new(source).ok()?;
    Some(kit::jinja_render_model(
        tok,
        Arc::new(Inkling2Renderer { template }),
        dialect::forced_opening,
        effort_hook,
        super::super::SPEC.minimal_effort,
        dialect::literal_tags,
        caps_json(),
    ))
}

/// The Inkling 2 shaping dialect over the spec and the stop ids.
#[must_use]
pub fn shape_dialect(stop_ids: Vec<u32>) -> ShapeDialect {
    ShapeDialect {
        none_effort: dialect::NONE_EFFORT,
        ..ShapeDialect::of(&super::super::SPEC, stop_ids)
    }
}

/// Build the Inkling 2 shaping kit from one model's tokenizer sections.
///
/// # Errors
/// Returns the tokenizer or stop-id refusal from `crate::kit`.
pub fn shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, Inkling2Parser>, KitError> {
    kit::soft_stop_shape_model(
        tokenizer,
        settings,
        &INKLING2_STOP_TEXTS,
        shape_dialect,
        Inkling2Parser::new,
        dialect::forced_opening,
        super::super::SPEC.minimal_effort,
    )
}

/// The Inkling 2 family, as a [`Family`].
pub struct Inkling2;

/// The Inkling 2 family entry for the next registry round.
pub static INKLING2: Inkling2 = Inkling2;

impl Family for Inkling2 {
    type Parser = Inkling2Parser;

    fn claims(&self, arch: Option<&str>, _template: Option<&str>, _protocol: Option<&str>) -> Claim {
        if arch == Some("inkling2") {
            Claim::Named
        } else {
            Claim::No
        }
    }

    fn spec(&self) -> &'static DialectSpec {
        &super::super::SPEC
    }

    fn parser(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self::Parser {
        Inkling2Parser::new(thinking, tools, stream_tools)
    }

    fn effort_level(level: &str) -> Result<String, String> {
        effort_hook(level)
    }

    fn render_model(&self, tok: &'static Bpe, sections: &BTreeMap<String, Vec<u8>>) -> Option<RenderModel> {
        template_of(sections).and_then(|source| render_model(tok, source))
    }

    fn shape_model(
        &self,
        sections: &BTreeMap<String, Vec<u8>>,
        settings: KitSettings,
    ) -> Result<ShapeModel<Bpe, Self::Parser>, KitError> {
        shape_model(sections, settings)
    }

    fn video_text(times: &[f64], rows: usize) -> String {
        flowtilla_engine::basalt::vision::prompt::no_video_text(times, rows)
    }

    fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
        inkling2_literal_tags(controls)
    }

    fn forced_opening(name: Option<&str>) -> String {
        dialect::forced_opening(name)
    }
}

fn inkling2_literal_tags(controls: &[&str]) -> Vec<(String, char)> {
    dialect::literal_tags(controls)
}

#[must_use]
pub fn media() -> MediaDialect {
    MediaDialect::of(
        &super::super::SPEC,
        flowtilla_engine::basalt::vision::prompt::no_video_text,
        None,
    )
}

/// Map an effort through `serve/models/inkling2.py::Inkling2.effort_level`.
///
/// # Errors
/// Never returns an error.
pub fn effort_hook(level: &str) -> Result<String, String> {
    let input = if !level.is_empty() && level.bytes().all(|b| b.is_ascii_digit()) {
        level
            .parse::<i64>()
            .map_or_else(|_| EffortInput::Str(level.to_string()), EffortInput::Int)
    } else {
        EffortInput::Str(level.to_string())
    };
    Ok(match dialect::effort_level(&input) {
        Value::Number(number) => number.to_string(),
        Value::String(text) => text,
        Value::Null | Value::Bool(_) | Value::Array(_) | Value::Object(_) => String::new(),
    })
}

#[must_use]
pub fn caps_json() -> Map<String, Value> {
    flowtilla_engine::basalt::render::caps_json(&dialect::CAPS)
}

fn python_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(value) => value.as_f64().is_some_and(|number| number != 0.0),
        Value::String(value) => !value.is_empty(),
        Value::Array(value) => !value.is_empty(),
        Value::Object(value) => !value.is_empty(),
    }
}

#[must_use]
pub fn name_results(messages: &Value) -> Value {
    let Some(messages) = messages.as_array() else {
        return messages.clone();
    };
    let mut out = Vec::with_capacity(messages.len());
    let mut calls: Vec<Value> = Vec::new();
    let mut n = 0usize;
    for message in messages {
        let mut message = message.clone();
        if message.get("role").and_then(Value::as_str) == Some("tool") {
            let missing_name = !message.get("name").is_some_and(python_truthy);
            let missing_id = !message.get("tool_call_id").is_some_and(python_truthy);
            if missing_name && missing_id && n < calls.len() {
                let name = calls[n]
                    .get("function")
                    .and_then(|function| function.get("name"))
                    .and_then(Value::as_str)
                    .filter(|name| !name.is_empty());
                if let Some(name) = name {
                    if let Some(object) = message.as_object_mut() {
                        object.insert("name".to_string(), Value::String(name.to_string()));
                    }
                }
            }
            n += 1;
        } else {
            calls = if message.get("role").and_then(Value::as_str) == Some("assistant") {
                message
                    .get("tool_calls")
                    .filter(|value| python_truthy(value))
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            n = 0;
        }
        out.push(message);
    }
    Value::Array(out)
}

/// Render through `serve/models/inkling2.py::Inkling2.template`.
///
/// # Errors
/// Maps the Inkling 2 template's request failures to 400 and other failures to 500.
pub fn render(
    model: &RenderModel,
    template: &ChatTemplate,
    messages: &Value,
    tools: Option<&Value>,
    thinking: bool,
    effort: Option<&str>,
    preserve: Option<bool>,
) -> Result<Rendered, EngineError> {
    let kwargs = render_kwargs(thinking, effort, preserve);
    let (render_messages, render_tools, changed) =
        flowtilla_engine::basalt::render::marked_messages(messages, tools, &model.literal_tags);
    let render_messages = name_results(&render_messages);
    kit::jinja_render(
        template,
        &render_messages,
        render_tools.as_ref(),
        &kwargs,
        changed,
        &model.literal_tags,
    )
}

fn render_kwargs(thinking: bool, effort: Option<&str>, preserve: Option<bool>) -> Map<String, Value> {
    let mut kwargs = Map::new();
    if !thinking {
        kwargs.insert("enable_thinking".to_string(), json!(false));
    }
    if let Some(eff) = effort {
        let numeric = !eff.is_empty() && eff.bytes().all(|b| b.is_ascii_digit() || b == b'.');
        let value = if numeric {
            eff.parse::<f64>().map_or_else(|_| json!(eff), |number| json!(number))
        } else {
            json!(eff)
        };
        kwargs.insert("reasoning_effort".to_string(), value);
    }
    if let Some(preserve) = preserve {
        kwargs.insert("preserve_reasoning".to_string(), json!(preserve));
    }
    dialect::template_kwargs(&kwargs)
}

impl ShapeParser for Inkling2Parser {
    fn feed(&mut self, delta: &str, _final_: bool) -> Vec<Event> {
        Inkling2Parser::feed(self, delta)
    }

    fn finish(&mut self) -> Vec<Event> {
        Inkling2Parser::finish(self)
    }

    fn state(&self) -> PState {
        match Inkling2Parser::state(self) {
            BlockState::Between => PState::Between,
            BlockState::Reasoning => PState::Reasoning,
            BlockState::Content => PState::Content,
            BlockState::Call => PState::Call,
            BlockState::Name => PState::Header,
            BlockState::LiteralCall => PState::LiteralCall,
        }
    }

    fn buf(&mut self) -> &str {
        Inkling2Parser::buf(self)
    }

    fn ends_in_a_quote(&self) -> bool {
        false
    }
}
