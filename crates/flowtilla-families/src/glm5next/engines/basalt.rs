use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::glm5next::dialect::{self, GlmParser};
use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::basalt::vision::prompt::MediaDialect;
use flowtilla_engine::family::{Claim, DialectSpec, Family, KitError, KitSettings, RenderInput, Rendered, Renderer};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::shaping::{PState, ShapeCaps, ShapeDialect, ShapeModel, ShapeParser};
use flowtilla_models::bpe::Bpe;
use flowtilla_models::effort::EffortInput;
use flowtilla_models::jinja::ChatTemplate;
use flowtilla_models::literals::control_literals;
use flowtilla_models::parse::{Event, ParserState};
use serde_json::{json, Value};

use crate::kit::{stop_ids_of, template_of, tokenizer_of};

pub use super::super::GLM5NEXT_STOP_TEXTS;

#[derive(Debug)]
pub struct Glm5NextRenderer {
    template: ChatTemplate,
}

impl Renderer for Glm5NextRenderer {
    fn media(&self) -> MediaDialect {
        media()
    }

    fn source(&self) -> &str {
        self.template.source()
    }

    fn render(&self, model: &RenderModel, input: &RenderInput<'_>) -> Result<Rendered, EngineError> {
        let RenderInput {
            messages,
            tools,
            thinking,
            effort,
            preserve,
            ..
        } = *input;
        render(model, &self.template, messages, tools, thinking, effort, preserve)
    }
}

#[must_use]
pub fn render_model(tok: &'static Bpe, source: &str) -> Option<RenderModel> {
    let template = ChatTemplate::new(source).ok()?;
    let controls = control_literals(tok);
    let refs: Vec<&str> = controls.iter().map(String::as_str).collect();
    Some(RenderModel {
        renderer: Arc::new(Glm5NextRenderer { template }),
        tok,
        no_think_lead: String::new(),
        forced_opening: dialect::forced_opening,
        fit_max_tokens: false,
        effort_level: effort_hook,
        minimal_off: !super::super::SPEC.minimal_effort,
        literal_tags: dialect::literal_tags(&refs),
        caps: caps_json(),
    })
}

/// Build the shaping kit from `serve/models/glm5next.py::Glm5Next.parser` and `::Glm5Next.stop_texts`.
///
/// # Errors
/// Returns the tokenizer or stop-id refusal from `crate::kit`.
pub fn shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, GlmParser>, KitError> {
    let (tok, _pre) = tokenizer_of(tokenizer)?;
    let stop_ids = stop_ids_of(tok, &GLM5NEXT_STOP_TEXTS)?;
    Ok(ShapeModel {
        tok,
        dialect: ShapeDialect::of(&super::super::SPEC, stop_ids),
        marks: HashMap::new(),
        parser: GlmParser::new,
        forced_opening: dialect::forced_opening,
        caps: ShapeCaps {
            soft_stops: true,
            ban_allowed: true,
            has_grammar: false,
        },
        thinking_loop_tokens: settings.thinking_loop_tokens,
        reasoning_budget_tokens: settings.reasoning_budget_tokens.filter(|&n| n > 0),
        answer_room: settings.answer_room,
    })
}

/// `media()` passes `None`: Python's base `Dialect.image_ids` emits `[pad] * rows`,
/// and the template's `emit_image()` writes the image start/end pair itself.
#[must_use]
pub fn media() -> MediaDialect {
    MediaDialect::of(&super::super::SPEC, Glm5Next::video_text, None)
}

pub struct Glm5Next;

pub static GLM5NEXT: Glm5Next = Glm5Next;

impl Family for Glm5Next {
    type Parser = GlmParser;

    fn spec(&self) -> &'static DialectSpec {
        &super::super::SPEC
    }

    fn claims(&self, arch: Option<&str>, _template: Option<&str>, _protocol: Option<&str>) -> Claim {
        if matches!(arch, Some("glm5next" | "glm5-next")) {
            Claim::Named
        } else {
            Claim::No
        }
    }

    fn parser(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self::Parser {
        GlmParser::new(thinking, tools, stream_tools)
    }

    fn render_model(&self, tok: &'static Bpe, sections: &BTreeMap<String, Vec<u8>>) -> Option<RenderModel> {
        let template = template_of(sections)?;
        render_model(tok, template)
    }

    fn effort_level(level: &str) -> Result<String, String> {
        effort_hook(level)
    }

    fn shape_model(
        &self,
        sections: &BTreeMap<String, Vec<u8>>,
        settings: KitSettings,
    ) -> Result<ShapeModel<Bpe, Self::Parser>, KitError> {
        crate::glm5next::engines::basalt::shape_model(sections, settings)
    }

    fn forced_opening(name: Option<&str>) -> String {
        crate::glm5next::dialect::forced_opening(name)
    }

    fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
        flowtilla_models::dialect_base::literal_tags(controls)
    }

    fn video_text(times: &[f64], rows: usize) -> String {
        dialect::video_text(times, rows)
    }
}

/// Map an effort through `serve/models/glm5next.py::Glm5Next.effort_level`.
///
/// # Errors
/// Returns the dialect's unknown-level message.
pub fn effort_hook(level: &str) -> Result<String, String> {
    let input = if !level.is_empty() && level.bytes().all(|b| b.is_ascii_digit()) {
        level
            .parse::<i64>()
            .map_or_else(|_| EffortInput::Str(level.to_string()), EffortInput::Int)
    } else {
        EffortInput::Str(level.to_string())
    };
    dialect::effort_level(&input)
}

#[must_use]
pub fn caps_json() -> serde_json::Map<String, Value> {
    flowtilla_engine::basalt::render::caps_json(&dialect::CAPS)
}

/// Render through `serve/models/glm5next.py::Glm5Next.template`.
///
/// # Errors
/// Maps template request failures to 400 and other template failures to 500.
pub fn render(
    model: &RenderModel,
    template: &ChatTemplate,
    messages: &Value,
    tools: Option<&Value>,
    thinking: bool,
    effort: Option<&str>,
    preserve: Option<bool>,
) -> Result<Rendered, EngineError> {
    let (render_messages, render_tools, changed) =
        flowtilla_engine::basalt::render::marked_messages(messages, tools, &model.literal_tags);
    let mut kwargs = serde_json::Map::new();
    if !thinking {
        kwargs.insert("enable_thinking".to_string(), json!(false));
    }
    if let Some(eff) = effort {
        kwargs.insert("reasoning_effort".to_string(), json!(eff));
    }
    if let Some(preserve) = preserve {
        kwargs.insert("preserve_reasoning".to_string(), json!(preserve));
    }
    let kwargs = dialect::template_kwargs(&kwargs);
    let text = template
        .render(&render_messages, render_tools.as_ref(), true, &kwargs)
        .map_err(|e| match e {
            flowtilla_models::jinja::TemplateError::Request(message) => {
                flowtilla_engine::basalt::render::request_error(message)
            }
            flowtilla_models::jinja::TemplateError::Template(message) => {
                flowtilla_engine::basalt::render::engine_error(message)
            }
        })?;
    if changed {
        let (body, plain) = flowtilla_models::literals::unmark_think_literals(&text, &model.literal_tags);
        Ok((body, plain, Vec::new()))
    } else {
        Ok((text, Vec::new(), Vec::new()))
    }
}

impl ShapeParser for GlmParser {
    fn feed(&mut self, delta: &str, _final_: bool) -> Vec<Event> {
        GlmParser::feed(self, delta)
    }

    fn finish(&mut self) -> Vec<Event> {
        GlmParser::finish(self)
    }

    fn state(&self) -> PState {
        match GlmParser::state(self) {
            ParserState::Reasoning => PState::Reasoning,
            ParserState::Content => PState::Content,
            ParserState::Call => PState::Call,
        }
    }

    fn buf(&mut self) -> &str {
        GlmParser::buf(self)
    }

    fn ends_in_a_quote(&self) -> bool {
        false
    }
}
