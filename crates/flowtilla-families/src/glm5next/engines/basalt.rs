use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::glm5next::dialect::{self, GlmParser};
use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::basalt::vision::prompt::MediaDialect;
use flowtilla_engine::family::{Claim, DialectSpec, Family, KitError, KitSettings, RenderInput, Rendered, Renderer};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::shaping::{ShapeDialect, ShapeModel, ShapeParser};
use flowtilla_models::bpe::Bpe;
use flowtilla_models::jinja::ChatTemplate;
use flowtilla_models::literals::control_literals;
use flowtilla_models::parse::Event;
use serde_json::Value;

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
        caps: crate::kit::plain_shape_caps(),
        thinking_loop_tokens: settings.thinking_loop_tokens,
        reasoning_budget_tokens: settings.reasoning_budget_tokens.filter(|&n| n > 0),
        answer_room: settings.answer_room,
        grammar_engine: settings.grammar_engine,
        grammar_bans_thinking: false,
        minimal_off: !super::super::SPEC.minimal_effort,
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
    dialect::effort_level(&crate::kit::effort_input(level))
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
    let kwargs = crate::glm5next::dialect::template_kwargs(&crate::kit::template_kwargs_of(thinking, effort, preserve));
    crate::kit::render_with(model, template, messages, tools, &kwargs)
}

impl ShapeParser for GlmParser {
    fn feed(&mut self, delta: &str, _final_: bool) -> Vec<Event> {
        GlmParser::feed(self, delta)
    }

    fn finish(&mut self) -> Vec<Event> {
        GlmParser::finish(self)
    }

    fn state(&self) -> flowtilla_engine::shaping::PState {
        crate::kit::pstate(GlmParser::state(self))
    }

    fn buf(&mut self) -> &str {
        GlmParser::buf(self)
    }

    fn ends_in_a_quote(&self) -> bool {
        false
    }
}
