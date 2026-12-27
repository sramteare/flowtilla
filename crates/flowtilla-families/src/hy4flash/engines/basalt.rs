use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::hy4flash::dialect::{self, Hy4Parser, Tags};
use crate::hy4flash::{activate, activate_suffix, active, spec_for, SPEC};
use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::basalt::vision::prompt::MediaDialect;
use flowtilla_engine::family::{Claim, DialectSpec, Family, KitError, KitSettings, RenderInput, Rendered, Renderer};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::shaping::{PState, ShapeDialect, ShapeModel, ShapeParser};
use flowtilla_models::bpe::Bpe;
use flowtilla_models::jinja::ChatTemplate;
use flowtilla_models::literals::control_literals;
use flowtilla_models::parse::Event;
use serde_json::Value;

use crate::kit::{stop_ids_of, template_of, tokenizer_of};

#[derive(Debug)]
pub struct Hy4FlashRenderer {
    template: ChatTemplate,
    tags: Tags,
}

impl Renderer for Hy4FlashRenderer {
    fn media(&self) -> MediaDialect {
        MediaDialect::of(spec_for(&self.tags), <Hy4Flash as Family>::video_text, None)
    }

    fn source(&self) -> &str {
        ChatTemplate::source(&self.template)
    }

    fn render(&self, model: &RenderModel, input: &RenderInput<'_>) -> Result<Rendered, EngineError> {
        self::render(
            model,
            &self.template,
            input.messages,
            input.tools,
            input.thinking,
            input.effort,
            input.preserve,
        )
    }
}

#[must_use]
pub fn render_model(tok: &'static Bpe, source: &str) -> Option<RenderModel> {
    let tags = Tags::new(&dialect::suffix_of(source).ok()?);
    let template = ChatTemplate::new(source).ok()?;
    let controls = control_literals(tok);
    let refs: Vec<&str> = controls.iter().map(String::as_str).collect();
    Some(RenderModel {
        renderer: Arc::new(Hy4FlashRenderer {
            template,
            tags: tags.clone(),
        }),
        tok,
        no_think_lead: String::new(),
        forced_opening: <Hy4Flash as Family>::forced_opening,
        fit_max_tokens: false,
        effort_level: effort_hook,
        minimal_off: !SPEC.minimal_effort,
        literal_tags: dialect::literal_tags(&tags, &refs),
        caps: caps_json(),
    })
}

/// Build the shaping kit from the pack template's suffix and tokenizer sections.
///
/// Python builds the template lazily (`serve/server.py::build_model`):
/// ```text
/// template = files["chat_template.jinja"].decode("utf-8") if "chat_template.jinja" in files else \
///     (ROOT / "serve/chat_template.jinja").read_text(encoding="utf-8")
/// dialect = dialect_for(cfg.get("arch"), template, cfg.get("chat_protocol"))
/// svc = Service(engine, tok, Lazy(lambda: dialect.template(template)), ...)
/// ```
/// The tags are the template's suffix, else the official one; either is refused when
/// another suffix is already active in this process. The Rust kit uses the pack's tags
/// from start-up, where Python switches only when its first request builds the template.
///
/// # Errors
///
/// Returns a suffix activation, tokenizer, or stop-id refusal.
pub fn shape_model(
    sections: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, Hy4Parser>, KitError> {
    let activated = match template_of(sections) {
        Some(template) if dialect::suffix_of(template).is_ok() => activate(template),
        _ => activate_suffix(dialect::OFFICIAL_SUFFIX), // Python's dialect keeps its default tags until the lazy template runs
    };
    let tags = activated.map_err(KitError::NoDialect)?.clone();
    let (tok, _pre) = tokenizer_of(sections)?;
    let stop_ids = stop_ids_of(tok, &[tags.end.as_str()])?;
    Ok(ShapeModel {
        tok,
        dialect: ShapeDialect::of(spec_for(&tags), stop_ids),
        marks: HashMap::new(),
        parser: <Hy4Flash as Family>::parser,
        forced_opening: <Hy4Flash as Family>::forced_opening,
        caps: crate::kit::plain_shape_caps(),
        thinking_loop_tokens: settings.thinking_loop_tokens,
        reasoning_budget_tokens: settings.reasoning_budget_tokens.filter(|&n| n > 0),
        answer_room: settings.answer_room,
        grammar_engine: settings.grammar_engine,
        grammar_bans_thinking: false,
        minimal_off: !SPEC.minimal_effort,
    })
}

pub struct Hy4Flash;

pub static HY4FLASH: Hy4Flash = Hy4Flash;

impl Family for Hy4Flash {
    type Parser = Hy4Parser;

    fn spec(&self) -> &'static DialectSpec {
        spec_for(&active())
    }

    fn claims(&self, arch: Option<&str>, _template: Option<&str>, _protocol: Option<&str>) -> Claim {
        if matches!(arch, Some("hy4flash" | "hy_v4_flash")) {
            Claim::Named
        } else {
            Claim::No
        }
    }

    fn parser(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self::Parser {
        Hy4Parser::new(active(), thinking, tools, stream_tools)
    }

    fn render_model(&self, tok: &'static Bpe, sections: &BTreeMap<String, Vec<u8>>) -> Option<RenderModel> {
        let template = template_of(sections)?;
        activate(template).ok()?;
        crate::hy4flash::engines::basalt::render_model(tok, template)
    }

    fn shape_model(
        &self,
        sections: &BTreeMap<String, Vec<u8>>,
        settings: KitSettings,
    ) -> Result<ShapeModel<Bpe, Self::Parser>, KitError> {
        crate::hy4flash::engines::basalt::shape_model(sections, settings)
    }

    fn effort_level(level: &str) -> Result<String, String> {
        effort_hook(level)
    }

    fn forced_opening(name: Option<&str>) -> String {
        dialect::forced_opening(&active(), name)
    }

    fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
        dialect::literal_tags(&active(), controls)
    }

    fn video_text(_times: &[f64], _rows: usize) -> String {
        String::new()
    }

    fn check_pack(&self, vision: Option<&str>, meta: &Value) -> Result<(), String> {
        hy4flash_vision_check(vision, meta)
    }
}

/// Port only the first in-engine-vision refusal. The later `vision/mmproj`
/// refusal needs pack sections, which `check_pack` does not receive.
///
/// # Errors
///
/// Returns Python's refusal when a truthy vision word is not `dynamic`.
pub fn hy4flash_vision_check(mode: Option<&str>, _meta: &Value) -> Result<(), String> {
    let Some(vision) = mode.filter(|word| !word.is_empty() && *word != "off") else {
        return Ok(());
    };
    if vision != "dynamic" {
        return Err(format!(
            "this model's images are encoded in the engine: --vision dynamic, not {vision}"
        ));
    }
    Ok(())
}

/// Map an effort through `serve/models/hy4flash.py::Hy4Flash.effort_level`.
///
/// # Errors
///
/// Returns the dialect's unknown-level message.
pub fn effort_hook(level: &str) -> Result<String, String> {
    dialect::effort_level(&crate::kit::effort_input(level))
}

#[must_use]
pub fn caps_json() -> serde_json::Map<String, Value> {
    flowtilla_engine::basalt::render::caps_json(&dialect::CAPS)
}

/// Render through `serve/models/hy4flash.py::Hy4Flash.template`.
///
/// # Errors
///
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
    let kwargs = dialect::template_kwargs(&crate::kit::template_kwargs_of(thinking, effort, preserve));
    crate::kit::render_with(model, template, messages, tools, &kwargs)
}

impl ShapeParser for Hy4Parser {
    fn feed(&mut self, delta: &str, _final_: bool) -> Vec<Event> {
        Hy4Parser::feed(self, delta)
    }

    fn finish(&mut self) -> Vec<Event> {
        Hy4Parser::finish(self)
    }

    fn state(&self) -> PState {
        crate::kit::pstate(Hy4Parser::state(self))
    }

    fn buf(&mut self) -> &str {
        Hy4Parser::buf(self)
    }

    fn ends_in_a_quote(&self) -> bool {
        false
    }
}
