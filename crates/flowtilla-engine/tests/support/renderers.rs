//! Shared test-support renderers for the engine tests that build a
//! [`RenderModel`] by hand: the small [`Renderer`] impls behind the old
//! `RenderTemplate` variants, over the engine's per-family render fns.
//! `media()` answers the engine's `basalt::vision::prompt` constants and
//! `joins_text`/`source` answer as the families crate's renderers do.

use std::sync::Arc;

use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::basalt::vision::prompt::MediaDialect;
use flowtilla_engine::family::{RenderInput, Rendered, Renderer};
use flowtilla_engine::outcome::EngineError;
use flowtilla_models::bpe::Bpe;
use flowtilla_models::deepseek41_dialect;
use flowtilla_models::jinja::ChatTemplate;
use flowtilla_models::literals::control_literals;
use flowtilla_models::qwen4_encoding::EncodeOptions;

/// The Qwen4 family's renderer: the segment encoder's keyword options.
#[derive(Debug)]
pub struct Qwen4Renderer {
    base: EncodeOptions,
}

impl Qwen4Renderer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            base: EncodeOptions::default(),
        }
    }
}

impl Default for Qwen4Renderer {
    fn default() -> Self {
        Self::new()
    }
}

impl Renderer for Qwen4Renderer {
    fn media(&self) -> MediaDialect {
        crate::dialects::QWEN4
    }

    fn joins_text(&self) -> bool {
        false
    }

    fn source(&self) -> &'static str {
        "qwen4 encoder (serve/models/qwen4_encoding.py)"
    }

    fn render(&self, model: &RenderModel, input: &RenderInput<'_>) -> Result<Rendered, EngineError> {
        flowtilla_engine::basalt::render::qwen4::render(
            model,
            &self.base,
            input.messages,
            input.tools,
            input.thinking,
            input.effort,
            input.preserve,
        )
    }
}

/// The Qwen family's renderer: the pack's compiled Jinja template.
#[derive(Debug)]
pub struct JinjaRenderer {
    template: ChatTemplate,
}

impl JinjaRenderer {
    #[must_use]
    pub fn new(template: ChatTemplate) -> Self {
        Self { template }
    }
}

impl Renderer for JinjaRenderer {
    fn media(&self) -> MediaDialect {
        crate::dialects::QWEN
    }

    fn source(&self) -> &str {
        self.template.source()
    }

    fn render(&self, model: &RenderModel, input: &RenderInput<'_>) -> Result<Rendered, EngineError> {
        flowtilla_engine::basalt::render::qwen::render(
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

/// The `DeepSeek41` family's renderer: MF2's `DeepseekTemplate`, which
/// carries no state.
#[derive(Debug)]
pub struct DeepSeek41Renderer;

impl Renderer for DeepSeek41Renderer {
    fn media(&self) -> MediaDialect {
        crate::dialects::DEEPSEEK41
    }

    fn source(&self) -> &'static str {
        "deepseek41 encoder (serve/models/deepseek41_encoding.py)"
    }

    fn render(&self, model: &RenderModel, input: &RenderInput<'_>) -> Result<Rendered, EngineError> {
        flowtilla_engine::basalt::render::deepseek41::render(
            model,
            input.messages,
            input.tools,
            input.thinking,
            input.effort,
            input.preserve,
        )
    }
}

/// The Gemma 4 family's renderer: the pack's compiled Jinja template
/// behind the dialect's `_Renderer`.
#[derive(Debug)]
pub struct Gemma4Renderer {
    template: ChatTemplate,
}

impl Gemma4Renderer {
    #[must_use]
    pub fn new(template: ChatTemplate) -> Self {
        Self { template }
    }
}

impl Renderer for Gemma4Renderer {
    fn media(&self) -> MediaDialect {
        crate::dialects::GEMMA4
    }

    fn source(&self) -> &str {
        self.template.source()
    }

    fn render(&self, model: &RenderModel, input: &RenderInput<'_>) -> Result<Rendered, EngineError> {
        flowtilla_engine::basalt::render::gemma4::render(
            model,
            &self.template,
            input.messages,
            input.tools,
            input.thinking,
            input.preserve,
        )
    }
}

/// The Muse Glimmer family's renderer: the pack's compiled Jinja
/// template behind the dialect's `_Renderer`.
#[derive(Debug)]
pub struct MuseGlimmerRenderer {
    template: ChatTemplate,
}

impl MuseGlimmerRenderer {
    #[must_use]
    pub fn new(template: ChatTemplate) -> Self {
        Self { template }
    }
}

impl Renderer for MuseGlimmerRenderer {
    fn media(&self) -> MediaDialect {
        crate::dialects::MUSEGLIMMER
    }

    fn source(&self) -> &str {
        self.template.source()
    }

    fn render(&self, model: &RenderModel, input: &RenderInput<'_>) -> Result<Rendered, EngineError> {
        flowtilla_engine::basalt::render::museglimmer::render(
            model,
            &self.template,
            input.messages,
            input.tools,
            input.thinking,
            input.effort,
            &flowtilla_engine::basalt::render::museglimmer::utc_today(),
        )
    }
}

/// The `DeepSeek41` chat render of one model, as the engine's old
/// `deepseek41::render_model` built it (now the families crate's).
#[must_use]
pub fn deepseek41_model(tok: &'static Bpe) -> RenderModel {
    let controls = control_literals(tok);
    let refs: Vec<&str> = controls.iter().map(String::as_str).collect();
    RenderModel {
        renderer: Arc::new(DeepSeek41Renderer),
        tok,
        no_think_lead: deepseek41_dialect::NOTHINK_LEAD.to_string(),
        forced_opening: deepseek41_dialect::forced_opening,
        fit_max_tokens: false,
        effort_level: flowtilla_engine::basalt::render::deepseek41::effort_level,
        minimal_off: true,
        literal_tags: deepseek41_dialect::literal_tags(&refs),
        caps: flowtilla_engine::basalt::render::deepseek41::caps_json(),
    }
}

// Keep every constructor whole in each including test, as the shared
// `render_models.rs` helpers are kept whole with `const _` namings.
const _: fn() -> Qwen4Renderer = Qwen4Renderer::new;
const _: fn(ChatTemplate) -> JinjaRenderer = JinjaRenderer::new;
const _: fn(ChatTemplate) -> Gemma4Renderer = Gemma4Renderer::new;
const _: fn(ChatTemplate) -> MuseGlimmerRenderer = MuseGlimmerRenderer::new;
const _: fn(&'static Bpe) -> RenderModel = deepseek41_model;
