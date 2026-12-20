//! Shared test-support renderers for the engine tests that build a
//! [`RenderModel`] by hand: the small [`Renderer`] impls behind the old
//! `RenderTemplate` variants, over the engine's per-family render fns.
//! `media()` answers the engine's `basalt::vision::prompt` constants and
//! `joins_text`/`source` answer as the families crate's renderers do.

use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::basalt::vision::prompt::MediaDialect;
use flowtilla_engine::family::{RenderInput, Rendered, Renderer};
use flowtilla_engine::outcome::EngineError;
use flowtilla_models::bpe::Bpe;
use flowtilla_models::jinja::ChatTemplate;

/// The Qwen4 family's renderer, from the families crate.
pub use flowtilla_families::qwen4::engines::basalt::Qwen4Renderer;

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
        flowtilla_families::qwen::engines::basalt::render(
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

/// The `DeepSeek41` family's renderer, from the families crate.
pub use flowtilla_families::deepseek41::engines::basalt::DeepSeek41Renderer;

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

/// The `DeepSeek41` chat render of one model, built by the families crate's
/// `render_model`.
#[must_use]
pub fn deepseek41_model(tok: &'static Bpe) -> RenderModel {
    flowtilla_families::deepseek41::engines::basalt::render_model(tok)
}

// Keep every constructor whole in each including test, as the shared
// `render_models.rs` helpers are kept whole with `const _` namings.
const _: fn() -> Qwen4Renderer = Qwen4Renderer::new;
const _: DeepSeek41Renderer = DeepSeek41Renderer;
const _: fn(ChatTemplate) -> JinjaRenderer = JinjaRenderer::new;
const _: fn(ChatTemplate) -> Gemma4Renderer = Gemma4Renderer::new;
const _: fn(ChatTemplate) -> MuseGlimmerRenderer = MuseGlimmerRenderer::new;
const _: fn(&'static Bpe) -> RenderModel = deepseek41_model;
