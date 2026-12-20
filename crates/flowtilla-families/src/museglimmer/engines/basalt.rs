use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::basalt::vision::prompt::MediaDialect;
use flowtilla_engine::family::{Claim, DialectSpec, Family, KitError, KitSettings, RenderInput, Rendered, Renderer};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::shaping::{ShapeCaps, ShapeDialect, ShapeModel};
use flowtilla_models::bpe::Bpe;
use flowtilla_models::jinja::ChatTemplate;
use flowtilla_models::literals::control_literals;
use flowtilla_models::museglimmer_dialect::{self, GlimmerParser};
use serde_json::Value;

use crate::kit::{stop_ids_of, template_of, tokenizer_of};

pub use super::super::MUSEGLIMMER_STOP_TEXTS;

/// The Muse Glimmer family's prompt renderer: the pack's compiled Jinja
/// template behind the dialect's `_Renderer`.
#[derive(Debug)]
pub struct MuseGlimmerRenderer {
    template: ChatTemplate,
}

impl Renderer for MuseGlimmerRenderer {
    fn media(&self) -> MediaDialect {
        media()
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

/// Build the Muse Glimmer chat render of one model: the pack's Jinja chat
/// template (basalt @ v0.10.0, serve/models/museglimmer.py 274-275: `template`
/// hands back the pack's template behind `_Renderer`) over the model's own
/// leaked tokenizer, with the dialect's values - `no_think_lead` "" (the base
/// dialect's, serve/models/__init__.py 26; the dialect does not override it),
/// `forced_opening` (291-295), the `effort_hook`, `minimal_off` true (the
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
        renderer: Arc::new(MuseGlimmerRenderer { template }),
        tok,
        no_think_lead: String::new(),
        forced_opening: museglimmer_dialect::forced_opening,
        // Python's default; the config cannot set it yet.
        fit_max_tokens: false,
        effort_level: flowtilla_engine::basalt::render::museglimmer::effort_hook,
        minimal_off: true,
        literal_tags: museglimmer_dialect::literal_tags(&refs),
        caps: flowtilla_engine::basalt::render::museglimmer::caps_json(),
    })
}

/// Build the Muse Glimmer shaping kit of one configured model from its
/// pack's tokenizer sections: the `ShapeModel<Bpe, GlimmerParser>` the
/// `MuseGlimmer` dialect shapes with (`basalt @ v0.10.0,
/// serve/models/museglimmer.py` 237-243: the `GlimmerParser` of its
/// `parser`, its `(EOT, END_TEXT)` `stop_texts` (239), and NO
/// `marked_controls` of its own - the base class's empty tuple
/// (`serve/models/__init__.py` 35) - so `Service.marks`
/// (`serve/service.py` 136-147) is empty for every `MuseGlimmer` model).
///
/// The one leak is the same as [`crate::qwen4::engines::basalt::shape_model`]'s: ONE per configured
/// model at start-up, reused for every request and reload.
///
/// # Errors
///
/// The refusals of [`crate::qwen::engines::basalt::shape_model`]: the Qwen kit's, minus its own
/// dialect's words - the `MuseGlimmer` dialect reads no marked tag either, and
/// the pre check is the dialect's call (`dialect_for`, `PK3a`: the arch
/// `museglimmer` decides), not this kit's - every pre the tokenizer builds is
/// a `MuseGlimmer` pre here, exactly as every pre is a Qwen pre there.
pub fn shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, GlimmerParser>, KitError> {
    let (tok, _pre) = tokenizer_of(tokenizer)?;
    let stop_ids = stop_ids_of(tok, &MUSEGLIMMER_STOP_TEXTS)?;

    Ok(ShapeModel {
        tok,
        // The MuseGlimmer dialect's values from its spec, with these stop ids.
        dialect: ShapeDialect::of(&super::super::SPEC, stop_ids),
        // The MuseGlimmer dialect marks nothing: `marked_controls` is the
        // class's empty tuple (serve/models/__init__.py 35), so
        // `Service.marks` (serve/service.py 136-147) is empty.
        marks: HashMap::new(),
        // The model's parser factory, `MuseGlimmer.parser`
        // (serve/models/museglimmer.py 237-243): the `GlimmerParser`.
        parser: GlimmerParser::new,
        caps: ShapeCaps {
            // The Basalt wire engine takes `stop_soon` (S1897); the
            // per-request grammar flag is overwritten by the sink mapping
            // (S1767).
            soft_stops: true,
            // `ban_allowed` is irrelevant here too: the MuseGlimmer
            // dialect's `reasoning_ban` is empty (the base class,
            // serve/models/__init__.py 24), so the S2241-2245 ban never
            // asks the engine for a bias.
            ban_allowed: true,
            has_grammar: false,
        },
        // The service settings copied in (serve/service.py 274-277), as in
        // [`crate::qwen4::engines::basalt::shape_model`].
        thinking_loop_tokens: settings.thinking_loop_tokens,
        reasoning_budget_tokens: settings.reasoning_budget_tokens.filter(|&n| n > 0),
        answer_room: settings.answer_room,
    })
}

/// The `MuseGlimmer` family's media values, from its spec.
#[must_use]
pub fn media() -> MediaDialect {
    MediaDialect::of(
        &super::super::SPEC,
        MuseGlimmer::video_text,
        Some((
            flowtilla_models::museglimmer_dialect::IMAGE_START,
            flowtilla_models::museglimmer_dialect::IMAGE_END,
        )),
    )
}

/// The Muse Glimmer family, as a [`Family`].
pub struct MuseGlimmer;

/// The Muse Glimmer family entry in the registry.
pub static MUSEGLIMMER: MuseGlimmer = MuseGlimmer;

impl Family for MuseGlimmer {
    type Parser = GlimmerParser;

    fn spec(&self) -> &'static DialectSpec {
        &super::super::SPEC
    }

    fn claims(&self, arch: Option<&str>, _template: Option<&str>, _protocol: Option<&str>) -> Claim {
        if arch == Some("museglimmer") {
            Claim::Named
        } else {
            Claim::No
        }
    }

    fn parser(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self::Parser {
        GlimmerParser::new(thinking, tools, stream_tools)
    }

    fn render_model(&self, tok: &'static Bpe, sections: &BTreeMap<String, Vec<u8>>) -> Option<RenderModel> {
        let template = template_of(sections)?;
        render_model(tok, template)
    }

    fn effort_level(level: &str) -> Result<String, String> {
        flowtilla_engine::basalt::render::museglimmer::effort_hook(level)
    }

    fn shape_model(
        &self,
        sections: &BTreeMap<String, Vec<u8>>,
        settings: KitSettings,
    ) -> Result<ShapeModel<Bpe, Self::Parser>, KitError> {
        crate::museglimmer::engines::basalt::shape_model(sections, settings)
    }

    fn forced_opening(name: Option<&str>) -> String {
        flowtilla_models::museglimmer_dialect::forced_opening(name)
    }

    fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
        flowtilla_models::museglimmer_dialect::literal_tags(controls)
    }

    fn video_text(times: &[f64], rows: usize) -> String {
        flowtilla_models::museglimmer_dialect::video_text(times, rows)
    }
}
