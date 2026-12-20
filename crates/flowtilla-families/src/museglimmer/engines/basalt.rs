use std::collections::{BTreeMap, HashMap};

use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::basalt::vision::prompt::MediaDialect;
use flowtilla_engine::family::{Claim, DialectSpec, Family, KitError, KitSettings};
use flowtilla_engine::shaping::{ShapeCaps, ShapeDialect, ShapeModel};
use flowtilla_models::bpe::Bpe;
use flowtilla_models::museglimmer_dialect::GlimmerParser;
use serde_json::Value;

use crate::kit::{stop_ids_of, template_of, tokenizer_of};

pub use super::super::MUSEGLIMMER_STOP_TEXTS;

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
        flowtilla_engine::basalt::render::museglimmer::render_model(tok, template)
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
