use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::basalt::vision::prompt::MediaDialect;
use flowtilla_engine::family::{Claim, DialectSpec, Family, KitError, KitSettings, RenderInput, Rendered, Renderer};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::shaping::{ShapeCaps, ShapeDialect, ShapeModel};
use flowtilla_models::bpe::Bpe;
use flowtilla_models::deepseek41_dialect::{self, DeepseekParser};
use flowtilla_models::literals::control_literals;
use serde_json::Value;

use crate::kit::{stop_ids_of, tokenizer_of};

pub use super::super::DEEPSEEK41_STOP_TEXTS;

/// The `DeepSeek41` family's prompt renderer: MF2's `DeepseekTemplate`, which
/// carries no state.
#[derive(Debug)]
pub struct DeepSeek41Renderer;

impl Renderer for DeepSeek41Renderer {
    fn media(&self) -> MediaDialect {
        media()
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
        renderer: Arc::new(DeepSeek41Renderer),
        tok,
        no_think_lead: deepseek41_dialect::NOTHINK_LEAD.to_string(),
        forced_opening: deepseek41_dialect::forced_opening,
        // Python's default; the config cannot set it yet.
        fit_max_tokens: false,
        effort_level: flowtilla_engine::basalt::render::deepseek41::effort_level,
        minimal_off: true,
        literal_tags: deepseek41_dialect::literal_tags(&refs),
        caps: flowtilla_engine::basalt::render::deepseek41::caps_json(),
    }
}

/// Build the DeepSeek-V4.1 shaping kit of one configured model from its
/// pack's tokenizer sections: the `ShapeModel<Bpe, DeepseekParser>` the
/// `DeepSeek41` dialect shapes with (`basalt @ 0db0a4faa,
/// serve/models/deepseek41.py` 237-268: the `DeepseekParser` of its
/// `parser` (264-265), its `(EOS,)` `stop_texts` (256), its
/// `forced_call_ends_reply` (258) and `nothink_lead` (259), and NO
/// `marked_controls` of its own - the base class's empty tuple
/// (`serve/models/__init__.py` 35) - so `Service.marks`
/// (`serve/service.py` 136-147) is empty for every `DeepSeek41` model).
///
/// The one leak is the same as [`crate::qwen4::engines::basalt::shape_model`]'s: ONE per configured
/// model at start-up, reused for every request and reload.
///
/// # Errors
///
/// The refusals of [`crate::qwen::engines::basalt::shape_model`]: the Qwen kit's, minus its own
/// dialect's words - the `DeepSeek41` dialect reads no marked tag either, and
/// the pre check is the dialect's call (`dialect_for`, `PK3a`: the arch
/// `deepseek41` decides), not this kit's - every pre the tokenizer builds is
/// a `DeepSeek41` pre here, exactly as every pre is a Qwen pre there.
pub fn shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, DeepseekParser>, KitError> {
    let (tok, _pre) = tokenizer_of(tokenizer)?;
    let stop_ids = stop_ids_of(tok, &DEEPSEEK41_STOP_TEXTS)?;

    Ok(ShapeModel {
        tok,
        // The DeepSeek41 dialect's values from its spec, with these stop ids.
        dialect: ShapeDialect::of(&super::super::SPEC, stop_ids),
        // The DeepSeek41 dialect marks nothing: `marked_controls` is the
        // base class's empty tuple (serve/models/__init__.py 35), so
        // `Service.marks` (serve/service.py 136-147) is empty.
        marks: HashMap::new(),
        // The model's parser factory, `DeepSeek41.parser`
        // (serve/models/deepseek41.py 264-265): the `DeepseekParser`.
        parser: DeepseekParser::new,
        caps: ShapeCaps {
            // The Basalt wire engine takes `stop_soon` (S1897); the
            // per-request grammar flag is overwritten by the sink mapping
            // (S1767).
            soft_stops: true,
            // `ban_allowed` is irrelevant here too: the DeepSeek41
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

/// The `DeepSeek41` family's media values, from its spec.
#[must_use]
pub fn media() -> MediaDialect {
    MediaDialect::of(&super::super::SPEC, DeepSeek41::video_text, None)
}

/// The `DeepSeek41` family, as a [`Family`].
pub struct DeepSeek41;

/// The `DeepSeek41` family entry in the registry.
pub static DEEPSEEK41: DeepSeek41 = DeepSeek41;

impl Family for DeepSeek41 {
    type Parser = DeepseekParser;

    fn spec(&self) -> &'static DialectSpec {
        &super::super::SPEC
    }

    fn claims(&self, arch: Option<&str>, _template: Option<&str>, _protocol: Option<&str>) -> Claim {
        if arch == Some("deepseek41") {
            Claim::Named
        } else {
            Claim::No
        }
    }

    fn parser(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self::Parser {
        DeepseekParser::new(thinking, tools, stream_tools)
    }

    fn render_model(&self, tok: &'static Bpe, _sections: &BTreeMap<String, Vec<u8>>) -> Option<RenderModel> {
        Some(render_model(tok))
    }

    fn effort_level(level: &str) -> Result<String, String> {
        flowtilla_engine::basalt::render::deepseek41::effort_level(level)
    }

    fn shape_model(
        &self,
        sections: &BTreeMap<String, Vec<u8>>,
        settings: KitSettings,
    ) -> Result<ShapeModel<Bpe, Self::Parser>, KitError> {
        crate::deepseek41::engines::basalt::shape_model(sections, settings)
    }

    fn forced_opening(name: Option<&str>) -> String {
        flowtilla_models::deepseek41_dialect::forced_opening(name)
    }

    fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
        flowtilla_models::deepseek41_dialect::literal_tags(controls)
    }

    fn video_text(_times: &[f64], _rows: usize) -> String {
        String::new()
    }
}
