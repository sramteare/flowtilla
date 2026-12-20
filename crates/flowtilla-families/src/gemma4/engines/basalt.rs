use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::basalt::vision::prompt::MediaDialect;
use flowtilla_engine::family::{Claim, DialectSpec, Family, KitError, KitSettings, RenderInput, Rendered, Renderer};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::shaping::{ShapeCaps, ShapeDialect, ShapeModel};
use flowtilla_models::bpe::Bpe;
use flowtilla_models::gemma4_dialect::{self, Gemma4Parser};
use flowtilla_models::jinja::ChatTemplate;
use flowtilla_models::literals::control_literals;
use serde_json::Value;

use crate::kit::{stop_ids_of, template_of, tokenizer_of};

pub use super::super::GEMMA4_STOP_TEXTS;

/// The Gemma 4 family's prompt renderer: the pack's compiled Jinja template
/// behind the dialect's `_Renderer`.
#[derive(Debug)]
pub struct Gemma4Renderer {
    template: ChatTemplate,
}

impl Renderer for Gemma4Renderer {
    fn media(&self) -> MediaDialect {
        media()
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

/// Build the `Gemma4` chat render of one model: the pack's own Jinja template
/// behind the dialect's `_Renderer` (basalt @ 0db0a4faa, serve/models/gemma4.py
/// 416-417: `template` hands back a `_Renderer` over the source) over the
/// model's own leaked tokenizer, with the dialect's values - `nothink_lead` ""
/// (the base class), `forced_opening` (427-428), the identity `effort_level`
/// (401-404), `minimal_off` true (the base `minimal_effort = False`,
/// serve/models/__init__.py 38, not overridden) and the own-token-aware literal
/// tags (422-425) over the tokenizer's control literals.
///
/// A template that does not compile gets no render, as the Qwen family's Jinja
/// render does (the server's `basalt_kit` builds it the same way): Python's
/// `frontend.ChatTemplate(source)` compiles at the same point.
#[must_use]
pub fn render_model(tok: &'static Bpe, template_source: &str) -> Option<RenderModel> {
    let template = ChatTemplate::new(template_source).ok()?;
    // serve/service.py 181: `self._literals = dialect.literal_tags(
    // control_literals(tok))`.
    let controls = control_literals(tok);
    let refs: Vec<&str> = controls.iter().map(String::as_str).collect();
    Some(RenderModel {
        renderer: Arc::new(Gemma4Renderer { template }),
        tok,
        // `nothink_lead` "" (`serve/models/__init__.py` 26): the base class's,
        // which Gemma4 does not set.
        no_think_lead: String::new(),
        // `forced_opening` (`serve/models/gemma4.py` 427-428).
        forced_opening: gemma4_dialect::forced_opening,
        // Python's default; the config cannot set it yet.
        fit_max_tokens: false,
        effort_level: flowtilla_engine::basalt::render::gemma4::effort_level,
        minimal_off: true,
        literal_tags: gemma4_dialect::literal_tags(&refs),
        caps: flowtilla_engine::basalt::render::gemma4::caps_json(),
    })
}

/// Build the Gemma 4 shaping kit of one configured model from its pack's
/// tokenizer sections: the `ShapeModel<Bpe, Gemma4Parser>` the `Gemma4`
/// dialect shapes with (`basalt @ 0db0a4faa, serve/models/gemma4.py`
/// 388-420: the `Gemma4Parser` of its `parser` (419-420), its
/// `(END_TURN, EOS, RESPONSE)` `stop_texts` (390), its `call_newlines` 0
/// (392), and NO `marked_controls` of its own - the base class's empty tuple
/// (`serve/models/__init__.py` 35) - so `Service.marks` (`serve/service.py`
/// 136-147) is empty for every `Gemma4` model).
///
/// The one leak is the same as [`crate::qwen4::engines::basalt::shape_model`]'s: ONE per configured
/// model at start-up, reused for every request and reload.
///
/// # Errors
///
/// The refusals of [`crate::qwen::engines::basalt::shape_model`]: the Qwen kit's, minus its own
/// dialect's words - the `Gemma4` dialect reads no marked tag either, and the
/// pre check is the dialect's call (`dialect_for`, P4: the arch `gemma4`
/// decides), not this kit's - every pre the tokenizer builds is a `Gemma4`
/// pre here, exactly as every pre is a Qwen pre there. (The `gemma4` pack's
/// own pre - the Python's `SentencePiece` path, `tools/tokenizer.py` 88 - is
/// the tokenizer port's refusal, [`KitError::UnsupportedPre`], until that
/// path lands.)
pub fn shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, Gemma4Parser>, KitError> {
    let (tok, _pre) = tokenizer_of(tokenizer)?;
    let stop_ids = stop_ids_of(tok, &GEMMA4_STOP_TEXTS)?;

    Ok(ShapeModel {
        tok,
        // The Gemma4 dialect's values from its spec, with these stop ids.
        dialect: ShapeDialect::of(&super::super::SPEC, stop_ids),
        // The Gemma4 dialect marks nothing: `marked_controls` is the base
        // class's empty tuple (serve/models/__init__.py 35), so
        // `Service.marks` (serve/service.py 136-147) is empty.
        marks: HashMap::new(),
        // The model's parser factory, `Gemma4.parser`
        // (serve/models/gemma4.py 419-420): the `Gemma4Parser`.
        parser: Gemma4Parser::new,
        caps: ShapeCaps {
            // The Basalt wire engine takes `stop_soon` (S1897); the
            // per-request grammar flag is overwritten by the sink mapping
            // (S1767).
            soft_stops: true,
            // `ban_allowed` is irrelevant here too: the Gemma4 dialect's
            // `reasoning_ban` is empty (the base class,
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

/// The `Gemma4` family's media values, from its spec.
#[must_use]
pub fn media() -> MediaDialect {
    MediaDialect::of(&super::super::SPEC, Gemma4::video_text, None)
}

/// The Gemma 4 family, as a [`Family`].
pub struct Gemma4;

/// The Gemma 4 family entry in the registry.
pub static GEMMA4: Gemma4 = Gemma4;

impl Family for Gemma4 {
    type Parser = Gemma4Parser;

    fn spec(&self) -> &'static DialectSpec {
        &super::super::SPEC
    }

    fn claims(&self, arch: Option<&str>, _template: Option<&str>, _protocol: Option<&str>) -> Claim {
        if arch == Some("gemma4") {
            Claim::Named
        } else {
            Claim::No
        }
    }

    fn parser(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self::Parser {
        Gemma4Parser::new(thinking, tools, stream_tools)
    }

    fn render_model(&self, tok: &'static Bpe, sections: &BTreeMap<String, Vec<u8>>) -> Option<RenderModel> {
        let template = template_of(sections)?;
        render_model(tok, template)
    }

    fn effort_level(level: &str) -> Result<String, String> {
        flowtilla_engine::basalt::render::gemma4::effort_level(level)
    }

    fn shape_model(
        &self,
        sections: &BTreeMap<String, Vec<u8>>,
        settings: KitSettings,
    ) -> Result<ShapeModel<Bpe, Self::Parser>, KitError> {
        crate::gemma4::engines::basalt::shape_model(sections, settings)
    }

    fn forced_opening(name: Option<&str>) -> String {
        flowtilla_models::gemma4_dialect::forced_opening(name)
    }

    fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
        flowtilla_models::gemma4_dialect::literal_tags(controls)
    }

    fn video_text(_times: &[f64], _rows: usize) -> String {
        String::new()
    }
}
