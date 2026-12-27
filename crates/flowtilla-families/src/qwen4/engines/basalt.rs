use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::qwen4::dialect::{effort_level, mark, Qwen4Parser};
use crate::qwen4::encoding::EncodeOptions;
use crate::registry::{is_qwen4_template, QWEN4_PROTOCOL};
use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::basalt::vision::prompt::MediaDialect;
use flowtilla_engine::family::{Claim, DialectSpec, Family, KitError, KitSettings, RenderInput, Rendered, Renderer};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::shaping::{ShapeCaps, ShapeDialect, ShapeModel};
use flowtilla_models::bpe::Bpe;
use flowtilla_models::effort::EffortInput;
use flowtilla_models::parse::CALL_START;
use serde_json::{Map, Value};

use crate::kit::{stop_ids_of, tokenizer_of};

pub use super::super::MARKED_TAGS;

pub use super::super::STOP_TEXTS;

/// The Qwen4 family's prompt renderer: the segment encoder's keyword options.
#[derive(Debug)]
pub struct Qwen4Renderer {
    base: EncodeOptions,
}

impl Qwen4Renderer {
    /// A renderer over the segment encoder's default keyword options.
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
        media()
    }

    fn joins_text(&self) -> bool {
        false
    }

    fn source(&self) -> &'static str {
        "qwen4 encoder (serve/models/qwen4_encoding.py)"
    }

    fn render(&self, model: &RenderModel, input: &RenderInput<'_>) -> Result<Rendered, EngineError> {
        render(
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

/// The `Qwen4` arm of the render's template match (the parent's
/// `render_text`): the segment encoder over the
/// template's own keyword options, with the request's preserve over the
/// template's own default (`serve/frontend.py::openai_to_messages` (743) +
/// `serve/models/qwen4_encoding.py::Qwen4ChatEncoder.normalize_messages` (147-151)).
///
/// # Errors
///
/// The parent's 400 `invalid_request_error` for the encoder's request errors.
pub fn render(
    _model: &RenderModel,
    base: &EncodeOptions,
    messages: &Value,
    tools: Option<&Value>,
    thinking: bool,
    effort: Option<&str>,
    preserve: Option<bool>,
) -> Result<Rendered, EngineError> {
    let rendered = crate::qwen4::encoding::render_spans(
        messages,
        tools,
        &EncodeOptions {
            add_generation_prompt: base.add_generation_prompt,
            // enable_thinking false when thinking is off, the effort
            // above; an on request names no switch.
            enable_thinking: if thinking { None } else { Some(false) },
            reasoning_effort: effort.map(str::to_string),
            // `serve/frontend.py::openai_to_messages` (743) +
            // `serve/models/qwen4_encoding.py::Qwen4ChatEncoder.normalize_messages`
            // (147-151): the request's preserve_reasoning over the
            // template's own default (None = absent).
            preserve_thinking: preserve.or(base.preserve_thinking),
        },
    )
    .map_err(|e| flowtilla_engine::basalt::render::request_error(e.to_string()))?;
    Ok((rendered.prompt, rendered.plain, rendered.cuts))
}

/// Build the qwen4 shaping kit of one configured model from its pack's
/// tokenizer sections: the `ShapeModel<Bpe, Qwen4Parser>` to hand to
/// `shaper_sinks`.
///
/// The `Bpe` is leaked ONCE here (`Box::leak`): `ShapeModel.tok` is a
/// `&'static` borrow (the Shaper borrows the tokenizer for the life of a
/// reply), and the caller builds ONE kit per configured model at start-up and
/// reuses it for every request and every model reload - a reload must reuse
/// this same reference and never call this function twice for one pack.
///
/// # Errors
///
/// [`KitError::Missing`] when a [`crate::kit::TOKENIZER_NEEDED`] section is not in the
/// map; [`KitError::BadJson`] when `tokenizer.json` is not a JSON object;
/// [`KitError::UnsupportedPre`] when the tokenizer refuses the `pre`
/// ([`flowtilla_models::bpe::BpeError::UnsupportedPre`], mapped unchanged); [`KitError::NoDialect`]
/// when the tokenizer builds the `pre` but this kit's shaping dialect is
/// qwen4 only; [`KitError::Tokenizer`] when the sections do not build a
/// `Bpe`; [`KitError::TagNotControl`] when one of [`MARKED_TAGS`] is not a
/// single control token of the pack.
pub fn shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, Qwen4Parser>, KitError> {
    let (tok, pre) = tokenizer_of(tokenizer)?;
    // This kit's dialect is qwen4 only (the `Qwen4Parser`, the qwen4 marks
    // and stop texts below): a pre the tokenizer builds but this kit cannot
    // shape gets its own refusal. Which dialect a model runs is `dialect_for`'s
    // call (`PK2`, `serve/server.py 495-498`); this kit only answers the
    // qwen4 one.
    if pre != "qwen4" {
        return Err(KitError::NoDialect(pre));
    }
    let stop_ids = stop_ids_of(tok, &STOP_TEXTS)?;

    // Service.marks (serve/service.py 136-147): every marked tag must be
    // exactly one id AND differ from its parse_special=False encoding (the
    // same bytes either way means the pack has no control token for it); the
    // id maps to the tag's mark text (Python's LITERAL_TAGS, here
    // `dialect::mark`, the MARK dict of `serve/models/qwen4.py::MARK` (19)).
    let mut marks = HashMap::new();
    for tag in MARKED_TAGS {
        let ids = tok.encode(tag, true, &[], &[]).map_err(KitError::Tokenizer)?;
        let plain = tok.encode(tag, false, &[], &[]).map_err(KitError::Tokenizer)?;
        if ids.len() != 1 || ids == plain {
            return Err(KitError::TagNotControl(tag.to_string()));
        }
        let text = mark(tag).map_or_else(|| tag.to_string(), String::from);
        marks.insert(ids[0], text);
    }

    Ok(ShapeModel {
        tok,
        // The qwen4 dialect's values from its spec, with these stop ids.
        dialect: ShapeDialect::of(&super::super::SPEC, stop_ids),
        marks,
        // The model's parser factory, `Qwen4.parser` (serve/models/qwen4.py
        // 126-127).
        parser: Qwen4Parser::new,
        forced_opening,
        caps: ShapeCaps {
            // The Basalt wire engine takes `stop_soon` (S1897); the per-request
            // grammar flag is overwritten by the sink mapping (S1767).
            soft_stops: true,
            // `ban_allowed` is irrelevant for qwen4: its `reasoning_ban` is
            // empty, so the S2241-2245 ban never asks the engine for a bias.
            ban_allowed: true,
            has_grammar: false,
        },
        // The service settings copied in (serve/service.py 274-277): the loop
        // length and answer room as they are; a 0 default budget is no
        // default (S274's `0: none`, read as none by reasoning_budget
        // S345-373).
        thinking_loop_tokens: settings.thinking_loop_tokens,
        reasoning_budget_tokens: settings.reasoning_budget_tokens.filter(|&n| n > 0),
        answer_room: settings.answer_room,
        grammar_engine: settings.grammar_engine,
        grammar_bans_thinking: crate::qwen::dialect::GRAMMAR_BANS_THINKING,
        minimal_off: true,
    })
}

/// The Qwen4 dialect's `forced_opening` (`basalt @ 0db0a4faa, serve/models/qwen.py`
/// 38-39): `CALL_START + "\n<function=" + name + ">\n"` when a single tool is
/// named (a non-empty name), `CALL_START + "\n"` otherwise.
#[must_use]
pub fn forced_opening(name: Option<&str>) -> String {
    match name.filter(|name| !name.is_empty()) {
        Some(name) => format!("{CALL_START}\n<function={name}>\n"),
        None => format!("{CALL_START}\n"),
    }
}

/// The Qwen4 dialect's `effort_level` (`basalt @ 0db0a4faa, serve/models/qwen4.py`
/// 129-133): the frontend's level as the Qwen4 template takes it; the `Err` is
/// Python's `ValueError`.
///
/// Python's `effort_kwargs` (`serve/frontend.py` 115-127) hands the dialect an
/// `int` for a value that is a run of digits 1..=100 - the number the client
/// sent, or the number's text - and the Qwen4 dialect refuses an int
/// (`serve/models/qwen4.py` 129-133) with `unknown reasoning effort {n}: use
/// none, low, medium, high or max`. Every other level is the string it is.
/// `effort_kind` (`crates/flowtilla-api/src/openai/request.rs` 2144-2151) is
/// the one helper the Anthropic, Chat Completions and Responses translations
/// all admit a digit 1..=100 through, and the engine's `ReasoningSpec::effort`
/// carries it as text, so this is the last seam that can still tell Python's
/// two types apart - and the one place a numeric effort has to be fixed for
/// all three routes at once.
///
/// # Errors
/// The Qwen4 dialect's `unknown reasoning effort` message for a numeric level.
pub fn qwen4_effort_hook(level: &str) -> Result<String, String> {
    let typed = if level.bytes().all(|b| b.is_ascii_digit()) && !level.is_empty() {
        match level.parse::<i64>() {
            Ok(number) => EffortInput::Int(number),
            Err(_) => EffortInput::Str(level.to_string()),
        }
    } else {
        EffortInput::Str(level.to_string())
    };
    effort_level(&typed)
}

/// One Qwen4 model's chat render: the dialect's six values (`basalt @
/// 0db0a4faa, serve/models/qwen4.py` 109-133, `serve/models/qwen.py` 38-39,
/// `serve/models/__init__.py` 24-38) over the model's own leaked tokenizer -
/// the [`RenderModel`] `ServedBasalt::with_render` takes (the C1a hook).
#[must_use]
pub fn render_model(tok: &'static Bpe) -> RenderModel {
    RenderModel {
        // `Qwen4Template()`: the segment encoder's default keyword options
        // (`serve/models/qwen4.py` 35-58).
        renderer: Arc::new(Qwen4Renderer {
            base: EncodeOptions::default(),
        }),
        tok,
        // `no_think_lead` "" (`serve/models/__init__.py` 26): the Qwen
        // family's lead, which Qwen4 does not set.
        no_think_lead: String::new(),
        // `forced_opening` (`serve/models/qwen.py` 38-39).
        forced_opening,
        // `fit_max_tokens` false: Python's default; the config cannot set it
        // yet.
        fit_max_tokens: false,
        // `effort_level` (`serve/models/qwen4.py` 129-133).
        effort_level: qwen4_effort_hook,
        // `minimal_off` true: `minimal_effort = False`
        // (`serve/models/__init__.py` 38), not overridden by Qwen4.
        minimal_off: true,
        literal_tags: Vec::new(),
        // The Qwen4 caps are not ported yet (no constant over MF2's values):
        // the empty map is today's answer, and the facts table carries no
        // entry for it.
        caps: Map::new(),
    }
}

/// The `Qwen4` family's media values, from its spec.
#[must_use]
pub fn media() -> MediaDialect {
    MediaDialect::of(&super::super::SPEC, Qwen4::video_text, None)
}

/// The Qwen4 family, as a [`Family`].
pub struct Qwen4;

/// The Qwen4 family entry in the registry.
pub static QWEN4: Qwen4 = Qwen4;

impl Family for Qwen4 {
    type Parser = Qwen4Parser;

    fn spec(&self) -> &'static DialectSpec {
        &super::super::SPEC
    }

    fn claims(&self, arch: Option<&str>, template: Option<&str>, protocol: Option<&str>) -> Claim {
        match arch {
            None | Some("qwen4exp" | "qwen35" | "qwen35moe") => {}
            Some(_) => return Claim::No,
        }
        if protocol == Some(QWEN4_PROTOCOL) || template.is_some_and(is_qwen4_template) {
            Claim::Qwen4
        } else {
            Claim::No
        }
    }

    fn parser(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self::Parser {
        Qwen4Parser::new(thinking, tools, stream_tools)
    }

    fn render_model(&self, tok: &'static Bpe, _sections: &BTreeMap<String, Vec<u8>>) -> Option<RenderModel> {
        Some(render_model(tok))
    }

    fn effort_level(level: &str) -> Result<String, String> {
        qwen4_effort_hook(level)
    }

    fn shape_model(
        &self,
        sections: &BTreeMap<String, Vec<u8>>,
        settings: KitSettings,
    ) -> Result<ShapeModel<Bpe, Self::Parser>, KitError> {
        crate::qwen4::engines::basalt::shape_model(sections, settings)
    }

    fn forced_opening(name: Option<&str>) -> String {
        forced_opening(name)
    }

    fn literal_tags(_controls: &[&str]) -> Vec<(String, char)> {
        // Python's `Qwen4` inherits `Qwen.literal_tags`, but the Qwen4 encoder
        // never reads literal tags, so the Rust answer is today's render's
        // empty list (`rust_differs`, unobservable).
        Vec::new()
    }

    fn video_text(times: &[f64], rows: usize) -> String {
        crate::qwen4::dialect::video_text(times, rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literal_tags_is_empty() {
        let tags: Vec<&str> = crate::qwen4::dialect::MARKED.iter().map(|(tag, _)| *tag).collect();
        assert_eq!(<Qwen4 as Family>::literal_tags(&tags), Vec::new());
    }
}
