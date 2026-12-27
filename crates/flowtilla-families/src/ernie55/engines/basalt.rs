use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use flowtilla_engine::basalt::render::{engine_error, request_error, RenderModel};
use flowtilla_engine::basalt::vision::prompt::MediaDialect;
use flowtilla_engine::family::{Claim, DialectSpec, Family, KitError, KitSettings, RenderInput, Rendered, Renderer};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::shaping::{ShapeCaps, ShapeDialect, ShapeModel};
use flowtilla_models::bpe::Bpe;
use flowtilla_models::effort::EffortInput;
use flowtilla_models::literals::control_literals;
use serde_json::{json, Value};

use crate::ernie55::dialect::{self, Ernie55Parser, Ernie55Template, TemplateArgs, TemplateError};
use crate::kit::{stop_ids_of, tokenizer_of};

pub use super::super::ERNIE55_STOP_TEXTS;

/// The `Ernie55` family's prompt renderer: the dialect's own
/// `Ernie55Template`, which carries no state and ignores the pack's
/// template source (`uses_template_source = False`).
#[derive(Debug)]
pub struct Ernie55Renderer;

impl Renderer for Ernie55Renderer {
    fn source(&self) -> &'static str {
        Self::SOURCE
    }

    fn media(&self) -> MediaDialect {
        media()
    }

    fn render(&self, model: &RenderModel, input: &RenderInput<'_>) -> Result<Rendered, EngineError> {
        let RenderInput {
            messages,
            tools,
            thinking,
            effort,
            preserve,
            // ERNIE's `format_kwargs` is the base `{}` (no override in `serve/models/ernie55.py`).
            response_format: _,
        } = *input;
        render(model, messages, tools, thinking, effort, preserve)
    }
}

impl Ernie55Renderer {
    /// `Ernie55Template.source` (`serve/models/ernie55.py::Ernie55Template`).
    const SOURCE: &'static str = "ernie55 encoder (serve/models/ernie55.py)";
}

/// Build the `Ernie55` chat render of one model: the dialect's own renderer
/// (`serve/models/ernie55.py::Ernie55.template` hands back an
/// `Ernie55Template` and ignores the pack's source, as `DeepSeek41` does)
/// over the model's own leaked tokenizer, with the dialect's values -
/// `nothink_lead` "" (the base class), `forced_opening`
/// (`serve/models/ernie55.py::Ernie55.forced_opening`), the `high`-mapping
/// `effort_level` (`serve/models/ernie55.py::Ernie55.effort_level`),
/// `minimal_off` true (the base `minimal_effort = False`, not overridden)
/// and the own-token-aware literal tags
/// (`serve/models/ernie55.py::Ernie55.literal_tags`) over the tokenizer's
/// control literals.
#[must_use]
pub fn render_model(tok: &'static Bpe) -> RenderModel {
    // `serve/service.py::Service` builds `self._literals = dialect.literal_tags(
    // control_literals(tok))`.
    let controls = control_literals(tok);
    let refs: Vec<&str> = controls.iter().map(String::as_str).collect();
    RenderModel {
        renderer: Arc::new(Ernie55Renderer),
        tok,
        // `nothink_lead` "" (`serve/models/__init__.py::Dialect`): the base
        // class's, which Ernie55 does not set.
        no_think_lead: String::new(),
        // `forced_opening` (`serve/models/ernie55.py::Ernie55.forced_opening`).
        forced_opening: dialect::forced_opening,
        // Python's default; the config cannot set it yet.
        fit_max_tokens: false,
        effort_level,
        minimal_off: true,
        literal_tags: dialect::literal_tags(&refs),
        caps: caps_json(),
    }
}

/// Build the ERNIE 5.5 Flash shaping kit of one configured model from its
/// pack's tokenizer sections: the `ShapeModel<Bpe, Ernie55Parser>` the
/// `Ernie55` dialect shapes with (`serve/models/ernie55.py::Ernie55.parser`:
/// the `Ernie55Parser`, its `(END, MASK)` `stop_texts`
/// (`serve/models/ernie55.py::Ernie55.stop_texts`), its
/// `forced_call_ends_reply` and `call_newlines` 0, and NO
/// `marked_controls` of its own - the base class's empty tuple - so
/// `Service.marks` is empty for every `Ernie55` model).
///
/// The one leak is the same as [`crate::qwen4::engines::basalt::shape_model`]'s: ONE per configured
/// model at start-up, reused for every request and reload.
///
/// # Errors
///
/// The refusals of [`crate::qwen::engines::basalt::shape_model`]: the Qwen kit's, minus its own
/// dialect's words - the `Ernie55` dialect reads no marked tag either, and
/// the pre check is the dialect's call (`dialect_for`: the arch `ernie55`
/// decides), not this kit's - every pre the tokenizer builds is an
/// `Ernie55` pre here, exactly as every pre is a Qwen pre there.
pub fn shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, Ernie55Parser>, KitError> {
    let (tok, _pre) = tokenizer_of(tokenizer)?;
    let stop_ids = stop_ids_of(tok, &ERNIE55_STOP_TEXTS)?;

    Ok(ShapeModel {
        tok,
        // The Ernie55 dialect's values from its spec, with these stop ids.
        dialect: ShapeDialect::of(&super::super::SPEC, stop_ids),
        // The Ernie55 dialect marks nothing: `marked_controls` is the base
        // class's empty tuple, so `Service.marks` is empty.
        marks: HashMap::new(),
        // The model's parser factory, `Ernie55.parser`
        // (`serve/models/ernie55.py::Ernie55.parser`): the `Ernie55Parser`.
        parser: Ernie55Parser::new,
        forced_opening: dialect::forced_opening,
        caps: ShapeCaps {
            // The Basalt wire engine takes `stop_soon`; the
            // per-request grammar flag is overwritten by the sink mapping.
            soft_stops: true,
            // `ban_allowed` is irrelevant here too: the Ernie55 dialect's
            // `reasoning_ban` is empty (the base class), so the ban never
            // asks the engine for a bias.
            ban_allowed: true,
            has_grammar: false,
        },
        // The service settings copied in, as in
        // [`crate::qwen4::engines::basalt::shape_model`].
        thinking_loop_tokens: settings.thinking_loop_tokens,
        reasoning_budget_tokens: settings.reasoning_budget_tokens.filter(|&n| n > 0),
        answer_room: settings.answer_room,
        grammar_engine: settings.grammar_engine,
        grammar_bans_thinking: false,
        minimal_off: true,
    })
}

/// The `Ernie55` family's media values, from its spec. The dialect reads no
/// video (`video_pad` is the base's `""`), so `video_text` is unreachable.
#[must_use]
pub fn media() -> MediaDialect {
    MediaDialect::of(&super::super::SPEC, Ernie55::video_text, None)
}

/// The `Ernie55` family, as a [`Family`].
pub struct Ernie55;

/// The `Ernie55` family entry in the registry.
pub static ERNIE55: Ernie55 = Ernie55;

impl Family for Ernie55 {
    type Parser = Ernie55Parser;

    fn spec(&self) -> &'static DialectSpec {
        &super::super::SPEC
    }

    fn parser(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self::Parser {
        Ernie55Parser::new(thinking, tools, stream_tools)
    }

    fn render_model(&self, tok: &'static Bpe, _sections: &BTreeMap<String, Vec<u8>>) -> Option<RenderModel> {
        // `uses_template_source = False`: the renderer ignores the pack's
        // sections, as DeepSeek41's does.
        Some(render_model(tok))
    }

    fn claims(&self, arch: Option<&str>, _template: Option<&str>, _protocol: Option<&str>) -> Claim {
        if arch == Some("ernie55") {
            Claim::Named
        } else {
            Claim::No
        }
    }

    fn shape_model(
        &self,
        sections: &BTreeMap<String, Vec<u8>>,
        settings: KitSettings,
    ) -> Result<ShapeModel<Bpe, Self::Parser>, KitError> {
        crate::ernie55::engines::basalt::shape_model(sections, settings)
    }

    fn effort_level(level: &str) -> Result<String, String> {
        effort_level(level)
    }

    fn video_text(_times: &[f64], _rows: usize) -> String {
        String::new()
    }

    fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
        dialect::literal_tags(controls)
    }

    fn forced_opening(name: Option<&str>) -> String {
        dialect::forced_opening(name)
    }
}

/// The `Ernie55` dialect's `effort_level`
/// (`serve/models/ernie55.py::Ernie55.effort_level`): `"high"`, `"max"` and
/// `"xhigh"` all become the template's `"high"`, every other level is the
/// string it is, and a run of digits is the dialect's `ValueError`.
///
/// The engine's seam carries the level as text, so a run of digits rides
/// the [`EffortInput::Int`] route the other families spell and comes back
/// as the dialect's `ValueError`; every other value is the string it is.
///
/// # Errors
///
/// The `unknown reasoning effort` message for a numeric level (the render's
/// 400 `invalid_request_error`).
pub fn effort_level(level: &str) -> Result<String, String> {
    let input = if !level.is_empty() && level.chars().all(|c| c.is_ascii_digit()) {
        level
            .parse::<i64>()
            .map_or_else(|_| EffortInput::Str(level.to_string()), EffortInput::Int)
    } else {
        EffortInput::Str(level.to_string())
    };
    dialect::effort_level(&input)
}

/// The `Ernie55` `caps` (`serve/models/ernie55.py::Ernie55.caps`) as the
/// JSON object `/props` answers under `chat_template_caps`, in Python's
/// key order - the shared
/// [`caps_json`](`flowtilla_engine::basalt::render::caps_json`) build over
/// [`dialect::CAPS`].
#[must_use]
pub fn caps_json() -> serde_json::Map<String, Value> {
    flowtilla_engine::basalt::render::caps_json(&dialect::CAPS)
}

/// The `Ernie55` arm of the render's template match: the literal marking
/// every non-segmented template gets, then the dialect's kwargs into
/// `Ernie55Template.render` - the thinking switch named only when the
/// request turned it off (the template's own default is on), the effort
/// through the `high`-mapping hook, and `preserve_thinking` when the
/// request names the ask. The server never names `parallel_tool_calls` or
/// `sort_keys`; the template's own defaults (`true`) stand.
///
/// # Errors
///
/// The 400 `invalid_request_error` for the template's request errors (its
/// `ValueError` and `JSONDecodeError` texts) and 500 `server_error` for its
/// `TypeError`.
pub fn render(
    model: &RenderModel,
    messages: &Value,
    tools: Option<&Value>,
    thinking: bool,
    effort: Option<&str>,
    preserve: Option<bool>,
) -> Result<Rendered, EngineError> {
    let (render_messages, render_tools, changed) = match messages {
        Value::Array(msgs) => {
            let (marked, marked_tools, changed) =
                flowtilla_models::literals::mark_think_literals(msgs, tools, &model.literal_tags);
            (Value::Array(marked), marked_tools, changed)
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Object(_) => {
            (messages.clone(), tools.cloned(), false)
        }
    };
    let mut args = TemplateArgs::default();
    // The thinking switch only when off: the template's own default is on,
    // and the frontend names `enable_thinking: False` only for an off
    // request.
    let thinking_off = json!(false);
    if !thinking {
        args.enable_thinking = Some(&thinking_off);
    }
    let effort_value;
    if let Some(eff) = effort {
        effort_value = json!(eff);
        args.reasoning_effort = Some(&effort_value);
    }
    if let Some(preserve) = preserve {
        args.preserve_thinking = Some(preserve);
    }
    let text = Ernie55Template
        .render(&render_messages, render_tools.as_ref(), &args)
        .map_err(|e| match e {
            TemplateError::Request(message) => request_error(message),
            TemplateError::Fatal(message) => engine_error(message),
        })?;
    if changed {
        let (body, plain) = flowtilla_models::literals::unmark_think_literals(&text, &model.literal_tags);
        Ok((body, plain, Vec::new()))
    } else {
        Ok((text, Vec::new(), Vec::new()))
    }
}
