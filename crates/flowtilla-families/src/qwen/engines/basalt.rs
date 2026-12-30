use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::basalt::vision::prompt::MediaDialect;
use flowtilla_engine::family::{Claim, DialectSpec, Family, KitError, KitSettings, RenderInput, Rendered, Renderer};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::shaping::{ShapeCaps, ShapeDialect, ShapeModel};
use flowtilla_models::bpe::Bpe;
use flowtilla_models::effort::EffortInput;
use flowtilla_models::jinja::{ChatTemplate, TemplateError};
use flowtilla_models::literals::control_literals;
use flowtilla_models::parse::OutputParser;
use serde_json::{json, Map, Value};

use crate::kit::{stop_ids_of, template_of, tokenizer_of};

/// The Qwen family's prompt renderer: the pack's compiled Jinja template.
#[derive(Debug)]
pub struct QwenRenderer {
    template: ChatTemplate,
}

impl Renderer for QwenRenderer {
    fn media(&self) -> MediaDialect {
        media()
    }

    fn source(&self) -> &str {
        self.template.source()
    }

    fn render(&self, model: &RenderModel, input: &RenderInput<'_>) -> Result<Rendered, EngineError> {
        render(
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

/// The `Jinja` arm of the render's template match (the parent's
/// [`render_text`](flowtilla_engine::basalt::render::render_text)): the marking path over the
/// template (basalt @ 0db0a4faa, `serve/service.py::Service.render_text` (1373-1381)), with the
/// request's preserve as the template's `preserve_thinking`.
///
/// # Errors
///
/// The parent's 400 `invalid_request_error` for the template's request
/// errors and 500 `server_error` for its other failures.
pub fn render(
    model: &RenderModel,
    template: &ChatTemplate,
    messages: &Value,
    tools: Option<&Value>,
    thinking: bool,
    effort: Option<&str>,
    preserve: Option<bool>,
) -> Result<Rendered, EngineError> {
    let mut kwargs = Map::new();
    if !thinking {
        kwargs.insert("enable_thinking".to_string(), json!(false));
    }
    if let Some(eff) = effort {
        kwargs.insert("reasoning_effort".to_string(), json!(eff));
    }
    // `preserve_reasoning` as the template's own `preserve_thinking`
    // kwarg: Python's `preserve_kwargs` (serve/frontend.py 156-163)
    // answers {} for None but `{"preserve_reasoning": value}` for ANY
    // bool, and `template_kwargs` (serve/models/__init__.py 44-50)
    // renames the PRESENT key to `preserve_thinking`, keeping the value
    // (frontend.py 743 updates the kwargs with it). So a request that
    // names the ask - true OR false - reaches the template with the
    // same bool; only None keeps the kwarg absent. The template reads
    // the word as its own switch: false renders an assistant turn
    // before the last query WITHOUT its think block (a turn after the
    // last query keeps its thinking - the template's own rule; the
    // reasoning stays in the messages the template reads).
    if let Some(preserve) = preserve {
        kwargs.insert("preserve_thinking".to_string(), json!(preserve));
    }
    // Qwen3.8 step 1c: the Jinja render marks the literal tags before
    // the template and restores them after (basalt @ 0db0a4faa,
    // `serve/service.py::Service.render_text` (1373-1381)); the Qwen4 arm above never marks.
    let (render_messages, render_tools, changed) = match messages {
        Value::Array(msgs) => {
            let (marked, marked_tools, changed) =
                flowtilla_models::literals::mark_think_literals(msgs, tools, &model.literal_tags);
            (Value::Array(marked), marked_tools, changed)
        }
        other @ (Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Object(_)) => {
            (other.clone(), tools.cloned(), false)
        }
    };
    let text = template
        .render(&render_messages, render_tools.as_ref(), true, &kwargs)
        .map_err(|e| match e {
            TemplateError::Request(message) => flowtilla_engine::basalt::render::request_error(message),
            TemplateError::Template(message) => EngineError::Failed {
                status: Some(500),
                kind: "server_error".to_string(),
                message,
            },
        })?;
    let (body, plain) = if changed {
        flowtilla_models::literals::unmark_think_literals(&text, &model.literal_tags)
    } else {
        (text, Vec::new())
    };
    Ok((body, plain, Vec::new()))
}

/// The dialect's stop texts both ported Qwen dialects spell: `stop_texts =
/// (IM_END, "<|endoftext|>")` (`basalt @ 0db0a4faa, serve/models/qwen4.py
/// 12` and `serve/models/qwen.py 12`, `IM_END = "<|im_end|>"` being
/// `serve/util/text.py 7`), encoded `parse_special=True` into ids by the
/// `stop_ids` property (`serve/service.py 156-161`). This is a second copy of
/// the Qwen4 kit's `STOP_TEXTS`: the two families are separate directories,
/// and Python has a `stop_texts` attribute on each dialect.
pub use super::super::STOP_TEXTS;

/// Build the plain Qwen shaping kit of one configured model from its pack's
/// tokenizer sections: the `ShapeModel<Bpe, OutputParser>` the Qwen dialect
/// shapes with (`basalt @ 0db0a4faa, serve/models/qwen.py 9-31`: the
/// `OutputParser` of its `parser` (27-28), its `(IM_END, "<|endoftext|>")`
/// `stop_texts` (12), and NO `marked_controls` of its own - the base class's
/// empty tuple (`serve/models/__init__.py 35`) - so `Service.marks`
/// (`serve/service.py 136-147`) is empty for every Qwen model).
///
/// The one leak is the same as [`crate::qwen4::engines::basalt::shape_model`]'s: ONE per configured
/// model at start-up, reused for every request and reload.
///
/// # Errors
///
/// The refusals of [`crate::qwen4::engines::basalt::shape_model`] minus [`KitError::NoDialect`] and
/// [`KitError::TagNotControl`]: the Qwen dialect reads no marked tag, and
/// the pre check is the dialect's call (`dialect_for`, `PK2`), not this
/// kit's - every pre the tokenizer builds is a Qwen pre here.
pub fn shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, OutputParser>, KitError> {
    let (tok, _pre) = tokenizer_of(tokenizer)?;
    let stop_ids = stop_ids_of(tok, &STOP_TEXTS)?;

    Ok(ShapeModel {
        tok,
        // The Qwen dialect's values from its spec, with these stop ids.
        dialect: ShapeDialect::of(&super::super::SPEC, stop_ids),
        // The Qwen dialect marks nothing: `marked_controls` is the base
        // class's empty tuple (serve/models/__init__.py 35), so
        // `Service.marks` (serve/service.py 136-147) is empty.
        marks: HashMap::new(),
        // The model's parser factory, `Qwen.parser` (serve/models/qwen.py
        // 27-28): the plain `OutputParser`.
        parser: OutputParser::new,
        forced_opening: crate::qwen::dialect::forced_opening,
        caps: ShapeCaps {
            // The Basalt wire engine takes `stop_soon` (S1897); the
            // per-request grammar flag is overwritten by the sink mapping
            // (S1767).
            soft_stops: true,
            // `ban_allowed` is irrelevant here too: the Qwen dialect's
            // `reasoning_ban` is empty (serve/models/__init__.py 24), so the
            // S2241-2245 ban never asks the engine for a bias.
            ban_allowed: true,
            has_grammar: false,
        },
        // The service settings copied in (serve/service.py 274-277), as in
        // [`crate::qwen4::engines::basalt::shape_model`].
        thinking_loop_tokens: settings.thinking_loop_tokens,
        reasoning_budget_tokens: settings.reasoning_budget_tokens.filter(|&n| n > 0),
        answer_room: settings.answer_room,
        grammar_engine: settings.grammar_engine,
        grammar_bans_thinking: crate::qwen::dialect::GRAMMAR_BANS_THINKING,
        minimal_off: true,
    })
}

/// The Qwen dialect's `effort_level` (`basalt @ 0db0a4faa,
/// serve/models/__init__.py` 53-57, the base class Qwen does not override):
/// the frontend's level as this model's template takes it, through
/// `crate::qwen::dialect::effort_level` of [`EffortInput::Str`]
/// (the module path: the name `effort_level` here is Qwen4's); the `Err` is
/// Python's `ValueError`, which a string level never raises.
///
/// # Errors
///
/// The `Err` is Python's `ValueError` message, which a string level never
/// raises.
pub fn effort(level: &str) -> Result<String, String> {
    crate::qwen::dialect::effort_level(&EffortInput::Str(level.to_string()))
}

/// One Qwen-dialect model's chat render: the pack's own Jinja chat template
/// and the Qwen dialect's values (`basalt @ 0db0a4faa, serve/models/qwen.py`
/// 11-39, `serve/models/__init__.py` 24-38, `serve/service.py` 181) over the
/// model's own leaked tokenizer. A template that does not compile gets no
/// render: Python's `Qwen.template(source)` is `frontend.ChatTemplate(source)`
/// (`serve/models/qwen.py`), and the compile happens the same way here
/// ([`ChatTemplate::new`]).
pub fn render_model(tok: &'static Bpe, template_source: &str) -> Option<RenderModel> {
    let template = ChatTemplate::new(template_source).ok()?;
    // `serve/service.py` 181: `self._literals = dialect.literal_tags(
    // control_literals(tok))`.
    let controls = control_literals(tok);
    let refs: Vec<&str> = controls.iter().map(String::as_str).collect();
    Some(RenderModel {
        // `Qwen.template(source) = frontend.ChatTemplate(source)`
        // (`serve/models/qwen.py`): the pack's own Jinja template.
        renderer: Arc::new(QwenRenderer { template }),
        tok,
        // `nothink_lead` "" (`serve/models/__init__.py` 26): the Qwen
        // family's lead, which Qwen does not set.
        no_think_lead: String::new(),
        // `forced_opening` (`serve/models/qwen.py` 38-39).
        forced_opening: crate::qwen::dialect::forced_opening,
        // `fit_max_tokens` false: Python's default; the config cannot set it
        // yet.
        fit_max_tokens: false,
        // `effort_level` (the base class, `serve/models/__init__.py` 53-57).
        effort_level: effort,
        // `minimal_off` true: `minimal_effort = False`
        // (`serve/models/__init__.py` 38), not overridden by Qwen.
        minimal_off: true,
        literal_tags: flowtilla_models::dialect_base::literal_tags(&refs),
        // The Qwen caps are not wired into the facts table yet: the empty map
        // is today's answer.
        caps: Map::new(),
    })
}

/// The `Qwen` family's media values, from its spec.
#[must_use]
pub fn media() -> MediaDialect {
    MediaDialect::of(&super::super::SPEC, Qwen::video_text, None)
}

/// The Qwen family, as a [`Family`].
pub struct Qwen;

/// The Qwen family entry in the registry.
pub static QWEN: Qwen = Qwen;

impl Family for Qwen {
    type Parser = OutputParser;

    fn spec(&self) -> &'static DialectSpec {
        &super::super::SPEC
    }

    fn claims(&self, arch: Option<&str>, _template: Option<&str>, _protocol: Option<&str>) -> Claim {
        match arch {
            None | Some("qwen4exp" | "qwen35" | "qwen35moe") => Claim::QwenFallback,
            Some(_) => Claim::No,
        }
    }

    fn parser(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self::Parser {
        OutputParser::new(thinking, tools, stream_tools)
    }

    fn render_model(&self, tok: &'static Bpe, sections: &BTreeMap<String, Vec<u8>>) -> Option<RenderModel> {
        let template = template_of(sections)?;
        render_model(tok, template)
    }

    fn effort_level(level: &str) -> Result<String, String> {
        effort(level)
    }

    fn shape_model(
        &self,
        sections: &BTreeMap<String, Vec<u8>>,
        settings: KitSettings,
    ) -> Result<ShapeModel<Bpe, Self::Parser>, KitError> {
        crate::qwen::engines::basalt::shape_model(sections, settings)
    }

    fn forced_opening(name: Option<&str>) -> String {
        crate::qwen::dialect::forced_opening(name)
    }

    fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
        flowtilla_models::dialect_base::literal_tags(controls)
    }

    fn video_text(times: &[f64], rows: usize) -> String {
        crate::qwen::dialect::video_text(times, rows)
    }
}
