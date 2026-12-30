use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::basalt::vision::prompt::MediaDialect;
use flowtilla_engine::family::{Claim, DialectSpec, Family, KitError, KitSettings, RenderInput, Rendered, Renderer};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::shaping::{ShapeCaps, ShapeDialect, ShapeModel};
use flowtilla_models::bpe::Bpe;
use flowtilla_models::effort::EffortInput;
use flowtilla_models::jinja::ChatTemplate;
use flowtilla_models::literals::control_literals;
use serde_json::{json, Map, Value};

use crate::gemma4::dialect::{self, Gemma4Parser};
use crate::kit::{stop_ids_of, template_of, tokenizer_of};

pub use super::super::GEMMA4_STOP_TEXTS;

/// The Gemma 4 family's prompt renderer: the pack's compiled Jinja template
/// behind the dialect's `_Renderer`.
#[derive(Debug)]
pub struct Gemma4Renderer {
    template: ChatTemplate,
}

impl Gemma4Renderer {
    /// A renderer over the pack's compiled Jinja template.
    #[must_use]
    pub fn new(template: ChatTemplate) -> Self {
        Self { template }
    }
}

impl Renderer for Gemma4Renderer {
    fn media(&self) -> MediaDialect {
        media()
    }

    fn source(&self) -> &str {
        self.template.source()
    }

    fn render(&self, model: &RenderModel, input: &RenderInput<'_>) -> Result<Rendered, EngineError> {
        crate::gemma4::engines::basalt::render(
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
        forced_opening: dialect::forced_opening,
        // Python's default; the config cannot set it yet.
        fit_max_tokens: false,
        effort_level,
        minimal_off: true,
        literal_tags: dialect::literal_tags(&refs),
        caps: caps_json(),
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
/// own pre is the Python's `SentencePiece` path,
/// `tools/tokenizer.py::SENTENCEPIECE`, ported in `flowtilla-models/src/bpe.rs`;
/// `tests/gemma4_spm_kit.rs` builds this kit off a synthetic `SentencePiece`
/// pack.)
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
        forced_opening: dialect::forced_opening,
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
        grammar_engine: settings.grammar_engine,
        grammar_bans_thinking: crate::gemma4::dialect::GRAMMAR_BANS_THINKING,
        minimal_off: true,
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
        crate::gemma4::engines::basalt::effort_level(level)
    }

    fn shape_model(
        &self,
        sections: &BTreeMap<String, Vec<u8>>,
        settings: KitSettings,
    ) -> Result<ShapeModel<Bpe, Self::Parser>, KitError> {
        crate::gemma4::engines::basalt::shape_model(sections, settings)
    }

    fn forced_opening(name: Option<&str>) -> String {
        crate::gemma4::dialect::forced_opening(name)
    }

    fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
        crate::gemma4::dialect::literal_tags(controls)
    }

    fn video_text(_times: &[f64], _rows: usize) -> String {
        String::new()
    }
}

/// The `Gemma4` dialect's `effort_level` (basalt @ 0db0a4faa,
/// serve/models/gemma4.py 401-404): the identity for a string - every level
/// thinks, `none` is the thinking switch's - and the dialect's `ValueError`
/// for an `int`.
///
/// The engine's seam carries the level as text (the API's `effort_kind`
/// admits a digit 1..=100 through, and the engine's `ReasoningSpec::effort`
/// holds it as text), so a run of digits rides the [`EffortInput::Int`] route
/// the Qwen4 and DeepSeek seams spell and comes back as the dialect's
/// `ValueError`; every other value is the string it is.
///
/// # Errors
///
/// The `unknown reasoning effort` message for a numeric level (the render's
/// 400 `invalid_request_error`).
pub fn effort_level(level: &str) -> Result<String, String> {
    let input = if !level.is_empty() && level.bytes().all(|byte| byte.is_ascii_digit()) {
        match level.parse::<i64>() {
            Ok(number) => EffortInput::Int(number),
            Err(_) => EffortInput::Str(level.to_string()),
        }
    } else {
        EffortInput::Str(level.to_string())
    };
    dialect::effort_level(&input)
}

/// The `Gemma4` `caps` (basalt @ 0db0a4faa, serve/models/gemma4.py 398-399)
/// as the JSON object `/props` answers under `chat_template_caps`
/// (`dict(dialect.caps)`), in Python's key order - the shared
/// [`caps_json`](flowtilla_engine::basalt::render::caps_json) build over [`dialect::CAPS`], the
/// same build `crate::deepseek41::engines::basalt::caps_json` and
/// [`museglimmer::caps_json`](crate::museglimmer::engines::basalt::caps_json) do.
#[must_use]
pub fn caps_json() -> Map<String, Value> {
    flowtilla_engine::basalt::render::caps_json(&dialect::CAPS)
}

/// Python `_Renderer.render`'s message pass (basalt @ 0db0a4faa,
/// serve/models/gemma4.py 370-382): each tool result is tied to its call -
/// the template names a result after the call whose id it carries, and a
/// result without one takes the id of the turn's n-th call (a call with no id
/// gets `call_{k}` made up, the n-th result of a run counting from the turn's
/// calls). An assistant turn with calls replaces them with the id-filled
/// copies and restarts the count; any other turn clears it.
fn tie_tool_results(messages: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::with_capacity(messages.len());
    let mut calls: Vec<Value> = Vec::new();
    let mut n = 0usize;
    for message in messages {
        match message.get("role").and_then(Value::as_str) {
            Some("tool") => {
                let mut tied = message.clone();
                let has_id = tied
                    .get("tool_call_id")
                    .is_some_and(|id| !id.is_null() && !id.as_str().is_some_and(str::is_empty));
                if !has_id && n < calls.len() {
                    if let (Some(map), Some(id)) = (tied.as_object_mut(), calls[n].get("id")) {
                        map.insert("tool_call_id".to_string(), id.clone());
                    }
                }
                n += 1;
                out.push(tied);
            }
            Some("assistant") => match message.get("tool_calls").filter(|calls| !calls.is_null()) {
                Some(Value::Array(list)) if !list.is_empty() => {
                    let filled: Vec<Value> = list
                        .iter()
                        .enumerate()
                        .map(|(k, call)| {
                            let mut call = call.clone();
                            let has_id = call
                                .get("id")
                                .is_some_and(|id| !id.is_null() && !id.as_str().is_some_and(str::is_empty));
                            if !has_id {
                                if let Some(map) = call.as_object_mut() {
                                    map.insert("id".to_string(), json!(format!("call_{k}")));
                                }
                            }
                            call
                        })
                        .collect();
                    let mut tied = message.clone();
                    if let Some(map) = tied.as_object_mut() {
                        map.insert("tool_calls".to_string(), Value::Array(filled.clone()));
                    }
                    calls = filled;
                    n = 0;
                    out.push(tied);
                }
                _ => {
                    // An assistant turn without calls (or with an empty list:
                    // Python's `m.get("tool_calls")` truthiness) clears the
                    // count like any other turn.
                    calls.clear();
                    n = 0;
                    out.push(message.clone());
                }
            },
            _ => {
                calls.clear();
                n = 0;
                out.push(message.clone());
            }
        }
    }
    out
}

/// Python `_Renderer.render`'s tool wrap (basalt @ 0db0a4faa,
/// serve/models/gemma4.py 383): the server hands the template each tool as its
/// bare function object; this template reads the `OpenAI` wrapper around it,
/// `{"type": "function", "function": {...}}`. `None` and the empty list wrap
/// nothing (Python's `if tools` truthiness).
fn wrap_tools(tools: Option<&Value>) -> Option<Value> {
    let Some(Value::Array(list)) = tools else {
        return tools.cloned();
    };
    if list.is_empty() {
        return tools.cloned();
    }
    Some(Value::Array(
        list.iter()
            .map(|tool| json!({ "type": "function", "function": tool }))
            .collect(),
    ))
}

/// Python `_Renderer.render`'s image-pad expansion (basalt @ 0db0a4faa,
/// serve/models/gemma4.py 362-364, 385): every image the template writes as
/// `<|image|>` becomes the block the model reads, `<|image><|image|><image|>`,
/// which the media path expands to one pad per row.
fn expand_image_pads(text: &str) -> String {
    text.replace(
        dialect::IMAGE_PAD,
        &(dialect::IMAGE.to_string() + dialect::IMAGE_PAD + dialect::IMAGE_END),
    )
}

/// The `Gemma4` arm of the render's template match (the parent's
/// [`render_text`](flowtilla_engine::basalt::render::render_text)): the literal marking every
/// non-segmented template gets (basalt @ 0db0a4faa, serve/service.py
/// 1373-1381), then Python's `_Renderer.render` behind `template_args` - the
/// tool-result tying and the tool wrap around the template, the dialect's
/// kwargs (`template_kwargs`, serve/models/gemma4.py 407-414: the thinking
/// switch on unless the request turned it off - the template's own default is
/// off - the `bos_token` that opens the prompt, and no `reasoning_effort`: the
/// template has no levels), and the image-pad expansion of the rendered text.
///
/// # Errors
///
/// The parent's 400 `invalid_request_error` for the template's request errors
/// and 500 `server_error` for its own failures, as the Jinja arm answers them.
pub fn render(
    model: &RenderModel,
    template: &ChatTemplate,
    messages: &Value,
    tools: Option<&Value>,
    thinking: bool,
    preserve: Option<bool>,
) -> Result<Rendered, EngineError> {
    let (render_messages, render_tools, changed) =
        flowtilla_engine::basalt::render::marked_messages(messages, tools, &model.literal_tags);
    // The renderer's two passes around the template: the tied messages and the
    // wrapped tools (a non-array messages carries no turns to tie).
    let tied = match &render_messages {
        Value::Array(msgs) => Value::Array(tie_tool_results(msgs)),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Object(_) => {
            render_messages.clone()
        }
    };
    let wrapped = wrap_tools(render_tools.as_ref());
    // `template_kwargs` (serve/models/gemma4.py 407-414) over the seam's
    // kwargs: the thinking switch always named (the template's own default is
    // off), the `bos_token`, `preserve_thinking` when the request names the
    // ask, and no `reasoning_effort` - the dialect drops it.
    let mut kwargs = Map::new();
    kwargs.insert("enable_thinking".to_string(), json!(thinking));
    kwargs.insert("bos_token".to_string(), json!(dialect::BOS));
    if let Some(preserve) = preserve {
        kwargs.insert("preserve_thinking".to_string(), json!(preserve));
    }
    let text = template
        .render(&tied, wrapped.as_ref(), true, &kwargs)
        .map_err(|e| match e {
            flowtilla_models::jinja::TemplateError::Request(message) => {
                flowtilla_engine::basalt::render::request_error(message)
            }
            flowtilla_models::jinja::TemplateError::Template(message) => EngineError::Failed {
                status: Some(500),
                kind: "server_error".to_string(),
                message,
            },
        })?;
    let text = expand_image_pads(&text);
    if changed {
        let (body, plain) = flowtilla_models::literals::unmark_think_literals(&text, &model.literal_tags);
        Ok((body, plain, Vec::new()))
    } else {
        Ok((text, Vec::new(), Vec::new()))
    }
}
