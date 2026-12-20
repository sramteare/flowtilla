//! The Basalt adapter's chat render (`LE4b`): a [`GenRequest`] to the
//! [`EncodedPrompt`] the engine's text path takes, Python's `Service.prepare`
//! TEXT path (basalt @ 0db0a4faa, serve/service.py 1487-1504: `render_text`,
//! the tail of S1491, the `max_new`/`clip` of S1499-1502) over
//! `PromptText` (serve/prompt.py 33-53).
//!
//! The inputs come from the request alone: the messages as the frontend's
//! message dicts (serve/frontend.py 676-720: `role`, `content` as text or
//! parts, `tool_calls` with their arguments as a mapping, the results in call
//! order; [`messages`]), the tools as the dicts the routes hand `prepare`
//! (serve/frontend.py 713), `tool_choice` through `forced_call`
//! (serve/frontend.py 1013-1035) with the model's own opening, and the thinking
//! words `template_args` builds (serve/service.py 1344-1349).
//!
//! Two of the route's inputs are not this render's:
//! - media: Python's text path runs only `if not media` (serve/service.py
//!   1521-1522); a request with images goes the media path, so the caller
//!   routes it before `render`. `render` renders an image part as the
//!   encoder's image item and never refuses it.
//! - nothing: `openai_to_messages` keeps a non-empty `reasoning_content` on any
//!   role's turn (serve/frontend.py 688-695), and [`ChatMessage`] now carries it
//!   (`messages`), so an echoed earlier thinking reaches the template.

use std::sync::Arc;

use serde_json::{json, Map, Value};

use flowtilla_models::bpe::Bpe;
use flowtilla_models::jinja::{ChatTemplate, TemplateError};
use flowtilla_models::parse::forced_call;
use flowtilla_models::qwen4_dialect::{effort_level, EffortInput};
use flowtilla_models::qwen4_encoding::{self, EncodeOptions};
use flowtilla_models::qwen_dialect::Caps;

use crate::generate::{GenRequest, Prompt, ToolChoice, ToolSpec};
use crate::outcome::EngineError;
use crate::shaping::CTX_SLACK;

mod messages;

pub mod deepseek41;
pub mod gemma4;
pub mod museglimmer;

use messages::messages_json;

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

/// A dialect's `caps` as the JSON object `/props` answers under
/// `chat_template_caps` (`dict(dialect.caps)`, basalt @ 0db0a4faa,
/// serve/handler.py 945-980), in Python's key order - the one build the
/// ported dialects with caps share: [`deepseek41::caps_json`](deepseek41::caps_json)
/// over `DeepSeek41.caps` (serve/models/deepseek41.py 241-242),
/// [`gemma4::caps_json`](gemma4::caps_json) over `Gemma4.caps`
/// (serve/models/gemma4.py 398-399) and
/// [`museglimmer::caps_json`](museglimmer::caps_json) over
/// `MuseGlimmer.caps` (serve/models/museglimmer.py 252-253) - the same
/// [`Caps`] fields in the same order.
#[must_use]
pub fn caps_json(caps: &Caps) -> Map<String, Value> {
    let mut map = Map::new();
    map.insert("supports_tool_calls".to_string(), json!(caps.supports_tool_calls));
    map.insert(
        "supports_parallel_tool_calls".to_string(),
        json!(caps.supports_parallel_tool_calls),
    );
    map.insert(
        "supports_reasoning_effort".to_string(),
        json!(caps.supports_reasoning_effort),
    );
    map.insert("supports_system_role".to_string(), json!(caps.supports_system_role));
    map.insert(
        "supports_preserve_reasoning".to_string(),
        json!(caps.supports_preserve_reasoning),
    );
    map
}

/// One model's chat render, built once at start-up by `LC5b` beside its
/// [`ShapeModel`](crate::shaping::ShapeModel).
#[derive(Debug)]
pub struct RenderModel {
    /// The model's template: the Qwen4 segment encoder (basalt @ 0db0a4faa,
    /// serve/models/qwen4.py 35-58, carried here as its keyword options) or a
    /// Jinja chat template (serve/frontend.py 68-71).
    pub template: RenderTemplate,
    /// The same leaked tokenizer as ShapeModel.tok.
    pub tok: &'static Bpe,
    /// The dialect's no-think lead: the text between a no-thinking prompt and
    /// a forced call's opening (basalt @ 0db0a4faa, serve/models/__init__.py
    /// 26; the Qwen family's is ""). Python's dialect attribute is spelled
    /// `no_think` + `_lead`; the `typos` checker reads the joined name as a
    /// misspelling, so this port writes it apart, as `ShapeDialect` does.
    pub no_think_lead: String,
    /// The dialect's `forced_opening`: the opening of a forced call's text (the
    /// Qwen family: `CALL_START + "\n<function=NAME>\n"` or `CALL_START +
    /// "\n"`, basalt @ 0db0a4faa, serve/models/qwen.py 38-39).
    pub forced_opening: fn(Option<&str>) -> String,
    /// The config's fit-max-tokens: with it on, every prompt clips
    /// (serve/service.py 1502: `clip=unset or self.fit_max_tokens`).
    pub fit_max_tokens: bool,
    /// The dialect's `effort_level`: the frontend's level (minimal, low,
    /// medium, high, max) as this model's template takes it (basalt @
    /// 0db0a4faa, serve/service.py 1344-1349 `template_args`; the Qwen4 dialect
    /// is `flowtilla_models::qwen4_dialect::effort_level`, serve/models/qwen4.py
    /// 129-133; the base dialect maps high/max to xhigh, serve/models/__init__.py
    /// 53-57). An `Err` is the dialect's `ValueError`, a 400. The server's
    /// default effort is not applied here: the API fills it, normalized, before
    /// the request reaches the engine (flowtilla-api `openai/request.rs`,
    /// `effort_kind`).
    pub effort_level: fn(&str) -> Result<String, String>,
    /// Whether effort `minimal` is thinking off: the dialect has no `minimal`
    /// level, so `minimal_off` maps it to `enable_thinking: False` and drops the
    /// effort (basalt @ 0db0a4faa, serve/service.py 1391-1395,
    /// `not self.dialect.minimal_effort`, serve/models/__init__.py 38).
    pub minimal_off: bool,
    /// The dialect's literal tags over the tokenizer's control literals (basalt
    /// @ 0db0a4faa, serve/service.py 181: `self.dialect.literal_tags(
    /// control_literals(self.tok))`, i.e.
    /// `flowtilla_models::qwen_dialect::literal_tags(&
    /// flowtilla_models::literals::control_literals(tok))` for the Qwen
    /// dialect). The Jinja render marks these literals before the template and
    /// restores them after. Empty for the Qwen4 template, which never reads it
    /// (its own encoder marks nothing).
    pub literal_tags: Vec<(String, char)>,
    /// The dialect's capabilities as `/props` answers them under
    /// `chat_template_caps` (`dict(dialect.caps)`, basalt @ 0db0a4faa,
    /// serve/handler.py 945-980): the served model's caps for the facts table
    /// to carry (lane E's DeepSeek hook; the Qwen kits answer the empty map
    /// until their caps are ported).
    pub caps: Map<String, Value>,
}

/// The model's chat template, as [`RenderModel::template`] carries it.
#[derive(Debug)]
pub enum RenderTemplate {
    /// The Qwen4 segment encoder's keyword options (the request's
    /// `enable_thinking`/`reasoning_effort` override them per request).
    Qwen4(EncodeOptions),
    /// A compiled Jinja chat template.
    Jinja(ChatTemplate),
    /// MF2's `DeepseekTemplate` (basalt @ 0db0a4faa, serve/models/deepseek41.py
    /// 37-60): the V4.1 encoder behind the template's keywords. The struct
    /// carries no state, so the variant does not either.
    DeepSeek41,
    /// The Gemma 4 dialect's `_Renderer` (basalt @ 0db0a4faa,
    /// serve/models/gemma4.py 356-385) over the pack's own compiled Jinja chat
    /// template: the renderer ties each tool result to its call, wraps every
    /// tool as its `OpenAI` wrapper, and expands the image pad - the render's
    /// `Gemma4` arm ([`gemma4`]) runs those three around the template.
    Gemma4(ChatTemplate),
    /// The Muse Glimmer pack's Jinja chat template (basalt @ v0.10.0,
    /// serve/models/museglimmer.py 274-275: `template` hands back the pack's
    /// template behind `_Renderer`, 200-233): the compiled template the
    /// `museglimmer` arm renders through, with the dialect's own `bos_token`,
    /// the tool-result naming and the arguments objects the `_Renderer` pass
    /// adds.
    MuseGlimmer(ChatTemplate),
}

/// The dialect's media values for this render's template (`MV1b` slice 6):
/// the media path reads the image/video pads, the marker, the marker's
/// replacement text and the dialect's video budget from the template's
/// dialect family. [`RenderTemplate`] IS the kit's answer to the pack's
/// dialect (`basalt_kit::render_of`, basalt @ 0db0a4faa serve/server.py
/// 494-498: one template per family - the Qwen4 segment encoder, the Qwen
/// family's Jinja template, MF2's `DeepseekTemplate`, the Gemma 4 pack's
/// Jinja template, the Muse Glimmer pack's Jinja template), so the family's
/// media values follow the variant.
#[must_use]
pub fn media_dialect(template: &RenderTemplate) -> crate::basalt::vision::prompt::MediaDialect {
    use crate::basalt::vision::prompt;
    match template {
        RenderTemplate::Qwen4(_) => prompt::QWEN4,
        RenderTemplate::Jinja(_) => prompt::QWEN,
        RenderTemplate::DeepSeek41 => prompt::DEEPSEEK41,
        RenderTemplate::Gemma4(_) => prompt::GEMMA4,
        RenderTemplate::MuseGlimmer(_) => prompt::MUSEGLIMMER,
    }
}

/// The pieces of Python's `PromptText` (basalt @ 0db0a4faa, serve/prompt.py
/// 33-53) WITHOUT its ids: what [`render_text`] gives the text path, which sends
/// the prompt for the engine to count - `PromptText` tokenizes only when `ids()`
/// is called (serve/prompt.py 45-53) and `_prepare_text` never calls it
/// (serve/service.py 1515-1524).
#[derive(Debug)]
pub struct RenderedText {
    /// `PromptText.body` (S36): the rendered prompt, the tail apart.
    pub body: String,
    /// `PromptText.plain` (S38): the spans of `body` where special-token text
    /// stays plain text, UTF-8 byte offsets as `render_spans` returns them.
    pub plain: Vec<(usize, usize)>,
    /// `PromptText.cuts` (S39): the offsets of `body` where tokenizing starts
    /// afresh (the encoder's segment ends), UTF-8 byte offsets.
    pub cuts: Vec<usize>,
    /// `PromptText.tail` (S37): the forced opening of a call with thinking
    /// off, encoded on its own like the engine does.
    pub tail: String,
    /// `PromptText.clip` (S40): `max_new` is a cap - cut to the room the
    /// context leaves.
    pub clip: bool,
}

/// Python's `PromptText` (basalt @ 0db0a4faa, serve/prompt.py 33-53),
/// engine-internal: the rendered prompt's pieces and the ids [`render`] encodes
/// from them.
#[derive(Debug)]
pub struct EncodedPrompt {
    /// `PromptText.body` (S36): the rendered prompt, the tail apart.
    pub body: String,
    /// `PromptText.plain` (S38): the spans of `body` where special-token text
    /// stays plain text, UTF-8 byte offsets as `render_spans` returns them.
    pub plain: Vec<(usize, usize)>,
    /// `PromptText.cuts` (S39): the offsets of `body` where tokenizing starts
    /// afresh (the encoder's segment ends), UTF-8 byte offsets.
    pub cuts: Vec<usize>,
    /// `PromptText.tail` (S37): the forced opening of a call with thinking
    /// off, encoded on its own like the engine does.
    pub tail: String,
    /// `PromptText.clip` (S40): `max_new` is a cap - cut to the room the
    /// context leaves.
    pub clip: bool,
    /// `PromptText.ids()` (S45-53): the body encoded with its plain spans and
    /// cuts, then the tail encoded on its own. A Jinja template whose Bpe does
    /// not match Python's ids is LE4's later concern: render still returns
    /// them.
    pub ids: Arc<[u32]>,
}

/// One request's render: [`EncodedPrompt`] and the answer cap `prepare`
/// settles (serve/service.py 1499-1504) - [`render_text`]'s pieces, with the ids
/// [`render`] encodes from them. A request that is not [`Prompt::Messages`] is
/// refused - the caller only renders messages.
///
/// # Errors
///
/// [`EngineError::Failed`] with 400 for a non-message prompt, a `tool_choice`
/// `forced_call` refuses and a template that raises its request error; 500 for
/// a template failure and a tokenizer refusal.
pub fn render(model: &RenderModel, req: &GenRequest, max_context: u32) -> Result<(EncodedPrompt, u32), EngineError> {
    let (text, max_new) = render_text(model, req, max_context)?;
    // prompt.py 45-53: the one encode, through [`encode_rendered`] - the session's background
    // encode of a rendered prompt (C1a round 3b) runs the same body, so the two cannot drift.
    let ids = encode_rendered(model, &text)?;
    Ok((
        EncodedPrompt {
            body: text.body,
            plain: text.plain,
            cuts: text.cuts,
            tail: text.tail,
            clip: text.clip,
            ids: Arc::from(ids),
        },
        max_new,
    ))
}

/// The ids [`PromptText.ids()`] encodes (basalt @ 0db0a4faa, serve/prompt.py 45-53): the body
/// encoded with its plain spans and cuts, then the tail encoded ON ITS OWN when it is not empty -
/// never the two texts joined. [`render`] runs this body for the ids it hands back, and the
/// session's background encode of a rendered prompt runs it for the ids its sink waits on
/// (C1a round 3b, `session_run_steps.rs`), so the two can never drift.
///
/// # Errors
///
/// [`EngineError::Failed`] with 500 `server_error` for a tokenizer that refuses the text - the
/// encoder's own error text, as [`render`] answers it.
pub fn encode_rendered(model: &RenderModel, text: &RenderedText) -> Result<Vec<u32>, EngineError> {
    let RenderedText {
        body,
        plain,
        cuts,
        tail,
        ..
    } = text;
    let mut ids = model
        .tok
        .encode(body, true, plain, cuts)
        .map_err(|e| engine_error(e.to_string()))?;
    if !tail.is_empty() {
        ids.extend(
            model
                .tok
                .encode(tail, true, &[], &[])
                .map_err(|e| engine_error(e.to_string()))?,
        );
    }
    Ok(ids)
}

/// One request's render WITHOUT the encoding: [`RenderedText`] and the answer
/// cap `prepare` settles (serve/service.py 1499-1504) - the pieces Python's
/// `PromptText` holds before `ids()` is called (serve/prompt.py 45-53). This is
/// the text path's render: `Service._prepare_text` never asks for ids
/// (serve/service.py 1515-1524), so the engine counts the prompt and a huge one
/// does not stall the session loop. A request that is not [`Prompt::Messages`]
/// is refused - the caller only renders messages.
///
/// # Errors
///
/// [`EngineError::Failed`] with 400 for a non-message prompt, a `tool_choice`
/// `forced_call` refuses and a template that raises its request error; 500 for
/// a template failure.
// lane E's DeepSeek41 arm adds to this fn's body; its render lives in
// `deepseek41.rs` and the match arm stays a call.
#[allow(clippy::too_many_lines)]
pub fn render_text(
    model: &RenderModel,
    req: &GenRequest,
    max_context: u32,
) -> Result<(RenderedText, u32), EngineError> {
    // A Jinja template reads a message's content as text, so several text parts
    // go as the one joined string `TextParts` is (serve/frontend.py 75-102);
    // the Qwen4 encoder consumes the per-part list instead (serve/models/qwen4.py
    // 41-42), so the Jinja, the DeepSeek41, the Gemma 4 and the Muse Glimmer
    // kinds join - the V4.1 encoder reads a message's `content` as text too
    // (the `content_blocks` branch of serve/models/deepseek41_encoding.py
    // 640-659 is the route's own shape), the Gemma 4 template is Jinja too
    // (serve/models/gemma4.py 366-385), and the Glimmer template is a Jinja
    // template like the Qwen family's (basalt @ v0.10.0,
    // serve/models/museglimmer.py 274-275).
    let join_text = matches!(
        model.template,
        RenderTemplate::Jinja(_)
            | RenderTemplate::DeepSeek41
            | RenderTemplate::Gemma4(_)
            | RenderTemplate::MuseGlimmer(_)
    );
    let messages = match &req.input {
        Prompt::Messages(msgs) => messages_json(msgs, join_text).map_err(request_error)?,
        Prompt::Text(_) | Prompt::Tokens(_) => return Err(not_a_message_prompt(&req.input)),
    };
    // tool_choice -> force with the model's own opening; the tools the template
    // reads are the ones forced_call hands back, as every route passes them to
    // prepare (basalt @ 0db0a4faa, serve/handler.py 1091-1109).
    let opening = |name: &str| (model.forced_opening)(if name.is_empty() { None } else { Some(name) });
    let (tools, force) = forced_call(
        &choice_json(&req.tool_choice),
        tools_json(&req.tools).as_ref().unwrap_or(&Value::Null),
        Some(&opening),
    )
    .map_err(|e| request_error(e.to_string()))?;

    // template_args (basalt @ 0db0a4faa, serve/service.py 1344-1349):
    // minimal_off first (1391-1395), then a non-empty effort through the
    // dialect's effort_level. The server's default effort is already in the
    // request (the API applies that half of `thinking_kwargs`). This seam
    // writes enable_thinking only when thinking is off.
    let mut thinking = req.reasoning.thinking;
    let mut effort = req.reasoning.effort.clone().filter(|e| !e.is_empty());
    if model.minimal_off && effort.as_deref() == Some("minimal") {
        thinking = false;
        effort = None;
    }
    let effort = effort
        .map(|e| (model.effort_level)(&e))
        .transpose()
        .map_err(request_error)?;
    let (body, plain, cuts) = match &model.template {
        RenderTemplate::Qwen4(base) => {
            let rendered = qwen4_encoding::render_spans(
                &messages,
                tools.as_ref(),
                &EncodeOptions {
                    add_generation_prompt: base.add_generation_prompt,
                    // enable_thinking false when thinking is off, the effort
                    // above; an on request names no switch.
                    enable_thinking: if thinking { None } else { Some(false) },
                    reasoning_effort: effort.clone(),
                    // serve/frontend.py 743 + serve/models/qwen4_encoding.py
                    // 147-151: the request's preserve_reasoning over the
                    // template's own default (None = absent).
                    preserve_thinking: req.reasoning.preserve.or(base.preserve_thinking),
                },
            )
            .map_err(|e| request_error(e.to_string()))?;
            (rendered.prompt, rendered.plain, rendered.cuts)
        }
        // serve/service.py 1368-1381: the DeepSeek template is not
        // segmented, so it takes the marking path and the template's own
        // keywords (deepseek41.rs).
        RenderTemplate::DeepSeek41 => deepseek41::render(
            model,
            &messages,
            tools.as_ref(),
            thinking,
            effort.as_deref(),
            req.reasoning.preserve,
        )?,
        // The Gemma 4 `_Renderer` (serve/models/gemma4.py 356-385): the same
        // marking path over the pack's own Jinja template, with the renderer's
        // tool-result tying and tool wrapping, the dialect's kwargs (the
        // thinking switch on unless the request turned it off, the `bos_token`;
        // the effort is dropped - the template has no levels) and the image-pad
        // expansion (gemma4.rs).
        RenderTemplate::Gemma4(template) => gemma4::render(
            model,
            template,
            &messages,
            tools.as_ref(),
            thinking,
            req.reasoning.preserve,
        )?,
        // basalt @ v0.10.0, serve/models/museglimmer.py 274-275 + 210-233: the
        // Glimmer template is not segmented either - the marking path, the
        // `_Renderer` pass and the dialect's kwargs (museglimmer.rs). The
        // request's `preserve` is not passed: `template_kwargs` drops it (the
        // template keeps every message's reasoning).
        RenderTemplate::MuseGlimmer(template) => museglimmer::render(
            model,
            template,
            &messages,
            tools.as_ref(),
            thinking,
            effort.as_deref(),
            &museglimmer::utc_today(),
        )?,
        RenderTemplate::Jinja(template) => {
            let mut kwargs = Map::new();
            if !thinking {
                kwargs.insert("enable_thinking".to_string(), json!(false));
            }
            if let Some(eff) = &effort {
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
            if let Some(preserve) = req.reasoning.preserve {
                kwargs.insert("preserve_thinking".to_string(), json!(preserve));
            }
            // Qwen3.8 step 1c: the Jinja render marks the literal tags before
            // the template and restores them after (basalt @ 0db0a4faa,
            // serve/service.py 1373-1381); the Qwen4 arm above never marks.
            let (render_messages, render_tools, changed) = match &messages {
                Value::Array(msgs) => {
                    let (marked, marked_tools, changed) =
                        flowtilla_models::literals::mark_think_literals(msgs, tools.as_ref(), &model.literal_tags);
                    (Value::Array(marked), marked_tools, changed)
                }
                other @ (Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Object(_)) => {
                    (other.clone(), tools.clone(), false)
                }
            };
            let text = template
                .render(&render_messages, render_tools.as_ref(), true, &kwargs)
                .map_err(|e| match e {
                    TemplateError::Request(message) => request_error(message),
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
            (body, plain, Vec::new())
        }
    };

    // S1491: the tail is the no-think lead plus the forced opening, only with
    // thinking off and a force; with thinking on the run writes the opening
    // after the thinking.
    let tail = match (&force, thinking) {
        (Some(force), false) => format!("{}{force}", model.no_think_lead),
        _ => String::new(),
    };

    // S1492-1498: no context means the engine has not said READY, so there is
    // nothing to plan with; Python raises EngineStarting here, unconditionally
    // (before the `unset` branch), and the API answers that 503.
    if max_context == 0 {
        return Err(engine_starting());
    }

    // S1499-1502: an unset max_new (0 here: the request's "the rest of the
    // context") takes the room the context leaves; clip is unset or the
    // config's fit_max_tokens.
    let unset = req.max_new == 0;
    let max_new = if unset {
        // Python keeps the negative `max_new` a context under `CTX_SLACK` leaves
        // (serve/service.py 1499-1500: `max_new = max_context - 8`, no floor);
        // this clamps to 0 instead. The outcome is the same, because the clip is
        // on (unset) and the settle refuses with `room_error` when the room
        // `ctx - CTX_SLACK - n` is under 1 (serve/prompt.py 100-111), before any
        // cap is used.
        u32::try_from(i64::from(max_context) - CTX_SLACK).unwrap_or(0)
    } else {
        req.max_new
    };
    let clip = unset || model.fit_max_tokens;

    Ok((
        RenderedText {
            body,
            plain,
            cuts,
            tail,
            clip,
        },
        max_new,
    ))
}

/// The refusal of a prompt the adapter does not render (serve/service.py
/// 1472: `prepare` takes messages; a text or token prompt never reaches it).
fn not_a_message_prompt(prompt: &Prompt) -> EngineError {
    let kind = match prompt {
        Prompt::Text(_) => "a text prompt",
        Prompt::Tokens(_) => "a token prompt",
        Prompt::Messages(_) => "a message prompt",
    };
    request_error(format!("the Basalt render takes message prompts only, not {kind}"))
}

/// The request's `tool_choice` as the JSON `forced_call` reads it
/// (`tool_choice_of`, basalt @ 0db0a4faa, serve/frontend.py 987-1011; the
/// shaping seam maps it the same way, shaping/sink/config.rs 146-155).
fn choice_json(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("required"),
        ToolChoice::Named(name) => json!({"type": "function", "function": {"name": name}}),
    }
}

/// The request's tools as the dicts the template reads: the `OpenAI` wrapper
/// unwrapped, as every route hands them to `prepare` (basalt @ 0db0a4faa,
/// serve/frontend.py 713), `parameters_json` parsed - an unparsable one is
/// `{}`. Empty means no tools (`None`, serve/frontend.py 713: `or None`).
fn tools_json(tools: &[ToolSpec]) -> Option<Value> {
    if tools.is_empty() {
        return None;
    }
    Some(Value::Array(tools.iter().map(tool_json).collect()))
}

/// One tool as the flat dict the route passes: `name`, then `description` when
/// the request named one, then `parameters` - the key order the encoder's
/// `json.dumps` of the re-wrapped tool prints (serve/models/qwen4.py 541-572).
fn tool_json(tool: &ToolSpec) -> Value {
    let mut map = Map::new();
    map.insert("name".to_string(), json!(tool.name));
    if let Some(description) = &tool.description {
        map.insert("description".to_string(), json!(description));
    }
    map.insert(
        "parameters".to_string(),
        serde_json::from_str(&tool.parameters_json).unwrap_or_else(|_| json!({})),
    );
    Value::Object(map)
}

/// A request the model refuses: the 400 the routes answer it with
/// (serve/frontend.py 1013-1035's `ValueError` and the encoder's request errors).
fn request_error(message: String) -> EngineError {
    EngineError::Failed {
        status: Some(400),
        kind: "invalid_request_error".to_string(),
        message,
    }
}

/// A failure that is not the request's fault: the 500 of a template that
/// fails on its own and of a tokenizer that refuses text.
fn engine_error(message: String) -> EngineError {
    EngineError::Failed {
        status: Some(500),
        kind: "server_error".to_string(),
        message,
    }
}

/// Python's `EngineStarting` (basalt @ 0db0a4faa, serve/service.py 1493-1498):
/// the engine has not said READY, so there is no context size to plan with, and
/// `handler.py:874` answers it a bare 503 `server_error`. The API maps a
/// `Failed` 503 to exactly that (crates/flowtilla-api/src/errors.rs 363-378).
fn engine_starting() -> EngineError {
    EngineError::Failed {
        status: Some(503),
        kind: "server_error".to_string(),
        message: "the engine is starting (a minute or two); try again shortly".to_string(),
    }
}
