//! The Anthropic messages body going down (lane D, LD1): `POST /v1/messages` and
//! `POST /v1/messages/count_tokens` as the engine's
//! [`GenRequest`](flowtilla_engine::generate::GenRequest), every refusal in the
//! Python's own words.
//!
//! Python: basalt @ 0db0a4faa `serve/handler.py` 1584-1610 (`_count_tokens` and
//! `_anthropic` up to `_open_live`) with `serve/frontend.py`'s
//! `anthropic_to_messages` (773-837), `pin_billing_stamp` (750-771),
//! `effort_kwargs`/`budget_effort` (115-137), `_parts_of`/`_text_of` (75-101,
//! 217-241), `_tool_list`/`_order_chat_tool_results`/`_checked_tool_call`
//! (616-676) and `forced_call` (1014-1034); `serve/api/structured.py` 42-60
//! `anthropic_format`; `serve/api/documents.py` 25 and 52-70 (`DOCUMENT_PARTS`,
//! `has_document`, `expand_documents`); `serve/handler.py` 120-133
//! `_checked_max_tokens` and 1059-1070 `_unknown_model`; `serve/util/text.py`
//! 89-105 `stop_strings`.
//!
//! Translation only, as `docs/plan.md` §3 asks of this crate: no axum type, no
//! router state, no socket. The HTTP that surrounds it - the body read, the
//! status line, the `message_start`/`content_block_*` events - stays in
//! `crates/flowtilla-server` and in the sibling `anthropic` halves (LD2-LD5),
//! which call these.
//!
//! A document block is refused rather than carried, at the point `_parts_of`
//! would have expanded it ([`refuse_documents`]), in a tool result's content and
//! in the `system`, where `_parts_of` runs on the content itself:
//!
//! * a document block - the `document` spelling in a message's blocks and all
//!   three spellings (`DOCUMENT_PARTS`, `serve/api/documents.py` 25) in a tool
//!   result's content and in the `system` - which Python expands through basalt @
//!   0db0a4faa `serve/api/documents.py` 52-70 `expand_documents` - a URL or path
//!   source read under the request's image policy, a PDF parsed into its text
//!   layer with a scan's main image beside it. That is the image encoder's work,
//!   and LC1's [`parts_of`] drops a document rather than guessing at it, so the
//!   request answers `document content blocks are not supported yet`.
//!
//! In a message's own blocks the chain of `if`s (790-814) names only `document`
//! (801), so the `file` and `input_file` spellings are dropped in silence there,
//! as the Python drops them ([`blocks_of`]).
//!
//! A video part is carried: `_has_image` (164-166) counts `VIDEO_PARTS`, so a
//! content holding one goes down `_parts_of`'s item path, which becomes a
//! [`ContentPart::Video`] through [`parts_of`] - its source and the
//! `fps`/`max_frames` the part asks for (basalt @ 0db0a4faa `serve/frontend.py`
//! 182-215 `_video_source`/`_video_item`).
//!
//! The chat body's own checks are LC1's: [`tool_choice_of`] (which already takes
//! Anthropic's `{"type": "any"}` and `{"type": "tool", "name": N}`),
//! [`parts_of`], [`check_format`], [`require_grammar`], [`grammar_of`],
//! [`sampling_of`], [`with_defaults`], [`logprobs_of`], [`stop_of`],
//! [`effort_kind`] and [`budget_tokens`], all in `crate::openai::request`. What
//! is here is the Anthropic body's own: the blocks, the tools' `input_schema`,
//! `output_config`, the thinking ask and the billing stamp.
//!
//! The logit bias is deliberately not read: `serve/handler.py` 1603 calls
//! `checked_sampling`, which validates the sampling keys and nothing else
//! (`serve/config.py` 574-604), so an Anthropic request's `logit_bias` is not
//! checked and not sent - the chat path's [`logit_bias_of`] has no call here.

use crate::errors::py_string;
use crate::openai::request::{
    budget_tokens, check_format, effort_kind, grammar_of, logprobs_of, parts_of, py_repr, render_format,
    require_grammar, sampling_of, stop_of, tool_choice_of, truthy, with_defaults, ChatDefaults, ResponseFormat,
};
use flowtilla_engine::generate::{
    ChatMessage, ContentPart, GenRequest, Prompt, ReasoningSpec, Role, ToolCall, ToolChoice, ToolSpec,
};
use flowtilla_engine::media::ImageSources;
use flowtilla_engine::pydigits;
use serde_json::{json, Map, Value};

/// `BILLING_HEADER` (basalt @ 0db0a4faa serve/frontend.py 747): the Claude Code
/// system prompt's first line, the only place the billing stamp is pinned.
const BILLING_HEADER: &str = "x-anthropic-billing-header:";

/// `IMAGE_PARTS + VIDEO_PARTS` (basalt @ 0db0a4faa serve/frontend.py 105-106), the parts `_has_image`
/// (164-166) counts as media: a content holding one goes down `_parts_of`'s item
/// path, where each part stays its own item instead of being joined into text. The
/// image kinds become [`ContentPart::Image`] and the video kinds [`ContentPart::Video`].
const MEDIA_KINDS: [&str; 6] = ["image_url", "input_image", "image", "video_url", "input_video", "video"];

/// `DOCUMENT_PARTS` (basalt @ 0db0a4faa serve/api/documents.py 25): the block types
/// `_parts_of` expands through `expand_documents` (56-70) into their text and page
/// images. Refused here, not expanded - see [`refuse_documents`].
const DOCUMENT_KINDS: [&str; 3] = ["document", "file", "input_file"];

/// `_tool_list`'s `shape` for the Anthropic shape (`wrapper` is None,
/// basalt @ 0db0a4faa serve/frontend.py 621-623): the sentence every tools refusal names.
const TOOLS_SHAPE: &str = r#"{"name": ..., "input_schema": {...}}"#;

// ---- the translation (LD1 step 3) -------------------------------------------------------------

/// The Anthropic messages body as the engine's [`GenRequest`], in the order
/// `basalt @ 0db0a4faa serve/handler.py` 1591-1610 `_anthropic` runs its checks: the messages and
/// the tools and the kwargs, the tool choice, the cap, the response format and
/// its grammar gate, the grammar, the reasoning budget, the sampling, the
/// logprobs and the stop strings. The first failing check's text is the error.
///
/// `session` is the affinity key the route already computed; `defaults` are the
/// per-model defaults the request's own values sit on; `gbnf_grammar` is the
/// server's `--gbnf-grammar` option; `think_unasked` is
/// `Service.anthropic_think_unasked` (serve/service.py 279), the template
/// default a request that asks nothing about thinking gets.
///
/// # Errors
///
/// The Python's own `ValueError` text for every refusal, which is the message of
/// the 400 `invalid_request_error` the route answers with
/// (`serve/handler.py` 845-848, 863-867).
pub fn messages_request(
    fields: &Map<String, Value>,
    session: Option<String>,
    defaults: &ChatDefaults,
    gbnf_grammar: bool,
    think_unasked: bool,
) -> Result<GenRequest, String> {
    // serve/handler.py 1592: anthropic_to_messages - the messages, the tools and
    // the kwargs. An unknown `output_config.effort` raises here, ahead of every
    // later check, because `effort_kwargs` runs inside it.
    let translated = translate(fields, think_unasked)?;
    // 1593: forced_call(tool_choice, tools, ...) - "any" and {"type": "tool",
    // "name": N}; "none" offers no tools to the engine or to the tools grammar.
    let tool_choice = tool_choice_of(fields, &translated.tools)?;
    let tools = if matches!(tool_choice, ToolChoice::None) {
        Vec::new()
    } else {
        translated.tools
    };
    // 1594: _checked_max_tokens(req, "max_tokens") - 0/-1 the rest of the context.
    let max_new = max_tokens_of(fields)?;
    // 1595-1599: anthropic_format, then require_grammar with its refusal reworded
    // to the field the request used.
    let response_format = anthropic_format(fields)?;
    require_grammar(&response_format, defaults.grammar).map_err(|message| {
        message.replace(
            "response_format json_schema and json_object",
            "output_config.format json_schema",
        )
    })?;
    // 1600-1601: _explicit_grammar(grammar_for(...)) - the request's own grammar
    // or what its tools and response format ask for.
    let grammar = grammar_of(fields, &tools, &tool_choice, &response_format, defaults, gbnf_grammar)?;
    // 1602: reasoning_budget - a bad value is a 400 before streaming.
    let reasoning = thinking_spec(&translated.ask, fields, defaults)?;
    // 1603: checked_sampling - likewise a sampling value out of range.
    let sampling = sampling_of(fields)?;
    // 1604 require_more_samplers is the horde samplers' server option, which
    // arrives with the config (LC5); there is nothing to check here.
    // 1605: checked_logprobs.
    let logprobs = logprobs_of(fields)?;
    // 1606: stop_strings - likewise a bad stop.
    let stop = anthropic_stop(fields)?;
    // The server's sampling defaults under the request's own values.
    let sampling = with_defaults(&sampling, &defaults.sampling);
    Ok(GenRequest {
        input: Prompt::Messages(translated.messages),
        max_new,
        sampling,
        stop,
        logprobs,
        tools,
        tool_choice,
        grammar,
        response_format: render_format(&response_format),
        session,
        pin_session: false,
        reasoning,
        // IR-9: basalt @ 0db0a4faa serve/api/anthropic.py 47 passes
        // `stream_tools=bool(req.get("stream"))` to `Service.run` - the request's own
        // `stream` read with Python's truthiness, as the handler's `_take_turn`
        // (`serve/handler.py` 1609) reads it and as the chat mapper reads it
        // (`serve/api/openai.py` 106).
        stream_tools: truthy(fields.get("stream").unwrap_or(&Value::Null)),
        tag: None,
        // The gate (C), opened by LD-R slice b: this route's translation now
        // carries everything Python's render reads - each text block its own
        // part, the `developer` role as the system turn it is, a turn's thinking
        // joined into its `reasoning_content`, and the `file`/`input_file` blocks
        // dropped in silence - so its message lists render on an engine that
        // renders, as Python's do.
        render_ok: true,
        image_access: ImageSources::default(),
        video_max_tokens: None,
        answer_now: None,
    })
}

#[allow(clippy::type_complexity)]
/// What `serve/handler_raw.py::RawRoutes._count_tokens` renders and tokenizes:
/// the messages, the tools it offers, the reasoning words and the response
/// format, without running the model. Its checks are the request's own minus
/// the cap, the grammar and the sampling - `_count_tokens` calls
/// `anthropic_to_messages`, `forced_call`, `stop_strings` and
/// `anthropic_format`, in that order.
///
/// # Errors
///
/// The `ValueError` text of those four, which is the message of the 400 the
/// route answers with, and [`effort_of`]'s unknown-server-default refusal.
pub fn count_tokens_request(
    fields: &Map<String, Value>,
    defaults: &ChatDefaults,
    think_unasked: bool,
) -> Result<(Vec<ChatMessage>, Vec<ToolSpec>, ReasoningSpec, Option<Value>), String> {
    let translated = translate(fields, think_unasked)?;
    let tool_choice = tool_choice_of(fields, &translated.tools)?;
    let tools = if matches!(tool_choice, ToolChoice::None) {
        Vec::new()
    } else {
        translated.tools
    };
    // `stop_strings` - the same 400 as the request itself. Its value is not
    // read here: the route counts the prompt, it does not stop it.
    anthropic_stop(fields)?;
    // `anthropic_format(req)` - after `stop_strings`, before the render.
    let format = anthropic_format(fields)?;
    // `RawRoutes._count_tokens` renders the prompt with the thinking kwargs
    // `anthropic_to_messages` answered and never calls `reasoning_budget`, so the
    // count route carries no budget at all - neither the request's nor the server's
    // default. The level a budget names is still there, because it comes from the
    // kwargs; and a budget the checker would refuse is not a 400 on this route.
    let (effort, off) = effort_of(&translated.ask, defaults)?;
    let reasoning = ReasoningSpec {
        effort,
        // The switch is [`effort_of`]'s: the ask's off is `enable_thinking:
        // false` in the kwargs the count renders with, and a server default that
        // means off names it too (serve/service.py 1401-1403), so it is Python's
        // `thinking_on` (basalt @ 0db0a4faa serve/service.py 1383-1389) reading
        // `kwargs.get("enable_thinking", True) is not False`. The dialect's
        // `none_effort` exception (1389) is out of scope: the corpora assume a
        // template without its own none level; `minimal_off` (1391-1395:
        // `minimal` is thinking off for a template without that level) is
        // template-dependent too, and out of scope.
        thinking: !off,
        ..ReasoningSpec::default()
    };
    Ok((translated.messages, tools, reasoning, render_format(&format)))
}

/// The thinking ask of an Anthropic request (basalt @ 0db0a4faa
/// serve/frontend.py 820-834): the level it names, and whether it turns thinking
/// off. `thinking.type == "disabled"` first, then `output_config.effort`, then a
/// `thinking.budget_tokens`'s own level, and last the opt-in: a request that asks
/// nothing about thinking gets the template default, which `think_unasked` false
/// renders as thinking off.
///
/// # Errors
///
/// `effort_kwargs`' `unknown reasoning effort {value!r}: use none, low, medium,
/// high or max` (serve/frontend.py 124).
fn thinking_ask(fields: &Map<String, Value>, think_unasked: bool) -> Result<Ask, String> {
    let thinking = fields.get("thinking").filter(|value| value.is_object());
    let effort = fields
        .get("output_config")
        .and_then(Value::as_object)
        .and_then(|output| output.get("effort"))
        .filter(|value| truthy(value));
    // 825-826: "disabled" turns thinking off whatever else the request says.
    if thinking.is_some_and(|block| block.get("type").and_then(Value::as_str) == Some("disabled")) {
        return Ok(Ask::off());
    }
    // 827-828: an effort is the next ask.
    if let Some(effort) = effort {
        return effort_level(effort);
    }
    // 829-830: a budget names a level by its size.
    if let Some(level) = thinking
        .and_then(|block| block.get("budget_tokens"))
        .filter(|value| truthy(value))
        .and_then(budget_level)
    {
        return Ok(Ask {
            level: Some(level),
            off: false,
        });
    }
    // 831-833: opt-in thinking - a request naming no budget of its own and asking
    // nothing about thinking is rendered without thinking when the server says so.
    let named = ["reasoning_budget_tokens", "thinking_budget_tokens"]
        .iter()
        .any(|key| fields.get(*key).is_some_and(truthy));
    let silent = matches!(fields.get("thinking"), None | Some(Value::Null));
    Ok(Ask {
        level: None,
        off: silent && !named && !think_unasked,
    })
}

/// The thinking ask mapped onto P0a's [`ReasoningSpec`] the way
/// `openai::request::reasoning_of` maps `enable_thinking: false` and
/// `reasoning_effort`: an off leaves the effort unset and turns the spec's
/// `thinking` off, the server's default fills only a request that is on and
/// names no level of its own, and a default that means off turns the switch off
/// too ([`effort_of`], service.py 1401-1403). The ask's off is
/// `enable_thinking: false` in the kwargs `anthropic_to_messages` built, so it
/// is exactly Python's `thinking_on` (basalt @ 0db0a4faa `serve/service.py`
/// 1383-1389) reading `kwargs.get("enable_thinking", True) is not False`; the
/// dialect's `none_effort` exception (1389) is out of scope - the corpora assume
/// a template without its own none level - and so is `minimal_off` (1391-1395:
/// `minimal` is thinking off for a template without that level), template-
/// dependent like it.
///
/// # Errors
///
/// `Service.reasoning_budget`' `reasoning_budget_tokens: expected a whole number
/// (0 = none), not {value!r}` (basalt @ 0db0a4faa serve/service.py 363-364), through
/// [`budget_tokens`], and [`effort_of`]'s unknown-default refusal.
fn thinking_spec(ask: &Ask, fields: &Map<String, Value>, defaults: &ChatDefaults) -> Result<ReasoningSpec, String> {
    let budget = budget_tokens(fields)?.or_else(|| defaults.reasoning_budget_tokens.filter(|value| *value > 0));
    let (effort, off) = effort_of(ask, defaults)?;
    Ok(ReasoningSpec {
        effort,
        budget_tokens: budget,
        thinking: !off,
        ..ReasoningSpec::default()
    })
}

/// The effort words of an ask and the thinking switch that goes with them: an
/// off is no effort at all, and a request that names no level takes the server's
/// default - through [`effort_kind`], because service.py 1401-1403 applies the
/// default through `effort_kwargs`: a default that means off turns thinking off
/// and a level fills the effort.
///
/// # Errors
///
/// [`effort_kind`]'s `unknown reasoning effort {value!r}: use none, low, medium,
/// high or max`, for a server default that is not a word the dialect knows.
fn effort_of(ask: &Ask, defaults: &ChatDefaults) -> Result<(Option<String>, bool), String> {
    if ask.off {
        return Ok((None, true));
    }
    if let Some(level) = &ask.level {
        return Ok((Some(level.clone()), false));
    }
    if let Some(default) = &defaults.reasoning_effort {
        let default = Value::String(default.clone());
        if let Some((level, default_off)) = effort_kind(Some(&default))? {
            if default_off {
                return Ok((None, true));
            }
            return Ok((level, false));
        }
    }
    Ok((None, false))
}

/// One thinking ask: the level it names and whether it turns thinking off.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Ask {
    /// The reasoning effort word (`"low"`, `"high"`, ...), when it names one.
    level: Option<String>,
    /// `enable_thinking: false`: thinking off, whatever level was named.
    off: bool,
}

impl Ask {
    /// An ask that turns thinking off (`{"enable_thinking": false}`).
    fn off() -> Self {
        Self { level: None, off: true }
    }
}

/// `effort_kwargs` (basalt @ 0db0a4faa serve/frontend.py 115-127) as the level
/// word: [`effort_kind`] already answers `False`/`"none"`/`"off"` as off and a
/// number 1..100 as the dialect's own level, so the ask is its answer.
///
/// # Errors
///
/// `unknown reasoning effort {value!r}: use none, low, medium, high or max`.
fn effort_level(effort: &Value) -> Result<Ask, String> {
    match effort_kind(Some(effort))? {
        Some((level, off)) => Ok(Ask { level, off }),
        None => Ok(Ask::default()),
    }
}

/// `budget_effort` (basalt @ 0db0a4faa serve/frontend.py 130-137): a thinking budget in tokens as a
/// level - up to 2048 low, up to 8192 medium, else high. Python's `int(tokens)`
/// takes a bool, a number (truncated toward zero) and a decimal string; anything
/// else is no ask at all, and the request's own budget check refuses it.
fn budget_level(value: &Value) -> Option<String> {
    let tokens = python_int(value)?;
    let level = if tokens <= 2048 {
        "low"
    } else if tokens <= 8192 {
        "medium"
    } else {
        "high"
    };
    Some(level.to_string())
}

/// Python's `int(value)` for a JSON value: a bool is 1 or 0, a number is truncated
/// toward zero, a string is its decimal integer, and anything else is not a number.
fn python_int(value: &Value) -> Option<i64> {
    match value {
        Value::Bool(on) => Some(i64::from(*on)),
        Value::Number(number) => number
            .as_i64()
            .or_else(|| number.as_u64().map(|big| i64::try_from(big).unwrap_or(i64::MAX)))
            .or_else(|| {
                number
                    .as_f64()
                    .and_then(|float| float.trunc().to_string().parse::<i64>().ok())
            }),
        Value::String(text) => decimal(text),
        Value::Null | Value::Array(_) | Value::Object(_) => None,
    }
}

/// A decimal string as Python's `int` reads it: spaces around it, an optional
/// sign and a run of Unicode decimal digits, and nothing else.
fn decimal(text: &str) -> Option<i64> {
    let trimmed = text.trim();
    let (negative, digits) = match trimmed.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, trimmed.strip_prefix('+').unwrap_or(trimmed)),
    };
    // Python's `int(text)` reads every Unicode Decimal digit (`int("１００") ==
    // 100`, `int("-１２") == -12`, `int(" １２ ") == 12`). Declared differences:
    // a Digit-not-Decimal (`"²"`) is `isdigit` true but `int()` raises
    // (`ValueError`) - `decimal_value` is `None` here, so the field is invalid
    // (the helper's documented contract, the lane-A precedent in
    // `basalt/argv.rs`), not a panic. Over i64 (Python is unbounded) and past
    // 4300 digits (where Python's `int()` also raises): `decimal_value` is a
    // `u128`, `i64::try_from` fails and the field is invalid.
    let whole = pydigits::decimal_value(digits)?;
    let whole = i64::try_from(whole).ok()?;
    if negative {
        whole.checked_neg()
    } else {
        Some(whole)
    }
}

// ---- anthropic_to_messages (serve/frontend.py 773-837) -----------------------------------------

/// `anthropic_to_messages` as the translation carries it: the messages, the tools
/// and the thinking ask. The system first, then the messages in order, then the
/// tools.
fn translate(fields: &Map<String, Value>, think_unasked: bool) -> Result<Translated, String> {
    let mut messages = Vec::new();
    // 775-779: the system, a first system message; a string one is pinned.
    if let Some(system) = fields.get("system").filter(|value| truthy(value)) {
        messages.push(system_message(system)?);
    }
    // 780-819: the messages.
    for message in object_list(fields, "messages")? {
        // 781-783: the role is kept as sent - a `developer` message keeps its own
        // role at any position, and only a message sent with the role `system`
        // after the first becomes a user turn (`_late_system_to_user`, 557-560),
        // so the translation carries whether the word was literally `system`.
        let (role, literal_system) = message_role(&message)?;
        match message.get("content") {
            // 787-789: a string content is that one text part, appended as it stands.
            Some(Value::String(text)) => messages.push(ChatMessage {
                role: late(role, messages.len(), literal_system),
                content: vec![ContentPart::Text(text.clone())],
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            }),
            other => {
                let mut results = Vec::new();
                let blocks = blocks_of(other, &mut results)?;
                // A tool result is appended BEFORE the message that carried it, as
                // the Python's loop does (812-814); the carrier itself is appended
                // only when it has parts, calls or thinking (815).
                messages.append(&mut results);
                if blocks.accepted.is_empty() && blocks.uses.is_empty() && blocks.reasoning.is_empty() {
                    continue;
                }
                // 816-819: `_parts_of(parts)` runs before `_checked_tool_call`, so
                // inside one message a content part's refusal is the message's and
                // not the call's - a nameless `tool_use` beside a bad block answers
                // the bad block.
                let content = content_parts(Some(&Value::Array(blocks.accepted)))?;
                let calls = blocks
                    .uses
                    .iter()
                    .map(tool_call_of)
                    .collect::<Result<Vec<_>, String>>()?;
                // 816-817: `if reasoning: out["reasoning_content"] = "".join(reasoning)` -
                // the thinking blocks' texts joined, on ANY role. The list non-empty is
                // the key set even when the join is empty (a block with no thinking
                // field), and the render drops the empty string as Python's `if rc:`
                // drops it (frontend.py 694), so the IR keeps `Some("")` here.
                let reasoning_content = if blocks.reasoning.is_empty() {
                    None
                } else {
                    Some(blocks.reasoning.join(""))
                };
                messages.push(ChatMessage {
                    role: late(role, messages.len(), literal_system),
                    content,
                    tool_calls: calls,
                    tool_call_id: None,
                    name: None,
                    reasoning_content,
                });
            }
        }
    }
    // 818: the tools, in the Anthropic shape.
    let tools = tools_of_anthropic(fields)?;
    // 836: `_order_chat_tool_results`, before the list is handed on.
    order_tool_results(&mut messages);
    Ok(Translated {
        messages,
        tools,
        ask: thinking_ask(fields, think_unasked)?,
    })
}

/// `_order_chat_tool_results` (basalt @ 0db0a4faa serve/frontend.py 640-661, called at
/// 836): a complete, unambiguous run of tool results is restored to its assistant's
/// call order, so a client that answers its calls in another order still renders the
/// prompt the template expects.
///
/// The run is the consecutive `tool` messages after one message; the calls are that
/// message's tool calls, and only when it is an assistant's. The run is reordered only
/// when [`same_run`] says the two match; otherwise it is left exactly as the client
/// sent it. The Python's `_call_id` is [`ChatMessage::tool_call_id`] on a tool turn and
/// [`ToolCall::id`] on a call, and its trailing pop of `_call_id` has nothing to pop
/// here: the frozen message carries no such field.
fn order_tool_results(messages: &mut [ChatMessage]) {
    let mut start = 0;
    while start < messages.len() {
        if messages[start].role != Role::Tool {
            start += 1;
            continue;
        }
        let mut end = start + 1;
        while end < messages.len() && messages[end].role == Role::Tool {
            end += 1;
        }
        // `prev = messages[i - 1] if i else {}`, and its calls when it is an assistant's.
        // The ids are owned so the sort below can take the messages mutably.
        let calls: Vec<String> = match start.checked_sub(1).and_then(|at| messages.get(at)) {
            Some(previous) if previous.role == Role::Assistant => {
                previous.tool_calls.iter().map(|call| call.id.clone()).collect()
            }
            Some(_) | None => Vec::new(),
        };
        let results: Vec<Option<String>> = messages[start..end]
            .iter()
            .map(|message| message.tool_call_id.clone())
            .collect();
        if same_run(&calls, &results) {
            messages[start..end].sort_by_key(|message| {
                let asked = message.tool_call_id.as_deref().unwrap_or("");
                calls.iter().position(|id| id == asked).unwrap_or(usize::MAX)
            });
        }
        start = end;
    }
}

/// serve/frontend.py 650-652's four conditions on one run of tool results against the
/// calls before it: the same length, every id a non-empty string, no id repeated on
/// either side, and the two sets equal. `None` is a result with no `tool_use_id` at
/// all, which the Python's `isinstance(cid, str)` refuses too.
fn same_run(calls: &[String], results: &[Option<String>]) -> bool {
    if calls.len() != results.len() {
        return false;
    }
    let asked: Vec<Option<&str>> = results.iter().map(|id| id.as_deref()).collect();
    let every_id_named =
        calls.iter().all(|id| !id.is_empty()) && asked.iter().all(|id| id.is_some_and(|text| !text.is_empty()));
    if !every_id_named {
        return false;
    }
    let mut left: Vec<&str> = calls.iter().map(String::as_str).collect();
    let mut right: Vec<&str> = asked.iter().filter_map(|id| *id).collect();
    left.sort_unstable();
    right.sort_unstable();
    // A sorted run with no two neighbours equal has no repeat, and the two sorted runs
    // being equal is the two sets being equal.
    left.windows(2).all(|pair| pair[0] != pair[1]) && right.windows(2).all(|pair| pair[0] != pair[1]) && left == right
}

/// What `anthropic_to_messages` answers that the request carries: the messages,
/// the tools and the thinking ask.
struct Translated {
    /// The conversation, the system first.
    messages: Vec<ChatMessage>,
    /// The tools the request offers, in the order sent.
    tools: Vec<ToolSpec>,
    /// The thinking ask of `anthropic_to_messages`' kwargs.
    ask: Ask,
}

/// `_late_system_to_user` (basalt @ 0db0a4faa serve/frontend.py 557-560): the template allows a
/// system turn only first, so a message sent with the role `system` after the first becomes a
/// user turn in place. `index` is the position in the messages built so far, and
/// `literal_system` says the role word was the literal `system` ([`message_role`]): a
/// `developer` message is not that word and is never turned here - the Qwen4 encoder
/// renders it as a system turn at any position
/// (`serve/models/qwen4_encoding.py` 156-158).
fn late(role: Role, index: usize, literal_system: bool) -> Role {
    if literal_system && role == Role::System && index > 0 {
        Role::User
    } else {
        role
    }
}

/// The `system` field as a first system message (basalt @ 0db0a4faa serve/frontend.py 775-779):
/// `_parts_of` over it, and `pin_billing_stamp` over the string that answered.
fn system_message(system: &Value) -> Result<ChatMessage, String> {
    let parts = content_parts(Some(system))?;
    // 778: the stamp is pinned only when `_parts_of` answered a string, which is
    // the case when the system holds no media - a list of items goes as it is.
    // The stamp reads the JOINED text (750-751: `system.startswith(...)`): when it
    // opens with the header, `pin_billing_stamp` answers the one rewritten string,
    // and the message carries that single part; otherwise the `TextParts` it was
    // given come back unchanged (769: `return system`), parts and all, and the
    // message keeps them one by one (serve/models/qwen4.py 40-42).
    let content = if media_in(system) {
        parts
    } else {
        let joined = joined(&parts);
        if joined.starts_with(BILLING_HEADER) {
            vec![ContentPart::Text(pin_billing_stamp(&joined))]
        } else {
            parts
        }
    };
    Ok(ChatMessage {
        role: Role::System,
        content,
        tool_calls: Vec::new(),
        tool_call_id: None,
        name: None,
        reasoning_content: None,
    })
}

/// One message's content blocks (basalt @ 0db0a4faa serve/frontend.py 790-814): the shapes the
/// message takes, then each block sorted into the content parts, the thinking
/// texts (one entry per `thinking` block, empty when the block has no words),
/// the tool uses and the tool results. `results` receives the tool messages,
/// which the Python's loop appends where it meets them.
///
/// The `tool_use` blocks come back as they were sent, not as calls: the Python's
/// loop only collects them (808-810) and runs `_checked_tool_call` after it (819),
/// after `_parts_of(parts)` (816), so the caller checks the content parts first.
///
/// # Errors
///
/// `message content must be a string, list, or object`,
/// `message content blocks must be objects`, `thinking block must have a string
/// thinking field` and `content must be a string, list, or object`, the Python's
/// own.
fn blocks_of(content: Option<&Value>, results: &mut Vec<ChatMessage>) -> Result<Blocks, String> {
    let blocks: Vec<Value> = match content {
        // 795-799: null is no blocks, one object is one block, a list is its
        // blocks and anything else is the refusal.
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Object(block)) => vec![Value::Object(block.clone())],
        Some(Value::Array(items)) => items.clone(),
        Some(Value::String(_) | Value::Bool(_) | Value::Number(_)) => {
            return Err("message content must be a string, list, or object".to_string())
        }
    };
    let mut accepted: Vec<Value> = Vec::new();
    let mut uses: Vec<Value> = Vec::new();
    let mut reasoning: Vec<String> = Vec::new();
    for block in &blocks {
        // 792-793: a block that is not an object is the refusal.
        if block.as_object().is_none() {
            return Err("message content blocks must be objects".to_string());
        }
        match block.get("type").and_then(Value::as_str) {
            // 803-807: a thinking block's `thinking` is checked (a non-string that
            // is not null is the refusal) and collected, a missing, null or empty
            // one as the empty string - `reasoning.append(thought or "")` - one
            // entry per block, whether or not it has words.
            Some("thinking") => {
                let thought = block.get("thinking").filter(|value| !value.is_null());
                let text = match thought {
                    Some(text) if !text.is_string() => {
                        return Err("thinking block must have a string thinking field".to_string())
                    }
                    Some(text) => text.as_str().unwrap_or("").to_string(),
                    None => String::new(),
                };
                reasoning.push(text);
            }
            // 808-810: a tool use is collected as it stands; `_checked_tool_call`
            // runs after the loop, on the content parts done (819).
            Some("tool_use") => uses.push(block.clone()),
            // 811-813: a tool result is a tool message answering that call.
            Some("tool_result") => results.push(tool_message(block)?),
            // 801-802: text, input_text, no type, an image, a video and a document
            // part are content parts; a video part becomes a [`ContentPart::Video`]
            // through [`content_parts`] and a document is refused by
            // [`refuse_documents`].
            // `file` and `input_file` are the Chat Completions and Responses
            // spellings of that same block (`DOCUMENT_PARTS`,
            // serve/api/documents.py 25), which Python's line 801 does not name and
            // so drops in silence: they fall through this arm unaccepted, and a
            // message whose only blocks were such drops is not appended (815). Any
            // other type (a `redacted_thinking`, say) is dropped here as the
            // Python's chain of `if`s drops it.
            _ => {
                if texty(block) {
                    accepted.push(block.clone());
                }
            }
        }
    }
    Ok(Blocks {
        accepted,
        uses,
        reasoning,
    })
}

/// One message's blocks sorted the way the Python's loop sorts them
/// (basalt @ 0db0a4faa serve/frontend.py 790-814): the content parts, the tool
/// uses and the thinking texts.
struct Blocks {
    /// The blocks the first `if` (801-802) takes as content parts.
    accepted: Vec<Value>,
    /// The `tool_use` blocks (808-810) as they were sent.
    uses: Vec<Value>,
    /// The `thinking` blocks' texts (803-807), one entry per block, empty when
    /// the block has no words - `reasoning.append(thought or "")`.
    reasoning: Vec<String>,
}

/// A block the Python's first `if` (basalt @ 0db0a4faa serve/frontend.py 801) takes as a content
/// part: `type` `text`, `input_text`, `document`, one of `IMAGE_PARTS` or
/// `VIDEO_PARTS`, or no `type` at all. A `type` that is not a string is none of
/// them, and the chain of `if`s drops it. A `document` block reaches
/// [`content_parts`], which refuses it; a video part becomes a [`ContentPart::Video`].
fn texty(block: &Value) -> bool {
    match block.get("type") {
        None | Some(Value::Null) => true,
        Some(Value::String(kind)) => {
            kind == "text" || kind == "input_text" || kind == "document" || MEDIA_KINDS.contains(&kind.as_str())
        }
        Some(Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_)) => false,
    }
}

/// A `tool_use` block as a [`ToolCall`] (basalt @ 0db0a4faa serve/frontend.py 808-810 with
/// 664-676 `_checked_tool_call`): the id, the name and the arguments as JSON
/// text. `block.get("input") or {}` is the arguments, and a non-mapping one is
/// wrapped as `_checked_tool_call` wraps it for the template.
///
/// # Errors
///
/// `tool_use block must have a string name`.
fn tool_call_of(block: &Value) -> Result<ToolCall, String> {
    let name = block
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty());
    let Some(name) = name else {
        return Err("tool_use block must have a string name".to_string());
    };
    let input = block.get("input").filter(|value| truthy(value));
    let arguments = match input {
        None | Some(Value::Object(_)) => input.cloned().unwrap_or_else(|| json!({})),
        Some(other) => json!({"arguments": other}),
    };
    Ok(ToolCall {
        id: block.get("id").and_then(Value::as_str).unwrap_or("").to_string(),
        name: name.to_string(),
        arguments: arguments.to_string(),
    })
}

/// A `tool_result` block as the tool message that answers its call
/// (basalt @ 0db0a4faa serve/frontend.py 811-813): the role `tool`, its content as parts, and
/// `tool_call_id` from `tool_use_id`.
///
/// # Errors
///
/// `content must be a string, list, or object` and `document content blocks are
/// not supported yet`, from [`content_parts`].
fn tool_message(block: &Value) -> Result<ChatMessage, String> {
    Ok(ChatMessage {
        role: Role::Tool,
        content: content_parts(block.get("content"))?,
        tool_calls: Vec::new(),
        tool_call_id: block.get("tool_use_id").and_then(Value::as_str).map(String::from),
        name: None,
        reasoning_content: None,
    })
}

/// One message's role (basalt @ 0db0a4faa serve/frontend.py 781-783): a non-empty string,
/// kept as sent. Flowtilla's [`Role`] is closed, so a role outside the five is refused -
/// the stance LC1's `role_of` takes, and the one place this translation is stricter than
/// the Python, whose template decides what an unknown role means. The answer also says
/// whether the word was the literal `system`, which [`late`] needs: `_late_system_to_user`
/// (557-560) turns only that word, so a `developer` message keeps its own role at any
/// position.
///
/// # Errors
///
/// `each message must have a string role`, and Flowtilla's own sentence for a
/// role the closed enum cannot name.
fn message_role(message: &Value) -> Result<(Role, bool), String> {
    const ROLES: [(&str, Role); 5] = [
        ("system", Role::System),
        ("developer", Role::Developer),
        ("user", Role::User),
        ("assistant", Role::Assistant),
        ("tool", Role::Tool),
    ];
    let named = message
        .get("role")
        .and_then(Value::as_str)
        .filter(|role| !role.is_empty());
    let mapped = named.and_then(|role| ROLES.iter().find(|(word, _)| *word == role).map(|(_, mapped)| *mapped));
    match mapped {
        Some(role) => Ok((role, named == Some("system"))),
        None => Err(match named {
            Some(role) => format!("each message must have a string role: '{role}' is not a role"),
            None => "each message must have a string role".to_string(),
        }),
    }
}

// ---- the content parts (serve/frontend.py 75-101, 217-241) --------------------------------------

/// `_parts_of` (basalt @ 0db0a4faa serve/frontend.py 217-241) over one content:
/// the parts P0a's [`ContentPart`] carries.
///
/// A string is that one text part. A list - or a single object, which the Python
/// wraps - keeps every part on its own: `_text_of` (86-102) gathers the text
/// parts and answers a `TextParts` - the joined string carrying the parts -
/// when it gathered more than one, and `serve/models/qwen4.py` 40-42 reads those
/// parts one by one, so the IR carries one [`ContentPart::Text`] per text block
/// instead of the join. A list holding media goes the same way
/// (`_has_image` (164-166) counts `VIDEO_PARTS`): every part stays its own item,
/// and a video part carries a [`ContentPart::Video`] through [`parts_of`] - its
/// source and the `fps`/`max_frames` the part asks for (205-215).
///
/// An empty list of blocks is the empty string `_parts_of([])` answers, carried
/// as one empty text part.
///
/// A document block is refused, where `_parts_of` (228-229) would have expanded
/// it: see [`refuse_documents`].
///
/// # Errors
///
/// `content must be a string, list, or object`, `content text must be a
/// string` and `document content blocks are not supported yet`.
fn content_parts(content: Option<&Value>) -> Result<Vec<ContentPart>, String> {
    let Some(content) = content.filter(|value| !value.is_null()) else {
        // `_parts_of(None)` is `_text_of(None)`, the empty string: one empty text
        // part, which is what a tool result with no content answers. An explicit
        // `null` is the same `None` to the Python's `isinstance` chain.
        return Ok(vec![ContentPart::Text(String::new())]);
    };
    let blocks: Vec<Value> = match content {
        // `_text_of` of a string is the string (88-89).
        Value::String(_) => return parts_of(Some(content)),
        Value::Object(_) => vec![content.clone()],
        Value::Array(items) => items.clone(),
        Value::Null | Value::Bool(_) | Value::Number(_) => {
            return Err("content must be a string, list, or object".to_string())
        }
    };
    refuse_documents(&blocks)?;
    let parts = parts_of(Some(&Value::Array(blocks)))?;
    if parts.is_empty() {
        // `_parts_of` of a list that gathered no text and holds no media is the
        // empty string `_text_of([])` answers (95-102): one empty text part.
        return Ok(vec![ContentPart::Text(String::new())]);
    }
    Ok(parts)
}

/// A block whose `type` is one of `DOCUMENT_PARTS` (basalt @ 0db0a4faa
/// serve/api/documents.py 25): `document`, `file` and `input_file`.
fn is_document(block: &Value) -> bool {
    match block.get("type").and_then(Value::as_str) {
        Some(kind) => DOCUMENT_KINDS.contains(&kind),
        None => false,
    }
}

/// `_parts_of`'s `has_document` (basalt @ 0db0a4faa serve/api/documents.py 52-53)
/// over one content, and the refusal in place of its `expand_documents` (56-70).
///
/// Python expands a document block into its text and its page images: a URL or a
/// path source is read under the request's image policy, and a PDF is parsed into
/// its text layer with a scan's main image beside it. That is the image encoder's
/// work, P0a's [`ContentPart`] is text and image, and LC1's [`parts_of`] drops a
/// document rather than guessing at it - so a request carrying one is refused here,
/// at the point `_parts_of` would have expanded it (a message's blocks after the
/// loop, 816; a tool result's content and the `system` in the loop, 776 and
/// 812), instead of being dropped in silence and sending the model a prompt
/// without the document it was given.
///
/// # Errors
///
/// `document content blocks are not supported yet`.
fn refuse_documents(blocks: &[Value]) -> Result<(), String> {
    if blocks.iter().any(is_document) {
        return Err("document content blocks are not supported yet".to_string());
    }
    Ok(())
}

/// A content block that is an image or a video part (`IMAGE_PARTS +
/// VIDEO_PARTS`, basalt @ 0db0a4faa serve/frontend.py 105-106) - `_has_image` (164-166).
/// A video part becomes a [`ContentPart::Video`] through [`parts_of`].
fn carries_media(block: &Value) -> bool {
    match block.get("type").and_then(Value::as_str) {
        Some(kind) => MEDIA_KINDS.contains(&kind),
        None => false,
    }
}

/// `_has_image` (basalt @ 0db0a4faa serve/frontend.py 164-166) over a whole content value: a list,
/// or a single object, holding an image or a video part.
fn media_in(content: &Value) -> bool {
    let items: &[Value] = match content {
        Value::Array(items) => items,
        Value::Object(_) => std::slice::from_ref(content),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => return false,
    };
    items.iter().any(carries_media)
}

/// Every text part's text joined, as `_text_of` (basalt @ 0db0a4faa serve/frontend.py 95-101) joins
/// them; an image part carries no text.
fn joined(parts: &[ContentPart]) -> String {
    let mut text = String::new();
    for part in parts {
        if let ContentPart::Text(piece) = part {
            text.push_str(piece);
        }
    }
    text
}

// ---- the tools (serve/frontend.py 616-637) -----------------------------------------------------

/// The request's `tools` in the Anthropic shape (basalt @ 0db0a4faa serve/frontend.py 817-818 with
/// 616-637 `_tool_list`): `name`, `description` (or the empty string) and
/// `parameters` from `input_schema` (or `{}`). A falsy `tools` offers none.
///
/// # Errors
///
/// `tools must be a list of tool objects, each {shape}`,
/// `tools[i] has no name: each tool must be {shape}` and
/// `tools[i] (name): "input_schema" must be an object ...`, the Python's own.
fn tools_of_anthropic(fields: &Map<String, Value>) -> Result<Vec<ToolSpec>, String> {
    if !fields.get("tools").is_some_and(truthy) {
        return Ok(Vec::new());
    }
    let items = object_list(fields, "tools")
        .map_err(|_| format!("tools must be a list of tool objects, each {TOOLS_SHAPE}"))?;
    let mut tools = Vec::with_capacity(items.len());
    for (index, tool) in items.iter().enumerate() {
        let name = tool.get("name").and_then(Value::as_str).filter(|name| !name.is_empty());
        let Some(name) = name else {
            return Err(format!("tools[{index}] has no name: each tool must be {TOOLS_SHAPE}"));
        };
        // 630-633: a schema that is there must be an object - a string or a list
        // would otherwise fail on the model's first call of that tool.
        let parameters = match tool.get("input_schema") {
            None | Some(Value::Null) => json!({}),
            Some(Value::Object(schema)) => Value::Object(schema.clone()),
            Some(other) => {
                return Err(format!(
                    "tools[{index}] ({name}): \"input_schema\" must be an object (the JSON schema of its \
                     parameters), not {}",
                    python_type(other)
                ));
            }
        };
        tools.push(ToolSpec {
            name: name.to_string(),
            // 821: `t.get("description") or ""` - a tool the request spells no
            // description for carries the empty string, not nothing: the tools the
            // template reads and the tools grammar spells both get it
            // (basalt @ 0db0a4faa serve/frontend.py 821).
            description: Some(
                tool.get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
            ),
            parameters_json: parameters.to_string(),
        });
    }
    // `stable_tool_order` (serve/frontend.py 574-604) keeps the order a client has
    // used before for the prompt prefix; Flowtilla keeps the order sent, as LC1
    // does, and the reorder is left to the adapter.
    Ok(tools)
}

/// `_object_list` (basalt @ 0db0a4faa serve/frontend.py 563-575): a list of objects from `value`. A
/// missing or null field is empty, a double-encoded JSON string decodes, and
/// anything else that is not a list of objects is the refusal naming `key`.
///
/// # Errors
///
/// `{key} must be a list of objects`, and the same with
/// ` (a string was sent that is not JSON)` for a string that is not JSON.
fn object_list(fields: &Map<String, Value>, key: &str) -> Result<Vec<Value>, String> {
    let refused = format!("{key} must be a list of objects");
    let value = match fields.get(key) {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(value) => value,
    };
    // A double-encoded JSON string decodes; a list is taken as sent.
    match value {
        Value::Array(items) => object_items(items.clone(), refused),
        Value::String(text) => match serde_json::from_str::<Value>(text) {
            Ok(Value::Array(items)) => object_items(items, refused),
            Ok(_) => Err(refused),
            Err(_) => Err(format!("{refused} (a string was sent that is not JSON)")),
        },
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::Object(_) => Err(refused),
    }
}

/// `_object_list`'s `all(isinstance(m, dict))` over one list: its objects, or the
/// refusal naming the field.
fn object_items(items: Vec<Value>, refused: String) -> Result<Vec<Value>, String> {
    if items.iter().all(Value::is_object) {
        Ok(items)
    } else {
        Err(refused)
    }
}

/// A JSON value's Python `type(...).__name__`, for a tools refusal's tail
/// (`basalt @ 0db0a4faa serve/frontend.py` 632-633).
fn python_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(number) if number.is_i64() || number.is_u64() => "int",
        Value::Number(_) => "float",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

// ---- the response format (serve/api/structured.py 42-60) ---------------------------------------

/// `anthropic_format`: the chat path's response format for an Anthropic request's
/// `output_config.format`, or the older top-level `output_format`, or none for
/// plain text. [`check_format`] judges the shape it builds, and its refusals are
/// reworded to the field the request used, as the Python rewords them.
///
/// # Errors
///
/// `{field}.type must be json_schema` and [`check_format`]'s own texts with
/// `response_format` replaced by the field.
fn anthropic_format(fields: &Map<String, Value>) -> Result<ResponseFormat, String> {
    let (value, source) = format_field(fields);
    let Some(value) = value else {
        return Ok(ResponseFormat::None);
    };
    // 52-53: only a json_schema mapping is taken.
    let mapping = value
        .as_object()
        .filter(|format| format.get("type").and_then(Value::as_str) == Some("json_schema"));
    let Some(mapping) = mapping else {
        return Err(format!("{source}.type must be json_schema"));
    };
    let response_format = json!({
        "type": "json_schema",
        "json_schema": {"name": "output", "schema": mapping.get("schema").cloned().unwrap_or(Value::Null)},
    });
    // 56-58: `check_format`'s refusals name `response_format`; the Python replaces
    // it with the field the request actually used.
    check_format(Some(&response_format)).map_err(|message| {
        message
            .replace("response_format.json_schema", source)
            .replace("response_format", source)
    })
}

/// The format the request names and the sentence that names it: `output_config.format`
/// first, then the older top-level `output_format` (basalt @ 0db0a4faa serve/api/structured.py 45-50).
fn format_field(fields: &Map<String, Value>) -> (Option<&Value>, &'static str) {
    let nested = fields
        .get("output_config")
        .and_then(Value::as_object)
        .and_then(|output| output.get("format"))
        .filter(|value| !value.is_null());
    match nested {
        Some(value) => (Some(value), "output_config.format"),
        None => match fields.get("output_format").filter(|value| !value.is_null()) {
            Some(value) => (Some(value), "output_format"),
            None => (None, "output_config.format"),
        },
    }
}

// ---- the cap and the stops (serve/handler.py 120-133, serve/util/text.py 89-105) ----------------

/// `max_tokens` through `_checked_max_tokens(req, "max_tokens")`
/// (basalt @ 0db0a4faa serve/handler.py 120-133): an integer that is not a bool
/// and is `>= -1`, where `None`, `0` and `-1` are the rest of the context - the
/// value LC1's `max_new_of` answers for those. `max_completion_tokens` is the
/// chat path's key and is not read here.
///
/// # Errors
///
/// `max_tokens: expected an integer, not {value!r}` and
/// `max_tokens: expected an integer >= -1, not {value!r}`.
fn max_tokens_of(fields: &Map<String, Value>) -> Result<u32, String> {
    const KEY: &str = "max_tokens";
    let Some(value) = fields.get(KEY) else {
        return Ok(0);
    };
    if value.is_null() {
        return Ok(0);
    }
    // Python's `isinstance(v, bool) or not isinstance(v, int)`: a whole JSON
    // number, no float and no bool. A number over `i64` is a whole positive one.
    let whole = match value {
        Value::Number(number) => number
            .as_i64()
            .or_else(|| number.as_u64().map(|big| i64::try_from(big).unwrap_or(i64::MAX))),
        Value::Null | Value::Bool(_) | Value::String(_) | Value::Array(_) | Value::Object(_) => None,
    };
    let Some(wanted) = whole else {
        return Err(format!("{KEY}: expected an integer, not {}", py_repr(value)));
    };
    if wanted < -1 {
        return Err(format!("{KEY}: expected an integer >= -1, not {}", py_repr(value)));
    }
    // `-1` is the rest of the context, and the rest of the context is what 0 says
    // to the engine; a cap over `u32` is the largest one it can carry.
    Ok(u32::try_from(wanted.max(0)).unwrap_or(u32::MAX))
}

/// `stop_strings` (basalt @ 0db0a4faa serve/util/text.py 89-105) for an Anthropic
/// request: `stop` wins when the body has one and LC1's [`stop_of`] reads it, else
/// `stop_sequences`, a list of strings with the empties dropped.
///
/// # Errors
///
/// `stop must be a string or a list of strings`, `stop takes at most 4 strings`
/// and `stop_sequences must be a list of strings`.
fn anthropic_stop(fields: &Map<String, Value>) -> Result<Vec<String>, String> {
    // 92-98: `stop` is read when it is there and not null, empties dropped, and
    // the chat path's own limit and words with it.
    if fields.get("stop").is_some_and(|value| !value.is_null()) {
        return stop_of(fields);
    }
    // 99-102: `stop_sequences` is a list of strings; a null is no stop at all.
    let Some(value) = fields.get("stop_sequences").filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    let Some(items) = value.as_array() else {
        return Err("stop_sequences must be a list of strings".to_string());
    };
    let mut stops = Vec::with_capacity(items.len());
    for item in items {
        let Value::String(text) = item else {
            return Err("stop_sequences must be a list of strings".to_string());
        };
        // 104: the empties are dropped.
        if !text.is_empty() {
            stops.push(text.clone());
        }
    }
    Ok(stops)
}

// ---- the billing stamp (serve/frontend.py 747-771) ---------------------------------------------

/// Pins Claude Code's per-request billing stamp to f's, so the system prompt is
/// the same on every turn and the cached prefix survives.
///
/// Python: basalt @ 0db0a4faa serve/frontend.py 750-771 `pin_billing_stamp`. The
/// header at the start of the system prompt carries a `cch=` value that changes on
/// every request and a `cc_version` 4th part that changes on every session; left
/// alone they change the prompt ahead of the cached prefix. Only a header at the
/// very start of the system text is touched, and only inside its first 160
/// characters. A string that does not start with the header is returned as it is.
#[must_use]
pub fn pin_billing_stamp(system: &str) -> String {
    if !system.starts_with(BILLING_HEADER) {
        return system.to_string();
    }
    // Python indexes a str by code point, so the walk is over chars.
    let mut chars: Vec<char> = system.chars().collect();
    let header = BILLING_HEADER.chars().count();
    // `cch=<value>;`: the per-request stamp, pinned to f's when its value is at most
    // 16 characters and starts inside the first 160.
    if let Some(at) = char_find(&chars, "cch=", header).filter(|found| *found <= 160) {
        let value = at.saturating_add("cch=".chars().count());
        if let Some(end) = char_find(&chars, ";", value).filter(|end| *end > value && end.saturating_sub(value) <= 16) {
            for slot in chars.iter_mut().take(end).skip(value) {
                *slot = 'f';
            }
        }
    }
    // `cc_version=<a>.<b>.<c>.<tail>;`: the per-session stamp, its 4th part and
    // beyond pinned to f's when at most 64 characters long.
    if let Some(at) = char_find(&chars, "cc_version=", 0).filter(|found| *found <= 160) {
        let value = at.saturating_add("cc_version=".chars().count());
        if let Some(end) = char_find(&chars, ";", at).filter(|end| *end > value && end.saturating_sub(value) <= 64) {
            // Python's `system[v:end].split(".")`: the version's own parts, and the
            // 4th and beyond are the session's stamp.
            let version: String = chars
                .get(value..end)
                .map_or(String::new(), |part| part.iter().collect());
            let parts: Vec<&str> = version.split('.').collect();
            if parts.len() > 3 {
                let kept = parts.get(..3).map_or(String::new(), |head| head.join("."));
                let tail = value.saturating_add(kept.chars().count()).saturating_add(1);
                for slot in chars.iter_mut().take(end).skip(tail) {
                    *slot = 'f';
                }
            }
        }
    }
    chars.into_iter().collect()
}

/// `str.find(needle, start)` as a character index, `None` when the needle is not
/// there. Python's `find` counts code points, so this walks chars.
fn char_find(chars: &[char], needle: &str, start: usize) -> Option<usize> {
    let needle: Vec<char> = needle.chars().collect();
    if needle.is_empty() || start >= chars.len() {
        return None;
    }
    let mut index = start;
    while index < chars.len() {
        let stop = index.saturating_add(needle.len());
        if chars.get(index..stop) == Some(needle.as_slice()) {
            return Some(index);
        }
        index = index.saturating_add(1);
    }
    None
}

/// The Anthropic 404 body for a name that serves nothing, or no name where
/// several models are configured (basalt @ 0db0a4faa serve/handler.py 1059-1070
/// `_unknown_model`): the `type: "error"` envelope with `not_found_error`, the
/// keys in the order Python's `json.dumps` writes them (`serve/handler.py` 439,
/// no `sort_keys`).
#[must_use]
pub fn unknown_model_body(name: Option<&str>) -> String {
    let message = match name {
        None => "model: required".to_string(),
        Some(name) => format!("model: {name}"),
    };
    format!(
        "{{\"type\": \"error\", \"error\": {{\"type\": \"not_found_error\", \"message\": {}}}}}",
        py_string(&message)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // `messages_request`'s reasoning, panicking on a refusal the test does not want.
    fn reasoning(body: Value, defaults: &ChatDefaults) -> ReasoningSpec {
        let Value::Object(fields) = body else {
            panic!("the body must be a JSON object, got: {body}")
        };
        match messages_request(&fields, None, defaults, false, true) {
            Ok(request) => request.reasoning,
            Err(message) => panic!("the body must translate, refused with: {message}"),
        }
    }

    // `count_tokens_request`'s reasoning, panicking on a refusal the test does not want.
    fn counted(body: Value, defaults: &ChatDefaults) -> ReasoningSpec {
        let Value::Object(fields) = body else {
            panic!("the body must be a JSON object, got: {body}")
        };
        match count_tokens_request(&fields, defaults, true) {
            Ok((_messages, _tools, reasoning, _format)) => reasoning,
            Err(message) => panic!("the count must translate, refused with: {message}"),
        }
    }

    #[test]
    fn a_server_default_effort_that_means_off_turns_thinking_off() {
        // basalt @ 0db0a4faa serve/service.py 1401-1403: prepare runs
        // thinking_kwargs before thinking_on (1504/1628), and thinking_kwargs
        // applies the server's default through effort_kwargs - so a default of
        // "none" (one the EFFORT map answers None for, serve/frontend.py
        // 111-112) names enable_thinking false for a request that names no
        // effort and no switch, and thinking_on is false. The count route shares
        // the switch: `_count_tokens` renders with the same kwargs through
        // `encode_prompt` (serve/handler.py 1584-1589, serve/service.py 1409).
        let defaults = ChatDefaults {
            reasoning_effort: Some("none".to_string()),
            ..ChatDefaults::default()
        };
        let body = json!({"messages": [{"role": "user", "content": "u"}]});
        let got = reasoning(body.clone(), &defaults);
        assert!(!got.thinking, "a server default effort of none is off");
        assert_eq!(got.effort, None);
        let counted = counted(body, &defaults);
        assert!(!counted.thinking, "the count route shares the switch");
        assert_eq!(counted.effort, None);
    }

    #[test]
    fn a_request_effort_beats_a_server_default_that_means_off() {
        // serve/service.py 1401: the default fills only a request that names no
        // effort and no switch, so "high" beats a "none" default.
        let defaults = ChatDefaults {
            reasoning_effort: Some("none".to_string()),
            ..ChatDefaults::default()
        };
        let body = json!({"messages": [{"role": "user", "content": "u"}],
                          "output_config": {"effort": "high"}});
        let got = reasoning(body, &defaults);
        assert!(got.thinking);
        assert_eq!(got.effort.as_deref(), Some("high"));
    }

    #[test]
    fn a_disabled_thinking_beats_a_server_default_that_means_off() {
        // The request's own off is enable_thinking false in the kwargs
        // (serve/frontend.py 827-828), so thinking_kwargs leaves it alone
        // (serve/service.py 1401: "enable_thinking" in kwargs) and thinking_on
        // is false whatever the default says.
        let defaults = ChatDefaults {
            reasoning_effort: Some("none".to_string()),
            ..ChatDefaults::default()
        };
        let body = json!({"messages": [{"role": "user", "content": "u"}],
                          "thinking": {"type": "disabled"}});
        let got = reasoning(body, &defaults);
        assert!(!got.thinking);
        assert_eq!(got.effort, None);
    }

    #[test]
    fn decimal_unicode_decimal_digits() {
        assert_eq!(decimal("１００"), Some(100));
        assert_eq!(decimal("-１２"), Some(-12));
        assert_eq!(decimal(" １２ "), Some(12));
        assert_eq!(decimal("１２3"), Some(123));
    }

    #[test]
    fn decimal_digit_not_decimal_and_non_digits() {
        assert_eq!(decimal("²"), None);
        assert_eq!(decimal("0x10"), None);
    }

    #[test]
    fn decimal_ascii_unchanged() {
        assert_eq!(decimal("-7"), Some(-7));
    }
}
