//! The chat body going down: the `OpenAI` request's fields as the engine's
//! [`GenRequest`](flowtilla_engine::generate::GenRequest), every refusal in the
//! Python's own words (LC1, `docs/plan.md` §6).
//!
//! Python: `serve/handler.py` 1036-1058 `_openai`'s checks and
//! `serve/frontend.py`'s `openai_to_messages` (L669-745) with its
//! `_object_list` (L554-566), `_parts_of`/`_text_of` (L206-230, L75-92) and
//! `effort_kwargs`/`llama_budget` (L104-141); `serve/api/grammar.py`,
//! `serve/api/structured.py`, `serve/api/logprobs.py`, `serve/api/logit_bias.py`
//! and `serve/util/text.py`'s `stop_strings`.

use crate::documents;
use flowtilla_engine::generate::{
    ChatMessage, ContentPart, GenRequest, Prompt, ReasoningSpec, Role, Sampling, ToolCall, ToolChoice, ToolSpec,
};
use flowtilla_engine::media::ImageSources;
use flowtilla_engine::pydigits;
use serde_json::{Map, Value};

/// Python's `bool(value)` on a JSON value (`serve/handler.py` 1053, 1061
/// read `stream` this way): everything is true except `null`/`false`, a
/// number equal to zero, an empty string, an empty list and an empty object.
#[must_use]
pub fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(on) => *on,
        // `bool(-0.0)` is false too, and `-0.0 == 0.0` compares true here.
        Value::Number(n) => n.as_f64().is_some_and(|number| number != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

/// The token cap: `max_completion_tokens` then `max_tokens`, Python's
/// `_checked_max_tokens` (`serve/handler.py` 120-133) whole: a `None` is no
/// budget, `0` is no budget either - `if not picked and v` skips it and asks
/// the next key - `-1` is the rest of the context, which the engine reads as
/// "no cap", and a bool, a non-integer or a number below -1 raises: the 400
/// `serve/handler.py` 845-848 answers, with the checker's own words in
/// `Err`. The first key with a value that is not `0` names the cap, and the
/// keys after it are still checked.
///
/// # Errors
///
/// The checker's own message for a value that is not a whole integer `>= -1`,
/// which is the 400 `invalid_request_error` the route answers with.
pub fn max_new_of(fields: &serde_json::Map<String, Value>) -> Result<u32, String> {
    max_new_of_keys(fields, ["max_completion_tokens", "max_tokens"])
}

/// [`max_new_of`] with the key order given: `max_tokens` first is the
/// completions route's `serve/handler.py` 1401
/// `_checked_max_tokens(req, "max_tokens", "max_completion_tokens")`.
fn max_new_of_keys(fields: &Map<String, Value>, keys: [&str; 2]) -> Result<u32, String> {
    let mut picked: i64 = 0;
    for key in keys {
        let Some(value) = fields.get(key) else { continue };
        if value.is_null() {
            continue;
        }
        // Python's `isinstance(v, int) and not isinstance(v, bool)`: a whole
        // JSON number, no float and no bool - whatever `json.loads` made of
        // `true`. A number over `i64` is a whole positive one for this check.
        let whole = match value {
            Value::Number(n) => n
                .as_i64()
                .or_else(|| n.as_u64().map(|big| i64::try_from(big).unwrap_or(i64::MAX))),
            Value::Null | Value::Bool(_) | Value::String(_) | Value::Array(_) | Value::Object(_) => None,
        };
        let Some(wanted) = whole else {
            return Err(format!("{key}: expected an integer, not {}", py_repr(value)));
        };
        if wanted < -1 {
            return Err(format!("{key}: expected an integer >= -1, not {wanted}"));
        }
        if picked == 0 && wanted != 0 {
            picked = wanted;
        }
    }
    // `-1` is the rest of the context, and the rest of the context is what 0
    // says to the engine; a cap over `u32` is the largest one it can carry.
    Ok(u32::try_from(picked.max(0)).unwrap_or(u32::MAX))
}

/// A JSON value as the Python's `f"{v!r}"` names it in the checker's message:
/// `True`/`False`, a quoted string, a number as it stands (the structured
/// values keep their JSON shape - Python's `repr` would put single quotes in
/// them, and no budget is ever one).
#[must_use]
pub fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::String(text) => format!("'{text}'"),
        Value::Number(n) => n.to_string(),
        Value::Array(_) | Value::Object(_) => value.to_string(),
    }
}

/// The `messages` field as Python's `openai_to_messages` takes it
/// (`serve/frontend.py` 669-675): `_object_list` (`serve/frontend.py`
/// 554-562) first - a missing or `null` field is empty, a double-encoded JSON
/// string decodes, and anything else that is not a list of objects raises
/// `messages must be a list of objects` (a string that is not JSON says so) -
/// then, per message in order, the role must be a non-empty string
/// (`serve/frontend.py::openai_to_messages`, "each message must have a string role"),
/// the content one of the shapes [`message_text`] accepts, a document in
/// the content is expanded, and only then the content's text parts are
/// read - the order `openai_to_messages` runs `_parts_of` on one message
/// before it reads the next (`serve/frontend.py::openai_to_messages`,
/// `serve/frontend.py::_parts_of`). Every raise is the
/// 400 `invalid_request_error` of `serve/handler.py` 863-867, with the
/// raiser's own words.
///
/// # Errors
///
/// The `ValueError` text of Python's `openai_to_messages` and `_object_list`,
/// which is the message of the 400 the route answers with.
pub fn messages_of(fields: &serde_json::Map<String, Value>) -> Result<Vec<Value>, String> {
    let items: Vec<Value> = match fields.get("messages") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => items.clone(),
        Some(Value::String(text)) => match serde_json::from_str::<Value>(text) {
            Ok(Value::Array(items)) => items,
            Ok(_) => return Err("messages must be a list of objects".to_string()),
            Err(_) => {
                return Err("messages must be a list of objects (a string was sent that is not JSON)".to_string())
            }
        },
        Some(Value::Bool(_) | Value::Number(_) | Value::Object(_)) => {
            return Err("messages must be a list of objects".to_string())
        }
    };
    // `_object_list`'s `all(isinstance(m, dict))` scans the whole list before
    // the caller reads the first role: one non-object item is the list's own
    // error, whatever the roles say.
    if !items.iter().all(Value::is_object) {
        return Err("messages must be a list of objects".to_string());
    }
    for message in &items {
        let has_role = message
            .get("role")
            .and_then(Value::as_str)
            .is_some_and(|role| !role.is_empty());
        if !has_role {
            return Err("each message must have a string role".to_string());
        }
        // `_parts_of` checks the content's shape before it expands any
        // document, and expands documents before it reads any text part.
        match message.get("content") {
            None | Some(Value::Null | Value::String(_) | Value::Object(_) | Value::Array(_)) => {}
            Some(_) => return Err("content must be a string, list, or object".to_string()),
        }
        if let Some(content) = message.get("content") {
            let items: Vec<Value> = match content {
                Value::Array(items) => items.clone(),
                Value::Object(_) => vec![content.clone()],
                Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => Vec::new(),
            };
            if !items.is_empty() && documents::has_document(&Value::Array(items.clone())) {
                documents::expand_documents(&items)?;
            }
        }
        message_text(message)?;
    }
    Ok(items)
}

/// One message's text, with the shape rules of Python's `_parts_of`/`_text_of`
/// (`serve/frontend.py` 206-216, 75-92): a string, or a list (or a single
/// object) whose text parts [`part_text`] joins, is its text; a missing or
/// `null` content is no text at all (the empty string to the template - the
/// prompt here is text only); anything else raises the 400 the caller answers.
///
/// # Errors
///
/// The `ValueError` text of Python's `_parts_of` for a content that is none of
/// the shapes it takes.
fn message_text(message: &Value) -> Result<Option<String>, String> {
    match message.get("content") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(Value::Object(part)) => Ok(Some(part_text(part)?)),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                // A non-object part contributes nothing (`_text_of`'s
                // `isinstance(part, dict)`).
                if let Value::Object(part) = part {
                    text.push_str(&part_text(part)?);
                }
            }
            Ok(Some(text))
        }
        Some(Value::Bool(_) | Value::Number(_)) => Err("content must be a string, list, or object".to_string()),
    }
}

/// The text of one content part - `_text_of`'s per-part rule
/// (`serve/frontend.py` 85-91): a `type` of `"text"`, `"input_text"` or
/// missing/`null` carries the part's `text`, a missing or `null` one empty; a
/// `text` that is neither is the raise; every other part type (an image, a
/// video, a part named by a non-string `type`) carries no text here, as the
/// text-only template path skips it (`serve/frontend.py` 218-230 is the
/// image path, and the prompt here has no images yet).
///
/// # Errors
///
/// The `ValueError` text of Python's `_text_of` for a part whose `text` is not
/// a string.
fn part_text(part: &serde_json::Map<String, Value>) -> Result<String, String> {
    let carries_text = match part.get("type") {
        None | Some(Value::Null) => true,
        Some(Value::String(kind)) => kind == "text" || kind == "input_text",
        Some(Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_)) => false,
    };
    if !carries_text {
        return Ok(String::new());
    }
    match part.get("text") {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(_) => Err("content text must be a string".to_string()),
    }
}

/// The prompt text.
///
/// Flowtilla choice: the chat template is the Basalt adapter's (phase 2,
/// `docs/plan.md` §5), and the fake engine answers from its scripted reply
/// whatever the prompt says. This is the messages' text in order, so a real
/// template can replace it without touching the route. A message with no
/// content contributes nothing; a message with content contributes its
/// string or its parts' text ([`message_text`]).
#[must_use]
pub fn prompt_of(messages: &[Value]) -> String {
    messages
        .iter()
        .filter_map(|message| message_text(message).ok().flatten())
        .collect::<Vec<_>>()
        .join("\n")
}

/// The 404 of a model name that serves nothing, in the shape of the API
/// called: `_unknown_model` (`serve/handler.py` 1006-1017) answers the chat
/// path through `serve/api/responses.py` 46-47 `error_body` - `{"error":
/// {"message": ..., "type": "invalid_request_error", "param": "model",
/// "code": "model_not_found"}}`, in that key order - with `model is required`
/// where the request names no model and `The model '<name>' does not exist`
/// where it names one nothing serves.
#[must_use]
pub fn unknown_model_body(name: Option<&str>) -> String {
    let message = match name {
        None => "model is required".to_string(),
        Some(name) => format!("The model '{name}' does not exist"),
    };
    format!(
        "{{\"error\": {{\"message\": {}, \"type\": {}, \"param\": {}, \"code\": {}}}}}",
        crate::errors::py_string(&message),
        crate::errors::py_string("invalid_request_error"),
        crate::errors::py_string("model"),
        crate::errors::py_string("model_not_found")
    )
}

// The live per-request defaults (F2, task LC1 step 3).

/// The per-model defaults a request's own values sit on top of (F2): the
/// reasoning effort and budget the server was started with, the sampling
/// defaults, and whether the grammar is on. Python: the `Service` fields the
/// request reads through - `reasoning_effort` (`serve/config.py` 848
/// `--reasoning-effort`), `reasoning_budget_tokens` (851), the sampling
/// defaults (824-845, merged by `Service.with_defaults`,
/// `serve/service.py` 344-354) and `grammar` (778 `--grammar`).
///
/// The server passes this from its config (LC5); until then it is a parameter
/// with [`Default`]. The request's own values always win: a default fills a
/// field the request leaves out, never overrides one it names.
///
/// `answer_room` and `thinking_loop_tokens` are generation logic, not request
/// translation: they live here so the per-model figures travel together, and
/// [`flowtilla_engine::shaping`] (LA7) is what applies them to a reply - the
/// answer room keeps output tokens for closing the thinking and the answer
/// (`serve/service.py` 355-397), the thinking-loop guard ends a thinking that
/// repeats one token (`serve/service.py` 1978, 253). LC1 carries them; LA7
/// reads them.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatDefaults {
    /// The default reasoning effort (`--reasoning-effort`), the request's
    /// `reasoning_effort`/`reasoning.effort` winning when it names one.
    pub reasoning_effort: Option<String>,
    /// The default thinking budget in tokens (`--reasoning-budget-tokens`),
    /// the request's budget fields winning when it names one.
    pub reasoning_budget_tokens: Option<u32>,
    /// The sampling defaults (`--temperature` and friends), merged under the
    /// request's sampling by [`with_defaults`].
    pub sampling: Sampling,
    /// Whether the grammar is on (`--grammar`, default on): a JSON response
    /// format is enforced only with it (or `strict: true`), and the tools
    /// grammar is built only with it (or a strict tool).
    pub grammar: bool,
    /// The answer room (`--answer-room auto|N`): carried for LA7
    /// (`flowtilla_engine::shaping`), applied there, not here.
    pub answer_room: AnswerRoom,
    /// The thinking-loop guard (`--thinking-loop-tokens`, default 256, 0 =
    /// never): carried for LA7, applied there, not here.
    pub thinking_loop_tokens: u32,
}

/// The answer room of [`ChatDefaults`]: the output tokens kept for closing the
/// thinking and the answer (Python `--answer-room`, `serve/config.py` 867).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnswerRoom {
    /// `auto`: `max(512, cap // 4)`, at most half the cap
    /// (`ANSWER_RESERVE_MIN`, `serve/service.py` 63, 355-364).
    Auto,
    /// A fixed token count `N` (`N > 0`; 0 is none).
    Fixed(u32),
}

impl Default for ChatDefaults {
    /// The Python server's own defaults: no effort, no budget, no sampling
    /// override, the grammar on, the answer room automatic, the thinking-loop
    /// guard at 256 (`serve/config.py` 778, 848, 851, 867, 855).
    fn default() -> Self {
        Self {
            reasoning_effort: None,
            reasoning_budget_tokens: None,
            sampling: Sampling::default(),
            grammar: true,
            answer_room: AnswerRoom::Auto,
            thinking_loop_tokens: 256,
        }
    }
}

// The translation (task LC1 step 2): the OpenAI chat body as a GenRequest.

/// The `OpenAI` chat body as the engine's [`GenRequest`], every field P0a
/// froze, in the order Python's `serve/handler_chat.py::ChatRoutes._openai`
/// checks them: `serve/frontend.py::openai_to_messages` gives the messages,
/// the tools and the reasoning ask, then `forced_call` (the tool choice), the
/// response format and its grammar gate, the sampling, `n`,
/// `stream_options`, `return_progress`, the cap, the grammar, the stop
/// strings, the logprobs and the logit bias.
///
/// `session` is the affinity key the route already computed (the session id,
/// [`flowtilla_api::affinity::session_key`]'s `Some`); `defaults` are the
/// per-model defaults the request's own values sit on; `gbnf_grammar` is the
/// server's `--gbnf-grammar` option (`serve/config.py` 784), which gates the
/// request's own `grammar`/`grammar_schema` - the server passes it from its
/// config (LC5), so here it is a parameter.
///
/// # Errors
///
/// The Python's own `ValueError` text for every refusal, which is the message
/// of the 400 `invalid_request_error` the route answers with
/// (`serve/handler.py` 845-848, 863-867).
pub fn chat_request(
    fields: &Map<String, Value>,
    session: Option<String>,
    defaults: &ChatDefaults,
    gbnf_grammar: bool,
) -> Result<GenRequest, String> {
    // `serve/frontend.py::openai_to_messages` - the messages and the tools.
    let messages = messages_to_chat(fields)?;
    let tools = tools_of(fields)?;
    // `openai_to_messages` reads the reasoning ask too (`chat_template_kwargs`,
    // `reasoning_budget`, `reasoning_effort` / `reasoning.effort` and the
    // template's `reasoning_effort`), so `reasoning_of` answers here - before
    // `forced_call` and `check_format`, as `ChatRoutes::_openai` runs
    // `openai_to_messages` first.
    let reasoning = reasoning_of(fields, defaults)?;
    // 1038: forced_call(tool_choice, tools, ...) - a bad choice is a 400.
    let tool_choice = tool_choice_of(fields, &tools)?;
    // serve/frontend.py 1005-1006: forced_call returns (None, None) for "none",
    // so a none choice offers no tools to the engine or the tools grammar.
    let tools = if matches!(tool_choice, ToolChoice::None) {
        Vec::new()
    } else {
        tools
    };
    // 1039-1040: check_format + require_grammar.
    let response_format = check_format(fields.get("response_format"))?;
    require_grammar(&response_format, defaults.grammar)?;
    // 1041: checked_sampling - a sampling value out of range is a 400.
    let mut sampling = sampling_of(fields)?;
    // 1042: checked_n - one choice per request.
    checked_n(fields)?;
    // 1043: checked_stream_options - include_usage (validated here; the route
    // reads it for the stream's final chunk through
    // [`stream_options_include_usage`]).
    stream_options_include_usage(fields)?;
    // 1044 require_more_samplers and 1045 checked_return_progress: the horde
    // samplers' --more-samplers gate is a server option that arrives with the
    // config (LC5); return_progress streams llama.cpp's prompt_progress, which
    // this engine does not report. Both are checked for their refusals only.
    checked_return_progress(fields)?;
    // 1046: _checked_max_tokens - 0/-1 is the rest of the context.
    let max_new = max_new_of(fields)?;
    // 1047: _explicit_grammar - the request's own grammar, or what its tools
    // and response format ask for.
    let grammar = chat_grammar_of(fields, &tools, &tool_choice, &response_format, defaults, gbnf_grammar)?;
    // 1049: stop_strings - likewise a bad stop.
    let stop = stop_of(fields)?;
    // 1052: checked_logprobs.
    let logprobs = logprobs_of(fields)?;
    // 1055: checked_bias - the logit bias, into the sampling.
    sampling.logit_bias = logit_bias_of(fields)?;
    // The server's sampling defaults under the request's own values (F2):
    // Service.with_defaults (serve/service.py 344-354).
    let sampling = with_defaults(&sampling, &defaults.sampling);
    Ok(GenRequest {
        input: Prompt::Messages(messages),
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
        // IR-9: `serve/api/openai.py` 106 passes `stream_tools=bool(req.get("stream"))` -
        // the same `stream` read the handler's `truthy` (serve/handler.py 1053, 1061) is.
        stream_tools: truthy(fields.get("stream").unwrap_or(&Value::Null)),
        tag: None,
        // The gate (C): this route's translation carries the messages down to a
        // non-empty `reasoning_content` of ANY role (`serve/frontend.py`
        // 690-695), the tools and the choice with them, and a document part
        // (`document`, `file`, `input_file`) is expanded into text and page
        // images by [`parts_of`] (`serve/frontend.py::_parts_of` ->
        // `expand_documents`), as in the Anthropic route (LD-R slice b) and
        // the Responses route (LD-R slice c1).
        render_ok: true,
        image_access: ImageSources::default(),
        video_max_tokens: None,
        answer_now: None,
    })
}

/// The completions body going down: `POST /v1/completions` as a
/// [`GenRequest`], every refusal in the Python's own words.
///
/// Python: `serve/handler.py` 1381-1411 `_completions` (basalt-live-main @
/// 0db0a4faa): the raw prompt continues as the model writes it - no thinking
/// split ([`ReasoningSpec::raw`] names the whole reply), no tools; `suffix`
/// is the text the model reads after the prompt (an infill), `echo` is the
/// route's. `session` and `defaults` are as in [`chat_request`], and so is
/// the horde-samplers gap [`sampling_of`] carries.
///
/// # Errors
///
/// The Python's own `ValueError` text for every refusal, which is the message
/// of the 400 `invalid_request_error` the route answers with.
pub fn completions_request(
    fields: &Map<String, Value>,
    session: Option<String>,
    defaults: &ChatDefaults,
    gbnf_grammar: bool,
) -> Result<GenRequest, String> {
    // 1388-1396: req.get("prompt") - a string, or a list of exactly one.
    let prompt = match fields.get("prompt") {
        Some(Value::Array(items)) => {
            // 1390-1391: not all(isinstance(x, str)).
            if !items.iter().all(Value::is_string) {
                return Err(
                    "prompt: a string or a list of strings (one completion; a list of one is taken)".to_string(),
                );
            }
            // 1392-1393: len(prompt) != 1.
            if items.len() != 1 {
                return Err("prompt: a list names exactly one prompt (n is not supported)".to_string());
            }
            // 1394: prompt = prompt[0] - the two checks above made the one
            // item a string, so only its text is ever taken.
            let Some(Value::String(one)) = items.first() else {
                return Err("prompt: a list names exactly one prompt (n is not supported)".to_string());
            };
            one.clone()
        }
        Some(Value::String(text)) => text.clone(),
        // 1395-1396: not isinstance(prompt, str) - absent and null included.
        Some(_) | None => return Err("prompt: a string or a list of strings".to_string()),
    };
    // 1397: checked_n - one completion per request, as in _openai.
    checked_n(fields)?;
    // 1398-1400: the infill suffix - None is no suffix, a non-string is a 400.
    let suffix = match fields.get("suffix") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(_) => return Err("suffix: a string".to_string()),
    };
    // 1401: echo is the route's (its writer holds the prompt into the reply);
    // nothing to check here.
    // 1402: _checked_max_tokens(req, "max_tokens", "max_completion_tokens").
    let max_new = max_new_of_keys(fields, ["max_tokens", "max_completion_tokens"])?;
    // 1404: stop_strings - a bad stop is a 400 before streaming, as in _openai.
    let stop = stop_of(fields)?;
    // 1405: _sampling_from_raw(kobold=False) - the chat path's samplers.
    let mut sampling = sampling_of(fields)?;
    // 1406-1408: `sampling[GRAMMAR_KEY] = dict(spec, think=False)` - a raw
    // completion holds its grammar from the first generated token, the engine
    // key being the compact spec with `think: false` appended as its LAST key.
    let grammar = compact(request_grammar(fields, gbnf_grammar)?.map(|spec| with_think_false(&spec)))?;
    // 1411: checked_bias - the logit bias, into the sampling.
    sampling.logit_bias = logit_bias_of(fields)?;
    // The server's sampling defaults under the request's own values (F2):
    // Service.with_defaults (serve/service.py 344-354).
    let sampling = with_defaults(&sampling, &defaults.sampling);
    // The reply continues the prompt; Python's infill reads the suffix after
    // it, so the one engine prompt is the two texts joined (`raw: true`
    // leaves the reply whole - the handler shapes the rest).
    Ok(GenRequest {
        input: Prompt::Text(format!("{prompt}{suffix}")),
        max_new,
        sampling,
        stop,
        logprobs: None,
        tools: Vec::new(),
        tool_choice: ToolChoice::Auto,
        grammar,
        // Python's raw completions path (`serve/handler_raw.py::RawRoutes._completions`)
        // never calls `format_kwargs`, so a completion carries no response format.
        response_format: None,
        session,
        pin_session: false,
        reasoning: ReasoningSpec {
            raw: true,
            // Python's completions run raw (`run_raw`), with no thinking at
            // all (serve/handler.py 1430).
            thinking: false,
            ..ReasoningSpec::default()
        },
        // IR-9: `run_raw` has no tool parser (serve/service.py 2387-2639): the
        // flag decides nothing on this path, and the S1719 default stands.
        stream_tools: true,
        tag: None,
        // The gate (C): a completions request is a `Prompt::Text`, never a message
        // list, so there is nothing for a render to gate. LD-R.
        render_ok: false,
        // MV1b slice 1: the route stamps the real per-connection policy and the
        // model's video budget on the request before the turn runs; the
        // translation leaves the defaults (the remote policy with nothing
        // allowed, `serve/engine/image_source.py` 3-5).
        image_access: ImageSources::default(),
        video_max_tokens: None,
        answer_now: None,
    })
}

#[allow(clippy::type_complexity)]
/// The `/apply-template` body going down: what the model's chat template needs
/// to render a prompt - the messages, the tools, the reasoning ask and the
/// response format - with no generation, no cap and no sampling.
///
/// Python: `serve/handler_raw.py::RawRoutes._apply_template`:
/// `serve/frontend.py::openai_to_messages` gives the messages
/// ([`messages_to_chat`]), the tools ([`tools_of`]) and the reasoning ask
/// ([`reasoning_of`]); then `forced_call(req.get("tool_choice"), tools, ...)`
/// is [`tool_choice_of`], and - exactly as [`chat_request`] reads it - a
/// `ToolChoice::None` choice offers no tools to the template; then
/// `check_format(req.get("response_format"))` is [`check_format`] and
/// `dialect.format_kwargs(...)` is [`render_format`]'s chat-shaped format.
/// The reasoning ask is read inside `openai_to_messages`, before
/// `forced_call` and `check_format`, not through a later `thinking_kwargs`
/// call.
/// [`ChatDefaults`] is the server's defaults [`reasoning_of`] sits on.
///
/// # Errors
///
/// The Python's own `ValueError` text for every refusal, which is the message
/// of the 400 `invalid_request_error` the route answers with: the messages of
/// [`messages_to_chat`], the tools of [`tools_of`], then the reasoning words
/// of [`reasoning_of`], then the choice of [`tool_choice_of`], then the
/// format of [`check_format`], in that order.
pub fn template_request(
    fields: &Map<String, Value>,
    defaults: &ChatDefaults,
) -> Result<(Vec<ChatMessage>, Vec<ToolSpec>, ReasoningSpec, Option<Value>), String> {
    // `RawRoutes._apply_template`: `openai_to_messages` - the messages and
    // the tools.
    let messages = messages_to_chat(fields)?;
    let tools = tools_of(fields)?;
    // `openai_to_messages` reads the reasoning ask too (`chat_template_kwargs`,
    // `reasoning_budget`, `reasoning_effort` / `reasoning.effort` and the
    // template's `reasoning_effort`), so `reasoning_of` answers here - before
    // `forced_call` and `check_format`.
    let reasoning = reasoning_of(fields, defaults)?;
    // `forced_call(req.get("tool_choice"), tools, ...)` - a bad choice is a
    // 400, and forced_call returns (None, None) for "none", so a none choice
    // offers no tools to the template either.
    let tools = if matches!(tool_choice_of(fields, &tools)?, ToolChoice::None) {
        Vec::new()
    } else {
        tools
    };
    // `check_format(req.get("response_format"))`.
    let format = check_format(fields.get("response_format"))?;
    Ok((messages, tools, reasoning, render_format(&format)))
}

/// `n` (`serve/api/openai.py` 26-31 `checked_n`): this server answers one
/// choice per request, so anything but 1 (or absent/null) is a 400.
///
/// # Errors
///
/// `n: only 1 choice per request, not {n!r}`.
pub fn checked_n(fields: &Map<String, Value>) -> Result<(), String> {
    let Some(value) = fields.get("n") else { return Ok(()) };
    if value.is_null() {
        return Ok(());
    }
    let whole = value.as_i64() == Some(1);
    if !whole {
        return Err(format!("n: only 1 choice per request, not {}", py_repr(value)));
    }
    Ok(())
}

/// `stream_options.include_usage` (`serve/api/openai.py` 34-49
/// `checked_stream_options`): True when the stream ends with `OpenAI`'s
/// usage-only chunk. A request that does not stream has no stream to end and
/// is answered as if the flag were absent; other `stream_options` keys are
/// ignored.
///
/// # Errors
///
/// `stream_options: expected an object` or
/// `stream_options.include_usage: expected a boolean`.
pub fn stream_options_include_usage(fields: &Map<String, Value>) -> Result<bool, String> {
    let Some(options) = fields.get("stream_options") else {
        return Ok(false);
    };
    if options.is_null() {
        return Ok(false);
    }
    let Value::Object(options) = options else {
        return Err("stream_options: expected an object".to_string());
    };
    let Some(usage) = options.get("include_usage") else {
        return Ok(false);
    };
    if usage.is_null() {
        return Ok(false);
    }
    let Value::Bool(usage) = usage else {
        return Err("stream_options.include_usage: expected a boolean".to_string());
    };
    Ok(*usage && truthy(fields.get("stream").unwrap_or(&Value::Null)))
}

/// `return_progress` (`serve/api/openai.py` 17-23 `checked_return_progress`):
/// anything but a boolean is a 400. The flag itself streams llama.cpp's
/// `prompt_progress`, which this engine does not report, so only the refusal
/// is ported.
///
/// # Errors
///
/// `return_progress: expected a boolean, not {value!r}`.
pub fn checked_return_progress(fields: &Map<String, Value>) -> Result<(), String> {
    let Some(value) = fields.get("return_progress") else {
        return Ok(());
    };
    if value.is_null() {
        return Ok(());
    }
    if !value.is_boolean() {
        return Err(format!("return_progress: expected a boolean, not {}", py_repr(value)));
    }
    Ok(())
}

/// The stop strings (`serve/util/text.py` 79-95 `stop_strings`): the request's
/// `stop` (a string or a list of strings), empties dropped; at most `OpenAI`'s
/// four.
///
/// # Errors
///
/// `stop must be a string or a list of strings` or
/// `stop takes at most 4 strings`.
pub fn stop_of(fields: &Map<String, Value>) -> Result<Vec<String>, String> {
    const OPENAI_MAX_STOP: usize = 4;
    let Some(value) = fields.get("stop") else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let stops: Vec<String> = match value {
        Value::String(one) => vec![one.clone()],
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let Value::String(text) = item else {
                    return Err("stop must be a string or a list of strings".to_string());
                };
                out.push(text.clone());
            }
            out
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::Object(_) => {
            return Err("stop must be a string or a list of strings".to_string())
        }
    };
    if stops.len() > OPENAI_MAX_STOP {
        return Err(format!("stop takes at most {OPENAI_MAX_STOP} strings"));
    }
    // Empties dropped (`[x for x in stop if x]`).
    Ok(stops.into_iter().filter(|s| !s.is_empty()).collect())
}

/// The logprob ask (`serve/api/logprobs.py` 18-28 `checked`): the alternatives
/// a request asks for (0..20), or None for none; `top_logprobs` needs
/// `logprobs: true`. `logprobs: true` alone is `Some(0)` - the token's own
/// logprob with no alternatives, which is what the engine's ` logprobs=0`
/// asks for and what the writer's `want_lp` keys on.
///
/// # Errors
///
/// `logprobs: expected true or false`, `top_logprobs: an integer from 0 to 20`
/// or `top_logprobs: requires logprobs to be true`.
pub fn logprobs_of(fields: &Map<String, Value>) -> Result<Option<u8>, String> {
    const MAX_TOP: i64 = 20;
    // `serve/api/logprobs.py` 22-26 `checked` validates only values that are not
    // None, so an explicit null is the absent case and is filtered out here.
    let on = fields.get("logprobs").filter(|v| !v.is_null());
    let top = fields.get("top_logprobs").filter(|v| !v.is_null());
    // `on is not None and not isinstance(on, bool)`.
    if let Some(on) = on {
        if !on.is_boolean() {
            return Err("logprobs: expected true or false".to_string());
        }
    }
    // `top is not None and (isinstance(top, bool) or not isinstance(top, int)
    // or not 0 <= top <= MAX_TOP)`.
    if let Some(top) = top {
        let whole = !top.is_boolean() && top.as_i64().is_some_and(|v| (0..=MAX_TOP).contains(&v));
        if !whole {
            return Err(format!("top_logprobs: an integer from 0 to {MAX_TOP}"));
        }
        // `top is not None and not on`.
        if !on.is_some_and(|v| v.as_bool().unwrap_or(false)) {
            return Err("top_logprobs: requires logprobs to be true".to_string());
        }
    }
    // `(top or 0) if on else None`.
    if !on.is_some_and(|v| v.as_bool().unwrap_or(false)) {
        return Ok(None);
    }
    let wanted = top.and_then(Value::as_i64).unwrap_or(0);
    u8::try_from(wanted)
        .map(Some)
        .map_err(|_| format!("top_logprobs: an integer from 0 to {MAX_TOP}"))
}

// The messages (task LC1 step 2): `openai_to_messages` as `Prompt::Messages`.

/// The request's `messages` as the conversation P0a's [`Prompt::Messages`]
/// carries (`serve/frontend.py` 669-745 `openai_to_messages`): each message's
/// role (a `developer` is a `system`), its content parts (text, and images as
/// [`ContentPart::Image`]), the assistant's `tool_calls` and a tool turn's
/// `tool_call_id`.
///
/// The refusals are the Python's own: `messages must be a list of objects` and
/// `each message must have a string role` from [`messages_of`],
/// `content must be a string, list, or object` and `content text must be a
/// string` from the content shapes, `reasoning_content must be a string`,
/// `tool_calls must be a list of objects (each with a "function" object)` and
/// `each tool call must have a string name` from the tool calls.
///
/// A turn's `reasoning_content` is carried too, on any role, so the message list
/// this answers with is the one Python's render reads whole.
///
/// # Errors
///
/// The `ValueError` text of `openai_to_messages`, `_parts_of`/`_text_of` and
/// `_checked_tool_call`, which is the message of the 400 the route answers.
fn messages_to_chat(fields: &Map<String, Value>) -> Result<Vec<ChatMessage>, String> {
    // `_object_list` + the role and content-text checks (`messages_of`), so a
    // malformed list is refused with the Python's words before any part is read.
    let messages = messages_of(fields)?;
    let mut out: Vec<ChatMessage> = Vec::with_capacity(messages.len());
    for (index, message) in messages.iter().enumerate() {
        let role = role_of(message)?;
        // `_late_system_to_user` (`serve/frontend.py` 548-551): the template
        // allows a system turn only first, so a system message after the first
        // becomes a user turn in place.
        let role = if role == Role::System && index > 0 {
            Role::User
        } else {
            role
        };
        let content = parts_of(message.get("content"))?;
        // `reasoning_content` (`serve/frontend.py` 686-695): a string or a 400,
        // and a non-empty one is stored on the turn - for ANY role, not an
        // assistant's alone - exactly as the Python keeps it on the message dict
        // the template reads. An empty string and a null stay `None`, which
        // renders like the key absent.
        let mut reasoning_content = None;
        if let Some(rc) = message.get("reasoning_content") {
            if !rc.is_null() && !rc.is_string() {
                return Err("reasoning_content must be a string".to_string());
            }
            reasoning_content = rc.as_str().filter(|text| !text.is_empty()).map(String::from);
        }
        let mut tool_calls = Vec::new();
        if truthy(message.get("tool_calls").unwrap_or(&Value::Null)) {
            tool_calls = tool_calls_of(message.get("tool_calls").unwrap_or(&Value::Null))?;
        }
        out.push(ChatMessage {
            role,
            content,
            tool_calls,
            // `_call_id` (`serve/frontend.py` 683-684): a tool turn's call id.
            tool_call_id: if role == Role::Tool {
                message.get("tool_call_id").and_then(Value::as_str).map(String::from)
            } else {
                None
            },
            name: message.get("name").and_then(Value::as_str).map(String::from),
            reasoning_content,
        });
    }
    // `_order_chat_tool_results` (`serve/frontend.py` 631-657): a complete run
    // of tool results is restored to its assistant's call order. The reorder
    // needs the call ids to match the results exactly; Flowtilla keeps the
    // order the client sent (the engine's session matches results to calls by
    // id, `docs/design.md` §5.4), so this is a no-op here and the Python's
    // reordering is left to the adapter that renders.
    Ok(out)
}

/// One message's role (`serve/frontend.py` 673-680): a non-empty string
/// ([`messages_of`] checked it), `developer` read as `system`. Flowtilla's
/// [`Role`] is closed, so a role outside the four is refused - Python keeps any
/// string and lets the template decide, which is the one place this translation
/// is stricter than the Python (the enum cannot carry an unknown role).
///
/// # Errors
///
/// `each message must have a string role` for a non-string or empty role, and
/// Flowtilla's own sentence for a role the closed enum cannot name.
fn role_of(message: &Value) -> Result<Role, String> {
    let role = message
        .get("role")
        .and_then(Value::as_str)
        .filter(|role| !role.is_empty())
        .ok_or_else(|| "each message must have a string role".to_string())?;
    match role {
        "system" | "developer" => Ok(Role::System),
        "user" => Ok(Role::User),
        "assistant" => Ok(Role::Assistant),
        "tool" => Ok(Role::Tool),
        other => Err(format!("each message must have a string role: '{other}' is not a role")),
    }
}

/// One message's content as its parts (`serve/frontend.py`::`_parts_of` with
/// `serve/frontend.py`::`_text_of`): a string is one text part; a list (or a
/// single object) is its parts, a text part a [`ContentPart::Text`], an image
/// part a [`ContentPart::Image`] by its source and a video part a
/// [`ContentPart::Video`] by its source and sampling; a missing or `null`
/// content is no parts. A document part is expanded first, by
/// [`documents::expand_documents`], into its text and page-image items, which
/// are then converted like any other part.
///
/// # Errors
///
/// `content must be a string, list, or object` and `content text must be a
/// string`, the Python's own, and [`documents::expand_documents`]'s `ValueError`
/// text for a document part.
pub(crate) fn parts_of(content: Option<&Value>) -> Result<Vec<ContentPart>, String> {
    let content = match content {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(value) => value,
    };
    // `_parts_of`: a dict is a one-item list; anything that is not a string,
    // list or object raises.
    let mut items: Vec<Value> = match content {
        Value::String(text) => return Ok(vec![ContentPart::Text(text.clone())]),
        Value::Object(_) => vec![content.clone()],
        Value::Array(items) => items.clone(),
        Value::Null | Value::Bool(_) | Value::Number(_) => {
            return Err("content must be a string, list, or object".to_string())
        }
    };
    // `_parts_of`: documents become their text and page images first, over
    // the whole list, so a document beside other parts is set off from them
    // by the padding `expand_documents` adds.
    if documents::has_document(&Value::Array(items.clone())) {
        items = documents::expand_documents(&items)?;
    }
    let mut parts = Vec::with_capacity(items.len());
    for item in &items {
        // `_parts_of`'s `isinstance(part, dict)` skip.
        let Value::Object(part) = item else { continue };
        if is_image_part(part) {
            parts.push(ContentPart::Image {
                url: image_source(part),
            });
        } else if is_video_part(part) {
            // `_video_item` (`serve/frontend.py` 216-241): the source plus the sampling
            // the part asks for, `fps` then `max_frames`, each the first holder that
            // carries the key with a non-null value (236-241).
            let holders = video_holders(part);
            parts.push(ContentPart::Video {
                url: video_source(part),
                fps: video_option(&holders, "fps"),
                max_frames: video_option(&holders, "max_frames"),
            });
        } else if is_text_part(part) {
            // `_text_of`'s per-part text: a missing or null text is empty, a
            // non-string text is the raise (`messages_of` already checked the
            // string shape through `message_text`; this is the same rule for
            // the parts the image path carries).
            match part.get("text") {
                None | Some(Value::Null) => parts.push(ContentPart::Text(String::new())),
                Some(Value::String(text)) => parts.push(ContentPart::Text(text.clone())),
                Some(_) => return Err("content text must be a string".to_string()),
            }
        }
        // A part with no known type carries no part here, as `_parts_of`
        // drops it. Document parts no longer reach here: they were expanded
        // into text and image items above.
    }
    Ok(parts)
}

/// `IMAGE_PARTS` (`serve/frontend.py` 94): `image_url`, `input_image`,
/// `image`.
fn is_image_part(part: &Map<String, Value>) -> bool {
    matches!(
        part.get("type").and_then(Value::as_str),
        Some("image_url" | "input_image" | "image")
    )
}

/// A text part (`serve/frontend.py` 85-91): `type` `text`, `input_text`, or
/// missing/null.
fn is_text_part(part: &Map<String, Value>) -> bool {
    match part.get("type") {
        None | Some(Value::Null) => true,
        Some(Value::String(kind)) => kind == "text" || kind == "input_text",
        Some(_) => false,
    }
}

/// An image part's source as a URL (`serve/frontend.py` 169-179
/// `_image_source`): the Anthropic `image` part's `source` (a base64 source is
/// a `data:` URL, else the first truthy `url` or `path`), or the `OpenAI`
/// `image_url` (a string, or an object with a `url`).
fn image_source(part: &Map<String, Value>) -> String {
    if part.get("type").and_then(Value::as_str) == Some("image") {
        let src = part.get("source").and_then(Value::as_object);
        if let Some(src) = src {
            if src.get("type").and_then(Value::as_str) == Some("base64") {
                // The f-string `f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"`:
                // only the missing key takes the default, a present one is
                // formatted with Python's `str()`.
                let media = src.get("media_type").map_or_else(|| "image/png".to_string(), py_str);
                let data = src.get("data").map_or_else(String::new, py_str);
                return format!("data:{media};base64,{data}");
            }
            // `src.get("url") or src.get("path") or ""` takes the first truthy
            // value: a truthy non-string url is Python's source even when a
            // path follows. The frozen `ContentPart::Image` url is a `String`,
            // so a truthy non-string answer is the empty string the pre-dispatch
            // check refuses with Python's `load_image` USAGE.
            for key in ["url", "path"] {
                if let Some(value) = src.get(key).filter(|value| truthy(value)) {
                    return value.as_str().map_or_else(String::new, String::from);
                }
            }
            return String::new();
        }
        return String::new();
    }
    match part.get("image_url") {
        Some(Value::String(url)) => url.clone(),
        Some(Value::Object(url)) => url.get("url").and_then(Value::as_str).unwrap_or("").to_string(),
        _ => String::new(),
    }
}

/// `VIDEO_PARTS` (`serve/frontend.py` 106): `video_url`, `input_video`, `video`.
fn is_video_part(part: &Map<String, Value>) -> bool {
    matches!(
        part.get("type").and_then(Value::as_str),
        Some("video_url" | "input_video" | "video")
    )
}

/// A video part's source as a URL (`serve/frontend.py` 182-215
/// `_video_source`): the Anthropic `video` block's `source` (a `str` source is
/// the source; a base64 source is a `data:` URL, else the first truthy `url` or
/// `path`), else `video_url` (a string, or an object with a `url`), else a
/// `input_video` object (`{"data", "format"}` as a `data:` URL, else its `url`).
/// A non-string source answers the empty string, as [`image_source`] does: the
/// frozen [`ContentPart::Video`] url is a `String`, and a truthy non-string
/// answer is the empty string the pre-dispatch check refuses.
fn video_source(part: &Map<String, Value>) -> String {
    if part.get("type").and_then(Value::as_str) == Some("video") {
        if let Some(src) = part.get("source").filter(|source| !source.is_null()) {
            if let Value::String(text) = src {
                return text.clone();
            }
            if let Some(src) = src.as_object() {
                if src.get("type").and_then(Value::as_str) == Some("base64") {
                    // `f"data:{src.get('media_type', 'video/mp4')};base64,{src.get('data', '')}"`:
                    // only the missing key takes the default, a present one is
                    // formatted with Python's `str()`.
                    let media = src.get("media_type").map_or_else(|| "video/mp4".to_string(), py_str);
                    let data = src.get("data").map_or_else(String::new, py_str);
                    return format!("data:{media};base64,{data}");
                }
                // `src.get("url") or src.get("path") or ""` takes the first truthy
                // value; a truthy non-string answer is the empty string above.
                for key in ["url", "path"] {
                    if let Some(value) = src.get(key).filter(|value| truthy(value)) {
                        return value.as_str().map_or_else(String::new, String::from);
                    }
                }
                return String::new();
            }
            // A `source` that is neither a `str` nor an object is `{}` to the Python.
            return String::new();
        }
    }
    let mut url = part.get("video_url").filter(|value| !value.is_null());
    if url.is_none() {
        if let Some(iv) = part.get("input_video").and_then(Value::as_object) {
            if let Some(data) = iv.get("data").filter(|data| truthy(data)) {
                // `f"data:video/{iv.get('format') or 'mp4'};base64,{iv['data']}"`: `or`
                // takes `'mp4'` for a falsy `format` (a missing key included) and
                // `str()` of a truthy one.
                let format = iv.get("format").filter(|format| truthy(format));
                let format = format.map_or_else(|| "mp4".to_string(), py_str);
                return format!("data:video/{format};base64,{}", py_str(data));
            }
            url = iv.get("url").filter(|value| !value.is_null());
        }
    }
    if let Some(Value::Object(url_obj)) = url {
        url = url_obj.get("url").filter(|value| !value.is_null());
    }
    url.and_then(Value::as_str).map_or_else(String::new, String::from)
}

/// The `holders` of `_video_item` (basalt @ 0db0a4faa `serve/frontend.py` 238):
/// the part itself, then its `video_url` and `input_video` when each is an
/// object - the order the sampling keys are looked up in.
fn video_holders(part: &Map<String, Value>) -> Vec<&Map<String, Value>> {
    std::iter::once(part)
        .chain(part.get("video_url").and_then(Value::as_object))
        .chain(part.get("input_video").and_then(Value::as_object))
        .collect()
}

/// One `VIDEO_OPTIONS` key (`serve/frontend.py` 239-241): the first holder that
/// carries the key with a non-null value, copied raw; a JSON `null` is absent, as
/// Python's `if h.get(key) is not None` reads it.
pub(crate) fn video_option(holders: &[&Map<String, Value>], key: &str) -> Option<Value> {
    holders
        .iter()
        .find_map(|holder| holder.get(key).filter(|value| !value.is_null()).cloned())
}

/// Python's `str()` of a JSON value, what the `_image_source` f-string formats a
/// present `media_type` or `data` with: a string as it stands, everything else
/// its `repr` - the spellings of [`py_repr`], with the container and float
/// simplifications that function documents (`None`, `True`, `5`, `2.5` for a
/// JSON `null`, `true`, `5`, `2.5`; the corpus holds these).
fn py_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_) => py_repr(value),
    }
}

/// An assistant message's `tool_calls` (`serve/frontend.py` 684-700 with
/// 654-666 `_checked_tool_call`): a list of objects, each a function with a
/// string name and arguments as JSON text.
///
/// # Errors
///
/// `tool_calls must be a list of objects`,
/// `tool_calls must be a list of objects (each with a "function" object)` and
/// `each tool call must have a string name`, the Python's own.
pub(crate) fn tool_calls_of(value: &Value) -> Result<Vec<ToolCall>, String> {
    let items = match value {
        Value::Array(items) => items.clone(),
        Value::String(text) => match serde_json::from_str::<Value>(text) {
            Ok(Value::Array(items)) => items,
            Ok(_) | Err(_) => return Err("tool_calls must be a list of objects".to_string()),
        },
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::Object(_) => {
            return Err("tool_calls must be a list of objects".to_string())
        }
    };
    if !items.iter().all(Value::is_object) {
        return Err("tool_calls must be a list of objects".to_string());
    }
    let mut calls = Vec::with_capacity(items.len());
    for call in &items {
        let Value::Object(call) = call else { continue };
        // `fn = c.get("function", c)`: the wrapped or the flat form.
        let call_value = Value::Object(call.clone());
        let fn_value = call.get("function").unwrap_or(&call_value);
        let Some(fn_field) = fn_value.as_object() else {
            return Err("tool_calls must be a list of objects (each with a \"function\" object)".to_string());
        };
        let name = fn_field
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| "each tool call must have a string name".to_string())?;
        // The arguments as JSON text: a string is the text the model wrote (kept
        // as written, `serve/frontend.py` 692-698), an object is its JSON, and
        // a missing one is `{}` (`_checked_tool_call`'s `args is None`).
        let arguments = match fn_field.get("arguments") {
            None | Some(Value::Null) => "{}".to_string(),
            Some(Value::String(text)) => text.clone(),
            Some(other) => other.to_string(),
        };
        calls.push(ToolCall {
            id: call.get("id").and_then(Value::as_str).unwrap_or("").to_string(),
            name: name.to_string(),
            arguments,
        });
    }
    Ok(calls)
}

/// The request's `tools` (`serve/frontend.py::_tool_list`): the function definitions, each a wrapped
/// `{"type": "function", "function": {...}}` or a flat `{...}`, with a name and
/// an optional parameters schema. MCP tools/list entries are normalized:
/// `inputSchema` becomes `parameters` only when `parameters` is absent.
///
/// # Errors
///
/// `tools must be a list of tool objects, each {shape}`,
/// `tools[i] has no name: each tool must be {shape}`,
/// `tools[i] (name): "parameters" must be an object ...` and
/// `tools[i] (name): "parameters.properties" must be an object ...`, the Python's own.
pub(crate) fn tools_of(fields: &Map<String, Value>) -> Result<Vec<ToolSpec>, String> {
    const SHAPE: &str = r#"{"type": "function", "function": {"name": ..., "parameters": {...}}}"#;
    let Some(value) = fields.get("tools") else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let items: Vec<Value> = match value {
        Value::Array(items) => items.clone(),
        Value::String(text) => match serde_json::from_str::<Value>(text) {
            Ok(Value::Array(items)) => items,
            Ok(_) | Err(_) => return Err(format!("tools must be a list of tool objects, each {SHAPE}")),
        },
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::Object(_) => {
            return Err(format!("tools must be a list of tool objects, each {SHAPE}"))
        }
    };
    if !items.iter().all(Value::is_object) {
        return Err(format!("tools must be a list of tool objects, each {SHAPE}"));
    }
    let mut tools = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let Some(tool) = item.as_object() else { continue };
        // `fn = t.get("function", t) if t.get("type") == "function" else t`.
        let fn_obj: Option<&Map<String, Value>> = if tool.get("type").and_then(Value::as_str) == Some("function") {
            match tool.get("function") {
                Some(Value::Object(map)) => Some(map),
                Some(_) => None,
                None => Some(tool),
            }
        } else {
            Some(tool)
        };
        let name = fn_obj
            .and_then(|o| o.get("name"))
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty());
        let Some(name) = name else {
            return Err(format!("tools[{index}] has no name: each tool must be {SHAPE}"));
        };
        // `serve/frontend.py::_tool_list`: MCP `inputSchema` fills `parameters`
        // only when that key is absent; an explicit null still wins.
        let schema = fn_obj.and_then(|o| o.get("parameters").or_else(|| o.get("inputSchema")));
        let parameters_json = match schema {
            None | Some(Value::Null) => "{}".to_string(),
            Some(params @ Value::Object(fields)) => {
                match fields.get("properties") {
                    None | Some(Value::Null | Value::Object(_)) => {}
                    Some(other) => {
                        return Err(format!(
                            "tools[{index}] ({name}): \"parameters.properties\" must be an object, not {}",
                            py_type_name(other)
                        ));
                    }
                }
                params.to_string()
            }
            Some(other) => {
                return Err(format!(
                    "tools[{index}] ({name}): \"parameters\" must be an object (the JSON schema of its \
                     parameters), not {}",
                    py_type_name(other)
                ))
            }
        };
        tools.push(ToolSpec {
            name: name.to_string(),
            description: fn_obj
                .and_then(|o| o.get("description"))
                .and_then(Value::as_str)
                .map(String::from),
            parameters_json,
        });
    }
    // `stable_tool_order` (`serve/frontend.py` 574-604) keeps the tool order a
    // client has used before for the prompt prefix; Flowtilla keeps the order
    // sent (the prefix-cache affinity is the router's, `docs/design.md` §5.4),
    // so the reorder is left to the adapter.
    Ok(tools)
}

/// A JSON value's Python `type(...).__name__`, for the checker's message.
fn py_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_i64() => "int",
        Value::Number(_) => "float",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// The request's `tool_choice` as a [`ToolChoice`]
/// (`serve/frontend.py` 970-997 `tool_choice_of` with 999-1014 `forced_call`):
/// `auto`, `none`, `required`, or a named function (the wrapped, the flat and
/// the `namespace` forms). A forced choice with no tools, or naming a tool the
/// request lacks, is a 400 (`forced_call`).
///
/// # Errors
///
/// `tool_choice: unsupported value ...`, `tool_choice: a named choice needs the
/// tool's name`, `tool_choice: required needs at least one tool in the request`
/// and `tool_choice: the request has no tool named ...`, the Python's own.
pub(crate) fn tool_choice_of(fields: &Map<String, Value>, tools: &[ToolSpec]) -> Result<ToolChoice, String> {
    let Some(choice) = fields.get("tool_choice") else {
        return Ok(ToolChoice::Auto);
    };
    if choice.is_null() {
        return Ok(ToolChoice::Auto);
    }
    let (kind, name) = tool_choice_kind(choice)?;
    match kind {
        "none" => Ok(ToolChoice::None),
        "auto" => Ok(ToolChoice::Auto),
        "required" => {
            // `forced_call`: required needs at least one tool.
            if tools.is_empty() {
                return Err("tool_choice: required needs at least one tool in the request".to_string());
            }
            Ok(ToolChoice::Required)
        }
        _ => {
            // A named choice: the name must be one the request offers.
            let name = name.unwrap_or_default();
            if !tools.iter().any(|tool| tool.name == name) {
                // `serve/frontend.py` 1014: `{name!r}`, repr's own single quotes.
                return Err(format!(
                    "tool_choice: the request has no tool named {}",
                    py_repr_name(&name)
                ));
            }
            Ok(ToolChoice::Named(name))
        }
    }
}

/// `tool_choice_of`'s kind and name (`serve/frontend.py` 970-997).
fn tool_choice_kind(choice: &Value) -> Result<(&'static str, Option<String>), String> {
    if let Value::String(text) = choice {
        match text.as_str() {
            "auto" => return Ok(("auto", None)),
            "none" => return Ok(("none", None)),
            "required" => return Ok(("required", None)),
            _ => {}
        }
    }
    if let Value::Object(map) = choice {
        let kind = map.get("type").and_then(Value::as_str).unwrap_or("");
        match kind {
            "auto" | "none" => return Ok((kind_box(kind), None)),
            "any" | "required" => return Ok(("required", None)),
            "function" | "tool" | "custom" => {
                let fn_name = map
                    .get("function")
                    .and_then(Value::as_object)
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .or_else(|| map.get("name").and_then(Value::as_str));
                if let Some(name) = fn_name.filter(|name| !name.is_empty()) {
                    let space = map.get("namespace").and_then(Value::as_str);
                    let full = match space.filter(|s| !s.is_empty()) {
                        Some(space) => format!("{space}.{name}"),
                        None => name.to_string(),
                    };
                    return Ok(("named", Some(full)));
                }
                return Err("tool_choice: a named choice needs the tool's name".to_string());
            }
            _ => {}
        }
    }
    Err(format!(
        "tool_choice: unsupported value {}; use auto, none, required (Anthropic: any) or a named tool",
        truncate_json(choice)
    ))
}

/// The kind word as a `&'static str` (the closed set above).
fn kind_box(kind: &str) -> &'static str {
    match kind {
        "none" => "none",
        _ => "auto",
    }
}

/// A name in the Python's `{name!r}` quotes for the refusal.
fn py_repr_name(name: &str) -> String {
    format!("'{name}'")
}

/// `json.dumps(value)[:120]` - the value as JSON, cut to 120 characters
/// (`serve/frontend.py` 996).
fn truncate_json(value: &Value) -> String {
    let text = value.to_string();
    text.chars().take(120).collect()
}

// The response format and the grammar (task LC1 step 2): `response_format`
// (`serve/api/structured.py`) and the engine's grammar value
// (`serve/api/grammar.py`, `serve/handler.py` 1254-1284).

/// The chat path's `response_format` (`serve/api/structured.py` 5-39
/// `check_format`): plain text, a JSON object, or a JSON schema.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ResponseFormat {
    /// Absent, `null` or `{"type": "text"}`.
    None,
    /// `{"type": "json_object"}`.
    JsonObject,
    /// `{"type": "json_schema", "json_schema": {"name": ..., "schema": {...},
    /// "strict": ...}}`.
    JsonSchema {
        /// The schema, with an object root and local `$ref`s only.
        schema: Value,
        /// `strict: true` forces the grammar even with `--no-grammar`
        /// (`serve/api/grammar.py` 19-25).
        strict: bool,
    },
}

/// `check_format` (`serve/api/structured.py` 5-39): the response format, with
/// every refusal in the Python's words.
///
/// # Errors
///
/// `response_format must be an object`,
/// `response_format.type must be text, json_object or json_schema`,
/// `response_format.json_schema needs a schema object`,
/// `response_format.json_schema needs a name`,
/// `response_format.json_schema.strict must be boolean`,
/// `response_format schema must have type object at its root` and
/// `response_format supports only local schema references (#...)`.
pub(crate) fn check_format(value: Option<&Value>) -> Result<ResponseFormat, String> {
    let Some(value) = value else {
        return Ok(ResponseFormat::None);
    };
    if value.is_null() {
        return Ok(ResponseFormat::None);
    }
    let Some(format) = value.as_object() else {
        return Err("response_format must be an object".to_string());
    };
    match format.get("type").and_then(Value::as_str) {
        Some("text") => Ok(ResponseFormat::None),
        Some("json_object") => Ok(ResponseFormat::JsonObject),
        Some("json_schema") => {
            let Some(spec) = format.get("json_schema").and_then(Value::as_object) else {
                return Err("response_format.json_schema needs a schema object".to_string());
            };
            let Some(schema) = spec.get("schema").filter(|s| s.is_object()) else {
                return Err("response_format.json_schema needs a schema object".to_string());
            };
            let name = spec.get("name").and_then(Value::as_str).filter(|n| !n.is_empty());
            if name.is_none() {
                return Err("response_format.json_schema needs a name".to_string());
            }
            if let Some(strict) = spec.get("strict") {
                if !strict.is_boolean() {
                    return Err("response_format.json_schema.strict must be boolean".to_string());
                }
            }
            if schema.get("type").and_then(Value::as_str) != Some("object") {
                return Err("response_format schema must have type object at its root".to_string());
            }
            check_refs(schema)?;
            Ok(ResponseFormat::JsonSchema {
                schema: schema.clone(),
                strict: spec.get("strict").and_then(Value::as_bool).unwrap_or(false),
            })
        }
        None | Some(_) => Err("response_format.type must be text, json_object or json_schema".to_string()),
    }
}

/// The chat-shaped response format for `GenRequest::response_format`, keeping
/// only what `dialect.format_kwargs` reads: the `type`, and for a schema the
/// `json_schema.schema` (name and strict belong to the grammar, not the
/// prompt). `ResponseFormat::None` (plain text) carries nothing.
#[must_use]
pub(crate) fn render_format(format: &ResponseFormat) -> Option<Value> {
    match format {
        ResponseFormat::None => None,
        ResponseFormat::JsonObject => Some(serde_json::json!({"type": "json_object"})),
        ResponseFormat::JsonSchema { schema, .. } => Some(serde_json::json!({
            "type": "json_schema",
            "json_schema": {"schema": schema},
        })),
    }
}

/// `check_refs` (`serve/api/structured.py` 29-38): every `$ref`/`$dynamicRef`
/// in the schema is a local reference (`#...`).
///
/// # Errors
///
/// `response_format supports only local schema references (#...)`.
fn check_refs(node: &Value) -> Result<(), String> {
    match node {
        Value::Object(map) => {
            for (key, value) in map {
                if key == "$ref" || key == "$dynamicRef" {
                    if let Some(text) = value.as_str() {
                        if !text.starts_with('#') {
                            return Err("response_format supports only local schema references (#...)".to_string());
                        }
                    }
                }
                check_refs(value)?;
            }
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                check_refs(item)?;
            }
            Ok(())
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => Ok(()),
    }
}

/// `require_grammar` (`serve/service.py` 681-685 with `serve/api/grammar.py`
/// 61-64 `unenforced`): a JSON response format the engine would not enforce is
/// refused rather than silently served as free text.
///
/// # Errors
///
/// `response_format json_schema and json_object (structured output) need
/// grammar enabled on this server; start it without --no-grammar, or send
/// strict: true`.
pub(crate) fn require_grammar(format: &ResponseFormat, grammar_enabled: bool) -> Result<(), String> {
    let unenforced = match format {
        ResponseFormat::None => false,
        ResponseFormat::JsonObject => !grammar_enabled,
        ResponseFormat::JsonSchema { strict, .. } => !(grammar_enabled || *strict),
    };
    if unenforced {
        return Err(
            "response_format json_schema and json_object (structured output) need grammar enabled \
             on this server; start it without --no-grammar, or send strict: true"
                .to_string(),
        );
    }
    Ok(())
}

/// The grammar the request asks the engine for (`serve/handler.py` 1254-1284
/// `_request_grammar`/`_explicit_grammar` with `serve/api/grammar.py` 34-58
/// `grammar_spec`), as the compact JSON [`GenRequest::grammar`] carries: the
/// request's own `grammar`/`grammar_schema` when it has one - in place of what
/// its response format asks for - else the grammar its tools and response
/// format ask for. A request cannot hold tools and a grammar of its own.
///
/// # Errors
///
/// `grammar, grammar_schema: start the server with --gbnf-grammar on`,
/// `grammar: a GBNF string`, `grammar_schema: a JSON object, or a string
/// holding one` and `grammar, grammar_schema: a request cannot hold both tools
/// and a grammar`, the Python's own.
pub(crate) fn grammar_of(
    fields: &Map<String, Value>,
    tools: &[ToolSpec],
    tool_choice: &ToolChoice,
    format: &ResponseFormat,
    defaults: &ChatDefaults,
    gbnf_grammar: bool,
) -> Result<Option<String>, String> {
    route_grammar_of(false, fields, tools, tool_choice, format, defaults, gbnf_grammar)
}

/// [`grammar_of`] for the chat route (`serve/handler.py` 1100-1101): its
/// grammar's tool objects are the request's tools as received - `_as_function`
/// (`serve/api/grammar.py` 28-31, 49) passes each one through, so a tool
/// without a `description` has no `description` key.
pub(crate) fn chat_grammar_of(
    fields: &Map<String, Value>,
    tools: &[ToolSpec],
    tool_choice: &ToolChoice,
    format: &ResponseFormat,
    defaults: &ChatDefaults,
    gbnf_grammar: bool,
) -> Result<Option<String>, String> {
    route_grammar_of(true, fields, tools, tool_choice, format, defaults, gbnf_grammar)
}

/// [`grammar_of`] with the route: `chat` holds the tool objects as received.
fn route_grammar_of(
    chat: bool,
    fields: &Map<String, Value>,
    tools: &[ToolSpec],
    tool_choice: &ToolChoice,
    format: &ResponseFormat,
    defaults: &ChatDefaults,
    gbnf_grammar: bool,
) -> Result<Option<String>, String> {
    // `_explicit_grammar`: the request's own grammar first.
    let explicit = request_grammar(fields, gbnf_grammar)?;
    // `grammar_for` -> `grammar_spec`: what the tools and response format ask.
    let own = grammar_spec(chat, defaults.grammar, tools, tool_choice, fields, format);
    let Some(explicit) = explicit else {
        return compact(own);
    };
    // A request cannot hold tools and a grammar of its own: the refusal is when
    // the grammar its tools ask for is the tools grammar.
    if let Some(Value::Object(own_map)) = &own {
        if own_map.get("kind").and_then(Value::as_str) == Some("tools") {
            return Err("grammar, grammar_schema: a request cannot hold both tools and a grammar".to_string());
        }
    }
    compact(Some(explicit))
}

/// `_request_grammar` (`serve/handler.py` 1254-1274): the request's own
/// `grammar` (GBNF text) or `grammar_schema` (a JSON schema), gated by the
/// server's `--gbnf-grammar`.
///
/// # Errors
///
/// `grammar, grammar_schema: start the server with --gbnf-grammar on`,
/// `grammar: a GBNF string` and
/// `grammar_schema: a JSON object, or a string holding one`.
pub(crate) fn request_grammar(fields: &Map<String, Value>, gbnf_grammar: bool) -> Result<Option<Value>, String> {
    let text = fields.get("grammar");
    let schema = fields.get("grammar_schema");
    let text = text.filter(|v| !v.is_null());
    let schema = schema.filter(|v| !v.is_null());
    if text.is_none() && schema.is_none() {
        return Ok(None);
    }
    if !gbnf_grammar {
        return Err("grammar, grammar_schema: start the server with --gbnf-grammar on".to_string());
    }
    if let Some(Value::String(bnf)) = text {
        if bnf.trim().is_empty() {
            return Err("grammar: a GBNF string".to_string());
        }
        return Ok(Some(serde_json::json!({"kind": "gbnf", "bnf": bnf})));
    }
    // `serve/handler.py` 1263-1265: a grammar field that is present but not a
    // string is "grammar: a GBNF string", not dropped to the schema arm below.
    if text.is_some() {
        return Err("grammar: a GBNF string".to_string());
    }
    // `grammar_schema`: an object, or a string holding one.
    let schema = match schema {
        Some(Value::String(text)) => serde_json::from_str::<Value>(text)
            .map_err(|_| "grammar_schema: a JSON object, or a string holding one".to_string())?,
        Some(other @ Value::Object(_)) => other.clone(),
        Some(_) => return Err("grammar_schema: a JSON object, or a string holding one".to_string()),
        None => return Ok(None),
    };
    Ok(Some(serde_json::json!({"kind": "json_schema", "schema": schema})))
}

/// `grammar_spec` (`serve/api/grammar.py::grammar_spec`, Basalt v0.10.0): the
/// grammar the tools and response format ask for, or None. `enabled` is
/// `--grammar`; the tools are the offered [`ToolSpec`]s and `raw_tools` the
/// request's tools as received (for `strict`). On the chat route (`chat`) the
/// tool objects are held as received by `serve/api/grammar.py::_as_function`
/// (Basalt v0.10.0): a `description` key goes in only when one was sent.
/// Non-strict object parameters without `additionalProperties` are opened by
/// adding `additionalProperties: true`; missing parameters are opened too.
fn grammar_spec(
    chat: bool,
    enabled: bool,
    tools: &[ToolSpec],
    tool_choice: &ToolChoice,
    raw_fields: &Map<String, Value>,
    format: &ResponseFormat,
) -> Option<Value> {
    // The response format's answer.
    let mut answer: Option<Value> = None;
    match format {
        ResponseFormat::JsonSchema { schema, strict } => {
            if enabled || *strict {
                answer = Some(serde_json::json!({"kind": "json_schema", "schema": schema}));
            }
        }
        ResponseFormat::JsonObject => {
            if enabled {
                answer = Some(serde_json::json!({"kind": "json_object"}));
            }
        }
        ResponseFormat::None => {}
    }
    if tools.is_empty() {
        return answer;
    }
    let calls: Vec<Value> = tools
        .iter()
        .map(|tool| {
            // `chat`: `_as_function` (`serve/api/grammar.py::_as_function`)
            // passes the tool through as received - without a sent description
            // there is no description key. Non-strict parameters objects are
            // opened with `additionalProperties: true`; a received `strict`
            // key follows `parameters`.
            let strict = if chat { raw_strict(raw_fields, &tool.name) } else { None };
            // LOW: Python truthiness for a non-bool `strict` is not reproduced;
            // treat a non-bool as non-strict.
            let is_strict = matches!(&strict, Some(Value::Bool(true)));
            let mut function = Map::new();
            function.insert("name".to_string(), Value::String(tool.name.clone()));
            if let Some(description) = &tool.description {
                function.insert("description".to_string(), Value::String(description.clone()));
            } else if !chat {
                function.insert("description".to_string(), Value::Null);
            }
            let mut parameters =
                serde_json::from_str::<Value>(&tool.parameters_json).unwrap_or(Value::Object(Map::new()));
            if !is_strict {
                if let Value::Object(map) = &mut parameters {
                    if !map.contains_key("additionalProperties") {
                        map.insert("additionalProperties".to_string(), Value::Bool(true));
                    }
                }
            }
            function.insert("parameters".to_string(), parameters);
            if let Some(strict) = strict {
                function.insert("strict".to_string(), strict);
            }
            let mut call = Map::new();
            call.insert("type".to_string(), Value::String("function".to_string()));
            call.insert("function".to_string(), Value::Object(function));
            Value::Object(call)
        })
        .collect();
    let kind_tc = match tool_choice {
        ToolChoice::Auto => "auto",
        ToolChoice::None => "none",
        ToolChoice::Required => "required",
        ToolChoice::Named(_) => "named",
    };
    if let Some(answer) = &answer {
        if kind_tc == "auto" {
            let mut merged = answer.as_object().cloned().unwrap_or_default();
            merged.insert("tools".to_string(), Value::Array(calls));
            return Some(Value::Object(merged));
        }
    }
    let raw_strict = raw_tools_strict(raw_fields);
    if enabled || raw_strict {
        let tc = match tool_choice {
            ToolChoice::Auto => serde_json::json!("auto"),
            ToolChoice::None => serde_json::json!("none"),
            ToolChoice::Required => serde_json::json!("required"),
            ToolChoice::Named(name) => serde_json::json!({"type": "function", "function": {"name": name}}),
        };
        return Some(serde_json::json!({"kind": "tools", "tools": calls, "tool_choice": tc}));
    }
    None
}

/// The first matching raw tool's `strict` value, from its function wrapper
/// when present and from the tool itself otherwise.
fn raw_strict(raw_fields: &Map<String, Value>, name: &str) -> Option<Value> {
    let tools = raw_fields.get("tools")?.as_array()?;
    for tool in tools {
        let Some(tool) = tool.as_object() else {
            continue;
        };
        let function = tool.get("function").and_then(Value::as_object);
        let object = function.unwrap_or(tool);
        if object.get("name").and_then(Value::as_str) != Some(name) {
            continue;
        }
        return object.get("strict").cloned();
    }
    None
}

/// `_strict` (`serve/api/grammar.py` 19-25): True when a tool list or a schema
/// spec has `strict: true` (the request's tools as received).
fn raw_tools_strict(raw_fields: &Map<String, Value>) -> bool {
    let Some(tools) = raw_fields.get("tools") else {
        return false;
    };
    strict_value(tools)
}

/// `_strict` over any JSON value: a `strict: true` anywhere in it.
fn strict_value(value: &Value) -> bool {
    match value {
        Value::Object(map) => {
            map.get("strict").and_then(Value::as_bool) == Some(true)
                || map.get("function").is_some_and(strict_value)
                || map.get("tools").is_some_and(strict_value)
        }
        Value::Array(items) => items.iter().any(strict_value),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => false,
    }
}

/// The grammar spec as the compact JSON [`GenRequest::grammar`] carries
/// (`serve/api/grammar.py` 67-72 `engine_key`': compact, no spaces). The
/// engine wire's ASCII escaping and `\u0020` space folding is the adapter's
/// (LA1/LA4); the API layer hands the spec as compact JSON.
pub(crate) fn compact(spec: Option<Value>) -> Result<Option<String>, String> {
    match spec {
        None => Ok(None),
        Some(spec) => serde_json::to_string(&spec)
            .map(Some)
            .map_err(|e| format!("the grammar could not be encoded: {e}")),
    }
}

/// `dict(spec, think=False)` (`serve/handler.py` 1406-1408): a completions
/// grammar is held from the first generated token, so `think: false` rides the
/// spec as its LAST key. The request's own grammar is always an object
/// (`request_grammar`). `think` lands last either way the `serde_json` map is
/// built: appended under the `preserve_order` feature (which the workspace
/// enables through other crates, so the insert order is kept), and sorted after
/// `bnf`, `kind` and `schema` without it.
pub(crate) fn with_think_false(spec: &Value) -> Value {
    let mut map = spec.as_object().cloned().unwrap_or_default();
    map.insert("think".to_string(), Value::Bool(false));
    Value::Object(map)
}

// The sampling words (task LC1 step 2): `checked_sampling`
// (`serve/config.py` 574-597) and the request's sampling keys as [`Sampling`].

/// The request's sampling keys as [`Sampling`]: the named words
/// (`temperature`, `top_p`, `top_k`, `min_p`, the three penalties,
/// `penalty_last_n`, `seed`), each checked against `SAMPLING_KEYS`
/// (`serve/config.py` 530-551) in the Python's order, so the first one out of
/// range names the 400. A field left out or `null` takes the engine's default.
///
/// The horde samplers (`tfs`, `typical`, ...), `relaxed_drafting` and
/// `samplers_order` are carried by [`Sampling::extra`] and gated by the
/// server's `--more-samplers`; `flowtilla-api` cannot name
/// `flowtilla_config::sampling::SamplingValue` (the crate edge is not allowed),
/// so carrying them is a follow-up and they are neither checked nor sent here.
///
/// # Errors
///
/// `{key}: expected {expected}, not {value!r}` for the first named key out of
/// range, and `mirostat: not supported ...` for a mirostat above zero.
pub(crate) fn sampling_of(fields: &Map<String, Value>) -> Result<Sampling, String> {
    let mut s = Sampling::default();
    // (key, expected, check, store) in SAMPLING_KEYS' order.
    let temperature = number_field(fields, "temperature", "a number >= 0 (0 = greedy)", |v| v >= 0.0)?;
    s.temperature = temperature;
    let top_p = number_field(fields, "top_p", "0 < top_p <= 1", |v| v > 0.0 && v <= 1.0)?;
    s.top_p = top_p;
    let min_p = number_field(fields, "min_p", "0 <= min_p <= 1", |v| (0.0..=1.0).contains(&v))?;
    s.min_p = min_p;
    let top_k = whole_field(fields, "top_k", "an integer >= 0 (0 or -1 = off: every token)", |v| {
        v >= -1
    })?;
    s.top_k = top_k;
    let presence = number_field(fields, "presence_penalty", "a number", |_| true)?;
    s.presence_penalty = presence;
    let frequency = number_field(fields, "frequency_penalty", "a number", |_| true)?;
    s.frequency_penalty = frequency;
    let repetition = number_field(fields, "repetition_penalty", "a number > 0 (1 = off)", |v| v > 0.0)?;
    s.repeat_penalty = repetition;
    let last_n = whole_field(
        fields,
        "penalty_last_n",
        "an integer 0..4096 (the engine's penalty window)",
        |v| (0..=4096).contains(&v),
    )?;
    s.penalty_last_n = last_n;
    let seed = seed_field(fields)?;
    s.seed = seed;
    // `mirostat` (basalt @ 0db0a4faa, `serve/config.py` 585-587): Python reads
    // `m is not None and _num(m) and m > 0`, so a number above zero is refused -
    // its state spans the reply, which the speculative windows cannot follow -
    // and a value that is not a number is not checked at all: a string, a bool or
    // a list passes through as Python ignores it, as do a null, zero and a
    // negative.
    if let Some(num) = fields.get("mirostat").and_then(number) {
        if num > 0.0 {
            return Err(mirostat_message());
        }
    }
    Ok(s)
}

/// The `mirostat` refusal, byte for byte Python's (basalt @ 0db0a4faa,
/// `serve/config.py` 585-587): `checked_sampling` raises this one text for
/// every `mirostat` above zero, so it names no value and carries no
/// ", not {value}" tail - the value is not part of the message on either side.
fn mirostat_message() -> String {
    "mirostat: not supported (its state spans the reply, which the speculative windows cannot \
     follow); use top_k/top_p/min_p or the horde list filters"
        .to_string()
}

/// A named float sampling field: `_num` and the key's range, or the 400.
fn number_field(
    fields: &Map<String, Value>,
    key: &str,
    expected: &str,
    range: impl FnOnce(f64) -> bool,
) -> Result<Option<f64>, String> {
    let Some(value) = fields.get(key) else { return Ok(None) };
    if value.is_null() {
        return Ok(None);
    }
    let Some(num) = number(value) else {
        return Err(format!("{key}: expected {expected}, not {}", py_repr(value)));
    };
    if !range(num) {
        return Err(format!("{key}: expected {expected}, not {}", py_repr(value)));
    }
    Ok(Some(num))
}

/// A named whole sampling field: `_whole` and the key's range, or the 400.
fn whole_field(
    fields: &Map<String, Value>,
    key: &str,
    expected: &str,
    range: impl FnOnce(i64) -> bool,
) -> Result<Option<i64>, String> {
    let Some(value) = fields.get(key) else { return Ok(None) };
    if value.is_null() {
        return Ok(None);
    }
    let Some(whole) = whole(value) else {
        return Err(format!("{key}: expected {expected}, not {}", py_repr(value)));
    };
    if !range(whole) {
        return Err(format!("{key}: expected {expected}, not {}", py_repr(value)));
    }
    Ok(Some(whole))
}

/// The request's `seed`: [`whole_field`]'s `_whole` and "an integer", over the
/// range the engine's seed field carries.
///
/// Python's int is unbounded and its seed range runs to `2**64 - 1` (basalt @
/// 0db0a4faa, `serve/config.py` 540: `-2**63 <= v < 2**64`), but
/// [`Sampling::seed`] is an `i64` and the engine is sent what that field holds.
/// [`whole`]'s `u64` arm would clamp `18446744073709551615` to `i64::MAX`, which
/// is a different seed than the request named and a different reply, so this key
/// refuses the value instead of clamping it - the one whole key whose clamp is
/// not the value.
///
/// # Errors
///
/// `seed: expected an integer, not {value!r}` for a value that is not whole, and
/// `seed: expected an integer from -2**63 to 2**63-1 (the engine's seed is a
/// signed 64-bit integer), not {value!r}` for one past `i64::MAX`.
fn seed_field(fields: &Map<String, Value>) -> Result<Option<i64>, String> {
    let Some(value) = fields.get("seed") else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    // A JSON integer the engine's `i64` cannot hold. Python accepts up to
    // 2**64 - 1 and its int is unbounded, so it takes values this refuses; the
    // engine's field is an `i64` and is sent what it holds, so a clamp would
    // answer with a seed the request never named.
    if value.as_u64().is_some_and(|big| i64::try_from(big).is_err()) {
        return Err(format!(
            "seed: expected an integer from -2**63 to 2**63-1 (the engine's seed is a signed 64-bit \
             integer), not {}",
            py_repr(value)
        ));
    }
    whole_field(fields, "seed", "an integer", |_| true)
}

/// Python's `_num` (basalt @ 0db0a4faa, `serve/config.py` 511-516): an int or a
/// finite float, no bool. Python's ints are unbounded, so a JSON integer past
/// `i64::MAX` is a number here too - `serde_json` holds it as a `u64`, which is
/// neither `is_i64` nor `is_f64`, so the `u64` arm is what lets
/// `18446744073709551615` through where Python's `_num` lets it through. It
/// arrives as the `f64` it rounds to, the number Python's `float(v)`
/// converters read of the same int.
pub(crate) fn number(value: &Value) -> Option<f64> {
    match value {
        Value::Number(n) if n.is_i64() || n.is_u64() || n.is_f64() => {
            let num = n.as_f64()?;
            if num.is_finite() {
                Some(num)
            } else {
                None
            }
        }
        Value::Null | Value::Bool(_) | Value::String(_) | Value::Array(_) | Value::Object(_) | Value::Number(_) => None,
    }
}

/// Python's `_whole` (basalt @ 0db0a4faa, `serve/config.py` 519-524): `_num`
/// and a whole value. A whole float (`256.0`) is the integer it is; the
/// conversion goes through the decimal text so no `f64 as i64` cast (and its
/// lint) is needed.
///
/// Python's ints are unbounded and `_whole` takes any of them, so a JSON
/// integer past `i64::MAX` is whole here too. It rides as the largest `i64` the
/// field can carry - [`max_new_of`]'s `u64` arm - and each key's own range still
/// judges it: `penalty_last_n`'s `0..4096` refuses it. The clamp means the same
/// thing where the value is a cut or a cap (`top_k`'s `>= -1`, and the reasoning
/// budgets, which saturate to `u32::MAX` past that) and a different value where
/// the value is the value: `seed`, which [`seed_field`] refuses instead.
fn whole(value: &Value) -> Option<i64> {
    match value {
        Value::Number(n) => n
            .as_i64()
            .or_else(|| n.as_u64().map(|big| i64::try_from(big).unwrap_or(i64::MAX)))
            .or_else(|| n.as_f64().and_then(|num| num.to_string().parse::<i64>().ok())),
        Value::Null | Value::Bool(_) | Value::String(_) | Value::Array(_) | Value::Object(_) => None,
    }
}

/// `Service.with_defaults` (`serve/service.py` 344-354): the server's sampling
/// defaults under the request's own values - `{**defaults, **req_values}`, the
/// request's words winning - and a greedy request (temperature 0) takes no
/// default penalty (`GREEDY_DROPS`, `serve/service.py` 64).
pub(crate) fn with_defaults(request: &Sampling, defaults: &Sampling) -> Sampling {
    let mut out = defaults.clone();
    // A greedy request drops the defaults' penalties; its own (if any) are
    // overlaid below.
    if request.temperature == Some(0.0) {
        out.presence_penalty = None;
        out.frequency_penalty = None;
        out.repeat_penalty = None;
        out.penalty_last_n = None;
    }
    // The request's named words win; a default fills what it leaves out.
    if request.temperature.is_some() {
        out.temperature = request.temperature;
    }
    if request.top_p.is_some() {
        out.top_p = request.top_p;
    }
    if request.top_k.is_some() {
        out.top_k = request.top_k;
    }
    if request.min_p.is_some() {
        out.min_p = request.min_p;
    }
    if request.seed.is_some() {
        out.seed = request.seed;
    }
    if request.presence_penalty.is_some() {
        out.presence_penalty = request.presence_penalty;
    }
    if request.frequency_penalty.is_some() {
        out.frequency_penalty = request.frequency_penalty;
    }
    if request.repeat_penalty.is_some() {
        out.repeat_penalty = request.repeat_penalty;
    }
    if request.penalty_last_n.is_some() {
        out.penalty_last_n = request.penalty_last_n;
    }
    // The logit bias and the engine-specific extras are the request's alone.
    if !request.logit_bias.is_empty() {
        out.logit_bias.clone_from(&request.logit_bias);
    }
    if !request.extra.is_empty() {
        out.extra.clone_from(&request.extra);
    }
    out
}

/// A `logit_bias` key as a run of ASCII digits: Python's
/// `re.fullmatch(r"[0-9]+", str(key))` (basalt @ 0db0a4faa,
/// `serve/api/logit_bias.py` 20). The key is its digits and nothing else -
/// leading zeros are zeros, `"007"` is token 7 as `int("007")` is - and the run
/// is a token id however long it is, Python's `int` being unbounded.
fn is_token_key(key: &str) -> bool {
    !key.is_empty() && key.bytes().all(|byte| byte.is_ascii_digit())
}

/// A `logit_bias` key as a token id: [`is_token_key`] and the parse of its
/// digits, so the parse sees no sign and no separator. `None` is either a key
/// that is not a run of digits at all - an empty key, a sign (`"+7"`, `"-1"`), a
/// space, a non-digit (`"7a"`, `"1.5"`, `"0x7"`), a digit outside ASCII as
/// Python's `[0-9]` keeps the class ASCII - or a run of digits [`token_id_beyond`]
/// names for the refusal, one `u64` cannot hold.
fn token_id_of(key: &str) -> Option<u64> {
    if !is_token_key(key) {
        return None;
    }
    key.parse::<u64>().ok()
}

/// A `logit_bias` key `u64` cannot hold, as Python's `int(key)` prints it
/// (`serve/api/logit_bias.py` 22-24): the digits with their leading zeros gone,
/// so `"00099999999999999999999"` reads `99999999999999999999`. Every key that
/// reaches it is above the bound Python checks at 23 (`token > 2**31 - 1`), so
/// the refusal is always the out-of-vocabulary one.
fn token_id_beyond(key: &str) -> &str {
    let digits = key.trim_start_matches('0');
    // A run of zeros only parses as 0 and never reaches here; the fallback keeps
    // the text a number whatever the key.
    if digits.is_empty() {
        "0"
    } else {
        digits
    }
}

/// The request's `logit_bias` (`serve/api/logit_bias.py` 11-40 `normalize`,
/// without the engine's vocabulary): {token id: bias}, each bias -100..100 and
/// each id a non-negative whole number - a run of ASCII digits, its leading
/// zeros included ([`token_id_of`]), however long a run is.
///
/// # Errors
///
/// `logit_bias: expected an object mapping token ids to biases`,
/// `logit_bias: {key!r} is not a token id (a non-negative whole number)`,
/// `logit_bias: token id {token} is outside the model's vocabulary`,
/// `logit_bias: the bias of token {token} must be a number from -100 to 100`
/// and `logit_bias: token id {token} appears twice`, the Python's own.
pub(crate) fn logit_bias_of(fields: &Map<String, Value>) -> Result<Vec<(u32, f64)>, String> {
    let Some(value) = fields.get("logit_bias") else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let Some(map) = value.as_object() else {
        return Err("logit_bias: expected an object mapping token ids to biases".to_string());
    };
    let mut out: Vec<(u32, f64)> = Vec::with_capacity(map.len());
    let mut seen: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
    for (key, bias) in map {
        // The id: a non-negative whole number (a JSON object key is a string).
        let Some(token) = token_id_of(key) else {
            // A run of digits `u64` cannot hold is still an id to Python, whose
            // `int` is unbounded: it reads the value and answers its
            // out-of-vocabulary text for it, the bound at
            // `serve/api/logit_bias.py` 23 being far below any `u64`.
            if is_token_key(key) {
                return Err(format!(
                    "logit_bias: token id {} is outside the model's vocabulary",
                    token_id_beyond(key)
                ));
            }
            return Err(format!(
                "logit_bias: {} is not a token id (a non-negative whole number)",
                py_repr(&Value::String(key.clone()))
            ));
        };
        // Python's bound (`serve/api/logit_bias.py` 23): an id above 2**31 - 1
        // is outside the model's vocabulary; the conversion cannot fail after it.
        let token32 = u32::try_from(token)
            .ok()
            .filter(|id| *id <= 2_147_483_647)
            .ok_or_else(|| format!("logit_bias: token id {token} is outside the model's vocabulary"))?;
        if !seen.insert(token) {
            return Err(format!("logit_bias: token id {token} appears twice"));
        }
        let Some(bias_value) = number(bias) else {
            return Err(format!(
                "logit_bias: the bias of token {token} must be a number from -100 to 100"
            ));
        };
        if !(-100.0..=100.0).contains(&bias_value) || !bias_value.is_finite() {
            return Err(format!(
                "logit_bias: the bias of token {token} must be a number from -100 to 100"
            ));
        }
        out.push((token32, bias_value));
    }
    out.sort_by_key(|(token, _)| *token);
    Ok(out)
}

// The reasoning words (task LC1 step 2): `effort_kwargs`/`llama_budget`
// (`serve/frontend.py` 104-141) and the thinking budget
// (`serve/service.py` S345-373) as a [`ReasoningSpec`].

/// The request's reasoning words as a [`ReasoningSpec`]: the effort
/// (`reasoning_effort`, `reasoning.effort`, `chat_template_kwargs`) and the
/// thinking budget (`reasoning_budget_tokens`, `thinking_budget_tokens`,
/// `reasoning_budget`, `thinking.budget_tokens`), the server's defaults
/// ([`ChatDefaults`]) under what the request names.
///
/// # Errors
///
/// `unknown reasoning effort {value!r}: use none, low, medium, high or max`,
/// `reasoning_budget: expected a whole number (0 = off, -1 = unbounded), not
/// {value!r}`, `reasoning_budget_tokens: expected a whole number (0 = none),
/// not {value!r}`, `preserve_reasoning: expected true or false, not
/// {value!r}` and `chat_template_kwargs must be an object`, the Python's
/// own.
pub(crate) fn reasoning_of(fields: &Map<String, Value>, defaults: &ChatDefaults) -> Result<ReasoningSpec, String> {
    // `chat_template_kwargs` (`serve/frontend.py` 717-719): an object.
    let template_kw = match fields.get("chat_template_kwargs") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(map)) => map.clone(),
        Some(_) => return Err("chat_template_kwargs must be an object".to_string()),
    };
    // serve/frontend.py 719-735: the kwargs are the level a reasoning_budget
    // implies, the request's effort over it, the template's effort over that,
    // and any off switch - and an off wins over every effort, the server's
    // default included.
    let reasoning = fields.get("reasoning").and_then(Value::as_object);
    let mut effort: Option<String> = None;
    let mut off = false;
    // {**llama_budget(reasoning_budget), ...} (719): the budget's own level, 0
    // being thinking off and a negative the unbounded "max".
    if let Some((level, budget_off)) = llama_budget(fields.get("reasoning_budget"))? {
        effort = level;
        off = budget_off;
    }
    // {..., **effort_kwargs(reasoning_effort or reasoning.effort)} (719-721):
    // a FALSY top-level value falls through to the reasoning object's effort,
    // which is used as it stands even when it too is falsy.
    let asked = match fields.get("reasoning_effort") {
        Some(value) if !py_falsy(value) => Some(value),
        _ => reasoning.and_then(|r| r.get("effort")),
    };
    if let Some((level, asked_off)) = effort_kind(asked)? {
        if asked_off {
            off = true;
        } else if let Some(level) = level {
            effort = Some(level);
        }
    }
    // The template's reasoning_effort over it (727-728).
    if let Some(kw) = template_kw.get("reasoning_effort").filter(|v| !v.is_null()) {
        if let Some((level, tpl_off)) = effort_kind(Some(kw))? {
            if tpl_off {
                off = true;
            } else if let Some(level) = level {
                effort = Some(level);
            }
        }
    }
    // The off switches (721-733): reasoning.enabled and the top-level
    // enable_thinking. The template's own words (737-740) are read below:
    // `thinking` is Qwen4's name for `enable_thinking` and wins over it, so
    // `enable_thinking` counts only when `thinking` is absent.
    let is_false = |v: Option<&Value>| v.and_then(Value::as_bool) == Some(false);
    // The template's own words (737-740) are Python `not` tests, so any falsy
    // value (null, false, 0, "", [] and {}) is the off switch, not only false.
    let template_off = match template_kw.get("thinking") {
        Some(thinking) => py_falsy(thinking),
        None => template_kw.get("enable_thinking").is_some_and(py_falsy),
    };
    off = off
        || is_false(reasoning.and_then(|r| r.get("enabled")))
        || is_false(fields.get("enable_thinking"))
        || template_off;
    // 734-735: an off wins, so the server's default fills only a request that
    // is on and names no level of its own. service.py 1401-1403 applies that
    // default through effort_kwargs, so a default that means off turns
    // thinking off and a level fills the effort.
    if off {
        effort = None;
    } else if effort.is_none() {
        if let Some(default) = &defaults.reasoning_effort {
            let default = Value::String(default.clone());
            if let Some((level, default_off)) = effort_kind(Some(&default))? {
                if default_off {
                    off = true;
                } else {
                    effort = level;
                }
            }
        }
    }
    // serve/frontend.py 743, after the thinking words above and before the
    // handler's reasoning_budget cap (handler.py 1090 runs openai_to_messages,
    // 1102 the cap): `preserve_kwargs` (155-161) - the key passes through as
    // the bool it is, absent or null is nothing, anything else raises.
    let preserve = match template_kw.get("preserve_reasoning") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(keep)) => Some(*keep),
        Some(value) => {
            return Err(format!(
                "preserve_reasoning: expected true or false, not {}",
                py_repr(value)
            ))
        }
    };
    // The raw cap (serve/service.py S345-373), the request's then the server's.
    // An explicit `Some(0)` opt-out is left alone by `.or`, so a request that
    // named 0 or less gets no default. And a server default of 0 or less is no
    // budget at all (S345-373 return None, `explicit` false), not an opt-out, so
    // the filter drops it and the answer room stays.
    let budget = budget_tokens(fields)?.or(defaults.reasoning_budget_tokens.filter(|d| *d > 0));
    // The switch itself: `thinking_on` (serve/service.py 1388) reads
    // `kwargs.get("enable_thinking", True) is not False`, so an off names the
    // field false and everything else leaves thinking on. The engine side
    // still combines it with the dialect's own `none` level.
    Ok(ReasoningSpec {
        effort,
        budget_tokens: budget,
        thinking: !off,
        raw: false,
        preserve,
    })
}

/// Python truthiness on a JSON value (basalt @ 0db0a4faa, serve/frontend.py
/// 720-721, 737-740): null, false, a number equal to zero, an empty string,
/// array or object are falsy; everything else is truthy.
fn py_falsy(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(false) => true,
        Value::Bool(true) => false,
        Value::Number(number) => number.as_f64() == Some(0.0),
        Value::String(text) => text.is_empty(),
        Value::Array(items) => items.is_empty(),
        Value::Object(map) => map.is_empty(),
    }
}

/// `effort_kwargs` (`serve/frontend.py` 104-116): a client's reasoning effort
/// as the level word, as off (`enable_thinking` false for none/off and the
/// like), or as absent (None); the unknown-value 400 is the Python's.
///
/// # Errors
///
/// `unknown reasoning effort {value!r}: use none, low, medium, high or max`.
pub(crate) fn effort_kind(value: Option<&Value>) -> Result<Option<(Option<String>, bool)>, String> {
    let Some(value) = value else { return Ok(None) };
    if value.is_null() {
        return Ok(None);
    }
    if value.as_bool() == Some(false) {
        return Ok(Some((None, true)));
    }
    if let Value::String(text) = value {
        if text.is_empty() {
            return Ok(None);
        }
    }
    let key = match value {
        Value::String(text) => text.trim().to_lowercase(),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_) => {
            value.to_string().trim().to_lowercase()
        }
    };
    // A number 1..100 is the dialect's own level (`serve/frontend.py` 122:
    // `key.isdigit() and 1 <= int(key) <= 100`). Python's `int()` is unbounded,
    // so a value outside i64 simply is not in 1..=100 and falls through, as today.
    //
    // Declared differences from the Python: a Digit-not-Decimal (`"²"`) is
    // `isdigit` true but `int()` raises (`ValueError`, a 500 in the frontend);
    // `decimal_value` is `None` here, so the effort falls through to the
    // `unknown reasoning effort` 400 - the helper's documented contract (the
    // lane-A precedent in `basalt/argv.rs`), not a panic. A value past 4300
    // digits: Python's `int()` raises and `decimal_value` saturates past every
    // bound, so both refuse and the effort falls through.
    if pydigits::isdigit(&key) {
        if let Some(n) = pydigits::decimal_value(&key) {
            if (1..=100).contains(&n) {
                return Ok(Some((Some(n.to_string()), false)));
            }
        }
    }
    let level = match key.as_str() {
        "none" | "off" | "disabled" | "false" | "no_think" => return Ok(Some((None, true))),
        "minimal" => Some("minimal"),
        "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        "xhigh" | "max" | "maximum" => Some("max"),
        _ => {
            return Err(format!(
                "unknown reasoning effort {}: use none, low, medium, high or max",
                py_repr(value)
            ))
        }
    };
    Ok(Some((level.map(String::from), false)))
}

/// `llama_budget` (`serve/frontend.py` 129-141): llama.cpp's `reasoning_budget`
/// as the level it names - 0 is thinking off, a negative is unbounded and asks
/// for "max", and N > 0 is a token budget `budget_effort` maps to a level.
///
/// # Errors
///
/// `reasoning_budget: expected a whole number (0 = off, -1 = unbounded), not
/// {value!r}`.
fn llama_budget(value: Option<&Value>) -> Result<Option<(Option<String>, bool)>, String> {
    let Some(raw) = value else { return Ok(None) };
    if raw.is_null() {
        return Ok(None);
    }
    let value = normalize_float(raw);
    let Some(n) = whole(&value) else {
        return Err(format!(
            "reasoning_budget: expected a whole number (0 = off, -1 = unbounded), not {}",
            py_repr(&value)
        ));
    };
    if n == 0 {
        return Ok(Some((None, true)));
    }
    if n < 0 {
        return Ok(Some((Some("max".to_string()), false)));
    }
    // `budget_effort` (`serve/frontend.py` 122-127): up to 2048 low, up to 8192
    // medium, else high.
    let level = if n <= 2048 {
        "low"
    } else if n <= 8192 {
        "medium"
    } else {
        "high"
    };
    Ok(Some((Some(level.to_string()), false)))
}

/// The thinking budget in tokens (`serve/service.py` S345-373
/// `reasoning_budget`): `reasoning_budget_tokens`, `thinking_budget_tokens`,
/// llama.cpp's `reasoning_budget`, then Anthropic's `thinking.budget_tokens`;
/// an explicit 0 or less is the opt-out `Some(0)` - Python returns None for it
/// and does NOT fall back to the server default, which `reasoning_of`'s
/// `.or(defaults)` reproduces by leaving `Some(0)` alone; a value above
/// `u32::MAX` saturates (Python keeps the large int), a non-integer is the 400.
///
/// # Errors
///
/// `reasoning_budget_tokens: expected a whole number (0 = none), not {value!r}`
/// (and llama.cpp's `reasoning_budget: expected a whole number (0 = off, -1 =
/// unbounded), not {value!r}` for that key).
pub(crate) fn budget_tokens(fields: &Map<String, Value>) -> Result<Option<u32>, String> {
    for (key, llama) in [
        ("reasoning_budget_tokens", false),
        ("thinking_budget_tokens", false),
        ("reasoning_budget", true),
    ] {
        let Some(value) = fields.get(key) else { continue };
        if value.is_null() {
            continue;
        }
        let value = normalize_float(value);
        let Some(whole) = whole(&value) else {
            return Err(if llama {
                format!(
                    "reasoning_budget: expected a whole number (0 = off, -1 = unbounded), not {}",
                    py_repr(&value)
                )
            } else {
                format!(
                    "reasoning_budget_tokens: expected a whole number (0 = none), not {}",
                    py_repr(&value)
                )
            });
        };
        // An explicit 0 or less is the opt-out, Some(0), not None: the default
        // is read only when no field is present.
        if whole > 0 {
            return Ok(Some(u32::try_from(whole).unwrap_or(u32::MAX)));
        }
        return Ok(Some(0));
    }
    // Anthropic's `thinking.budget_tokens`.
    if let Some(Value::Object(thinking)) = fields.get("thinking") {
        if let Some(value) = thinking.get("budget_tokens").filter(|v| !v.is_null()) {
            let value = normalize_float(value);
            let Some(whole) = whole(&value) else {
                return Err(format!(
                    "reasoning_budget_tokens: expected a whole number (0 = none), not {}",
                    py_repr(&value)
                ));
            };
            return Ok(Some(if whole > 0 {
                u32::try_from(whole).unwrap_or(u32::MAX)
            } else {
                0
            }));
        }
    }
    Ok(None)
}

/// A whole float with no fraction becomes the integer it is
/// (`serve/service.py` 337-338). The decimal text parses back to an integer
/// without an `f64 as i64` cast (and its lint); a non-whole float stays.
fn normalize_float(value: &Value) -> Value {
    if let Value::Number(n) = value {
        if let Some(num) = n.as_f64() {
            if let Ok(whole) = num.to_string().parse::<i64>() {
                return Value::Number(serde_json::Number::from(whole));
            }
        }
    }
    value.clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // The fields map of a JSON object body; anything else is empty.
    fn obj(body: Value) -> Map<String, Value> {
        if let Value::Object(map) = body {
            map
        } else {
            Map::new()
        }
    }

    #[test]
    fn a_null_logprobs_field_asks_for_no_logprobs() {
        // serve/api/logprobs.py checked() validates only values that are not
        // None, so an explicit null is the absent case and must not be refused
        // (F1).
        let fields = obj(json!({"logprobs": null}));
        assert_eq!(logprobs_of(&fields), Ok(None));
    }

    #[test]
    fn a_tool_choice_naming_a_tool_the_request_lacks_is_refused() {
        // serve/frontend.py 1014 raises f"...no tool named {name!r}": repr's
        // single quotes. The refusal also wrapped py_repr_name in a literal
        // '{}', doubling them (F7).
        let fields = obj(json!({
            "tool_choice": {"type": "function", "function": {"name": "ghost"}}
        }));
        let tools = [ToolSpec {
            name: "real".to_string(),
            description: None,
            parameters_json: "{}".to_string(),
        }];
        assert_eq!(
            tool_choice_of(&fields, &tools),
            Err("tool_choice: the request has no tool named 'ghost'".to_string())
        );
    }

    #[test]
    fn a_grammar_that_is_not_a_string_is_a_gbnf_string_refusal() {
        // serve/handler.py 1263-1265: a grammar field that is not a string is
        // "grammar: a GBNF string", not dropped on the floor (the grammar-string
        // gap).
        let fields = obj(json!({"grammar": 123}));
        assert_eq!(
            request_grammar(&fields, true),
            Err("grammar: a GBNF string".to_string())
        );
    }

    #[test]
    fn a_none_tool_choice_offers_no_tools() {
        // serve/frontend.py 1005-1006 forced_call: tool_choice "none" returns
        // (None, None), so the tools are dropped - neither the engine nor the
        // tools grammar sees them (F4).
        let fields = obj(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}],
            "tool_choice": "none",
        }));
        let req = match chat_request(&fields, None, &ChatDefaults::default(), false) {
            Ok(req) => req,
            Err(e) => panic!("a valid none-choice request must translate: {e}"),
        };
        assert!(req.tools.is_empty(), "tool_choice none must offer no tools");
    }

    // reasoning_of as a spec, panicking on a refusal the test does not want.
    fn reasoning_spec(fields: Value, defaults: &ChatDefaults) -> ReasoningSpec {
        match reasoning_of(&obj(fields), defaults) {
            Ok(spec) => spec,
            Err(e) => panic!("the request must translate: {e}"),
        }
    }

    #[test]
    fn an_effort_of_none_turns_thinking_off_over_the_server_default() {
        // frontend.py 104-116 effort_kwargs maps "none" to enable_thinking
        // False, and 734-735 let that off win over the server's default (F5).
        let defaults = ChatDefaults {
            reasoning_effort: Some("high".to_string()),
            ..Default::default()
        };
        let got = reasoning_spec(json!({"reasoning_effort": "none"}), &defaults);
        assert_eq!(got.effort, None);
    }

    #[test]
    fn an_off_effort_beats_a_template_effort() {
        // frontend.py 727-735: the template's reasoning_effort updates the
        // kwargs, but an off the request already set ("none") still wins (F5).
        let got = reasoning_spec(
            json!({
                "reasoning_effort": "none",
                "chat_template_kwargs": {"reasoning_effort": "high"},
            }),
            &ChatDefaults::default(),
        );
        assert_eq!(got.effort, None);
    }

    #[test]
    fn a_zero_reasoning_budget_turns_thinking_off() {
        // frontend.py 137-138 llama_budget: reasoning_budget 0 is thinking off
        // (F5), over the server's default effort.
        let defaults = ChatDefaults {
            reasoning_effort: Some("high".to_string()),
            ..Default::default()
        };
        let got = reasoning_spec(json!({"reasoning_budget": 0}), &defaults);
        assert_eq!(got.effort, None);
    }

    #[test]
    fn a_positive_reasoning_budget_names_a_level() {
        // frontend.py 122-127 budget_effort: up to 2048 low, up to 8192 medium,
        // else high; 3000 is medium (F6). The raw cap still rides along.
        let got = reasoning_spec(json!({"reasoning_budget": 3000}), &ChatDefaults::default());
        assert_eq!(got.effort.as_deref(), Some("medium"));
        assert_eq!(got.budget_tokens, Some(3000));
    }

    #[test]
    fn a_negative_reasoning_budget_asks_for_the_highest_effort() {
        // frontend.py 139-140 llama_budget: a negative budget is unbounded,
        // which asks for "max" (F6).
        let got = reasoning_spec(json!({"reasoning_budget": -1}), &ChatDefaults::default());
        assert_eq!(got.effort.as_deref(), Some("max"));
    }

    #[test]
    fn a_request_effort_beats_the_level_a_budget_names() {
        // frontend.py 719-720: {**llama_budget, **effort_kwargs} - the request's
        // effort wins over the level the budget implies. 3000 would be medium,
        // but the request names low (F6).
        let got = reasoning_spec(
            json!({"reasoning_budget": 3000, "reasoning_effort": "low"}),
            &ChatDefaults::default(),
        );
        assert_eq!(got.effort.as_deref(), Some("low"));
    }

    #[test]
    fn budget_opt_out_is_some_zero() {
        // service.py S345-373: an explicit 0 or less returns None and does NOT
        // fall back to the server default (the default is read only when no
        // field is present); the spec carries that opt-out as Some(0), so the
        // `.or(defaults)` in reasoning_of leaves it alone. A value above
        // u32::MAX saturates where Python keeps the large int.
        let defaults = ChatDefaults {
            reasoning_budget_tokens: Some(500),
            ..Default::default()
        };
        assert_eq!(reasoning_spec(json!({}), &defaults).budget_tokens, Some(500));
        assert_eq!(
            reasoning_spec(json!({"reasoning_budget_tokens": 0}), &defaults).budget_tokens,
            Some(0)
        );
        assert_eq!(
            reasoning_spec(json!({"thinking_budget_tokens": -3}), &defaults).budget_tokens,
            Some(0)
        );
        assert_eq!(
            reasoning_spec(json!({"thinking": {"budget_tokens": 0}}), &defaults).budget_tokens,
            Some(0)
        );
        assert_eq!(
            reasoning_spec(json!({"reasoning_budget_tokens": 300}), &defaults).budget_tokens,
            Some(300)
        );
        assert_eq!(
            reasoning_spec(json!({"reasoning_budget_tokens": 5_000_000_000i64}), &defaults).budget_tokens,
            Some(u32::MAX)
        );
        // reasoning_budget 0 also turns thinking off through llama_budget: both
        // effects stay (frontend.py 137-138).
        let got = reasoning_spec(json!({"reasoning_budget": 0}), &defaults);
        assert_eq!(got.budget_tokens, Some(0));
        assert_eq!(got.effort, None);
        // A server default of 0 is no budget, not an opt-out (S345-373 return
        // None, `explicit` false), so a request naming no field stays None while
        // an explicit 0 still reads as the Some(0) opt-out.
        let zero_default = ChatDefaults {
            reasoning_budget_tokens: Some(0),
            ..Default::default()
        };
        assert_eq!(reasoning_spec(json!({}), &zero_default).budget_tokens, None);
        assert_eq!(
            reasoning_spec(json!({"reasoning_budget_tokens": 0}), &zero_default).budget_tokens,
            Some(0)
        );
    }

    #[test]
    fn each_off_switch_alone_turns_thinking_off() {
        // frontend.py 726-740: every off switch alone - the top-level
        // enable_thinking, reasoning.enabled, the template's enable_thinking /
        // thinking, an effort that means off - turns thinking off (IR-6 r1).
        for (what, body) in [
            ("enable_thinking", json!({"enable_thinking": false})),
            ("reasoning.enabled", json!({"reasoning": {"enabled": false}})),
            (
                "chat_template_kwargs.enable_thinking",
                json!({"chat_template_kwargs": {"enable_thinking": false}}),
            ),
            (
                "chat_template_kwargs.thinking",
                json!({"chat_template_kwargs": {"thinking": false}}),
            ),
            ("reasoning_effort none", json!({"reasoning_effort": "none"})),
        ] {
            assert!(
                !reasoning_spec(body, &ChatDefaults::default()).thinking,
                "{what} must turn thinking off"
            );
        }
    }

    #[test]
    fn a_request_naming_no_off_switch_leaves_thinking_on() {
        // service.py 1388: `kwargs.get("enable_thinking", True) is not False` -
        // no switch and an explicit true both leave thinking on (IR-6 r1).
        assert!(reasoning_spec(json!({}), &ChatDefaults::default()).thinking);
        assert!(reasoning_spec(json!({"enable_thinking": true}), &ChatDefaults::default()).thinking);
    }

    #[test]
    fn the_templates_thinking_word_beats_its_enable_thinking() {
        // frontend.py 736-740: chat_template_kwargs.thinking is Qwen4's own
        // name for enable_thinking and wins over it, so `{"thinking": true,
        // "enable_thinking": false}` stays on (IR-6 r1).
        let got = reasoning_spec(
            json!({"chat_template_kwargs": {"thinking": true, "enable_thinking": false}}),
            &ChatDefaults::default(),
        );
        assert!(
            got.thinking,
            "the template's thinking true wins over its enable_thinking false"
        );
    }

    #[test]
    fn a_completions_request_leaves_thinking_off() {
        // handler.py 1430: the completions route runs `run_raw` - the raw
        // prompt continues with no template and no thinking, so the spec
        // leaves thinking off (IR-6 r1).
        let req = match completions_request(&obj(json!({"prompt": "hi"})), None, &ChatDefaults::default(), false) {
            Ok(req) => req,
            Err(e) => panic!("a valid completion must translate: {e}"),
        };
        assert!(req.reasoning.raw);
        assert!(!req.reasoning.thinking, "a raw completion has no thinking");
    }

    #[test]
    fn the_default_spec_leaves_thinking_on() {
        // thinking defaults ON: a request that says nothing leaves the
        // template's thinking as it is (IR-6 r1).
        assert!(ReasoningSpec::default().thinking);
    }

    #[test]
    fn a_falsy_template_switch_word_turns_thinking_off() {
        // basalt @ 0db0a4faa, serve/frontend.py 737-740: the template words are
        // Python `not` tests, so null, 0 and "" are off like false (IR-6 r2).
        for (what, body) in [
            (
                "enable_thinking null",
                json!({"chat_template_kwargs": {"enable_thinking": null}}),
            ),
            (
                "enable_thinking 0",
                json!({"chat_template_kwargs": {"enable_thinking": 0}}),
            ),
            (
                "enable_thinking empty string",
                json!({"chat_template_kwargs": {"enable_thinking": ""}}),
            ),
            (
                "thinking null over enable_thinking true",
                json!({"chat_template_kwargs": {"thinking": null, "enable_thinking": true}}),
            ),
            (
                "thinking false over enable_thinking true",
                json!({"chat_template_kwargs": {"thinking": false, "enable_thinking": true}}),
            ),
        ] {
            assert!(
                !reasoning_spec(body, &ChatDefaults::default()).thinking,
                "{what} must turn thinking off"
            );
        }
    }

    #[test]
    fn a_truthy_template_thinking_word_leaves_thinking_on() {
        // basalt @ 0db0a4faa, serve/frontend.py 739-740: `not` of a truthy
        // thinking (1) is False, so thinking stays on (IR-6 r2).
        let got = reasoning_spec(
            json!({"chat_template_kwargs": {"thinking": 1}}),
            &ChatDefaults::default(),
        );
        assert!(got.thinking, "a truthy template thinking (1) leaves thinking on");
    }

    #[test]
    fn a_falsy_top_level_enable_thinking_still_leaves_thinking_on() {
        // basalt @ 0db0a4faa, serve/frontend.py 726 is `is False`, not `not`:
        // a null or 0 top-level enable_thinking is not the off switch (IR-6 r2).
        assert!(
            reasoning_spec(json!({"enable_thinking": null}), &ChatDefaults::default()).thinking,
            "a null top-level enable_thinking is not `is False`"
        );
        assert!(
            reasoning_spec(json!({"enable_thinking": 0}), &ChatDefaults::default()).thinking,
            "a 0 top-level enable_thinking is not `is False`"
        );
    }

    #[test]
    fn a_server_default_effort_that_means_off_turns_thinking_off() {
        // basalt @ 0db0a4faa, serve/service.py 1401-1403: the default effort is
        // applied through effort_kwargs, so a default of "none" turns thinking
        // off (IR-6 r2).
        let defaults = ChatDefaults {
            reasoning_effort: Some("none".to_string()),
            ..Default::default()
        };
        let got = reasoning_spec(json!({}), &defaults);
        assert!(!got.thinking, "a server default effort of none is off");
        assert_eq!(got.effort, None);
    }

    #[test]
    fn a_request_effort_beats_a_server_default_that_means_off() {
        // basalt @ 0db0a4faa, serve/service.py 1401-1403: the default fills only
        // a request that names no level, so "high" beats a "none" default
        // (IR-6 r2).
        let defaults = ChatDefaults {
            reasoning_effort: Some("none".to_string()),
            ..Default::default()
        };
        let got = reasoning_spec(json!({"reasoning_effort": "high"}), &defaults);
        assert!(got.thinking);
        assert_eq!(got.effort.as_deref(), Some("high"));
    }

    #[test]
    fn a_falsy_reasoning_effort_falls_back_to_the_reasoning_object() {
        // basalt @ 0db0a4faa, serve/frontend.py 720-721: `reasoning_effort or
        // reasoning.effort` - a falsy top-level value falls through (IR-6 r2).
        let got = reasoning_spec(
            json!({"reasoning_effort": "", "reasoning": {"effort": "none"}}),
            &ChatDefaults::default(),
        );
        assert!(
            !got.thinking,
            "an empty reasoning_effort falls back to reasoning.effort none"
        );
        // A false reasoning_effort is falsy too, so it falls through to the
        // absent reasoning.effort and is not itself the off switch (720-721).
        assert!(
            reasoning_spec(json!({"reasoning_effort": false}), &ChatDefaults::default()).thinking,
            "a false reasoning_effort falls through to the absent reasoning.effort"
        );
    }

    #[test]
    fn a_chat_request_streams_tools_only_when_streamed() {
        // IR-9: basalt @ 0db0a4faa, serve/api/openai.py 106 passes
        // `stream_tools=bool(req.get("stream"))` - the mapper's `stream` read
        // (`truthy`, the same the handler's 1053/1061 stream read uses).
        let streams_tools = |body: Value| match chat_request(&obj(body), None, &ChatDefaults::default(), false) {
            Ok(request) => request.stream_tools,
            Err(message) => panic!("the body must translate, refused with: {message}"),
        };
        let messages = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8});
        let mut streamed = messages.clone();
        streamed["stream"] = json!(true);
        assert!(
            streams_tools(streamed),
            "a streamed chat streams its tools (openai.py 106)"
        );
        assert!(
            !streams_tools(messages.clone()),
            "an absent stream is falsy: bool(None) is False"
        );
        let mut unstreamed = messages;
        unstreamed["stream"] = json!(false);
        assert!(!streams_tools(unstreamed), "stream false is falsy");
    }

    #[test]
    fn a_completion_keeps_stream_tools_on() {
        // IR-9: `run_raw` has no tool parser at all (serve/service.py 2387-2639),
        // so the completions mapper pins `stream_tools: true` whatever the
        // body's stream flag says.
        let fields = obj(json!({"prompt": "hi", "max_tokens": 8, "stream": false}));
        let got = match completions_request(&fields, None, &ChatDefaults::default(), false) {
            Ok(request) => request.stream_tools,
            Err(message) => panic!("the body must translate, refused with: {message}"),
        };
        assert!(got, "a completion keeps stream_tools on (no tool parser reads it)");
    }

    #[test]
    fn effort_kind_unicode_decimal_digits() {
        // `int("１２") == 12` and `int("１００") == 100`; the scripts mix as
        // Python's `int()` reads them: `int("１٣") == 13`.
        for (text, want) in [("１２", "12"), ("１００", "100"), ("１٣", "13")] {
            let value = Value::from(text);
            assert_eq!(
                effort_kind(Some(&value)),
                Ok(Some((Some(want.to_owned()), false))),
                "effort {text:?}"
            );
        }
    }

    #[test]
    fn effort_kind_unicode_digits_out_of_range_and_digit_not_decimal() {
        // `int("１０１") == 101` and `int("１２3") == 123` parse but sit outside
        // 1..=100, so both fall through to the unknown-effort 400; `"²"` is
        // `isdigit` but `int()` raises there, and `decimal_value` is `None`.
        for text in ["１０１", "１２3", "²"] {
            let value = Value::from(text);
            match effort_kind(Some(&value)) {
                Err(err) => assert!(err.contains("unknown reasoning effort"), "effort {text:?}: {err}"),
                Ok(got) => panic!("the effort {text:?} must be refused, got: {got:?}"),
            }
        }
    }

    #[test]
    fn effort_kind_level_words_unchanged() {
        let value = Value::from("high");
        assert_eq!(effort_kind(Some(&value)), Ok(Some((Some("high".to_owned()), false))));
    }
}
