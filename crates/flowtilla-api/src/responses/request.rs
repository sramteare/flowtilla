//! The Responses API request going down: the `POST /v1/responses` body as the
//! engine's [`GenRequest`](flowtilla_engine::generate::GenRequest), every
//! refusal a [`ResponsesError`] with the Python's message, param and code
//! (lane D, LD3).
//!
//! Python: basalt @ 0db0a4faa `serve/api/responses.py` (the request half:
//! `ResponsesError`/`error_body` 36-54, `_content`/`_reasoning_text`/
//! `_arguments`/`_tool_output` 56-159, `input_messages`/`_order_tool_results`
//! 161-275, `request_tools` 277-343, `text_format`/`check_request`/
//! `requested_logprobs`/`template_kwargs` 346-408), `serve/handler.py`
//! 1243-1306 `_responses_prepare` (the check order and the param each error
//! names) and `serve/frontend.py`'s `stable_tool_order`, `_late_system_to_user`
//! and `forced_call`.
//!
//! Translation only, as `docs/plan.md` §3 asks of this crate: no axum type, no
//! router state, no socket. The HTTP that surrounds it - reading the body, the
//! status line, the SSE frames - stays in the server's route, which calls these.
//!
//! An `input_file` with its `file_data` is read by the text half of the
//! Python's `expand_documents` (TR2): the bytes a text document carries
//! (basalt @ 0db0a4faa `serve/api/documents.py` 52-70, `_document_items`
//! 111-128 and `_read` 209-245, called from `serve/frontend.py` 224-225) go
//! down as a [`ContentPart::Document`], which the render expands to the
//! `<document>` text. A PDF, an Office file and a part named by URL are still
//! refused rather than silently gone from a question that was asked of it -
//! this translation reads no PDF and fetches no URL. An `input_file` with
//! neither bytes nor a URL is still the Python's own refusal, which is a port
//! and not a divergence. A video part is carried as a [`ContentPart::Video`],
//! its source and the `fps`/`max_frames` the part asks for (basalt @ 0db0a4faa
//! `serve/api/responses.py` 98-103, `serve/frontend.py` 182-215).
//!
//! LD-R slice c1 opened this route: the translation carries what Python's render
//! reads, so [`responses_request`] sets [`GenRequest::render_ok`] true and the
//! message lists render on an engine that renders.
//!
//! The chat-body validation is shared with LC1's `openai::request` (the layer
//! table carries `responses::request = ["errors", "openai::request"]`): the
//! sampling, the stop strings, the response format and the grammar, the tool
//! choice and the reasoning words are the same checks the chat path runs, in
//! the same words.

use std::fmt::Write;

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use flowtilla_engine::generate::{
    expand_documents, ChatMessage, ContentPart, GenRequest, Prompt, ReasoningSpec, Role, ToolCall, ToolChoice, ToolSpec,
};
use flowtilla_engine::media::ImageSources;
use serde_json::{json, Map, Value};

use crate::errors::py_string;
use crate::openai::request::{
    budget_tokens, check_format, effort_kind, grammar_of, py_repr, render_format, require_grammar, sampling_of,
    stop_of, tool_choice_of, truthy, video_option, with_defaults, ChatDefaults,
};

/// Our own reasoning replay strings; others' are ignored
/// (basalt @ 0db0a4faa `serve/api/responses.py` 33).
const ENCRYPTED_PREFIX: &str = "basalt.r1:";

/// The image and video part types (`serve/frontend.py` 105-106).
const IMAGE_PARTS: [&str; 3] = ["image_url", "input_image", "image"];
const VIDEO_PARTS: [&str; 3] = ["video_url", "input_video", "video"];

/// `OpenAI`'s limit on `top_logprobs`, and the engine's
/// (basalt @ 0db0a4faa `serve/api/logprobs.py` 10).
const MAX_TOP_LOGPROBS: i64 = 20;

/// The include entry that asks for the output text's logprobs
/// (basalt @ 0db0a4faa `serve/api/responses.py` 396-402).
const LOGPROBS_INCLUDE: &str = "message.output_text.logprobs";
// The refusal (basalt @ 0db0a4faa serve/api/responses.py 36-54).

/// A request error in the Responses format: `{"error": {"message", "type",
/// "param", "code"}}`.
///
/// Python: `ResponsesError` (basalt @ 0db0a4faa `serve/api/responses.py`
/// 36-49). Every refusal this translation raises carries the default status 400
/// and the default kind `invalid_request_error`; the 404 of the stateless
/// contract is [`stored_response_not_found`]'s, not one of these.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResponsesError {
    /// The refusal's message (`str(self)` in Python).
    pub message: String,
    /// The field the refusal names, when the Python gives one.
    pub param: Option<String>,
    /// The refusal's error code, when the Python gives one.
    pub code: Option<String>,
    /// The HTTP status: 400 for every request refusal.
    pub status: u16,
    /// The error type: `invalid_request_error` for every request refusal.
    pub kind: &'static str,
}

impl ResponsesError {
    /// A refusal with the Python's default status and kind.
    fn refuse(message: impl Into<String>, param: Option<&str>, code: Option<&str>) -> Self {
        Self {
            message: message.into(),
            param: param.map(String::from),
            code: code.map(String::from),
            status: 400,
            kind: "invalid_request_error",
        }
    }

    /// The body the route answers with: `error_body` of the message, the kind,
    /// the param and the code (basalt @ 0db0a4faa `serve/api/responses.py`
    /// 48-49).
    #[must_use]
    pub fn body(&self) -> String {
        error_body(&self.message, self.kind, self.param.as_deref(), self.code.as_deref())
    }
}

/// The Responses error body: `{"error": {"message", "type", "param", "code"}}`,
/// in that key order, a `null` for a param or code the Python left out.
///
/// Python: `error_body` (basalt @ 0db0a4faa `serve/api/responses.py` 52-54),
/// written by `handler.py`'s `_json` as `json.dumps(obj, ensure_ascii=False)`.
#[must_use]
pub fn error_body(message: &str, kind: &str, param: Option<&str>, code: Option<&str>) -> String {
    format!(
        "{{\"error\": {{\"message\": {}, \"type\": {}, \"param\": {}, \"code\": {}}}}}",
        py_string(message),
        py_string(kind),
        json_or_null(param),
        json_or_null(code)
    )
}

/// A string as JSON, or `null` for the Python's `None`.
fn json_or_null(value: Option<&str>) -> String {
    match value {
        Some(text) => py_string(text),
        None => "null".to_string(),
    }
}

/// The 404 of `POST /v1/responses/{id}` and of the `/cancel` route: nothing is
/// stored, so the id names nothing.
///
/// Python: basalt @ 0db0a4faa `serve/handler.py` 669-672, which answers
/// `responses_error_body(..., code="not_found")` - the default kind
/// `invalid_request_error`, no param, and the stateless sentence.
#[must_use]
pub fn stored_response_not_found() -> String {
    error_body(
        "this server keeps no responses (stateless); send the whole conversation to POST /v1/responses",
        "invalid_request_error",
        None,
        Some("not_found"),
    )
}

// The tools (basalt @ 0db0a4faa serve/api/responses.py 284-311 `names`).

/// How a flat template tool name maps back to the client's tool: a function the
/// model calls with JSON arguments, or a custom tool that takes raw text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolKind {
    /// A function tool (`"type": "function"`).
    Function,
    /// A custom tool (`"type": "custom"`).
    Custom,
}

/// One client tool, as `request_tools`' `names` maps its flat template name to
/// it: the namespace it was declared under (if any), its own name, and its kind.
///
/// Python: the `(namespace, name, kind)` tuple of basalt @ 0db0a4faa
/// `serve/api/responses.py` 311 (`names[flat] = (namespace, name, kind)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolName {
    /// The namespace the tool was declared under, for a namespaced tool.
    pub namespace: Option<String>,
    /// The tool's own name, without the namespace.
    pub name: String,
    /// Whether the client declared it a function or a custom tool.
    pub kind: ToolKind,
}

// The translation.

/// What one `POST /v1/responses` body asks the engine for, and what the route
/// needs beside it: the [`GenRequest`], the flat-name to client-tool map (for
/// the answer's tool names), the hosted tool types left out (the route warns
/// once each), and whether the client asked for the reasoning's encrypted
/// content.
#[derive(Debug, Clone, PartialEq)]
pub struct ResponsesAsk {
    /// The engine request.
    pub gen: GenRequest,
    /// Each template tool's flat name mapped to the client's tool, in request
    /// order.
    pub names: Vec<(String, ToolName)>,
    /// The hosted tool types left out of the request, in the order they were
    /// seen; the route warns about each once.
    pub hosted_skipped: Vec<String>,
    /// Whether the request's `include` names `reasoning.encrypted_content`, so
    /// the answer carries the reasoning as an opaque replay string.
    pub encrypted: bool,
}

/// The `POST /v1/responses` body as the engine's [`GenRequest`], in the order
/// `serve/handler.py` 1243-1306 `_responses_prepare` checks them:
/// `check_request`, `input_messages`, `request_tools`, `forced_call` (param
/// `tool_choice`), the effort (param `reasoning.effort`), the `text.format`
/// check and its grammar gate (both `response_format` rewritten to
/// `text.format`, param `text.format`), the grammar (param `grammar`), the
/// reasoning budget (param `reasoning_budget_tokens`), the sampling (param the
/// text before the first `:`), the logprobs, the stop strings (param `stop`),
/// and `max_output_tokens` (or 0) as the cap.
///
/// `session` is the affinity key the route already computed; `defaults` are the
/// per-model defaults the request's own values sit on; `gbnf_grammar` is the
/// server's `--gbnf-grammar` option, which gates the request's own
/// `grammar`/`grammar_schema`.
///
/// # Errors
///
/// A [`ResponsesError`] with the Python's message, param and code for every
/// refusal, in the route's own wrapping.
pub fn responses_request(
    fields: &Map<String, Value>,
    session: Option<String>,
    defaults: &ChatDefaults,
    gbnf_grammar: bool,
) -> Result<ResponsesAsk, ResponsesError> {
    // serve/handler.py 1244: check_request - what a stateless server cannot do.
    check_request(fields)?;
    // 1245: input_messages - instructions + input as the conversation. The Python
    // expands a document here and carries it (`_content` -> `_parts_of` ->
    // `expand_documents`); this port reads no file, so a part it cannot carry is
    // recorded there rather than refused at once, and raised after every check
    // below, so the first genuine refusal keeps its order.
    let (messages, unfreezable) = input_messages(fields)?;
    // 1246: request_tools - the template tools, the name map, the hosted types.
    let (tools, names, skipped) = request_tools(fields)?;
    // 1247-1250: forced_call - a bad choice names `tool_choice`.
    let offered = tools.unwrap_or_default();
    let tool_choice =
        tool_choice_of(fields, &offered).map_err(|e| ResponsesError::refuse(e, Some("tool_choice"), None))?;
    // frontend.py 1005-1006: a "none" choice offers no tools, to the engine or
    // to the tools grammar.
    let tools = if matches!(tool_choice, ToolChoice::None) {
        Vec::new()
    } else {
        offered
    };
    // 1251: template_kwargs - the effort, which names `reasoning.effort`, and the
    // off an effort that means off carries.
    let (effort, thinking_off) = reasoning_effort(fields, defaults)?;
    // 1252-1258: text.format through the chat path's check_format and the
    // grammar gate, both refusals rewritten to `text.format`.
    let format_value = text_format(fields).map_err(|e| text_format_refusal(&e))?;
    let format = check_format(format_value.as_ref()).map_err(|e| text_format_refusal(&e))?;
    require_grammar(&format, defaults.grammar).map_err(|e| text_format_refusal(&e))?;
    // 1260-1264: the grammar - the request's own or what its tools and format
    // ask for.
    let grammar = grammar_of(fields, &tools, &tool_choice, &format, defaults, gbnf_grammar)
        .map_err(|e| ResponsesError::refuse(e, Some("grammar"), None))?;
    // 1275-1278: the reasoning budget, which names `reasoning_budget_tokens`.
    let budget = budget_tokens(fields).map_err(|e| ResponsesError::refuse(e, Some("reasoning_budget_tokens"), None))?;
    // 1279-1283: the sampling, whose refusal names the key before the first
    // `:` of the checker's own message.
    let sampling = sampling_of(fields).map_err(|e| {
        let param = e
            .split(':')
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or_default()
            .to_string();
        ResponsesError::refuse(e, Some(&param), None)
    })?;
    // 1284: requested_logprobs - the alternatives the output text carries.
    let logprobs = requested_logprobs(fields)?;
    // 1285-1287: stop_strings, which names `stop`.
    let stop = stop_of(fields).map_err(|e| ResponsesError::refuse(e, Some("stop"), None))?;
    // The Python's last check before the engine call (basalt @ 0db0a4faa
    // `serve/handler.py` 1288-1296): a document part is refused here, after
    // every check the route runs before it, so a request that is bad in some
    // other way is told about that first - the part alone does not get its turn.
    if let Some(error) = unfreezable {
        return Err(error);
    }
    // 1299: max_output_tokens (or 0) is the cap; check_request already made it
    // a positive whole number or left it out.
    let max_new = max_output_cap(fields);
    let reasoning = ReasoningSpec {
        effort,
        budget_tokens: budget.or(defaults.reasoning_budget_tokens.filter(|d| *d > 0)),
        // `reasoning.effort` is the route's only thinking switch: an effort that
        // means off is `enable_thinking: false` in the kwargs `template_kwargs`
        // built, and a server default that means off names it too
        // (serve/service.py 1401-1403), so it is the spec's switch - Python's
        // `thinking_on` (basalt @ 0db0a4faa serve/service.py 1383-1389) reads
        // `kwargs.get("enable_thinking", True) is not False`. The dialect's
        // `none_effort` exception (1389) is out of scope: the corpora assume a
        // template without its own none level; `minimal_off` (1391-1395:
        // `minimal` is thinking off for a template without that level) is
        // template-dependent too, and out of scope. `raw` stays false: Responses
        // is a chat route, the thinking split stands (raw is completions only).
        thinking: !thinking_off,
        ..ReasoningSpec::default()
    };
    // The server's sampling defaults under the request's own values (F2).
    let sampling = with_defaults(&sampling, &defaults.sampling);
    Ok(ResponsesAsk {
        gen: GenRequest {
            input: Prompt::Messages(messages),
            max_new,
            sampling,
            stop,
            logprobs,
            tools,
            tool_choice,
            grammar,
            response_format: render_format(&format),
            session,
            pin_session: false,
            reasoning,
            // IR-9: the Responses route keeps the S1719 default true
            // (`serve/handler.py` 1155: `run(...)` without a `stream_tools` word).
            stream_tools: true,
            tag: None,
            // The gate (C), LD-R slice c1: this route's translation now carries what
            // Python's render reads - the reasoning items as `reasoning_content`, the
            // separate text parts, `developer` as the system turn, the leading-system
            // merge, the late-system demotion and the tool-result order - so its message
            // lists render on an engine that renders. TR2's text documents render with
            // them; the document parts this port cannot read (a PDF, an Office file, a
            // URL) are refused 400 before a [`GenRequest`] is built
            // (`record_unfreezable`), so they never reach this flag.
            render_ok: true,
            // MV1b slice 1: the route stamps the real per-connection policy and the
            // model's video budget on the request before the turn runs; the
            // translation leaves the defaults (the remote policy with nothing
            // allowed, `serve/engine/image_source.py` 3-5).
            image_access: ImageSources::default(),
            video_max_tokens: None,
            answer_now: None,
        },
        names,
        hosted_skipped: skipped,
        encrypted: wants_encrypted(fields),
    })
}

// check_request (basalt @ 0db0a4faa serve/api/responses.py 380-397).

/// What this stateless server cannot do, refused before anything runs: a
/// previous response, a conversation, a background response, a stored prompt
/// template, a `max_output_tokens` that is not a positive whole number, and a
/// `reasoning` that is not an object. A `store: true` is not refused.
///
/// # Errors
///
/// The Python's own message, param and code for each.
fn check_request(fields: &Map<String, Value>) -> Result<(), ResponsesError> {
    if truthy(fields.get("previous_response_id").unwrap_or(&Value::Null)) {
        return Err(ResponsesError::refuse(
            "this server keeps no responses (stateless): send the whole conversation in input instead of \
             previous_response_id",
            Some("previous_response_id"),
            Some("unsupported_parameter"),
        ));
    }
    if truthy(fields.get("conversation").unwrap_or(&Value::Null)) {
        return Err(ResponsesError::refuse(
            "this server keeps no conversations (stateless): send the whole conversation in input",
            Some("conversation"),
            Some("unsupported_parameter"),
        ));
    }
    if truthy(fields.get("background").unwrap_or(&Value::Null)) {
        return Err(ResponsesError::refuse(
            "background responses are not supported: use stream or wait for the answer",
            Some("background"),
            Some("unsupported_parameter"),
        ));
    }
    if truthy(fields.get("prompt").unwrap_or(&Value::Null)) {
        return Err(ResponsesError::refuse(
            "stored prompt templates are not supported: send instructions and input",
            Some("prompt"),
            Some("unsupported_parameter"),
        ));
    }
    if let Some(value) = fields.get("max_output_tokens").filter(|v| !v.is_null()) {
        if !positive_whole(value) {
            return Err(ResponsesError::refuse(
                "max_output_tokens must be a positive whole number",
                Some("max_output_tokens"),
                None,
            ));
        }
    }
    if let Some(reasoning) = fields.get("reasoning").filter(|v| !v.is_null()) {
        if !reasoning.is_object() {
            return Err(ResponsesError::refuse(
                "reasoning must be an object",
                Some("reasoning"),
                None,
            ));
        }
    }
    Ok(())
}

/// Python's `isinstance(n, int) and not isinstance(n, bool) and n >= 1` for a
/// `max_output_tokens` that is present and not null (basalt @ 0db0a4faa
/// `serve/api/responses.py` 391-393).
fn positive_whole(value: &Value) -> bool {
    if value.is_boolean() {
        return false;
    }
    let Some(number) = value.as_number() else { return false };
    // A float is not a Python int, and serde_json holds a float where `as_i64`
    // and `as_u64` are both None.
    let whole = number
        .as_i64()
        .or_else(|| number.as_u64().and_then(|big| i64::try_from(big).ok()));
    whole.is_some_and(|v| v >= 1)
}

/// `max_output_tokens` (or 0) as the engine's cap
/// (basalt @ 0db0a4faa `serve/handler.py` 1299).
fn max_output_cap(fields: &Map<String, Value>) -> u32 {
    fields
        .get("max_output_tokens")
        .and_then(Value::as_u64)
        .map_or(0, |value| u32::try_from(value).unwrap_or(u32::MAX))
}

/// Whether the request's `include` names the reasoning's encrypted content
/// (basalt @ 0db0a4faa `serve/handler.py` 1305-1306).
fn wants_encrypted(fields: &Map<String, Value>) -> bool {
    include_list(fields)
        .iter()
        .any(|entry| entry == "reasoning.encrypted_content")
}

/// The request's `include` as a list of strings; anything that is not a list is
/// empty (basalt @ 0db0a4faa `serve/api/responses.py` 400).
fn include_list(fields: &Map<String, Value>) -> Vec<String> {
    fields
        .get("include")
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(Value::as_str).map(String::from).collect())
        .unwrap_or_default()
}

/// `requested_logprobs` (basalt @ 0db0a4faa `serve/api/responses.py` 400-408):
/// the alternatives a response's output text carries (`top_logprobs`, 0..20)
/// when `include` names `message.output_text.logprobs`, else None; a bad
/// `top_logprobs` is refused.
///
/// # Errors
///
/// `top_logprobs must be a whole number from 0 to 20`, param `top_logprobs`.
fn requested_logprobs(fields: &Map<String, Value>) -> Result<Option<u8>, ResponsesError> {
    if let Some(top) = fields.get("top_logprobs").filter(|v| !v.is_null()) {
        let whole = !top.is_boolean() && top.as_i64().is_some_and(|v| (0..=MAX_TOP_LOGPROBS).contains(&v));
        if !whole {
            return Err(ResponsesError::refuse(
                format!("top_logprobs must be a whole number from 0 to {MAX_TOP_LOGPROBS}"),
                Some("top_logprobs"),
                None,
            ));
        }
    }
    if !include_list(fields).iter().any(|entry| entry == LOGPROBS_INCLUDE) {
        return Ok(None);
    }
    let wanted = fields.get("top_logprobs").and_then(Value::as_i64).unwrap_or(0);
    u8::try_from(wanted).map(Some).map_err(|_| {
        ResponsesError::refuse(
            format!("top_logprobs must be a whole number from 0 to {MAX_TOP_LOGPROBS}"),
            Some("top_logprobs"),
            None,
        )
    })
}

// text.format, the effort, and the refusals the route rewrites.

/// The refusal of the `text.format` check and of its grammar gate: the message's
/// `response_format` becomes `text.format` and the param is `text.format`,
/// whatever param the raiser gave (basalt @ 0db0a4faa `serve/handler.py`
/// 1251-1258).
fn text_format_refusal(message: &str) -> ResponsesError {
    ResponsesError::refuse(
        message.replace("response_format", "text.format"),
        Some("text.format"),
        None,
    )
}

/// `text_format` (basalt @ 0db0a4faa `serve/api/responses.py` 346-371):
/// `text.format` as the chat path's `response_format` (None for plain text).
/// The errors carry the raiser's own param; the route rewrites them all to
/// `text.format` (see [`text_format_refusal`]).
///
/// # Errors
///
/// `text must be an object`, `text.format must be an object` and
/// `text.format.type must be text, json_object or json_schema`.
fn text_format(fields: &Map<String, Value>) -> Result<Option<Value>, String> {
    let Some(text) = fields.get("text").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let Some(text) = text.as_object() else {
        return Err("text must be an object".to_string());
    };
    let Some(format) = text.get("format").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let Some(format) = format.as_object() else {
        return Err("text.format must be an object".to_string());
    };
    match format.get("type") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(kind)) => match kind.as_str() {
            "text" => Ok(None),
            "json_object" => Ok(Some(json!({"type": "json_object"}))),
            "json_schema" => {
                let mut spec = Map::new();
                for key in ["name", "schema", "strict", "description"] {
                    if let Some(value) = format.get(key) {
                        spec.insert(key.to_string(), value.clone());
                    }
                }
                Ok(Some(json!({"type": "json_schema", "json_schema": Value::Object(spec)})))
            }
            _ => Err("text.format.type must be text, json_object or json_schema".to_string()),
        },
        // A type that is not a string is not text, json_object or json_schema.
        Some(_) => Err("text.format.type must be text, json_object or json_schema".to_string()),
    }
}

/// `template_kwargs` (basalt @ 0db0a4faa `serve/api/responses.py` 401-406): the
/// reasoning effort as the level word the engine's [`ReasoningSpec`] carries, and
/// whether the effort turns thinking off.
///
/// The Responses request names its effort only through `reasoning.effort` (the
/// chat path's `reasoning_effort` and `chat_template_kwargs` are not Responses
/// fields), so this reads that one field; an effort that turns thinking off
/// (`{"enable_thinking": false}` in the kwargs) leaves the effort unset, the
/// server's default does not fill it, and the ask is off; an absent effort takes
/// the server's - through [`effort_kind`], because service.py 1401-1403 applies
/// the default through `effort_kwargs`: a default that means off turns thinking
/// off and a level fills the effort. `reasoning.enabled` is not a Responses field
/// the route reads anywhere - Python ignores it too - so it turns nothing off
/// here.
///
/// # Errors
///
/// `unknown reasoning effort {value!r}: use none, low, medium, high or max`,
/// with the route's param `reasoning.effort` - for the request's own effort and
/// for a server default that is not a word the dialect knows.
fn reasoning_effort(
    fields: &Map<String, Value>,
    defaults: &ChatDefaults,
) -> Result<(Option<String>, bool), ResponsesError> {
    let asked = fields
        .get("reasoning")
        .and_then(Value::as_object)
        .and_then(|reasoning| reasoning.get("effort"))
        .filter(|v| !v.is_null());
    let (level, off) = effort_kind(asked)
        .map_err(|e| ResponsesError::refuse(e, Some("reasoning.effort"), None))?
        .unwrap_or_default();
    if off {
        return Ok((None, true));
    }
    if let Some(level) = level {
        return Ok((Some(level), false));
    }
    if let Some(default) = &defaults.reasoning_effort {
        let default = Value::String(default.clone());
        if let Some((level, default_off)) =
            effort_kind(Some(&default)).map_err(|e| ResponsesError::refuse(e, Some("reasoning.effort"), None))?
        {
            if default_off {
                return Ok((None, true));
            }
            return Ok((level, false));
        }
    }
    Ok((None, false))
}

// input_messages (basalt @ 0db0a4faa serve/api/responses.py 161-256).

/// `instructions` + `input` as the conversation P0a's [`Prompt::Messages`]
/// carries.
///
/// The turn grouping is the Python's, exactly: a function call joins the open
/// assistant turn unless thinking is pending; a reasoning item after a turn that
/// already has content or calls starts a new turn; outputs and user/system
/// messages close the open turn. Namespaced names become `ns.name`.
///
/// A reasoning item's text rides the next assistant turn as `reasoning_content`,
/// joined exactly as Python's `turn` joins it (basalt @ 0db0a4faa
/// `serve/api/responses.py` 175-183): the pending texts of one turn, in order.
///
/// # Errors
///
/// The Python's own message, param and code for every refusal.
fn input_messages(fields: &Map<String, Value>) -> Result<(Vec<ChatMessage>, Option<ResponsesError>), ResponsesError> {
    let mut conversation = Conversation {
        messages: Vec::new(),
        // The reasoning waiting for the assistant turn it belongs to, and the
        // open assistant message the next function call joins.
        thinking: Vec::new(),
        open_turn: None,
        // The first part the engine cannot carry, recorded instead of refused here so
        // the route's own order decides when it is answered (F1).
        unfreezable: None,
    };
    conversation.add_instructions(fields)?;
    let items = input_items(fields)?;
    for (index, item) in items.iter().enumerate() {
        let param = format!("input[{index}]");
        let Some(item) = item.as_object() else {
            return Err(ResponsesError::refuse(
                "expected an input item object",
                Some(&param),
                None,
            ));
        };
        conversation.add_item(item, &param)?;
    }
    order_tool_results(&mut conversation.messages);
    merge_leading_system(&mut conversation.messages);
    late_system_to_user(&mut conversation.messages);
    Ok((conversation.messages, conversation.unfreezable))
}

/// The conversation being built: the messages, the reasoning waiting for the
/// assistant turn it belongs to, the open assistant message the next function
/// call joins, and the first content part the engine cannot carry.
struct Conversation {
    messages: Vec<ChatMessage>,
    thinking: Vec<String>,
    open_turn: Option<usize>,
    /// The first part this translation cannot carry, held for
    /// [`responses_request`] to raise after the checks that come before the engine
    /// call (see [`record_unfreezable`]).
    unfreezable: Option<ResponsesError>,
}

impl Conversation {
    /// The `instructions` field as a leading system message; a missing, null or
    /// empty one adds nothing.
    ///
    /// # Errors
    ///
    /// The [`responses_content`] refusals for an `instructions` that is neither a
    /// string nor an array of content parts.
    fn add_instructions(&mut self, fields: &Map<String, Value>) -> Result<(), ResponsesError> {
        let Some(instructions) = fields.get("instructions").filter(|v| !v.is_null()) else {
            return Ok(());
        };
        if matches!(instructions, Value::String(text) if text.is_empty()) {
            return Ok(());
        }
        let content = if let Value::String(text) = instructions {
            vec![ContentPart::Text(text.clone())]
        } else {
            responses_content(Some(instructions), "instructions", &mut self.unfreezable)?
        };
        self.messages.push(assistant_message(Role::System, content));
        Ok(())
    }

    /// One input item as messages, with the turn grouping of basalt @ 0db0a4faa
    /// `serve/api/responses.py` 186-249.
    ///
    /// # Errors
    ///
    /// The Python's own message, param and code for every refusal.
    fn add_item(&mut self, item: &Map<String, Value>, param: &str) -> Result<(), ResponsesError> {
        match item_kind(item) {
            ItemKind::Named("message") => self.add_message(item, param)?,
            ItemKind::Named("reasoning") => self.add_reasoning(item, param)?,
            ItemKind::Named("function_call" | "custom_tool_call") => self.add_call(item, param)?,
            ItemKind::Named("function_call_output" | "custom_tool_call_output") => self.add_output(item, param)?,
            ItemKind::Named("item_reference") => {
                return Err(ResponsesError::refuse(
                    "item references need stored responses, and this server keeps none: send the items themselves",
                    Some(param),
                    Some("unsupported_parameter"),
                ));
            }
            ItemKind::Named("additional_tools") => {}
            ItemKind::Named(_) | ItemKind::Other | ItemKind::None => {
                let kind = item.get("type").unwrap_or(&Value::Null);
                return Err(ResponsesError::refuse(
                    format!("input items of type {} are not supported", py_repr(kind)),
                    Some(&format!("{param}.type")),
                    Some("unsupported_parameter"),
                ));
            }
        }
        Ok(())
    }

    /// A `message` item: an assistant message opens the turn the next call joins,
    /// any other role closes it.
    ///
    /// # Errors
    ///
    /// `unknown message role {role!r}` and the [`responses_content`] refusals.
    fn add_message(&mut self, item: &Map<String, Value>, param: &str) -> Result<(), ResponsesError> {
        let role = match item.get("role").and_then(Value::as_str) {
            Some("user") => Role::User,
            Some("assistant") => Role::Assistant,
            Some("system" | "developer") => Role::System,
            _ => {
                return Err(ResponsesError::refuse(
                    format!(
                        "unknown message role {}",
                        py_repr(item.get("role").unwrap_or(&Value::Null))
                    ),
                    Some(&format!("{param}.role")),
                    None,
                ));
            }
        };
        let content = responses_content(item.get("content"), &format!("{param}.content"), &mut self.unfreezable)?;
        if role == Role::Assistant {
            // turn(content): the reasoning pending rides this turn, and the turn
            // is the one the next call joins.
            let reasoning_content = self.take_thinking();
            self.open_turn = Some(self.messages.len());
            let mut message = assistant_message(Role::Assistant, content);
            message.reasoning_content = reasoning_content;
            self.messages.push(message);
        } else {
            self.open_turn = None;
            self.thinking.clear();
            self.messages.push(assistant_message(role, content));
        }
        Ok(())
    }

    /// A `reasoning` item: its text waits for the assistant turn it belongs to
    /// (or the empty-content turn a call opens next), and starts a new turn when
    /// the open one already has an answer or a call.
    ///
    /// # Errors
    ///
    /// The [`reasoning_text`] refusals.
    fn add_reasoning(&mut self, item: &Map<String, Value>, param: &str) -> Result<(), ResponsesError> {
        let text = reasoning_text(item, param)?;
        if text.is_empty() {
            return Ok(());
        }
        let closes = self.open_turn.is_some_and(|index| {
            let open = &self.messages[index];
            !open.tool_calls.is_empty() || !open.content.is_empty()
        });
        if closes {
            self.open_turn = None;
        }
        self.thinking.push(text);
        Ok(())
    }

    /// The reasoning pending as `turn()` sets it (basalt @ 0db0a4faa
    /// `serve/api/responses.py` 175-183): `None` when nothing waits, else the
    /// texts joined in order - never empty, since only a non-empty text is ever
    /// pushed ([`add_reasoning`]), and the pending is cleared either way.
    fn take_thinking(&mut self) -> Option<String> {
        if self.thinking.is_empty() {
            return None;
        }
        Some(std::mem::take(&mut self.thinking).join(""))
    }

    /// A `function_call` or `custom_tool_call` item: it joins the open assistant
    /// turn unless thinking is pending, and otherwise opens a new one.
    ///
    /// # Errors
    ///
    /// The [`function_call`] refusals.
    fn add_call(&mut self, item: &Map<String, Value>, param: &str) -> Result<(), ResponsesError> {
        let custom = matches!(item_kind(item), ItemKind::Named("custom_tool_call"));
        let call = function_call(item, param, custom)?;
        let target = match self.open_turn {
            Some(index) if self.thinking.is_empty() => index,
            _ => {
                // `turn()`: a new empty-content assistant turn, with the reasoning
                // pending riding it as `reasoning_content`.
                let reasoning_content = self.take_thinking();
                self.open_turn = Some(self.messages.len());
                let mut message = assistant_message(Role::Assistant, Vec::new());
                message.reasoning_content = reasoning_content;
                self.messages.push(message);
                self.messages.len() - 1
            }
        };
        self.messages[target].tool_calls.push(call);
        Ok(())
    }

    /// A `function_call_output` or `custom_tool_call_output` item: a tool message
    /// that closes the open turn.
    ///
    /// # Errors
    ///
    /// `call_id must be a string` and the [`tool_output`] refusals.
    fn add_output(&mut self, item: &Map<String, Value>, param: &str) -> Result<(), ResponsesError> {
        let call_id = item.get("call_id");
        if let Some(call_id) = call_id.filter(|v| !v.is_null()) {
            if !call_id.is_string() {
                return Err(ResponsesError::refuse(
                    "call_id must be a string",
                    Some(&format!("{param}.call_id")),
                    None,
                ));
            }
        }
        let content = tool_output(item, param, &mut self.unfreezable)?;
        self.messages.push(ChatMessage {
            role: Role::Tool,
            content,
            tool_calls: Vec::new(),
            tool_call_id: call_id.and_then(Value::as_str).map(String::from),
            name: None,
            reasoning_content: None,
        });
        self.open_turn = None;
        self.thinking.clear();
        Ok(())
    }
}

/// The `input` field as the items the conversation is built from: a missing or
/// null one is refused, a string is one user message, and a list stands.
///
/// # Errors
///
/// `input is required: a string or an array of input items` and `input must be a
/// string or an array of input items`.
fn input_items(fields: &Map<String, Value>) -> Result<Vec<Value>, ResponsesError> {
    match fields.get("input") {
        None | Some(Value::Null) => Err(ResponsesError::refuse(
            "input is required: a string or an array of input items",
            Some("input"),
            Some("missing_required_parameter"),
        )),
        Some(Value::String(text)) => Ok(vec![json!({"type": "message", "role": "user", "content": text})]),
        Some(Value::Array(items)) => Ok(items.clone()),
        Some(_) => Err(ResponsesError::refuse(
            "input must be a string or an array of input items",
            Some("input"),
            None,
        )),
    }
}
/// A message with the given role and content, and no tool words.
fn assistant_message(role: Role, content: Vec<ContentPart>) -> ChatMessage {
    ChatMessage {
        role,
        content,
        tool_calls: Vec::new(),
        tool_call_id: None,
        name: None,
        reasoning_content: None,
    }
}

/// One input item's kind (basalt @ 0db0a4faa `serve/api/responses.py` 187:
/// `item.get("type") or ("message" if "role" in item else None)`).
enum ItemKind<'a> {
    /// A type word (a string).
    Named(&'a str),
    /// A `type` that is present and truthy but not a string: the Python keeps it
    /// as the kind, no branch matches it, and the role below it is not read, so
    /// it is refused as an unknown type.
    Other,
    /// No type and no role.
    None,
}

fn item_kind(item: &Map<String, Value>) -> ItemKind<'_> {
    if let Some(value) = item.get("type") {
        if truthy(value) {
            return match value {
                Value::String(text) => ItemKind::Named(text),
                Value::Null | Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_) => ItemKind::Other,
            };
        }
    }
    if item.get("role").is_some() {
        ItemKind::Named("message")
    } else {
        ItemKind::None
    }
}

/// A `function_call` or `custom_tool_call` item as a [`ToolCall`]
/// (basalt @ 0db0a4faa `serve/api/responses.py` 213-234).
///
/// # Errors
///
/// `a function_call needs a name`, `namespace must be a string`, `call_id must
/// be a string` and `function_call arguments must be a JSON string`.
fn function_call(item: &Map<String, Value>, param: &str, custom: bool) -> Result<ToolCall, ResponsesError> {
    let name = item.get("name").and_then(Value::as_str).filter(|name| !name.is_empty());
    let Some(name) = name else {
        return Err(ResponsesError::refuse(
            "a function_call needs a name",
            Some(&format!("{param}.name")),
            None,
        ));
    };
    let namespace = item.get("namespace");
    if let Some(namespace) = namespace.filter(|v| !v.is_null()) {
        if !namespace.is_string() {
            return Err(ResponsesError::refuse(
                "namespace must be a string",
                Some(&format!("{param}.namespace")),
                None,
            ));
        }
    }
    let flat = match namespace.and_then(Value::as_str).filter(|ns| !ns.is_empty()) {
        Some(namespace) => format!("{namespace}.{name}"),
        None => name.to_string(),
    };
    let call_id = item.get("call_id");
    if let Some(call_id) = call_id.filter(|v| !v.is_null()) {
        if !call_id.is_string() {
            return Err(ResponsesError::refuse(
                "call_id must be a string",
                Some(&format!("{param}.call_id")),
                None,
            ));
        }
    }
    // A custom tool call takes raw text; a function call takes JSON arguments.
    let arguments = if custom {
        let text = item.get("input").and_then(Value::as_str).unwrap_or("");
        json!({"input": text})
    } else {
        call_arguments(item.get("arguments"), &format!("{param}.arguments"))?
    };
    Ok(ToolCall {
        id: call_id.and_then(Value::as_str).unwrap_or("").to_string(),
        name: flat,
        arguments: arguments.to_string(),
    })
}

/// `_arguments` (basalt @ 0db0a4faa `serve/api/responses.py` 121-133): a
/// function call's arguments as the mapping the template renders; non-object
/// arguments are kept as text, and a cut-off call does not refuse the turn.
///
/// # Errors
///
/// `function_call arguments must be a JSON string`.
fn call_arguments(raw: Option<&Value>, param: &str) -> Result<Value, ResponsesError> {
    match raw {
        None | Some(Value::Null) => Ok(json!({})),
        Some(Value::Object(mapping)) => Ok(Value::Object(mapping.clone())),
        Some(Value::String(text)) => {
            if text.trim().is_empty() {
                return Ok(json!({}));
            }
            Ok(match serde_json::from_str::<Value>(text) {
                Ok(Value::Object(mapping)) => Value::Object(mapping),
                Ok(other) => json!({"arguments": other}),
                Err(_) => json!({"arguments": text}),
            })
        }
        Some(_) => Err(ResponsesError::refuse(
            "function_call arguments must be a JSON string",
            Some(param),
            None,
        )),
    }
}

/// `_tool_output` (basalt @ 0db0a4faa `serve/api/responses.py` 152-157): a tool
/// result's output as the template's form. An image or file output is wrapped in
/// a one-element list and becomes a content part; any other object is its JSON
/// text; a string stands; a list is content parts.
///
/// # Errors
///
/// The [`responses_content`] refusals for a list or an unusable output; a
/// document part this port cannot read goes to `pending`.
fn tool_output(
    item: &Map<String, Value>,
    param: &str,
    pending: &mut Option<ResponsesError>,
) -> Result<Vec<ContentPart>, ResponsesError> {
    let output = item.get("output");
    match output {
        Some(Value::Object(out)) => {
            let kind = out.get("type").and_then(Value::as_str);
            let is_media = kind.is_some_and(|kind| IMAGE_PARTS.contains(&kind) || kind == "input_file");
            if is_media {
                // `_content([out], param + ".output")`: the Python wraps the single
                // object in a one-element list, so `_content` sees one content part
                // and not an object of its own (basalt @ 0db0a4faa
                // `serve/api/responses.py` 151-152).
                responses_content(
                    Some(&Value::Array(vec![Value::Object(out.clone())])),
                    &format!("{param}.output"),
                    pending,
                )
            } else {
                // Some clients send a JSON result as an object: its text is the
                // result, written as Python's json.dumps writes it.
                Ok(vec![ContentPart::Text(py_dumps(&Value::Object(out.clone())))])
            }
        }
        Some(Value::String(text)) => Ok(vec![ContentPart::Text(text.clone())]),
        other => responses_content(other, &format!("{param}.output"), pending),
    }
}

// The content shapes (basalt @ 0db0a4faa serve/api/responses.py 56-118).

/// `_content` (basalt @ 0db0a4faa `serve/api/responses.py` 56-118): a message's
/// (or a tool output's) content as the engine's content parts.
///
/// The Responses content is not the chat content: its text parts are named
/// `input_text`/`output_text`/`text`/`summary_text`/`reasoning_text`, a refusal
/// carries its text, and an image, a video or a file part is checked for a URL
/// or bytes this stateless server can read. LC1's `parts_of` cannot stand in
/// for it - it knows only the chat part types and skips the rest silently,
/// where the Python refuses each - so the shapes are translated here: an image,
/// a video and a text document become a [`ContentPart`], and the document part
/// this port cannot read (a PDF, an Office file, a URL) is refused, not dropped:
/// the Python expands a document to its text and page images (basalt @ 0db0a4faa
/// `serve/api/documents.py` 52-70), and a request that names one this port
/// cannot read is told so instead of losing it.
///
/// # Errors
///
/// The Python's own message, param and code for every refusal, except the parts
/// this translation cannot carry, which go to `pending` (see
/// [`record_unfreezable`]).
fn responses_content(
    content: Option<&Value>,
    param: &str,
    pending: &mut Option<ResponsesError>,
) -> Result<Vec<ContentPart>, ResponsesError> {
    let content = match content {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::String(text)) => return Ok(vec![ContentPart::Text(text.clone())]),
        Some(Value::Array(parts)) => parts,
        Some(_) => {
            return Err(ResponsesError::refuse(
                "expected a string or an array of content parts",
                Some(param),
                None,
            ));
        }
    };
    let mut out: Vec<ContentPart> = Vec::with_capacity(content.len());
    for (index, part) in content.iter().enumerate() {
        let part_param = format!("{param}[{index}]");
        let Value::String(text) = part else {
            let Some(part) = part.as_object() else {
                return Err(ResponsesError::refuse(
                    "expected a content part object",
                    Some(&part_param),
                    None,
                ));
            };
            content_part(part, &part_param, &mut out, pending)?;
            continue;
        };
        out.push(ContentPart::Text(text.clone()));
    }
    Ok(out)
}

/// Record the first refusal of a part the engine cannot carry, for
/// [`responses_request`] to raise once the checks the route runs before the engine
/// call have all passed.
///
/// The Python carries a document part through `input_messages`: `_content` hands
/// the parts to `_parts_of`, which expands them (`expand_documents`, basalt @
/// 0db0a4faa `serve/api/documents.py` 52-70, called from `serve/frontend.py`
/// 224-225) into their text and page images, and answers the request. TR2 ports
/// the text half of that read - a text document goes down as a
/// [`ContentPart::Document`] - but this port reads no PDF and fetches no URL, so
/// it refuses those documents instead, before a [`GenRequest`] is built. That
/// refusal must not jump ahead of a refusal of anything the route checks first:
/// recording the first one and raising it at the end keeps that order, and keeps
/// the refusal's message, param and kind exactly as the part refusals have always
/// had. The first part seen is the one named: later ones change nothing, since
/// the request is refused either way.
fn record_unfreezable(pending: &mut Option<ResponsesError>, message: &str, param: &str) {
    if pending.is_none() {
        *pending = Some(ResponsesError::refuse(
            message,
            Some(param),
            Some("unsupported_parameter"),
        ));
    }
}

/// One content part of a Responses message, checked and pushed.
///
/// A part this translation cannot carry is recorded in `pending` rather
/// than refused here, and translation goes on: see [`record_unfreezable`]. Every
/// other refusal is raised at once, as the Python raises it.
fn content_part(
    part: &Map<String, Value>,
    param: &str,
    out: &mut Vec<ContentPart>,
    pending: &mut Option<ResponsesError>,
) -> Result<(), ResponsesError> {
    match part.get("type").and_then(Value::as_str) {
        Some("input_text" | "output_text" | "text" | "summary_text" | "reasoning_text") => match part.get("text") {
            None | Some(Value::Null) => out.push(ContentPart::Text(String::new())),
            Some(Value::String(text)) => out.push(ContentPart::Text(text.clone())),
            Some(_) => {
                return Err(ResponsesError::refuse(
                    "text must be a string",
                    Some(&format!("{param}.text")),
                    None,
                ));
            }
        },
        Some("refusal") => match part.get("refusal") {
            None | Some(Value::Null) => out.push(ContentPart::Text(String::new())),
            Some(Value::String(text)) => out.push(ContentPart::Text(text.clone())),
            Some(_) => {
                return Err(ResponsesError::refuse(
                    "refusal must be a string",
                    Some(&format!("{param}.refusal")),
                    None,
                ));
            }
        },
        Some("input_file") => {
            let has_bytes = truthy(part.get("file_data").unwrap_or(&Value::Null))
                || truthy(part.get("file_url").unwrap_or(&Value::Null));
            if !has_bytes {
                let field = if truthy(part.get("file_id").unwrap_or(&Value::Null)) {
                    "file_id"
                } else {
                    "file_data"
                };
                return Err(ResponsesError::refuse(
                    "only files given as file_data (a data: URL with the file's bytes) or file_url are read; this \
                     server keeps no files",
                    Some(&format!("{param}.{field}")),
                    Some("unsupported_parameter"),
                ));
            }
            // A file with its bytes: the Python expands it to the document text and
            // the page images (`expand_documents`, basalt @ 0db0a4faa
            // `serve/api/documents.py` 52-70, called from `serve/frontend.py`
            // 224-225) and answers the request. TR2 ports the text half of that
            // read: a `file_data` whose bytes are a text document becomes a
            // [`ContentPart::Document`], which the render frames into the
            // `<document>` text. A PDF, an Office file, a part named by URL and
            // bytes this port cannot decode are still refused rather than dropped:
            // a part silently gone would answer a question that was asked of the
            // document.
            match text_document(part) {
                Some(document) => out.push(document),
                None => record_unfreezable(pending, "input_file content parts are not supported yet", param),
            }
        }
        Some(kind) if IMAGE_PARTS.contains(&kind) => {
            let image = part.get("image_url");
            let url = image_url_of(image);
            if url.is_empty() {
                return Err(ResponsesError::refuse(
                    "only images given as image_url (a data: or http(s) URL) are supported; this server keeps no \
                     files",
                    Some(param),
                    Some("unsupported_parameter"),
                ));
            }
            out.push(ContentPart::Image { url });
        }
        Some(kind) if VIDEO_PARTS.contains(&kind) => {
            let url = part.get("video_url").and_then(Value::as_str).unwrap_or("");
            if url.is_empty() {
                return Err(ResponsesError::refuse(
                    "only videos given as video_url (a data: or http(s) URL) are supported; this server keeps no \
                     files",
                    Some(param),
                    Some("unsupported_parameter"),
                ));
            }
            // A video: `_content` (basalt @ 0db0a4faa `serve/api/responses.py`
            // 98-103) rebuilds the part as `{"fps"?, "max_frames"? (only a key the
            // request carries), "type": "input_video", "video_url": <the string>}`
            // and hands it to `_parts_of`, whose `_video_item` (basalt @ 0db0a4faa
            // `serve/frontend.py` 216-241) reads the source and the sampling off that
            // one part - so the only holder is the part itself, and a `fps`/`max_frames`
            // is kept iff the request carried the key with a non-null value.
            out.push(ContentPart::Video {
                url: url.to_string(),
                fps: video_option(&[part], "fps"),
                max_frames: video_option(&[part], "max_frames"),
            });
        }
        other => {
            let kind = part.get("type").unwrap_or(&Value::Null);
            let _ = other;
            return Err(ResponsesError::refuse(
                format!(
                    "content parts of type {} are not supported (text, images, videos and files are)",
                    py_repr(kind)
                ),
                Some(&format!("{param}.type")),
                Some("unsupported_parameter"),
            ));
        }
    }
    Ok(())
}

// The text document read (TR2, basalt @ 0db0a4faa serve/api/documents.py).

/// `MAX_DOCUMENT_BYTES` (documents.py 27): one document's bytes after base64,
/// 64 MiB.
const MAX_DOCUMENT_BYTES: usize = 64 << 20;

/// `_TEXT_TYPES` (documents.py 42-43): the media types `_read` reads as text
/// beside the `text/` prefix.
const TEXT_MEDIA_TYPES: [&str; 7] = [
    "application/json",
    "application/xml",
    "application/x-yaml",
    "application/yaml",
    "application/csv",
    "application/javascript",
    "application/x-sh",
];

/// `_OFFICE_TYPES` (documents.py 36-39): the Office media types `_read` reads
/// as Office files, which this port does not read - a part named by one is
/// refused, not expanded.
const OFFICE_MEDIA_TYPES: [&str; 3] = [
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
];

/// The part as a [`ContentPart::Document`] when its `file_data` carries a text
/// document this port reads (TR2): basalt @ 0db0a4faa `serve/api/documents.py`
/// `_document_items` 111-128 and `_read` 209-245 - the `file_data` as
/// [`data_url_bytes`] reads it, a media type [`media_is_text`] reads as text,
/// the bytes decoded UTF-8 with a leading BOM dropped (`utf-8-sig`, 242) and
/// [`clean_document_text`] (`_clean` 514-517). `None` for everything the
/// Python reads another way or cannot: a PDF, an Office file, a media type not
/// read, `pages` named (232-233, PDF documents only), bytes that are not
/// valid base64, percent escapes or UTF-8 text. The caller refuses those with
/// the document refusal, as it always has.
fn text_document(part: &Map<String, Value>) -> Option<ContentPart> {
    let data = part.get("file_data")?.as_str()?;
    // `_read` 232-233: `pages` is named in PDF documents only, and this port
    // reads no PDF, so a part naming pages is never a text document here.
    if part.get("pages").is_some_and(|value| !value.is_null()) {
        return None;
    }
    let (media, bytes) = data_url_bytes(data)?;
    // `_read` 213: the media type before the first `;`, stripped and lowered.
    let media = media.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
    if !media_is_text(&media, &bytes) {
        return None;
    }
    // `_read` 242-245: `utf-8-sig` - the bytes decoded, a leading BOM dropped.
    let text = std::str::from_utf8(&bytes).ok()?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    Some(ContentPart::Document {
        name: document_name(part),
        text: clean_document_text(text),
    })
}

/// `_given(spec.get("filename")) or "document"` (documents.py 118): the
/// `filename` when it is a non-empty string, else `"document"`.
fn document_name(part: &Map<String, Value>) -> String {
    part.get("filename")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .unwrap_or("document")
        .to_string()
}

/// `_data_url` (documents.py 179-194) with `_b64` (197-207): the `file_data`
/// as (media type, bytes) - a data: URL, or bare base64 as some clients send
/// it. The size guards are the Python's: the base64 text at most
/// `MAX_DOCUMENT_BYTES * 4 // 3 + 4` characters and the decoded bytes at most
/// `MAX_DOCUMENT_BYTES`, so a payload over the limit is refused before it is
/// decoded. `None` for a `file_data` that is not valid base64, not valid
/// percent escapes, or over the limit.
fn data_url_bytes(data: &str) -> Option<(&str, Vec<u8>)> {
    // `re.match(r"data:([^;,]*)(;[^,]*)?,", value, re.IGNORECASE)`: the prefix,
    // then the media type up to a `;` or a `,`, then - when a `;` follows - the
    // parameters up to the first `,`, which ends the match. No match at all is
    // the bare base64 of the whole string.
    let bytes = data.as_bytes();
    if bytes.len() < 5 || !bytes[..5].eq_ignore_ascii_case(b"data:") {
        return bare_base64(data);
    }
    let rest = &data[5..];
    let media_end = rest.find([';', ',']).unwrap_or(rest.len());
    let media = &rest[..media_end];
    let rest = &rest[media_end..];
    // The match needs the comma: with parameters after a `;`, the first comma
    // ends them; without parameters, the comma comes right after the media
    // type. A string with no comma is no match, and the bare base64 of it -
    // which always fails, for the `data:` prefix carries a `:` the base64
    // alphabet does not have.
    let (params, body) = match (rest.starts_with(';'), rest.find(',')) {
        (true, Some(comma)) => (&rest[1..comma], &rest[comma + 1..]),
        (false, Some(comma)) => ("", &rest[comma + 1..]),
        _ => return bare_base64(data),
    };
    let params: Vec<String> = params
        .split(';')
        .map(|param| param.trim().to_ascii_lowercase())
        .filter(|param| !param.is_empty())
        .collect();
    if params.iter().any(|param| param == "base64") {
        let bytes = base64_bytes(body)?;
        return Some((media, bytes));
    }
    // `unquote_to_bytes` (urllib.parse): the `%XX` escapes become their bytes,
    // every other byte stands, and the result is capped like the base64 one.
    let bytes = unquote_to_bytes(body);
    if bytes.len() > MAX_DOCUMENT_BYTES {
        return None;
    }
    Some((media, bytes))
}

/// The bare base64 of a `file_data` that is no data: URL (`_data_url`
/// 185-186): the media type is the empty one, and the bytes are [`base64_bytes`]'s.
fn bare_base64(data: &str) -> Option<(&str, Vec<u8>)> {
    let bytes = base64_bytes(data)?;
    Some(("", bytes))
}

/// `_b64` (documents.py 197-207): the strict base64 of a `file_data`'s payload,
/// its character count under `MAX_DOCUMENT_BYTES * 4 // 3 + 4` first.
fn base64_bytes(value: &str) -> Option<Vec<u8>> {
    if value.chars().count() > MAX_DOCUMENT_BYTES * 4 / 3 + 4 {
        return None;
    }
    STANDARD.decode(value).ok()
}

/// `unquote_to_bytes` (urllib.parse) for a data: URL's body: `%XX` with two hex
/// digits becomes that byte, an escape that is not two hex digits stands as
/// written, and every other byte stands.
fn unquote_to_bytes(body: &str) -> Vec<u8> {
    let bytes = body.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' && index + 2 < bytes.len() {
            if let (Some(high), Some(low)) = (hex_digit(bytes[index + 1]), hex_digit(bytes[index + 2])) {
                out.push(high * 16 + low);
                index += 3;
                continue;
            }
        }
        out.push(bytes[index]);
        index += 1;
    }
    out
}

/// One hex digit's value, or None for a byte that is not one.
fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Whether `_read` (documents.py 209-245) reads the media type as text: not a
/// PDF (214-217, the `%PDF-` magic of the first 1024 bytes stripped of leading
/// whitespace), not an Office type (234-239), and a `text/` type, a
/// [`TEXT_MEDIA_TYPES`] one, or the empty and octet-stream media a PDF is not
/// (240). The Office zip detection (234, `_office_kind`) is not ported: an
/// Office file's bytes are not UTF-8 text, so the caller's decode refuses them.
fn media_is_text(media: &str, bytes: &[u8]) -> bool {
    if media == "application/pdf" {
        return false;
    }
    let head: Vec<u8> = bytes.iter().take(1024).copied().collect();
    let pdf = lstrip_ascii(&head).starts_with(b"%PDF-");
    if pdf && (media.is_empty() || media == "application/octet-stream") {
        return false;
    }
    if OFFICE_MEDIA_TYPES.contains(&media) {
        return false;
    }
    media.starts_with("text/")
        || TEXT_MEDIA_TYPES.contains(&media)
        || (media.is_empty() || media == "application/octet-stream") && !pdf
}

/// Python's `bytes.lstrip()` (documents.py 211): the leading ASCII whitespace
/// out.
fn lstrip_ascii(bytes: &[u8]) -> &[u8] {
    let mut start = 0;
    while start < bytes.len() && matches!(bytes[start], b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
        start += 1;
    }
    &bytes[start..]
}

/// `_clean` (documents.py 514-517): the CRLF and CR forms become LF, NUL is
/// dropped, every line loses its trailing whitespace, runs of three or more
/// newlines become two, and the whole is stripped.
fn clean_document_text(text: &str) -> String {
    let text = text.replace("\r\n", "\n").replace('\r', "\n").replace('\0', "");
    // Every line loses its trailing whitespace, and the lines go back together
    // with the newlines between them (`"\n".join(line.rstrip() ...)`).
    let joined: Vec<&str> = text
        .split('\n')
        .map(|line| line.trim_end_matches(is_python_space))
        .collect();
    let joined = joined.join("\n");
    // `re.sub(r"\n{3,}", "\n\n", text)`: a run of three or more newlines
    // becomes two; a shorter run stands.
    let mut collapsed = String::with_capacity(joined.len());
    let mut run = 0;
    for ch in joined.chars() {
        if ch == '\n' {
            run += 1;
            continue;
        }
        for _ in 0..run.min(2) {
            collapsed.push('\n');
        }
        run = 0;
        collapsed.push(ch);
    }
    for _ in 0..run.min(2) {
        collapsed.push('\n');
    }
    // `.strip()`
    collapsed.trim_matches(is_python_space).to_string()
}

/// Python's whitespace for `str.rstrip`/`str.strip` (documents.py 516-517):
/// the Unicode whitespace plus the four information separators `\x1c`-`\x1f`,
/// which Python counts as whitespace and Rust's `char::is_whitespace` does not.
fn is_python_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

/// An image part's source as a URL (`_image_source`,
/// basalt @ 0db0a4faa `serve/frontend.py` 169-186): the `image_url` as a
/// string, or as an object with a `url`.
fn image_url_of(image: Option<&Value>) -> String {
    match image {
        Some(Value::String(url)) => url.clone(),
        Some(Value::Object(url)) => url.get("url").and_then(Value::as_str).unwrap_or("").to_string(),
        _ => String::new(),
    }
}

// The reasoning item (basalt @ 0db0a4faa serve/api/responses.py 101-119).

/// `_reasoning_text` (basalt @ 0db0a4faa `serve/api/responses.py` 101-119): the
/// thinking of a reasoning item - its `reasoning_text`/`text` content joined as
/// the Python joins it, else our own `basalt.r1:` encrypted replay decoded.
///
/// The text drives the turn grouping and rides the assistant turn it belongs to
/// as `reasoning_content` (TR1); a foreign `encrypted_content` is ignored, and a
/// damaged replay of our own is refused.
///
/// # Errors
///
/// `reasoning content must be an array`, `reasoning text must be a string` and
/// `this reasoning item's encrypted_content is damaged`.
fn reasoning_text(item: &Map<String, Value>, param: &str) -> Result<String, ResponsesError> {
    let content = item.get("content");
    if let Some(content) = content.filter(|v| !v.is_null()) {
        if !content.is_array() {
            return Err(ResponsesError::refuse(
                "reasoning content must be an array",
                Some(&format!("{param}.content")),
                None,
            ));
        }
    }
    let mut texts: Vec<String> = Vec::new();
    if let Some(Value::Array(parts)) = content {
        for (index, part) in parts.iter().enumerate() {
            let Some(part) = part.as_object() else { continue };
            if !matches!(
                part.get("type").and_then(Value::as_str),
                Some("reasoning_text" | "text")
            ) {
                continue;
            }
            match part.get("text") {
                None | Some(Value::Null) => texts.push(String::new()),
                Some(Value::String(text)) => texts.push(text.clone()),
                Some(_) => {
                    return Err(ResponsesError::refuse(
                        "reasoning text must be a string",
                        Some(&format!("{param}.content[{index}].text")),
                        None,
                    ));
                }
            }
        }
    }
    if !texts.is_empty() {
        return Ok(texts.concat());
    }
    if let Some(Value::String(encrypted)) = item.get("encrypted_content") {
        if let Some(payload) = encrypted.strip_prefix(ENCRYPTED_PREFIX) {
            return match decode_reasoning(payload) {
                Some(text) => Ok(text),
                None => Err(ResponsesError::refuse(
                    "this reasoning item's encrypted_content is damaged",
                    Some(&format!("{param}.encrypted_content")),
                    Some("invalid_encrypted_content"),
                )),
            };
        }
    }
    Ok(String::new())
}

/// Our own replay's payload: base64 (padding required, no whitespace, as
/// Python's `b64decode(..., validate=True)`) of a JSON object with a `text`.
fn decode_reasoning(payload: &str) -> Option<String> {
    let bytes = STANDARD.decode(payload).ok()?;
    let text = std::str::from_utf8(&bytes).ok()?;
    let value: Value = serde_json::from_str(text).ok()?;
    value.get("text")?.as_str().map(String::from)
}

// The conversation's tail (basalt @ 0db0a4faa serve/api/responses.py 259-275,
// serve/frontend.py 557-560).

/// `_order_tool_results` (basalt @ 0db0a4faa `serve/api/responses.py` 259-275):
/// a run of tool results is reordered to the preceding assistant turn's call
/// order, by call id; a result whose id the calls do not carry goes last, in the
/// order it arrived (Python's stable sort).
///
/// The Python drops the private `_call_id` afterwards; [`ChatMessage`] carries
/// the id as `tool_call_id`, so it stays.
fn order_tool_results(messages: &mut [ChatMessage]) {
    let mut index = 0;
    while index < messages.len() {
        if messages[index].role != Role::Tool {
            index += 1;
            continue;
        }
        let mut end = index;
        while end < messages.len() && messages[end].role == Role::Tool {
            end += 1;
        }
        // The call ids of the preceding assistant turn, in its call order.
        let order: Vec<String> = match index.checked_sub(1).map(|previous| &messages[previous]) {
            Some(previous) if previous.role == Role::Assistant => {
                previous.tool_calls.iter().map(|call| call.id.clone()).collect()
            }
            _ => Vec::new(),
        };
        let last = order.len();
        let rank: std::collections::BTreeMap<&str, usize> = order
            .iter()
            .enumerate()
            .filter(|(_, id)| !id.is_empty())
            .map(|(position, id)| (id.as_str(), position))
            .collect();
        messages[index..end].sort_by_key(|message| {
            message
                .tool_call_id
                .as_deref()
                .and_then(|id| rank.get(id).copied())
                .unwrap_or(last)
        });
        index = end;
    }
}

/// The leading system/developer messages merge into one, joined by "\n\n"
/// (basalt @ 0db0a4faa `serve/api/responses.py` 250-254). Only a message whose
/// content is text joins the run; one carrying an image does not, as the Python's
/// `isinstance(content, str)` stops there.
fn merge_leading_system(messages: &mut Vec<ChatMessage>) {
    let mut lead = 0;
    while lead < messages.len() && messages[lead].role == Role::System && is_text_content(&messages[lead].content) {
        lead += 1;
    }
    if lead <= 1 {
        return;
    }
    let joined: Vec<String> = messages[..lead].iter().map(messages_text).collect();
    let merged = assistant_message(Role::System, vec![ContentPart::Text(joined.join("\n\n"))]);
    messages.drain(..lead);
    messages.insert(0, merged);
}

/// `_late_system_to_user` (basalt @ 0db0a4faa `serve/frontend.py` 557-560): the
/// template allows a system turn only first, so a system message after the first
/// becomes a user turn in place.
fn late_system_to_user(messages: &mut [ChatMessage]) {
    for (index, message) in messages.iter_mut().enumerate() {
        if message.role == Role::System && index > 0 {
            message.role = Role::User;
        }
    }
}

/// Whether a message's content is text only (no image, no video), the Python's
/// `isinstance(content, str)` for what `_parts_of` returns.
fn is_text_content(content: &[ContentPart]) -> bool {
    // Video like image: `_parts_of` returns a list for a video part too, so a
    // message carrying one is no `str` either.
    !content
        .iter()
        .any(|part| matches!(part, ContentPart::Image { .. } | ContentPart::Video { .. }))
}

/// A message's text: its text parts joined, as `_text_of` joins them. A
/// document part joins as the [`expand_documents`] frame it becomes - the
/// Python's `_parts_of` expands a document before the merge reads the content
/// (`serve/api/responses.py` 250-254 over `serve/frontend.py` 223-224).
fn messages_text(message: &ChatMessage) -> String {
    expand_documents(&message.content)
        .iter()
        .map(|part| match part {
            ContentPart::Text(text) => text.as_str(),
            // Video like image: `_text_of` keeps only the text parts, so a
            // video part joins the run as no text. A document is one of the
            // text parts by the time the expansion has run.
            ContentPart::Image { .. } | ContentPart::Video { .. } | ContentPart::Document { .. } => "",
        })
        .collect()
}

/// A JSON value as Python's `json.dumps(value, ensure_ascii=False)` writes it:
/// the keys in the order they were sent, one space after every `:` and `,`.
/// [`crate::errors::py_dumps_sorted`] sorts the keys, which is not this; the
/// tool result the route renders keeps the client's order.
fn py_dumps(value: &Value) -> String {
    match value {
        Value::Object(fields) => {
            let parts: Vec<String> = fields
                .iter()
                .map(|(key, value)| format!("{}: {}", py_string(key), py_dumps(value)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(py_dumps).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::String(text) => py_string(text),
        Value::Null | Value::Bool(_) | Value::Number(_) => value.to_string(),
    }
}

// request_tools (basalt @ 0db0a4faa serve/api/responses.py 277-343).

/// What [`request_tools`] hands back: the template tools (None when there are
/// none or the choice is `"none"`), the flat-name to client-tool map in request
/// order, and the hosted tool types left out.
type OfferedTools = (Option<Vec<ToolSpec>>, Vec<(String, ToolName)>, Vec<String>);

/// The request's `tools` as the template tools, the flat-name to client-tool
/// map, and the hosted tool types left out.
///
/// A function tool keeps its parameters schema - an empty one, or none at all,
/// takes the default `{"type": "object", "properties": {}}` rather than staying
/// `{}`; a custom tool takes the `input`
/// string schema and, when it declares a grammar, the grammar sentence in its
/// description; a namespace's members are flattened to `ns.name` under the
/// namespace's description; any other string type is a hosted tool the model
/// cannot run, so it is skipped and listed. A `"none"` choice offers no tools,
/// but the names are still mapped.
///
/// `stable_tool_order` (basalt @ 0db0a4faa `serve/frontend.py` 583-615) keeps the
/// tool order a client has used before for the prompt prefix; that memory is
/// cross-request state, and this translation is a pure function, so the tools
/// keep the order the client sent - what `stable_tool_order` answers for a
/// first-seen tool set, and what LC1's `tools_of` does for the same reason.
///
/// # Errors
///
/// The Python's own message, param and code for every refusal.
fn request_tools(fields: &Map<String, Value>) -> Result<OfferedTools, ResponsesError> {
    let mut tools: Vec<ToolSpec> = Vec::new();
    let mut names: Vec<(String, ToolName)> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    let given: Vec<Value> = match fields.get("tools") {
        None => Vec::new(),
        Some(value) if !truthy(value) => Vec::new(),
        Some(Value::Array(items)) => items.clone(),
        Some(_) => return Err(ResponsesError::refuse("tools must be an array", Some("tools"), None)),
    };
    for (index, tool) in given.iter().enumerate() {
        let param = format!("tools[{index}]");
        let Some(tool) = tool.as_object() else {
            return Err(ResponsesError::refuse("expected a tool object", Some(&param), None));
        };
        match tool.get("type").and_then(Value::as_str) {
            Some("function" | "custom") => {
                add_tool(tool, &param, None, "", &mut tools, &mut names)?;
            }
            Some("namespace") => {
                let namespace = tool.get("name").and_then(Value::as_str).filter(|name| !name.is_empty());
                let Some(namespace) = namespace else {
                    return Err(ResponsesError::refuse(
                        "a namespace needs a name",
                        Some(&format!("{param}.name")),
                        None,
                    ));
                };
                let description = tool.get("description");
                if let Some(description) = description.filter(|v| !v.is_null()) {
                    if !description.is_string() {
                        return Err(ResponsesError::refuse(
                            "namespace description must be a string",
                            Some(&format!("{param}.description")),
                            None,
                        ));
                    }
                }
                let members = tool.get("tools");
                if let Some(members) = members.filter(|v| !v.is_null()) {
                    if !members.is_array() {
                        return Err(ResponsesError::refuse(
                            "namespace tools must be an array",
                            Some(&format!("{param}.tools")),
                            None,
                        ));
                    }
                }
                let namespace_description = description.and_then(Value::as_str).unwrap_or("");
                let members = members.and_then(Value::as_array).cloned().unwrap_or_default();
                for (member_index, member) in members.iter().enumerate() {
                    let member_param = format!("{param}.tools[{member_index}]");
                    let Some(member) = member.as_object() else {
                        return Err(ResponsesError::refuse(
                            "a namespace holds function tools",
                            Some(&member_param),
                            None,
                        ));
                    };
                    // `member.get("type", "function")` (basalt @ 0db0a4faa
                    // `serve/api/responses.py` 333-334): the default stands only when
                    // the key is absent, so a member whose `type` is an explicit null or
                    // a non-string is refused with the Python's own message, its param
                    // and no code.
                    let kind = match member.get("type") {
                        None => Some("function"),
                        Some(value) => value.as_str(),
                    };
                    if !matches!(kind, Some("function" | "custom")) {
                        return Err(ResponsesError::refuse(
                            "a namespace holds function tools",
                            Some(&member_param),
                            None,
                        ));
                    }
                    // `{"type": "function", **member}`: the member's own type wins.
                    let mut merged = Map::new();
                    merged.insert("type".to_string(), json!("function"));
                    for (key, value) in member {
                        merged.insert(key.clone(), value.clone());
                    }
                    add_tool(
                        &merged,
                        &member_param,
                        Some(namespace),
                        namespace_description,
                        &mut tools,
                        &mut names,
                    )?;
                }
            }
            // Any other string type is a hosted tool the model cannot run
            // (basalt @ 0db0a4faa serve/api/responses.py 335-336: `kind in
            // HOSTED_TOOLS or isinstance(kind, str)`), so it is skipped and
            // listed; a type that is absent or not a string is refused.
            Some(kind) => skipped.push(kind.to_string()),
            None => {
                return Err(ResponsesError::refuse(
                    "a tool needs a type",
                    Some(&format!("{param}.type")),
                    None,
                ));
            }
        }
    }
    if fields.get("tool_choice").and_then(Value::as_str) == Some("none") {
        return Ok((None, names, skipped));
    }
    Ok((if tools.is_empty() { None } else { Some(tools) }, names, skipped))
}

/// `request_tools`' `add` (basalt @ 0db0a4faa `serve/api/responses.py`
/// 284-311): one tool as a [`ToolSpec`] and its entry in the name map.
///
/// # Errors
///
/// `a tool needs a name`, `tool description must be a string`,
/// `tool "{name}": "parameters" must be an object (its JSON schema)` and
/// `custom tool grammar definition and syntax must be strings`.
fn add_tool(
    tool: &Map<String, Value>,
    param: &str,
    namespace: Option<&str>,
    namespace_description: &str,
    tools: &mut Vec<ToolSpec>,
    names: &mut Vec<(String, ToolName)>,
) -> Result<(), ResponsesError> {
    let kind = tool.get("type").and_then(Value::as_str).unwrap_or("");
    let name = tool.get("name").and_then(Value::as_str).filter(|name| !name.is_empty());
    let Some(name) = name else {
        return Err(ResponsesError::refuse(
            "a tool needs a name",
            Some(&format!("{param}.name")),
            None,
        ));
    };
    let namespace = namespace.filter(|ns| !ns.is_empty());
    let flat = match namespace {
        Some(namespace) => format!("{namespace}.{name}"),
        None => name.to_string(),
    };
    let mut description = match tool.get("description").filter(|v| !v.is_null()) {
        None => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(_) => {
            return Err(ResponsesError::refuse(
                "tool description must be a string",
                Some(&format!("{param}.description")),
                None,
            ));
        }
    };
    if !namespace_description.is_empty() {
        description = if description.is_empty() {
            namespace_description.to_string()
        } else {
            format!("{namespace_description}\n\n{description}")
        };
    }
    let parameters = if kind == "function" {
        match tool.get("parameters").filter(|v| !v.is_null()) {
            Some(Value::Object(schema)) if !schema.is_empty() => Value::Object(schema.clone()),
            // `params = params or {"type": "object", "properties": {}}` (basalt @
            // 0db0a4faa `serve/api/responses.py` 301): an empty schema is the falsy
            // one, so it takes the default and does not stay `{}` - as does a schema
            // left out or null.
            None | Some(Value::Object(_)) => json!({"type": "object", "properties": {}}),
            Some(_) => {
                return Err(ResponsesError::refuse(
                    format!("tool \"{name}\": \"parameters\" must be an object (its JSON schema)"),
                    Some(&format!("{param}.parameters")),
                    None,
                ));
            }
        }
    } else {
        // A custom tool: free-form text, maybe in a grammar the model reads.
        if let Some(format) = tool.get("format").filter(|v| truthy(v)).and_then(Value::as_object) {
            let defined = truthy(format.get("definition").unwrap_or(&Value::Null));
            if format.get("type").and_then(Value::as_str) == Some("grammar") && defined {
                let syntax = format.get("syntax").filter(|v| !v.is_null());
                let syntax_ok = match syntax {
                    None | Some(Value::String(_)) => true,
                    Some(_) => false,
                };
                let definition = format.get("definition").and_then(Value::as_str);
                if definition.is_none() || !syntax_ok {
                    return Err(ResponsesError::refuse(
                        "custom tool grammar definition and syntax must be strings",
                        Some(&format!("{param}.format")),
                        None,
                    ));
                }
                let syntax = syntax.and_then(Value::as_str).unwrap_or("");
                // A String's write! is infallible; the sentence joins the description.
                let _ = write!(
                    description,
                    "\n\nThe input must follow this {syntax} grammar:\n{}",
                    definition.unwrap_or("")
                );
            }
        }
        json!({
            "type": "object",
            "properties": {"input": {"type": "string", "description": "the raw input"}},
            "required": ["input"],
        })
    };
    tools.push(ToolSpec {
        name: flat.clone(),
        description: Some(description),
        parameters_json: parameters.to_string(),
    });
    names.push((
        flat,
        ToolName {
            namespace: namespace.map(String::from),
            name: name.to_string(),
            kind: if kind == "custom" {
                ToolKind::Custom
            } else {
                ToolKind::Function
            },
        },
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // `responses_request`'s reasoning, panicking on a refusal the test does not want.
    fn reasoning(body: Value, defaults: &ChatDefaults) -> ReasoningSpec {
        let Value::Object(fields) = body else {
            panic!("the body must be a JSON object, got: {body}")
        };
        match responses_request(&fields, None, defaults, false) {
            Ok(ask) => ask.gen.reasoning,
            Err(error) => panic!("the body must translate, refused with: {}", error.message),
        }
    }

    #[test]
    fn a_server_default_effort_that_means_off_turns_thinking_off() {
        // basalt @ 0db0a4faa serve/service.py 1401-1403: prepare runs
        // thinking_kwargs before thinking_on (1504/1628), and thinking_kwargs
        // applies the server's default through effort_kwargs - so a default of
        // "none" (one the EFFORT map answers None for, serve/frontend.py
        // 111-112) names enable_thinking false for a request that names no
        // effort, and thinking_on is false.
        let defaults = ChatDefaults {
            reasoning_effort: Some("none".to_string()),
            ..ChatDefaults::default()
        };
        let got = reasoning(json!({"input": "q"}), &defaults);
        assert!(!got.thinking, "a server default effort of none is off");
        assert_eq!(got.effort, None);
    }

    #[test]
    fn a_request_effort_beats_a_server_default_that_means_off() {
        // serve/service.py 1401: the default fills only a request that names no
        // effort, so "high" beats a "none" default.
        let defaults = ChatDefaults {
            reasoning_effort: Some("none".to_string()),
            ..ChatDefaults::default()
        };
        let got = reasoning(json!({"input": "q", "reasoning": {"effort": "high"}}), &defaults);
        assert!(got.thinking);
        assert_eq!(got.effort.as_deref(), Some("high"));
    }
}
