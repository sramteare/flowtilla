//! `POST /v1/messages` and `POST /v1/messages/count_tokens`: the Anthropic
//! Messages surface (task LD5), with the `/v1/v1` aliases Python folds back
//! onto the same two handlers (`serve/handler.py` 99-113 `request_path` /
//! `V1_V1_ALIASES`) and the `?beta=true` query that rides the path and changes
//! nothing.
//!
//! The route is the Python's `_anthropic` (`serve/handler.py` 1591-1638) and
//! `_count_tokens` (1584-1589) with the engine call replaced by the router's
//! grant: the gates, the body, the model name, the whole translation, then
//! [`super::turn`]'s turn driven with a [`MessagesFormat`] - the frames of
//! [`flowtilla_api::anthropic::events`] for a streamed answer, the body of
//! [`flowtilla_api::anthropic::collect`] for a collected one.
//!
//! Three things the chat route does not do, because the Python does not do
//! them there:
//!
//! * the body's JSON failure answers **Python's own `json`-module text**
//!   (`{"error": {"message": "Expecting property name enclosed in double
//!   quotes: ..."}}`, the 400 of `serve/handler.py` 863-867 over `json.loads`)
//!   - so the parse goes through [`py_json_error`] before `serde_json`;
//! * a request whose messages translate to nothing answers 400
//!   `"No messages provided."` (`chat_template.jinja` 43, reached by
//!   `serve/handler.py` 1607's render on both routes, and by 1588's on the
//!   count route);
//! * a streamed answer's `message_start` carries the prompt's token count the
//!   server knows before the reply (`serve/api/anthropic.py` 22-25), read from
//!   the model's [`crate::model_text::ModelText`] port where it is loaded and
//!   written as 0 where it is not (`docs/followups.md` IR-4); the count route
//!   counts the same way and answers 503 without the port.
//!
//! One refusal no route here can answer yet: a reply that ends **on a stop
//! sequence** needs the engine's `DONE` line to carry the string it hit
//! (`docs/followups.md` IR-1), and until it does the writer answers
//! `end_turn` where Python answers `stop_sequence` (`serve/api/anthropic.py`
//! 96-98).

use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::Response;
use flowtilla_api::affinity::{pool_prefix, session_digest, session_key};
use flowtilla_api::anthropic::collect::collect as collect_frames;
use flowtilla_api::anthropic::events::{self, End as MessageEnd, EventWriter, Frame};
use flowtilla_api::anthropic::request::{count_tokens_request, messages_request, unknown_model_body};
use flowtilla_api::openai::request::{truthy, ChatDefaults};
use flowtilla_engine::generate::{Delta, Prompt};
use flowtilla_router::api::{ModelId, TurnId};
use serde_json::{json, Map, Value};

use super::body::{err_body, json_response};
use super::gates::api_gates;
use super::turn::{
    chat_body_bytes, collect_response, generate, header_pairs, py_str, sse_response, Ask, Format, Meta, KEEPALIVE_S,
};
use super::{await_generation_name, shown_model, Shared};

/// The Python's 60 s body deadline (`serve/handler.py` 96 `HTTP_BODY_S`),
/// restated under this route's own name for its own reading of the body -
/// [`super::turn`] keeps its copy of the figure for the chat route's read.
const PY_BODY_S: Duration = Duration::from_secs(60);

/// `Service.anthropic_think_unasked` (`serve/service.py` 279): the template
/// default a Messages request that asks nothing about thinking gets - on.
const THINK_UNASKED: bool = true;

/// POST /v1/messages, and its `/v1/v1` alias. Python: `serve/handler.py`
/// 1591-1638 `_anthropic`.
pub(crate) async fn messages(State(shared): State<Shared>, req: Request) -> Response {
    let (ask, streamed) = match admit(&shared, req).await {
        Ok(asked) => asked,
        Err(answer) => return answer,
    };
    // The prompt's count for the streamed `message_start`, from the model's
    // text port where it is loaded (IR-4: `docs/followups.md` - None is
    // written as 0 at the start, and the real figure still rides
    // `message_delta`, as it does in Python, `serve/api/anthropic.py` 22-25).
    // Only a stream asks: a collected answer's counts are the engine's.
    let input_tokens = streamed.then(|| prompt_count(&shared, &ask)).flatten();
    let format: Arc<dyn Format> = Arc::new(MessagesFormat { input_tokens });
    if streamed {
        // A streamed answer commits its SSE headers after one queue beat at
        // the latest, and refusals that come after ride the stream as an
        // `event: error` frame (`serve/handler.py` 418-429 `_stream_error`).
        sse_response(shared, ask, format).await
    } else {
        match generate(&shared, ask, &*format).await {
            Ok((answer, guard)) => collect_response(answer, guard, &*format).await,
            Err(answer) => answer,
        }
    }
}

/// POST `/v1/messages/count_tokens`, and its `/v1/v1` alias. Python:
/// `serve/handler.py` 1584-1589 `_count_tokens`: the messages, the tools and
/// the thinking words render to the prompt, and the model's tokenizer counts
/// it - the model never runs.
pub(crate) async fn count_tokens(State(shared): State<Shared>, req: Request) -> Response {
    let path = req.uri().path().to_string();
    let (parts, body) = req.into_parts();
    if let Err(answer) = api_gates(&shared, &path, &parts.headers) {
        return answer;
    }
    let req = Request::from_parts(parts, body);
    let fields = match python_json_body(req, shared.cfg.max_payload).await {
        Ok(fields) => fields,
        Err(answer) => return answer,
    };
    // The model resolves before the route reads its body field, as it does on
    // every generation route (`serve/handler.py` 799-812), and the name's 404
    // is the Messages routes' `{"type": "error", ...}` shape.
    let model = match resolve_model(&shared, &fields).await {
        Ok(model) => model,
        Err(answer) => return answer,
    };
    // `_count_tokens` checks the messages, the tool choice and the stop
    // strings, and nothing else (serve/handler.py 1585-1587): no cap, no
    // format, no grammar, no sampling.
    let (messages, tools, reasoning) = match count_tokens_request(&fields, &ChatDefaults::default(), THINK_UNASKED) {
        Ok(counted) => counted,
        Err(message) => return bad_request(&message),
    };
    // The template renders nothing for no messages, and raises (its 400,
    // `chat_template.jinja` 43 via the render of 1588) - the same refusal the
    // generation route answers, before the count is ever taken.
    if messages.is_empty() {
        return bad_request("No messages provided.");
    }
    let Some(port) = shared.cfg.model_text.get(&model).cloned() else {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &err_body("server_error", "the model's tokenizer is not loaded here"),
        );
    };
    let prompt = match port.render(&messages, &tools, &reasoning) {
        Ok(prompt) => prompt,
        // The template's own refusal, the 400 its raise reaches as a
        // `ValueError` (`serve/handler.py` 863-867).
        Err(refusal) => return bad_request(&refusal),
    };
    let input_tokens = port.tokenize(&prompt, true).len();
    json_response(StatusCode::OK, &format!("{{\"input_tokens\": {input_tokens}}}"))
}

/// Everything before the engine is asked: the gates, the body, the model name,
/// the session key and the whole translation. `Err` is the answer to send
/// instead; the `Ok` is what the turn machinery joins and generates with, and
/// whether the reply is streamed.
async fn admit(shared: &Shared, req: Request) -> Result<(Ask, bool), Response> {
    let path = req.uri().path().to_string();
    let (parts, body) = req.into_parts();
    api_gates(shared, &path, &parts.headers)?;
    let headers = header_pairs(&parts.headers);
    let req = Request::from_parts(parts, body);
    let fields = python_json_body(req, shared.cfg.max_payload).await?;
    // Python reads `stream` as truthiness (`serve/handler.py` 660, the same
    // `bool(req.get("stream"))` the chat route answers): `1`, `"true"`, even
    // `"false"` ask for SSE.
    let streamed = fields.get("stream").is_some_and(truthy);
    let model = resolve_model(shared, &fields).await?;
    // The pool prefix the join is weighed with, off the raw `messages` as
    // they arrived (`serve/handler.py` 343-346), and the session key - the
    // same two readings [`super::turn`]'s chat route takes.
    let prefix = pool_prefix(fields.get("messages").and_then(Value::as_array).map(Vec::as_slice), "");
    let session_key = session_key(
        &headers,
        &shared.cfg.session_headers,
        Some(&Value::Object(fields.clone())),
    );
    let session = session_key.as_ref().map(|key| session_digest(key));
    // The whole translation, every Python check in its order
    // (`serve/handler.py` 1592-1606); a refusal is the 400
    // `invalid_request_error` the route answers with before anything joins
    // or streams (`serve/handler.py` 845-848, 863-867).
    let gen_request = match messages_request(
        &fields,
        session_key,
        &ChatDefaults::default(),
        shared.cfg.gbnf_grammar,
        THINK_UNASKED,
    ) {
        Ok(request) => request,
        Err(message) => {
            return Err(bad_request(&message));
        }
    };
    // The translation may leave no message at all - none given, or given and
    // every one dropped for holding nothing the template words - and the
    // render then raises (`chat_template.jinja` 43, `serve/frontend.py`
    // 797-820, reached by `serve/handler.py` 1607): the 400 goes out whole,
    // after the request's own field checks and before the first join.
    if let Prompt::Messages(items) = &gen_request.input {
        if items.is_empty() {
            return Err(bad_request("No messages provided."));
        }
    }
    Ok((
        Ask {
            model,
            prefix,
            gen_request,
            session,
        },
        streamed,
    ))
}

/// The model name as every Messages-route request resolves it - the
/// single-model fallback for an unknown name (`serve/handler.py` 806-810),
/// the `str()`-worded 404 for a name that is not a string, and `service_for`'s
/// rule for no name at all - refused with the `_unknown_model` of the Messages
/// routes (`serve/handler.py` 1059-1070).
async fn resolve_model(shared: &Shared, fields: &Map<String, Value>) -> Result<ModelId, Response> {
    match fields.get("model") {
        Some(Value::String(name)) => await_generation_name(shared, name)
            .await
            .map_err(|answer| unknown_model_404(name, answer)),
        // A name that is neither a string nor null resolves to nothing, and
        // the fallback is `isinstance(requested, str)` only (`serve/handler.py`
        // 806), so the 404 names it the way Python's `str()` puts it.
        Some(other @ (Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_))) => Err(json_response(
            StatusCode::NOT_FOUND,
            &unknown_model_body(Some(&py_str(other))),
        )),
        // `service_for(None)`: a server with one model has nowhere else to
        // route an unnamed request; a blank or missing name on a bare one is
        // the `model: required` 404 (`serve/handler.py` 1059-1070).
        None | Some(Value::Null) if shared.cfg.models.len() <= 1 => {
            shown_model(shared).ok_or_else(|| json_response(StatusCode::NOT_FOUND, &unknown_model_body(None)))
        }
        None | Some(Value::Null) => Err(json_response(StatusCode::NOT_FOUND, &unknown_model_body(None))),
    }
}

/// What a name that resolves to nothing answers: the plain 404 the resolver
/// carries becomes the Python's `_unknown_model` body of these routes; every
/// other refusal - the start-up 503 of rule R5.1, a refused load's 503 - goes
/// out as it is, as it does for the chat route.
fn unknown_model_404(name: &str, answer: Response) -> Response {
    if answer.status() != StatusCode::NOT_FOUND {
        return answer;
    }
    json_response(StatusCode::NOT_FOUND, &unknown_model_body(Some(name)))
}

/// The prompt the model would run, counted: the text port's render of the
/// request's own messages, tools and thinking words, tokenized with special
/// tokens read as tokens - the count `serve/api/anthropic.py` 22-25 makes
/// before the stream opens. None where the model has no port (IR-4) or the
/// template refuses; a stream with no count writes 0.
fn prompt_count(shared: &Shared, ask: &Ask) -> Option<u32> {
    let port = shared.cfg.model_text.get(&ask.model)?;
    let Prompt::Messages(messages) = &ask.gen_request.input else {
        return None;
    };
    let prompt = port
        .render(messages, &ask.gen_request.tools, &ask.gen_request.reasoning)
        .ok()?;
    u32::try_from(port.tokenize(&prompt, true).len()).ok()
}

/// The body as `serve/handler.py` 631 reads it: `json.loads(self._body() or
/// b"{}")` under the payload cap and the socket deadline, a body that is not
/// an object the `send a JSON object` 400, and a decode failure answered with
/// the `JSONDecodeError`'s text - through [`py_json_error`] first, because
/// `serde_json` words the same failures differently and the Python quotes the
/// interpreter verbatim (`conformance/golden/python/059-messages-errors.json`
/// step 0 pins the text).
///
/// The bytes are read lossily, as [`super::turn`]'s chat body is: Python's
/// `json.loads` on invalid UTF-8 raises its own `ValueError` (the codec's
/// text), which no route here reproduces either way.
async fn python_json_body(req: Request, cap: usize) -> Result<Map<String, Value>, Response> {
    let bytes = chat_body_bytes(req, cap, PY_BODY_S).await?;
    // `json.loads(self._body() or b"{}")`: no bytes at all is the empty object.
    if bytes.is_empty() {
        return Ok(Map::new());
    }
    let text = String::from_utf8_lossy(&bytes).into_owned();
    if let Some(message) = py_json_error(&text) {
        return Err(bad_request(&message));
    }
    let decoded = match serde_json::from_str::<Value>(&text) {
        // The scan accepted what `serde_json` still refuses: Python's `NaN`,
        // `Infinity` and `-Infinity`, and integer literals past `u64` - values
        // the interpreter parses and `serde_json` cannot carry. Python's next
        // word on them is a per-field check of its own that a route without
        // its floats cannot speak, so the answer keeps serde's text on the
        // ValueError arm's shape (the same bodies' OpenAI surface is
        // documented to `docs/followups.md` for LC5).
        Err(e) => return Err(bad_request(&e.to_string())),
        Ok(value) => value,
    };
    match decoded {
        Value::Object(fields) => Ok(fields),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Array(_) => {
            Err(bad_request("send a JSON object"))
        }
    }
}

/// The 400 `invalid_request_error` of `serve/handler.py` 863-867: the
/// `except ValueError` every refusal of the Messages routes rides, the one
/// sentence the 400 holds.
fn bad_request(message: &str) -> Response {
    json_response(StatusCode::BAD_REQUEST, &err_body("invalid_request_error", message))
}

/// The Python's `json`-module refusal, worded as its `JSONDecodeError` words
/// it, where the interpreter's decoder rejects `text`; `None` where it would
/// decode.
///
/// This is a translation of `CPython`'s scanner - the C `_json` module the
/// server's python3 runs by default (`Objects/stringlib/...` `scanstring` and
/// `py_scan`'s `dictfunc`/`listfunc` in `Modules/_json.c`, with
/// `Lib/json/decoder.py` for the framing) - rule for rule: the whitespace set
/// of "space tab newline carriage-return", the `Expecting value` of a token
/// that starts nowhere, the longest valid prefix a number scanner backtracks
/// to, the trailing comma's two messages, the position every message names
/// (`char` counts characters from the text's start, `line` and `column` count
/// from it too), and the literals only Python adds (`NaN`, `Infinity`,
/// `-Infinity`). Every row of it is pinned against the interpreter in the
/// tests below.
fn py_json_error(text: &str) -> Option<String> {
    Scan {
        chars: text.chars().collect(),
    }
    .decode()
    .err()
}

/// The scanner's state: the text as characters, because Python's positions
/// count characters, not bytes.
struct Scan {
    chars: Vec<char>,
}

impl Scan {
    fn at(&self, i: usize) -> Option<char> {
        self.chars.get(i).copied()
    }

    /// The first non-whitespace index at or after `i` - Python's `WHITESPACE`.
    fn ws(&self, mut i: usize) -> usize {
        while matches!(self.at(i), Some(' ' | '\t' | '\n' | '\r')) {
            i += 1;
        }
        i
    }

    /// One decoder error as the `JSONDecodeError` prints it: the message, the
    /// 1-based `line` and `column` of `i`, and `i` itself as the 0-based
    /// `char`.
    fn fail(&self, i: usize, message: &str) -> String {
        let before = &self.chars[..i.min(self.chars.len())];
        let line = before.iter().filter(|c| **c == '\n').count() + 1;
        let column = i - before.iter().rposition(|c| *c == '\n').map_or(0, |p| p + 1) + 1;
        format!("{message}: line {line} column {column} (char {i})")
    }

    /// A `StopIteration` from the value scanner: Python reports it at the
    /// token's start as `Expecting value`.
    fn value_error(i: usize) -> (usize, &'static str) {
        (i, "Expecting value")
    }

    /// The whole document: a value after any whitespace and nothing after it.
    fn decode(&mut self) -> Result<(), String> {
        let mut i = self.ws(0);
        i = self.value(i).map_err(|(pos, message)| self.fail(pos, message))?;
        i = self.ws(i);
        if i < self.chars.len() {
            return Err(self.fail(i, "Extra data"));
        }
        Ok(())
    }

    /// One value, or the error of the scan that found no value here.
    fn value(&mut self, i: usize) -> Result<usize, (usize, &'static str)> {
        match self.at(i) {
            Some('{') => self.object(i + 1),
            Some('[') => self.array(i + 1),
            Some('"') => self.string(i),
            Some('t') => self.literal(i, "true"),
            Some('f') => self.literal(i, "false"),
            Some('n') => self.literal(i, "null"),
            Some('N') => self.literal(i, "NaN"),
            Some('I') => self.literal(i, "Infinity"),
            Some('-') if self.at(i + 1) == Some('I') => self.literal(i, "-Infinity"),
            Some('-') => self.number(i),
            Some(c) if c.is_ascii_digit() => self.number(i),
            _ => Err(Self::value_error(i)),
        }
    }

    fn literal(&self, i: usize, word: &str) -> Result<usize, (usize, &'static str)> {
        // `match_number` and the constants are fixed-text matches: a prefix
        // that stops short is no match, not a backtracked one.
        if word.chars().enumerate().all(|(k, c)| self.at(i + k) == Some(c)) {
            Ok(i + word.len())
        } else {
            Err(Self::value_error(i))
        }
    }

    /// An object body, from just past its `{`: key, colon, value, comma - the
    /// errors of `dictfunc`, trailing comma named at the comma (`CPython`'s
    /// `scanner.c` raises `Illegal trailing comma before end of object` at the
    /// comma, not at the `}`).
    fn object(&mut self, mut i: usize) -> Result<usize, (usize, &'static str)> {
        loop {
            i = self.ws(i);
            match self.at(i) {
                Some('}') => return Ok(i + 1),
                Some('"') => {}
                _ => return Err((i, "Expecting property name enclosed in double quotes")),
            }
            i = self.string(i)?;
            i = self.ws(i);
            if self.at(i) != Some(':') {
                return Err((i, "Expecting ':' delimiter"));
            }
            i = self.value(self.ws(i + 1))?;
            i = self.ws(i);
            match self.at(i) {
                Some('}') => return Ok(i + 1),
                Some(',') => {
                    let comma = i;
                    i = self.ws(i + 1);
                    if self.at(i) == Some('}') {
                        return Err((comma, "Illegal trailing comma before end of object"));
                    }
                }
                _ => return Err((i, "Expecting ',' delimiter")),
            }
        }
    }

    /// An array body, from just past its `[`, the same law with values for
    /// keys (`listfunc`).
    fn array(&mut self, mut i: usize) -> Result<usize, (usize, &'static str)> {
        i = self.ws(i);
        if self.at(i) == Some(']') {
            return Ok(i + 1);
        }
        loop {
            i = self.value(i)?;
            i = self.ws(i);
            match self.at(i) {
                Some(']') => return Ok(i + 1),
                Some(',') => {
                    let comma = i;
                    i = self.ws(i + 1);
                    if self.at(i) == Some(']') {
                        return Err((comma, "Illegal trailing comma before end of array"));
                    }
                }
                _ => return Err((i, "Expecting ',' delimiter")),
            }
        }
    }

    /// A string from its opening quote, `scanstring` with `strict=True`: the
    /// unterminated one named at the opening quote, a control character at
    /// itself, a bad escape at the backslash, a short `\u` at its `u`. A lone
    /// surrogate escape decodes, as it does in Python.
    fn string(&mut self, i: usize) -> Result<usize, (usize, &'static str)> {
        let mut j = i + 1;
        loop {
            match self.at(j) {
                None => return Err((i, "Unterminated string starting at")),
                Some('"') => return Ok(j + 1),
                Some('\\') => match self.at(j + 1) {
                    Some('"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't') => {
                        j += 2;
                    }
                    Some('u') => {
                        if !(0..4).all(|k| self.at(j + 2 + k).is_some_and(|c| c.is_ascii_hexdigit())) {
                            return Err((j + 1, "Invalid \\uXXXX escape"));
                        }
                        j += 6;
                    }
                    None => return Err((i, "Unterminated string starting at")),
                    Some(_) => return Err((j, "Invalid \\escape")),
                },
                Some(c) if (c as u32) < 0x20 => return Err((j, "Invalid control character at")),
                Some(_) => j += 1,
            }
        }
    }

    /// A number as `_match_number` reads it: the longest valid JSON number
    /// from `i`, a half-written exponent or fraction left for the caller's
    /// delimiter to complain about, and a `-` over nothing a value error.
    fn number(&self, i: usize) -> Result<usize, (usize, &'static str)> {
        let mut j = i;
        if self.at(j) == Some('-') {
            j += 1;
        }
        if !self.at(j).is_some_and(|c| c.is_ascii_digit()) {
            return Err(Self::value_error(i));
        }
        if self.at(j) == Some('0') {
            j += 1;
        } else {
            while self.at(j).is_some_and(|c| c.is_ascii_digit()) {
                j += 1;
            }
        }
        if self.at(j) == Some('.') && self.at(j + 1).is_some_and(|c| c.is_ascii_digit()) {
            j += 2;
            while self.at(j).is_some_and(|c| c.is_ascii_digit()) {
                j += 1;
            }
        }
        if matches!(self.at(j), Some('e' | 'E')) {
            let mut k = j + 1;
            if matches!(self.at(k), Some('+' | '-')) {
                k += 1;
            }
            if self.at(k).is_some_and(|c| c.is_ascii_digit()) {
                while self.at(k).is_some_and(|c| c.is_ascii_digit()) {
                    k += 1;
                }
                j = k;
            }
        }
        Ok(j)
    }
}

// The Messages format.

/// The Anthropic shapes a turn is answered with: the six streamed events of a
/// streamed answer (`serve/api/anthropic.py` 13-110) and the `message` body of
/// a collected one (112-173). The turn itself is [`super::turn`]'s; this is
/// only what its bytes look like.
struct MessagesFormat {
    /// The prompt's count for `message_start`, None where the server has no
    /// text port for the model (IR-4) or is not streaming.
    input_tokens: Option<u32>,
}

impl Format for MessagesFormat {
    /// The message's id: `"msg_"` and the turn, as the answer's `chatcmpl-`
    /// id is - Python's is a uuid hex (`serve/api/anthropic.py` 15), and the
    /// conformance patterns match either.
    fn id(&self, turn: TurnId) -> String {
        format!("msg_{:024x}", turn.0)
    }

    /// One writer per answer: the frames belong to the answer alone.
    fn writer(&self, meta: Meta) -> Box<dyn super::turn::AnswerWriter> {
        Box::new(MessagesAnswer {
            writer: EventWriter::new(meta.id, meta.model, self.input_tokens),
            opening: None,
            frames: Vec::new(),
        })
    }

    /// The body of a refusal that lands before the headers: the `ValueError`
    /// arm is the same handler-wide body the chat route answers with
    /// (`serve/handler.py` 863-867), `{"error": ...}` without a top-level
    /// `type` - only the 404s of `_unknown_model` wear the Messages shape.
    fn error_body(&self, _status: StatusCode, kind: &str, message: &str) -> String {
        err_body(kind, message)
    }

    fn route(&self) -> &'static str {
        "messages"
    }
}

/// One Messages answer's writer: the [`EventWriter`] writes the frames, and
/// the answer keeps them - the collected body is the frames folded
/// (`serve/api/anthropic.py` 112-173), so a collect must see every frame it
/// never sent.
struct MessagesAnswer {
    writer: EventWriter,
    /// The `message_start` frame, taken once.
    opening: Option<Vec<Frame>>,
    /// Every frame after `message_start`, in the order they went out.
    frames: Vec<Frame>,
}

impl MessagesAnswer {
    /// The frames as SSE bytes: the `event:` line, the `data:` line and the
    /// blank line - the framing `serve/handler.py` 438 puts on every event.
    fn render(frames: &[Frame]) -> Vec<String> {
        frames
            .iter()
            .map(|frame| format!("event: {}\ndata: {}\n\n", frame.event, frame.data))
            .collect()
    }
}

impl super::turn::AnswerWriter for MessagesAnswer {
    fn opening(&mut self) -> Vec<String> {
        let frames = self.writer.opening();
        self.opening = Some(frames.clone());
        Self::render(&frames)
    }

    fn delta(&mut self, delta: &Delta) -> Vec<String> {
        let frames = self.writer.delta(delta);
        self.frames.extend(frames.iter().cloned());
        Self::render(&frames)
    }

    /// The close of the open block, the `message_delta` with the finish and
    /// the counts, and the `message_stop` that ends the stream - the Messages
    /// API's terminator is a frame, not a `[DONE]`. The stop string the engine
    /// would have hit has no channel yet (IR-1), so `stop_sequence` rides
    /// None.
    fn finish(&mut self, end: &super::turn::End) -> Vec<String> {
        let calls = self.writer.calls();
        let refs: Vec<&str> = calls.iter().map(String::as_str).collect();
        let frames = self.writer.finish(&MessageEnd {
            reason: end.finish_reason,
            usage: end.usage,
            timings: end.timings,
            stop_sequence: None,
            calls: &refs,
        });
        self.frames.extend(frames.iter().cloned());
        Self::render(&frames)
    }

    /// A failure after the headers: the one `event: error` frame and nothing
    /// else (`serve/handler.py` 418-429 `_stream_error`, the `/v1/messages`
    /// arm) - the Messages stream has no terminator left to write.
    fn failed(&mut self, error: &super::turn::Error) -> Vec<String> {
        let frame = events::error_frame(&json!({
            "error": { "type": &error.kind, "message": &error.message }
        }));
        Self::render(std::slice::from_ref(&frame))
    }

    /// The queue's keep-alive comment, verbatim: the same beat and the same
    /// bytes the Python writes while any stream is quiet
    /// (`serve/handler.py` 434-436, `KEEPALIVE_S` of `serve/service.py` 73).
    fn idle(&mut self) -> String {
        super::turn::openai_idle()
    }

    fn idle_every(&self) -> Duration {
        KEEPALIVE_S
    }

    /// The reply whole: every frame the answer produced, `message_start`
    /// first, folded into the `message` body (`serve/api/anthropic.py`
    /// 112-173). A collect never wrote its frames, so this takes the opening
    /// from wherever it first sees the call.
    fn collected(&mut self) -> String {
        let mut all = self.opening.take().unwrap_or_else(|| self.writer.opening());
        all.extend(self.frames.iter().cloned());
        collect_frames(&all)
    }
}

#[cfg(test)]
mod tests {
    // Every expectation below is what the server's interpreter itself wrote:
    // `python3 -c 'import json; json.loads(body)'` over each body, quoting the
    // `JSONDecodeError`'s text (`python3` 3.x with `CPython`'s C scanner - the
    // one `json.loads` uses).
    use super::py_json_error;

    #[test]
    fn the_scan_words_what_the_interpreter_words() {
        for (text, want) in decode_rows() {
            assert_eq!(py_json_error(text).as_deref(), Some(want), "scan of {text:?}");
        }
    }

    /// The scanner's table: one body and the text `python3` answers it with.
    fn decode_rows() -> Vec<(&'static str, &'static str)> {
        [
            (
                "{not json",
                "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)",
            ),
            (
                "{",
                "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)",
            ),
            (
                "{,}",
                "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)",
            ),
            (
                "{'a':1}",
                "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)",
            ),
            (
                "{1:2}",
                "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)",
            ),
            ("[", "Expecting value: line 1 column 2 (char 1)"),
            ("[1,", "Expecting value: line 1 column 4 (char 3)"),
            ("[,]", "Expecting value: line 1 column 2 (char 1)"),
            ("[}", "Expecting value: line 1 column 2 (char 1)"),
            ("[1,,2]", "Expecting value: line 1 column 4 (char 3)"),
            ("{\"a\":\n}", "Expecting value: line 2 column 1 (char 6)"),
            ("{\"a\"::1}", "Expecting value: line 1 column 6 (char 5)"),
            ("}", "Expecting value: line 1 column 1 (char 0)"),
            ("]", "Expecting value: line 1 column 1 (char 0)"),
            ("nul", "Expecting value: line 1 column 1 (char 0)"),
            ("-", "Expecting value: line 1 column 1 (char 0)"),
            ("+1", "Expecting value: line 1 column 1 (char 0)"),
            ("   ", "Expecting value: line 1 column 4 (char 3)"),
            ("\u{0}", "Expecting value: line 1 column 1 (char 0)"),
            ("{\"a\"}", "Expecting ':' delimiter: line 1 column 5 (char 4)"),
            ("{\"a\"", "Expecting ':' delimiter: line 1 column 5 (char 4)"),
            ("\t{\"a\"", "Expecting ':' delimiter: line 1 column 6 (char 5)"),
            (
                "{\"a\":1,}",
                "Illegal trailing comma before end of object: line 1 column 7 (char 6)",
            ),
            (
                "{\"a\":1, \"b\":2 , }",
                "Illegal trailing comma before end of object: line 1 column 15 (char 14)",
            ),
            (
                "[1,]",
                "Illegal trailing comma before end of array: line 1 column 3 (char 2)",
            ),
            (
                "[2,]",
                "Illegal trailing comma before end of array: line 1 column 3 (char 2)",
            ),
            ("{\"a\":1 \"b\":2}", "Expecting ',' delimiter: line 1 column 8 (char 7)"),
            ("[1 2]", "Expecting ',' delimiter: line 1 column 4 (char 3)"),
            ("[1, 2", "Expecting ',' delimiter: line 1 column 6 (char 5)"),
            ("[[1]", "Expecting ',' delimiter: line 1 column 5 (char 4)"),
            ("[1}", "Expecting ',' delimiter: line 1 column 3 (char 2)"),
            ("[\"a\" \"b\"]", "Expecting ',' delimiter: line 1 column 6 (char 5)"),
            ("{\"a\": 1e", "Expecting ',' delimiter: line 1 column 8 (char 7)"),
            ("[1e]", "Expecting ',' delimiter: line 1 column 3 (char 2)"),
            ("[01]", "Expecting ',' delimiter: line 1 column 3 (char 2)"),
            (
                "{\"a\": \"x}",
                "Unterminated string starting at: line 1 column 7 (char 6)",
            ),
            ("\"abc", "Unterminated string starting at: line 1 column 1 (char 0)"),
            ("[\"a]", "Unterminated string starting at: line 1 column 2 (char 1)"),
            ("\"a\\", "Unterminated string starting at: line 1 column 1 (char 0)"),
            ("\"a\\q\"", "Invalid \\escape: line 1 column 3 (char 2)"),
            ("\"\\x41\"", "Invalid \\escape: line 1 column 2 (char 1)"),
            ("\"\\uZZ\"", "Invalid \\uXXXX escape: line 1 column 3 (char 2)"),
            ("\"\\u12\"", "Invalid \\uXXXX escape: line 1 column 3 (char 2)"),
            ("\"a\\ub\"", "Invalid \\uXXXX escape: line 1 column 4 (char 3)"),
            ("\"\u{1}\"", "Invalid control character at: line 1 column 2 (char 1)"),
            (
                "\"unterminated\nmore",
                "Invalid control character at: line 1 column 14 (char 13)",
            ),
            ("{}x", "Extra data: line 1 column 3 (char 2)"),
            ("[1]]", "Extra data: line 1 column 4 (char 3)"),
            ("01", "Extra data: line 1 column 2 (char 1)"),
            ("1 2", "Extra data: line 1 column 3 (char 2)"),
            ("1.", "Extra data: line 1 column 2 (char 1)"),
            ("truex", "Extra data: line 1 column 5 (char 4)"),
            ("null1", "Extra data: line 1 column 5 (char 4)"),
            ("{\"a\":1}{\"b\":2}", "Extra data: line 1 column 8 (char 7)"),
            ("[1] [2]", "Extra data: line 1 column 5 (char 4)"),
            (
                "\n\n{",
                "Expecting property name enclosed in double quotes: line 3 column 2 (char 3)",
            ),
            (
                "{\"a\":1,,}",
                "Expecting property name enclosed in double quotes: line 1 column 8 (char 7)",
            ),
        ]
        .into_iter()
        .collect()
    }

    /// What the interpreter decodes, the scan must not refuse - including the
    /// literals only Python adds, which the caller hands to `serde_json` and
    /// takes its own refusal of.
    #[test]
    fn the_scan_accepts_what_the_interpreter_decodes() {
        for text in [
            "{}",
            "{ }",
            "[ ]",
            "[]",
            "null",
            "true",
            "false",
            "0",
            "-0",
            "1.5",
            "1e5",
            "1e-5",
            "1E+5",
            "[1, 2]",
            "{\"a\": 1, \"b\": [true, null]}",
            "  {\"a\": 1}  ",
            "NaN",
            "Infinity",
            "-Infinity",
            "[NaN]",
            "{\"a\":NaN}",
            "\"a\\u0041b\"",
            "\"line1\\nline2\"",
            "\"\\ud800\"",
            "123456789012345678901234567890",
        ] {
            assert_eq!(py_json_error(text), None, "scan of {text:?}");
        }
    }
}
