//! The `POST /v1/completions` route, the unimplemented `OpenAI` families and
//! the fallback answers that hang off them: the 501 a family path gets on a GET
//! or a POST, and the POST tail that runs behind it (the body read, the model
//! resolution, the `unknown_url` 404).
//!
//! Python: `basalt-live-main @ 0db0a4faa, serve/handler.py:58-69` (the family
//! table and `unimplemented_family`), 1082-1087 (`_unsupported`), 605-617 (the
//! `do_GET` tail) and 619-665, 795-812, 843-850 (the `do_POST` tail: body,
//! model, and only then the family / `unknown_url` answers); 1381-1481
//! (`_completions`, over [`super::turn`]'s machinery).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use flowtilla_api::affinity::{pool_prefix, session_digest, session_key};
use flowtilla_api::openai::request::{completions_request, template_request, truthy, unknown_model_body};
use flowtilla_api::openai::response::openai_finish;
use flowtilla_engine::generate::{Delta, FinishReason, Usage};
use flowtilla_router::api::{ModelId, TurnId};
use serde_json::{json, Map, Value};

use super::body::{self, err_body, json_response, q};
use super::error_map;
use super::turn::{self, py_str, Ask, Cause, Format, Meta};
use super::{await_generation_name, gates, shown_model, Shared};
use crate::model_text::ModelText;

/// Python: `basalt-live-main @ 0db0a4faa, serve/handler.py:58-69`
/// `NOT_IMPLEMENTED_FAMILIES`, same order - the `OpenAI` families this server has
/// no route of at all, so any path in one is refused as not implemented (501)
/// rather than as an unknown URL. A family it partly serves is not here
/// (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`,
/// `/v1/models`); their unserved subpaths stay unknown URLs.
pub(crate) const NOT_IMPLEMENTED_FAMILIES: [&str; 21] = [
    "/v1/assistants",
    "/v1/audio",
    "/v1/batches",
    "/v1/chatkit",
    "/v1/containers",
    "/v1/conversations",
    "/v1/embeddings",
    "/v1/evals",
    "/v1/files",
    "/v1/fine-tunes",
    "/v1/fine_tuning",
    "/v1/images",
    "/v1/moderations",
    "/v1/organization",
    "/v1/realtime",
    "/v1/skills",
    "/v1/threads",
    "/v1/uploads",
    "/v1/vector_stores",
    "/v1/videos",
    "/v1/webhooks",
];

/// Python: `serve/handler.py:66-69` `unimplemented_family` - the family `path`
/// belongs to, or `None`. Segment-wise: `/v1/files` answers for
/// `/v1/files/file-1/content` and not for `/v1/filestore`.
pub(crate) fn unimplemented_family(path: &str) -> Option<&'static str> {
    NOT_IMPLEMENTED_FAMILIES
        .into_iter()
        .find(|family| path == *family || path.starts_with(&format!("{family}/")))
}

/// Python: `serve/handler.py:1082-1087` `_unsupported(family)` - the 501 body,
/// verbatim. `err_body` carries no `param`/`code`, so the body is built here.
fn unsupported_body(family: &str) -> Value {
    json!({
        "error": {
            "type": "unsupported",
            "param": Value::Null,
            "code": "unsupported_endpoint",
            "message": format!(
                "{family} is not implemented: this server serves /v1/chat/completions, /v1/completions, /v1/responses and /v1/messages"
            ),
        }
    })
}

/// The 501 for a family path.
fn unsupported(family: &str) -> Response {
    json_response(StatusCode::NOT_IMPLEMENTED, &unsupported_body(family).to_string())
}

/// Python: `serve/handler.py:605-617` - a GET on a family path asks for the key
/// first (`_authorized`, 613) and is then answered with the 501; every other
/// GET is not the fallback's business. `None` means "not a family path", and
/// the caller carries on.
pub(crate) fn get_family(shared: &Shared, path: &str, headers: &HeaderMap) -> Option<Response> {
    let family = unimplemented_family(path)?;
    match gates::check_auth(shared, headers) {
        Some(deny) => Some(deny),
        None => Some(unsupported(family)),
    }
}

/// What a name that resolves to nothing answers, as the generation surface
/// words it (`serve/handler.py:1006-1019` `_unknown_model`): the `None`-name
/// body says "model is required" and a named one "The model '<n>' does not
/// exist". An answer that is not the resolution's own 404 - the start-up 503, a
/// refused load's 503 - is not this 404 to reshape and goes out as it is.
fn unknown_model(name: Option<&str>, answer: Response) -> Response {
    if answer.status() != StatusCode::NOT_FOUND {
        return answer;
    }
    json_response(StatusCode::NOT_FOUND, &unknown_model_body(name))
}

/// Python: `serve/handler.py:619-665, 795-812, 843-850` - a POST the mounted
/// routes did not take, already gated by the caller (`api_gates`): the body
/// (400 if it is not a JSON object), then the model resolution - `await_model`
/// and `service_for`, whose `None` name resolves to the one configured model on
/// a server that is not multi-model (`serve/router.py:737-741`:
/// `None if self.multi else self.front`), with the single-model fallback for a
/// non-blank unknown name (`serve/handler.py:806-810`) - and ONLY THEN (843-850)
/// the family 501, the `/v1/` `unknown_url` 404, or the bare "not found".
///
/// The resolution runs before the family answer because Python reads the body
/// and resolves the model (`795-812`) before it reaches the family test: on a
/// two-model server `POST /v1/embeddings {"input": ...}` with no `model` is the
/// model 404, not the 501 - while a one-model server resolves that very request
/// to its one model and answers the 501, because `service_for(None)` is its
/// front (`serve/router.py:737-741`). "model is required" is the multi-model
/// answer alone.
pub(crate) async fn post_unmounted(shared: &Shared, req: Request) -> Response {
    let path = req.uri().path().to_string();
    let fields = match turn::json_chat_body(req, shared.cfg.max_payload).await {
        Ok(fields) => fields,
        Err(answer) => return answer,
    };
    match fields.get("model") {
        Some(Value::String(name)) => {
            if let Err(answer) = await_generation_name(shared, name).await {
                return unknown_model(Some(name.as_str()), answer);
            }
        }
        // A name that is neither a string nor null resolves to nothing, and the
        // single-model fallback is `isinstance(requested, str)` only
        // (`serve/handler.py:806`), so even a one-model server answers the 404
        // naming it the way Python's `str()` puts it (`serve/handler.py:1066`) -
        // before the family 501 or the `unknown_url` 404 below.
        Some(other @ (Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_))) => {
            return json_response(StatusCode::NOT_FOUND, &unknown_model_body(Some(&py_str(other))));
        }
        // `service_for(None)` (`serve/router.py:737-741`): a server with one
        // model has nowhere else to route an unnamed request, so its shown
        // model serves it; only a multi-model server - or a server with nothing
        // shown at all - answers "model is required". An absent field and a JSON
        // `null` are the same `None` name.
        None | Some(Value::Null) if shared.cfg.models.len() <= 1 => {
            if shown_model(shared).is_none() {
                return json_response(StatusCode::NOT_FOUND, &unknown_model_body(None));
            }
        }
        None | Some(Value::Null) => return json_response(StatusCode::NOT_FOUND, &unknown_model_body(None)),
    }
    if let Some(family) = unimplemented_family(&path) {
        return unsupported(family);
    }
    if path.starts_with("/v1/") {
        // Python: 843-847 `unknown_url` - the `OpenAI` 404 for an unknown `/v1/`
        // URL, with `param: null` and the `unknown_url` code, which `err_body`
        // does not carry.
        let body = json!({
            "error": {
                "type": "invalid_request_error",
                "param": Value::Null,
                "code": "unknown_url",
                "message": format!("Invalid URL (POST {path})"),
            }
        });
        return json_response(StatusCode::NOT_FOUND, &body.to_string());
    }
    json_response(StatusCode::NOT_FOUND, &body::msg_body("not found"))
}

// `POST /v1/completions`: OpenAI's raw text completion.

/// Python: `serve/handler.py:1381-1481` `_completions` - the raw prompt
/// continues as the model writes it: no chat template, no thinking split, no
/// tools. The turn itself is [`super::turn`]'s, the same one the chat route
/// drives; what differs is the [`CompletionsFormat`] it is handed and the model
/// rule: `/v1/completions` is a `raw_model_optional` route
/// (`serve/handler.py:798-801`), so a request naming no model is served by the
/// SHOWN one even where several are configured.
pub(crate) async fn completions(State(shared): State<Shared>, req: Request) -> Response {
    let (ask, format, streamed) = match admit(&shared, req).await {
        Ok(asked) => asked,
        Err(answer) => return answer,
    };
    let format = Arc::new(format);
    if streamed {
        turn::sse_response(shared, ask, format).await
    } else {
        match turn::generate(&shared, ask, &*format).await {
            Ok((answer, guard)) => turn::collect_response(answer, guard, &*format).await,
            Err(answer) => answer,
        }
    }
}

/// What a raw route reads before its own translation (`/v1/completions` and
/// `KoboldCpp`'s generate routes alike, `serve/handler.py::Handler.do_POST`): the gates,
/// the JSON body, the `raw_model_optional` model and the session key.
pub(super) struct RawFront {
    pub(super) fields: Map<String, Value>,
    pub(super) model: ModelId,
    pub(super) headers: Vec<(String, String)>,
    pub(super) connection: super::turn::Connection,
    pub(super) session_key: Option<String>,
}

/// [`RawFront`] of a request, or the answer to send instead.
pub(super) async fn raw_front(shared: &Shared, req: Request) -> Result<RawFront, Response> {
    let path = req.uri().path().to_string();
    let (parts, body) = req.into_parts();
    // MV1b slice 1: the connection's peer and headers, read before the body
    // moves; the per-request image access is stamped on the request below
    // (`serve/handler.py` 320-323 `_image_access` reads the handler's own
    // connection).
    let connection = super::turn::Connection::of(&parts);
    gates::api_gates(shared, &path, &parts.headers)?;
    let headers = turn::header_pairs(&parts.headers);
    let req = Request::from_parts(parts, body);
    let fields = turn::json_chat_body(req, shared.cfg.max_payload).await?;
    // The model is resolved in `do_POST` (795-812) before the translation runs,
    // so its 404 outranks the translation's 400.
    let model = raw_optional_model(shared, &fields).await?;
    // The session affinity key, read exactly as the chat route reads it: the
    // key rides the engine request, the join weighs itself on its digest.
    let session_key = session_key(
        &headers,
        &shared.cfg.session_headers,
        Some(&Value::Object(fields.clone())),
    );
    Ok(RawFront {
        fields,
        model,
        headers,
        connection,
        session_key,
    })
}

/// The translation and the three figures the writer needs and the translation
/// did not keep (`prompt`, `suffix`, `echo`), plus whether the answer is
/// streamed. `Err` is the answer to send instead.
async fn admit(shared: &Shared, req: Request) -> Result<(Ask, CompletionsFormat, bool), Response> {
    let front = raw_front(shared, req).await?;
    // Truthiness, not a strict bool, as the chat route reads it
    // (`serve/handler.py:1411, 1427` `bool(req.get("stream"))`).
    let streamed = front.fields.get("stream").is_some_and(truthy);
    let session = front.session_key.as_ref().map(|key| session_digest(key));
    // The raw session string, for the live registry's `answer_now` lookup
    // (Python `LiveRequest.session`): the translation takes the affinity
    // key below by value, so the string is kept beside its digest.
    let session_text = front.session_key.clone();
    // The whole translation (`serve/handler.py:1388-1408`); a refusal is the 400
    // `invalid_request_error` of 863-867, before anything joins or streams.
    let defaults = shared.cfg.chat_defaults_of(front.model);
    let mut gen_request =
        match completions_request(&front.fields, front.session_key, &defaults, shared.cfg.gbnf_grammar) {
            Ok(request) => request,
            Err(message) => {
                return Err(json_response(
                    StatusCode::BAD_REQUEST,
                    &err_body("invalid_request_error", &message),
                ))
            }
        };
    // MV1b slice 1: the per-connection image access and the model's video
    // budget ride the request to the engine (the raw path's `prepare` takes
    // `image_access` the same way, `serve/handler.py` 1418-1430).
    super::turn::stamp_media(&shared.cfg, &mut gen_request, front.model, &front.connection);
    // The translation has checked these three, so reading them cannot fail:
    // `prompt` is a string or the one string of a list of one (1388-1394),
    // `suffix` a string or nothing (1398-1400) and `echo` truthy (1401). The
    // writer holds them to shape the reply around the prompt.
    let prompt = match front.fields.get("prompt") {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(items)) => items.first().and_then(Value::as_str).unwrap_or_default().to_string(),
        _ => String::new(),
    };
    let suffix = front
        .fields
        .get("suffix")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let echo = front.fields.get("echo").is_some_and(truthy);
    // `_died`'s restart hint rides a death only while the router runs, so the
    // format reads `stopping` off the handle each time it words an error
    // (messages.rs 92).
    let handle = shared.handle.clone();
    Ok((
        Ask {
            model: front.model,
            // The join is weighed on the raw prompt text, Python's
            // `_take_turn(..., prompt=prompt)` (`serve/handler.py:1411`).
            prefix: pool_prefix(None, &prompt),
            gen_request,
            session,
            client_id: super::live::client_request_id(&front.headers),
            session_text,
            thinking: None,
            track_thinking: false,
            // `/v1/completions` is never recorded (Python has no monitor hook
            // on the raw route): no body rides the Ask, so no `begin` fires.
            monitor_req: None,
            monitor: None,
        },
        CompletionsFormat {
            prompt,
            suffix,
            echo,
            head_sent: AtomicBool::new(false),
            stopping: Arc::new(move || handle.stopping()),
        },
        streamed,
    ))
}

// The completions format.

/// The `text_completion` shapes a raw turn is answered with: the
/// `text_completion.chunk` frames of a stream (`serve/handler.py:1455-1474`)
/// and the `text_completion` body of a collect (1450-1455). The turn is
/// [`super::turn`]'s; this is only its bytes.
///
/// `stop_reason` is always `null`: `GenEvent::Done` carries no stop sequence
/// yet, while Python reads `d.get("stop_sequence")` into it
/// (`serve/handler.py:1451, 1470`) - a follow-up once the engine reports it.
struct CompletionsFormat {
    /// The prompt, which `echo` puts back in front of the reply.
    prompt: String,
    /// The infill suffix the model read after the prompt; `echo` closes the
    /// reply with it too.
    suffix: String,
    /// `echo`: the reply holds the prompt and the suffix around the text.
    echo: bool,
    /// Whether the echoed prompt has already led a frame out - Python keeps it
    /// in `head` and empties it after the first piece (`serve/handler.py:1463-1467`).
    head_sent: AtomicBool,
    /// Whether the router is stopping, for `_died`'s words.
    stopping: error_map::Stopping,
}

impl CompletionsFormat {
    /// The prompt that still leads the answer under `echo`, once and no more:
    /// the first frame that carries it spends it.
    fn head(&self) -> &str {
        if self.echo && !self.head_sent.swap(true, Ordering::Relaxed) {
            &self.prompt
        } else {
            ""
        }
    }
}

/// The `usage` of a raw answer: the counts and their total, nothing else -
/// Python builds it inline at `serve/handler.py:1453-1454` and 1472-1473,
/// without the chat path's `prompt_tokens_details`.
fn raw_usage(usage: &Usage) -> String {
    format!(
        "{{\"prompt_tokens\": {}, \"completion_tokens\": {}, \"total_tokens\": {}}}",
        usage.prompt_tokens,
        usage.completion_tokens,
        u64::from(usage.prompt_tokens) + u64::from(usage.completion_tokens)
    )
}

/// One `text_completion.chunk` (`serve/handler.py:1455-1457` `chunk`), built by
/// hand like [`flowtilla_api::openai::sse::chunk`] is, so the separators and the
/// key order are Python's. `last` is the `Some` of the frame that ends the
/// stream, which adds `stop_reason` to the choice and the counts after
/// `choices` (1469-1473).
fn chunk_body(meta: &Meta, text: &str, finish: &str, last: Option<&Usage>) -> String {
    let (stop, usage) = match last {
        Some(usage) => (
            ", \"stop_reason\": null".to_string(),
            format!(", \"usage\": {}", raw_usage(usage)),
        ),
        None => (String::new(), String::new()),
    };
    format!(
        "{{\"id\": {}, \"object\": \"text_completion.chunk\", \"created\": {}, \"model\": {}, \"choices\": [{{\"index\": 0, \"text\": {}, \"finish_reason\": {finish}{stop}}}]{usage}}}",
        q(&meta.id),
        meta.created,
        q(&meta.model),
        q(text),
    )
}

/// The body of a collected answer (`serve/handler.py:1450-1455`): the same
/// shape under the `text_completion` object name, with the finish word of the
/// whole reply.
fn collected_body(meta: &Meta, text: &str, finish: &str, usage: &Usage) -> String {
    format!(
        "{{\"id\": {}, \"object\": \"text_completion\", \"created\": {}, \"model\": {}, \"choices\": [{{\"index\": 0, \"text\": {}, \"finish_reason\": {}, \"stop_reason\": null}}], \"usage\": {}}}",
        q(&meta.id),
        meta.created,
        q(&meta.model),
        q(text),
        q(finish),
        raw_usage(usage),
    )
}

impl Format for CompletionsFormat {
    /// `self._open_live("cmpl-" + uuid.uuid4().hex[:24], req)`
    /// (`serve/handler.py:1409`): the raw family's prefix on the same 24 hex
    /// digits the chat route's id carries.
    fn id(&self, turn: TurnId) -> String {
        format!("cmpl-{:024x}", turn.0)
    }

    /// One writer per answer, holding this format's echo rule as the answer's
    /// own copy: the head is spent once per answer, and two answers running at
    /// once never share one.
    fn writer(&self, meta: Meta) -> Box<dyn super::turn::AnswerWriter> {
        Box::new(CompletionsAnswer {
            echo: CompletionsFormat {
                prompt: self.prompt.clone(),
                suffix: self.suffix.clone(),
                echo: self.echo,
                head_sent: AtomicBool::new(self.head_sent.load(Ordering::Relaxed)),
                stopping: Arc::clone(&self.stopping),
            },
            meta,
            reasoning: String::new(),
            content: String::new(),
            end: super::turn::End {
                finish_reason: FinishReason::Stop,
                usage: Usage::default(),
                timings: None,
                stop_sequence: None,
            },
        })
    }

    /// The error body [`err_body`] writes for the chat route too: the raw
    /// family answers a refusal with the same `OpenAI` shape, and a refusal's
    /// status is the answer's own - the body carries no field for it. This
    /// cause-less form writes the message whole; the restart-hint strip needs a
    /// cause, so it lives in [`Format::error_body_cause`].
    fn error_body(&self, _status: StatusCode, kind: &str, message: &str) -> String {
        err_body(kind, message)
    }

    /// The body with the cause: every before-stream, collected and refusal answer
    /// reaches it (`Error::render`, `collected_error`). A death's message arrives
    /// hinted from the shared table; a stopping router drops the hint (`_died`,
    /// handler 449-451) - and only for a death, so a non-death message that merely
    /// ends with the hint text keeps it ([`error_map::strip_died_hint`]).
    fn error_body_cause(&self, _status: StatusCode, kind: &str, message: &str, cause: &Cause) -> String {
        err_body(kind, error_map::strip_died_hint(message, cause, (self.stopping)()))
    }

    // `_completions` (serve/handler.py) calls no `primed`: its stream opens first.
    fn primed(&self) -> bool {
        false
    }

    /// The route this format answers, as `routes::body`'s `confused_sentence`
    /// names it: `/v1/completions`, named the way the URL names it and the chat
    /// route's own name names `/v1/chat/completions`.
    fn route(&self) -> &'static str {
        "completions"
    }

    fn path(&self) -> &'static str {
        "/v1/completions"
    }
}

/// One `OpenAI` raw answer's writer: the `text_completion.chunk` frames of a
/// stream (`serve/handler.py:1455-1474`) and the `text_completion` body of a
/// collect (1450-1455), with the state a single answer keeps - the thinking and
/// the answer it decoded, and the engine's word on how it ended.
///
/// Its frames are complete: each carries its `data: ` prefix and its blank
/// line, and both the finish and a failure end with `[DONE]`
/// (`serve/handler.py` 1074). The driver writes what it is handed and adds
/// nothing, so a format of another API ends its stream however it likes.
struct CompletionsAnswer {
    /// The format's echo rule, this answer's own copy: the prompt and the
    /// suffix, and the head the first frame that carries it spends
    /// (`serve/handler.py:1463-1467`).
    echo: CompletionsFormat,
    /// What the answer names itself with.
    meta: Meta,
    /// The thinking text, the reasoning deltas joined.
    reasoning: String,
    /// The answer text, the content deltas joined.
    content: String,
    /// The engine's word on how the reply ended and what it cost, set by
    /// [`super::turn::AnswerWriter::finish`] - which a collect calls before it
    /// asks for [`super::turn::AnswerWriter::collected`].
    end: super::turn::End,
}

impl super::turn::AnswerWriter for CompletionsAnswer {
    /// No role opens a raw stream: the first frame is the first piece
    /// (`serve/handler.py:1464-1467`).
    fn opening(&mut self) -> Vec<String> {
        Vec::new()
    }

    /// The thinking and the answer on one frame - `raw` leaves the reply whole,
    /// so `reasoning` is empty here and the join is a formality - behind the
    /// echoed prompt while it still leads (`serve/handler.py:1465-1467`). An
    /// empty piece writes nothing and spends nothing. The two are kept apart as
    /// they come: a collect answers with the thinking and the answer joined, in
    /// that order, and a stream never reads them back.
    fn delta(&mut self, delta: &Delta) -> Vec<String> {
        if delta.reasoning.is_empty() && delta.content.is_empty() {
            return Vec::new();
        }
        self.reasoning.push_str(&delta.reasoning);
        self.content.push_str(&delta.content);
        let piece = format!("{}{}", delta.reasoning, delta.content);
        let head = self.echo.head();
        vec![format!(
            "data: {}\n\n",
            chunk_body(&self.meta, &format!("{head}{piece}"), "null", None)
        )]
    }

    /// The frame after the engine's `Done`: whatever the echo still owes - the
    /// prompt if no piece ever led, and the suffix - with the finish word and
    /// the counts (`serve/handler.py:1468-1473`), then `[DONE]`
    /// (`serve/handler.py` 1074).
    fn finish(&mut self, end: &super::turn::End) -> Vec<String> {
        let head = self.echo.head();
        let tail = if self.echo.echo { &self.echo.suffix } else { "" };
        let mut frames = vec![format!(
            "data: {}\n\n",
            chunk_body(
                &self.meta,
                &format!("{head}{tail}"),
                &q(openai_finish(end.finish_reason)),
                Some(&end.usage),
            )
        )];
        frames.push(super::turn::openai_done());
        self.end = end.clone();
        frames
    }

    /// A failure after the headers went out: the raw answer's error body as one
    /// frame, then the terminator (`serve/handler.py` 1078-1083). The error
    /// arrives as data, and this API's body is `err_body` of its `type` and its
    /// message - the bytes `flowtilla-api`'s mapping has always written, with a
    /// stopping router's DEATH stripped of its restart hint (`_died`, handler
    /// 449-451) - the `Error`'s cause gates it, so a non-death message keeps its
    /// own words. The answer's own copy of the format carries `stopping`.
    fn failed(&mut self, error: &super::turn::Error) -> Vec<String> {
        let message = error_map::strip_died_hint(&error.message, &error.cause, (self.echo.stopping)());
        super::turn::openai_failed(&err_body(&error.kind, message))
    }

    /// The raw answer's quiet beat: a keep-alive comment, as the queue's is -
    /// one complete SSE event, blank line included (`serve/handler.py`
    /// 1068-1070).
    fn idle(&mut self) -> String {
        super::turn::openai_idle()
    }

    /// The raw answer's quiet bound: `KEEPALIVE_S` (`serve/service.py` 73), the
    /// queue's own figure and not the raw route's to choose.
    fn idle_every(&self) -> std::time::Duration {
        super::turn::KEEPALIVE_S
    }

    /// The reply whole: the prompt and the suffix around the text where `echo`
    /// asks for them (`serve/handler.py:1450`).
    fn collected(&mut self) -> String {
        let full = format!("{}{}", self.reasoning, self.content);
        let text = if !self.echo.echo {
            full
        } else if self.echo.suffix.is_empty() {
            format!("{}{full}", self.echo.prompt)
        } else {
            format!("{}{full}{}", self.echo.prompt, self.echo.suffix)
        };
        collected_body(
            &self.meta,
            &text,
            openai_finish(self.end.finish_reason),
            &self.end.usage,
        )
    }
}

// llama.cpp's text routes: POST /tokenize, /detokenize and /apply-template,
// each over the resolved model's [`ModelText`] port.

/// The model a `raw_model_optional` route names (`serve/handler.py:798-801`,
/// whose list holds `/tokenize`, `/detokenize` and `/apply-template` beside
/// `/v1/completions`): the same rule the completions route runs, shared and not
/// copied.
async fn raw_optional_model(shared: &Shared, fields: &Map<String, Value>) -> Result<ModelId, Response> {
    match fields.get("model") {
        // `raw_model_optional` with `requested is None` - absent or JSON null -
        // takes `router.shown()` (`serve/handler.py:801-805`), and with nothing
        // shown `_unknown_model(None)` says "model is required".
        None | Some(Value::Null) => {
            let Some(model) = shown_model(shared) else {
                return Err(json_response(StatusCode::NOT_FOUND, &unknown_model_body(None)));
            };
            Ok(model)
        }
        // `service_for(name)` with the single-model fallback for a non-blank
        // unknown name (805-807), which is `await_generation_name`; its own 404
        // becomes `_unknown_model(name)`, and a 503 goes out as it is.
        Some(Value::String(name)) => await_generation_name(shared, name)
            .await
            .map_err(|answer| unknown_model(Some(name), answer)),
        // A name that is neither a string nor null resolves to nothing, and the
        // fallback is `isinstance(requested, str)` only (806), so the 404 names
        // it the way Python's `str()` puts it (`serve/handler.py:1066`).
        Some(other) => Err(json_response(
            StatusCode::NOT_FOUND,
            &unknown_model_body(Some(&py_str(other))),
        )),
    }
}

/// The 503 of a model whose tokenizer is not loaded here. `crate::model_text`
/// is LC5's, filled from flowtilla-models; a model it has no port for answers
/// the three text routes with this (the integrator's decision), and this is the
/// ONE writer of it.
fn port_not_loaded() -> Response {
    json_response(
        StatusCode::SERVICE_UNAVAILABLE,
        &err_body("server_error", "the model's tokenizer is not loaded here"),
    )
}

/// What the three text routes share before their own field is read: the gates
/// ([`gates::api_gates`] runs the foreign-page check for `/tokenize` and
/// `/detokenize`, as `serve/handler.py:620-627` does, and not for
/// `/apply-template`), the JSON body, the [`raw_optional_model`] resolution,
/// the resolved model (B2: [`apply_template`] reads the model's own
/// chat defaults off it, as the generation routes do) and the model's
/// [`ModelText`] port - the last being [`port_not_loaded`] when the model has
/// none. `Err` is the answer to send instead.
///
/// The order is Python's `do_POST` (795-812): the model resolves before the
/// route reads its body field, so a bad model outranks the `content` / `tokens`
/// / `messages` 400 the route itself raises (863-867).
pub(super) async fn text_front(
    shared: &Shared,
    req: Request,
) -> Result<(ModelId, Arc<dyn ModelText>, Map<String, Value>), Response> {
    let path = req.uri().path().to_string();
    let (parts, body) = req.into_parts();
    gates::api_gates(shared, &path, &parts.headers)?;
    let req = Request::from_parts(parts, body);
    let fields = turn::json_chat_body(req, shared.cfg.max_payload).await?;
    let model = raw_optional_model(shared, &fields).await?;
    let port = shared.cfg.model_text.get(&model).cloned().ok_or_else(port_not_loaded)?;
    Ok((model, port, fields))
}

/// The 400 `invalid_request_error` of `serve/handler.py:863-867` (`except
/// ValueError`), which every refusal of the three text routes rides.
pub(super) fn text_error(message: &str) -> Response {
    json_response(StatusCode::BAD_REQUEST, &err_body("invalid_request_error", message))
}

/// Python: `serve/handler.py:1555-1562` `_tokenize` - the model's token ids for
/// `content`, special-token text read as its token unless `parse_special` is
/// false. `content` is checked first (`1558-1559`), then `parse_special`
/// (1560-1561), and the answer is `{"tokens": [...]}` (1562).
pub(crate) async fn tokenize(State(shared): State<Shared>, req: Request) -> Response {
    let (_model, port, fields) = match text_front(&shared, req).await {
        Ok(front) => front,
        Err(answer) => return answer,
    };
    let Some(content) = fields.get("content").and_then(Value::as_str) else {
        return text_error("content: a string");
    };
    // `req.get("parse_special", True)`: absent is `true`; present and not a
    // bool - JSON null included, which Python reads as `None` - is the 400.
    let parse_special = match fields.get("parse_special") {
        None => true,
        Some(Value::Bool(value)) => *value,
        Some(_) => return text_error("parse_special: true or false"),
    };
    let tokens = port.tokenize(content, parse_special);
    json_response(StatusCode::OK, &json!({"tokens": tokens}).to_string())
}

/// Python: `serve/handler.py:1564-1572` `_detokenize` - the text of `tokens`, a
/// list of the model's token ids. A figure that is not such a list is the
/// first `ValueError` (1567); an id the model has no token for - Python's
/// `decode` raising, or one past what the port can hold - is the second
/// (1570-1572). The answer is `{"content": ...}` (1572).
pub(crate) async fn detokenize(State(shared): State<Shared>, req: Request) -> Response {
    let (_model, port, fields) = match text_front(&shared, req).await {
        Ok(front) => front,
        Err(answer) => return answer,
    };
    // Python's `isinstance(t, int) and not isinstance(t, bool) and t >= 0`:
    // `Value::as_u64` is exactly the whole non-negative numbers (a bool is not a
    // number, and a float or a negative has no `u64`), so a bool, a float, a
    // negative or a non-number is the list's own 400 - while a whole id over
    // `u32::MAX`, still a Python `int >= 0`, is the vocabulary 400.
    let Some(items) = fields.get("tokens").and_then(Value::as_array) else {
        return text_error("tokens: a list of token ids");
    };
    let mut ids: Vec<u32> = Vec::with_capacity(items.len());
    for item in items {
        let Some(id) = item.as_u64() else {
            return text_error("tokens: a list of token ids");
        };
        match u32::try_from(id) {
            Ok(id) => ids.push(id),
            Err(_) => return text_error("tokens: an id outside the model's vocabulary"),
        }
    }
    match port.detokenize(&ids) {
        Ok(text) => json_response(StatusCode::OK, &json!({"content": text}).to_string()),
        Err(_) => text_error("tokens: an id outside the model's vocabulary"),
    }
}

/// Python: `serve/handler_raw.py::RawRoutes._apply_template` - the chat
/// template rendered for `messages` (and optional `tools`,
/// `reasoning_effort`, ...) without generating or taking a slot.
/// `template_request` is `openai_to_messages` + `forced_call` +
/// `check_format` + `thinking_kwargs` and the port's `render` is
/// `svc.render_text`; either refusal is the `invalid_request_error` 400, and
/// the answer is `{"prompt": ...}`.
///
/// `thinking_kwargs` (B2) reads the SERVER's default effort (`--reasoning-effort`,
/// `serve/service.py:1397-1405`): a request that names no effort and no thinking
/// switch renders with the model's default, so the defaults are the model's own
/// (`shared.cfg.chat_defaults_of`), as every generation route passes them -
/// the neutral ones would render the request's ask alone.
pub(crate) async fn apply_template(State(shared): State<Shared>, req: Request) -> Response {
    let (model, port, fields) = match text_front(&shared, req).await {
        Ok(front) => front,
        Err(answer) => return answer,
    };
    let (messages, tools, reasoning, response_format) =
        match template_request(&fields, &shared.cfg.chat_defaults_of(model)) {
            Ok(request) => request,
            Err(message) => return text_error(&message),
        };
    match port.render(&messages, &tools, &reasoning, response_format.as_ref()) {
        Ok(prompt) => json_response(StatusCode::OK, &json!({"prompt": prompt}).to_string()),
        Err(message) => text_error(&message),
    }
}

#[cfg(test)]
mod restart_hint_tests {
    use super::super::error_map::{
        assert_died_words, assert_non_death_keeps_its_hint, non_death_bad_request, running, Stopping, RESTART_HINT,
    };
    use super::super::turn::{AnswerWriter, Error, Format, Meta, StartError};
    use super::CompletionsFormat;
    use flowtilla_engine::outcome::EngineError;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    fn completions(stopping: Stopping) -> CompletionsFormat {
        CompletionsFormat {
            prompt: String::new(),
            suffix: String::new(),
            echo: false,
            head_sent: AtomicBool::new(false),
            stopping,
        }
    }

    fn flipped(stopping: bool) -> Stopping {
        Arc::new(move || stopping)
    }

    fn meta() -> Meta {
        Meta {
            id: "cmpl-test".to_string(),
            model: "basalt".to_string(),
            created: 0,
        }
    }

    // The death through the route's own conversion: `Format::start_error` runs
    // `engine_error`, whose message `flowtilla-api`'s `died` already hinted.
    fn death(format: &CompletionsFormat) -> Error {
        match format.start_error(&EngineError::Died {
            note: "the engine died".to_string(),
        }) {
            StartError::Refuse(error) => error,
            StartError::Hold => panic!("the completions route refuses a start death"),
        }
    }

    fn before_and_after(format: &CompletionsFormat, error: &Error) -> (String, String) {
        let before = format.error_body_cause(error.status, &error.kind, &error.message, &error.cause);
        let mut writer: Box<dyn AnswerWriter> = format.writer(meta());
        let after = writer.failed(error).concat();
        (before, after)
    }

    #[test]
    fn the_id_is_stable_for_one_turn() {
        use flowtilla_router::api::TurnId;
        let format = completions(running());
        assert_eq!(Format::id(&format, TurnId(7)), Format::id(&format, TurnId(7)));
        assert_ne!(Format::id(&format, TurnId(7)), Format::id(&format, TurnId(8)));
    }

    #[test]
    fn a_death_carries_the_restart_hint_while_running() {
        let format = completions(running());
        let error = death(&format);
        let (before, after) = before_and_after(&format, &error);
        for (what, text) in [("before the stream", &before), ("mid-stream", &after)] {
            assert!(text.contains("the engine died"), "{what}: {text}");
            assert!(text.contains(RESTART_HINT), "{what} must keep the hint: {text}");
        }
    }

    #[test]
    fn a_death_drops_the_restart_hint_while_stopping() {
        let format = completions(flipped(true));
        let error = death(&format);
        let (before, after) = before_and_after(&format, &error);
        for (what, text) in [("before the stream", &before), ("mid-stream", &after)] {
            assert!(text.contains("the engine died"), "{what}: {text}");
            assert!(!text.contains(RESTART_HINT), "{what} must drop the hint: {text}");
        }
    }

    #[test]
    fn a_death_follows_the_shared_died_assertion() {
        assert_died_words(&|stopping| -> Box<dyn Format> { Box::new(completions(stopping)) });
    }

    #[test]
    fn a_non_death_message_is_the_same_whether_stopping_or_not() {
        let error = non_death_bad_request();
        let while_running = before_and_after(&completions(running()), &error);
        let while_stopping = before_and_after(&completions(flipped(true)), &error);
        assert_eq!(while_running.0, while_stopping.0, "before the stream");
        assert_eq!(while_running.1, while_stopping.1, "mid-stream");
    }

    #[test]
    fn a_non_death_hint_suffixed_message_keeps_the_hint_while_stopping() {
        assert_non_death_keeps_its_hint(&|stopping| -> Box<dyn Format> { Box::new(completions(stopping)) });
    }
}
