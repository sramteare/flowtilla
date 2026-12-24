//! `KoboldCpp`'s routes: the version probe `GET /api/extra/version`, the token
//! count `POST /api/extra/tokencount`, and the generate routes
//! `POST /api/v1/generate` (collected) and `POST /api/extra/generate/stream`
//! (SSE).
//!
//! Translated from `serve/handler.py::Handler.do_GET`, `serve/handler.py::Handler.do_POST` and
//! `serve/handler.py::Handler._kobold_generate`.

use std::sync::Arc;
use std::time::Duration;

use axum::{
    extract::{Request, State},
    http::StatusCode,
    response::Response,
};
use flowtilla_api::affinity::{pool_prefix, session_digest};
use flowtilla_api::openai::kobold::{kobold_request, KoboldAsk};
use flowtilla_engine::generate::{Delta, FinishReason, Usage};
use flowtilla_router::api::TurnId;
use serde_json::{json, Value};

use super::{
    body::{err_body, json_response, py_dumps, q},
    error_map,
    turn::{self, Ask, Cause, Format, Meta},
    util::{raw_front, text_error, text_front},
    Shared,
};

/// Python: `serve/handler.py::Handler.do_GET` `/api/extra/version` - `KoboldCpp`'s
/// version probe.
pub(crate) async fn version() -> Response {
    json_response(
        StatusCode::OK,
        &py_dumps(&json!({"result": "KoboldCpp", "version": "1.122.1-basalt-raw"})),
    )
}

/// Python: `serve/handler.py::Handler._kobold_generate` `_kobold_generate` - `KoboldCpp`'s
/// generate routes; `/api/extra/generate/stream` streams, `/api/v1/generate`
/// collects.
pub(crate) async fn generate(State(shared): State<Shared>, req: Request) -> Response {
    let streamed = req.uri().path().trim_end_matches('/') == "/api/extra/generate/stream";
    let (ask, format) = match admit(&shared, req, streamed).await {
        Ok(asked) => asked,
        Err(answer) => return answer,
    };
    if streamed {
        turn::sse_response(shared, ask, Arc::new(format)).await
    } else {
        match turn::generate(&shared, ask, &format).await {
            Ok((answer, guard)) => turn::collect_response(answer, guard, &format).await,
            Err(answer) => answer,
        }
    }
}

/// The translation and the figures the raw turn needs, before the engine is
/// asked (`serve/handler.py::Handler._kobold_generate`).
async fn admit(shared: &Shared, req: Request, streamed: bool) -> Result<(Ask, KoboldFormat), Response> {
    let front = raw_front(shared, req).await?;
    let session = front.session_key.as_ref().map(|key| session_digest(key));
    let session_text = front.session_key.clone();
    let defaults = shared.cfg.chat_defaults_of(front.model);
    let asked = match kobold_request(&front.fields, front.session_key, &defaults, shared.cfg.gbnf_grammar) {
        Ok(asked) => asked,
        Err(message) => {
            return Err(json_response(
                StatusCode::BAD_REQUEST,
                &err_body("invalid_request_error", &message),
            ))
        }
    };
    let KoboldAsk {
        request: mut gen_request,
        keep_stop,
    } = asked;
    turn::stamp_media(&shared.cfg, &mut gen_request, front.model, &front.connection);
    let prompt = front
        .fields
        .get("prompt")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let handle = shared.handle.clone();
    Ok((
        Ask {
            model: front.model,
            prefix: pool_prefix(None, &prompt),
            gen_request,
            session,
            client_id: super::live::client_request_id(&front.headers),
            session_text,
            thinking: None,
            track_thinking: false,
            monitor_req: None,
            monitor: None,
        },
        KoboldFormat {
            streamed,
            keep_stop,
            stopping: Arc::new(move || handle.stopping()),
        },
    ))
}

/// The `KoboldCpp` answer shapes (`serve/handler.py::Handler._kobold_generate`).
struct KoboldFormat {
    /// Whether the response is an SSE stream.
    streamed: bool,
    /// Whether the engine's stop string remains in the collected text.
    keep_stop: bool,
    /// The router's stopping state, for error wording.
    stopping: error_map::Stopping,
}

impl Format for KoboldFormat {
    /// Python: `serve/handler.py::Handler._kobold_generate` `"kcpp-" + uuid4().hex[:24]`.
    fn id(&self, turn: TurnId) -> String {
        format!("kcpp-{:024x}", turn.0)
    }

    /// One writer per answer; `KoboldCpp`'s shapes carry no id, model or created
    /// (`serve/handler.py::Handler._kobold_generate`).
    fn writer(&self, _meta: Meta) -> Box<dyn turn::AnswerWriter> {
        Box::new(KoboldAnswer {
            keep_stop: self.keep_stop,
            stopping: Arc::clone(&self.stopping),
            text: String::new(),
            end: turn::End {
                finish_reason: FinishReason::Stop,
                usage: Usage::default(),
                timings: None,
                stop_sequence: None,
            },
        })
    }

    /// Python's before-header error shape (`serve/handler.py::Handler._kobold_generate`).
    fn error_body(&self, _status: StatusCode, kind: &str, message: &str) -> String {
        err_body(kind, message)
    }

    /// The same error body with a death's restart hint removed while stopping
    /// (`serve/handler.py::Handler._kobold_generate`).
    fn error_body_cause(&self, _status: StatusCode, kind: &str, message: &str, cause: &Cause) -> String {
        err_body(kind, error_map::strip_died_hint(message, cause, (self.stopping)()))
    }

    /// Python opens the `KoboldCpp` stream before the engine runs
    /// (`serve/handler.py::Handler._kobold_generate`).
    fn primed(&self) -> bool {
        false
    }

    /// The route name used by the turn machinery (`serve/handler.py::Handler._kobold_generate`).
    fn route(&self) -> &'static str {
        "generate"
    }

    /// The mounted route (`serve/handler.py::Handler._kobold_generate`).
    fn path(&self) -> &'static str {
        if self.streamed {
            "/api/extra/generate/stream"
        } else {
            "/api/v1/generate"
        }
    }
}

/// One `KoboldCpp` answer's collected and streamed bytes
/// (`serve/handler.py::Handler._kobold_generate`).
struct KoboldAnswer {
    /// Whether a kept stop string is appended.
    keep_stop: bool,
    /// The router's stopping state, for error wording.
    stopping: error_map::Stopping,
    /// The raw reply accumulated so far.
    text: String,
    /// The engine's terminal event.
    end: turn::End,
}

impl KoboldAnswer {
    /// Python's `kept_stop`: only `trim_stop: false` keeps the stop string
    /// (`serve/handler.py::Handler._kobold_generate`).
    fn kept(&self) -> &str {
        if self.keep_stop {
            self.end.stop_sequence.as_deref().unwrap_or("")
        } else {
            ""
        }
    }
}

use super::body::json_ascii;

impl turn::AnswerWriter for KoboldAnswer {
    /// Python writes no opening frame (`serve/handler.py::Handler._kobold_generate`).
    fn opening(&mut self) -> Vec<String> {
        Vec::new()
    }

    /// Python writes each piece as `data: {"token": ...}`
    /// (`serve/handler.py::Handler._kobold_generate`).
    /// ASCII-escaped: Python's bare `json.dumps`.
    fn delta(&mut self, d: &Delta) -> Vec<String> {
        let piece = format!("{}{}", d.reasoning, d.content);
        if piece.is_empty() {
            return Vec::new();
        }
        self.text.push_str(&piece);
        vec![format!("data: {{\"token\": {}}}\n\n", json_ascii(&piece))]
    }

    /// Python writes the final text and the engine's finish word, with no
    /// `[DONE]` (`serve/handler.py::Handler._kobold_generate`).
    /// ASCII-escaped: Python's bare `json.dumps`.
    fn finish(&mut self, end: &turn::End) -> Vec<String> {
        self.end = end.clone();
        let full = format!("{}{}", self.text, self.kept());
        vec![format!(
            "data: {{\"text\": {}, \"events\": null, \"finish_reason\": {}}}\n\n",
            json_ascii(&full),
            json_ascii(kobold_finish(end.finish_reason))
        )]
    }

    /// Python's post-open error frames (`serve/handler.py::Handler._kobold_generate`).
    fn failed(&mut self, error: &turn::Error) -> Vec<String> {
        turn::openai_failed(&err_body(
            &error.kind,
            error_map::strip_died_hint(&error.message, &error.cause, (self.stopping)()),
        ))
    }

    /// Python's keep-alive comment (`serve/handler.py::Handler._kobold_generate`).
    fn idle(&mut self) -> String {
        turn::openai_idle()
    }

    /// The turn machinery's keep-alive interval (`serve/handler.py::Handler._kobold_generate`).
    fn idle_every(&self) -> Duration {
        turn::KEEPALIVE_S
    }

    /// Python's collected `results` body (`serve/handler.py::Handler._kobold_generate`).
    fn collected(&mut self) -> String {
        let full = format!("{}{}", self.text, self.kept());
        format!("{{\"results\": [{{\"text\": {}}}]}}", q(&full))
    }
}

/// The engine's finish word in `KoboldCpp`'s answer (`serve/handler.py::Handler._kobold_generate`).
fn kobold_finish(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop | FinishReason::ToolCalls => "stop",
        FinishReason::Length => "length",
        FinishReason::Cancel => "cancel",
        FinishReason::Error => "error",
    }
}

/// `KoboldCpp`'s token count, translated from `serve/handler.py::Handler.do_POST`.
pub(crate) async fn tokencount(State(shared): State<Shared>, req: Request) -> Response {
    let (_model, port, fields) = match text_front(&shared, req).await {
        Ok(front) => front,
        Err(answer) => return answer,
    };
    let Some(prompt) = fields.get("prompt").and_then(Value::as_str) else {
        return text_error("prompt: a string");
    };
    json_response(
        StatusCode::OK,
        &py_dumps(&json!({"results": [{"value": port.tokenize(prompt, true).len()}]})),
    )
}
