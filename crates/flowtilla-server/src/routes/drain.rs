//! The drain gate: stop admitting new turn requests, then wait for the
//! active ones to finish.
//!
//! This goes beyond the Python. Basalt v0.10.0 `serve/server.py::main` on
//! SIGTERM runs `serve/router.py::Router.stop`, which cuts running replies
//! at once; there is no admission gate and no bounded wait for active
//! turns. Part 2 of this work drains first, then runs the existing router
//! stop, and this module is the gate part 2 drives.
//!
//! What the gate answers a refused request is Python's own: the router's
//! `EngineDied` (`serve/engine/errors.py::EngineDied`) with the words
//! `"the server is stopping"` (`serve/router.py::Router` stopping arm),
//! worded by `serve/handler.py::_died` while stopping - the bare message,
//! no restart hint. Each turn route answers that refusal in its own error
//! format as a 503 before headers, so the gate answers through the same
//! cells the route uses: `super::error_map::cell` at
//! `super::error_map::Phase::BeforeHeaders` with stopping `true` for the
//! two routes the table covers, and the shared table
//! (`flowtilla_api::errors::status_and_body`) for the routes with no cell.
//!
//! Gated routes, and which answer each gets:
//!
//! * `/v1/messages` and its `/v1/v1` alias: `Route::Messages` cell.
//! * `/v1/responses` and its trailing-slash / nested mounts: `Route::Responses`
//!   cell (the nested mount joins only for a slash-only rest, but it is
//!   gated as Responses so a draining server never starts a turn there).
//! * `/v1/chat/completions` and `/v1/completions`: no `error_map` cell -
//!   the shared table's `EngineDied`, then the formats' stopping strip
//!   (`super::error_map::strip_died_hint`), the bare message.
//! * `/load`, `/v1/load`, `/models/load`: no cell - the shared table as
//!   `super::body::outcome_response` answers it, restart hint included,
//!   since the load route words a refusal through the shared table alone.
//!
//! Ungated: every GET route (health, models, slots, pages, assets), and
//! the POST routes that neither join a turn nor start an engine -
//! `/v1/messages/count_tokens` (tokenizer only), the unload routes (they
//! end an engine), `/sleep` and `/wake`, `/v1/cards`, `/v1/vram`,
//! `/v1/trace`, `/v1/answer_now`, and `/tokenize`, `/detokenize`,
//! `/apply-template`. `routes/status.rs`'s test rig joins a turn directly
//! against a handle; it is not a route and needs no gate.
//!
//! Counting: an admitted request is counted from the gate until its
//! response body ends or is dropped - a streaming SSE body counts until
//! its last byte or the client leaving, not when the handler returns.
//! The guard lives in the wrapped body stream, whose `Drop` releases it.

use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::Response;
use flowtilla_api::errors::{outcome_error_data, status_and_body};
use flowtilla_router::api::{Outcome, RETRY_AFTER_S};
use http_body::{Body as HttpBody, Frame, SizeHint};

use super::body::{err_body, json_response, refusal_answer};
use super::error_map::{self, Body as CellBody, Code, Phase, Route, Shape};
use super::turn::{Cause, RefusalCause};

/// The words the router answers a turn with while it is stopping.
pub(crate) const STOPPING: &str = "the server is stopping";

/// Which turn-route shape a gated mount answers a draining refusal in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DrainKind {
    /// `/v1/chat/completions`: shared table, stopping strip.
    Chat,
    /// `/v1/completions`: shared table, stopping strip.
    Completions,
    /// `/v1/messages`: the `Route::Messages` cell.
    Messages,
    /// `/v1/responses`: the `Route::Responses` cell.
    Responses,
    /// `/load`, `/v1/load`, `/models/load`: the shared table as-is.
    Load,
}

/// The shared drain state: an admission flag and an active count, behind
/// atomics and a `Notify`, with no lock to hold across an await.
#[derive(Clone, Default)]
pub struct DrainState {
    inner: Arc<Inner>,
}

struct Inner {
    draining: AtomicBool,
    active: AtomicUsize,
    notify: tokio::sync::Notify,
}

impl Default for Inner {
    fn default() -> Self {
        Self {
            draining: AtomicBool::new(false),
            active: AtomicUsize::new(0),
            notify: tokio::sync::Notify::new(),
        }
    }
}

impl DrainState {
    /// A fresh, admitting state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Stop admitting new turn requests. Idempotent.
    pub fn start(&self) {
        self.inner.draining.store(true, Ordering::Release);
        self.inner.notify.notify_waiters();
    }

    /// Whether new turn requests are refused.
    #[must_use]
    pub fn is_draining(&self) -> bool {
        self.inner.draining.load(Ordering::Acquire)
    }

    /// Turn requests admitted and not yet finished.
    #[must_use]
    pub fn active(&self) -> usize {
        self.inner.active.load(Ordering::Acquire)
    }

    /// Wait until no request is active, at most `bound`. Returns `0` as
    /// soon as the last guard drops, or the count still active at the bound.
    pub async fn wait_idle(&self, bound: Duration) -> usize {
        if self.active() == 0 {
            return 0;
        }
        let deadline = Instant::now() + bound;
        loop {
            if self.active() == 0 {
                return 0;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return self.active();
            }
            let notified = self.inner.notify.notified();
            tokio::pin!(notified);
            // Enable before re-checking, so a release between the check
            // and the wait cannot be lost.
            notified.as_mut().enable();
            if self.active() == 0 {
                return 0;
            }
            match tokio::time::timeout(remaining, notified).await {
                Ok(()) | Err(_) => {}
            }
        }
    }

    /// Admit one request, or `None` when draining. The second draining
    /// check after the increment closes the race with a concurrent
    /// `start`: a request counted only if `start` had not landed.
    fn try_enter(&self) -> Option<DrainGuard> {
        if self.is_draining() {
            return None;
        }
        self.inner.active.fetch_add(1, Ordering::AcqRel);
        if self.is_draining() {
            self.inner.active.fetch_sub(1, Ordering::AcqRel);
            self.inner.notify.notify_waiters();
            return None;
        }
        Some(DrainGuard {
            inner: Arc::clone(&self.inner),
        })
    }
}

/// One admitted request's hold on the active count. Released on drop -
/// the wrapped body stream drops it when the body ends or is dropped.
struct DrainGuard {
    inner: Arc<Inner>,
}

impl Drop for DrainGuard {
    fn drop(&mut self) {
        self.inner.active.fetch_sub(1, Ordering::AcqRel);
        self.inner.notify.notify_waiters();
    }
}

/// The gate middleware for one gated mount: refuse while draining, else
/// count the request until its response body ends.
pub(crate) async fn gate(State(state): State<(DrainState, DrainKind)>, req: Request, next: Next) -> Response {
    let (drain, kind) = state;
    let Some(guard) = drain.try_enter() else {
        return stopping_answer(kind);
    };
    let response = next.run(req).await;
    wrap_body(response, guard)
}

/// Wrap `response`'s body so `guard` is released when the body ends or
/// is dropped, never when the handler returned. The wrapper forwards
/// frames and delegates `size_hint`/`is_end_stream`, so a JSON answer
/// keeps its `Content-Length` and a stream keeps its chunking - the
/// wire framing is what the unwrapped route would send.
fn wrap_body(response: Response, guard: DrainGuard) -> Response {
    let (parts, body) = response.into_parts();
    Response::from_parts(
        parts,
        Body::new(GuardedBody {
            inner: body,
            guard: Some(guard),
        }),
    )
}

/// A body carrying a [`DrainGuard`]: the guard drops when the inner
/// body ends, and on drop if the client leaves first.
struct GuardedBody<B> {
    inner: B,
    guard: Option<DrainGuard>,
}

impl<B> HttpBody for GuardedBody<B>
where
    B: HttpBody<Data = axum::body::Bytes, Error = axum::Error> + Unpin,
{
    type Data = axum::body::Bytes;
    type Error = axum::Error;

    fn poll_frame(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let this = self.get_mut();
        let polled = Pin::new(&mut this.inner).poll_frame(cx);
        if matches!(polled, Poll::Ready(None)) {
            drop(this.guard.take());
        }
        polled
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }
}

/// The 503 a draining gate answers for `kind`: the route's own answer to
/// `EngineDied("the server is stopping")` before headers.
fn stopping_answer(kind: DrainKind) -> Response {
    let cause = Cause::Refused(RefusalCause::EngineDied {
        plain_message: STOPPING.to_string(),
    });
    match kind {
        DrainKind::Chat | DrainKind::Completions => {
            let data = outcome_error_data(&Outcome::EngineDied {
                message: STOPPING.to_string(),
            });
            let text = error_map::strip_died_hint(&data.message, &cause, true);
            let status = StatusCode::from_u16(data.status).unwrap_or(StatusCode::SERVICE_UNAVAILABLE);
            json_response(status, &err_body(&data.kind, text))
        }
        DrainKind::Messages => cell_answer(Route::Messages, &cause),
        DrainKind::Responses => cell_answer(Route::Responses, &cause),
        DrainKind::Load => {
            let (code, body) = status_and_body(&Outcome::EngineDied {
                message: STOPPING.to_string(),
            });
            let status = StatusCode::from_u16(code).unwrap_or(StatusCode::SERVICE_UNAVAILABLE);
            json_response(status, &body)
        }
    }
}

/// A `BeforeHeaders` cell answer with stopping `true`, rendered the way
/// the route's format renders it.
fn cell_answer(route: Route, cause: &Cause) -> Response {
    let cell = error_map::cell(route, Phase::BeforeHeaders, cause);
    let hinted = format!("{STOPPING}{}", error_map::RESTART_HINT);
    let text = error_map::words(&cell, &hinted, cause, true);
    let body = match cell.shape {
        // A frame or a hold never renders a body; the BeforeHeaders
        // EngineDied cells are both bodies, so fall back to the plain one.
        Shape::Body(CellBody::Plain) | Shape::Frame(_) | Shape::Hold => {
            err_body(cell.kind.unwrap_or("server_error"), &text)
        }
        Shape::Body(CellBody::Responses) => {
            let code = match cell.code {
                Code::None => None,
                Code::Fixed(code) => Some(code),
                Code::ContextIfNamed => text.contains("context").then_some("context_length_exceeded"),
            };
            flowtilla_api::responses::request::error_body(
                &text,
                cell.kind.unwrap_or("invalid_request_error"),
                cell.param,
                code,
            )
        }
    };
    if cell.retry_after {
        refusal_answer(cell.status, &body, Some(RETRY_AFTER_S))
    } else {
        json_response(cell.status, &body)
    }
}
