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
//! * `/load`, `/v1/load`, `/models/load`: no cell - the shared table's
//!   `EngineDied` data with the stopping strip
//!   (`super::error_map::strip_died_hint`, stopping `true`), the bare
//!   message. Python's `/load` arm answers `str(e)` bare
//!   (`serve/handler.py` `/load` arm, `_died` dropping the hint while
//!   stopping) and `_died` drops the hint while the router stops for
//!   `/v1/load` too, so the load routes word the refusal bare, not
//!   hinted as the shared table alone would.
//!
//! Gate order: while draining, the gate runs the same first gate the
//! route itself runs - `super::gates::api_gates` for the turn routes and
//! `super::gates::post_gates` for the load routes, with the same
//! arguments - before answering the stopping 503. Python's `do_POST`
//! runs the auth (401) and page/own-page (403) checks before the router
//! refuses with `EngineDied`, so an unauthenticated or foreign-page
//! request still gets Python's 401/403, not the 503. The request body
//! is then read (and thrown away, see below) before the 503 goes out.
//! DEVIATION: body checks (400/413) and the model lookup (404) still
//! come after the 503 - the drain answers before a body is parsed, so
//! an oversize or malformed body and an unknown model on a draining
//! server get the stopping 503, where Python would answer 400/413/404
//! first.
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
use flowtilla_api::errors::outcome_error_data;
use flowtilla_router::api::{Outcome, RETRY_AFTER_S};
use http_body::{Body as HttpBody, Frame, SizeHint};

use super::body::{err_body, json_response, refusal_answer};
use super::error_map::{self, Body as CellBody, Code, Phase, Route, Shape};
use super::gates::{api_gates, post_gates};
use super::turn::{Cause, RefusalCause};
use super::Shared;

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
    /// `/load`, `/v1/load`, `/models/load`: the shared table, stopping strip.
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
        self.inner.draining.store(true, Ordering::SeqCst);
        self.inner.notify.notify_waiters();
    }

    /// Whether new turn requests are refused.
    #[must_use]
    pub fn is_draining(&self) -> bool {
        self.inner.draining.load(Ordering::SeqCst)
    }

    /// Turn requests admitted and not yet finished.
    #[must_use]
    pub fn active(&self) -> usize {
        self.inner.active.load(Ordering::SeqCst)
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
        // SeqCst: the increment-then-recheck here against `start`'s
        // store-then-read is a Dekker pair and needs a single total order.
        self.inner.active.fetch_add(1, Ordering::SeqCst);
        if self.is_draining() {
            self.inner.active.fetch_sub(1, Ordering::SeqCst);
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
        self.inner.active.fetch_sub(1, Ordering::SeqCst);
        self.inner.notify.notify_waiters();
    }
}

/// The `OWN_PAGE_ROUTES` sentence of the load routes
/// (`serve/handler.py::OWN_PAGE_ROUTES`), as `super::control::LOAD_WHAT`:
/// the `what` `post_gates` names in the own-page 403.
const LOAD_WHAT: &str = "the model can be loaded or unloaded";

/// The gate middleware for one gated mount: refuse while draining, else
/// count the request until its response body ends.
///
/// While draining, the route's own first gate runs before the refusal:
/// `api_gates` for the turn routes and `post_gates` for the load routes,
/// with the same path and headers the handler would use, so a draining
/// request with a wrong key still gets 401 and a foreign page still
/// gets 403. The body is then read and thrown away before the 503, so a
/// client still sending its body receives the 503 rather than a reset
/// (Python's `_drain_body` avoids the same reset).
pub(crate) async fn gate(State(state): State<(DrainState, DrainKind, Shared)>, req: Request, next: Next) -> Response {
    let (drain, kind, shared) = state;
    let Some(guard) = drain.try_enter() else {
        let (parts, body) = req.into_parts();
        let path = parts.uri.path().to_string();
        if let Err(deny) = drain_gate_check(&shared, kind, &path, &parts.headers) {
            return deny;
        }
        let req = Request::from_parts(parts, body);
        drain_request_body(req).await;
        return stopping_answer(kind);
    };
    let response = next.run(req).await;
    wrap_body(response, guard)
}

/// The first gate of the route `kind` mounts: the turn routes run
/// `api_gates` first (`super::chat`, `super::messages`,
/// `super::responses`, `super::util::completions`) and the load routes
/// run `post_gates` first (`super::control::load_route`,
/// `super::control::control_json`), each with the request path.
fn drain_gate_check(
    shared: &Shared,
    kind: DrainKind,
    path: &str,
    headers: &axum::http::HeaderMap,
) -> Result<(), Response> {
    match kind {
        DrainKind::Load => post_gates(shared, path, LOAD_WHAT, headers),
        DrainKind::Chat | DrainKind::Completions | DrainKind::Messages | DrainKind::Responses => {
            api_gates(shared, path, headers)
        }
    }
}

/// Read the request body and throw it away, bounded per chunk like
/// `super::body::drain_control_body`'s bounded read (60 s of silence,
/// `HTTP_BODY_S`): the drain answers 503, not a body error, so there is
/// no cap - `drain_control_body`'s 64 KiB cap would answer 413 for a
/// large body instead of the stopping 503, and stopping the read at
/// the cap would leave the rest unread. Errors and stalls end the read
/// and the 503 still goes out.
async fn drain_request_body(req: Request) {
    use futures_util::TryStreamExt as _;
    let mut stream = req.into_body().into_data_stream();
    loop {
        match tokio::time::timeout(Duration::from_secs(60), stream.try_next()).await {
            Ok(Ok(Some(_chunk))) => {}
            _ => return,
        }
    }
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
            // The shared table's `EngineDied` data, stopping strip on:
            // the bare message, no restart hint (see the module doc).
            let data = outcome_error_data(&Outcome::EngineDied {
                message: STOPPING.to_string(),
            });
            let text = error_map::strip_died_hint(&data.message, &cause, true);
            let status = StatusCode::from_u16(data.status).unwrap_or(StatusCode::SERVICE_UNAVAILABLE);
            json_response(status, &err_body(&data.kind, text))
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

#[cfg(test)]
mod tests {
    use super::{DrainState, Duration, Ordering};
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::sync::Arc;

    #[tokio::test(flavor = "multi_thread", worker_threads = 8)]
    async fn no_guard_after_drain_observed_idle() {
        for round in 0..200 {
            let drain = DrainState::new();
            let zero_seen = Arc::new(AtomicBool::new(false));
            let stop = Arc::new(AtomicBool::new(false));
            let failures = Arc::new(AtomicUsize::new(0));
            let attempts = Arc::new(AtomicUsize::new(0));
            let mut handles = Vec::new();
            for _ in 0..32 {
                let (drain, zero_seen, stop, failures, attempts) = (
                    drain.clone(),
                    Arc::clone(&zero_seen),
                    Arc::clone(&stop),
                    Arc::clone(&failures),
                    Arc::clone(&attempts),
                );
                handles.push(tokio::spawn(async move {
                    while !stop.load(Ordering::SeqCst) {
                        attempts.fetch_add(1, Ordering::Relaxed);
                        if let Some(guard) = drain.try_enter() {
                            if zero_seen.load(Ordering::SeqCst) {
                                failures.fetch_add(1, Ordering::SeqCst);
                            }
                            tokio::task::yield_now().await;
                            drop(guard);
                        } else {
                            tokio::task::yield_now().await;
                        }
                    }
                }));
            }
            let warmed = tokio::time::timeout(Duration::from_secs(2), async {
                while attempts.load(Ordering::Relaxed) < 128 {
                    tokio::task::yield_now().await;
                }
            })
            .await;
            assert!(warmed.is_ok(), "round {round}: tasks never became active");
            drain.start();
            let idle = tokio::time::timeout(Duration::from_secs(2), async {
                while drain.active() != 0 {
                    tokio::task::yield_now().await;
                }
            })
            .await;
            assert!(idle.is_ok(), "round {round}: active never reached 0");
            zero_seen.store(true, Ordering::SeqCst);
            for _ in 0..100 {
                tokio::task::yield_now().await;
            }
            stop.store(true, Ordering::SeqCst);
            for handle in handles {
                assert!(handle.await.is_ok(), "round {round}: stress task panicked");
            }
            assert_eq!(
                failures.load(Ordering::SeqCst),
                0,
                "round {round}: try_enter admitted after drain observed idle"
            );
        }
    }
}
