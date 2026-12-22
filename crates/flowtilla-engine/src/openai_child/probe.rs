//! Read-only HTTP probes of a running child engine: health/readiness, the
//! slot table, the metrics scrape, and the checkpoint sleep/wake calls.
//!
//! Nothing here controls the process: no spawn, no signal, no generation.
//! The supervisor owns the process, knows whether it lives and owns the
//! deadlines; this module only ever asks the engine's own HTTP port. That is
//! why every non-answer is `Loading` in [`health`] and not a failure - a
//! refused connection (vLLM and Maya bind their port only once the model is
//! loaded), a timed-out probe and a broken one are all just "not answering
//! yet", and only the supervisor's deadline ends a `Loading` that never
//! becomes `Ready`.
//!
//! Every call is bounded by the caller's `bound`: the connect, the handshake,
//! the send and the body read together run inside one [`tokio::time::timeout`]
//! on it, so no probe of a wedged engine can outlive its wait.
//!
//! The transport is the one [`super::stream::forward`] uses: one plain
//! HTTP/1.1 connection per call, `hyper::client::conn::http1::handshake` over
//! `hyper_util::rt::TokioIo`, the connection driven by a spawned task that is
//! aborted when the call returns.

use std::net::SocketAddr;
use std::time::Duration;

use bytes::Bytes;
use flowtilla_config::profile::{Endpoint, HealthProbe, SleepCalls};
use http_body_util::{BodyExt, Full, LengthLimitError, Limited};
use hyper::client::conn::http1::handshake;
use hyper::header::{CONTENT_TYPE, HOST};
use hyper::{Method, Request};
use hyper_util::rt::TokioIo;
use tokio::net::TcpStream;

use crate::backend::{Health, Metrics, SlotRow};
use crate::outcome::EngineError;

use super::metrics::{parse_metrics, parse_slots};

/// The most of one probe response's body [`exchange`] reads: a `/metrics`
/// scrape of a busy multi-GPU engine is a few hundred KiB; 4 MiB bounds it
/// without clipping any honest payload. A body over the cap is
/// [`Stopped::TooBig`] - `Failed` naming the cap for the data calls - and
/// [`health`] never reads a body at all.
const MAX_BODY: usize = 4 * 1024 * 1024;

/// Forwarded embeddings batches outgrow the 4 MiB control-call cap.
const FORWARD_MAX_BODY: usize = 64 * 1024 * 1024;

/// The most of an error body the `Failed` messages keep ([`super::stream`]
/// truncates its error texts the same way).
const MAX_ERROR_TEXT: usize = 4 * 1024;

/// Aborts the connection driver task when the probe call returns: the engine
/// loses the connection exactly when this probe is over (the same guard
/// [`super::stream::forward`] uses).
struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// What [`exchange`] does with the reply's body.
enum Body {
    /// Read the whole body, capped at [`MAX_BODY`] - what the data calls do.
    Read,
    /// Take the status alone and leave the body unread: [`health`] never
    /// reads a body, so no oversized or stalled body can ever hold up a
    /// health probe.
    None,
}

/// How one probe exchange ended before the caller mapped it to its own type.
enum Stopped {
    /// Nothing was listening: the connection was refused.
    Refused,
    /// Some other transport break, with the transport's own words.
    Broken(String),
    /// The `bound` ran out.
    TimedOut,
    /// The engine answered, but the body passed [`MAX_BODY`]: not a
    /// transport break - the reply is the problem, and it is named as one.
    TooBig { status: u16, cap: usize },
    /// A status line and a body - under `Body::None` the body is empty,
    /// because it was never read.
    Reply {
        status: u16,
        content_type: Option<String>,
        body: Vec<u8>,
    },
}

/// GET or POST `path` on `addr` with an empty body under one `bound`: the
/// status always arrives, and `body` says whether the reply's body is read
/// with it ([`Body::Read`]) or left alone ([`Body::None`]).
async fn exchange(
    addr: SocketAddr,
    method: Method,
    path: &str,
    bound: Duration,
    cap: usize,
    body: Body,
    payload: Option<(&str, Bytes)>,
) -> Stopped {
    let step = async {
        let stream = TcpStream::connect(addr).await;
        let stream = match stream {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => return Stopped::Refused,
            Err(e) => return Stopped::Broken(format!("could not reach {addr}: {e}")),
        };
        let (mut sender, conn) = match handshake(TokioIo::new(stream)).await {
            Ok(v) => v,
            Err(e) => return Stopped::Broken(format!("the engine broke the HTTP handshake: {e}")),
        };
        let _driver = AbortOnDrop(tokio::spawn(async move {
            let _ = conn.await;
        }));
        let (content_type, payload) = match payload {
            Some((content_type, body)) => (Some(content_type), body),
            None => (None, Bytes::new()),
        };
        let mut builder = Request::builder()
            .method(method)
            .uri(path)
            .header(HOST, addr.to_string());
        if let Some(content_type) = content_type {
            builder = builder.header(CONTENT_TYPE, content_type);
        }
        let request = match builder.body(Full::new(payload)) {
            Ok(r) => r,
            Err(e) => return Stopped::Broken(format!("cannot build the request: {e}")),
        };
        let resp = match sender.send_request(request).await {
            Ok(r) => r,
            Err(e) => return Stopped::Broken(format!("the engine broke the connection: {e}")),
        };
        let status = resp.status().as_u16();
        let content_type = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        if let Body::None = body {
            // The status is in hand; the body is left for the aborted
            // connection to drop - health never reads one.
            return Stopped::Reply {
                status,
                content_type,
                body: Vec::new(),
            };
        }
        let read = match Limited::new(resp.into_body(), cap).collect().await {
            Ok(collected) => collected.to_bytes().to_vec(),
            Err(e) if e.downcast_ref::<LengthLimitError>().is_some() => return Stopped::TooBig { status, cap },
            Err(e) => return Stopped::Broken(format!("the engine broke the body read: {e}")),
        };
        Stopped::Reply {
            status,
            content_type,
            body: read,
        }
    };
    match tokio::time::timeout(bound, step).await {
        Ok(stopped) => stopped,
        Err(_) => Stopped::TimedOut,
    }
}

fn truncated(body: &[u8]) -> String {
    let mut text = String::from_utf8_lossy(&body[..std::cmp::min(body.len(), MAX_ERROR_TEXT)]).into_owned();
    if body.len() > MAX_ERROR_TEXT {
        text.push_str("... (truncated)");
    }
    text
}

/// The engine's running health from one GET of `probe.path`, answered by the
/// status alone: the reply's body is never read.
///
/// `Health` spells [`Health::Loading`] "starting or not answering yet" and
/// [`Health::Failed`] "ended and asking to be ended" (`crate::backend`), and
/// this probe only ever asks the engine's HTTP port: it can see "not
/// answering" but never "ended". So every non-answer is `Loading` - a
/// refused connection (vLLM and Maya bind their port only once the model is
/// loaded), a wait past `bound`, and a connection that broke. How long
/// `Loading` may run - at startup, and after having been Ready - is the
/// supervisor's deadline, not this probe's: a wedged engine reads `Loading`
/// for ever until that deadline ends it (docs/followups.md, the LB2 review
/// row: `SGLang` answers 503 for ever once its health generation timed out).
///
/// A status is mapped through the profile: `ready_status` gives
/// [`Health::Ready`], a `loading_status` gives [`Health::Loading`]. Only a
/// status that is neither of those is [`Health::Failed`], naming the status
/// and the path: a 500 is a broken engine, not a loading one.
#[must_use]
pub async fn health(addr: SocketAddr, probe: &HealthProbe, bound: Duration) -> Health {
    let path = probe.path.clone();
    match exchange(addr, Method::GET, &path, bound, MAX_BODY, Body::None, None).await {
        Stopped::Reply { status, .. } => {
            if status == probe.ready_status {
                Health::Ready
            } else if probe.loading_status.contains(&status) {
                Health::Loading
            } else {
                Health::Failed(format!("health probe of {path} answered status {status}"))
            }
        }
        // Every other way out is one "not answering": a refused connection,
        // a wait past `bound`, a broken connection - and the over-cap body,
        // unreachable with the body unread, an honest "not answering" too.
        Stopped::Refused | Stopped::TimedOut | Stopped::Broken(_) | Stopped::TooBig { .. } => Health::Loading,
    }
}

/// The `bound` as [`EngineError::TimedOut::after_s`]: whole seconds **rounded
/// up**, so a bound under a second - the probe waits are written in
/// milliseconds - is named by the whole second that covers it and never as
/// the lie of `0 s`. The milliseconds themselves have no room in the error:
/// `TimedOut` carries an `op` and `after_s` alone (`crate::outcome`), so the
/// rounding up is what names a sub-second bound.
fn whole_secs(bound: Duration) -> u64 {
    u64::try_from(bound.as_micros().div_ceil(1_000_000)).unwrap_or(u64::MAX)
}

fn map_stopped<T>(
    addr: SocketAddr,
    stopped: Stopped,
    op: &'static str,
    bound: Duration,
    reply: impl FnOnce(u16, Vec<u8>) -> Result<T, EngineError>,
) -> Result<T, EngineError> {
    match stopped {
        Stopped::TimedOut => Err(EngineError::TimedOut {
            op,
            after_s: whole_secs(bound),
        }),
        Stopped::Refused => Err(EngineError::Failed {
            status: None,
            kind: op.to_string(),
            message: format!("nothing is listening at {addr} for {op}"),
        }),
        Stopped::Broken(note) => Err(EngineError::Failed {
            status: None,
            kind: op.to_string(),
            message: note,
        }),
        Stopped::TooBig { status, cap } => Err(EngineError::Failed {
            status: (status != 200).then_some(status),
            kind: op.to_string(),
            message: format!("the reply is larger than {} MiB", cap / (1024 * 1024)),
        }),
        Stopped::Reply { status, body, .. } => reply(status, body),
    }
}

/// The one request/response shape the four calls share: exchange, then map
/// the way out to `op`'s [`EngineError`]s and hand the 200 body to `parse`.
async fn call_parsed<T>(
    addr: SocketAddr,
    method: Method,
    path: &str,
    op: &'static str,
    bound: Duration,
    parse: impl FnOnce(&[u8]) -> Result<T, EngineError>,
) -> Result<T, EngineError> {
    map_stopped(
        addr,
        exchange(addr, method, path, bound, MAX_BODY, Body::Read, None).await,
        op,
        bound,
        |status, body| {
            if status == 200 {
                parse(&body)
            } else {
                Err(EngineError::Failed {
                    status: Some(status),
                    kind: op.to_string(),
                    message: truncated(&body),
                })
            }
        },
    )
}

/// POST `body` to `path` and return the reply's status, Content-Type and body
/// whatever the status (P6.10 slice 2b: the services' pass-through).
///
/// # Errors
/// The same mapping as [`call_parsed`] for a timeout, a refused or broken
/// connection and an over-cap body, with `kind: "forward"`; never for a
/// non-200 status, which is passed through.
pub async fn post_through(
    addr: SocketAddr,
    path: &str,
    content_type: &str,
    body: Vec<u8>,
    bound: Duration,
) -> Result<(u16, Option<String>, Vec<u8>), EngineError> {
    let op = "forward";
    let stopped = exchange(
        addr,
        Method::POST,
        path,
        bound,
        FORWARD_MAX_BODY,
        Body::Read,
        Some((content_type, Bytes::from(body))),
    )
    .await;
    match stopped {
        Stopped::Reply {
            status,
            content_type,
            body,
        } => Ok((status, content_type, body)),
        other @ (Stopped::Refused | Stopped::Broken(_) | Stopped::TimedOut | Stopped::TooBig { .. }) => map_stopped(
            addr,
            other,
            op,
            bound,
            |_, _| -> Result<(u16, Option<String>, Vec<u8>), EngineError> { unreachable!("reply is handled above") },
        ),
    }
}

/// GET `endpoint.path` and read the engine's slot table ([`parse_slots`]
/// decides the format).
///
/// # Errors
///
/// [`EngineError::TimedOut`] past `bound`; [`EngineError::Failed`] for a
/// connect or transport break (`status: None`), a non-200 answer (the
/// status and the body text truncated to 4 KiB) or a 200 body over the
/// [`MAX_BODY`] cap (`status: None`, the message names the cap); whatever
/// [`parse_slots`] gives for the 200 body (a format without a parser or a
/// malformed body).
pub async fn slots(addr: SocketAddr, endpoint: &Endpoint, bound: Duration) -> Result<Vec<SlotRow>, EngineError> {
    let format = endpoint.format;
    call_parsed(addr, Method::GET, &endpoint.path, "slots", bound, move |body| {
        parse_slots(format, body)
    })
    .await
}

/// GET `endpoint.path` and read the engine's metrics ([`parse_metrics`]
/// decides the format).
///
/// # Errors
///
/// The same shape as [`slots`], with `kind: "metrics"`.
pub async fn metrics(addr: SocketAddr, endpoint: &Endpoint, bound: Duration) -> Result<Metrics, EngineError> {
    let format = endpoint.format;
    call_parsed(addr, Method::GET, &endpoint.path, "metrics", bound, move |body| {
        parse_metrics(format, body)
    })
    .await
}

/// POST the empty-body checkpoint call and map the way out through
/// [`call_parsed`] with `op`'s kind; a 200 is `Ok(())` whatever body came.
async fn post(addr: SocketAddr, path: &str, op: &'static str, bound: Duration) -> Result<(), EngineError> {
    call_parsed(addr, Method::POST, path, op, bound, |_| Ok(())).await
}

/// POST the empty-body call that puts the engine to sleep
/// ([`SleepCalls::sleep_path`]).
///
/// # Errors
///
/// [`EngineError::TimedOut`] past `bound`; [`EngineError::Failed`] with
/// `kind: "sleep"` for a connect break (`status: None`), a non-200 answer
/// (the status and the body text truncated to 4 KiB) or a 200 body over the
/// [`MAX_BODY`] cap (`status: None`, the message names the cap).
pub async fn sleep(addr: SocketAddr, calls: &SleepCalls, bound: Duration) -> Result<(), EngineError> {
    post(addr, &calls.sleep_path, "sleep", bound).await
}

/// POST the empty-body call that wakes the engine ([`SleepCalls::wake_path`]).
///
/// # Errors
///
/// The same shape as [`sleep`], with `kind: "wake"`.
pub async fn wake(addr: SocketAddr, calls: &SleepCalls, bound: Duration) -> Result<(), EngineError> {
    post(addr, &calls.wake_path, "wake", bound).await
}
