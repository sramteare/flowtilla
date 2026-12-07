//! Read-only HTTP probes of a running child engine: health/readiness, the
//! slot table, the metrics scrape, and the checkpoint sleep/wake calls.
//!
//! Nothing here controls the process: no spawn, no signal, no generation.
//! The supervisor owns the process and knows whether it lives; this module
//! only ever asks the engine's own HTTP port. That is why a refused
//! connection is `Loading` in [`health`] and not a failure - vLLM and Maya
//! bind their port only once the model is loaded, so "nothing listening yet"
//! is exactly what loading looks like from here.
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
use http_body_util::{BodyExt, Full, Limited};
use hyper::client::conn::http1::handshake;
use hyper::header::HOST;
use hyper::{Method, Request};
use hyper_util::rt::TokioIo;
use tokio::net::TcpStream;

use crate::backend::{Health, Metrics, SlotRow};
use crate::outcome::EngineError;

use super::metrics::{parse_metrics, parse_slots};

/// The most of one probe response's body [`exchange`] reads: a `/metrics`
/// scrape of a busy multi-GPU engine is a few hundred KiB; 4 MiB bounds it
/// without clipping any honest payload.
const MAX_BODY: usize = 4 * 1024 * 1024;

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

/// How one probe exchange ended before the caller mapped it to its own type.
enum Stopped {
    /// Nothing was listening: the connection was refused.
    Refused,
    /// Some other transport break, with the transport's own words.
    Broken(String),
    /// The `bound` ran out.
    TimedOut,
    /// A status line and a (capped, possibly truncated-at-cap) body.
    Reply { status: u16, body: Vec<u8> },
}

/// GET or POST `path` on `addr` with an empty body and read the whole answer,
/// everything under one `bound`.
async fn exchange(addr: SocketAddr, method: Method, path: &str, bound: Duration) -> Stopped {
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
        let request = match Request::builder()
            .method(method)
            .uri(path)
            .header(HOST, addr.to_string())
            .body(Full::new(Bytes::new()))
        {
            Ok(r) => r,
            Err(e) => return Stopped::Broken(format!("cannot build the request: {e}")),
        };
        let resp = match sender.send_request(request).await {
            Ok(r) => r,
            Err(e) => return Stopped::Broken(format!("the engine broke the connection: {e}")),
        };
        let status = resp.status().as_u16();
        let body = match Limited::new(resp.into_body(), MAX_BODY).collect().await {
            Ok(collected) => collected.to_bytes().to_vec(),
            Err(e) => return Stopped::Broken(format!("the engine broke the body read: {e}")),
        };
        Stopped::Reply { status, body }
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

/// The engine's running health from one GET of `probe.path`.
///
/// A refused connection is [`Health::Loading`]: vLLM and Maya answer only
/// once the model is loaded, and whether the *process* still lives is the
/// supervisor's knowledge, not this probe's. The status is then mapped
/// through the profile: `ready_status` gives [`Health::Ready`], a
/// `loading_status` gives [`Health::Loading`].
///
/// Anything else is [`Health::Failed`] naming the status or the transport
/// error and the path: any other status (a 500 is a broken engine, not a
/// loading one), a wait past `bound`, or a connection that broke.
#[must_use]
pub async fn health(addr: SocketAddr, probe: &HealthProbe, bound: Duration) -> Health {
    let path = probe.path.clone();
    match exchange(addr, Method::GET, &path, bound).await {
        Stopped::Refused => Health::Loading,
        Stopped::TimedOut => Health::Failed(format!("health probe of {path} timed out after {} s", bound.as_secs())),
        Stopped::Broken(note) => Health::Failed(format!("health probe of {path} broke: {note}")),
        Stopped::Reply { status, .. } => {
            if status == probe.ready_status {
                Health::Ready
            } else if probe.loading_status.contains(&status) {
                Health::Loading
            } else {
                Health::Failed(format!("health probe of {path} answered status {status}"))
            }
        }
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
    match exchange(addr, method, path, bound).await {
        Stopped::TimedOut => Err(EngineError::TimedOut {
            op,
            after_s: bound.as_secs(),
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
        Stopped::Reply { status, body } if status != 200 => Err(EngineError::Failed {
            status: Some(status),
            kind: op.to_string(),
            message: truncated(&body),
        }),
        Stopped::Reply { body, .. } => parse(&body),
    }
}

/// GET `endpoint.path` and read the engine's slot table ([`parse_slots`]
/// decides the format).
///
/// # Errors
///
/// [`EngineError::TimedOut`] past `bound`; [`EngineError::Failed`] for a
/// connect or transport break (`status: None`) or a non-200 answer (the
/// status and the body text truncated to 4 KiB); whatever [`parse_slots`]
/// gives for the 200 body (a format without a parser or a malformed body).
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
/// `kind: "sleep"` for a connect break (`status: None`) or a non-200 answer
/// (the status and the body text truncated to 4 KiB).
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
