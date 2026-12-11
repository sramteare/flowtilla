//! TM5 (lane F): `GET /api/monitor` and `POST /api/monitor/clear` over the
//! ring, mounted on a test router through the small `MonitorHub` trait.
//!
//! Python: `serve/handler.py` 505-513 (the `GET /api/monitor` answer, with
//! `serve/monitor.py` 329-341 behind it) and 620-632 (the `POST
//! /api/monitor/clear` gates and answer). The routes run the gates
//! themselves, as `routes/control.rs` does: `_authorized` (453-461) on both,
//! then - on the clear - the `OWN_PAGE_ROUTES` own-page check (71-72,
//! 1016-1031) and `_control_body` (982-1014).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::{BTreeMap, HashMap};
use std::sync::mpsc::{self, Sender};
use std::sync::Arc;

use axum::body::Body;
use axum::extract::Request;
use axum::http::{header, Method, StatusCode};
use axum::Router;
use flowtilla_router::api::{Config, Hooks, Setup};
use flowtilla_server::routes::monitor::{router, MonitorHub, MonitorState, SharedModel, SharedRingsHub};
use flowtilla_server::routes::ServerConfig;
use flowtilla_server::telemetry::monitor::{self, Model, MonitorConfig, MonitorRing, Stamp, RECORDS};
use futures_util::future::BoxFuture;
use futures_util::stream;
use serde_json::{json, Value};
use tokio::sync::oneshot;
use tower::ServiceExt;

/// One command to the hub's owner thread. The seeding commands answer on the
/// std channel of the test body; the commands of the [`MonitorHub`] trait -
/// what an async handler sends - answer over a tokio oneshot the handler
/// awaits.
enum Cmd {
    Seed(Sender<()>),
    SeedDisabled(Sender<()>),
    Gather(Option<String>, oneshot::Sender<Option<Value>>),
    Clear(oneshot::Sender<Value>),
    Quit,
}

/// The hub the routes are mounted on: the rings plus their per-model
/// `live_reqs` counts (what the Python's `svc.live_reqs` is behind the
/// handler). Locks are disallowed in this repo, so a dedicated thread owns
/// the rings and every command travels over an mpsc channel.
struct TestHub {
    tx: Sender<Cmd>,
}

impl TestHub {
    fn new(config: MonitorConfig, live: Vec<usize>) -> Arc<Self> {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut rings: Vec<MonitorRing> = ["model-a", "model-b"]
                .iter()
                .map(|name| MonitorRing::new(json!(name), config))
                .collect();
            while let Ok(cmd) = rx.recv() {
                match cmd {
                    Cmd::Seed(reply) => {
                        seed_into(&mut rings);
                        let _ = reply.send(());
                    }
                    Cmd::SeedDisabled(reply) => {
                        seed_disabled_into(&mut rings);
                        let _ = reply.send(());
                    }
                    Cmd::Gather(request_id, reply) => {
                        let models: Vec<Model<'_>> = rings
                            .iter()
                            .zip(&live)
                            .map(|(ring, count)| Model {
                                ring,
                                in_flight: *count,
                            })
                            .collect();
                        let _ = reply.send(monitor::gather(&models, request_id.as_deref()));
                    }
                    Cmd::Clear(reply) => {
                        let _ = reply.send(monitor::clear(&mut rings));
                    }
                    Cmd::Quit => break,
                }
            }
        });
        Arc::new(Self { tx })
    }

    /// Send one command that answers on `reply` and wait for that answer -
    /// which also serialises the command before any later request. Only the
    /// seeding commands use it; the handler's commands go through
    /// [`TestHub::ask_async`].
    fn ask<T>(&self, make: impl FnOnce(Sender<T>) -> Cmd) -> T {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx.send(make(reply_tx)).expect("owner thread alive");
        reply_rx.recv().expect("owner answer")
    }

    /// Send one command that answers on a tokio oneshot and await that
    /// answer: what a real hub does over its channel, so the handler awaits
    /// the hub without holding a worker.
    async fn ask_async<T: Send + 'static>(&self, make: impl FnOnce(oneshot::Sender<T>) -> Cmd) -> T {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx.send(make(reply_tx)).expect("owner thread alive");
        reply_rx.await.expect("owner answer")
    }
}

impl Drop for TestHub {
    fn drop(&mut self) {
        let _ = self.tx.send(Cmd::Quit);
    }
}

impl MonitorHub for TestHub {
    fn gather(&self, request_id: Option<String>) -> BoxFuture<'_, Option<Value>> {
        Box::pin(self.ask_async(move |reply| Cmd::Gather(request_id, reply)))
    }

    fn clear(&self) -> BoxFuture<'_, Value> {
        Box::pin(self.ask_async(Cmd::Clear))
    }
}

/// Two records on `model-a` (one completed at 1001.25, one queued at
/// 1002.25) and one on `model-b` (completed at 1000.25).
fn seed(hub: &Arc<TestHub>) {
    hub.ask(Cmd::Seed);
}

fn seed_into(rings: &mut [MonitorRing]) {
    rings[0].begin(
        "a00000000001",
        "/v1/chat/completions",
        &json!({"model": "model-a", "p": "one"}),
        Stamp {
            unix: 1001.25,
            counter: 10.0,
        },
    );
    rings[0].reply("a00000000001", 200, &json!({"ok": true}));
    rings[0].finish(
        "a00000000001",
        Stamp {
            unix: 1001.5,
            counter: 10.5,
        },
        None,
    );
    rings[0].begin(
        "a00000000002",
        "/v1/chat/completions",
        &json!({"model": "model-a", "p": "two"}),
        Stamp {
            unix: 1002.25,
            counter: 11.0,
        },
    );
    rings[1].begin(
        "b00000000001",
        "/v1/chat/completions",
        &json!({"model": "model-b", "p": "bee"}),
        Stamp {
            unix: 1000.25,
            counter: 20.0,
        },
    );
    rings[1].finish(
        "b00000000001",
        Stamp {
            unix: 1000.5,
            counter: 20.5,
        },
        None,
    );
}

fn app(state: MonitorState) -> Router {
    router(state)
}

/// The state the routes carry: a spawned router handle - the gates read the
/// config only, the handle rides along as `Shared` needs it - and the hub.
/// `key` is the server's API key: empty is the Python's keyless server.
fn state(hub: Arc<TestHub>, key: &str) -> MonitorState {
    let setup = Setup::new(Config::default());
    let handle = setup.spawn(BTreeMap::new(), None, Hooks::logging());
    let cfg = ServerConfig {
        api_key: key.to_string(),
        ..ServerConfig::default()
    };
    MonitorState::new(handle, cfg, hub)
}

/// The router over one hub on a keyless server.
fn open(hub: Arc<TestHub>) -> Router {
    app(state(hub, ""))
}

async fn call(app: &Router, method: Method, uri: &str) -> (StatusCode, String) {
    let (status, body, _) = call_with(app, method, uri, &[], Body::empty()).await;
    (status, body)
}

/// One request through the router with the given headers and body; the
/// answer's status, text and headers.
async fn call_with(
    app: &Router,
    method: Method,
    uri: &str,
    headers: &[(&str, &str)],
    body: Body,
) -> (StatusCode, String, axum::http::HeaderMap) {
    let mut builder = Request::builder().method(method).uri(uri);
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let response = app.clone().oneshot(builder.body(body).unwrap()).await.unwrap();
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = axum::body::to_bytes(response.into_body(), 16 * 1024 * 1024)
        .await
        .unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap(), headers)
}

/// A body that stops arriving after 10 bytes, announced as 100: the
/// connection ending mid-body is what the server hands the route as a stream
/// error, and what `_control_body`'s short read is
/// (`complete = len(self.rfile.read(length)) == length`,
/// `serve/handler.py` 999, 1010-1013).
fn short_body() -> Body {
    let parts: Vec<Result<axum::body::Bytes, std::io::Error>> = vec![
        Ok(axum::body::Bytes::from_static(b"0123456789")),
        Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "the connection ended before the announced bytes arrived",
        )),
    ];
    Body::from_stream(stream::iter(parts))
}

fn summary(id: &str, model: &str, started_at: f64, finished_at: Option<f64>, state: &str) -> Value {
    json!({
        "id": id,
        "path": "/v1/chat/completions",
        "model": model,
        "started_at": started_at,
        "finished_at": finished_at,
        "state": state,
        "stream": false,
        "response_format": null,
        "input_truncated": false,
        "output_truncated": false,
        "reasoning_truncated": false,
        "response_truncated": false,
        "tool_calls_truncated": false,
        "error": null,
        "http_status": if state == "completed" { json!(200) } else { Value::Null },
        "usage": {},
        "timings": {},
        "wallclock_s": if state == "completed" { json!(0.5) } else { Value::Null },
        "first_token_s": null,
    })
}

/// Python: `serve/handler.py` 505-513 - the list answers 200 with
/// `monitor.gather` over every model: newest first by `started_at`, the
/// `in_flight` summed, `capacity` `RECORDS` per model.
#[tokio::test]
async fn monitor_tm5_list_returns_gather_over_every_model() {
    let hub = TestHub::new(MonitorConfig::default(), vec![1, 2]);
    seed(&hub);
    let rt = open(hub.clone());
    let (status, body) = call(&rt, Method::GET, "/api/monitor").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let got: Value = serde_json::from_str(&body).expect("JSON");
    assert_eq!(
        got,
        json!({
            "requests": [
                summary("a00000000002", "model-a", 1002.25, None, "queued"),
                summary("a00000000001", "model-a", 1001.25, Some(1001.5), "completed"),
                summary("b00000000001", "model-b", 1000.25, Some(1000.5), "completed"),
            ],
            "in_flight": 3,
            "capacity": 200,
        })
    );
    let expected_keys: Vec<&str> = got["requests"][0]
        .as_object()
        .expect("summary")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        expected_keys,
        [
            "id",
            "path",
            "model",
            "started_at",
            "finished_at",
            "state",
            "stream",
            "response_format",
            "input_truncated",
            "output_truncated",
            "reasoning_truncated",
            "response_truncated",
            "tool_calls_truncated",
            "error",
            "http_status",
            "usage",
            "timings",
            "wallclock_s",
            "first_token_s"
        ],
        "the summary keys come in the Python's order"
    );
}

/// Python: `serve/handler.py` 509-513 with `serve/monitor.py` 329-334 - a
/// known `?id=` answers 200 with that one record's full detail.
#[tokio::test]
async fn monitor_tm5_by_id_returns_the_detail() {
    let hub = TestHub::new(MonitorConfig::default(), vec![1, 2]);
    seed(&hub);
    let rt = open(hub.clone());
    let (status, body) = call(&rt, Method::GET, "/api/monitor?id=a00000000001").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let got: Value = serde_json::from_str(&body).expect("JSON");
    assert_eq!(got["id"], "a00000000001");
    assert_eq!(got["model"], "model-a");
    assert_eq!(got["state"], "completed");
    assert_eq!(got["http_status"], 200);
    assert!(got["input"].as_str().expect("input").contains("one"));
    assert!(got["response"].as_str().expect("response").contains("ok"));
    assert_eq!(got["wallclock_s"], 0.5);

    let (status, body) = call(&rt, Method::GET, "/api/monitor?id=b00000000001").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(serde_json::from_str::<Value>(&body).expect("JSON")["model"], "model-b");
}

/// Python: `serve/handler.py` 511-512 - an unknown `?id=` is the 404 with
/// `{"error": {"message": "request not found"}}`.
#[tokio::test]
async fn monitor_tm5_by_id_unknown_answers_404() {
    let hub = TestHub::new(MonitorConfig::default(), vec![0, 0]);
    seed(&hub);
    let rt = open(hub.clone());
    let (status, body) = call(&rt, Method::GET, "/api/monitor?id=ghost0000000").await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_eq!(body, "{\"error\": {\"message\": \"request not found\"}}");
    let got: HashMap<String, Value> = serde_json::from_str(&body).expect("JSON");
    let error = got["error"].as_object().expect("error");
    assert_eq!(error.len(), 1);
    assert_eq!(error["message"], "request not found");
}

/// Python: `serve/handler.py` 508 with `parse_qs`' `keep_blank_values=False` -
/// an empty `?id=` is no id at all (the list), blank values are dropped
/// before the first one is taken, and of repeated ids the first kept value
/// wins (`(q.get("id") or [None])[0]`).
#[tokio::test]
async fn monitor_tm5_blank_id_is_no_id_and_first_value_wins() {
    let hub = TestHub::new(MonitorConfig::default(), vec![1, 2]);
    seed(&hub);
    let rt = open(hub.clone());
    let (status, body) = call(&rt, Method::GET, "/api/monitor?id=").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let got: Value = serde_json::from_str(&body).expect("JSON");
    assert!(got["requests"].is_array(), "{body}");
    assert_eq!(got["capacity"], 200);

    let (status, body) = call(&rt, Method::GET, "/api/monitor?id=a00000000001&id=ghost0000000").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        serde_json::from_str::<Value>(&body).expect("JSON")["id"],
        "a00000000001"
    );

    let (status, body) = call(&rt, Method::GET, "/api/monitor?id=&id=ghost0000000").await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_eq!(
        serde_json::from_str::<Value>(&body).expect("JSON"),
        json!({"error": {"message": "request not found"}})
    );
}

/// Python: `serve/handler.py` 631-632 with `serve/monitor.py` 117-125,
/// 325-327 - a good request (the own-page gate's JSON content type, a body
/// under the control cap) answers 200 `{"remaining": n}` (the in-flight ones)
/// and they are all the list still holds.
#[tokio::test]
async fn monitor_tm5_clear_answers_remaining_and_keeps_in_flight() {
    let hub = TestHub::new(MonitorConfig::default(), vec![1, 0]);
    seed(&hub);
    let rt = open(hub.clone());
    let json_ct = [("content-type", "application/json")];
    let (status, body, _) = call_with(&rt, Method::POST, "/api/monitor/clear", &json_ct, Body::empty()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, "{\"remaining\": 1}");

    let (status, body) = call(&rt, Method::GET, "/api/monitor").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let got: Value = serde_json::from_str(&body).expect("JSON");
    let ids: Vec<&str> = got["requests"]
        .as_array()
        .expect("requests")
        .iter()
        .map(|r| r["id"].as_str().expect("id"))
        .collect();
    assert_eq!(ids, ["a00000000002"]);
    assert_eq!(got["capacity"], 200);
    assert_eq!(got["in_flight"], 1);

    let (status, body, _) = call_with(&rt, Method::POST, "/api/monitor/clear", &json_ct, Body::empty()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, "{\"remaining\": 1}");
}

/// USER (2026-12-10): one switch turns the monitor off - with `enabled =
/// false` nothing is recorded and the routes answer what the Python answers
/// with no records: `requests []`, `in_flight 0`, the `capacity` as computed.
#[tokio::test]
async fn monitor_tm5_disabled_records_nothing_and_the_routes_stay_alive() {
    let hub = TestHub::new(MonitorConfig { enabled: false }, vec![0, 0]);
    hub.ask(Cmd::SeedDisabled);
    let rt = open(hub.clone());
    let (status, body) = call(&rt, Method::GET, "/api/monitor").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, "{\"requests\": [], \"in_flight\": 0, \"capacity\": 200}");

    let (status, body) = call(&rt, Method::GET, "/api/monitor?id=d00000000001").await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");

    let (status, body, _) = call_with(
        &rt,
        Method::POST,
        "/api/monitor/clear",
        &[("content-type", "application/json")],
        Body::empty(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, "{\"remaining\": 0}");
}

/// The disabled ring's ops: a begin/reply/finish that must record nothing.
fn seed_disabled_into(rings: &mut [MonitorRing]) {
    rings[0].begin(
        "d00000000001",
        "/v1/chat/completions",
        &json!({"model": "model-a", "stream": true}),
        Stamp {
            unix: 1001.25,
            counter: 10.0,
        },
    );
    rings[0].reply("d00000000001", 200, &json!({"ok": true}));
    rings[0].finish(
        "d00000000001",
        Stamp {
            unix: 1001.5,
            counter: 10.5,
        },
        None,
    );
}

/// Python: `serve/handler.py` 505-507 - on a keyed server the `GET` asks the
/// key first (`_authorized`, 453-461): no key or a wrong one is the 401 with
/// the `authentication_error` body, and the right key answers the gather. The
/// Python's second 401 write at 506-507 is its double-response bug (the first
/// `_authorized` already answered) and is not reproduced.
#[tokio::test]
async fn monitor_tm5_keyed_get_asks_the_key_first() {
    let hub = TestHub::new(MonitorConfig::default(), vec![1, 0]);
    seed(&hub);
    let keyed = app(state(hub.clone(), "test-key"));
    let unkeyed = app(state(hub, ""));

    let (status, body) = call(&keyed, Method::GET, "/api/monitor").await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{body}");
    assert_eq!(
        body,
        "{\"error\": {\"type\": \"authentication_error\", \"message\": \"missing or wrong API key\"}}"
    );

    let (status, body, _) = call_with(
        &keyed,
        Method::GET,
        "/api/monitor",
        &[("authorization", "Bearer wrong-key")],
        Body::empty(),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{body}");

    let (status, body, _) = call_with(
        &keyed,
        Method::GET,
        "/api/monitor",
        &[("x-api-key", "test-key")],
        Body::empty(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let got: Value = serde_json::from_str(&body).expect("JSON");
    assert_eq!(got["requests"].as_array().expect("requests").len(), 3);

    // The keyless server never asks: the same request answers the gather.
    let (status, body) = call(&unkeyed, Method::GET, "/api/monitor").await;
    assert_eq!(status, StatusCode::OK, "{body}");
}

/// Python: `serve/handler.py` 620-630 - the clear POST runs the gates in the
/// `do_POST` order: `_authorized` (620-621), the own-page check of the
/// `OWN_PAGE_ROUTES` entry (71-72, 1016-1031: JSON content type, then the
/// Origin), then `_control_body` (982-1014): a bad or over-64-KiB
/// `Content-Length` is the 400/413 before a byte is read, and a body that
/// stops arriving is the 400. A good request answers 200.
#[tokio::test]
async fn monitor_tm5_clear_runs_the_gates_in_the_python_order() {
    let hub = TestHub::new(MonitorConfig::default(), vec![1, 0]);
    seed(&hub);
    let plain = open(hub.clone());
    let keyed = app(state(hub, "test-key"));

    // A non-JSON POST is the own-page 415, before any body is read.
    let (status, body, _) = call_with(
        &plain,
        Method::POST,
        "/api/monitor/clear",
        &[("content-type", "text/plain")],
        Body::from("{}"),
    )
    .await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE, "{body}");
    assert_eq!(body, "{\"error\": {\"message\": \"send application/json\"}}");

    // A foreign Origin with the JSON type is the own-page 403 with the
    // route's own sentence (handler.py 72).
    let (status, body, _) = call_with(
        &plain,
        Method::POST,
        "/api/monitor/clear",
        &[("content-type", "application/json"), ("origin", "http://evil.example")],
        Body::from("{}"),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    assert_eq!(
        body,
        "{\"error\": {\"message\": \"the request monitor can be cleared only from the server's own page\"}}"
    );

    // The own-page gate's JSON type passes; a `Content-Length` over the
    // 64 KiB control cap is the 413 before a byte is read (handler.py 993).
    let (status, body, _) = call_with(
        &plain,
        Method::POST,
        "/api/monitor/clear",
        &[("content-type", "application/json"), ("content-length", "70000")],
        Body::from("{}"),
    )
    .await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
    assert_eq!(
        body,
        "{\"error\": {\"message\": \"control request body is limited to 64 KiB\"}}"
    );

    // A body that stops arriving is the 400 (handler.py 1010-1013).
    let (status, body, _) = call_with(
        &plain,
        Method::POST,
        "/api/monitor/clear",
        &[("content-type", "application/json"), ("content-length", "100")],
        short_body(),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body, "{\"error\": {\"message\": \"incomplete control request body\"}}");

    // On a keyed server the key gate runs first: no key is the 401 even with
    // the JSON type and a good body (handler.py 620-621 before 626-628).
    let (status, body, _) = call_with(
        &keyed,
        Method::POST,
        "/api/monitor/clear",
        &[("content-type", "application/json")],
        Body::from("{}"),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{body}");
    assert_eq!(
        body,
        "{\"error\": {\"type\": \"authentication_error\", \"message\": \"missing or wrong API key\"}}"
    );

    // The good request on the keyless server: 200 with the remaining count.
    let (status, body, _) = call_with(
        &plain,
        Method::POST,
        "/api/monitor/clear",
        &[("content-type", "application/json")],
        Body::from("{}"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, "{\"remaining\": 1}");
}

/// Python: `serve/handler.py` 434-444 `_json` - every answer of these routes
/// is `json.dumps(obj, ensure_ascii=False)` under
/// `Content-Type: application/json`, the GET's list and the clear's answer
/// alike.
#[tokio::test]
async fn monitor_tm5_both_routes_answer_json() {
    let hub = TestHub::new(MonitorConfig::default(), vec![1, 0]);
    seed(&hub);
    let rt = open(hub.clone());

    let (status, _, headers) = call_with(&rt, Method::GET, "/api/monitor", &[], Body::empty()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()),
        Some("application/json")
    );

    let (status, _, headers) = call_with(
        &rt,
        Method::POST,
        "/api/monitor/clear",
        &[("content-type", "application/json")],
        Body::from("{}"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()),
        Some("application/json")
    );
}

/// Python: a replica shares its primary's monitor
/// (`serve/service.py` 283-288 `self.monitor = primary.monitor`), so the
/// gather over the models (`serve/monitor.py` 312-322, 330-341) must visit
/// each shared ring once: the records list once, and `in_flight` and
/// `capacity` (`RECORDS` x distinct rings) count once.
#[tokio::test]
async fn monitor_tm5_shared_rings_are_visited_once() {
    let mut ring = MonitorRing::new(json!("model-a"), MonitorConfig::default());
    ring.begin(
        "s00000000001",
        "/v1/chat/completions",
        &json!({"model": "model-a"}),
        Stamp {
            unix: 1000.25,
            counter: 10.0,
        },
    );
    ring.reply("s00000000001", 200, &json!({"ok": true}));
    ring.finish(
        "s00000000001",
        Stamp {
            unix: 1000.5,
            counter: 10.5,
        },
        None,
    );
    ring.begin(
        "s00000000002",
        "/v1/chat/completions",
        &json!({"model": "model-a"}),
        Stamp {
            unix: 1001.25,
            counter: 11.0,
        },
    );
    let shared = Arc::new(ring);
    // Two models whose second is a replica sharing the first's ring.
    let hub = SharedRingsHub::new(vec![
        SharedModel {
            ring: Arc::clone(&shared),
            in_flight: 1,
        },
        SharedModel {
            ring: Arc::clone(&shared),
            in_flight: 2,
        },
    ]);

    let got = hub.gather(None).expect("gather");
    let requests = got["requests"].as_array().expect("requests");
    let ids: Vec<&str> = requests.iter().map(|r| r["id"].as_str().expect("id")).collect();
    assert_eq!(ids, ["s00000000002", "s00000000001"], "each record listed once");
    assert_eq!(
        got["in_flight"], 1,
        "the first entry naming the ring supplies its live_reqs"
    );
    assert_eq!(got["capacity"], RECORDS, "RECORDS x one distinct ring");
}

/// A hub whose `?id=slow` answer takes 500 ms to come back, over a tokio
/// oneshot a separate OS thread fills in - the shape of a real hub answering
/// over its channel (std locks are banned, so the rings live behind an
/// actor). The other ids and the list answer at once.
struct SlowHub {
    received: Arc<tokio::sync::Notify>,
}

impl MonitorHub for SlowHub {
    fn gather(&self, request_id: Option<String>) -> BoxFuture<'_, Option<Value>> {
        match request_id.as_deref() {
            Some("slow") => {
                self.received.notify_one();
                let (reply_tx, reply_rx) = oneshot::channel();
                std::thread::spawn(move || {
                    std::thread::sleep(std::time::Duration::from_millis(500));
                    let _ = reply_tx.send(json!({"id": "slow", "state": "completed"}));
                });
                Box::pin(async move { reply_rx.await.ok() })
            }
            Some(id) => Box::pin(futures_util::future::ready(Some(json!({"id": id})))),
            None => Box::pin(futures_util::future::ready(Some(json!(
                {"requests": [], "in_flight": 0, "capacity": 0}
            )))),
        }
    }

    fn clear(&self) -> BoxFuture<'_, Value> {
        Box::pin(futures_util::future::ready(json!({"remaining": 0})))
    }
}

/// Integrator review round 5: the hub answers asynchronously, so a request
/// that waits for a slow hub answer must not stall another request on the
/// same runtime: while request A is still with the hub, request B completes
/// (in well under the hub's 500 ms), and A afterwards answers 200.
#[tokio::test(flavor = "current_thread")]
async fn a_slow_hub_does_not_stall_another_request() {
    let setup = Setup::new(Config::default());
    let handle = setup.spawn(BTreeMap::new(), None, Hooks::logging());
    let received = Arc::new(tokio::sync::Notify::new());
    let app = app(MonitorState::new(
        handle,
        ServerConfig::default(),
        Arc::new(SlowHub {
            received: Arc::clone(&received),
        }),
    ));

    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        let slow_app = app.clone();
        let slow = tokio::spawn(async move { call(&slow_app, Method::GET, "/api/monitor?id=slow").await });
        // A has reached the hub, so A is in flight when B starts.
        received.notified().await;

        let started = std::time::Instant::now();
        let (status, body) = call(&app, Method::GET, "/api/monitor").await;
        let elapsed = started.elapsed();
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(
            elapsed < std::time::Duration::from_millis(250),
            "the second request waited {elapsed:?} behind the hub's slow answer"
        );
        assert!(
            !slow.is_finished(),
            "the slow request had already finished when the second one started: \
                 the handler blocked the worker inside the hub"
        );

        let (status, body) = slow.await.expect("slow request joined");
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(serde_json::from_str::<Value>(&body).expect("JSON")["id"], "slow");
    })
    .await
    .expect("the test finished within 5 s: a stuck hub fails, it does not hang");
}
