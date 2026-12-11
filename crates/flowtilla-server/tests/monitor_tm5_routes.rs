//! TM5 (lane F): `GET /api/monitor` and `POST /api/monitor/clear` over the
//! ring, mounted on a test router through the small `MonitorHub` trait.
//!
//! Python: `serve/handler.py` 505-513 (the `GET /api/monitor` answer, with
//! `serve/monitor.py` 329-341 behind it) and 629-633 (the `POST
//! /api/monitor/clear` answer); auth is the app's gate, not these routes.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::HashMap;
use std::sync::mpsc::{self, Sender};
use std::sync::Arc;

use axum::body::Body;
use axum::extract::Request;
use axum::http::{Method, StatusCode};
use axum::Router;
use flowtilla_server::routes::monitor::{router, MonitorHub};
use flowtilla_server::telemetry::monitor::{self, Model, MonitorConfig, MonitorRing, Stamp};
use serde_json::{json, Value};
use tower::ServiceExt;

/// One command to the hub's owner thread.
enum Cmd {
    Seed(Sender<()>),
    SeedDisabled(Sender<()>),
    Gather(Option<String>, Sender<Option<Value>>),
    Clear(Sender<Value>),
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
    /// which also serialises the command before any later request.
    fn ask<T>(&self, make: impl FnOnce(Sender<T>) -> Cmd) -> T {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx.send(make(reply_tx)).expect("owner thread alive");
        reply_rx.recv().expect("owner answer")
    }
}

impl Drop for TestHub {
    fn drop(&mut self) {
        let _ = self.tx.send(Cmd::Quit);
    }
}

impl MonitorHub for TestHub {
    fn gather(&self, request_id: Option<&str>) -> Option<Value> {
        self.ask(|reply| Cmd::Gather(request_id.map(str::to_owned), reply))
    }

    fn clear(&self) -> Value {
        self.ask(Cmd::Clear)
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

fn app(hub: Arc<TestHub>) -> Router {
    router(hub)
}

async fn call(app: &Router, method: Method, uri: &str) -> (StatusCode, String) {
    let request = Request::builder().method(method).uri(uri).body(Body::empty()).unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 16 * 1024 * 1024)
        .await
        .unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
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
    let (status, body) = call(&app(hub.clone()), Method::GET, "/api/monitor").await;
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
    let (status, body) = call(&app(hub.clone()), Method::GET, "/api/monitor?id=a00000000001").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let got: Value = serde_json::from_str(&body).expect("JSON");
    assert_eq!(got["id"], "a00000000001");
    assert_eq!(got["model"], "model-a");
    assert_eq!(got["state"], "completed");
    assert_eq!(got["http_status"], 200);
    assert!(got["input"].as_str().expect("input").contains("one"));
    assert!(got["response"].as_str().expect("response").contains("ok"));
    assert_eq!(got["wallclock_s"], 0.5);

    let (status, body) = call(&app(hub.clone()), Method::GET, "/api/monitor?id=b00000000001").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(serde_json::from_str::<Value>(&body).expect("JSON")["model"], "model-b");
}

/// Python: `serve/handler.py` 511-512 - an unknown `?id=` is the 404 with
/// `{"error": {"message": "request not found"}}`.
#[tokio::test]
async fn monitor_tm5_by_id_unknown_answers_404() {
    let hub = TestHub::new(MonitorConfig::default(), vec![0, 0]);
    seed(&hub);
    let (status, body) = call(&app(hub.clone()), Method::GET, "/api/monitor?id=ghost0000000").await;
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
    let (status, body) = call(&app(hub.clone()), Method::GET, "/api/monitor?id=").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let got: Value = serde_json::from_str(&body).expect("JSON");
    assert!(got["requests"].is_array(), "{body}");
    assert_eq!(got["capacity"], 200);

    let (status, body) = call(
        &app(hub.clone()),
        Method::GET,
        "/api/monitor?id=a00000000001&id=ghost0000000",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        serde_json::from_str::<Value>(&body).expect("JSON")["id"],
        "a00000000001"
    );

    let (status, body) = call(&app(hub.clone()), Method::GET, "/api/monitor?id=&id=ghost0000000").await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_eq!(
        serde_json::from_str::<Value>(&body).expect("JSON"),
        json!({"error": {"message": "request not found"}})
    );
}

/// Python: `serve/handler.py` 629-633 with `serve/monitor.py` 117-125, 325-327 -
/// clear answers 200 `{"remaining": n}` (the in-flight ones) and they are all
/// the list still holds.
#[tokio::test]
async fn monitor_tm5_clear_answers_remaining_and_keeps_in_flight() {
    let hub = TestHub::new(MonitorConfig::default(), vec![1, 0]);
    seed(&hub);
    let (status, body) = call(&app(hub.clone()), Method::POST, "/api/monitor/clear").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, "{\"remaining\": 1}");

    let (status, body) = call(&app(hub.clone()), Method::GET, "/api/monitor").await;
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

    let (status, body) = call(&app(hub.clone()), Method::POST, "/api/monitor/clear").await;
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
    let (status, body) = call(&app(Arc::clone(&hub)), Method::GET, "/api/monitor").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, "{\"requests\": [], \"in_flight\": 0, \"capacity\": 200}");

    let (status, body) = call(&app(hub.clone()), Method::GET, "/api/monitor?id=d00000000001").await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");

    let (status, body) = call(&app(hub.clone()), Method::POST, "/api/monitor/clear").await;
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
