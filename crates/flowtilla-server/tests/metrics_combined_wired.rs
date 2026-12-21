//! The combined branch wired through `assemble_metrics`: `MetricsQuery.combined`
//! over a two-service input, and the route-level `live.models` shape.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::sync::Arc;
use std::time::Duration;

use axum::body::{Body, BodyDataStream};
use axum::http::{Method, Request, StatusCode};
use axum::response::Response;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::fake_api::Gate;
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::telemetry::assemble::{assemble_metrics, MetricsInput, MetricsQuery};
use flowtilla_server::testing::{fake_backend, TestServer};
use futures_util::TryStreamExt;
use serde_json::{json, Value};

fn service(model: &str, status: &Value, loaded: bool, tok_s: f64, history: &[Value]) -> Value {
    json!({
        "model": model,
        "status": status,
        "live_reqs": [],
        "history": history,
        "accounting": {
            "started_at": 0.0,
            "requests_done": 0,
            "totals": {},
            "cost_input_per_million": null,
            "cost_output_per_million": null,
            "cost_cache_write_per_million": null,
            "cost_cache_hit_per_million": null
        },
        "loading": false,
        "loaded": loaded,
        "asleep": false,
        "slot_stats": {"total": 0, "active": 0, "queue_depth": 0},
        "slot_table": [[], []],
        "load_progress": null,
        "tok_s": tok_s,
        "engine": {
            "max_context": 0,
            "known_ctx": 0,
            "gen": 1,
            "info": {},
            "prefill_tok_s_mean": null,
            "conversation": {},
            "conversation_totals": null
        },
        "telemetry": null,
        "prom": {
            "ttft": [[], [0], 0.0, 0],
            "e2e": [[], [0], 0.0, 0],
            "tpot": [[], [0], 0.0, 0],
            "finished": {},
            "drafts_offered": 0,
            "drafts_accepted": 0
        },
        "gpu_index": 0
    })
}

fn record(id: &str, time: f64) -> Value {
    json!({"id": id, "time": time, "prompt_tokens": 10, "reused": 0, "output_tokens": 5, "prompt_ms": 10.0, "decode_tok_s": 10.0})
}

/// Shown `model-a` idle, `model-b` generating at 12.5 tok/s.
fn input(max_loaded: i64) -> Value {
    let a_status = json!({});
    let b_status =
        json!({"busy": true, "first_token": 99.0, "prompt_tokens": 100, "generated": 10, "phase": "answering"});
    let r_a = record("r_a", 90.0);
    let r_b = record("r_b", 95.0);
    json!({
        "now": 100.0,
        "services": [
            service("model-a", &a_status, true, 0.0, &[r_a]),
            service("model-b", &b_status, true, 12.5, &[r_b]),
        ],
        "router": {"pools": {}, "replicas": [], "queue": [], "swap": null, "max_loaded": max_loaded}
    })
}

fn assemble(input: &Value, combined: bool) -> Value {
    let parsed = MetricsInput::from_json(input, &[]).expect("input parses");
    assemble_metrics(
        &parsed,
        "model-a",
        MetricsQuery {
            include_slots: false,
            model_queue: false,
            combined,
        },
    )
    .expect("assembly")
    .value
}

#[test]
fn combined_pools_the_other_loaded_model() {
    let doc = assemble(&input(2), true);
    assert_eq!(doc["live"]["state"], json!("generating"), "{doc}");
    assert_eq!(doc["live"]["tok_s"], json!(12.5), "{doc}");
    let models = doc["live"]["models"].as_array().expect("live.models");
    assert_eq!(models.len(), 2, "{doc}");
    assert_eq!(models[0]["model"], json!("model-a"));
    assert_eq!(models[1]["model"], json!("model-b"));
    let loaded = doc["loaded_requests"].as_array().expect("loaded_requests");
    assert_eq!(loaded.len(), 2, "{doc}");
    assert_eq!(loaded[0]["id"], json!("r_b"), "newest first: {doc}");
    assert_eq!(loaded[0]["model"], json!("model-b"));
}

#[test]
fn combined_off_changes_nothing() {
    let doc = assemble(&input(2), false);
    assert_eq!(doc["live"]["state"], json!("idle"), "{doc}");
    assert_eq!(doc["live"]["tok_s"], Value::Null, "{doc}");
    assert!(doc["live"].get("models").is_none(), "{doc}");
    assert!(doc.get("loaded_requests").is_none(), "{doc}");
}

#[test]
fn combined_with_max_loaded_one_changes_nothing() {
    let doc = assemble(&input(1), true);
    assert_eq!(doc["live"]["state"], json!("idle"), "{doc}");
    assert_eq!(doc["live"]["tok_s"], Value::Null, "{doc}");
    assert!(doc["live"].get("models").is_none(), "{doc}");
    assert!(doc.get("loaded_requests").is_none(), "{doc}");
}

#[test]
fn pool_replica_rate_counts_for_the_other_model() {
    // A real pool shape: the replica lives in `router.replicas`, not
    // `services`. The lead `model-b` is idle; its replica generates
    // at 8.0, so the shown model's pooled rate is the replica's.
    let mut v = input(2);
    v["services"][1] = service("model-b", &json!({}), true, 0.0, &[record("r_b", 95.0)]);
    let replica_status =
        json!({"busy": true, "first_token": 99.0, "prompt_tokens": 100, "generated": 10, "phase": "answering"});
    let replica = service("model-b-r1", &replica_status, true, 8.0, &[]);
    v["router"]["pools"] = json!({"model-b": ["model-b-r1"]});
    v["router"]["replicas"] = json!([replica]);
    let doc = assemble(&v, true);
    assert_eq!(doc["live"]["tok_s"], json!(8.0), "replica rate pooled: {doc}");
    let models = doc["live"]["models"].as_array().expect("live.models");
    assert_eq!(models.len(), 2, "replica is not a separate loaded model: {doc}");
    assert_eq!(models[1]["model"], json!("model-b"));
    assert_eq!(models[1]["state"], json!("generating"), "busiest member: {doc}");
    assert_eq!(models[1]["tok_s"], json!(8.0), "summed non-None member rates: {doc}");
}

#[test]
fn models_rows_carry_running_and_queued_and_loaded_models_last() {
    let mut v = input(2);
    v["services"][0]["in_flight"] = json!(2);
    v["services"][1]["in_flight"] = json!(1);
    v["router"]["queue"] = json!([
        {"model": "model-a", "at": 99.0, "holds": true},
        {"model": "model-a", "at": 98.0, "holds": false},
        {"model": "model-b", "at": 97.0, "holds": true},
        {"model": "model-b", "at": 96.0, "holds": true},
        {"model": "model-c", "at": 95.0, "holds": true},
    ]);
    let doc = assemble(&v, true);
    let models = doc["models"].as_array().expect("top-level models");
    assert_eq!(models[0]["running"], json!(2), "{doc}");
    assert_eq!(models[0]["queued"], json!(1), "only held turns: {doc}");
    assert_eq!(models[1]["running"], json!(1), "{doc}");
    assert_eq!(models[1]["queued"], json!(2), "{doc}");
    for row in models {
        let keys: Vec<&str> = row
            .as_object()
            .expect("row object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            &keys[keys.len() - 2..],
            ["running", "queued"],
            "appended at the end: {doc}"
        );
    }
    assert_eq!(doc["loaded_models"], json!(["model-a", "model-b"]), "{doc}");
    let keys: Vec<&str> = doc
        .as_object()
        .expect("doc object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(keys.last(), Some(&"loaded_models"), "loaded_models is last: {doc}");
}

#[test]
fn models_rows_and_loaded_models_absent_with_max_loaded_one() {
    let mut v = input(1);
    v["services"][0]["in_flight"] = json!(2);
    v["router"]["queue"] = json!([{"model": "model-a", "at": 99.0, "holds": true}]);
    let doc = assemble(&v, true);
    let models = doc["models"].as_array().expect("top-level models");
    assert!(models[0].get("running").is_none(), "{doc}");
    assert!(models[0].get("queued").is_none(), "{doc}");
    assert!(doc.get("loaded_models").is_none(), "{doc}");
}

#[tokio::test]
async fn metrics_route_lists_loaded_models_when_co_resident() {
    let server = TestServer::start_with(&["A", "B"], vec![fake_backend("A"), fake_backend("B")], |cfg| {
        cfg.co_resident = true;
    })
    .await
    .expect("server");
    let mut last = Value::Null;
    for _ in 0..50 {
        let (status, body) = server.get_json("/metrics").await;
        assert_eq!(status, 200, "{body}");
        if body["live"]["models"].as_array().is_some_and(|m| m.len() == 2) {
            last = body;
            break;
        }
        last = body;
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    let models = last["live"]["models"]
        .as_array()
        .expect("live.models with two loaded models");
    assert_eq!(models.len(), 2, "{last}");
    let (status, named) = server.get_json("/metrics?model=B").await;
    assert_eq!(status, 200, "{named}");
    assert!(
        named["live"].get("models").is_none(),
        "named ?model= is not combined: {named}"
    );
}

#[tokio::test]
async fn combined_metrics_route_models_carry_running_and_queued_while_a_request_is_in_flight() {
    // Reuse the co-resident setup of
    // `metrics_route_lists_loaded_models_when_co_resident`, but hold A's
    // generation on a gate so a request stays in flight deterministically:
    // `engine.generating() == 1` proves the grant has landed, and the
    // gate keeps it there until this test releases it.
    let gate = Gate::new();
    let a = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate)).build());
    let server = TestServer::start_with(
        &["A", "B"],
        vec![Arc::clone(&a) as Arc<dyn ReplicaBackend>, fake_backend("B")],
        |cfg| {
            cfg.co_resident = true;
            cfg.queue_beat = Duration::from_secs(1);
        },
    )
    .await
    .expect("server");
    server.raise().await.expect("the engines start");
    let driver = server.driver();
    let held = tokio::spawn(async move {
        driver
            .post(
                "/v1/chat/completions",
                json!({"model": "A", "messages": [{"role": "user", "content": "hi"}]}),
            )
            .await
    });
    let mut reached_engine = false;
    for _ in 0..300 {
        if a.generating() == 1 {
            reached_engine = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(reached_engine, "the request never reached the engine");
    let mut seen = false;
    let mut last = Value::Null;
    for _ in 0..50 {
        let (status, body) = server.get_json("/metrics").await;
        assert_eq!(status, 200, "{body}");
        last = body.clone();
        let Some(models) = body["models"].as_array() else {
            tokio::time::sleep(Duration::from_millis(100)).await;
            continue;
        };
        if models.len() != 2 || body["live"]["models"].as_array().is_none_or(|m| m.len() != 2) {
            tokio::time::sleep(Duration::from_millis(100)).await;
            continue;
        }
        let row = |name: &str| models.iter().find(|row| row["id"] == json!(name));
        if row("A").is_some_and(|row| row["running"].as_i64().is_some_and(|n| n >= 1)) {
            for row in models {
                assert!(
                    row.get("running").is_some_and(Value::is_number),
                    "every models row has running: {body}"
                );
                assert!(
                    row.get("queued").is_some_and(Value::is_number),
                    "every models row has queued: {body}"
                );
            }
            assert!(
                row("A").expect("A row")["running"].as_i64().is_some_and(|n| n >= 1),
                "the generating model is running: {body}"
            );
            assert_eq!(row("B").expect("B row")["running"], json!(0), "B is idle: {body}");
            assert!(row("B").expect("B row")["queued"].is_number(), "{body}");
            seen = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    gate.release();
    let (held_status, held_body) = tokio::time::timeout(Duration::from_secs(10), held)
        .await
        .expect("the held request finishes")
        .expect("the held request task joins");
    assert_eq!(held_status, 200, "{held_body}");
    assert!(
        seen,
        "no /metrics read saw A running >= 1 while its request was in flight; last: {last}"
    );
}

/// SSE frame reader for `GET /api/state/stream`, as in `tests/web_ui.rs`.
struct Frames {
    stream: BodyDataStream,
    buffer: Vec<u8>,
}

impl Frames {
    fn new(response: Response) -> Self {
        Self {
            stream: response.into_body().into_data_stream(),
            buffer: Vec::new(),
        }
    }

    async fn next(&mut self) -> String {
        loop {
            if let Some(end) = self.buffer.windows(2).position(|window| window == b"\n\n") {
                let frame = self.buffer[..end + 2].to_vec();
                self.buffer.drain(..end + 2);
                return String::from_utf8(frame).expect("utf-8 frame");
            }
            let chunk = tokio::time::timeout(Duration::from_secs(5), self.stream.try_next())
                .await
                .expect("a frame within 5 s")
                .expect("stream error")
                .expect("a frame");
            self.buffer.extend_from_slice(&chunk);
        }
    }
}

fn frame_json(frame: &str) -> Value {
    assert!(
        frame.starts_with("event: state\ndata: ") && frame.ends_with("\n\n"),
        "frame {frame:?} is one state event"
    );
    serde_json::from_str(&frame["event: state\ndata: ".len()..frame.len() - 2]).expect("json data")
}

#[tokio::test]
async fn state_stream_frame_lists_loaded_models_when_co_resident() {
    let server = TestServer::start_with(&["A", "B"], vec![fake_backend("A"), fake_backend("B")], |cfg| {
        cfg.co_resident = true;
    })
    .await
    .expect("server");
    // This setup sets no api_key, so the stream needs no authorization header.
    let request = Request::builder()
        .method(Method::GET)
        .uri(format!("{}/api/state/stream", server.url()))
        .header("host", "127.0.0.1")
        .body(Body::empty())
        .expect("request");
    let response = tokio::time::timeout(Duration::from_secs(5), server.response(request))
        .await
        .expect("answer");
    assert_eq!(response.status(), StatusCode::OK);
    let mut frames = Frames::new(response);
    // The first frame can precede both models loading; the publisher
    // re-publishes every second, so keep reading under one bound.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    let mut last = Value::Null;
    loop {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        assert!(
            !remaining.is_zero(),
            "no state frame with two live.models within 15 s; last frame: {last}"
        );
        let Ok(raw) = tokio::time::timeout(remaining, frames.next()).await else {
            panic!("no state frame with two live.models within 15 s; last frame: {last}");
        };
        if raw == ": heartbeat\n\n" {
            continue;
        }
        let data = frame_json(&raw);
        if data["live"]["models"]
            .as_array()
            .is_some_and(|models| models.len() == 2)
        {
            let models = data["live"]["models"].as_array().expect("live.models");
            assert_eq!(models.len(), 2, "{data}");
            let mut names: Vec<&str> = models.iter().filter_map(|model| model["model"].as_str()).collect();
            names.sort_unstable();
            assert_eq!(names, ["A", "B"], "{data}");
            return;
        }
        last = data;
    }
}
