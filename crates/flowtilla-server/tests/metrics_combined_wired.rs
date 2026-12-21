//! The combined branch wired through `assemble_metrics`: `MetricsQuery.combined`
//! over a two-service input, and the route-level `live.models` shape.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use flowtilla_server::telemetry::assemble::{assemble_metrics, MetricsInput, MetricsQuery};
use flowtilla_server::testing::{fake_backend, TestServer};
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
fn non_lead_pool_member_is_not_a_separate_loaded_model() {
    let mut v = input(2);
    let r1_status = json!({"busy": true, "first_token": 99.0});
    v["services"]
        .as_array_mut()
        .expect("services array")
        .push(service("model-a-r1", &r1_status, true, 99.0, &[]));
    v["router"]["pools"] = json!({"model-a": ["model-a-r1"]});
    let doc = assemble(&v, true);
    assert_eq!(doc["live"]["tok_s"], json!(12.5), "replica rate excluded: {doc}");
    let models = doc["live"]["models"].as_array().expect("live.models");
    assert_eq!(models.len(), 2, "{doc}");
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
