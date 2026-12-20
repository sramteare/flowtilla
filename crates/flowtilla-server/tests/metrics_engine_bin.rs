//! EU3 step B: the engine binary on `/metrics` - the per-model JSON document's
//! `engine` block carries the model's own engine binary (the per-model
//! `engine-bin` the start-up wiring books into the model's [`Facts`]) when it
//! has one, and holds no such key when it has none (the generic adapter's
//! OpenAI-compatible child): Python's engine block has no such key, so every
//! corpus case - whose input carries none - assembles exactly as before.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use flowtilla_server::facts::{EngineFacts, Facts};
use flowtilla_server::telemetry::assemble::{assemble_metrics, MetricsInput, MetricsQuery};
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};

/// A minimal two-service input that `from_json` accepts: `model-a`'s engine
/// block carries `engine_bin`, `model-b`'s carries none.
fn two_service_input() -> Value {
    let mut input = json!({
        "now": 100.0,
        "services": [service("model-a"), service("model-b")],
        "router": {"pools": {}, "replicas": [], "queue": [], "swap": null}
    });
    input["services"][0]["engine"]["engine_bin"] = json!("/opt/engine-a/basalt");
    input
}

/// One idle service in the corpus's shape, its engine block without
/// `engine_bin`.
fn service(model: &str) -> Value {
    json!({
        "model": model,
        "status": {},
        "live_reqs": [],
        "history": [],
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
        "loaded": false,
        "asleep": false,
        "slot_stats": {"total": 0, "active": 0, "queue_depth": 0},
        "slot_table": [[], []],
        "load_progress": null,
        "tok_s": 0.0,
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

/// The engine block of one service's assembled document, or a panic naming
/// why the assembly failed.
fn engine_of(input: &Value, model: &str) -> Value {
    let parsed = match MetricsInput::from_json(input, &[]) {
        Ok(input) => input,
        Err(e) => panic!("the input does not parse: {e}"),
    };
    let doc = match assemble_metrics(&parsed, model, MetricsQuery::default()) {
        Ok(doc) => doc,
        Err(e) => panic!("the assembly of {model} failed: {e:?}"),
    };
    doc.value["engine"].clone()
}

/// The engine block of the model whose input carries `engine_bin` carries it
/// verbatim, and the model whose input carries none holds no such key - the
/// two services never leak one into the other's block.
#[test]
fn engine_bin_of_a_model_reaches_its_engine_block() {
    let input = two_service_input();
    let engine = engine_of(&input, "model-a");
    assert_eq!(
        engine["engine_bin"],
        json!("/opt/engine-a/basalt"),
        "the model's own binary: {engine}"
    );
    let engine = engine_of(&input, "model-b");
    assert!(
        engine.get("engine_bin").is_none(),
        "no binary, no engine_bin key: {engine}"
    );
}

/// The wrong type at the input's `engine_bin` is the parse's error, naming
/// the pointer (the string-or-null rule `parse_engine` states).
#[test]
fn engine_bin_of_the_wrong_type_is_a_parse_error() {
    let mut input = two_service_input();
    input["services"][0]["engine"]["engine_bin"] = json!(42);
    let Err(err) = MetricsInput::from_json(&input, &[]) else {
        panic!("a number is not an engine binary");
    };
    assert!(
        err.contains("/services/0/engine/engine_bin"),
        "the error names the pointer: {err}"
    );
}

/// EU3 step B end to end: a two-model server, each Basalt model's facts
/// carrying its OWN engine binary (step A's per-model `engine-bin`), and
/// `/metrics?model=` answering each model's document with its own binary in
/// its own `engine` block - a collapse to one value must fail.
#[tokio::test]
async fn a_two_model_server_shows_each_models_engine_bin_in_its_metrics() {
    let server = TestServer::start_with(&["A", "B"], vec![fake_backend("A"), fake_backend("B")], |cfg| {
        cfg.engine_facts = EngineFacts::from_fn(|model| {
            let bin = if model.0 == 1 {
                "/opt/engine-a/basalt"
            } else {
                "/opt/engine-b/basalt"
            };
            Some(Facts {
                engine: "basalt".into(),
                engine_bin: Some(bin.into()),
                ..Facts::default()
            })
        });
    })
    .await
    .expect("the server boots");
    let (status, body) = server.get_json("/metrics?model=A").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["engine"]["engine_bin"],
        json!("/opt/engine-a/basalt"),
        "the first model's own binary: {body}"
    );
    let (status, body) = server.get_json("/metrics?model=B").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["engine"]["engine_bin"],
        json!("/opt/engine-b/basalt"),
        "the second model's own binary, not the first's: {body}"
    );
}
