//! EU5 step A: the `rollback_signals` top level of `/metrics` - a Basalt
//! model whose start failed shows a `boot_failed` entry, and a healthy
//! one shows `rollback_signals: []` (the key is never absent).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use flowtilla_server::telemetry::assemble::{assemble_metrics, MetricsInput, MetricsQuery};
use serde_json::{json, Value};

/// A minimal one-service input that `from_json` accepts, its engine block
/// carrying `engine_bin` (a Basalt model) and no `not_understood` counters.
fn basalt_service(model: &str) -> Value {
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
            "conversation_totals": null,
            "engine_bin": "/opt/engine/basalt"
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

/// The assembled `/metrics` document for `model`, or a panic naming why.
fn document(input: &Value, model: &str) -> Value {
    let parsed = match MetricsInput::from_json(input, &[]) {
        Ok(input) => input,
        Err(e) => panic!("the input does not parse: {e}"),
    };
    match assemble_metrics(&parsed, model, MetricsQuery::default()) {
        Ok(doc) => doc.value,
        Err(e) => panic!("the assembly of {model} failed: {e:?}"),
    }
}

/// A Basalt model whose start failed (`router.errors`, the source the
/// `/v1/models` row shows `failed` from) carries a `boot_failed` entry in
/// the top level, and a healthy model in the same answer shows none.
#[test]
fn a_failed_basalt_model_shows_a_boot_failed_rollback_signal() {
    let input = json!({
        "now": 100.0,
        "services": [basalt_service("model-a"), basalt_service("model-b")],
        "router": {
            "pools": {}, "replicas": [], "queue": [], "swap": null,
            "errors": { "model-a": "version gate refused it" }
        }
    });
    let doc = document(&input, "model-a");
    assert_eq!(
        doc["rollback_signals"],
        json!([{
            "model": "model-a",
            "reason": "boot_failed",
            "detail": "version gate refused it",
            "engine_bin": "/opt/engine/basalt"
        }]),
        "the failed model's signal: {doc}"
    );
}

/// With no reason anywhere the key is still present, as `[]`.
#[test]
fn healthy_models_show_an_empty_rollback_signals_list() {
    let input = json!({
        "now": 100.0,
        "services": [basalt_service("model-a")],
        "router": { "pools": {}, "replicas": [], "queue": [], "swap": null }
    });
    let doc = document(&input, "model-a");
    assert_eq!(doc["rollback_signals"], json!([]), "the key is present: {doc}");
}
