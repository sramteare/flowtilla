//! EU5 step A: the `rollback_signals` top level of `/metrics` - a Basalt
//! model whose start failed shows a `boot_failed` entry, and a healthy
//! one shows `rollback_signals: []` (the key is never absent).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::BTreeMap;
use std::time::Duration;

use flowtilla_router::api::{Checked, Config, Hooks, ModelId, Setup, SlotEntry, SlotState};
use flowtilla_server::facts::{EngineFacts, Facts};
use flowtilla_server::telemetry::assemble::{assemble_metrics, rollback_signals, MetricsInput, MetricsQuery};
use flowtilla_server::telemetry::live_input::{live_snapshot, metrics_input_json, LiveHandles, TotalsRegistry};
use flowtilla_server::testing::TestServer;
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
            "backend": "basalt",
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

/// A failed load that is retrying (`loading`) keeps its `boot_failed`
/// entry: the router's `errors` entry is sticky until a load succeeds.
#[test]
fn loading_model_with_a_sticky_error_keeps_boot_failed() {
    let mut svc = basalt_service("model-a");
    svc["loading"] = json!(true);
    let input = json!({
        "now": 100.0,
        "services": [svc],
        "router": {
            "pools": {}, "replicas": [], "queue": [], "swap": null,
            "errors": { "model-a": "died before READY" }
        }
    });
    let doc = document(&input, "model-a");
    assert_eq!(
        doc["rollback_signals"],
        json!([{ "model": "model-a", "reason": "boot_failed",
                 "detail": "died before READY", "engine_bin": "/opt/engine/basalt" }]),
        "the retrying model's signal: {doc}"
    );
}

/// A successful load clears `boot_failed`: the router drops the
/// `errors` entry on a successful load, so the same loaded model with
/// no entry shows none.
#[test]
fn successful_load_clears_boot_failed() {
    let mut svc = basalt_service("model-a");
    svc["loaded"] = json!(true);
    let input = json!({
        "now": 100.0,
        "services": [svc],
        "router": { "pools": {}, "replicas": [], "queue": [], "swap": null }
    });
    let doc = document(&input, "model-a");
    assert_eq!(doc["rollback_signals"], json!([]), "after a successful load: {doc}");
}

/// A 2-replica pool with one failed replica shows `boot_failed` even
/// while the other replica is loaded.
#[test]
fn pool_with_one_loaded_replica_and_a_sticky_error_keeps_boot_failed() {
    let mut svc = basalt_service("model-a");
    svc["loaded"] = json!(true);
    let input = json!({
        "now": 100.0,
        "services": [svc],
        "router": {
            "pools": { "model-a": ["model-a#1"] },
            "replicas": [basalt_service("model-a#1")],
            "queue": [], "swap": null,
            "errors": { "model-a": "replica 1 died before READY" }
        }
    });
    let doc = document(&input, "model-a");
    assert_eq!(
        doc["rollback_signals"],
        json!([{ "model": "model-a", "reason": "boot_failed",
                 "detail": "replica 1 died before READY", "engine_bin": "/opt/engine/basalt" }]),
        "the pool's signal: {doc}"
    );
}

// --- live-writer tests: through `live_snapshot`, as the server builds it ---

/// One configured model for a live-writer test: its backend kind, its
/// configured `engine_bin` and the start-up check's refusal, if any.
struct LiveCase {
    name: &'static str,
    backend: &'static str,
    engine_bin: Option<&'static str>,
    slot_error: Option<&'static str>,
}

fn facts_for(case: &LiveCase) -> Facts {
    Facts {
        engine: if case.backend == "basalt" {
            "basalt".to_string()
        } else {
            String::new()
        },
        engine_bin: case.engine_bin.map(str::to_string),
        ..Facts::default()
    }
}

/// The parsed live input for `cases`, built the way the server builds it.
/// Cold models are booked and the start-up registry is reported, with
/// failed slots for refusals and ready slots for the rest, then
/// `live_snapshot` + `metrics_input_json` + `MetricsInput::from_json`.
/// The static facts are the provisional records that
/// `checked_books_with_probe` writes before `check_model`.
async fn live_input(cases: &[LiveCase]) -> MetricsInput {
    let mut setup = Setup::new(Config::default());
    let mut ids: Vec<(ModelId, String)> = Vec::new();
    let mut facts: BTreeMap<ModelId, Facts> = BTreeMap::new();
    for case in cases {
        let (model, _replica) = setup.model(case.name, 0, Vec::new());
        ids.push((model, case.name.to_string()));
        facts.insert(model, facts_for(case));
    }
    let registry = setup.startup_for(
        ids.iter()
            .map(|(model, name)| (*model, SlotEntry::new(name.clone(), "model.gguf", 0))),
    );
    let handle = setup.spawn_with_registry(registry, BTreeMap::new(), None, Hooks::logging());
    let ctl = handle.registry();
    for (index, case) in cases.iter().enumerate() {
        match case.slot_error {
            Some(why) => ctl
                .failed(index, why.to_string())
                .expect("the refusal reaches the actor"),
            None => ctl
                .ready(index, Checked::served(case.name.to_string()))
                .expect("the ready reaches the actor"),
        }
    }
    ctl.finish().expect("the finish reaches the actor");
    let startup = handle.startup().expect("the router carries a start-up registry");
    for _ in 0..500 {
        if startup
            .borrow()
            .slots
            .iter()
            .all(|slot| slot.state != SlotState::Starting)
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let engine_facts = EngineFacts::from_fn(move |model| facts.get(&model).cloned());
    let totals = TotalsRegistry::default();
    let handles = LiveHandles {
        router: &handle,
        models: &ids,
        facts: &engine_facts,
        created: 0,
        startup: Some(&startup),
        totals: &totals,
        telemetry: None,
    };
    let (value, floats) = metrics_input_json(&live_snapshot(&handles).await);
    match MetricsInput::from_json(
        &value,
        &floats.iter().map(|(p, f)| (p.as_str(), *f)).collect::<Vec<_>>(),
    ) {
        Ok(input) => input,
        Err(e) => panic!("the live input does not parse: {e}"),
    }
}

#[tokio::test]
async fn refused_basalt_model_shows_boot_failed_through_the_live_writer() {
    let input = live_input(&[
        LiveCase {
            name: "model-a",
            backend: "basalt",
            engine_bin: Some("/opt/engine/basalt"),
            slot_error: Some("engine died before READY"),
        },
        LiveCase {
            name: "model-b",
            backend: "basalt",
            engine_bin: Some("/opt/engine/basalt"),
            slot_error: None,
        },
    ])
    .await;
    assert_eq!(
        rollback_signals(&input),
        json!([{ "model": "model-a", "reason": "boot_failed",
                 "detail": "engine died before READY", "engine_bin": "/opt/engine/basalt" }]),
        "only the refused model signals"
    );
    let doc = match assemble_metrics(&input, "model-b", MetricsQuery::default()) {
        Ok(doc) => doc.value,
        Err(e) => panic!("the assembly of model-b failed: {e:?}"),
    };
    assert_eq!(
        doc["rollback_signals"],
        json!([{ "model": "model-a", "reason": "boot_failed",
                 "detail": "engine died before READY", "engine_bin": "/opt/engine/basalt" }]),
        "the list is global: model-b's answer carries model-a's entry"
    );
}

#[tokio::test]
async fn refused_basalt_without_engine_bin_shows_boot_failed_with_null_engine_bin() {
    let input = live_input(&[LiveCase {
        name: "model-a",
        backend: "basalt",
        engine_bin: None,
        slot_error: Some("a Basalt model needs an engine binary"),
    }])
    .await;
    assert_eq!(
        rollback_signals(&input),
        json!([{ "model": "model-a", "reason": "boot_failed",
                 "detail": "a Basalt model needs an engine binary", "engine_bin": null }]),
        "backend alone marks it Basalt"
    );
}

#[tokio::test]
async fn refused_non_basalt_model_shows_no_rollback_signal() {
    let input = live_input(&[LiveCase {
        name: "model-a",
        backend: "openai_child",
        engine_bin: None,
        slot_error: Some("child exited"),
    }])
    .await;
    assert_eq!(rollback_signals(&input), json!([]));
}

// --- the /v1/rollback_signals route ---

#[tokio::test]
async fn all_models_refused_rollback_signals_200_while_metrics_503() {
    let server = TestServer::start_startup(&[("model-a", "model-a.gguf"), ("model-b", "model-b.gguf")], |cfg| {
        cfg.engine_facts = EngineFacts::from_fn(|_| {
            Some(Facts {
                engine: "basalt".to_string(),
                engine_bin: Some("/opt/engine/basalt".to_string()),
                ..Facts::default()
            })
        });
    })
    .await
    .expect("the server boots");
    let ctl = server.registry();
    ctl.failed(0, "no engine binary")
        .expect("the refusal reaches the actor");
    ctl.failed(1, "engine died before READY")
        .expect("the refusal reaches the actor");
    ctl.abort("no model passed").expect("the abort reaches the actor");
    let mut body = Value::Null;
    for _ in 0..500 {
        let (status, got) = server.get_json("/v1/rollback_signals").await;
        if status == 200
            && got
                .get("rollback_signals")
                .and_then(Value::as_array)
                .is_some_and(|entries| entries.len() == 2)
        {
            body = got;
            break;
        }
        body = got;
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        body,
        json!({"rollback_signals": [
            { "model": "model-a", "reason": "boot_failed", "detail": "no engine binary", "engine_bin": "/opt/engine/basalt" },
            { "model": "model-b", "reason": "boot_failed", "detail": "engine died before READY", "engine_bin": "/opt/engine/basalt" }
        ]}),
        "the route answers 200 with every refused model"
    );
    let (status, _body) = server.get_json("/metrics").await;
    assert_eq!(status, 503, "no model is shown, so /metrics keeps its start-up 503");
}

#[tokio::test]
async fn rollback_signals_route_answers_200_during_startup() {
    let server = TestServer::start_startup(&[("model-a", "model-a.gguf")], |_| {})
        .await
        .expect("the server boots");
    let (status, body) = server.get_json("/v1/rollback_signals").await;
    assert_eq!(status, 200);
    assert_eq!(body, json!({"rollback_signals": []}));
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
