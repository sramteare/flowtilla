//! TM10b-2 (lane E): the finished request's feed into the telemetry hub.
//!
//! The route sends `TelemetryMsg::RequestFinished` where a request ends, and
//! the hub's registry records the model's `PromStats` (basalt @ 0db0a4faa
//! `serve/prometheus.py` 52-66) - the same figures the request's
//! `RequestSummary` carries to the router. These tests drive fake-engine
//! requests through the real route table (the TM10 `TestServer` rig) and read
//! the hub's snapshot:
//!
//! - a finished request updates the hub: the model keyed by its alias, the
//!   `finished` map and the ttft/e2e histograms non-zero, and the router's
//!   `/metrics` reflects the request (the `requests` row, `requests_processing`
//!   - `live.slots.active` - back to 0);
//! - the two-model case keys each request by its own alias - never the engine's
//!   name, never the other model;
//! - OFF (`cfg.live.telemetry` `None`, TM12's switch) sends nothing and
//!   answers exactly as the wired server does;
//! - the feed is READ back: the model's `/metrics` input `prom` moves with a
//!   finished request - the Prometheus branch's figures leave the zero state -
//!   and with telemetry OFF the input still carries the zero snapshot
//!   (`empty_prom`) and the route is unchanged.
//!
//! The hub handles messages on its own thread and the request's end rides the
//! router's report channel, so every hub and `/metrics` read polls with the
//! rigs' bound (600 x 10 ms) rather than reading once.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::Request;
use axum::http::{header, Method, StatusCode};
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::telemetry::{Telemetry, TelemetryHandle};
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};

/// The messages every test sends: one user turn (the chat tests' own).
fn chat(model: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})
}

/// The poll bound of the rigs: both the hub and the router's books land from
/// their own tasks after the answer is out, so a test reads after a poll.
const POLLS: usize = 600;
const STEP: Duration = Duration::from_millis(10);

/// A raised server with the hub wired into `cfg.live.telemetry` - what the ON
/// boot carries (`main.rs` sets it from the telemetry boot; TM12's OFF boot
/// leaves the field at its `None` default).
async fn raised_with_hub(models: &[&str], backends: Vec<Arc<dyn ReplicaBackend>>, hub: TelemetryHandle) -> TestServer {
    let server = TestServer::start_with(models, backends, move |cfg| {
        cfg.live.telemetry = Some(hub.clone());
    })
    .await
    .expect("the server boots");
    server.raise().await.expect("the engines start");
    server
}

/// Wait, bounded, until the hub records a finished request of `model`: the
/// send is enqueued where the request ends, but the hub handles it on its own
/// thread, after the answer is already out.
async fn wait_for_finish(hub: &TelemetryHandle, model: &str) {
    for _ in 0..POLLS {
        let snapshot = hub.snapshot();
        if snapshot
            .models
            .iter()
            .any(|found| found.model == model && !found.stats.finished.is_empty())
        {
            return;
        }
        tokio::time::sleep(STEP).await;
    }
    panic!("the hub never records the finished {model} request");
}

/// Wait, bounded, until the router's `/metrics` carries `count` request rows:
/// the request's end rides the report channel, so its row lands from the
/// actor's own task after the answer is out.
async fn wait_for_requests(server: &TestServer, count: usize) -> Value {
    for _ in 0..POLLS {
        let (status, body) = server.get_json("/metrics").await;
        assert_eq!(status, 200, "the /metrics read is 200: {body}");
        if body["requests"].as_array().is_some_and(|rows| rows.len() >= count) {
            return body;
        }
        tokio::time::sleep(STEP).await;
    }
    panic!("the /metrics never carries {count} request row(s)");
}

/// The raw text of a GET: the Prometheus branch of `/metrics` answers a text
/// body, which the rig's JSON-reading helpers do not carry.
async fn scrape_text(server: &TestServer, path: &str) -> String {
    let host = server.url().trim_start_matches("http://").to_string();
    let request = Request::builder()
        .method(Method::GET)
        .uri(format!("{}{}", server.url(), path))
        .header(header::HOST, host)
        .body(Body::empty())
        .expect("the request builds");
    let response = server.response(request).await;
    assert_eq!(response.status(), StatusCode::OK, "the scrape is 200");
    let bytes = axum::body::to_bytes(response.into_body(), 8 << 20)
        .await
        .expect("the body reads");
    String::from_utf8_lossy(&bytes).into_owned()
}

/// (a) A fake-engine request that finishes updates the hub: after it, the hub
/// snapshot's records for the model are non-zero - the `finished` map carries
/// the request under Python's own word, and the ttft and e2e histograms took
/// their observations. The tpot histogram and the two draft counters stay at
/// zero: the fake reports no timings and no drafts (the zeros of
/// `Usage`/`Timings` stand for unmeasured), so an engine that reports them
/// (IR-12/TM9) is what would feed them. The router's `/metrics` reflects the
/// finished request: its `requests` row carries the end, and
/// `requests_processing` - llm-stats' live counter, `live.slots.active` - is
/// back to 0.
#[tokio::test]
async fn a_finished_request_feeds_the_hub() {
    let (hub, thread) = Telemetry::start(16);
    let server = raised_with_hub(&["model-a"], vec![fake_backend("model-a")], hub.clone()).await;
    let (status, body) = server.post("/v1/chat/completions", chat("model-a")).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["choices"][0]["finish_reason"], "stop", "{body}");

    wait_for_finish(&hub, "model-a").await;
    let snapshot = hub.snapshot();
    assert_eq!(snapshot.models.len(), 1, "the hub holds one model");
    let model = &snapshot.models[0];
    assert_eq!(model.model, "model-a", "the hub keys the model by its alias");
    assert_eq!(
        model.stats.finished,
        vec![("stop".to_string(), 1_u64)],
        "the finished map carries the request under Python's word"
    );
    assert!(
        model.stats.ttft.count >= 1,
        "the ttft histogram took the request (count {})",
        model.stats.ttft.count
    );
    assert!(
        model.stats.e2e.count >= 1,
        "the e2e histogram took the request (count {})",
        model.stats.e2e.count
    );
    assert_eq!(
        model.stats.tpot.count, 0,
        "the fake reports no timings: no tpot observation"
    );
    assert_eq!(model.stats.drafts_offered, 0, "the fake offers no drafts");
    assert_eq!(model.stats.drafts_accepted, 0, "the fake accepts no drafts");
    assert_eq!(snapshot.dropped, 0, "the send was taken");

    let metrics = wait_for_requests(&server, 1).await;
    let row = &metrics["requests"][0];
    assert_eq!(row["finish"], "stop", "the row carries the end: {row}");
    assert_eq!(
        row["path"], "/v1/chat/completions",
        "the row is the chat request: {row}"
    );
    assert!(
        row["output_tokens"].as_u64().is_some_and(|n| n > 0),
        "the row carries the reply's tokens: {row}"
    );
    assert_eq!(
        metrics["live"]["slots"]["active"], 0,
        "requests_processing is back to 0"
    );

    assert!(thread.shutdown(), "the hub thread joins within the bound");
}

/// (b) The model key is the alias: a two-model server keys each finished
/// request by the alias it ran under - the name `/metrics` and llm-stats read -
/// and never by the engine's own name (the fakes here are built under a
/// different name than the alias they serve) and never by the other model.
#[tokio::test]
async fn the_two_model_case_keys_the_hub_by_the_right_alias() {
    let (hub, thread) = Telemetry::start(16);
    let server = raised_with_hub(
        &["alias-a", "alias-b"],
        vec![fake_backend("file-a"), fake_backend("file-b")],
        hub.clone(),
    )
    .await;
    for alias in ["alias-a", "alias-b"] {
        let (status, body) = server.post("/v1/chat/completions", chat(alias)).await;
        assert_eq!(status, 200, "{alias}: {body}");
    }

    wait_for_finish(&hub, "alias-a").await;
    wait_for_finish(&hub, "alias-b").await;
    let snapshot = hub.snapshot();
    let mut names: Vec<&str> = snapshot.models.iter().map(|found| found.model.as_str()).collect();
    names.sort_unstable();
    assert_eq!(
        names,
        ["alias-a", "alias-b"],
        "the hub keys by the aliases, not the engine names"
    );
    for model in &snapshot.models {
        assert_eq!(
            model.stats.finished,
            vec![("stop".to_string(), 1_u64)],
            "the finished request of {}",
            model.model
        );
    }
    assert_eq!(snapshot.dropped, 0, "both sends were taken");

    assert!(thread.shutdown(), "the hub thread joins within the bound");
}

/// The answer with the two figures no two servers share taken out: `created`
/// (the server's start, in whole seconds - two servers start at different
/// instants) and the answer's `id` (each router numbers its own turns).
fn strip(mut body: Value) -> Value {
    let object = body.as_object_mut().expect("the answer is an object");
    object.remove("created");
    object.remove("id");
    body
}

/// (c) OFF: with `cfg.live.telemetry` `None` - TM12's `FLOWTILLA_TELEMETRY`
/// switch's OFF boot - a finished request sends nothing: the hub that runs but
/// is not wired stays at its zero state. And the server answers exactly as the
/// wired one does: the same body, word for word, less the two figures no two
/// servers share.
#[tokio::test]
async fn telemetry_off_sends_nothing_and_answers_as_before() {
    let (off_hub, off_thread) = Telemetry::start(8);
    let (on_hub, on_thread) = Telemetry::start(8);
    // The OFF server: the hub runs, but the config never carries it - the
    // `None` default the OFF boot and the tests leave in place.
    let off = TestServer::start_with(&["model-a"], vec![fake_backend("model-a")], |_| {})
        .await
        .expect("the server boots");
    off.raise().await.expect("the engines start");
    let on = raised_with_hub(&["model-a"], vec![fake_backend("model-a")], on_hub.clone()).await;

    let (off_status, off_body) = off.post("/v1/chat/completions", chat("model-a")).await;
    let (on_status, on_body) = on.post("/v1/chat/completions", chat("model-a")).await;
    assert_eq!(off_status, 200, "{off_body}");
    assert_eq!(on_status, 200, "{on_body}");
    assert_eq!(strip(off_body), strip(on_body), "the wire is the same either way");

    // The ON side's own bookkeeping lands first - its request's end rides the
    // router's report channel, and the send a correct path makes is enqueued
    // before that end - so any send a wrong OFF path made has had its time to
    // reach the OFF hub by then; the OFF hub must still hold nothing.
    wait_for_requests(&on, 1).await;
    let off_snapshot = off_hub.snapshot();
    assert!(
        off_snapshot.models.is_empty(),
        "OFF sends nothing: the hub holds {} model(s)",
        off_snapshot.models.len()
    );
    assert_eq!(off_snapshot.dropped, 0, "OFF sent nothing to drop");

    assert!(off_thread.shutdown(), "the OFF hub thread joins within the bound");
    assert!(on_thread.shutdown(), "the ON hub thread joins within the bound");
}

/// (d) The feed is read back: the model's `/metrics` input `prom` moves with a
/// finished request. The Prometheus branch - the hub's per-model `PromStats`
/// read by the model's alias (basalt @ 0db0a4faa `serve/router.py`
/// `prom_snapshot`, `serve/handler.py` 514-542) - answers the request's
/// figures: the `stop` finished counter and the ttft/e2e histograms' count
/// leave the zero state. Before the request the same scrape answers the zero
/// state: no finished family at all and the histograms at count 0 - the state
/// `empty_prom` stands for.
#[tokio::test]
async fn a_finished_request_moves_the_models_metrics_prom() {
    let (hub, thread) = Telemetry::start(16);
    let server = raised_with_hub(&["model-a"], vec![fake_backend("model-a")], hub.clone()).await;

    let before = scrape_text(&server, "/metrics?format=prometheus").await;
    assert!(
        !before.contains("basalt_requests_finished_total"),
        "before the request the prom stands at the zero state: {before}"
    );
    assert!(
        before.contains("basalt_time_to_first_token_seconds_count{model_name=\"model-a\"} 0"),
        "before the request the ttft histogram stands at count 0: {before}"
    );

    let (status, body) = server.post("/v1/chat/completions", chat("model-a")).await;
    assert_eq!(status, 200, "{body}");
    wait_for_finish(&hub, "model-a").await;

    let after = scrape_text(&server, "/metrics?format=prometheus").await;
    assert!(
        after.contains("basalt_requests_finished_total{model_name=\"model-a\",finished_reason=\"stop\"} 1"),
        "the finished counter carries the request: {after}"
    );
    assert!(
        after.contains("basalt_time_to_first_token_seconds_count{model_name=\"model-a\"} 1"),
        "the ttft histogram took the request: {after}"
    );
    assert!(
        after.contains("basalt_request_duration_seconds_count{model_name=\"model-a\"} 1"),
        "the e2e histogram took the request: {after}"
    );

    assert!(thread.shutdown(), "the hub thread joins within the bound");
}

/// (e) OFF: with `cfg.live.telemetry` `None` - TM12's switch's OFF boot - the
/// `/metrics` input still carries the zero prom snapshot: the route answers
/// the no-feed exposition even after a finished request, the wire unchanged by
/// the feed's round (`empty_prom` stands for the no-hub state, Python's
/// absent-attribute behaviour).
#[tokio::test]
async fn telemetry_off_keeps_the_zero_prom_on_metrics() {
    let off = TestServer::start_with(&["model-a"], vec![fake_backend("model-a")], |_| {})
        .await
        .expect("the server boots");
    off.raise().await.expect("the engines start");

    let (status, body) = off.post("/v1/chat/completions", chat("model-a")).await;
    assert_eq!(status, 200, "{body}");
    // The request's end rides the report channel: its row lands from the
    // actor's own task after the answer is out, and so has had its time.
    wait_for_requests(&off, 1).await;

    let text = scrape_text(&off, "/metrics?format=prometheus").await;
    assert!(
        !text.contains("basalt_requests_finished_total"),
        "OFF keeps the zero prom: the finished family is absent: {text}"
    );
    assert!(
        text.contains("basalt_time_to_first_token_seconds_count{model_name=\"model-a\"} 0"),
        "OFF keeps the zero prom: the ttft histogram stands at count 0: {text}"
    );
}

/// (f) The hub's Prometheus `e2e` duration is the arrival-based, UNROUNDED
/// figure - `ended - arrived`, Python's `now_done - arrived` (basalt @
/// 0db0a4faa `serve/service.py` 2319) - and NOT the record's `duration_s`,
/// which is `round(ended - started, 1)` measured from the prompt's start to the
/// engine (2327). A fake cannot delay a request's start (its `generate` hands
/// back its stream at once, and the router grants a busy single-slot model
/// rather than queueing it), so there is no queued case that would widen the
/// arrival-to-start gap; instead this reads the hub's e2e figure and the
/// record's `duration_s` for the same request and proves the hub carries a
/// different, unrounded number. The record's `duration_s` is a whole tenth of a
/// second - rounding it to a tenth is a fixed point - while the hub's is not;
/// and the two differ, the hub's reading the arrival (which precedes the
/// start) and the record's reading only the start. The plant that fell the
/// hub's `duration_s` back to `summary.duration_s` makes the hub's figure the
/// record's own rounded, started-based one, and fails both assertions here.
#[tokio::test]
async fn the_hub_e2e_duration_is_the_unrounded_arrival_based_figure() {
    let (hub, thread) = Telemetry::start(16);
    let server = raised_with_hub(&["model-a"], vec![fake_backend("model-a")], hub.clone()).await;
    let (status, body) = server.post("/v1/chat/completions", chat("model-a")).await;
    assert_eq!(status, 200, "{body}");

    wait_for_finish(&hub, "model-a").await;
    let snapshot = hub.snapshot();
    assert_eq!(snapshot.models.len(), 1, "the hub holds one model");
    let e2e_sum = snapshot.models[0].stats.e2e.sum;
    assert!(
        snapshot.models[0].stats.e2e.count >= 1,
        "the e2e histogram took the request (count {})",
        snapshot.models[0].stats.e2e.count
    );

    // The record's own `duration_s`: `round(ended - started, 1)` from the
    // prompt's start to the engine - the figure the hub must not carry.
    let metrics = wait_for_requests(&server, 1).await;
    let record_duration = metrics["requests"][0]["duration_s"]
        .as_f64()
        .expect("the row carries the record's duration_s");

    // The hub's figure is unrounded: rounding it to the record's whole tenth of
    // a second does not reproduce it. The record's is such a rounded figure -
    // rounding it again is a fixed point - so this is what the arrival-based
    // feed buys. (`to_bits` compares the figure's exact value without a
    // floating `!=`, which the pedantic lint refuses.)
    let rounded: f64 = format!("{e2e_sum:.1}")
        .parse()
        .expect("the figure rounds to a tenth of a second");
    assert_ne!(
        e2e_sum.to_bits(),
        rounded.to_bits(),
        "the hub's e2e duration is unrounded, not the record's whole tenth: {e2e_sum}"
    );
    // ... and it is a different figure from the record's started-based one: the
    // arrival reads before the prompt's start, so the hub's duration carries the
    // wait the record's figure leaves out.
    assert_ne!(
        e2e_sum.to_bits(),
        record_duration.to_bits(),
        "the hub's e2e duration is the arrival-based figure, not the record's rounded started-based {record_duration}: {e2e_sum}"
    );

    assert!(thread.shutdown(), "the hub thread joins within the bound");
}
