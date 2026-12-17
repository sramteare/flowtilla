//! TM10 round 2 (lane E): the live `/metrics` wiring over the
//! `telemetry::live_input` seam. The live read ([`live_snapshot`] +
//! [`metrics_input_json`]) plus the pure assembly must answer what the corpus
//! assembly answers for the same state, a booted server's `/metrics` must
//! answer the assembly's JSON dict (and `?model=` for an unknown name is the
//! 404), and the Accept matrix must answer the 0.0.4 text to a stock Prometheus
//! scrape and JSON otherwise.
//!
//! The state every test pins: one model, loaded, idle, no requests - the state
//! [`TestServer::start`] leaves - whose corpus shape is the idle service of
//! `tests/data/metrics_tm10/01-idle.json` with the history, the INFO words and
//! the telemetry taken away (the sources this round does not have: the section
//! docs of `live_input`'s read list them).
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::sync::mpsc::sync_channel;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::Request;
use axum::http::{header, Method, StatusCode};
use flowtilla_engine::fake::{FakeBackend, FakeSlots};
use flowtilla_router::api::{Config, Hooks, ReplicaBackend, ReplicaId, RouterHandle, Setup};
use flowtilla_server::routes::ServerConfig;
use flowtilla_server::telemetry::assemble::{assemble_metrics, MetricsInput, MetricsQuery};
use flowtilla_server::telemetry::live_input::{live_snapshot, metrics_input_json, LiveHandles, TotalsRegistry};
use flowtilla_server::telemetry::prom::CONTENT_TYPE;
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};

/// The start every test server carries: the corpus's own, so the accounting's
/// `started_at` and the model rows' `created` are the pinned figure.
const CREATED: u64 = 1_765_324_800;

/// The corpus-shaped input of the pinned state: model-a loaded, idle, no
/// requests, no INFO, no telemetry, the empty Prometheus snapshot. `created`
/// is the server's start; the rest is what the live read takes for the state.
fn corpus_input(created: u64) -> Value {
    let empty_hist = || {
        json!({"ttft": [[], [0], 0.0, 0], "e2e": [[], [0], 0.0, 0], "tpot": [[], [0], 0.0, 0],
              "finished": {}, "drafts_offered": 0, "drafts_accepted": 0})
    };
    json!({
        "now": 1_765_411_200.0,
        "services": [{
            "model": "model-a",
            "status": {"busy": false, "queued": 0},
            "live_reqs": [],
            "history": [],
            "accounting": {
                "started_at": created,
                "requests_done": 0,
                "totals": {"prompt": 0, "reused": 0, "written": 0, "prompt_ms": 0.0, "decode_ms": 0.0},
                "cost_input_per_million": null,
                "cost_output_per_million": null,
                "cost_cache_write_per_million": null,
                "cost_cache_hit_per_million": null
            },
            "loading": false,
            "loaded": true,
            "asleep": false,
            "slot_stats": {"total": 1, "active": 0, "queue_depth": 0},
            "slot_table": [[], []],
            "load_progress": null,
            "tok_s": 0.0,
            "engine": {"max_context": 0, "known_ctx": 0, "gen": 1, "info": {},
                       "prefill_tok_s_mean": null, "conversation": {}, "conversation_totals": null},
            "telemetry": null,
            "prom": empty_hist(),
            "gpu_index": 0
        }],
        "router": {"pools": {}, "replicas": [], "queue": [], "swap": null, "errors": {},
                   "created": created}
    })
}

/// The assembly's JSON text of the pinned state, for the model named.
fn assembly_text(created: u64, model: &str) -> String {
    let input = match MetricsInput::from_json(&corpus_input(created), &[]) {
        Ok(input) => input,
        Err(e) => panic!("the corpus input does not parse: {e}"),
    };
    match assemble_metrics(&input, model, MetricsQuery::default()) {
        Ok(json) => json.to_text(),
        Err(e) => panic!("the assembly failed: {e:?}"),
    }
}

/// The bare router of the pinned state, without the HTTP app: the seam's own
/// reads, the `TestServer`'s setup less the listener.
fn pinned_router() -> (RouterHandle, ServerConfig) {
    router_over(FakeBackend::builder("model-a").build())
}

/// The bare router over ONE scripted engine: the `TestServer`'s setup less the
/// listener, the resident model `model-a` with the test's own backend, so the
/// live read's engine read goes to it (B5).
fn router_over(backend: FakeBackend) -> (RouterHandle, ServerConfig) {
    let mut setup = Setup::new(Config::default());
    let (model, replica, _generation) = setup.resident("model-a", 0, 10_000);
    let mut backends: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> = BTreeMap::new();
    backends.insert(replica, Arc::new(backend));
    let handle = setup.spawn(backends, None, Hooks::logging());
    let cfg = ServerConfig {
        models: vec![(model, "model-a".to_string())],
        created: CREATED,
        control_wait: Duration::from_millis(250),
        ..ServerConfig::default()
    };
    (handle, cfg)
}

/// (a) The live read plus the assembly equals the corpus assembly for the same
/// state: the seam's input and the hand-written corpus input of the state
/// assemble to the same Python `json.dumps` text, byte for byte.
#[tokio::test]
async fn the_live_read_and_the_corpus_assembly_agree_on_the_same_state() {
    let (handle, cfg) = pinned_router();
    // No start-up wired the books for a bare router: the inert registry is the
    // corpus's "no totals attribute" value, the route's own fallback.
    let totals = TotalsRegistry::default();
    let handles = LiveHandles {
        router: &handle,
        models: &cfg.models,
        facts: &cfg.engine_facts,
        created: cfg.created,
        startup: None,
        totals: &totals,
        telemetry: None,
    };
    let (value, floats) = metrics_input_json(&live_snapshot(&handles).await);
    let input = match MetricsInput::from_json(
        &value,
        &floats.iter().map(|(p, f)| (p.as_str(), *f)).collect::<Vec<_>>(),
    ) {
        Ok(input) => input,
        Err(e) => panic!("the live input does not parse: {e}"),
    };
    let live = match assemble_metrics(&input, "model-a", MetricsQuery::default()) {
        Ok(json) => json,
        Err(e) => panic!("the assembly of the live input failed: {e:?}"),
    };
    assert_eq!(
        live.to_text(),
        assembly_text(CREATED, "model-a"),
        "the live state and the corpus input of the same state must assemble alike"
    );
}

/// The booted server's answer: status, content type and the raw body text.
struct Scrape {
    status: u16,
    content_type: Option<String>,
    text: String,
}

/// One GET of a booted server, its answer unread: the body is compared as the
/// raw text the route answers, not as parsed JSON.
async fn scrape(server: &TestServer, path: &str, accept: Option<&str>) -> Scrape {
    let host = server.url().trim_start_matches("http://").to_string();
    let mut builder = Request::builder()
        .method(Method::GET)
        .uri(format!("{}{}", server.url(), path))
        .header(header::HOST, host);
    if let Some(accept) = accept {
        builder = builder.header(header::ACCEPT, accept);
    }
    let request: Request = builder.body(Body::empty()).expect("the request builds");
    let response = server.response(request).await;
    let status = response.status().as_u16();
    let content_type = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_string);
    let bytes = axum::body::to_bytes(response.into_body(), 8 << 20)
        .await
        .expect("the body reads");
    Scrape {
        status,
        content_type,
        text: String::from_utf8_lossy(&bytes).into_owned(),
    }
}

/// (b) A booted server's `/metrics` answers the JSON dict the assembly
/// produces - the named model and the shown model alike - and `?model=` for an
/// unknown name is the 404.
#[tokio::test]
async fn a_booted_server_answers_the_assembly_and_an_unknown_model_is_404() {
    let server = TestServer::start_with(&["model-a"], vec![fake_backend("model-a")], |cfg| {
        cfg.created = CREATED;
    })
    .await
    .expect("the server boots");

    let plain = scrape(&server, "/metrics", None).await;
    assert_eq!(
        plain.status,
        StatusCode::OK.as_u16(),
        "the plain scrape is 200: {}",
        plain.text
    );
    assert_eq!(
        plain.content_type.as_deref(),
        Some("application/json"),
        "the JSON branch answers application/json"
    );
    assert_eq!(
        plain.text,
        assembly_text(CREATED, "model-a"),
        "the plain scrape is the assembly's dict for the shown model"
    );

    let named = scrape(&server, "/metrics?model=model-a", None).await;
    assert_eq!(named.status, StatusCode::OK.as_u16());
    assert_eq!(
        named.text, plain.text,
        "the named model and the shown model answer alike"
    );

    let unknown = scrape(&server, "/metrics?model=nope", None).await;
    assert_eq!(
        unknown.status,
        StatusCode::NOT_FOUND.as_u16(),
        "an unknown name is the 404"
    );
}

/// A 0.0.4 exposition line as the reference writes it: a HELP or a TYPE
/// comment, or a sample - the name (labels stripped) then the value, the value
/// the last token and parseable as Python's float text (the bare `NaN`,
/// `Infinity`, `-Infinity` included).
fn parses_as_prometheus(text: &str) -> bool {
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(&value) = tokens.last() else {
            return false;
        };
        let finite =
            value.parse::<f64>().is_ok() || matches!(value, "NaN" | "+Inf" | "-Inf" | "Infinity" | "-Infinity");
        if !finite {
            return false;
        }
        let bare = tokens[0].split(['{', ' ']).next().unwrap_or("");
        if bare.is_empty() || !bare.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':') {
            return false;
        }
    }
    true
}

/// (c) The Accept matrix: a plain `/metrics` with a stock Prometheus Accept
/// header answers the 0.0.4 text that parses; JSON otherwise - and `?format=`
/// names the format the way `wants_prometheus` reads it.
#[tokio::test]
async fn the_accept_matrix_answers_prometheus_text_or_json() {
    let server = TestServer::start_with(&["model-a"], vec![fake_backend("model-a")], |cfg| {
        cfg.created = CREATED;
    })
    .await
    .expect("the server boots");

    // The two scrape headers a stock Prometheus sends, verbatim (the corpus's
    // accept.json rows, as Prometheus 2.53 and 3.5 send them).
    let prom2 = "application/openmetrics-text;version=1.0.0;q=0.5,application/openmetrics-text;version=0.0.1;q=0.4,text/plain;version=0.0.4;q=0.3,*/*;q=0.2";
    let prom3 = "application/openmetrics-text;version=1.0.0;escaping=allow-utf-8;q=0.6,application/openmetrics-text;version=0.0.1;q=0.5,text/plain;version=1.0.0;escaping=allow-utf-8;q=0.4,text/plain;version=0.0.4;q=0.3,*/*;q=0.2";

    for accept in [None, Some("application/json"), Some("text/html")] {
        let answer = scrape(&server, "/metrics", accept).await;
        assert_eq!(answer.status, StatusCode::OK.as_u16(), "accept {accept:?} is 200");
        assert_eq!(
            answer.content_type.as_deref(),
            Some("application/json"),
            "accept {accept:?} answers JSON"
        );
        assert!(
            serde_json::from_str::<Value>(&answer.text).is_ok(),
            "the JSON answer parses"
        );
    }

    for accept in [
        Some(prom2),
        Some(prom3),
        Some("text/plain"),
        Some("application/openmetrics-text"),
    ] {
        let answer = scrape(&server, "/metrics", accept).await;
        assert_eq!(answer.status, StatusCode::OK.as_u16(), "accept {accept:?} is 200");
        assert_eq!(
            answer.content_type.as_deref(),
            Some(CONTENT_TYPE),
            "the Prometheus branch answers the 0.0.4 content type"
        );
        assert!(
            parses_as_prometheus(&answer.text),
            "the exposition parses as 0.0.4: {}",
            answer.text
        );
        assert!(
            answer.text.contains("basalt_"),
            "the exposition carries the families: {}",
            answer.text
        );
    }

    // `?format=` names the format over the Accept header.
    let forced = scrape(&server, "/metrics?format=prometheus", None).await;
    assert_eq!(forced.status, StatusCode::OK.as_u16());
    assert_eq!(forced.content_type.as_deref(), Some(CONTENT_TYPE));
    assert!(parses_as_prometheus(&forced.text));
}

// ---------------------------------------------------------------------------
// B5: the slot table read of a replica with no standing engine. The live read
// asks EVERY configured model's engine for its slot table, loaded or not; a
// cold, loading or exited engine's session answers `EngineError::Died`
// (NOT_SENT), the state Python answers with `[]` and no warning (`slot_view`,
// basalt @ 0db0a4faa `serve/engine/process.py` 1941, 2008; `Service.metrics`
// reads `ProcessEngine.queue_depth`, a plain 0 while no engine runs). The read
// stands its empty figures silently for Died, and still warns for a real
// failure - these two tests pin both halves.
// ---------------------------------------------------------------------------

/// A `tracing_subscriber::fmt` writer that forwards every slice over a sync
/// channel, so a test reads the captured lines back (the workspace's answer to
/// shared-memory locks: channels, the way `main.rs`'s own test capture and
/// `tests/logs_tm6_layer.rs` do). The capacity is one no scrape fills, so
/// `try_send` always lands.
#[derive(Clone)]
struct Capture(std::sync::mpsc::SyncSender<Vec<u8>>);

impl std::io::Write for Capture {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0
            .try_send(buf.to_vec())
            .map_err(|_| std::io::Error::other("the capture channel is full or closed"))?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl tracing_subscriber::fmt::MakeWriter<'_> for Capture {
    type Writer = Capture;

    fn make_writer(&self) -> Capture {
        self.clone()
    }
}

/// The live snapshot's input over the bare router, with every line the read
/// logged captured: `(input, captured text)`.
///
/// The capture subscriber is set as THIS thread's default for the helper's
/// lifetime (`tracing::subscriber::set_default`): the current-thread test
/// runtime polls every task - the read and the router actor - on this thread,
/// so every line the scrape logs is the capture's, and nothing sleeps.
async fn live_input_over(handle: &RouterHandle, cfg: &ServerConfig) -> (Value, String) {
    let (tx, rx) = sync_channel::<Vec<u8>>(4096);
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(Capture(tx))
        .finish();
    let totals = TotalsRegistry::default();
    let handles = LiveHandles {
        router: handle,
        models: &cfg.models,
        facts: &cfg.engine_facts,
        created: cfg.created,
        startup: None,
        totals: &totals,
        telemetry: None,
    };
    let guard = tracing::subscriber::set_default(subscriber);
    let (value, _floats) = metrics_input_json(&live_snapshot(&handles).await);
    drop(guard);
    let mut bytes = Vec::new();
    while let Ok(chunk) = rx.try_recv() {
        bytes.extend_from_slice(&chunk);
    }
    (value, String::from_utf8_lossy(&bytes).into_owned())
}

/// (B5, the quiet half) A replica whose engine has no standing session: the
/// slot table read answers `Died` (the cold/loading/exited state every
/// configured model's scrape reads), and the read stands its empty figures -
/// the queue depth 0 and the empty rows - WITHOUT a warning, as Python's
/// `slot_view` answers `[]` when no engine stands.
#[tokio::test]
async fn a_replica_with_no_standing_engine_reads_silently_and_stands_empty() {
    let backend = FakeBackend::builder("model-a")
        .slots_answer(FakeSlots::Died(
            "the engine is unavailable; this request was not sent".to_string(),
        ))
        .build();
    let (handle, cfg) = router_over(backend);
    let (input, logged) = live_input_over(&handle, &cfg).await;
    let service = &input["services"][0];
    assert_eq!(
        service["slot_stats"]["queue_depth"],
        Value::from(0),
        "the gone engine's queue depth stands 0, as Python's idle figure"
    );
    assert_eq!(
        service["slot_table"],
        json!([[], []]),
        "the gone engine's slot table stands empty"
    );
    assert!(
        !logged.contains("the engine's slot table read failed"),
        "a Died slot table read is the ordinary no-engine answer, never a warning:\n{logged}"
    );
}

/// (B5, the loud half) A real slot table failure: the engine is alive and
/// answers the read with `Failed`, and the read still warns - the scrape
/// degrades over figures, but a real failure stays visible - and stands the
/// same empty figures.
#[tokio::test]
async fn a_real_slot_table_failure_still_warns() {
    let backend = FakeBackend::builder("model-a")
        .slots_answer(FakeSlots::Fail("the board refused the read".to_string()))
        .build();
    let (handle, cfg) = router_over(backend);
    let (input, logged) = live_input_over(&handle, &cfg).await;
    assert!(
        logged.contains("the engine's slot table read failed"),
        "a Failed slot table read still warns:\n{logged}"
    );
    assert_eq!(
        input["services"][0]["slot_stats"]["queue_depth"],
        Value::from(0),
        "the failed read still stands the empty figure"
    );
}
