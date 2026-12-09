//! LD0 fix 2: the refusals a generation route answers **before** its engine is
//! asked, rendered by the route's own [`Format`].
//!
//! `routes::turn`'s `generate` answers two refusals of its own: a `Join` the
//! router refused (`Reply::Failed`/`Reply::Error`, carrying an `Outcome`) and a
//! command that never reached the actor. Both used to be rendered by
//! `routes::body`'s `outcome_response` and `router_error_response`, which write
//! `OpenAI`'s `err_body` for every format - so a lane D route's collected
//! refusal went out in another API's words. They are built as data here and
//! rendered by the format the request named, with the `Retry-After` an `Outcome`
//! carries kept (`flowtilla_api::errors::retry_after_secs`, through
//! `routes::body::refusal_answer`, the one place the header goes on).
//!
//! This file is the **byte guard** for the two `OpenAI` routes: the same rig as
//! `tests/refusals.rs` - two cold models, one the room check refuses for RAM and
//! one the outside reading has nowhere to place - driven through the real app
//! with axum's tower `oneshot` (reqwest is banned here), collected, and compared
//! byte for byte. `routes::turn`'s `writer_tests` is the half that proves a
//! format of another API answers the same refusal in its own words, because
//! `Format` is `pub(super)` and the route table mounts no test route.
//!
//! A refusal that lands after a stream's headers went out is not here: it rides
//! the writer, and `tests/turn_ld0_snapshot.rs` and `tests/mutants_m4.rs` pin
//! that path.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::Request;
use axum::http::{header, HeaderMap, Method};
use axum::Router;
use flowtilla_hw::hardware::{CardReading, GpuProcess, Snapshot};
use flowtilla_router::api::{
    Config, Hooks, ModelId, ReplicaBackend, ReplicaId, RouterHandle, Setup, RAM_FLOOR_DEFAULT_MIB,
};
use flowtilla_server::routes::{app, ServerConfig};
use flowtilla_server::testing::fake_backend;
use serde_json::{json, Value};
use tower::ServiceExt;

/// The need a previous start measured for A (R4.1's scalar, R4.3's memory): the
/// figure the room check reads at S1 step 7 and refuses on.
const NEED_MIB: u64 = 60_000;
/// The machine's available RAM, under the floor: the reading the refusal is
/// decided on (R4.6 step 5).
const AVAILABLE_MIB: u64 = 1_000;
/// The outside process holding C's card, over `Config::outside_mib` (R1.1(b):
/// the default 4096, judged strictly over).
const OUTSIDE_PID: u32 = 777;
const OUTSIDE_HELD_MIB: u64 = 8_000;

/// One card of the machine, as NVML reads it: `processes` are the jobs holding
/// it that the router did not start.
fn card(index: u32, processes: Vec<GpuProcess>) -> CardReading {
    CardReading {
        nvml_index: index,
        cuda_index: Some(index),
        total_mib: Some(16_384),
        free_mib: Some(12_000),
        processes: Some(processes),
    }
}

/// A two-card machine reading with `AVAILABLE_MIB` available: card 0 free, card
/// 1 held by the outside process (R1.1(b) takes the card from the model whose
/// only card it is).
fn reading() -> Snapshot {
    Snapshot {
        taken_at: Instant::now(),
        cards: vec![
            card(0, Vec::new()),
            card(
                1,
                vec![GpuProcess {
                    pid: OUTSIDE_PID,
                    used_mib: Some(OUTSIDE_HELD_MIB),
                }],
            ),
        ],
        available_ram_mib: Some(AVAILABLE_MIB),
    }
}

/// The refusal server of `tests/refusals.rs`, unchanged: two cold models - A on
/// the free card carrying the need a previous start measured, C the placed model
/// whose only card the outside process holds - and the reading of [`reading`]
/// sent before the first request. The handle is kept so the actor lives as long
/// as the test.
fn refusal_server() -> (RouterHandle, Router) {
    let mut setup = Setup::new(Config::default());
    let mut backends: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> = BTreeMap::new();
    let mut models: Vec<(ModelId, String)> = Vec::new();
    let (a_model, a_replica) = setup.model("A", 0, Vec::new());
    setup.measured_need(a_replica, NEED_MIB);
    backends.insert(a_replica, fake_backend("A"));
    models.push((a_model, "A".to_string()));
    let placement = setup.placement(0, Some(BTreeSet::from([1_u32])), None);
    let (c_model, c_replica) = setup.model("C", 1, vec![placement]);
    backends.insert(c_replica, fake_backend("C"));
    models.push((c_model, "C".to_string()));
    let handle = setup.spawn(backends, None, Hooks::logging());
    handle.hw(reading()).expect("the reading reaches the actor");
    let cfg = ServerConfig {
        models,
        card_count: 2,
        control_wait: Duration::from_secs(5),
        ..ServerConfig::default()
    };
    let app = app(handle.clone(), cfg);
    (handle, app)
}

/// One `POST` through the app as an answer: the status, the two headers a
/// refusal's rule is read from, and the whole body as it came.
async fn post(app: &Router, path: &str, body: Value) -> (u16, HeaderMap, String) {
    let req = Request::builder()
        .method(Method::POST)
        .uri(format!("http://127.0.0.1{path}"))
        .header(header::HOST, "127.0.0.1")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .expect("the request builds");
    let response = app.clone().oneshot(req).await.expect("the app answers");
    let status = response.status().as_u16();
    let headers = response.headers().clone();
    let bytes = axum::body::to_bytes(response.into_body(), 8 << 20)
        .await
        .expect("the body reads");
    (status, headers, String::from_utf8_lossy(&bytes).to_string())
}

fn retry_after(headers: &HeaderMap) -> Option<String> {
    headers
        .get(header::RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .map(String::from)
}

/// `OpenAI`'s error body: the one writer `flowtilla-api`'s `err_body` is, and
/// the bytes a route's `error_body` writes for this API.
fn error_body(message: &str) -> String {
    format!("{{\"error\": {{\"type\": \"server_error\", \"message\": \"{message}\"}}}}")
}

/// The RAM refusal's text: F2's `load_failure` wrapped the figures the room
/// check decided on, and the refusal keeps its type through it (rule R4.10).
fn ram_text() -> String {
    format!(
        "A did not load: A needs {NEED_MIB} MiB of RAM, {AVAILABLE_MIB} MiB available (floor {RAM_FLOOR_DEFAULT_MIB} MiB): not loaded"
    )
}

/// The nowhere refusal's text (rule R1.10): every card the head could use is one
/// the router may not use, named without a retry ask.
fn nowhere_text() -> String {
    format!("C has no card: card 1 held by an outside process (pid {OUTSIDE_PID}, {OUTSIDE_HELD_MIB} MiB)")
}

/// One refusal as it went on the wire: the status, the `Retry-After` the rule is
/// read from, and the whole body byte for byte.
struct Want {
    /// The status line.
    status: u16,
    /// `retry-after`, or `None` where the answer carries none.
    retry_after: Option<&'static str>,
    /// The whole body.
    body: String,
}

/// The two generation routes, each on the two cold models of [`refusal_server`]:
/// A the room check refuses for RAM, C the outside reading has nowhere to place.
fn cases() -> Vec<(&'static str, Value, Want)> {
    vec![
        (
            "/v1/chat/completions",
            json!({"model": "A", "messages": [{"role": "user", "content": "Hi"}]}),
            Want {
                status: 503,
                retry_after: Some("5"),
                body: error_body(&ram_text()),
            },
        ),
        (
            "/v1/completions",
            json!({"model": "A", "prompt": "Hi"}),
            Want {
                status: 503,
                retry_after: Some("5"),
                body: error_body(&ram_text()),
            },
        ),
        (
            "/v1/chat/completions",
            json!({"model": "C", "messages": [{"role": "user", "content": "Hi"}]}),
            Want {
                status: 503,
                retry_after: None,
                body: error_body(&nowhere_text()),
            },
        ),
        (
            "/v1/completions",
            json!({"model": "C", "prompt": "Hi"}),
            Want {
                status: 503,
                retry_after: None,
                body: error_body(&nowhere_text()),
            },
        ),
    ]
}

///
/// A collected request the router refuses answers with the route's own
/// `error_body` bytes, its status, and the `Retry-After` the `Outcome` carries:
/// the RAM refusal of rule R4.10 with its header, and the bare 503 beside it.
/// These are the bytes `routes::body`'s `outcome_response` used to write for
/// every format; the route's format writes them now, and for `OpenAI` they are
/// the same bytes.
#[tokio::test]
async fn a_collected_refusal_of_the_router_answers_with_the_routes_error_body() {
    let (_handle, app) = refusal_server();
    for (route, body, want) in cases() {
        let (status, headers, text) = post(&app, route, body.clone()).await;
        let at = format!("{route} model={}", body["model"]);
        assert_eq!(status, want.status, "{at}: the status: {text}");
        assert_eq!(
            retry_after(&headers).as_deref(),
            want.retry_after,
            "{at}: the retry-after: {text}"
        );
        assert_eq!(text, want.body, "{at}: the body");
    }
}
