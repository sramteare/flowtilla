//! The refusal answers on the live HTTP surface: rule R4.10's header and the
//! bare 503s beside it. A load refused for RAM (the `RamShort` the room check
//! raises, R4.6 step 5) answers 503 with `Retry-After: 5` and the Python's
//! text, and every other refusal - the quick 503 of `_nowhere` (R1.10) among
//! them - answers its 503 bare (`serve/handler.py` 845-853, rule R4.10).
//!
//! The rig is `TestServer`'s own - the actor over the `Core`, the app over the
//! handle, axum's tower `oneshot` for the requests (reqwest is banned here) -
//! assembled here because a refusal needs the three seams `TestServer` does not
//! hand a test: a model whose need a previous start measured (the `Core` it
//! builds starts every model unmeasured, and nothing on the wire measures one),
//! a machine reading under the floor, and the answer's header map on a POST (its
//! `post_json` reads the body alone). The engines are the `FakeBackend`s of
//! `flowtilla_server::testing`; neither is ever started - A is refused before
//! its engine start goes out, C before the load reaches one.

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
use axum::http::{header, HeaderMap, Method, StatusCode};
use axum::Router;
use flowtilla_hw::hardware::{CardReading, GpuProcess, Snapshot};
use flowtilla_router::actor::{Hooks, ReplicaBackend, Router as RouterActor, RouterHandle};
use flowtilla_router::bounds::RAM_FLOOR_DEFAULT_MIB;
use flowtilla_router::core::state::{Config, Core, Model, Placement, Replica};
use flowtilla_router::core::types::{ModelId, Need, PlacementId, ReplicaId, ReplicaState};
use flowtilla_router::ram;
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

/// A cold model on `card`, the state a load starts from: its engine down,
/// nothing measured, its placements as given (the start-up registry's own shape,
/// `Model::new`).
fn cold_model(core: &mut Core, name: &str, card: u32, placements: Vec<PlacementId>) -> (ModelId, ReplicaId) {
    let model = core.next_model();
    let replica = core.next_replica();
    core.replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Cold,
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: Some(BTreeSet::from([card])),
        },
    );
    core.models
        .insert(model, Model::new(name.to_string(), vec![replica], placements));
    (model, replica)
}

/// The refusal server: the `TestServer` rig over a `Core` of two cold models -
/// A on the free card carrying the need a previous start measured, C the placed
/// model whose only card the outside process holds - and the reading of
/// [`reading`] sent before the first request, as the `TestServer` sends its own.
/// Returns the handle (kept so the actor lives as long as the test) and the app.
fn refusal_server() -> (RouterHandle, Router) {
    let mut core = Core::new(Config::default());
    let mut backends: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> = BTreeMap::new();
    let mut models: Vec<(ModelId, String)> = Vec::new();
    // A: the load the room check refuses - the need a previous start measured
    // (R4.3's remembering through the core's own door), which is what makes it
    // refuse instead of proceeding on an unmeasured model.
    let (a_model, a_replica) = cold_model(&mut core, "A", 0, Vec::new());
    ram::on_load_measured(&mut core, a_replica, Some(NEED_MIB));
    backends.insert(a_replica, fake_backend("A"));
    models.push((a_model, "A".to_string()));
    // C: one placement on the held card - the outside reading judges placed
    // models only (R1.10, FIX-12 G), so C is the model `_nowhere` refuses.
    let placement = core.next_placement();
    core.placements.insert(
        placement,
        Placement {
            group: 0,
            cards: Some(BTreeSet::from([1_u32])),
            gpu_mode: None,
        },
    );
    let (c_model, c_replica) = cold_model(&mut core, "C", 1, vec![placement]);
    backends.insert(c_replica, fake_backend("C"));
    models.push((c_model, "C".to_string()));
    let handle = RouterActor::spawn(core, backends, None, Hooks::logging());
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

/// One `POST /v1/load` through the app, as `TestServer` drives its own: the
/// exact request bytes a socket client sends, less hyper's framing - and the
/// answer's header map, because a refusal's `Retry-After` is part of the rule
/// and only the header map can say it stands.
async fn load(app: &Router, model: &str) -> (u16, Value, HeaderMap) {
    let req = Request::builder()
        .method(Method::POST)
        .uri("http://127.0.0.1/v1/load")
        .header(header::HOST, "127.0.0.1")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(json!({"model": model}).to_string()))
        .expect("the request builds");
    let response = app.clone().oneshot(req).await.expect("the app answers");
    let status = response.status().as_u16();
    let headers = response.headers().clone();
    let bytes = axum::body::to_bytes(response.into_body(), 8 << 20)
        .await
        .expect("the body reads");
    let text = String::from_utf8_lossy(&bytes).to_string();
    let body = serde_json::from_str::<Value>(&text).unwrap_or_else(|_| Value::String(text));
    (status, body, headers)
}

/// Python: adapted: rule R4.10 over the wire - `handler.py` 845-846 catches
/// `RamShort` before `GpuBusy` and answers `_starting`: 503 `server_error` with
/// `Retry-After` (`serve/startup.py` 16). The refusal keeps its type through F2's
/// `load_failure` (task M-C3b), so the text is the F2-wrapped one the room check
/// decided on: `"<m> did not load: <m> needs {need} MiB of RAM, {avail} MiB
/// available (floor {floor} MiB): not loaded"`. The Python's own request paths
/// are the chat routes (task 6b-2); this is the load route's refusal of the same
/// outcome.
#[tokio::test]
async fn a_load_refused_for_ram_answers_503_with_retry_after() {
    let (_handle, app) = refusal_server();
    let (status, body, headers) = load(&app, "A").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE.as_u16(), "{body}");
    assert_eq!(
        headers.get(header::RETRY_AFTER).and_then(|value| value.to_str().ok()),
        Some("5"),
        "the RAM refusal asks for a retry (rule R4.10): {headers:?}"
    );
    assert_eq!(
        body,
        json!({"error": {"type": "server_error", "message": format!(
            "A did not load: A needs {NEED_MIB} MiB of RAM, {AVAILABLE_MIB} MiB available (floor {RAM_FLOOR_DEFAULT_MIB} MiB): not loaded"
        )}}),
        "{body}"
    );
}

/// Python: adapted: the bare 503s beside it - `handler.py` 847-853 answers every
/// 503 but the `RamShort` without the header, and the quick 503 of `_nowhere`
/// (rule R1.10: every card the head could use is one the router may not use) is
/// named without it (`docs/design.md:209` #7). C's only card is held by an
/// outside process over `outside_mib`, so its load is refused at once and answers
/// 503 with no `Retry-After`.
#[tokio::test]
async fn the_nowhere_refusal_answers_its_503_without_retry_after() {
    let (_handle, app) = refusal_server();
    let (status, body, headers) = load(&app, "C").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE.as_u16(), "{body}");
    assert_eq!(
        headers.get(header::RETRY_AFTER),
        None,
        "a refusal that is not the RAM one carries no Retry-After: {headers:?}"
    );
    assert_eq!(
        body,
        json!({"error": {"type": "server_error", "message": format!(
            "C has no card: card 1 held by an outside process (pid {OUTSIDE_PID}, {OUTSIDE_HELD_MIB} MiB)"
        )}}),
        "{body}"
    );
}
