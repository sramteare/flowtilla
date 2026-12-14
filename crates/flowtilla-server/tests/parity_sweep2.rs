//! The task 15c parity sweep of the rows `docs/parity/router.csv` still marked
//! missing that belong to the HTTP surface: `SharingTheGpu`'s load and unload
//! endpoints and what the reads say between them, and the co-resident server's
//! `/slots` standing guard while no model is registered yet. Requests run
//! in-process through axum's tower `oneshot`, as in `tests/routes.rs`; the
//! engine is `flowtilla-engine`'s fake, which counts its starts.
//!
//! ## Deferred, with the reason
//!
//! - Python dropped: tests/test_server.py::SharingTheGpu::test_before_load_runs_first - non-goal (plan §1)
//!   A `Service` hook no flag or config key sets, tests only: the goals list
//!   carries it as a non-goal, so it is not carried.
//! - `tests/test_server.py::SharingTheGpu::test_crashed_vision_sidecar_restarts_for_next_image` -
//!   phase 4 (plan §5): the vision sidecar is the engine's encoder process and
//!   the crash is answered inside `/v1/chat/completions`' media encoding; both
//!   are vision, which beyond the MVP set is the fourth phase.
//! - `tests/test_server.py::SharingTheGpu::test_vision_encoder_unloads_and_starts_first` -
//!   phase 4 (plan §5): the encoder's unload and its restart ahead of the
//!   engine's are the adapter's order over two processes it owns; the vision
//!   sidecar as a whole is the fourth phase.
//! - `tests/test_server.py::RestartWindow::test_context_zero_is_503` - phase 2
//!   (Basalt adapter, the `BasaltBackend` glue of LA4): needs `engine.max_context`
//!   reading 0 between the restart and its `READY` line, which the routes turn
//!   into the starting 503 instead of the prompt's 400; the context figure is
//!   the adapter's read, which lands with LA4.
//! - `tests/test_server.py::RestartWindow::test_failed_restart_keeps_the_known_context` -
//!   phase 2 (Basalt adapter, the `BasaltBackend` glue of LA4):
//!   `engine.known_ctx` is the context the adapter keeps from the last READY
//!   while `max_context` is 0; nothing in the core carries it, and nothing in
//!   the port keeps it across a restart until LA4.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::sync::Arc;

use flowtilla_engine::fake::FakeBackend;
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::testing::TestServer;
use serde_json::json;

/// The `model` row of `/metrics` for the one configured model (rule R5.6: the
/// core's status words - `loaded`, `unloaded`, ... - which is what the
/// Python's `/health` `loaded` figure reads as). The row is the Python's
/// `/v1/models` entry the assembly carries (`Service.model_entry`,
/// serve/service.py 114-124): `models[].id` names the model, `models[].status.
/// value` its word.
async fn model_value(server: &TestServer, name: &str) -> String {
    let (status, body) = server.get_json("/metrics").await;
    assert_eq!(status, 200, "{body}");
    let rows = body["models"].as_array().expect("the model rows");
    let row = rows
        .iter()
        .find(|row| row["id"] == json!(name))
        .unwrap_or_else(|| panic!("no row for {name}: {body}"));
    row["status"]["value"].as_str().unwrap_or_default().to_string()
}

/// Python: tests/test_server.py::SharingTheGpu::test_unload_then_the_next_request_loads
/// adapted: `/unload` ends the engine and answers `{"status": "unloaded"}`, the
/// reads say the model is out (`/health`'s `loaded: false` and the `/v1/models`
/// row's `status.value == "unloaded"` are the same core figure: the `/metrics`
/// row's `value`), the same command again is `{"status": "not loaded"}`, and
/// the next load brings it back - on the fake engine's counter, started exactly
/// once. The Python's half-line `self.chat()` is `/v1/load`: the chat route
/// arrives with task 6b-2, and a load asked by a request is `ensure_loaded`'s
/// same single start.
#[tokio::test]
async fn a_model_that_was_unloaded_loads_again_for_the_next_request() {
    let engine = Arc::new(FakeBackend::builder("A").build());
    let backend: Arc<dyn ReplicaBackend> = engine.clone();
    let server = TestServer::start(&["A"], vec![backend]).await.expect("server");
    assert_eq!(model_value(&server, "A").await, "loaded", "the model starts loaded");

    let (status, body) = server.post("/unload", json!({})).await;
    assert_eq!((status, body.clone()), (200, json!({"status": "unloaded"})), "{body}");
    assert_eq!(engine.unloads(), 1, "the engine was ended once");
    assert_eq!(model_value(&server, "A").await, "unloaded", "the reads say it is out");

    // The same command with nothing loaded is the Python's "not loaded".
    let (status, body) = server.post("/unload", json!({})).await;
    assert_eq!((status, body.clone()), (200, json!({"status": "not loaded"})), "{body}");

    // The next request loads it: one start, and the reads say loaded again.
    let (status, body) = server.post("/v1/load", json!({"model": "A"})).await;
    assert_eq!((status, body.clone()), (200, json!({"status": "loaded"})), "{body}");
    assert_eq!(engine.starts(), 1, "the reload is one start, not two");
    assert_eq!(model_value(&server, "A").await, "loaded", "the model is back");
}

/// Python: tests/test_server.py::SharingTheGpu::test_load_endpoint
/// adapted: `/load` loads the shown model and answers 200 `{"status":
/// "loaded"}`; asked again with the model up it answers the same and starts
/// nothing more (`engine.starts == 1`). The Python reaches that state with
/// `svc.unload()`, which is this server's `/unload`.
#[tokio::test]
async fn the_load_endpoint_loads_the_model_once() {
    let engine = Arc::new(FakeBackend::builder("A").build());
    let backend: Arc<dyn ReplicaBackend> = engine.clone();
    let server = TestServer::start(&["A"], vec![backend]).await.expect("server");
    let (status, body) = server.post("/unload", json!({})).await;
    assert_eq!((status, body.clone()), (200, json!({"status": "unloaded"})), "{body}");

    for _ in 0..2 {
        let (status, body) = server.post("/load", json!({})).await;
        assert_eq!((status, body.clone()), (200, json!({"status": "loaded"})), "{body}");
    }
    assert_eq!(
        engine.starts(),
        1,
        "the second /load found the model up: no second start"
    );
    assert_eq!(model_value(&server, "A").await, "loaded");
}

/// Python: adapted: `tests/test_startup.py::StartingCoResident::test_slots_answers_503_with_retry_after_while_no_model_is_registered`
/// (the `--co-resident` server guards `/slots` exactly like `/health` and
/// `/metrics` while no model is registered: the start-up 503, `Retry-After: 5`
/// and the start-up text - and `?model=` is no way past the guard, because the
/// shown model runs first (rule R5.1)).
#[tokio::test]
async fn the_co_resident_slots_read_answers_the_starting_503() {
    let server = TestServer::start_startup(&[("Alpha", "a.basalt"), ("Beta", "b.basalt")], |cfg| {
        cfg.co_resident = true;
    })
    .await
    .expect("the co-resident server listens before any model exists");
    for path in ["/slots", "/slots?model=Alpha"] {
        let (status, body, headers) = server.get_headers(path).await;
        assert_eq!(status, 503, "{path}: {body}");
        assert_eq!(
            headers.get("retry-after").and_then(|v| v.to_str().ok()),
            Some("5"),
            "{path}: the start-up 503 asks for a retry"
        );
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("starting"),
            "{path}: {body}"
        );
    }
}
