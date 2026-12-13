//! TG1b-2 run (i-b): `GET /slots` shows the router's live requests. A replica's
//! started turns are seated on its rows and every seated row answers the five
//! figures the engine's own slot table cannot carry: `started`, `path`,
//! `max_tokens`, `api` and `model`.
//!
//! Run (ii-c) adds the owner join's two ends: a `/slots` read of an engine
//! table that names its owners reports the engine's row to the router
//! (`slot_seen`), and the record the request leaves carries THAT row - while
//! with no read the record keeps the router's own sticky slot.
//!
//! Python: `slot_table` (basalt @ 0db0a4faa `serve/service.py` 1095-1180) - the
//! no-owner branch's `st["slot"]` (1114-1123), the owner branch's
//! `st["slot"] = owners[thread]` (1113), `st["started"]` (1853, 2327),
//! `st["path"]` (2326), `st["max_tokens"]` (1855), `st["api"]` (1857) and
//! `st["model"]` (1858), over the 23 keys of 1148-1155.
//!
//! Built like `tests/routes.rs`'s `held_slots`: a `FakeBackend` holding its
//! generations on a `Gate` and answering an exact slot table, a server with the
//! engine facts wired, the requests held at the gate and `/slots` read while
//! they stand. The owner rig is the `record_rig` pattern of `routes::turn`'s
//! test module over the same fake engine and gate: the router's `Setup` the
//! test holds, so the record the request leaves is the test's to read.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, UNIX_EPOCH};

use flowtilla_engine::backend::{
    Generation as EngineGeneration, LaunchSpec, LiveFacts, SlotLive, SlotRow, SpawnReport, Spawned,
};
use flowtilla_engine::fake::{FakeBackend, FakeSlots};
use flowtilla_engine::fake_api::Gate;
use flowtilla_hw::hardware::{CardReading, Snapshot};
use flowtilla_router::api::{
    Config, Hooks, ModelId, ReplicaBackend, ReplicaId, Reply, RequestSummary, RouterHandle, Setup, Views,
};
use flowtilla_server::facts::{EngineFacts, Facts};
use flowtilla_server::routes::{app, ServerConfig};
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

/// The wall clock as the route reads a start: unix seconds, unrounded.
fn now_s() -> f64 {
    UNIX_EPOCH.elapsed().map_or(0.0, |since| since.as_secs_f64())
}

/// A wait that answers `true` once `cond` holds, bounded like the read routes'
/// own waits: 300 looks of 10 ms.
async fn wait_for(mut cond: impl FnMut() -> bool) -> bool {
    for _ in 0..300 {
        if cond() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    false
}

/// `count` idle rows of their own context: the exact table an engine answers.
fn idle_rows(count: u32) -> Vec<SlotRow> {
    (0..count)
        .map(|id| SlotRow {
            id,
            busy: false,
            n_ctx: 4096,
            n_past: 0,
            owner: None,
            live: flowtilla_engine::backend::SlotLive::default(),
        })
        .collect()
}

/// One replica of model "A" whose engine holds its generations on `gate`,
/// answers `count` idle rows and replies with `reply`, under the engine facts
/// that make `total = max(1, batch)` the row count. `beat` bounds what a
/// streamed answer stands for its headers while the engine is held.
async fn held_server(
    count: u32,
    gate: Arc<Gate>,
    reply: Vec<String>,
    beat: Duration,
) -> (TestServer, Arc<FakeBackend>) {
    held_server_with_ctx(count, 0, gate, reply, beat).await
}

/// [`held_server`] with the engine's context at `n_ctx` in the facts, the figure
/// the route reads to resolve a request that sets no cap (`n_ctx - CTX_SLACK`).
/// 0 is the facts' own default: no context for the route to know.
async fn held_server_with_ctx(
    count: u32,
    n_ctx: u64,
    gate: Arc<Gate>,
    reply: Vec<String>,
    beat: Duration,
) -> (TestServer, Arc<FakeBackend>) {
    let backend = Arc::new(
        FakeBackend::builder("A")
            .gate_generate(Arc::clone(&gate))
            .slots_answer(FakeSlots::Rows(idle_rows(count)))
            .reply(reply)
            .build(),
    );
    // `TestServer::start_with` books the first model's replica as `ReplicaId(1)`
    // (`Setup::resident` takes the next id and `IdSource` hands out 1 first), and
    // `/slots` reads a replica's LIVE facts by that id (ENGINE-FACTS P2b).
    let (_live_tx, live_rx) = tokio::sync::watch::channel(LiveFacts {
        max_context: n_ctx,
        known_ctx: n_ctx,
        batch: count,
    });
    let server = match TestServer::start_with(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.engine_facts = EngineFacts::from_fn(move |_| {
            Some(Facts {
                batch: count,
                n_ctx,
                ..Facts::default()
            })
        })
        .with_live(BTreeMap::from([(ReplicaId(1), live_rx)]));
        cfg.queue_beat = beat;
    })
    .await
    {
        Ok(server) => server,
        Err(err) => panic!("the server starts: {err}"),
    };
    if let Err(err) = server.raise().await {
        panic!("the engines start: {err}");
    }
    (server, backend)
}

/// `GET /slots`'s rows, or a panic naming the answer.
async fn rows_of(server: &TestServer) -> Vec<Value> {
    let (status, body) = server.get_json("/slots").await;
    assert_eq!(status, 200, "GET /slots answered: {body}");
    let Some(rows) = body.as_array() else {
        panic!("GET /slots answered a list: {body}");
    };
    rows.clone()
}

/// The body of one chat request for model "A".
fn chat() -> Value {
    json!({"model": "A", "messages": [{"role": "user", "content": "hi"}]})
}

/// One request of `path` with `body`, held at the engine's gate: the task
/// stands until the answer comes, which is what keeps the turn live.
fn hold(server: &TestServer, path: &'static str, body: Value) -> tokio::task::JoinHandle<(u16, Value)> {
    let driver = server.driver();
    tokio::spawn(async move { driver.post(path, body).await })
}

/// TG1b-2 E1: one held `/v1/chat/completions` request shows on its own row -
/// busy, with the start the route stamped (a float between the wall clock read
/// before the POST and after the engine saw it), the path it came in on, the
/// `openai` api, the served model's name and the request's own cap on new
/// tokens (basalt @ 0db0a4faa `serve/service.py` 1148-1155, 1853, 1855, 1857,
/// 1858, 2326-2327). The row beside it is idle and carries nothing.
#[tokio::test]
async fn a_held_request_shows_its_own_start_on_its_row() {
    let gate = Gate::new();
    let (server, backend) = held_server(
        2,
        Arc::clone(&gate),
        vec!["answer of A".to_string()],
        Duration::from_secs(1),
    )
    .await;
    let before = now_s();
    let mut body = chat();
    body["max_tokens"] = json!(7);
    let held = hold(&server, "/v1/chat/completions", body);
    assert!(
        wait_for(|| backend.generating() == 1).await,
        "the request never reached the engine"
    );
    let after = now_s();
    let rows = rows_of(&server).await;
    assert_eq!(rows.len(), 2, "max(1, batch) rows: {rows:?}");
    let row = &rows[0];
    assert_eq!(row["id"], json!(0), "{rows:?}");
    assert_eq!(row["is_processing"], json!(true), "{rows:?}");
    assert_eq!(row["state"], json!("prefill"), "{rows:?}");
    let Some(started) = row["started"].as_f64() else {
        panic!("the row's `started` is a float: {row:?}");
    };
    assert!(
        started >= before && started <= after,
        "the start {started} stands outside the wall clock's {before}..{after}: {row:?}"
    );
    assert_eq!(row["path"], json!("/v1/chat/completions"), "{row:?}");
    assert_eq!(row["api"], json!("openai"), "{row:?}");
    assert_eq!(row["model"], json!("A"), "{row:?}");
    assert_eq!(row["max_tokens"], json!(7), "{row:?}");
    assert_eq!(rows[1]["is_processing"], json!(false), "{rows:?}");
    assert_eq!(
        rows[1]["started"],
        Value::Null,
        "the idle row carries no turn: {rows:?}"
    );
    gate.release();
    let _ = tokio::time::timeout(Duration::from_secs(10), held).await;
}

/// TG1b-2 E2: a held `/v1/messages` request names the Anthropic api and its own
/// path, and a body that sets no cap answers the room the engine's context
/// leaves - `4096 - 8` = `4088` - for `max_tokens`, never `null`: Python
/// resolves an unset cap before the run (`serve/service.py` 1499-1502,
/// `st["max_tokens"]` 1855) and the Basalt render resolves `max_new == 0` the
/// same way (`crates/flowtilla-engine/src/basalt/render.rs` 219-223).
#[tokio::test]
async fn a_held_messages_request_names_the_anthropic_api() {
    let gate = Gate::new();
    let (server, backend) = held_server_with_ctx(
        2,
        4096,
        Arc::clone(&gate),
        vec!["answer of A".to_string()],
        Duration::from_secs(1),
    )
    .await;
    let held = hold(&server, "/v1/messages", chat());
    assert!(
        wait_for(|| backend.generating() == 1).await,
        "the request never reached the engine"
    );
    let rows = rows_of(&server).await;
    let row = &rows[0];
    assert_eq!(row["is_processing"], json!(true), "{rows:?}");
    assert_eq!(row["api"], json!("anthropic"), "{row:?}");
    assert_eq!(row["path"], json!("/v1/messages"), "{row:?}");
    assert_eq!(row["model"], json!("A"), "{row:?}");
    assert_eq!(
        row["max_tokens"],
        json!(4088),
        "the body sets no cap, so the context's room is the cap: {row:?}"
    );
    gate.release();
    let _ = tokio::time::timeout(Duration::from_secs(10), held).await;
}

/// TG1b-2 E3: a request that has finished frees its row and the next one keeps
/// its own - the slot is the turn's, held to its end. Batch 2, two requests
/// held: the first is released and finishes, the second still runs, so row 0 is
/// idle again and row 1 still carries it, with the start it had
/// (basalt @ 0db0a4faa `serve/service.py` 1114-1123, `_slot_of` 1659-1667).
///
/// The second request is streamed and its answer is left unread, which is what
/// holds its turn live past the release: the route's pump blocks on the frame
/// channel with the stream still open, so the turn - and the row with it - stand.
#[tokio::test]
async fn a_finished_request_frees_its_row_and_the_next_keeps_its_own() {
    let gate = Gate::new();
    let reply: Vec<String> = (0..400).map(|index| format!("t{index}")).collect();
    let (server, backend) = held_server(2, Arc::clone(&gate), reply, Duration::from_millis(50)).await;
    let first = hold(&server, "/v1/chat/completions", chat());
    assert!(
        wait_for(|| backend.generating() == 1).await,
        "the first request never reached the engine"
    );
    let mut body = chat();
    body["stream"] = json!(true);
    let second = server
        .response(server.build_post("/v1/chat/completions", body.to_string().into_bytes(), &[]))
        .await;
    assert!(
        wait_for(|| backend.generating() == 2).await,
        "the second request never reached the engine"
    );
    let held = rows_of(&server).await;
    assert_eq!(held[0]["is_processing"], json!(true), "{held:?}");
    assert_eq!(held[1]["is_processing"], json!(true), "{held:?}");
    let stamp = held[1]["started"].clone();
    gate.release();
    let ended = match tokio::time::timeout(Duration::from_secs(10), first).await {
        Ok(ended) => ended,
        Err(elapsed) => panic!("the first request never finished after the release: {elapsed:?}"),
    };
    let (status, body) = match ended {
        Ok(ended) => ended,
        Err(err) => panic!("the first request's task died: {err}"),
    };
    assert_eq!(status, 200, "the finished request is answered: {body}");
    // The row follows the turn's own end, and the turn ends with the answer: the
    // second request's turn stands while its stream is open and unread, so the
    // poll waits for the first's row to free and the second's to keep it.
    let mut rows = rows_of(&server).await;
    for _ in 0..300 {
        if rows[0]["is_processing"] == json!(false) && rows[1]["is_processing"] == json!(true) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
        rows = rows_of(&server).await;
    }
    assert_eq!(
        rows[0]["is_processing"],
        json!(false),
        "the finished request's row is free: {rows:?}"
    );
    assert_eq!(
        rows[0]["started"],
        Value::Null,
        "the free row carries no turn: {rows:?}"
    );
    assert_eq!(
        rows[1]["is_processing"],
        json!(true),
        "the running request keeps its own row: {rows:?}"
    );
    assert_eq!(
        rows[1]["started"], stamp,
        "the running request keeps its start: {rows:?}"
    );
    drop(second);
}

/// TG1b-2 E4: the start is the route's ONE clock read of the start, so two
/// `/slots` reads of one held request answer the same `started`, bit for bit
/// (basalt @ 0db0a4faa `serve/service.py` 1853, 2327).
#[tokio::test]
async fn one_held_request_keeps_one_start_over_two_reads() {
    let gate = Gate::new();
    let (server, backend) = held_server(
        2,
        Arc::clone(&gate),
        vec!["answer of A".to_string()],
        Duration::from_secs(1),
    )
    .await;
    let held = hold(&server, "/v1/chat/completions", chat());
    assert!(
        wait_for(|| backend.generating() == 1).await,
        "the request never reached the engine"
    );
    let first = rows_of(&server).await;
    let second = rows_of(&server).await;
    assert!(first[0]["started"].is_number(), "the start is a float: {first:?}");
    assert_eq!(
        first[0]["started"], second[0]["started"],
        "the stamp is read once: {second:?}"
    );
    assert_eq!(
        first[1]["started"], second[1]["started"],
        "the idle row stands still: {second:?}"
    );
    gate.release();
    let _ = tokio::time::timeout(Duration::from_secs(10), held).await;
}

/// TG1b-2 E5: the cap a request sets is the cap its row answers, and one that
/// sets none answers the room the engine's context leaves - `n_ctx - CTX_SLACK`,
/// `4096 - 8` = `4088` here - and not `null`: Python resolves an unset cap
/// BEFORE the run (`serve/service.py` 1499-1502, `serve/handler.py` 1418-1420
/// and 1512-1514, `st["max_tokens"]` 1855) and the Basalt render resolves
/// `max_new == 0` the same way (`crates/flowtilla-engine/src/basalt/render.rs`
/// 219-223). Batch 2, both requests held: the older on row 0, the newer on row
/// 1, each with the cap of its own body.
#[tokio::test]
async fn an_unset_cap_answers_the_context_left_and_a_set_cap_itself() {
    let gate = Gate::new();
    let reply: Vec<String> = (0..2).map(|index| format!("answer {index} of A")).collect();
    let (server, backend) = held_server_with_ctx(2, 4096, Arc::clone(&gate), reply, Duration::from_secs(1)).await;
    let first = hold(&server, "/v1/chat/completions", chat());
    assert!(
        wait_for(|| backend.generating() == 1).await,
        "the first request never reached the engine"
    );
    let mut body = chat();
    body["max_tokens"] = json!(77);
    let second = hold(&server, "/v1/chat/completions", body);
    assert!(
        wait_for(|| backend.generating() == 2).await,
        "the second request never reached the engine"
    );
    let rows = rows_of(&server).await;
    assert_eq!(rows.len(), 2, "max(1, batch) rows: {rows:?}");
    assert_eq!(rows[0]["is_processing"], json!(true), "{rows:?}");
    assert_eq!(rows[1]["is_processing"], json!(true), "{rows:?}");
    assert_eq!(
        rows[0]["max_tokens"],
        json!(4088),
        "the request that sets no cap takes the room the context leaves: {rows:?}"
    );
    assert_eq!(
        rows[1]["max_tokens"],
        json!(77),
        "the request that sets a cap keeps its own: {rows:?}"
    );
    gate.release();
    let _ = tokio::time::timeout(Duration::from_secs(10), first).await;
    let _ = tokio::time::timeout(Duration::from_secs(10), second).await;
}

/// The pid the owner rig's resident replica carries: the fake engine's, never
/// a real process (`crate::testing` books the same figure).
const TEST_PID: u32 = 10_000;

/// One card of the machine the router's books read: the `record_rig` pattern's
/// own reading.
fn snapshot() -> Snapshot {
    Snapshot {
        taken_at: std::time::Instant::now(),
        cards: vec![CardReading {
            nvml_index: 0,
            cuda_index: Some(0),
            total_mib: Some(24_576),
            free_mib: Some(20_000),
            processes: Some(Vec::new()),
        }],
        available_ram_mib: Some(65_536),
    }
}

/// The owner rig (TG1b-2 run (ii-c)): a one-model server over a fake engine
/// whose slot table is `rows` and whose generations answer `reply`, held on
/// `gate`, under the engine facts that make `total = max(1, batch)` 2. Built
/// with the router's `Setup` - the `record_rig` pattern of `routes::turn`'s
/// test module, over this file's fake engine and gate - so the test holds the
/// handle and the record the request leaves is the test's to read.
///
/// The rig's first request is the router's first turn (`TurnId(1)`): nothing
/// else in the rig draws a turn id, and the router never reuses one. The tests
/// that name an owner pin that with the engine's own `last_request`.
async fn owner_rig(
    gate: Arc<Gate>,
    rows: Vec<SlotRow>,
    reply: Vec<String>,
) -> (RouterHandle, ModelId, Arc<FakeBackend>, axum::Router) {
    let backend = Arc::new(
        FakeBackend::builder("A")
            .gate_generate(Arc::clone(&gate))
            .slots_answer(FakeSlots::Rows(rows))
            .reply(reply)
            .build(),
    );
    let mut setup = Setup::new(Config::default());
    let (model, replica, generation) = setup.resident("A", 0, TEST_PID);
    let handle = setup.spawn(
        BTreeMap::from([(replica, Arc::clone(&backend) as Arc<dyn ReplicaBackend>)]),
        None,
        Hooks::logging(),
    );
    match handle.hw(snapshot()) {
        Ok(()) => {}
        Err(err) => panic!("the reading reaches the actor: {err}"),
    }
    let report: SpawnReport = Box::new(|_spawned: Spawned| {});
    match Arc::clone(&backend)
        .start_op(
            LaunchSpec::new("A", "/packs/A.basalt"),
            EngineGeneration(generation.0),
            report,
        )
        .await
    {
        Ok(_) => {}
        Err(err) => panic!("the engine stands up: {err}"),
    }
    // The rig's replica publishes the batch the static facts already carry:
    // `/slots` takes its row count off the replica's LIVE facts
    // (ENGINE-FACTS P2b), and the rig's table is exactly two rows.
    let (_live_tx, live_rx) = tokio::sync::watch::channel(LiveFacts {
        batch: 2,
        ..LiveFacts::default()
    });
    let cfg = ServerConfig {
        models: vec![(model, "A".to_string())],
        engine_facts: EngineFacts::from_fn(|_| {
            Some(Facts {
                batch: 2,
                ..Facts::default()
            })
        })
        .with_live(BTreeMap::from([(replica, live_rx)])),
        control_wait: Duration::from_secs(5),
        ..ServerConfig::default()
    };
    let app = app(handle.clone(), cfg);
    (handle, model, backend, app)
}

/// One chat request through the rig's app, held at the engine's gate: the task
/// stands until the answer comes, which is what keeps the turn live.
fn hold_chat(app: &axum::Router, body: Value) -> tokio::task::JoinHandle<(u16, Value)> {
    let app = app.clone();
    tokio::spawn(async move {
        let req = match axum::http::Request::builder()
            .method(axum::http::Method::POST)
            .uri("http://127.0.0.1/v1/chat/completions")
            .header(axum::http::header::HOST, "127.0.0.1")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .body(axum::body::Body::from(body.to_string()))
        {
            Ok(req) => req,
            Err(err) => panic!("the request builds: {err}"),
        };
        let answer = match tower::ServiceExt::oneshot(app, req).await {
            Ok(answer) => answer,
            Err(err) => panic!("the app answers: {err}"),
        };
        let status = answer.status().as_u16();
        let bytes = match axum::body::to_bytes(answer.into_body(), 1 << 20).await {
            Ok(bytes) => bytes,
            Err(err) => panic!("the body reads: {err}"),
        };
        let body: Value = match serde_json::from_slice(&bytes) {
            Ok(body) => body,
            Err(err) => panic!("the answer is JSON: {err}"),
        };
        (status, body)
    })
}

/// `GET /slots` through the rig's app: the rows, or a panic naming the answer.
async fn owner_rows_of(app: &axum::Router) -> Vec<Value> {
    let req = match axum::http::Request::builder()
        .method(axum::http::Method::GET)
        .uri("http://127.0.0.1/slots")
        .header(axum::http::header::HOST, "127.0.0.1")
        .body(axum::body::Body::empty())
    {
        Ok(req) => req,
        Err(err) => panic!("the request builds: {err}"),
    };
    let answer = match tower::ServiceExt::oneshot(app.clone(), req).await {
        Ok(answer) => answer,
        Err(err) => panic!("the app answers: {err}"),
    };
    let status = answer.status().as_u16();
    let bytes = match axum::body::to_bytes(answer.into_body(), 1 << 20).await {
        Ok(bytes) => bytes,
        Err(err) => panic!("the body reads: {err}"),
    };
    let body: Value = match serde_json::from_slice(&bytes) {
        Ok(body) => body,
        Err(err) => panic!("the answer is JSON: {err}"),
    };
    assert_eq!(status, 200, "GET /slots answered: {body}");
    match body.as_array() {
        Some(rows) => rows.clone(),
        None => panic!("GET /slots answered a list: {body}"),
    }
}

/// The summary the finished request's record carries, waited for: the turn's
/// end lands from the actor's own task after the answer is out, so the read
/// polls (the `recorded_summary` bound of `routes::turn`'s test module).
async fn owner_summary(handle: &RouterHandle, model: ModelId) -> RequestSummary {
    for _ in 0..600 {
        let waiter = match handle.views(Views::History(model)) {
            Ok(waiter) => waiter,
            Err(err) => panic!("the view command: {err}"),
        };
        let reply = match waiter.await {
            Ok(reply) => reply,
            Err(err) => panic!("the actor answers: {err}"),
        };
        if let Reply::History(records) = reply {
            if let Some(summary) = records.into_iter().find_map(|record| record.summary) {
                return summary;
            }
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the request's record arrives");
}

/// The engine's two rows for the owner rig: row 0 ownerless and idle, row 1
/// owned by the rig's one turn (TurnId(1)) and busy - the engine's own view of
/// the request running in it.
fn owner_rows() -> Vec<SlotRow> {
    vec![
        SlotRow {
            id: 0,
            owner: None,
            busy: false,
            n_ctx: 4096,
            n_past: 0,
            live: SlotLive::default(),
        },
        SlotRow {
            id: 1,
            owner: Some(1),
            busy: true,
            n_ctx: 4096,
            n_past: 0,
            live: SlotLive::default(),
        },
    ]
}

/// TG1b-2 run (ii-c) E-a: a `/slots` read in owner mode reports the engine's
/// row to the router, and the record the request leaves carries THAT row, not
/// the sticky one (`basalt @ 0db0a4faa serve/service.py` 1113, 2326). The
/// engine names the rig's turn on row 1; the router's own table gave the
/// request slot 0. The read shows the turn on row 1 - the owner join - and
/// reports the engine's row with it; when the request ends, its record's slot
/// is 1.
#[tokio::test]
async fn a_slots_read_in_owner_mode_makes_the_record_carry_the_engine_s_row() {
    let gate = Gate::new();
    let (handle, model, backend, app) =
        owner_rig(Arc::clone(&gate), owner_rows(), vec!["answer of A".to_string()]).await;
    let held = hold_chat(&app, chat());
    assert!(
        wait_for(|| backend.generating() == 1).await,
        "the request never reached the engine"
    );
    let tag = backend.last_request().and_then(|request| request.tag);
    assert_eq!(tag, Some(1), "the rig's first request is the router's first turn");
    let rows = owner_rows_of(&app).await;
    assert_eq!(rows.len(), 2, "max(1, batch) rows: {rows:?}");
    assert_eq!(
        rows[1]["is_processing"],
        json!(true),
        "the engine's row carries the turn: {rows:?}"
    );
    assert!(
        rows[1]["started"].is_number(),
        "the carrying row answers the start: {rows:?}"
    );
    assert_eq!(
        rows[0]["is_processing"],
        json!(false),
        "the ownerless row is idle: {rows:?}"
    );
    gate.release();
    let ended = match tokio::time::timeout(Duration::from_secs(10), held).await {
        Ok(ended) => ended,
        Err(elapsed) => panic!("the request never finished after the release: {elapsed:?}"),
    };
    let (status, body) = match ended {
        Ok(ended) => ended,
        Err(err) => panic!("the request's task died: {err}"),
    };
    assert_eq!(status, 200, "the finished request is answered: {body}");
    let summary = owner_summary(&handle, model).await;
    assert_eq!(
        summary.slot,
        Some(1),
        "the record carries the engine's row the read saw, not the sticky 0: {summary:?}"
    );
}

/// TG1b-2 run (ii-c) E-b: with no `/slots` read there is no report, and the
/// record keeps the sticky slot the router's own table gave the request -
/// held to its end (`basalt @ 0db0a4faa serve/service.py` 1659-1667, 2326;
/// the router's own `give_free_slots`/`on_slot_seen` seam, TG1b-2 T15).
#[tokio::test]
async fn without_a_slots_read_the_record_keeps_the_sticky_slot() {
    let gate = Gate::new();
    let (handle, model, backend, app) =
        owner_rig(Arc::clone(&gate), owner_rows(), vec!["answer of A".to_string()]).await;
    let held = hold_chat(&app, chat());
    assert!(
        wait_for(|| backend.generating() == 1).await,
        "the request never reached the engine"
    );
    let tag = backend.last_request().and_then(|request| request.tag);
    assert_eq!(tag, Some(1), "the rig's first request is the router's first turn");
    gate.release();
    let ended = match tokio::time::timeout(Duration::from_secs(10), held).await {
        Ok(ended) => ended,
        Err(elapsed) => panic!("the request never finished after the release: {elapsed:?}"),
    };
    let (status, body) = match ended {
        Ok(ended) => ended,
        Err(err) => panic!("the request's task died: {err}"),
    };
    assert_eq!(status, 200, "the finished request is answered: {body}");
    let summary = owner_summary(&handle, model).await;
    assert_eq!(
        summary.slot,
        Some(0),
        "no read saw a row, so the sticky slot stands: {summary:?}"
    );
}
