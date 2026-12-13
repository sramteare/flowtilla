//! The HTTP surface tests (task 6b-1): the tests the core tasks deferred to
//! HTTP, with the exact Python names on the `/// Python:` lines.
//!
//! Requests run in-process through axum's tower `oneshot` (reqwest is banned
//! here); `TestServer` binds 127.0.0.1:0 for its `url()`.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::Request;
use flowtilla_engine::backend::{LiveFacts, SlotRow};
use flowtilla_engine::fake::{FakeBackend, FakeSlots};
use flowtilla_engine::fake_api::Gate;
use flowtilla_router::api::{ReplicaBackend, ReplicaId};
use flowtilla_server::facts::{EngineFacts, Facts};
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};
use tokio::sync::watch::{Receiver, Sender};

/// Python: `serve/tests/test_sleep_control.py::SleepControl::test_controls_require_auth_and_safe_json_origin`
/// (`basalt-slots-live`). Every check of that test, in its order: a foreign
/// Origin is the own-page 403, a non-JSON body the 415, `[]`/`{bad`/a
/// non-empty object the 400s, 65537 bytes the 413; with a key set, the missing
/// key is the 401 before anything else and the last two asserts - `Bearer
/// test-key` - are the 200 `{"status": "asleep"}` / `{"status": "awake"}`.
#[tokio::test]
async fn controls_require_auth_and_safe_json_origin() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    for path in ["/sleep", "/wake"] {
        let (status, body) = server
            .post_json(path, b"{}".to_vec(), &[("origin", "https://foreign.invalid")])
            .await;
        assert_eq!(status, 403, "{path}: {body}");
        assert_eq!(
            body["error"]["message"], "the model can be put to sleep or woken only from the server's own page",
            "{path}: {body}"
        );

        let (status, body) = server
            .post_json(path, b"{}".to_vec(), &[("content-type", "text/plain")])
            .await;
        assert_eq!(status, 415, "{path}: {body}");
        assert_eq!(body["error"]["message"], "send application/json");

        let (status, body) = server.post_json(path, b"[]".to_vec(), &[]).await;
        assert_eq!(status, 400, "{path}: {body}");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["message"], "send a JSON object");

        let (status, body) = server.post_json(path, b"{bad".to_vec(), &[]).await;
        assert_eq!(status, 400, "{path}: {body}");
        assert_eq!(body["error"]["type"], "invalid_request_error");

        let (status, body) = server.post_json(path, br#"{"model":"other"}"#.to_vec(), &[]).await;
        assert_eq!(status, 400, "{path}: {body}");
        assert_eq!(body["error"]["message"], "send an empty JSON object");

        let (status, body) = server.post_json(path, vec![b' '; 65536 + 1], &[]).await;
        assert_eq!(status, 413, "{path}: {body}");
        assert_eq!(body["error"]["message"], "the request body is larger than 64 KiB");
    }

    let keyed = TestServer::start_with(&["A"], vec![fake_backend("A")], |cfg| {
        cfg.api_key = "test-key".to_string();
    })
    .await
    .expect("keyed server");
    for path in ["/sleep", "/wake"] {
        let (status, body) = keyed.post(path, json!({})).await;
        assert_eq!(status, 401, "{path}: {body}");
        assert_eq!(body["error"]["type"], "authentication_error");
        assert_eq!(body["error"]["message"], "missing or wrong API key");

        let (status, body) = keyed
            .post_json(path, b"{}".to_vec(), &[("authorization", "Bearer test-key")])
            .await;
        assert_eq!(status, 200, "{path}: {body}");
        assert_eq!(
            body["status"],
            if path == "/sleep" { "asleep" } else { "awake" },
            "{path}: {body}"
        );
    }
}

/// Python: `serve/tests/test_router.py::CardReserve::test_a_bad_body_is_400`
/// (`basalt-card-choice` 2321-2328). R2.2 steps 1-4 - the body checks the
/// core left to HTTP (`holds/booking.rs`: "steps 1-4 are the HTTP layer's
/// (6b)") - each refused with the Python's own message, and nothing booked.
#[tokio::test]
async fn a_bad_body_is_400() {
    const ONE_OF: &str = "\"reserve\" or \"release\": one list of cards, not both and not neither";
    const HOLDER: &str = "\"holder\": the name of the work that takes the cards";
    let reserve_list = || "\"reserve\": a list of card numbers, like [1]".to_string();
    let server = TestServer::start_with(&["A", "B"], vec![fake_backend("A"), fake_backend("B")], |cfg| {
        cfg.co_resident = true;
    })
    .await
    .expect("server");
    let cases: Vec<(Value, String)> = vec![
        (json!({}), ONE_OF.to_string()),
        (json!({"reserve": [1]}), HOLDER.to_string()),
        (
            json!({"reserve": [1], "release": [0], "holder": "seedvr2"}),
            ONE_OF.to_string(),
        ),
        (json!({"reserve": [], "holder": "seedvr2"}), reserve_list()),
        (json!({"reserve": "1", "holder": "seedvr2"}), reserve_list()),
        (
            json!({"reserve": [true], "holder": "seedvr2"}),
            "\"reserve\": card numbers are whole numbers, as nvidia-smi numbers them".to_string(),
        ),
        (
            json!({"reserve": [9], "holder": "seedvr2"}),
            "\"reserve\": this server has no card 9".to_string(),
        ),
        (json!({"reserve": 1, "holder": "seedvr2"}), reserve_list()),
        (
            json!({"release": [9]}),
            "\"release\": this server has no card 9".to_string(),
        ),
        (
            json!({"release": "1"}),
            "\"release\": a list of card numbers, like [1]".to_string(),
        ),
        (json!({"reserve": [1], "holder": "  "}), HOLDER.to_string()),
    ];
    for (body, message) in cases {
        let (status, answer) = server.post("/v1/cards", body.clone()).await;
        assert_eq!(status, 400, "{body} -> {answer}");
        assert_eq!(answer["error"]["type"], "invalid_request_error", "{body}");
        assert_eq!(answer["error"]["message"], message, "{body}");
    }
    // Python: `self.assertEqual(self.state()[1]["reserved_by"], None)`.
    let (status, state) = server.get_json("/v1/cards").await;
    assert_eq!(status, 200, "{state}");
    assert_eq!(state["cards"][1]["card"], 1);
    assert!(state["cards"][1]["reserved_by"].is_null(), "{state}");
}

/// Python: `serve/tests/test_router.py::CardReserve::test_a_bad_pid_is_400`
/// (`basalt-card-choice` 2361-2364). R2.2 step 3: the key being present is
/// the ask, `"pid": null` included; only a positive whole number passes.
#[tokio::test]
async fn a_bad_pid_is_400() {
    let server = TestServer::start_with(&["A"], vec![fake_backend("A")], |cfg| {
        cfg.co_resident = true;
    })
    .await
    .expect("server");
    for bad in [
        json!(0),
        json!(-1),
        json!("4242"),
        json!(1.5),
        json!(true),
        Value::Null,
        json!([1]),
    ] {
        let body = json!({"reserve": [1], "holder": "seedvr2", "pid": bad});
        let (status, answer) = server.post("/v1/cards", body.clone()).await;
        assert_eq!(status, 400, "{body} -> {answer}");
        assert_eq!(answer["error"]["type"], "invalid_request_error", "{body}");
        assert_eq!(
            answer["error"]["message"], "\"pid\": the holder's process, a positive whole number",
            "{body}"
        );
    }
    let (status, state) = server.get_json("/v1/cards").await;
    assert_eq!(status, 200);
    assert!(state["cards"][1]["reserved_by"].is_null(), "{state}");
}

/// Python: `serve/tests/test_router.py::CoResident::test_slots_unknown_model_is_404`
/// (`basalt-slots-live` 1422-1426), rule R5.1 - and R5.1's other half: a
/// hold name (`hold:x`) answers to nothing, so it is the same 404.
#[tokio::test]
async fn slots_unknown_model_is_404() {
    let server = TestServer::start_with(&["A"], vec![fake_backend("A")], |cfg| {
        cfg.co_resident = true;
    })
    .await
    .expect("server");
    for name in ["NOPE", "hold:A"] {
        let (status, body) = server.get_json(&format!("/slots?model={name}")).await;
        assert_eq!(status, 404, "{name}: {body}");
        assert_eq!(body, json!({"error": {"message": "model not found"}}));
    }
}

/// Python: `serve/tests/test_router.py::CoResident::test_slots_model_filter_narrows_to_one_residents_rows`
/// (`basalt-slots-live` 1402-1420), rule R5.4: `?model=` narrows to one
/// resident's rows and every row carries its `resident`, sorted `cards` and
/// `gpu_mode`; without a filter, the co-resident server lists every loaded
/// resident's rows (R5.3).
///
/// The rows themselves are the route's one idle row (Python's
/// `max(1, engine.batch)`, `serve/service.py` 1080): the fake engine's
/// `slots_op` reports no slot table, so the pad is what the read answers. The
/// port pins the tags the route adds - `id` stays the row's.
#[tokio::test]
async fn slots_model_filter_narrows_to_one_residents_rows() {
    let server = TestServer::start_with(&["A", "B"], vec![fake_backend("A"), fake_backend("B")], |cfg| {
        cfg.co_resident = true;
    })
    .await
    .expect("server");
    let (status_a, rows_a) = server.get_json("/slots?model=A").await;
    let (status_b, rows_b) = server.get_json("/slots?model=B").await;
    assert_eq!((status_a, status_b), (200, 200));
    assert_eq!(
        row_fields(&rows_a, &["resident", "id", "cards"]),
        vec![vec![json!("A"), json!(0), json!([0])]]
    );
    assert_eq!(
        row_fields(&rows_b, &["resident", "id", "cards"]),
        vec![vec![json!("B"), json!(0), json!([1])]]
    );
    assert_eq!(rows_a[0]["gpu_mode"], "single");
    let (status, rows) = server.get_json("/slots").await;
    assert_eq!(status, 200);
    assert_eq!(
        row_fields(&rows, &["resident", "cards", "gpu_mode"]),
        vec![
            vec![json!("A"), json!([0]), json!("single")],
            vec![json!("B"), json!([1]), json!("single")],
        ]
    );
}

/// The named fields of every row of a `/slots` answer.
fn row_fields(rows: &Value, keys: &[&str]) -> Vec<Vec<Value>> {
    rows.as_array().map_or_else(Vec::new, |arr| {
        arr.iter()
            .map(|row| keys.iter().map(|key| row[*key].clone()).collect())
            .collect()
    })
}

/// Python's 23 `/slots` row keys, in the order the Python answers them:
/// `serve/service.py` 1148-1155 (the row's own keys, then `**cons`) and
/// `serve/console.py` 191-205 (the three console figures of a slot with no run
/// of its own). A `card` key is never among them: `llm-stats` 1543 reads one
/// and Python never sends it.
const PYTHON_ROW_KEYS: [&str; 23] = [
    "id",
    "n_ctx",
    "is_processing",
    "state",
    "api",
    "model",
    "tok_s",
    "generated",
    "max_tokens",
    "prompt_tokens",
    "prefill_done",
    "reused",
    "ttft_s",
    "draft_len",
    "ctx_used",
    "drafts_offered",
    "drafts_accepted",
    "started",
    "path",
    "prompt_ms",
    "accept_pos",
    "accept_hist",
    "hit",
];

/// The keys of one row of a `/slots` answer, in the order the answer carries
/// them (the server's `serde_json` keeps the order it wrote).
fn row_keys(row: &Value) -> Vec<&str> {
    row.as_object()
        .map_or_else(Vec::new, |fields| fields.keys().map(String::as_str).collect())
}

/// Python's 23 keys plus the three tags a `?model=` row carries
/// (`serve/handler.py` 934-943 `_slot_rows`), in the order the route adds them.
fn tagged_row_keys() -> Vec<&'static str> {
    PYTHON_ROW_KEYS
        .iter()
        .chain(["resident", "cards", "gpu_mode"].iter())
        .copied()
        .collect()
}

/// The replica ids `TestServer::start_with` / `start_pool_with` book, in the
/// order their `models` / pool stand them: `Setup::resident` and `Setup::pool`
/// take the next replica id each, and `IdSource` hands out 1 first (`core/
/// types.rs`), so the first model of the list is `ReplicaId(1)`, the second
/// `ReplicaId(2)`. `/slots` reads a replica's LIVE facts by that id, so a
/// fixture's watch has to be keyed by it.
const FIRST_REPLICA: ReplicaId = ReplicaId(1);
const SECOND_REPLICA: ReplicaId = ReplicaId(2);

/// One replica's live-facts watch as its backend would publish it: the
/// `(max_context, known_ctx, batch)` the `/slots` read takes off the replica's
/// LIVE engine facts (ENGINE-FACTS P2b), `known_ctx` being the last READY's
/// context and so this fixture's `max_context`. The sender comes back with the
/// receiver and the test binds it `_`, so it lives as long as the server does.
fn live_watch(batch: u32, max_context: u64) -> (Sender<LiveFacts>, Receiver<LiveFacts>) {
    tokio::sync::watch::channel(LiveFacts {
        max_context,
        known_ctx: max_context,
        batch,
    })
}

/// Python: `serve/service.py` 1148-1155 and `serve/console.py` 191-205 - the
/// row's own 23 keys, in their order, for a slot with no request in it - and
/// `serve/handler.py` 934-943 for the three tags a `?model=` row carries on
/// top of them. TG1b-1: the route reads the replica's engine and answers these
/// rows instead of the empty list it answered before.
#[tokio::test]
async fn slots_answers_python_s_row_keys_in_the_python_order() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    let (status, rows) = server.get_json("/slots").await;
    assert_eq!(status, 200, "{rows}");
    let rows = rows.as_array().expect("a list");
    assert!(!rows.is_empty(), "the untagged rows of a loaded model: {rows:?}");
    for row in rows {
        assert_eq!(
            row_keys(row).as_slice(),
            PYTHON_ROW_KEYS,
            "the untagged row's keys, in order: {row}"
        );
    }
    let (status, rows) = server.get_json("/slots?model=A").await;
    assert_eq!(status, 200, "{rows}");
    let rows = rows.as_array().expect("a list");
    assert!(!rows.is_empty(), "the tagged rows of a loaded model: {rows:?}");
    let tagged = tagged_row_keys();
    for row in rows {
        assert_eq!(
            row_keys(row).as_slice(),
            tagged.as_slice(),
            "the tagged row's keys, in order: {row}"
        );
    }
}

/// Python: `serve/service.py` 1080, 1086 - `total = max(1, engine.batch)`, so
/// an engine with no slot of its own still gets ONE row, slot 0, idle. TG1b-1's
/// pad, and the `TestServer`'s fake engine is exactly such an engine here:
/// `flowtilla_engine::fake::FakeBackend` implements no `Backend::slots`, so
/// `ReplicaBackend::slots_op` answers `Err(Unsupported)` and the replica's
/// engine reports no row at all.
#[tokio::test]
async fn an_engine_that_reports_no_slot_answers_one_idle_row() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    let (status, rows) = server.get_json("/slots").await;
    assert_eq!(status, 200, "{rows}");
    let rows = rows.as_array().expect("a list");
    assert_eq!(
        rows.len(),
        1,
        "the one row Python's max(1, batch) owes a non-batch engine: {rows:?}"
    );
    assert_eq!(rows[0]["id"], json!(0), "the padded row: {rows:?}");
    assert_eq!(rows[0]["is_processing"], json!(false), "the padded row: {rows:?}");
    assert_eq!(rows[0]["state"], json!("idle"), "the padded row: {rows:?}");
}

/// Python: `serve/service.py` 1148 - the row's `n_ctx` is the engine's
/// `max_context`, not the slot's own context. TG1b-1 reads it from the wired
/// engine facts (`Facts.n_ctx`, what `/props` and `/v1/models` read) and falls
/// back to the slot's own context while no facts are wired (LC5's gap).
#[tokio::test]
async fn slots_n_ctx_is_the_wired_engine_facts_context() {
    let (_live_tx, live_rx) = live_watch(0, 8192);
    let server = TestServer::start_with(&["A"], vec![fake_backend("A")], |cfg| {
        cfg.engine_facts = EngineFacts::from_fn(|_| {
            Some(Facts {
                n_ctx: 8192,
                ..Facts::default()
            })
        })
        .with_live(BTreeMap::from([(FIRST_REPLICA, live_rx)]));
    })
    .await
    .expect("server");
    let (status, rows) = server.get_json("/slots").await;
    assert_eq!(status, 200, "{rows}");
    let rows = rows.as_array().expect("a list");
    assert!(!rows.is_empty(), "the rows: {rows:?}");
    assert_eq!(
        rows[0]["n_ctx"],
        json!(8192),
        "the row's n_ctx is the engine's, not the slot's: {rows:?}"
    );
}

/// The twin of `slots_n_ctx_is_the_wired_engine_facts_context` on the NO-live-facts
/// path: a replica whose backend publishes no live facts keeps `/slots` on the
/// SLOT's own context and ONE row, whatever the static `Facts` say - `routes/status.rs`
/// reads `engine_facts.live(replica)` and falls back to `row.n_ctx` and a count of 1
/// where that is `None`. The static part alone no longer feeds the read.
#[tokio::test]
async fn a_replica_with_no_live_facts_answers_one_row_on_the_slot_s_own_context() {
    let backend = FakeBackend::builder("A")
        .slots_answer(FakeSlots::Rows(vec![SlotRow {
            id: 0,
            busy: false,
            n_ctx: 4096,
            n_past: 0,
            owner: None,
            live: flowtilla_engine::backend::SlotLive::default(),
        }]))
        .build();
    let server = TestServer::start_with(&["A"], vec![Arc::new(backend) as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.engine_facts = EngineFacts::from_fn(|_| {
            Some(Facts {
                n_ctx: 8192,
                batch: 3,
                ..Facts::default()
            })
        });
    })
    .await
    .expect("server");
    let (status, rows) = server.get_json("/slots").await;
    assert_eq!(status, 200, "{rows}");
    let rows = rows.as_array().expect("a list");
    assert_eq!(
        rows.len(),
        1,
        "no live facts: one row, never the static batch of 3: {rows:?}"
    );
    assert_eq!(
        rows[0]["n_ctx"],
        json!(4096),
        "the slot's own context, not the static facts' 8192: {rows:?}"
    );
}

/// TG1b-1 round 2 (a), round 3 renumbered: the engine's own rows stand when
/// its table is the EXACT length of `max(1, facts.batch)` - wired here at 3,
/// the table's own length, since round 3 an off-length table is answered by
/// the fallback (ds-tg1b1-r2 MEDIUM) - in their order, renumbered 0..n (row N
/// is the engine's slot N; the engine gave 0, 1, 2 here). The busy one is
/// `is_processing` true with state `"prefill"` and `ctx_used` its `n_past`,
/// the idle ones idle with `ctx_used` 0.
#[tokio::test]
async fn slots_answers_the_engine_s_own_rows() {
    let backend = FakeBackend::builder("A")
        .slots_answer(FakeSlots::Rows(vec![
            SlotRow {
                id: 0,
                busy: false,
                n_ctx: 4096,
                n_past: 0,
                owner: None,
                live: flowtilla_engine::backend::SlotLive::default(),
            },
            SlotRow {
                id: 1,
                busy: true,
                n_ctx: 4096,
                n_past: 100,
                owner: None,
                live: flowtilla_engine::backend::SlotLive::default(),
            },
            SlotRow {
                id: 2,
                busy: false,
                n_ctx: 4096,
                n_past: 0,
                owner: None,
                live: flowtilla_engine::backend::SlotLive::default(),
            },
        ]))
        .build();
    let (_live_tx, live_rx) = live_watch(3, 0);
    let server = TestServer::start_with(&["A"], vec![Arc::new(backend) as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.engine_facts = EngineFacts::from_fn(|_| {
            Some(Facts {
                batch: 3,
                ..Facts::default()
            })
        })
        .with_live(BTreeMap::from([(FIRST_REPLICA, live_rx)]));
    })
    .await
    .expect("server");
    let (status, rows) = server.get_json("/slots").await;
    assert_eq!(status, 200, "{rows}");
    let rows = rows.as_array().expect("a list");
    assert_eq!(rows.len(), 3, "the engine's three rows stand: {rows:?}");
    let ids: Vec<Value> = rows.iter().map(|row| row["id"].clone()).collect();
    assert_eq!(
        ids,
        vec![json!(0), json!(1), json!(2)],
        "row N is the engine's slot N: {rows:?}"
    );
    assert_eq!(rows[1]["is_processing"], json!(true), "the busy slot: {rows:?}");
    assert_eq!(rows[1]["state"], json!("prefill"), "the busy slot: {rows:?}");
    assert_eq!(rows[1]["ctx_used"], json!(100), "the busy slot's n_past: {rows:?}");
    for index in [0_usize, 2] {
        assert_eq!(rows[index]["is_processing"], json!(false), "the idle slot: {rows:?}");
        assert_eq!(rows[index]["state"], json!("idle"), "the idle slot: {rows:?}");
        assert_eq!(rows[index]["ctx_used"], json!(0), "the idle slot: {rows:?}");
    }
}

/// TG1b-1 round 2 (b): a hung engine cannot stall `GET /slots` - the read
/// answers within 2 * `SLOTS_READ_WAIT` (review M1), with the in-flight
/// replica's fallback rows: `max(1, facts.batch)` rows, the first
/// `min(in_flight, n)` of them busy, the rest idle (Python's `slot_table`
/// gives the oldest running requests the first rows when the engine has no
/// slot view, basalt @ 0db0a4faa `serve/service.py` 1078-1087, 1095-1125).
#[tokio::test]
async fn a_hung_engine_does_not_stall_slots() {
    // `SLOTS_READ_WAIT` of `routes/status.rs`, a private const: the read's own
    // bound, mirrored here so the elapsed assert stays honest.
    const SLOTS_READ_WAIT: Duration = Duration::from_secs(2);
    let gate = Gate::new();
    let backend = Arc::new(
        FakeBackend::builder("A")
            .gate_generate(Arc::clone(&gate))
            .slots_answer(FakeSlots::Hang)
            .build(),
    );
    let (_live_tx, live_rx) = live_watch(2, 0);
    let server = TestServer::start_with(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>], |cfg| {
        // High on purpose: a read bounded by `control_wait` (the plant P1)
        // cannot pass this test's own bound - the read must be bounded by
        // `SLOTS_READ_WAIT`, not by the server's control wait.
        cfg.control_wait = Duration::from_secs(30);
        cfg.engine_facts = EngineFacts::from_fn(|_| {
            Some(Facts {
                batch: 2,
                ..Facts::default()
            })
        })
        .with_live(BTreeMap::from([(FIRST_REPLICA, live_rx)]));
    })
    .await
    .expect("server");
    server.raise().await.expect("the engines start");
    let driver = server.driver();
    let held = tokio::spawn(async move {
        driver
            .post(
                "/v1/chat/completions",
                json!({"model": "A", "messages": [{"role": "user", "content": "hi"}]}),
            )
            .await
    });
    let mut reached = false;
    for _ in 0..300 {
        if backend.generating() == 1 {
            reached = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(reached, "the request never reached the engine");
    // The test's own bound: a hung read fails here, never past nextest's limit.
    let started = Instant::now();
    let Ok((status, rows)) = tokio::time::timeout(Duration::from_secs(8), server.get_json("/slots")).await else {
        panic!("GET /slots did not answer within 8 s: a hung engine stalled it");
    };
    let elapsed = started.elapsed();
    assert!(
        elapsed < 2 * SLOTS_READ_WAIT,
        "the read took {elapsed:?}, past 2 * SLOTS_READ_WAIT ({} s): {rows}",
        2 * SLOTS_READ_WAIT.as_secs()
    );
    assert_eq!(status, 200, "{rows}");
    let rows = rows.as_array().expect("a list");
    assert_eq!(rows.len(), 2, "max(1, batch) rows: {rows:?}");
    assert_eq!(rows[0]["is_processing"], json!(true), "the in-flight row: {rows:?}");
    assert_eq!(rows[0]["state"], json!("prefill"), "the in-flight row: {rows:?}");
    assert_eq!(rows[1]["is_processing"], json!(false), "the idle row: {rows:?}");
    assert_eq!(rows[1]["state"], json!("idle"), "the idle row: {rows:?}");
    // Release the held request and let the server stop cleanly.
    gate.release();
    let _ = tokio::time::timeout(Duration::from_secs(10), held).await;
}

/// TG1b-1 round 3, round 2's (e) reworked: round 2 padded a short table with
/// idle rows and kept the engine's own rows; Python does not. `_engine_slots`
/// (basalt @ 0db0a4faa `serve/service.py` 1089-1093) takes the engine's own
/// slot table ONLY when its length equals `total = max(1, engine.batch)`, and
/// any other length - empty, short or long - is `None`: `slot_table`
/// (1095-1125) then builds every row from the router's own live requests
/// (`slot_stats`, 1078-1087) - the fallback a failed read gets, no warn, the
/// engine having answered (ds-tg1b1-r2 MEDIUM). So the one-row table under a
/// batch of 4 with nothing in flight answers the FALLBACK: 4 idle rows, ids
/// 0..3 - the engine's own row (busy here, so round 2's pad would have kept
/// it busy) stands out.
#[tokio::test]
async fn a_short_table_is_answered_by_the_fallback_rows() {
    let backend = FakeBackend::builder("A")
        .slots_answer(FakeSlots::Rows(vec![SlotRow {
            id: 0,
            busy: true,
            n_ctx: 4096,
            n_past: 42,
            owner: None,
            live: flowtilla_engine::backend::SlotLive::default(),
        }]))
        .build();
    let (_live_tx, live_rx) = live_watch(4, 0);
    let server = TestServer::start_with(&["A"], vec![Arc::new(backend) as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.engine_facts = EngineFacts::from_fn(|_| {
            Some(Facts {
                batch: 4,
                ..Facts::default()
            })
        })
        .with_live(BTreeMap::from([(FIRST_REPLICA, live_rx)]));
    })
    .await
    .expect("server");
    let (status, rows) = server.get_json("/slots").await;
    assert_eq!(status, 200, "{rows}");
    let rows = rows.as_array().expect("a list");
    assert_eq!(rows.len(), 4, "max(1, batch) rows, the fallback's: {rows:?}");
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(row["id"], json!(index), "the ids run 0..n: {rows:?}");
        assert_eq!(row["is_processing"], json!(false), "nothing is in flight: {rows:?}");
        assert_eq!(row["state"], json!("idle"), "nothing is in flight: {rows:?}");
        assert_eq!(row["ctx_used"], json!(0), "nothing is in flight: {rows:?}");
    }
}

/// TG1b-1 round 2 (c): an engine with no slot table - the fake's default, the
/// `EngineError::Unsupported` every backend without one answers - still owes
/// `max(1, facts.batch)` rows for a loaded replica (Python's
/// `total = max(1, engine.batch)`, basalt @ 0db0a4faa `serve/service.py`
/// 1080, 1086), ids 0..n, and with nothing in flight every one of them idle.
#[tokio::test]
async fn an_unsupported_engine_answers_max_one_batch_idle_rows() {
    let (_live_tx, live_rx) = live_watch(4, 0);
    let server = TestServer::start_with(&["A"], vec![fake_backend("A")], |cfg| {
        cfg.engine_facts = EngineFacts::from_fn(|_| {
            Some(Facts {
                batch: 4,
                ..Facts::default()
            })
        })
        .with_live(BTreeMap::from([(FIRST_REPLICA, live_rx)]));
    })
    .await
    .expect("server");
    let (status, rows) = server.get_json("/slots").await;
    assert_eq!(status, 200, "{rows}");
    let rows = rows.as_array().expect("a list");
    assert_eq!(rows.len(), 4, "max(1, batch) rows: {rows:?}");
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(row["id"], json!(index), "the ids run 0..n: {rows:?}");
        assert_eq!(row["is_processing"], json!(false), "nothing is in flight: {rows:?}");
        assert_eq!(row["state"], json!("idle"), "nothing is in flight: {rows:?}");
    }
}

/// TG1b-1 round 2 (d): a configured model the router holds no engine for
/// stands out of the answer - Python's not-alive `[]`
/// (`serve/handler.py` 921-922) - while the models it does hold engines for
/// answer theirs. (The other half of "not loaded", a model with no resident
/// replica at all, is the core's `views::slot_targets`, which the router's
/// views tests cover.)
#[tokio::test]
async fn a_configured_model_with_no_engine_stands_out_of_the_answer() {
    let server = TestServer::start_with(&["A", "B"], vec![fake_backend("A")], |cfg| {
        cfg.co_resident = true;
    })
    .await
    .expect("server");
    let (status, rows) = server.get_json("/slots").await;
    assert_eq!(status, 200, "{rows}");
    let rows = rows.as_array().expect("a list");
    assert_eq!(rows.len(), 1, "only the model with an engine answers: {rows:?}");
    assert_eq!(rows[0]["resident"], json!("A"), "{rows:?}");
}

/// TG1b-1 round 3 (f): a table one row short - the engine answers 2 rows
/// under a batch of 3 - is not Python's `total`, so it is not the engine's
/// table that answers: `_engine_slots` (basalt @ 0db0a4faa `serve/service.py`
/// 1089-1093) takes the engine's own slot table ONLY when its length equals
/// `total`, and `slot_table` (1095-1125) then builds every row from the
/// router's own live requests (`slot_stats`, 1078-1087) - the fallback a
/// failed read gets, no warn, the engine having answered (ds-tg1b1-r2
/// MEDIUM). 3 rows, ids 0, 1, 2, the one request held in flight row 0 busy;
/// round 2's pad kept the engine's two idle rows instead.
#[tokio::test]
async fn a_two_row_table_under_a_batch_of_three_answers_the_fallback_rows() {
    let gate = Gate::new();
    let backend = Arc::new(
        FakeBackend::builder("A")
            .gate_generate(Arc::clone(&gate))
            .slots_answer(FakeSlots::Rows(vec![
                SlotRow {
                    id: 0,
                    busy: false,
                    n_ctx: 4096,
                    n_past: 0,
                    owner: None,
                    live: flowtilla_engine::backend::SlotLive::default(),
                },
                SlotRow {
                    id: 1,
                    busy: false,
                    n_ctx: 4096,
                    n_past: 0,
                    owner: None,
                    live: flowtilla_engine::backend::SlotLive::default(),
                },
            ]))
            .build(),
    );
    let (_live_tx, live_rx) = live_watch(3, 0);
    let server = TestServer::start_with(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.engine_facts = EngineFacts::from_fn(|_| {
            Some(Facts {
                batch: 3,
                ..Facts::default()
            })
        })
        .with_live(BTreeMap::from([(FIRST_REPLICA, live_rx)]));
    })
    .await
    .expect("server");
    server.raise().await.expect("the engines start");
    let driver = server.driver();
    let held = tokio::spawn(async move {
        driver
            .post(
                "/v1/chat/completions",
                json!({"model": "A", "messages": [{"role": "user", "content": "hi"}]}),
            )
            .await
    });
    let mut reached = false;
    for _ in 0..300 {
        if backend.generating() == 1 {
            reached = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(reached, "the request never reached the engine");
    let (status, rows) = server.get_json("/slots").await;
    assert_eq!(status, 200, "{rows}");
    let rows = rows.as_array().expect("a list");
    assert_eq!(rows.len(), 3, "max(1, batch) rows, the fallback's: {rows:?}");
    let ids: Vec<Value> = rows.iter().map(|row| row["id"].clone()).collect();
    assert_eq!(ids, vec![json!(0), json!(1), json!(2)], "the ids run 0..n: {rows:?}");
    assert_eq!(rows[0]["is_processing"], json!(true), "the in-flight row: {rows:?}");
    assert_eq!(rows[0]["state"], json!("prefill"), "the in-flight row: {rows:?}");
    for index in [1_usize, 2] {
        assert_eq!(rows[index]["is_processing"], json!(false), "the idle row: {rows:?}");
        assert_eq!(rows[index]["state"], json!("idle"), "the idle row: {rows:?}");
        assert_eq!(rows[index]["ctx_used"], json!(0), "the idle row: {rows:?}");
    }
    gate.release();
    let _ = tokio::time::timeout(Duration::from_secs(10), held).await;
}

/// TG1b-1 round 3 (g): an over-long table - the engine answers 4 rows under a
/// batch of 2 - is not Python's `total` either: `_engine_slots` (basalt @
/// 0db0a4faa `serve/service.py` 1089-1093) keeps the engine's table only at
/// its exact length, so the read answers the fallback rows (ds-tg1b1-r2
/// MEDIUM): 2 rows, ids 0, 1, idle with nothing in flight - round 2's pad
/// kept all four rows, the busy one among them.
#[tokio::test]
async fn an_over_long_table_answers_the_fallback_rows() {
    let backend = FakeBackend::builder("A")
        .slots_answer(FakeSlots::Rows(vec![
            SlotRow {
                id: 0,
                busy: false,
                n_ctx: 4096,
                n_past: 0,
                owner: None,
                live: flowtilla_engine::backend::SlotLive::default(),
            },
            SlotRow {
                id: 1,
                busy: true,
                n_ctx: 4096,
                n_past: 10,
                owner: None,
                live: flowtilla_engine::backend::SlotLive::default(),
            },
            SlotRow {
                id: 2,
                busy: false,
                n_ctx: 4096,
                n_past: 0,
                owner: None,
                live: flowtilla_engine::backend::SlotLive::default(),
            },
            SlotRow {
                id: 3,
                busy: false,
                n_ctx: 4096,
                n_past: 0,
                owner: None,
                live: flowtilla_engine::backend::SlotLive::default(),
            },
        ]))
        .build();
    let (_live_tx, live_rx) = live_watch(2, 0);
    let server = TestServer::start_with(&["A"], vec![Arc::new(backend) as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.engine_facts = EngineFacts::from_fn(|_| {
            Some(Facts {
                batch: 2,
                ..Facts::default()
            })
        })
        .with_live(BTreeMap::from([(FIRST_REPLICA, live_rx)]));
    })
    .await
    .expect("server");
    let (status, rows) = server.get_json("/slots").await;
    assert_eq!(status, 200, "{rows}");
    let rows = rows.as_array().expect("a list");
    assert_eq!(rows.len(), 2, "max(1, batch) rows, the fallback's: {rows:?}");
    let ids: Vec<Value> = rows.iter().map(|row| row["id"].clone()).collect();
    assert_eq!(ids, vec![json!(0), json!(1)], "the ids run 0..n: {rows:?}");
    for row in rows {
        assert_eq!(row["is_processing"], json!(false), "nothing is in flight: {rows:?}");
        assert_eq!(row["state"], json!("idle"), "nothing is in flight: {rows:?}");
        assert_eq!(row["ctx_used"], json!(0), "nothing is in flight: {rows:?}");
    }
}

/// TG1b-1 round 3 (h): an exact table stands - but renumbered. Row N is the
/// engine's slot N whatever id the engine gave it (basalt @ 0db0a4faa
/// `serve/service.py` 1089-1093 `_engine_slots`, 1095-1125 `slot_table`): the
/// engine's ids 7 and 9 answer as 0 and 1, the busy one's `ctx_used` keeping
/// its `n_past`.
#[tokio::test]
async fn an_exact_table_is_renumbered_from_zero() {
    let backend = FakeBackend::builder("A")
        .slots_answer(FakeSlots::Rows(vec![
            SlotRow {
                id: 7,
                busy: false,
                n_ctx: 4096,
                n_past: 0,
                owner: None,
                live: flowtilla_engine::backend::SlotLive::default(),
            },
            SlotRow {
                id: 9,
                busy: true,
                n_ctx: 4096,
                n_past: 50,
                owner: None,
                live: flowtilla_engine::backend::SlotLive::default(),
            },
        ]))
        .build();
    let (_live_tx, live_rx) = live_watch(2, 0);
    let server = TestServer::start_with(&["A"], vec![Arc::new(backend) as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.engine_facts = EngineFacts::from_fn(|_| {
            Some(Facts {
                batch: 2,
                ..Facts::default()
            })
        })
        .with_live(BTreeMap::from([(FIRST_REPLICA, live_rx)]));
    })
    .await
    .expect("server");
    let (status, rows) = server.get_json("/slots").await;
    assert_eq!(status, 200, "{rows}");
    let rows = rows.as_array().expect("a list");
    assert_eq!(rows.len(), 2, "the engine's two rows stand: {rows:?}");
    let ids: Vec<Value> = rows.iter().map(|row| row["id"].clone()).collect();
    assert_eq!(ids, vec![json!(0), json!(1)], "row N is the engine's slot N: {rows:?}");
    assert_eq!(rows[0]["is_processing"], json!(false), "the idle slot: {rows:?}");
    assert_eq!(rows[0]["state"], json!("idle"), "the idle slot: {rows:?}");
    assert_eq!(rows[1]["is_processing"], json!(true), "the busy slot: {rows:?}");
    assert_eq!(rows[1]["state"], json!("prefill"), "the busy slot: {rows:?}");
    assert_eq!(rows[1]["ctx_used"], json!(50), "the busy slot's n_past: {rows:?}");
}

/// TG1b-1 round 3 (i): in flight above the batch - three requests held while
/// the batch is 2 and the engine's read is `Unsupported` - the fallback's
/// busy count is capped at the row count: 2 rows, both busy, never a third
/// row (the row count is Python's `total = max(1, batch)`, fixed by the
/// engine's facts, `serve/service.py` 1089-1093).
#[tokio::test]
async fn in_flight_above_the_batch_answers_every_row_busy() {
    let gate = Gate::new();
    let backend = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate)).build());
    let (_live_tx, live_rx) = live_watch(2, 0);
    let server = TestServer::start_with(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.engine_facts = EngineFacts::from_fn(|_| {
            Some(Facts {
                batch: 2,
                ..Facts::default()
            })
        })
        .with_live(BTreeMap::from([(FIRST_REPLICA, live_rx)]));
    })
    .await
    .expect("server");
    server.raise().await.expect("the engines start");
    let mut held = Vec::new();
    for _ in 0..3 {
        let driver = server.driver();
        held.push(tokio::spawn(async move {
            driver
                .post(
                    "/v1/chat/completions",
                    json!({"model": "A", "messages": [{"role": "user", "content": "hi"}]}),
                )
                .await
        }));
    }
    let mut reached = false;
    for _ in 0..300 {
        if backend.generating() == 3 {
            reached = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(reached, "the three requests never all reached the engine");
    let (status, rows) = server.get_json("/slots").await;
    assert_eq!(status, 200, "{rows}");
    let rows = rows.as_array().expect("a list");
    assert_eq!(rows.len(), 2, "max(1, batch) rows, never more: {rows:?}");
    for row in rows {
        assert_eq!(row["is_processing"], json!(true), "every row busy: {rows:?}");
        assert_eq!(row["state"], json!("prefill"), "every row busy: {rows:?}");
    }
    gate.release();
    for held in held {
        let _ = tokio::time::timeout(Duration::from_secs(10), held).await;
    }
}

/// TG1b-1 round 3 (j): a failed engine read still answers - the replica is
/// loaded, so it stands in the answer with the fallback rows (2 idle rows,
/// nothing in flight) and the route answers 200 (ds-tg1b1-r2 MEDIUM: the
/// fallback is the answer of a read that failed too).
#[tokio::test]
async fn a_failed_slots_read_answers_the_fallback_rows() {
    let backend = FakeBackend::builder("A")
        .slots_answer(FakeSlots::Fail("the engine's slots read failed".to_string()))
        .build();
    let (_live_tx, live_rx) = live_watch(2, 0);
    let server = TestServer::start_with(&["A"], vec![Arc::new(backend) as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.engine_facts = EngineFacts::from_fn(|_| {
            Some(Facts {
                batch: 2,
                ..Facts::default()
            })
        })
        .with_live(BTreeMap::from([(FIRST_REPLICA, live_rx)]));
    })
    .await
    .expect("server");
    let (status, rows) = server.get_json("/slots").await;
    assert_eq!(status, 200, "{rows}");
    let rows = rows.as_array().expect("a list");
    assert_eq!(rows.len(), 2, "max(1, batch) rows, the fallback's: {rows:?}");
    let ids: Vec<Value> = rows.iter().map(|row| row["id"].clone()).collect();
    assert_eq!(ids, vec![json!(0), json!(1)], "the ids run 0..n: {rows:?}");
    for row in rows {
        assert_eq!(row["is_processing"], json!(false), "nothing is in flight: {rows:?}");
        assert_eq!(row["state"], json!("idle"), "nothing is in flight: {rows:?}");
    }
}

/// TG1b-1 round 3 (k): the two replicas' engine reads run CONCURRENTLY
/// (review M1): a two-replica pool whose two engines both hang answers
/// `GET /slots` within 1.9 * `SLOTS_READ_WAIT` (3.8 s, ds-tg1b1-r3 LOW: two
/// 2 s timers need headroom) - two serial reads would take twice the bound,
/// the concurrent pair one.
#[tokio::test]
async fn two_hung_replicas_answer_together() {
    // `SLOTS_READ_WAIT` of `routes/status.rs`, a private const: mirrored here
    // so the elapsed assert stays honest (as in round 2's (b)).
    const SLOTS_READ_WAIT: Duration = Duration::from_secs(2);
    let backends: Vec<Arc<dyn ReplicaBackend>> = vec![
        Arc::new(FakeBackend::builder("A").slots_answer(FakeSlots::Hang).build()),
        Arc::new(FakeBackend::builder("A").slots_answer(FakeSlots::Hang).build()),
    ];
    let (_live_tx_a, live_rx_a) = live_watch(2, 0);
    let (_live_tx_b, live_rx_b) = live_watch(2, 0);
    let server = TestServer::start_pool_with("A", backends, |cfg| {
        cfg.engine_facts = EngineFacts::from_fn(|_| {
            Some(Facts {
                batch: 2,
                ..Facts::default()
            })
        })
        .with_live(BTreeMap::from([
            (FIRST_REPLICA, live_rx_a),
            (SECOND_REPLICA, live_rx_b),
        ]));
    })
    .await
    .expect("server");
    // The test's own bound: a stalled read fails here, never past nextest's.
    let started = Instant::now();
    let Ok((status, rows)) = tokio::time::timeout(Duration::from_secs(8), server.get_json("/slots")).await else {
        panic!("GET /slots did not answer within 8 s: two hung replicas stalled it");
    };
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs_f64(1.9 * SLOTS_READ_WAIT.as_secs_f64()),
        "the read took {elapsed:?}, past 1.9 * SLOTS_READ_WAIT ({} s): {rows}",
        1.9 * SLOTS_READ_WAIT.as_secs_f64()
    );
    assert_eq!(status, 200, "{rows}");
    let rows = rows.as_array().expect("a list");
    assert_eq!(rows.len(), 4, "both replicas answer their max(1, batch) rows: {rows:?}");
    for row in rows {
        assert_eq!(row["is_processing"], json!(false), "nothing is in flight: {rows:?}");
        assert_eq!(row["state"], json!("idle"), "nothing is in flight: {rows:?}");
    }
}

/// Python: the `/v1/load` + `/v1/unload` round trip on the fake engine
/// (`serve/handler.py` 668-695, `test_loading.py`): Python's answer is 200
/// `{"status": "loaded"}` then 200 `{"status": "unloaded"}`; a model nothing
/// has is the 404 `{"error": {"message": "model not found"}}`.
///
/// `Unload` landed with task 5e (rule F10, `docs/design-rules-scheduling.md` §4)
/// and F9's load turn with the load's answer (rule F9, §4): the handler's
/// `/v1/load` takes a normal turn (T1), the fake backend's start-up load leaves
/// A resident and idle - the Python's shape for `router.load` of a loaded model
/// (L686-699): `ensure_loaded` is a no-op, so the turn is granted at once and
/// answered with the 200 `{"status": "loaded"}` (the `v1_status` figures wait
/// for the metrics view, task 6b-2). A is resident and idle, so the unload ends
/// its engine and answers 200 `{"status": "unloaded"}` - the Python's 200 for
/// `router.unload` of an idle resident (`serve/router.py` L837-884). A model
/// with a turn of it queued, a swap under way over it or a request running on
/// it is `busy` (L849-855), which `/v1/unload` answers 409 `model_busy` and the
/// bare `/unload` 409 `{"status": "busy"}`.
///
/// The 404 and the `/load`-only `_control_body` checks (Python 628, 963-991)
/// are fully asserted.
#[tokio::test]
async fn v1_load_unload_round_trip_on_the_fake() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    for path in ["/v1/load", "/v1/unload", "/models/load", "/models/unload"] {
        let (status, body) = server.post(path, json!({"model": "NOPE"})).await;
        assert_eq!(status, 404, "{path}: {body}");
        assert_eq!(body, json!({"error": {"message": "model not found"}}), "{path}");
    }
    for path in ["/v1/load", "/models/load"] {
        let (status, body) = server.post(path, json!({"model": "A"})).await;
        assert_eq!(status, 200, "{path}: {body}");
        assert_eq!(body, json!({"status": "loaded"}), "{path}");
        let (status, body) = server.post(path, json!({})).await;
        assert_eq!(status, 200, "{path} (the shown model): {body}");
        assert_eq!(body, json!({"status": "loaded"}), "{path}");
    }
    // F10: A is resident and idle, so the unload ends its engine and answers
    // `{"status": "unloaded"}` - the Python's 200 for `router.unload` of an idle
    // resident (`serve/router.py` L837-884).
    let (status, body) = server.post("/v1/unload", json!({"model": "A"})).await;
    assert_eq!(status, 200, "/v1/unload: {body}");
    assert_eq!(body, json!({"status": "unloaded"}), "/v1/unload: {body}");
    // A is out now, so the same unload on the other route is F10's "not loaded".
    let (status, body) = server.post("/models/unload", json!({"model": "A"})).await;
    assert_eq!(status, 200, "/models/unload: {body}");
    assert_eq!(body, json!({"status": "not loaded"}), "/models/unload: {body}");
    // `/load` and `/unload` take the `_control_body` path Python runs before
    // any body parsing (serve/handler.py 628): its own 413 sentence and its
    // own 400, both without an error type.
    let (status, body) = server.post_json("/load", vec![b' '; 65536 + 1], &[]).await;
    assert_eq!(status, 413, "{body}");
    assert_eq!(
        body,
        json!({"error": {"message": "control request body is limited to 64 KiB"}})
    );
    let big_cl = Request::builder()
        .method(axum::http::Method::POST)
        .uri(format!("{}/unload", server.url()))
        .header(axum::http::header::HOST, "127.0.0.1")
        .header(axum::http::header::CONTENT_TYPE, "application/json")
        .header(axum::http::header::CONTENT_LENGTH, "abc")
        .body(Body::empty());
    if let Ok(req) = big_cl {
        let (status, body) = server.request(req).await;
        assert_eq!(status, 400, "{body}");
        assert_eq!(body, json!({"error": {"message": "invalid Content-Length"}}));
    }
}

/// `/health`, `/api/health` without a key and `/v1/models`, `/models` with
/// the configured models under both keys (Python `serve/handler.py` 560-568,
/// 585-589 - "data" is the OpenAI list shape, "models" what newer Codex
/// builds decode).
#[tokio::test]
async fn health_and_models_answer_the_configured_server() {
    let server = TestServer::start_with(&["A", "B"], vec![fake_backend("A"), fake_backend("B")], |cfg| {
        cfg.api_key = "k".to_string();
    })
    .await
    .expect("server");
    for path in ["/health", "/api/health"] {
        let (status, body) = server.get_json(path).await;
        assert_eq!(status, 200, "{path}: {body}");
        assert_eq!(body["status"], "ok");
    }
    let (status, body) = server.get_json("/v1/models").await;
    assert_eq!(status, 401, "{body}");
    let (status, body) = server
        .request(
            Request::get(format!("{}/v1/models", server.url()))
                .header("host", "127.0.0.1")
                .header("authorization", "Bearer k")
                .body(Body::empty())
                .unwrap_or_else(|_| Request::new(Body::empty())),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["object"], "list");
    let ids: Vec<&str> = body["data"]
        .as_array()
        .map_or_else(Vec::new, |d| d.iter().filter_map(|m| m["id"].as_str()).collect());
    assert_eq!(ids, vec!["A", "B"]);
    assert_eq!(body["models"], body["data"]);
}

fn entry(alias: &str, path: &str) -> flowtilla_config::schema::ModelEntry {
    flowtilla_config::schema::ModelEntry {
        path: path.to_string(),
        argv: vec!["--alias".to_string(), alias.to_string()],
        shared_words: Vec::new(),
        own_words: Vec::new(),
        placements: Vec::new(),
    }
}

fn config_of(models: Vec<flowtilla_config::schema::ModelEntry>) -> flowtilla_config::schema::ConfigFile {
    flowtilla_config::schema::ConfigFile {
        server_argv: Vec::new(),
        models,
    }
}

/// Python: `serve/tests/test_router.py::Names::test_two_entries_cannot_share_a_name_or_a_conversation_folder`
/// (`basalt-slots-live` 967-978). This is the start-up config check
/// (`server.check_models`), and the alias half lives in
/// `flowtilla_config::schema::check_duplicate_aliases`. The conversation-
/// folder half ("share the conversation folder") has no Rust counterpart
/// yet: the start-up that runs these checks is task 12c's, and the folder
/// rule with it.
#[test]
fn two_entries_cannot_share_a_name() {
    let shared = flowtilla_config::schema::check_duplicate_aliases(&config_of(vec![
        entry("A", "models/one.basalt"),
        entry("A", "models/two.basalt"),
    ]));
    let message = shared.expect_err("two aliases of one name");
    assert!(message.contains("names two models"), "{message}");
    flowtilla_config::schema::check_duplicate_aliases(&config_of(vec![
        entry("A", "models/one.basalt"),
        entry("B", "models/two.basalt"),
    ]))
    .expect("distinct aliases");
}

/// Python: `serve/tests/test_router.py::Names::test_two_aliases_may_share_one_model_file`
/// (`basalt-slots-live` 980-990): the file's name is a request route, not an
/// identity - two profiles of one file each carry their own alias, and only
/// duplicate aliases are refused.
#[test]
fn two_aliases_may_share_one_model_file() {
    let one = "models/Qwen3.8-27B.basalt";
    flowtilla_config::schema::check_duplicate_aliases(&config_of(vec![
        entry("qwen3.8-27b", one),
        entry("qwen3.8-27b-vision", one),
    ]))
    .expect("two aliases of one file");
    let twice =
        flowtilla_config::schema::check_duplicate_aliases(&config_of(vec![entry("same", one), entry("same", one)]));
    assert!(twice.is_err());
}

/// The busy rig for the two unload-body tests below: A's engine is up and one
/// turn of it runs - the request's generation is held on the gate, so the
/// request is inside the engine (`generating() == 1`, counted before the gate
/// wait, `flowtilla-engine`'s `fake.rs`) and the router holds its turn, which
/// makes `router.unload` of A `busy` (`serve/router.py` L849-855) for as long
/// as the gate holds. Returns the server, the gate (to release) and the held
/// request's task (to let it finish).
async fn busy_a() -> (TestServer, Arc<Gate>, tokio::task::JoinHandle<(u16, Value)>) {
    let gate = Gate::new();
    let backend = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate)).build());
    let server = TestServer::start(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>])
        .await
        .expect("server");
    server.raise().await.expect("the engines start");
    let driver = server.driver();
    let held = tokio::spawn(async move {
        driver
            .post(
                "/v1/chat/completions",
                json!({"model": "A", "messages": [{"role": "user", "content": "hi"}]}),
            )
            .await
    });
    let mut reached = false;
    for _ in 0..300 {
        if backend.generating() == 1 {
            reached = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(reached, "the request never reached the engine");
    (server, gate, held)
}

/// Python: `serve/handler.py` 635-641 - the bare `/unload` of a busy model is
/// the bare status body at 409: `self._json(409 if r == "busy" else 200,
/// {"status": r})` (641). It is not the `model_busy` error object the `/v1/`
/// routes answer; the two routes split the busy answer (review item a).
#[tokio::test]
async fn the_bare_unload_of_a_busy_model_is_the_bare_status_body() {
    let (server, gate, held) = busy_a().await;
    let (status, body) = server.post_json("/unload", b"{}".to_vec(), &[]).await;
    assert_eq!(status, 409, "{body}");
    assert_eq!(body, json!({"status": "busy"}), "{body}");
    gate.release();
    let _ = tokio::time::timeout(Duration::from_secs(10), held).await;
}

/// Python: `serve/handler.py` 673-684, 868-869 - `/v1/unload` of a busy model
/// raises `ModelBusy("a request is running or queued")` (684) and the
/// `except ModelBusy` arm answers the 409 error object (868-869):
/// `{"error": {"type": "model_busy", "message": str(e)}}`. It is not the bare
/// status body the bare `/unload` answers; the two routes split the busy
/// answer (review item a).
#[tokio::test]
async fn the_v1_unload_of_a_busy_model_is_the_model_busy_error() {
    let (server, gate, held) = busy_a().await;
    let (status, body) = server.post("/v1/unload", json!({"model": "A"})).await;
    assert_eq!(status, 409, "{body}");
    assert_eq!(
        body,
        json!({"error": {"type": "model_busy", "message": "a request is running or queued"}}),
        "{body}"
    );
    gate.release();
    let _ = tokio::time::timeout(Duration::from_secs(10), held).await;
}

/// TG1b-1 round 4: an exact table whose rows are all idle while requests run
/// marks the first min(in_flight, total) rows busy - Python takes the
/// engine's busy rows only when its view has an owner (basalt @ 0db0a4faa
/// `serve/service.py` 1108 `if owners:`), else the oldest live requests take
/// rows 0..active (1115-1116). Batch 3, three idle engine rows, two requests
/// in flight: rows 0-1 busy, row 2 idle.
#[tokio::test]
async fn an_all_idle_exact_table_marks_the_in_flight_rows_busy() {
    let busy = held_slots(3, 2, None).await;
    assert_eq!(
        busy,
        vec![json!(true), json!(true), json!(false)],
        "the oldest two take rows 0-1"
    );
}

/// TG1b-1 round 4 (ds-tg1b1-r3 MEDIUM): a request the engine still queues
/// takes no row - Python's `active = max(0, min(total, running - waiting))`
/// with `waiting` the engine's `queue_depth()` (basalt @ 0db0a4faa
/// `serve/service.py` 1078-1087). Batch 4, four idle engine rows, four
/// requests in flight, the engine reporting 3 queued: one row busy.
#[tokio::test]
async fn requests_the_engine_still_queues_take_no_row() {
    let busy = held_slots(4, 4, Some(3)).await;
    assert_eq!(
        busy,
        vec![json!(true), json!(false), json!(false), json!(false)],
        "4 in flight less 3 queued: one row busy"
    );
}

/// TG1b-1 round 4: an engine that reports no queue depth leaves the in-flight
/// count as it is - the same four requests take all four rows.
#[tokio::test]
async fn without_a_queue_depth_every_in_flight_request_takes_a_row() {
    let busy = held_slots(4, 4, None).await;
    assert_eq!(
        busy,
        vec![json!(true); 4],
        "no depth reported: every request takes a row"
    );
}

/// The `is_processing` column of `GET /slots` for one replica whose engine
/// answers `batch` idle rows and `queue_depth`, with `in_flight` requests
/// held at the engine's gate.
async fn held_slots(batch: u32, in_flight: usize, queue_depth: Option<u32>) -> Vec<Value> {
    let gate = Gate::new();
    let rows = (0..batch)
        .map(|id| SlotRow {
            id,
            busy: false,
            n_ctx: 4096,
            n_past: 0,
            owner: None,
            live: flowtilla_engine::backend::SlotLive::default(),
        })
        .collect();
    let backend = Arc::new(
        FakeBackend::builder("A")
            .gate_generate(Arc::clone(&gate))
            .slots_answer(FakeSlots::Rows(rows))
            .queue_depth(queue_depth)
            .build(),
    );
    let (_live_tx, live_rx) = live_watch(batch, 0);
    let server = TestServer::start_with(
        &["A"],
        vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>],
        move |cfg| {
            cfg.engine_facts = EngineFacts::from_fn(move |_| {
                Some(Facts {
                    batch,
                    ..Facts::default()
                })
            })
            .with_live(BTreeMap::from([(FIRST_REPLICA, live_rx)]));
        },
    )
    .await
    .expect("server");
    server.raise().await.expect("the engines start");
    let mut held = Vec::new();
    for _ in 0..in_flight {
        let driver = server.driver();
        held.push(tokio::spawn(async move {
            driver
                .post(
                    "/v1/chat/completions",
                    json!({"model": "A", "messages": [{"role": "user", "content": "hi"}]}),
                )
                .await
        }));
    }
    let mut reached = false;
    for _ in 0..300 {
        if backend.generating() == in_flight {
            reached = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(reached, "the {in_flight} requests never all reached the engine");
    let (status, rows) = server.get_json("/slots").await;
    assert_eq!(status, 200, "{rows}");
    let rows = rows.as_array().expect("a list").clone();
    assert_eq!(rows.len(), batch as usize, "the exact table's rows: {rows:?}");
    gate.release();
    for held in held {
        let _ = tokio::time::timeout(Duration::from_secs(10), held).await;
    }
    rows.iter().map(|row| row["is_processing"].clone()).collect()
}

/// TG1b-1 round 4 (review LOW): an empty table is not Python's `total`
/// either (`_engine_slots`, basalt @ 0db0a4faa `serve/service.py`
/// 1089-1093): batch 2, nothing in flight - the fallback's 2 idle rows.
#[tokio::test]
async fn an_empty_table_answers_the_fallback_rows() {
    let backend = Arc::new(
        FakeBackend::builder("A")
            .slots_answer(FakeSlots::Rows(Vec::new()))
            .build(),
    );
    let (_live_tx, live_rx) = live_watch(2, 0);
    let server = TestServer::start_with(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.engine_facts = EngineFacts::from_fn(|_| {
            Some(Facts {
                batch: 2,
                ..Facts::default()
            })
        })
        .with_live(BTreeMap::from([(FIRST_REPLICA, live_rx)]));
    })
    .await
    .expect("server");
    server.raise().await.expect("the engines start");
    let (status, rows) = server.get_json("/slots").await;
    assert_eq!(status, 200, "{rows}");
    let rows = rows.as_array().expect("a list");
    let ids: Vec<Value> = rows.iter().map(|row| row["id"].clone()).collect();
    assert_eq!(ids, vec![json!(0), json!(1)], "max(1, batch) rows, ids 0..n: {rows:?}");
    for row in rows {
        assert_eq!(row["is_processing"], json!(false), "nothing in flight: {rows:?}");
    }
}
