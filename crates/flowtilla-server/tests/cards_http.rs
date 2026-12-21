//! The card routes over HTTP (task 6b-1's surface, the review's items 1, 3,
//! 4, 5): the R2.2 booking, the R2.5 answer table and the R2.6 release with
//! its named holder, driven through the real router actor.
//!
//! These are the answers the awaited ones are: a reserve's answer is keyed
//! to the reserve's turn and arrives as a `Reply::Reserved` effect on a
//! LATER event than the POST's own command - the drain's completion, the
//! answer window's `Tick`, a release - so a test that only reads the effect
//! list (the Core-level ports) cannot see the routing, and a test that only
//! reads the status cannot see the body. Both are read here: the status and
//! the parsed JSON body (an answer that is not JSON is a `Value::String`,
//! which the `body["status"]` reads below refuse), through
//! `TestServer` + `FakeBackend` (`src/testing.rs`).
//!
//! Requests run in-process through axum's tower `oneshot` (reqwest is banned
//! here); `TestServer` binds 127.0.0.1:0 for its `url()`.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::fake_api::Gate;
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};

/// The message every chat test sends: one user turn.
fn chat(model: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})
}

/// Wait, bounded, for `cond`: the engine's bookkeeping and the router's view
/// both land from spawned tasks, so a test reads them after a poll rather
/// than after a sleep. The bound is a deadline, so a slow machine costs the
/// poll's patience, not its reach.
async fn wait_for(mut cond: impl FnMut() -> bool) -> bool {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    while tokio::time::Instant::now() < deadline {
        if cond() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    false
}

/// Wait, bounded, for the card view to show `holder` standing for `card`
/// (R2.9's `reserved_by`): the reserve books its hold in its own command, so
/// the view shows it while the POST still waits.
async fn wait_for_reserved(server: &TestServer, card: usize, holder: &str) -> bool {
    for _ in 0..300 {
        let (status, state) = server.get_json("/v1/cards").await;
        if status == 200 && state["cards"][card]["reserved_by"] == json!(holder) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    false
}

/// A co-resident two-card server (R2.2 step 5 needs co-residency on) with
/// both engines up: `A` stands on card 0, `B` on card 1. The control wait is
/// long enough for a reserve's answer window (R2.5's `HOLD_ANSWER_S`, 1 s)
/// to run out inside one POST - the pending answer is the window's, not the
/// POST's own event's.
async fn co_resident(backends: Vec<Arc<dyn ReplicaBackend>>) -> TestServer {
    let server = TestServer::start_with(&["A", "B"], backends, |cfg| {
        cfg.co_resident = true;
        cfg.control_wait = Duration::from_secs(5);
    })
    .await
    .expect("server");
    server.raise().await.expect("the engines start");
    server
}

/// The server with a chat turn held on the gate over model B (card 1): the
/// turn is running in the core - the engine holds the reply - while the test
/// reserves the card B stands on, which is what holds a hold's drain back
/// (R2.3). Returns the server, B's engine (to read its bookkeeping), the
/// gate and the held turn's task.
async fn server_with_a_running_turn() -> (
    TestServer,
    Arc<FakeBackend>,
    Arc<Gate>,
    tokio::task::JoinHandle<(u16, Value)>,
) {
    let gate = Gate::new();
    let engine = Arc::new(FakeBackend::builder("B").gate_generate(Arc::clone(&gate)).build());
    let server = co_resident(vec![fake_backend("A"), Arc::clone(&engine) as Arc<dyn ReplicaBackend>]).await;
    let driver = server.driver();
    let held = tokio::spawn(async move { driver.post("/v1/chat/completions", chat("B")).await });
    assert!(
        wait_for(|| engine.generating() == 1).await,
        "the turn never reached the engine"
    );
    (server, engine, gate, held)
}

/// Card-share on: every `/v1/cards` row carries `"over_budget"` and `"usage"`
/// after `last_error` (docs/card-share-design.md); with no model over budget
/// `over_budget` is `[]`. Off (the default): both keys are absent, the row
/// byte-for-byte as before.
#[tokio::test]
async fn cards_carry_over_budget_and_usage_only_with_card_share() {
    let server = TestServer::start_with(&["A"], vec![fake_backend("A")], |cfg| {
        cfg.card_share = true;
    })
    .await
    .expect("server");
    let (status, state) = server.get_json("/v1/cards").await;
    assert_eq!(status, 200, "{state}");
    let row = &state["cards"][0];
    assert!(
        row.as_object().is_some_and(|object| object.contains_key("over_budget")),
        "card-share on must carry over_budget: {state}"
    );
    assert_eq!(row["over_budget"], json!([]), "{state}");
    assert!(
        row.as_object().is_some_and(|object| object.contains_key("usage")),
        "card-share on must carry usage: {state}"
    );
    assert!(row["usage"].is_array(), "{state}");

    let server = TestServer::start_with(&["A"], vec![fake_backend("A")], |_| {})
        .await
        .expect("server");
    let (status, state) = server.get_json("/v1/cards").await;
    assert_eq!(status, 200, "{state}");
    let row = &state["cards"][0];
    let Value::Object(object) = row else {
        panic!("card-share off must answer a card row object, not {row}: {state}");
    };
    assert!(
        !object.contains_key("over_budget"),
        "card-share off must not carry over_budget: {state}"
    );
    assert!(
        !object.contains_key("usage"),
        "card-share off must not carry usage: {state}"
    );
}

/// Python: `serve/tests/test_router.py::CardReserve::test_reserve_unloads_the_model_on_the_card`
/// - the reserve over the card a model stands on: the drain ends B's engine,
///   the hold lands `Resident`, and the POST answers the 200 `ok` the Python
///   asserts with the fresh card view behind it (R2.5 step 12). The answer
///   is the awaited one: it comes from the drain's completion - a later
///   event than the POST's own command - so it only reaches the POST when
///   the router keys it to the reserve's turn (the review's item 1: without
///   the key the answer is dropped and the POST answers the bound's 503
///   though the hold landed). The body is the review's item 3: it must be
///   JSON, `{**result, **card_state()}`.
#[tokio::test]
async fn a_reserve_unloads_the_model_on_the_card() {
    let backend_b = Arc::new(FakeBackend::builder("B").build());
    let server = co_resident(vec![
        fake_backend("A"),
        Arc::clone(&backend_b) as Arc<dyn ReplicaBackend>,
    ])
    .await;
    let (status, body) = server
        .post("/v1/cards", json!({"reserve": [1], "holder": "seedvr2"}))
        .await;
    assert_eq!(status, 200, "{body}");
    let Value::Object(_) = &body else {
        panic!("the answer is not a JSON object: {body:?}");
    };
    assert_eq!(body["status"], "ok", "{body}");
    // The drain ended B's engine (R2.4 step 2) and the hold stands for the
    // card (R2.9): B is out of the residents, `seedvr2` reserved the card.
    assert!(
        backend_b.unloads() >= 1,
        "the drain did not end B's engine: {:?}",
        backend_b.log().tuples()
    );
    let (status, state) = server.get_json("/v1/cards").await;
    assert_eq!(status, 200, "{state}");
    assert_eq!(state["cards"][1]["card"], 1, "{state}");
    assert_eq!(state["cards"][1]["reserved_by"], "seedvr2", "{state}");
    assert_eq!(state["cards"][1]["residents"], json!([]), "{state}");
    // The reserve's own answer carries the fresh card view (R2.5 step 12).
    assert!(body["cards"].is_array(), "{body}");
}

/// Python: `serve/tests/test_router.py::CardHoldReview::test_a_reserve_behind_a_running_turn_answers_202`
/// - a running turn holds the hold back: the POST answers 202 `pending` (the
///   review's item 5: the Rust answered 200) and the model stays on its card.
///   The `pending` answer comes from the actor's `Tick` at the end of the
///   answer window (R2.5) - a later event than the reserve's own command - so
///   it too is keyed to the reserve's turn (the review's item 1).
#[tokio::test]
async fn a_reserve_behind_a_running_turn_answers_202() {
    let (server, engine, gate, held) = server_with_a_running_turn().await;
    let (status, body) = server.post("/v1/cards", json!({"reserve": [1], "holder": "x"})).await;
    assert_eq!(status, 202, "{body}");
    let Value::Object(_) = &body else {
        panic!("the answer is not a JSON object: {body:?}");
    };
    assert_eq!(body["status"], "pending", "{body}");
    assert!(body["cards"].is_array(), "{body}");
    // The model stays on its card, and the hold stands for it meanwhile.
    let (status, state) = server.get_json("/v1/cards").await;
    assert_eq!(status, 200, "{state}");
    assert_eq!(state["cards"][1]["residents"], json!(["B"]), "{state}");
    assert_eq!(state["cards"][1]["reserved_by"], "x", "{state}");
    assert_eq!(engine.unloads(), 0, "nothing was drained behind the running turn");
    gate.release();
    let (status, _body) = held.await.expect("the chat task");
    assert_eq!(status, 200);
}

/// Python: `serve/tests/test_router.py::CardReserve::test_a_reserve_whose_hold_is_released_while_it_waits_answers_409`
/// - a release that lands while its reserve's POST still waits: the waiting
///   reserve answers 409 `released` (the hold left before the cards were
///   ready) and the release itself answers 200. The review's item 1 probe:
///   the waiting reserve's `Reply::Reserved` was routed to the release
///   command's channel, so the release POST answered the 500 "the router
///   answered hold ... to a card release" and the reserve POST the bound's
///   503. Both answers are two commands' answers: the reserve's is keyed to
///   the reserve's turn, the release's belongs to the command being handled.
#[tokio::test]
async fn a_reserve_whose_hold_is_released_while_it_waits_answers_409() {
    let (server, _engine, gate, held) = server_with_a_running_turn().await;
    // The reserve's POST waits: the hold is booked behind the running turn.
    let driver = server.driver();
    let reserve = tokio::spawn(async move {
        driver
            .post("/v1/cards", json!({"reserve": [1], "holder": "seedvr2"}))
            .await
    });
    assert!(
        wait_for_reserved(&server, 1, "seedvr2").await,
        "the reserve never booked its hold"
    );
    // The release within the wait: the holder's own release frees the hold.
    let (status, body) = server
        .post("/v1/cards", json!({"release": [1], "holder": "seedvr2"}))
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["status"], "ok", "{body}");
    // The waiting reserve answers 409, naming the release.
    let (status, body) = reserve.await.expect("the reserve task");
    assert_eq!(status, 409, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("released")),
        "{body}"
    );
    // The card is free.
    let (status, state) = server.get_json("/v1/cards").await;
    assert_eq!(status, 200, "{state}");
    assert!(state["cards"][1]["reserved_by"].is_null(), "{state}");
    gate.release();
    let (status, _body) = held.await.expect("the chat task");
    assert_eq!(status, 200);
}

/// Python: `serve/tests/test_router.py::CardReserve::test_a_release_cancels_a_pending_reservation`
/// - the reservation answered `pending` is still booked when the release
///   lands: the release cancels it (200 `ok`), no hold stands for the card
///   after, and the model was NOT unloaded for a card that is no longer held
///   (the drain waits behind the running turn, then the hold is gone).
#[tokio::test]
async fn a_release_cancels_a_pending_reservation() {
    let (server, engine, gate, held) = server_with_a_running_turn().await;
    // The reserve waits behind the running turn and answers 202 `pending`
    // when the window (R2.5) runs out.
    let (status, body) = server
        .post("/v1/cards", json!({"reserve": [1], "holder": "seedvr2"}))
        .await;
    assert_eq!(status, 202, "{body}");
    assert_eq!(body["status"], "pending", "{body}");
    // The release cancels the booked hold: 200 `ok`.
    let (status, body) = server.post("/v1/cards", json!({"release": [1]})).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["status"], "ok", "{body}");
    // The reservation is over: no hold stands for the card, and B was not
    // unloaded for a free card.
    let (status, state) = server.get_json("/v1/cards").await;
    assert_eq!(status, 200, "{state}");
    assert!(state["cards"][1]["reserved_by"].is_null(), "{state}");
    assert_eq!(state["cards"][1]["residents"], json!(["B"]), "{state}");
    assert_eq!(engine.unloads(), 0, "B was unloaded for a card nobody holds");
    gate.release();
    let (status, _body) = held.await.expect("the chat task");
    assert_eq!(status, 200);
}

/// Python: `serve/tests/test_router.py::CardReserve::test_a_release_naming_a_holder_refuses_a_card_of_another`
/// - a release that names a holder frees only holds of that holder (R2.6,
///   `serve/router.py` L1036-1050): a named card held by another holder is a
///   409 naming them, with the top-level `reserved_by` the handler adds
///   (`serve/handler.py` 771-776), and nothing is released. The review's
///   item 4: the route called the core with no holder at all, so the named
///   release freed the other holder's card and answered 200.
#[tokio::test]
async fn a_release_naming_a_holder_refuses_a_card_of_another() {
    let server = co_resident(vec![fake_backend("A"), fake_backend("B")]).await;
    let (status, body) = server
        .post("/v1/cards", json!({"reserve": [0], "holder": "seedvr2"}))
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["status"], "ok", "{body}");
    let (status, body) = server
        .post("/v1/cards", json!({"release": [0], "holder": "someone-else"}))
        .await;
    assert_eq!(status, 409, "{body}");
    assert_eq!(body["reserved_by"], "seedvr2", "{body}");
    assert_eq!(body["error"]["message"], "those cards are held by seedvr2", "{body}");
    // Nothing was freed: the hold still stands for the card.
    let (status, state) = server.get_json("/v1/cards").await;
    assert_eq!(status, 200, "{state}");
    assert_eq!(state["cards"][0]["reserved_by"], "seedvr2", "{state}");
}

/// Python: `serve/tests/test_router.py::CardReserve::test_a_release_without_a_holder_frees_any_hold`
/// - a release with no holder field keeps the operator's behaviour and frees
///   any hold; a holder field that is not a name is the 400 of R2.2 step 2's
///   message and frees nothing. The review's item 4: the route ignored the
///   field entirely, so every "bad" holder below freed the hold and answered
///   200 instead of 400.
#[tokio::test]
async fn a_release_without_a_holder_frees_any_hold() {
    let server = co_resident(vec![fake_backend("A"), fake_backend("B")]).await;
    let (status, body) = server
        .post("/v1/cards", json!({"reserve": [0], "holder": "seedvr2"}))
        .await;
    assert_eq!(status, 200, "{body}");
    for bad in [
        json!(""),
        json!("   "),
        json!(5),
        json!(true),
        json!(["seedvr2"]),
        json!(null),
    ] {
        let (status, body) = server
            .post("/v1/cards", json!({"release": [0], "holder": bad.clone()}))
            .await;
        assert_eq!(status, 400, "{bad}: {body}");
        assert_eq!(
            body["error"]["message"], "\"holder\": the name of the work that takes the cards",
            "{bad}: {body}"
        );
    }
    // The 400s freed nothing.
    let (status, state) = server.get_json("/v1/cards").await;
    assert_eq!(status, 200, "{state}");
    assert_eq!(state["cards"][0]["reserved_by"], "seedvr2", "{state}");
    // No holder: the operator frees any hold.
    let (status, body) = server.post("/v1/cards", json!({"release": [0]})).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["status"], "ok", "{body}");
    let (status, state) = server.get_json("/v1/cards").await;
    assert_eq!(status, 200, "{state}");
    assert!(state["cards"][0]["reserved_by"].is_null(), "{state}");
}
