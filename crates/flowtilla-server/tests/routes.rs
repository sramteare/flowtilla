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

use axum::body::Body;
use axum::extract::Request;
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};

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
/// The engine's own row fields come from the fake row `TestServer` hands
/// (Python's fake engine answered `is_processing` from its batch); the port
/// pins the tags the route adds - `id` and `is_processing` stay the row's.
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

/// Python: the `/v1/load` + `/v1/unload` round trip on the fake engine
/// (`serve/handler.py` 668-695, `test_loading.py`): Python's answer is 200
/// `{"status": "loaded"}` then 200 `{"status": "unloaded"}`; a model nothing
/// has is the 404 `{"error": {"message": "model not found"}}`.
///
/// `Unload` landed with task 5e (rule F10, `docs/design-rules-scheduling.md` §4),
/// and the fake backend's start-up load leaves A resident and idle, which is the
/// Python's shape for `router.unload` (L837-884): an idle resident is unloaded, so
/// both unload routes answer 200 `{"status": "unloaded"}`. A model with a turn of
/// it queued, a swap under way over it or a request running on it is `busy`
/// (L849-855), which `/v1/unload` answers 409 `model_busy` and the bare `/unload`
/// 409 `{"status": "busy"}`.
///
/// The `/v1/load` leg is still the bounded 503 `server_error`, and task 8's
/// `on_load` landing did not turn it into the 200 (M-C2 item 2, found and not
/// forced). Why: `placements::on_load` places the model and starts its load op
/// and answers **nothing** on the success path, and F9's Rust shape -
/// "`Cmd(LoadModel{m})` = `Join` then on `Grant`: `place` + `Effect::Load` per
/// replica, then `Leave`" (`docs/design-rules-scheduling.md` §4) - is not landed
/// there, so the turn the handler drew is never booked in `Core::turns`. The
/// actor's `Router::load` waits under `ReplyOwner::TurnBased(turn)`, its
/// `end_event` finds no turn for it and closes the channel
/// (`actor/core_task.rs`), and `await_reply` answers `RouterError::Closed` as
/// the 503 `server_error` "the router ended the command without an answer" -
/// which is what is asserted here, on both `/v1/load` and `/models/load`. The
/// 200 `{"status": "loaded"}` needs that `Join`/`Grant`/`Leave` half (the load
/// waiting for the models' turns and swaps, as the Python's `_take_turn` does)
/// and the answer the load's own `OpDone` would carry. The 404 and the
/// `/load`-only `_control_body` checks (Python 628, 963-991) are fully asserted.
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
        assert_eq!(status, 503, "{path}: {body}");
        assert_eq!(body["error"]["type"], "server_error", "{path}");
        let (status, body) = server.post(path, json!({})).await;
        assert_eq!(status, 503, "{path} (the shown model): {body}");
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
