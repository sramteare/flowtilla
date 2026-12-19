//! TG1a (plan §10.2, tool gate TG1): the operator tool `llm-stats` picks its
//! parser by `GET /health` answering `"service": "basalt"`, so the identity
//! routes answer the Python's identity and body shape -
//! basalt @ 0db0a4faa: `serve/handler.py` 561-562 (`/health` start-up 503),
//! 565-568 (`/health` 200), 586-590 (`/v1/models`), 602-604 (`/v1/status`),
//! `serve/service.py` 114-123 (`model_entry`).
//!
//! Every assertion cites the Python line it reads the key and its type from;
//! the key sets are compared sorted (the byte order is the parity sweeps'
//! business, this file pins the shape the parser keys on).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};

/// The Python's JSON type name of a value: `None` is `null`, a dict is
/// `object`, a bool a `bool` (`serve/handler.py` 565-568 spells them out).
fn json_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// The object's keys, sorted: the exact key set the route must answer.
fn keys(body: &Value) -> Vec<&str> {
    let mut keys: Vec<&str> = body
        .as_object()
        .expect("a JSON object")
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    keys
}

/// Python: `serve/handler.py` 565-568 - the ready `/health` answers the whole
/// dict `{"status", "max_context", "model", "images", "api_key", "loaded",
/// "loading", "service", "percent", "swap"}` in the Python's types, with
/// `"service": "basalt"` (567) so the operator tool parses it as Basalt.
/// The server built by `TestServer::start_with` leaves its replica loaded
/// (the state a finished load leaves behind): `shown.loaded()` (567) reads
/// true, `shown.loading` false and `shown.load_progress()` (568) answers
/// `None` while nothing loads (`serve/service.py` 444-448), and
/// `router.swap_status()` (568) answers `None` with no swap under way
/// (`serve/router.py` 784-787).
#[tokio::test]
async fn health_ready_answers_the_whole_python_body() {
    let server = TestServer::start_with(&["A"], vec![fake_backend("A")], |_| {})
        .await
        .expect("server");
    for path in ["/health", "/api/health"] {
        let (status, body) = server.get_json(path).await;
        assert_eq!(status, 200, "{path}: {body}");
        assert_eq!(
            keys(&body),
            [
                "api_key",
                "images",
                "loaded",
                "loading",
                "max_context",
                "model",
                "percent",
                "service",
                "status",
                "swap"
            ],
            "{path}: the exact key set of serve/handler.py 565-568: {body}"
        );
        assert_eq!(body["status"], "ok", "{path}: status is the string \"ok\" (L565)");
        assert_eq!(
            json_type(&body["max_context"]),
            "number",
            "{path}: max_context is shown.engine.max_context, a number (L565): {body}"
        );
        assert_eq!(
            body["model"], "A",
            "{path}: model is shown.model, the shown model's name (L565)"
        );
        assert_eq!(
            json_type(&body["images"]),
            "bool",
            "{path}: images is `shown.vision is not None`, a bool (L566): {body}"
        );
        assert_eq!(
            body["images"],
            json!(false),
            "{path}: a text-only model shows no vision (L566)"
        );
        assert_eq!(
            json_type(&body["api_key"]),
            "bool",
            "{path}: api_key is bool(shared.api_key), a bool (L566): {body}"
        );
        assert_eq!(body["api_key"], json!(false), "{path}: no key configured (L566)");
        assert_eq!(
            json_type(&body["loaded"]),
            "bool",
            "{path}: loaded is shown.loaded(), a bool (L567): {body}"
        );
        assert_eq!(
            body["loaded"],
            json!(true),
            "{path}: the finished load stands loaded (L567, service.py 290)"
        );
        assert_eq!(
            json_type(&body["loading"]),
            "bool",
            "{path}: loading is shown.loading, a bool (L567): {body}"
        );
        assert_eq!(body["loading"], json!(false), "{path}: nothing loads (L567)");
        assert_eq!(
            body["service"], "basalt",
            "{path}: the parser identity of serve/handler.py 567"
        );
        assert!(
            body["percent"].is_null() || json_type(&body["percent"]) == "number",
            "{path}: percent is the load's percent, else None (L568): {body}"
        );
        assert!(
            body["percent"].is_null(),
            "{path}: no load under way answers None (L568, service.py 444-448): {body}"
        );
        assert!(
            body["swap"].is_null() || json_type(&body["swap"]) == "object",
            "{path}: swap is router.swap_status(), a dict or None (L568, router.py 784): {body}"
        );
        assert!(
            body["swap"].is_null(),
            "{path}: no swap under way answers None (L568, router.py 786-787): {body}"
        );
    }
}

/// The `api_key` half of `bool(shared.api_key)` (L566): a keyed server answers
/// `true` - and `/health` still needs no key to read it.
#[tokio::test]
async fn health_ready_reports_the_key_as_a_bool() {
    let server = TestServer::start_with(&["A"], vec![fake_backend("A")], |cfg| {
        cfg.api_key = "k".to_string();
    })
    .await
    .expect("server");
    let (status, body) = server.get_json("/health").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["api_key"],
        json!(true),
        "bool(shared.api_key) of a keyed server (L566)"
    );
    assert_eq!(body["service"], "basalt", "the identity needs no key (L567)");
}

/// Python: `serve/handler.py` 561-562 - while the registration runs and no
/// model is shown, `/health` is the 503 of `{"status": "starting", "service":
/// "basalt", "api_key": <bool>, "startup": <dict>}` with the `Retry-After`
/// (the same body as task 12c's test pinned, only the identity now Basalt's).
#[tokio::test]
async fn health_starting_503_answers_the_python_body_with_basalt() {
    let slots = [("Alpha", "a.basalt"), ("Beta", "b.basalt")];
    let server = TestServer::start_startup(&slots, |_| {})
        .await
        .expect("the server listens before any model exists");
    let (status, body, headers) = server.get_headers("/health").await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(
        keys(&body),
        ["api_key", "service", "startup", "status"],
        "the exact key set of serve/handler.py 561-562: {body}"
    );
    assert_eq!(body["status"], "starting", "status is the string \"starting\" (L561)");
    assert_eq!(
        body["service"], "basalt",
        "the parser identity of serve/handler.py 561 even on the 503"
    );
    assert_eq!(
        json_type(&body["api_key"]),
        "bool",
        "api_key is bool(shared.api_key) (L561): {body}"
    );
    assert_eq!(
        json_type(&body["startup"]),
        "object",
        "startup is router.registry.status(), a dict (L562): {body}"
    );
    assert_eq!(
        headers.get("retry-after").and_then(|v| v.to_str().ok()),
        Some("5"),
        "the start-up health 503 carries the `Retry-After` (L562, rule R4.10)"
    );
}

/// Python: `serve/handler.py` 602-604 - `/v1/status` carries `"service":
/// "basalt"` too; with no engine facts wired the route answers the Python's
/// two opening keys (`serve/service.py` 1271-1272: `service`, `model`), the
/// deferred halves staying deferred (out of TG1a's scope).
#[tokio::test]
async fn v1_status_answers_basalt() {
    let server = TestServer::start_with(&["A"], vec![fake_backend("A")], |_| {})
        .await
        .expect("server");
    let (status, body) = server.get_json("/v1/status").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        json_type(&body["service"]),
        "string",
        "service is a string (service.py 1271): {body}"
    );
    assert_eq!(body["service"], "basalt", "the parser identity of serve/handler.py 602");
    assert_eq!(
        json_type(&body["model"]),
        "string",
        "model is a string (service.py 1272): {body}"
    );
    assert_eq!(
        keys(&body),
        ["model", "service"],
        "the route's key set with no facts wired: {body}"
    );
}

/// Python: `serve/handler.py` 602 - the status HALF of the start-up merge is
/// `{"service": "basalt"}` alone: `router.shown().v1_status()` runs only
/// `if router.services`, so `model` is among no keys of that half. The full
/// Python body merges `models`, `swap` and `startup` in beside it
/// (handler.py 604), and this route defers those three (the `v1_status` doc),
/// so the exact `["service"]` set pinned below is a gap pin of what the
/// route answers today, not Python's full start-up body.
#[tokio::test]
async fn v1_status_starting_answers_service_alone() {
    let slots = [("Alpha", "a.basalt"), ("Beta", "b.basalt")];
    let server = TestServer::start_startup(&slots, |_| {})
        .await
        .expect("the server listens before any model exists");
    let (status, body) = server.get_json("/v1/status").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        keys(&body),
        ["service"],
        "the status half of serve/handler.py 602 with no model key; models/swap/startup (L604) are deferred route-side, so this is a gap pin: {body}"
    );
    assert_eq!(body["service"], "basalt", "serve/handler.py 602");
}

/// Python: `serve/service.py` 114-124 (`model_entry`) through
/// `serve/handler.py` 586-590 - every `/v1/models` row carries, besides the
/// OpenAI keys, `"owned_by": "basalt"` (117), `"status": {"value": ...}` (118,
/// the word 116 picks from the service's state), `"asleep"` (119), `"meta":
/// {"n_ctx": ...}` (120-121) and `"architecture"` (122-124).
#[tokio::test]
async fn v1_models_rows_carry_status_and_meta() {
    let server = TestServer::start_with(&["A", "B"], vec![fake_backend("A"), fake_backend("B")], |_| {})
        .await
        .expect("server");
    for path in ["/v1/models", "/models"] {
        let (status, body) = server.get_json(path).await;
        assert_eq!(status, 200, "{path}: {body}");
        assert_eq!(body["object"], "list", "{path} (L590)");
        for list_key in ["data", "models"] {
            let rows = body[list_key].as_array().expect("{path}: the model list (L590)");
            assert_eq!(
                rows.len(),
                2,
                "{path}: every configured model, loaded or not (L586-590): {body}"
            );
            for row in rows {
                assert_eq!(
                    keys(row),
                    ["architecture", "asleep", "created", "id", "meta", "object", "owned_by", "status"],
                    "{path}: the key set of serve/service.py 114-124 (parked_mib stays out until Flowtilla has a cache): {row}"
                );
                assert_eq!(
                    json_type(&row["id"]),
                    "string",
                    "id is a string (service.py 117): {row}"
                );
                assert_eq!(
                    row["object"], "model",
                    "object is the string \"model\" (service.py 117)"
                );
                assert_eq!(
                    json_type(&row["created"]),
                    "number",
                    "created is int(svc.started_at) (service.py 117): {row}"
                );
                assert_eq!(row["owned_by"], "basalt", "owned_by is \"basalt\" (service.py 117)");
                assert_eq!(
                    json_type(&row["status"]),
                    "object",
                    "status is a dict (service.py 118): {row}"
                );
                assert_eq!(
                    keys(&row["status"]),
                    ["value"],
                    "status is {{\"value\": ...}} (service.py 118): {row}"
                );
                assert_eq!(
                    json_type(&row["status"]["value"]),
                    "string",
                    "the word of service.py 116: {row}"
                );
                assert!(
                    ["loaded", "loading", "unloaded"].contains(&row["status"]["value"].as_str().unwrap_or_default()),
                    "{path}: model_entry's word is loaded/loading/unloaded (service.py 116): {row}"
                );
                assert_eq!(
                    json_type(&row["asleep"]),
                    "bool",
                    "asleep is getattr(engine, \"asleep\", False) is True (service.py 119): {row}"
                );
                assert_eq!(
                    row["asleep"],
                    json!(false),
                    "no replica stands asleep in these books: {row}"
                );
                assert_eq!(
                    json_type(&row["meta"]),
                    "object",
                    "meta is a dict (service.py 120): {row}"
                );
                assert_eq!(
                    keys(&row["meta"]),
                    ["n_ctx"],
                    "meta is {{\"n_ctx\": ...}} (service.py 120-121): {row}"
                );
                assert_eq!(
                    json_type(&row["meta"]["n_ctx"]),
                    "number",
                    "n_ctx is an int, falling through to 0 with no engine figure (service.py 120-121): {row}"
                );
                assert_eq!(
                    row["meta"]["n_ctx"],
                    json!(0),
                    "no engine facts wired: the Python's chain answers 0 (service.py 120-121, process.py 317): {row}"
                );
                assert_eq!(
                    keys(&row["architecture"]),
                    ["input_modalities", "output_modalities"],
                    "architecture is the dict of service.py 122-124: {row}"
                );
                assert_eq!(
                    row["architecture"]["input_modalities"],
                    json!(["text"]),
                    "no vision record wired: Python's `self.vision is None` answers [\"text\"] (service.py 122-123): {row}"
                );
                assert_eq!(
                    row["architecture"]["output_modalities"],
                    json!(["text"]),
                    "output_modalities is [\"text\"] (service.py 124): {row}"
                );
            }
        }
    }
}
