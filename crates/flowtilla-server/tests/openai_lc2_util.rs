//! Task LC2 run (a): the unimplemented OpenAI families.
//!
//! Python: `basalt-live-main @ 0db0a4faa, serve/handler.py` - `NOT_IMPLEMENTED_FAMILIES`
//! and `unimplemented_family` (58-69), `_unsupported` (1082-1087), the `do_GET`
//! tail (605-617: a family asks for the key, then answers the 501) and the
//! `do_POST` tail (619-665, 795-812, 843-850: body, model resolution, and only
//! then the family 501, the `/v1/` `unknown_url` 404, the bare "not found").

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

/// The Python's 21 families (`serve/handler.py:58-69`), same order - the table
/// the server's `routes::util::NOT_IMPLEMENTED_FAMILIES` must hold. It is
/// crate-private, so the test reads the table through the HTTP answers: every
/// family, and everything under it, answers the 501 naming that family.
const FAMILIES: [&str; 21] = [
    "/v1/assistants",
    "/v1/audio",
    "/v1/batches",
    "/v1/chatkit",
    "/v1/containers",
    "/v1/conversations",
    "/v1/embeddings",
    "/v1/evals",
    "/v1/files",
    "/v1/fine-tunes",
    "/v1/fine_tuning",
    "/v1/images",
    "/v1/moderations",
    "/v1/organization",
    "/v1/realtime",
    "/v1/skills",
    "/v1/threads",
    "/v1/uploads",
    "/v1/vector_stores",
    "/v1/videos",
    "/v1/webhooks",
];

/// `_unsupported(family)`'s body (`serve/handler.py:1082-1087`).
fn unsupported_body(family: &str) -> Value {
    json!({"error": {
        "type": "unsupported",
        "param": Value::Null,
        "code": "unsupported_endpoint",
        "message": format!(
            "{family} is not implemented: this server serves /v1/chat/completions, /v1/completions, /v1/responses and /v1/messages"
        ),
    }})
}

async fn one_model() -> TestServer {
    TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server")
}

/// The family table: all 21 of them. A GET on the family answers the 501 with
/// its exact body, and a GET under it answers the 501 naming the family - the
/// segment-wise match of `unimplemented_family` (`serve/handler.py:66-69`).
#[tokio::test]
async fn every_family_in_the_table_answers_the_501() {
    let server = one_model().await;
    assert_eq!(FAMILIES.len(), 21, "the Python's table holds 21 families");
    for family in FAMILIES {
        let (status, body) = server.get_json(family).await;
        assert_eq!(status, 501, "{family}: {body}");
        assert_eq!(body, unsupported_body(family), "{family}: `_unsupported`");
        let deep = format!("{family}/one/two");
        let (status, body) = server.get_json(&deep).await;
        assert_eq!(status, 501, "{deep}: {body}");
        assert_eq!(
            body,
            unsupported_body(family),
            "{deep}: the family is named, not the path"
        );
    }
}

/// A path that merely starts with a family's letters is not in it:
/// `unimplemented_family` matches whole segments, so `/v1/filestore` is the
/// plain 404 (`serve/handler.py:605-617, 843-851`).
#[tokio::test]
async fn a_path_that_only_starts_like_a_family_is_not_in_it() {
    let server = one_model().await;
    let (status, body) = server.get_json("/v1/filestore").await;
    assert_eq!(status, 404, "{body}");
    assert_eq!(body, json!({"error": {"message": "not found"}}));
}

/// The `do_GET` order (605-617): on a keyed server a family path asks for the
/// key first, and the 501 stands when it is right.
#[tokio::test]
async fn a_family_get_asks_for_the_key() {
    let server = TestServer::start_with(&["A"], vec![fake_backend("A")], |cfg| {
        cfg.api_key = "test-key".to_string();
    })
    .await
    .expect("keyed server");
    let (status, body) = server.get_json("/v1/embeddings").await;
    assert_eq!(status, 401, "{body}");
    assert_eq!(
        body,
        json!({"error": {"type": "authentication_error", "message": "missing or wrong API key"}}),
        "`_authorized` comes before the 501 (serve/handler.py 613)"
    );
    let (status, body) = server
        .request(
            Request::get(format!("{}/v1/embeddings", server.url()))
                .header("host", "127.0.0.1")
                .header("authorization", "Bearer test-key")
                .body(Body::empty())
                .unwrap_or_else(|_| Request::new(Body::empty())),
        )
        .await;
    assert_eq!(status, 501, "{body}");
    assert_eq!(body, unsupported_body("/v1/embeddings"));
}

/// A POST is answered the same way: the family 501 (Python 843-845), after the
/// gates and the model resolution it runs first.
#[tokio::test]
async fn a_post_on_a_family_answers_the_501() {
    let server = one_model().await;
    let (status, body) = server.post("/v1/embeddings", json!({"model": "A"})).await;
    assert_eq!(status, 501, "{body}");
    assert_eq!(body, unsupported_body("/v1/embeddings"));
}

/// The POST order (`do_POST` 795-850): the model is resolved before the family
/// is ever asked about, so a family path with no model is the model 404 - on a
/// two-model server, where an unknown or missing name has nothing to fall back
/// to (`serve/handler.py:806-810`), and on any server when no name is given at
/// all: `_unknown_model` with `requested is None` says "model is required"
/// (1006-1019).
#[tokio::test]
async fn the_model_is_resolved_before_the_family_is_answered() {
    let server = TestServer::start_with(&["A", "B"], vec![fake_backend("A"), fake_backend("B")], |_| {})
        .await
        .expect("two-model server");
    let (status, body) = server.post("/v1/embeddings", json!({"input": "hi"})).await;
    assert_eq!(status, 404, "{body}: the model 404 comes before the 501");
    assert_eq!(
        body,
        json!({"error": {
            "message": "model is required",
            "type": "invalid_request_error",
            "param": "model",
            "code": "model_not_found",
        }}),
        "`_unknown_model` with no name (serve/handler.py 1006-1019)"
    );
    let (status, body) = server.post("/v1/embeddings", json!({"model": "nope"})).await;
    assert_eq!(status, 404, "{body}");
    assert_eq!(
        body["error"]["message"], "The model 'nope' does not exist",
        "a two-model server has no single-model fallback"
    );
    let (status, body) = server.post("/v1/embeddings", json!({"model": "A"})).await;
    assert_eq!(status, 501, "{body}: with a model that resolves, the family answers");
    assert_eq!(body, unsupported_body("/v1/embeddings"));
}

/// The other half of `service_for(None)` (`serve/router.py:737-741`): a request
/// that names no model resolves to the ONLY configured model on a one-model
/// server, so its body-less POST reaches the answer of its path and not the
/// model 404.
#[tokio::test]
async fn a_one_model_server_serves_a_post_that_names_no_model() {
    let server = one_model().await;
    let (status, body) = server.post_json("/v1/nope", b"{}".to_vec(), &[]).await;
    assert_eq!(status, 404, "{body}: the model resolved, so the URL answers");
    assert_eq!(
        body,
        json!({"error": {
            "type": "invalid_request_error",
            "param": Value::Null,
            "code": "unknown_url",
            "message": "Invalid URL (POST /v1/nope)",
        }})
    );
    let (status, body) = server.post_json("/v1/embeddings", b"{}".to_vec(), &[]).await;
    assert_eq!(status, 501, "{body}");
    assert_eq!(body, unsupported_body("/v1/embeddings"));
}

/// The body comes before the model, and a body that is not a JSON object is the
/// 400 `invalid_request_error` "send a JSON object" (`serve/handler.py:654-658`).
#[tokio::test]
async fn a_family_post_that_is_not_a_json_object_is_the_400() {
    let server = one_model().await;
    let (status, body) = server.post_json("/v1/embeddings", b"[1]".to_vec(), &[]).await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(
        body,
        json!({"error": {"type": "invalid_request_error", "message": "send a JSON object"}})
    );
}

/// A body that does not parse at all is the 400 with the DECODER's own text
/// (`serve/handler.py` 656 `json.loads`, 863-867), not "send a JSON object":
/// the unmounted POST tail reads through the chat route's reader, and the
/// "send a JSON object" sentence belongs to a well-formed non-object alone.
#[tokio::test]
async fn a_family_post_with_an_unparsable_body_answers_the_decoder_text() {
    let server = one_model().await;
    let (status, body) = server.post_json("/v1/embeddings", b"{".to_vec(), &[]).await;
    assert_eq!(status, 400, "{body}");
    let decoder_text = serde_json::from_str::<Value>("{").unwrap_err().to_string();
    assert_eq!(
        body["error"]["message"], decoder_text,
        "the decoder's own text (`json.loads` words), not a fixed sentence"
    );
    assert_ne!(
        body["error"]["message"], "send a JSON object",
        "a parse failure is not the non-object answer"
    );
}

/// An unknown `/v1/` path whose model does resolve is `OpenAI`'s own 404, with
/// `param: null` and the `unknown_url` code (`serve/handler.py:846-849`) - the
/// shape `err_body` alone does not carry.
#[tokio::test]
async fn an_unknown_v1_url_answers_the_openai_404() {
    let server = one_model().await;
    let (status, body) = server.post("/v1/nope", json!({"model": "A"})).await;
    assert_eq!(status, 404, "{body}");
    assert_eq!(
        body,
        json!({"error": {
            "type": "invalid_request_error",
            "param": Value::Null,
            "code": "unknown_url",
            "message": "Invalid URL (POST /v1/nope)",
        }})
    );
}
