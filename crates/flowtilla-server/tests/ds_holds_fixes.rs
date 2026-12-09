//! FIX-ROUND probes from the independent DeepSeek review of the card holds
//! (`logs/review.md`), the HTTP-side item: a JSON `null` value for `reserve`
//! or `release` counts as absent, as `req.get(...)` yields `None` for a null
//! value (`serve/router.py` L949-951, L959-961).
//!
//! Driven through the real router actor with `TestServer` (see
//! `tests/cards_http.rs` for the harness notes).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};

const ONE_OF: &str = "\"reserve\" or \"release\": one list of cards, not both and not neither";

/// A co-resident two-card server with both engines up.
async fn co_resident() -> TestServer {
    let server = TestServer::start_with(&["A", "B"], vec![fake_backend("A"), fake_backend("B")], |cfg| {
        cfg.co_resident = true;
    })
    .await
    .expect("server");
    server.raise().await.expect("the engines start");
    server
}

/// MEDIUM 5: a null `reserve` beside a valid `release` is a release in the
/// Python (`req.get("reserve")` is `None` when the value is null), so the
/// request is answered as a release, not refused with "not both and not
/// neither." And a null `release` beside a valid `reserve` is a reserve.
#[tokio::test]
async fn a_null_reserve_or_release_reads_as_absent() {
    let server = co_resident().await;

    // `{"reserve": null, "release": [1]}` is a release: card 1 is not held, so
    // nothing goes and the answer is the release's 200 ok.
    let (status, body) = server
        .post("/v1/cards", json!({"reserve": Value::Null, "release": [1]}))
        .await;
    assert_eq!(status, 200, "a null reserve is not a present one: {body}");
    assert_eq!(body["status"], "ok", "{body}");

    // `{"reserve": [1], "release": null, "holder": "seedvr2"}` is a reserve: it
    // books card 1 for seedvr2, not a 400.
    let (status, body) = server
        .post(
            "/v1/cards",
            json!({"reserve": [1], "release": Value::Null, "holder": "seedvr2"}),
        )
        .await;
    assert!(
        status == 200 || status == 202,
        "a null release is not a present one: {status} {body}"
    );
    assert!(
        body["status"] == "ok" || body["status"] == "pending",
        "the reserve answers its status: {body}"
    );

    // Both null is still neither present: the same "not both and not neither".
    let (status, body) = server
        .post("/v1/cards", json!({"reserve": Value::Null, "release": Value::Null}))
        .await;
    assert_eq!(status, 400, "both null is neither: {body}");
    assert_eq!(body["error"]["message"], ONE_OF, "{body}");
}
