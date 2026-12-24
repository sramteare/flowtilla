#![allow(clippy::expect_used, clippy::unwrap_used)]

use flowtilla_server::testing::TestServer;
use serde_json::json;

#[tokio::test]
async fn version_answers_python_bytes() {
    let server = TestServer::start_with(&["basalt"], Vec::new(), |_| {})
        .await
        .expect("the server starts");
    let (status, body, headers) = server.get_headers("/api/extra/version").await;

    assert_eq!(status, 200);
    assert_eq!(body, json!({"result": "KoboldCpp", "version": "1.122.1-basalt-raw"}));
    assert_eq!(
        headers.get("content-type").unwrap().to_str().unwrap(),
        "application/json"
    );
}

#[tokio::test]
async fn version_needs_no_key() {
    let server = TestServer::start_with(&["basalt"], Vec::new(), |cfg| {
        cfg.api_key = "k".to_string();
    })
    .await
    .expect("the server starts");
    let (status, _, _) = server.get_headers("/api/extra/version").await;

    assert_eq!(status, 200);
}

#[tokio::test]
async fn a_post_on_version_is_not_found() {
    let server = TestServer::start_with(&["basalt"], Vec::new(), |_| {})
        .await
        .expect("the server starts");
    let response = server
        .response(server.build_post("/api/extra/version", b"{}".to_vec(), &[]))
        .await;

    assert_eq!(response.status().as_u16(), 404);
}
