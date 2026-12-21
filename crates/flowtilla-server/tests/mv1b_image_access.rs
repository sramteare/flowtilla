//! MV1b slice 1: the per-connection image access and the video budget travel on
//! the request to the engine. The server builds the policy for each request -
//! the operator's checked settings with the connection's own classification
//! folded in (`flowtilla-server`'s `media` module, the port of `handler.py`
//! 320-323 `_image_access`) - and stamps it, with the model's `--video-max-tokens`,
//! on the [`GenRequest`] the turn machinery submits; the router carries it
//! unchanged (`flowtilla-engine`'s `GenRequest::image_access` /
//! `video_max_tokens`).
//!
//! The reads are read back off the fake engine's `last_request()`, the way the
//! defaults goldens read them. Requests run in-process through axum's tower
//! `oneshot` (reqwest is banned here); the in-process requests carry no
//! `ConnectInfo`, so a test that needs a peer inserts one - which is what a
//! served connection's peer looks like to the route (`main.rs` serves with
//! `into_make_service_with_connect_info`).

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use std::fs;
use std::net::SocketAddr;
use std::sync::Arc;

use axum::extract::ConnectInfo;
use axum::http::Request;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::media::{ImageSources, Why};
use flowtilla_router::api::{ModelId, ReplicaBackend};
use flowtilla_server::media;
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

/// The model every request names.
const MODEL: &str = "mv1b";

/// The first model's id: the core hands ids out from 1 (`core/types.rs`'s
/// counters), as the defaults goldens key their books.
const MODEL_ID: ModelId = ModelId(1);

/// A one-model server whose config the test adjusts, and the fake engine whose
/// `last_request()` the test reads back.
async fn server_with(
    adjust: impl FnOnce(&mut flowtilla_server::routes::ServerConfig),
) -> (TestServer, Arc<FakeBackend>) {
    let engine = Arc::new(FakeBackend::builder(MODEL).build());
    let backends: Vec<Arc<dyn ReplicaBackend>> = vec![Arc::clone(&engine) as Arc<dyn ReplicaBackend>];
    let server = TestServer::start_with(&[MODEL], backends, adjust)
        .await
        .expect("server");
    server.raise().await.expect("the engine starts");
    (server, engine)
}

/// A chat body naming the model and one text part: the access stamps on every
/// generation request, media or not.
fn chat_body() -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]})
}

/// A chat body for the Messages route's shape: the Anthropic content-block
/// spelling the route's translation reads.
fn messages_body() -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]})
}

/// The operator policy of one test: `a.example:81` allowed, `dir` allowed, not
/// remote-only - checked at the test's start, as the server's start checks it.
fn operator(dir: &str) -> ImageSources {
    media::image_sources_of(&["a.example:81"], &[dir], false).expect("the settings check")
}

/// The chat request of one connection, with `peer` inserted as the served
/// listener's `ConnectInfo` would carry it.
async fn chat_from(server: &TestServer, peer: Option<SocketAddr>) -> (u16, Value) {
    let mut req: Request<axum::body::Body> =
        server.build_post("/v1/chat/completions", chat_body().to_string().into_bytes(), &[]);
    if let Some(peer) = peer {
        req.extensions_mut()
            .insert(ConnectInfo(flowtilla_server::conn::ConnInfo::from_peer(peer)));
    }
    server.request(req).await
}

/// The operator's policy and the model's video budget travel on the request:
/// the allowed host and directory, `remote_only` as set, and - the in-process
/// request carrying no peer - the no-peer remote reading with no peer text. The
/// Messages route stamps the same facts.
#[tokio::test]
async fn the_operator_policy_and_the_video_budget_travel_on_the_request() {
    let dir = std::env::temp_dir().join("flowtilla_mv1b_travel");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the directory");
    let real = fs::canonicalize(&dir).expect("the real path");
    let (server, engine) = server_with(|cfg| {
        cfg.image_sources = operator(dir.to_str().expect("utf8"));
        cfg.video_max_tokens.insert(MODEL_ID, 4096);
    })
    .await;

    let (status, body) = chat_from(&server, None).await;
    assert_eq!(200, status, "{body}");
    let asked = engine.last_request().expect("the engine was asked");
    assert_eq!(asked.image_access.url_hosts, vec![("a.example".to_string(), Some(81))]);
    assert_eq!(asked.image_access.dirs, vec![real.clone()]);
    assert!(!asked.image_access.remote_only);
    // No peer on the connection: the no-peer reading, remote, no peer text.
    assert!(!asked.image_access.local);
    assert_eq!(asked.image_access.why, Some(Why::NoPeer));
    assert_eq!(asked.image_access.peer, "");
    assert_eq!(asked.video_max_tokens, Some(4096));

    // The Messages route stamps the same facts on its own requests.
    let (status, body) = server.post("/v1/messages", messages_body()).await;
    assert_eq!(200, status, "{body}");
    let asked = engine.last_request().expect("the engine was asked");
    assert_eq!(asked.image_access.url_hosts, vec![("a.example".to_string(), Some(81))]);
    assert_eq!(asked.video_max_tokens, Some(4096));
    let _ = fs::remove_dir_all(&dir);
}

/// A loopback connection with a loopback Host and nothing else reads local: the
/// policy the engine gets is the operator's with `local` true and no reason -
/// the request may name any path or URL once the read runs (slice 2).
#[tokio::test]
async fn a_loopback_connection_reads_local() {
    let dir = std::env::temp_dir().join("flowtilla_mv1b_local");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the directory");
    let (server, engine) = server_with(|cfg| {
        cfg.image_sources = operator(dir.to_str().expect("utf8"));
    })
    .await;

    let peer: SocketAddr = "127.0.0.1:54321".parse().expect("the peer");
    let (status, body) = chat_from(&server, Some(peer)).await;
    assert_eq!(200, status, "{body}");
    let asked = engine.last_request().expect("the engine was asked");
    assert!(asked.image_access.local);
    assert_eq!(asked.image_access.why, None);
    assert_eq!(asked.image_access.peer, "127.0.0.1");
    assert_eq!(asked.image_access.url_hosts, vec![("a.example".to_string(), Some(81))]);
    let _ = fs::remove_dir_all(&dir);
}

/// `--image-remote-only`: every request counts as remote whatever its
/// connection says - a loopback peer included - and the reason is the operator's
/// (`handler.py` 322: `remote-only` wins over `remote_reason`).
#[tokio::test]
async fn remote_only_makes_even_a_loopback_connection_remote() {
    let (server, engine) = server_with(|cfg| {
        cfg.image_sources = ImageSources {
            remote_only: true,
            ..ImageSources::default()
        };
    })
    .await;

    let peer: SocketAddr = "127.0.0.1:54321".parse().expect("the peer");
    let (status, body) = chat_from(&server, Some(peer)).await;
    assert_eq!(200, status, "{body}");
    let asked = engine.last_request().expect("the engine was asked");
    assert!(!asked.image_access.local);
    assert_eq!(asked.image_access.why, Some(Why::RemoteOnly));
    assert_eq!(asked.image_access.peer, "127.0.0.1");
    assert!(asked.image_access.url_hosts.is_empty(), "no host allowed");
    assert!(asked.image_access.dirs.is_empty(), "no directory allowed");
}

/// A forwarded loopback request reads remote with the proxy's reason: the
/// connection's headers can only take locality away (`security.py` 201-221).
#[tokio::test]
async fn a_forwarded_loopback_connection_reads_remote() {
    let (server, engine) = server_with(|cfg| {
        cfg.image_sources = ImageSources::default();
    })
    .await;

    let peer: SocketAddr = "127.0.0.1:54321".parse().expect("the peer");
    let mut req = server.build_post(
        "/v1/chat/completions",
        chat_body().to_string().into_bytes(),
        &[("X-Forwarded-For", "203.0.113.9")],
    );
    req.extensions_mut()
        .insert(ConnectInfo(flowtilla_server::conn::ConnInfo::from_peer(peer)));
    let (status, body) = server.request(req).await;
    assert_eq!(200, status, "{body}");
    let asked = engine.last_request().expect("the engine was asked");
    assert!(!asked.image_access.local);
    assert_eq!(asked.image_access.why, Some(Why::Forwarded));
    assert_eq!(asked.image_access.peer, "127.0.0.1");
}

/// The unset video budget travels as `None`: the resolution after the option
/// (the dialect's, then the 8192 default, `serve/server.py` 503) belongs to the
/// media path, and the request carries the option's absence as it is.
#[tokio::test]
async fn the_unset_video_budget_travels_as_none() {
    let (server, engine) = server_with(|_cfg| {}).await;
    let (status, body) = chat_from(&server, None).await;
    assert_eq!(200, status, "{body}");
    let asked = engine.last_request().expect("the engine was asked");
    assert_eq!(asked.video_max_tokens, None);
    // The default policy: remote, nothing allowed, no peer.
    assert_eq!(asked.image_access, ImageSources::default());
}
