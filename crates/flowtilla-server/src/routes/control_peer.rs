//! With no API key, control POSTs from a non-loopback socket peer are refused.
//! This is user decision Q5 (`docs/web-ui-design.md` §5), beyond Basalt v0.10.0:
//! `serve/handler.py::make_handler` installs `Handler._authorized`, which lets
//! every peer through when no key is set. With a key, the existing key gate is
//! unchanged; GETs are never gated here.
//!
//! Behind a reverse proxy on the same host every peer is loopback, so this
//! gate cannot distinguish remote clients in that setup. Set an API key there.

use std::net::SocketAddr;
use std::time::Duration;

use axum::extract::{ConnectInfo, Request, State};
use axum::http::{Method, StatusCode};
use axum::middleware::Next;
use axum::response::Response;
use futures_util::StreamExt as _;

use super::body::{json_response, msg_body};
use super::Shared;
use crate::conn::ConnInfo;
use crate::media::peer::loopback_peer;

const CONTROL_ROUTES: &[(&str, &str)] = &[
    ("/load", "the model can be loaded or unloaded"),
    ("/unload", "the model can be loaded or unloaded"),
    ("/v1/load", "the model can be loaded or unloaded"),
    ("/v1/unload", "the model can be loaded or unloaded"),
    ("/models/load", "the model can be loaded or unloaded"),
    ("/models/unload", "the model can be loaded or unloaded"),
    ("/v1/answer_now", "a request's thinking can be ended"),
    ("/v1/vram", "the VRAM reserve can be changed"),
    ("/v1/cards", "the cards can be reserved"),
    ("/sleep", "the model can be put to sleep or woken"),
    ("/wake", "the model can be put to sleep or woken"),
    ("/v1/trace", "a trace dump can be written"),
    ("/api/pricing", "pricing can be changed"),
    ("/api/totals-reset", "totals can be reset"),
    ("/api/monitor/clear", "the request monitor can be cleared"),
    ("/v1/cache/clear", "the conversation cache can be emptied"),
];

fn folded_path(path: &str) -> &str {
    path.trim_end_matches('/')
}

pub(crate) fn is_control_post(method: &Method, path: &str) -> bool {
    control_what(method, path).is_some()
}

fn control_what(method: &Method, path: &str) -> Option<&'static str> {
    if method != Method::POST {
        return None;
    }
    let path = folded_path(path);
    CONTROL_ROUTES
        .iter()
        .find_map(|(candidate, what)| (*candidate == path).then_some(*what))
}

fn peer_of(parts: &axum::http::request::Parts) -> Option<SocketAddr> {
    parts
        .extensions
        .get::<ConnectInfo<ConnInfo>>()
        .map(|info| info.0.peer)
        .or_else(|| parts.extensions.get::<ConnectInfo<SocketAddr>>().map(|info| info.0))
}

fn loopback(parts: &axum::http::request::Parts) -> bool {
    peer_of(parts).is_some_and(|peer| loopback_peer(&peer.ip().to_string()))
}

async fn discard_body(req: Request) {
    let mut stream = req.into_body().into_data_stream();
    let drain = async {
        while let Ok(Some(Ok(_chunk))) = tokio::time::timeout(Duration::from_secs(60), stream.next()).await {}
    };
    let _ = tokio::time::timeout(Duration::from_secs(10), drain).await;
}

pub(crate) async fn gate(State(shared): State<Shared>, req: Request, next: Next) -> Response {
    let (parts, body) = req.into_parts();
    let Some(what) = control_what(&parts.method, parts.uri.path()) else {
        return next.run(Request::from_parts(parts, body)).await;
    };
    if !shared.cfg.api_key.is_empty() || loopback(&parts) {
        return next.run(Request::from_parts(parts, body)).await;
    }
    discard_body(Request::from_parts(parts, body)).await;
    json_response(
        StatusCode::FORBIDDEN,
        &msg_body(&format!(
            "{what} only from this machine when no API key is set; set an API key to use controls from another machine"
        )),
    )
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used, clippy::unwrap_used)]

    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::net::{IpAddr, SocketAddr};
    use std::path::Path;
    use std::sync::Arc;

    use axum::body::Body;
    use axum::extract::{ConnectInfo, Request};
    use axum::http::{Method, StatusCode};
    use axum::routing::{get, post};
    use axum::Router;
    use flowtilla_router::api::{Config, Hooks, Setup};
    use tower::ServiceExt as _;

    use super::super::{ServerConfig, Shared};
    use super::{control_what, folded_path, gate, CONTROL_ROUTES};
    use crate::conn::ConnInfo;

    const VRAM_REFUSAL: &str = "{\"error\": {\"message\": \"the VRAM reserve can be changed only from this machine when no API key is set; set an API key to use controls from another machine\"}}";
    const LOAD_REFUSAL: &str = "{\"error\": {\"message\": \"the model can be loaded or unloaded only from this machine when no API key is set; set an API key to use controls from another machine\"}}";

    const DATA_POST_ROUTES: &[(&str, &str)] = &[
        ("/v1/chat/completions", "starts a chat completion"),
        ("/v1/completions", "starts a text completion"),
        ("/v1/messages", "starts a messages request"),
        ("/v1/v1/messages", "alias of /v1/messages"),
        ("/v1/messages/count_tokens", "counts message tokens without generation"),
        ("/v1/v1/messages/count_tokens", "alias of message count_tokens"),
        ("/v1/responses", "starts a responses request"),
        ("/v1/responses/", "trailing-slash alias of /v1/responses"),
        ("/v1/responses/{*rest}", "nested responses alias"),
        ("/v1/embeddings", "starts an embeddings request on a booked service"),
        (
            "/v1/audio/transcriptions",
            "starts a transcription request on a booked asr service",
        ),
        ("/tokenize", "tokenizes text without generation"),
        ("/detokenize", "detokenizes tokens without generation"),
        ("/apply-template", "renders a template without generation"),
        ("/api/v1/generate", "starts a KoboldCpp generation"),
        ("/api/extra/generate/stream", "starts a streamed KoboldCpp generation"),
        ("/api/extra/tokencount", "counts tokens without generation"),
    ];

    async fn ok() -> &'static str {
        "ok"
    }

    fn shared(api_key: &str) -> Shared {
        let handle = Setup::new(Config::default()).spawn(BTreeMap::new(), None, Hooks::logging());
        Shared {
            handle,
            cfg: Arc::new(ServerConfig {
                api_key: api_key.to_string(),
                ..ServerConfig::default()
            }),
            startup: None,
        }
    }

    fn gated_router(api_key: &str) -> Router {
        Router::new()
            .route("/v1/vram", post(ok))
            .route("/v1/status", get(ok))
            .layer(axum::middleware::from_fn_with_state(shared(api_key), gate))
    }

    fn peer(address: &str) -> SocketAddr {
        SocketAddr::new(address.parse::<IpAddr>().expect("the peer address parses"), 12345)
    }

    fn request(method: Method, path: &str, peer: Option<SocketAddr>) -> Request {
        let mut request = Request::builder()
            .method(method)
            .uri(path)
            .body(Body::empty())
            .expect("the request builds");
        if let Some(peer) = peer {
            request.extensions_mut().insert(ConnectInfo(ConnInfo::from_peer(peer)));
        }
        request
    }

    async fn send(app: &Router, request: Request) -> (StatusCode, String) {
        let response = app.clone().oneshot(request).await.expect("the gated router answers");
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .expect("the response body reads");
        let body = String::from_utf8(bytes.to_vec()).expect("the response body is UTF-8");
        (status, body)
    }

    async fn assert_reply(
        app: &Router,
        method: Method,
        path: &str,
        peer: Option<SocketAddr>,
        expected_status: StatusCode,
        expected_body: &str,
    ) {
        let context = format!("{method} {path} from {peer:?}");
        let (status, body) = send(app, request(method, path, peer)).await;
        assert_eq!(status, expected_status, "{context}");
        assert_eq!(body, expected_body, "{context}");
    }

    #[tokio::test]
    async fn gate_refuses_a_control_post_without_a_peer() {
        let app = gated_router("");
        assert_reply(
            &app,
            Method::POST,
            "/v1/vram",
            None,
            StatusCode::FORBIDDEN,
            VRAM_REFUSAL,
        )
        .await;
    }

    #[tokio::test]
    async fn gate_refuses_remote_peers_and_allows_loopback_peers() {
        let app = gated_router("");
        for address in ["10.0.0.5", "2001:db8::1"] {
            assert_reply(
                &app,
                Method::POST,
                "/v1/vram",
                Some(peer(address)),
                StatusCode::FORBIDDEN,
                VRAM_REFUSAL,
            )
            .await;
        }
        for address in ["::ffff:127.0.0.1", "127.0.0.1", "::1"] {
            assert_reply(
                &app,
                Method::POST,
                "/v1/vram",
                Some(peer(address)),
                StatusCode::OK,
                "ok",
            )
            .await;
        }
    }

    #[tokio::test]
    async fn gate_leaves_keyed_remote_controls_to_the_route() {
        let app = gated_router("K");
        assert_reply(
            &app,
            Method::POST,
            "/v1/vram",
            Some(peer("10.0.0.5")),
            StatusCode::OK,
            "ok",
        )
        .await;
    }

    #[tokio::test]
    async fn gate_does_not_gate_gets_and_folds_control_trailing_slashes() {
        let app = gated_router("");
        assert_reply(
            &app,
            Method::GET,
            "/v1/status",
            Some(peer("10.0.0.5")),
            StatusCode::OK,
            "ok",
        )
        .await;
        assert_reply(
            &app,
            Method::POST,
            "/load/",
            Some(peer("10.0.0.5")),
            StatusCode::FORBIDDEN,
            LOAD_REFUSAL,
        )
        .await;
    }

    fn leading_string(input: &str) -> Option<String> {
        if !input.starts_with('"') {
            return None;
        }
        let mut escaped = false;
        for (index, ch) in input.char_indices().skip(1) {
            if escaped {
                escaped = false;
                continue;
            }
            match ch {
                '\\' => escaped = true,
                '"' => return serde_json::from_str(&input[..=index]).ok(),
                _ => {}
            }
        }
        None
    }

    #[derive(Default)]
    struct MountScan {
        paths: BTreeSet<String>,
        problems: Vec<String>,
    }

    fn in_comment(text: &str, offset: usize) -> bool {
        let line_start = text[..offset].rfind('\n').map_or(0, |n| n + 1);
        text[line_start..offset].contains("//")
    }

    fn balanced_end(bytes: &[u8], open: usize) -> Option<usize> {
        let mut depth = 0usize;
        for (index, &byte) in bytes.iter().enumerate().skip(open) {
            match byte {
                b'(' => depth += 1,
                b')' => {
                    depth = depth.checked_sub(1)?;
                    if depth == 0 {
                        return Some(index + 1);
                    }
                }
                _ => {}
            }
        }
        None
    }

    fn first_argument(call: &str) -> Option<String> {
        let after = call.strip_prefix(".route")?.trim_start();
        let after = after.strip_prefix('(')?.trim_start();
        leading_string(after)
    }

    fn is_post_mount(call: &str) -> bool {
        call.contains("gated_post!") || call.contains("post(") || call.contains("post_service(")
    }

    fn scan_file(file: &str, text: &str, scan: &mut MountScan) {
        let bytes = text.as_bytes();
        let needle = [".route", "("].concat();
        let mut from = 0;
        while let Some(found) = text[from..].find(&needle) {
            let start = from + found;
            if in_comment(text, start) {
                from = start + needle.len();
                continue;
            }
            let open = start + ".route".len();
            let Some(end) = balanced_end(bytes, open) else {
                scan.problems.push(format!("{file}: unbalanced .route call"));
                break;
            };
            let call = &text[start..end];
            if is_post_mount(call) {
                if let Some(path) = first_argument(call) {
                    scan.paths.insert(path);
                } else {
                    scan.problems.push(format!(
                        "{file}: POST mount with a non-literal path ({}) - classify it",
                        call.lines().next().unwrap_or("").trim()
                    ));
                }
            }
            from = end;
        }
    }

    fn mounted_post_paths() -> MountScan {
        let routes = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/routes");
        let mut entries = fs::read_dir(&routes)
            .unwrap_or_else(|why| panic!("the routes dir reads: {why}"))
            .collect::<Result<Vec<_>, _>>()
            .unwrap_or_else(|why| panic!("the routes dir entries read: {why}"));
        entries.sort_by_key(std::fs::DirEntry::path);
        let mut scan = MountScan::default();
        for entry in entries {
            let path = entry.path();
            if path.extension().and_then(|extension| extension.to_str()) != Some("rs") {
                continue;
            }
            let source = fs::read_to_string(&path).unwrap_or_else(|why| panic!("{} reads: {why}", path.display()));
            scan_file(&path.display().to_string(), &source, &mut scan);
        }
        scan
    }

    #[test]
    fn every_post_mount_is_control_or_explicitly_listed_data() {
        let scan = mounted_post_paths();
        assert!(
            scan.problems.is_empty(),
            "unclassified POST mounts: {}",
            scan.problems.join("; ")
        );
        assert!(!scan.paths.is_empty(), "the source scan found no POST mounts");
        let listed_data: BTreeSet<&str> = DATA_POST_ROUTES.iter().map(|(path, _)| *path).collect();
        assert_eq!(listed_data.len(), DATA_POST_ROUTES.len(), "duplicate data POST route");
        for path in &scan.paths {
            let folded = folded_path(path);
            let control = CONTROL_ROUTES.iter().any(|(candidate, _)| *candidate == folded);
            let data = DATA_POST_ROUTES.iter().any(|(candidate, _)| *candidate == path);
            assert!(
                control || data,
                "POST mount {path} is in neither CONTROL_ROUTES nor DATA_POST_ROUTES"
            );
        }
        // Every control path must be mounted.
        for (candidate, _) in CONTROL_ROUTES {
            assert!(
                scan.paths.iter().any(|path| folded_path(path) == *candidate),
                "CONTROL_ROUTES entry {candidate} is not mounted"
            );
        }
        for (path, _) in DATA_POST_ROUTES {
            assert!(
                scan.paths.contains(*path),
                "listed data POST route {path} is not mounted"
            );
        }
    }

    #[test]
    fn control_paths_fold_trailing_slashes_and_only_post_is_gated() {
        assert_eq!(
            control_what(&Method::POST, "/v1/vram///"),
            Some("the VRAM reserve can be changed")
        );
        assert_eq!(control_what(&Method::GET, "/v1/vram"), None);
        assert_eq!(control_what(&Method::POST, "/v1/status"), None);
    }
}
