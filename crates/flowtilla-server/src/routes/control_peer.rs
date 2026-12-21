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
    while let Ok(Some(Ok(_chunk))) = tokio::time::timeout(Duration::from_secs(60), stream.next()).await {}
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
    use std::fs;
    use std::path::Path;

    use axum::http::Method;

    use super::{control_what, folded_path, CONTROL_ROUTES};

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

    fn literal_post_gates_paths(source: &str) -> Vec<String> {
        let mut paths = Vec::new();
        let mut offset = 0;
        while let Some(found) = source[offset..].find("post_gates(") {
            let args = offset + found + "post_gates(".len();
            let Some(comma) = source[args..].find(',') else {
                break;
            };
            let second = source[args + comma + 1..].trim_start();
            if let Some(path) = leading_string(second) {
                paths.push(path);
            }
            offset = args + comma + 1;
        }
        paths
    }

    #[test]
    fn every_literal_post_gates_path_is_in_the_control_table() {
        let routes = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/routes");
        let entries = fs::read_dir(&routes).unwrap_or_else(|why| panic!("the routes dir reads: {why}"));
        let mut found = 0;
        for entry in entries {
            let entry = entry.unwrap_or_else(|why| panic!("a routes dir entry reads: {why}"));
            let path = entry.path();
            if path.extension().and_then(|extension| extension.to_str()) != Some("rs") {
                continue;
            }
            let source = fs::read_to_string(&path).unwrap_or_else(|why| panic!("{} reads: {why}", path.display()));
            for path in literal_post_gates_paths(&source) {
                found += 1;
                let folded = folded_path(&path);
                assert!(
                    CONTROL_ROUTES.iter().any(|(candidate, _)| *candidate == folded),
                    "post_gates path {path} is missing from control_peer's table"
                );
            }
        }
        assert!(found > 0, "the source scan found no literal post_gates paths");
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
