//! The gates of a control POST, in the Python's order: `_authorized`,
//! `_foreign_page`, `_own_page` (`serve/handler.py` 453-462, 301-320,
//! 996-1015).

use axum::http::{header, HeaderMap, StatusCode};
use axum::response::Response;

use super::body::{err_body, json_response, msg_body};
use super::Shared;

/// `serve/handler.py` 453-462 `_authorized`.
pub(crate) fn check_auth(shared: &Shared, headers: &HeaderMap) -> Option<Response> {
    if shared.cfg.api_key.is_empty() {
        return None;
    }
    let auth = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();
    let given = if auth.to_lowercase().starts_with("bearer ") {
        auth[7..].trim()
    } else {
        headers
            .get("x-api-key")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
    };
    if given == shared.cfg.api_key {
        return None;
    }
    Some(json_response(
        StatusCode::UNAUTHORIZED,
        &err_body("authentication_error", "missing or wrong API key"),
    ))
}

/// `serve/handler.py` 301-320 `_foreign_page`: without a key, a `/v1` or
/// tokenizer POST from another site's page needs an allowed Origin, and with
/// one a JSON body.
fn foreign_page(shared: &Shared, headers: &HeaderMap) -> Option<Response> {
    if !shared.cfg.api_key.is_empty() {
        return None;
    }
    let origin = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok())?;
    if !origin_allowed(shared, headers, origin) {
        return Some(json_response(
            StatusCode::FORBIDDEN,
            &err_body(
                "forbidden",
                &format!(
                    "web pages of {origin} may not use this server without an API key; \
                     start the server with --api-key KEY, or add the page's host with \
                     --allowed-host (or its origin with --cors-origin)"
                ),
            ),
        ));
    }
    if !is_json_content_type(headers) {
        return Some(json_response(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            &msg_body("send application/json"),
        ));
    }
    None
}

/// Whether an Origin may reach the server without a key: this server's own
/// address or a trusted origin (Python `origin_allowed` of the control-route
/// check; the CORS list belongs with the page routes, task 6b-2+).
fn origin_allowed(shared: &Shared, headers: &HeaderMap, origin: &str) -> bool {
    same_host(headers, origin)
        || shared
            .cfg
            .trusted_origins
            .iter()
            .any(|t| origin.trim_end_matches('/').to_lowercase() == t.trim().trim_end_matches('/').to_lowercase())
}

/// `serve/handler.py` 996-1015 `_own_page`: a JSON body and no foreign Origin,
/// so another site's page cannot control the model. `what` names the route in
/// the 403 (`OWN_PAGE_ROUTES`, `serve/handler.py` 71-86).
pub(crate) fn own_page(shared: &Shared, what: &str, headers: &HeaderMap) -> Option<Response> {
    if !is_json_content_type(headers) {
        return Some(json_response(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            &msg_body("send application/json"),
        ));
    }
    let origin = headers
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .trim()
        .trim_end_matches('/');
    if origin.is_empty() {
        return None;
    }
    if same_host(headers, origin) {
        return None;
    }
    let trusted = shared
        .cfg
        .trusted_origins
        .iter()
        .any(|t| origin.to_lowercase() == t.trim().trim_end_matches('/').to_lowercase());
    if trusted {
        return None;
    }
    Some(json_response(
        StatusCode::FORBIDDEN,
        &msg_body(&format!("{what} only from the server's own page")),
    ))
}

/// The Origin is this server's own address: `http(s)://<Host>`
/// (`serve/handler.py` 1002-1008 `same_host`).
fn same_host(headers: &HeaderMap, origin: &str) -> bool {
    let lower = origin.to_lowercase();
    let Some((scheme, rest)) = lower.split_once("://") else {
        return false;
    };
    if scheme != "http" && scheme != "https" {
        return false;
    }
    let host = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .trim()
        .to_lowercase();
    !host.is_empty() && rest == host
}

/// `serve/handler.py` 298-299 `_is_json_content_type`.
fn is_json_content_type(headers: &HeaderMap) -> bool {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .eq_ignore_ascii_case("application/json")
}

/// All three gates of a control POST, in the Python's `do_POST` order
/// (`serve/handler.py` 619-628): key, the `/v1` page check, then the own-page
/// check. `path` decides whether the `/v1` page check runs.
pub(crate) fn post_gates(shared: &Shared, path: &str, what: &str, headers: &HeaderMap) -> Result<(), Response> {
    if let Some(deny) = check_auth(shared, headers) {
        return Err(deny);
    }
    if path.starts_with("/v1/") {
        if let Some(deny) = foreign_page(shared, headers) {
            return Err(deny);
        }
    }
    if let Some(deny) = own_page(shared, what, headers) {
        return Err(deny);
    }
    Ok(())
}

/// The two gates of a POST that is not a control route (`serve/handler.py`
/// 620-627): the key, then the `/v1/` page check. `/v1/chat/completions` is
/// not in `OWN_PAGE_ROUTES` (71-86), so its own-page check does not run - a
/// client's page is expected to post here, which is what makes it a data route
/// and not a control one.
pub(crate) fn api_gates(shared: &Shared, path: &str, headers: &HeaderMap) -> Result<(), Response> {
    if let Some(deny) = check_auth(shared, headers) {
        return Err(deny);
    }
    if path.starts_with("/v1/") || path == "/tokenize" || path == "/detokenize" {
        if let Some(deny) = foreign_page(shared, headers) {
            return Err(deny);
        }
    }
    Ok(())
}
