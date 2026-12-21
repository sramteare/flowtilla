#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::path::{Path, PathBuf};

use axum::body::{to_bytes, Body};
use axum::http::{Method, Request, StatusCode};
use flowtilla_server::routes::events::{parse_limit, read_events, TAIL_BYTES};
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};

fn temp_dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("events-route-{name}-{}", std::process::id()));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).expect("remove old test directory");
    }
    std::fs::create_dir_all(&dir).expect("create test directory");
    dir
}

fn good_line(op: usize) -> String {
    json!({
        "timestamp": "2026-12-21T10:00:00Z",
        "level": "INFO",
        "event": "end",
        "op": op,
        "kind": "load",
        "model": "m",
        "replica": 1,
        "cards": "1",
        "duration_s": 1.5,
        "result": "ok"
    })
    .to_string()
}

fn write_lines(path: &Path, lines: &[String]) {
    let mut contents = lines.join("\n");
    contents.push('\n');
    std::fs::write(path, contents).expect("write events");
}

fn event_ops(answer: &Value) -> Vec<u64> {
    answer["events"]
        .as_array()
        .expect("events array")
        .iter()
        .map(|event| event["op"].as_u64().expect("numeric op"))
        .collect()
}

fn get_request(server: &TestServer, authorization: Option<&str>) -> Request<Body> {
    let mut builder = Request::builder()
        .method(Method::GET)
        .uri(format!("{}/api/events", server.url()))
        .header("host", "127.0.0.1");
    if let Some(authorization) = authorization {
        builder = builder.header("authorization", authorization);
    }
    builder.body(Body::empty()).expect("request")
}

async fn json_body(response: axum::response::Response) -> Value {
    let body = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    serde_json::from_slice(&body).expect("json")
}

#[test]
fn no_directory_is_disabled() {
    let _dir = temp_dir("none");
    assert_eq!(read_events(None, 50), json!({"enabled": false, "events": []}));
}

#[test]
fn empty_directory_is_enabled_empty() {
    let dir = temp_dir("empty");
    assert_eq!(read_events(Some(&dir), 50), json!({"enabled": true, "events": []}));
}

#[test]
fn invalid_lines_and_extra_keys_are_not_echoed() {
    let dir = temp_dir("reduce");
    let extra = json!({"event": "end", "op": 4, "prompt": "SECRETPROMPT"}).to_string();
    write_lines(
        &dir.join("swaps.2026-12-21.jsonl"),
        &[
            good_line(1),
            "{not json SECRETMARK".to_string(),
            good_line(2),
            extra,
            good_line(3),
        ],
    );
    let answer = read_events(Some(&dir), 50);
    let events = answer["events"].as_array().expect("events array");
    assert_eq!(events.len(), 4);
    assert!(events.iter().all(|event| event.get("prompt").is_none()));
    let serialized = answer.to_string();
    assert!(!serialized.contains("SECRETMARK"));
    assert!(!serialized.contains("SECRETPROMPT"));
}

#[test]
fn limit_parsing_and_result_cap() {
    assert_eq!(parse_limit("limit=1000"), 500);
    assert_eq!(parse_limit(""), 50);
    assert_eq!(parse_limit("limit=0"), 50);
    assert_eq!(parse_limit("limit=-2"), 50);
    assert_eq!(parse_limit("limit=abc"), 50);
    assert_eq!(parse_limit("x=1&limit=7"), 7);

    let dir = temp_dir("limit");
    let lines: Vec<String> = (1..=601).map(good_line).collect();
    write_lines(&dir.join("swaps.2026-12-21.jsonl"), &lines);
    let answer = read_events(Some(&dir), 500);
    let events = answer["events"].as_array().expect("events array");
    assert_eq!(events.len(), 500);
    assert_eq!(events.last().and_then(|event| event["op"].as_u64()), Some(601));
}

#[test]
fn newest_files_supply_oldest_first_events() {
    let dir = temp_dir("ordering");
    write_lines(
        &dir.join("swaps.2026-12-20.jsonl"),
        &(1..=5).map(good_line).collect::<Vec<_>>(),
    );
    write_lines(
        &dir.join("swaps.2026-12-21.jsonl"),
        &(6..=8).map(good_line).collect::<Vec<_>>(),
    );
    assert_eq!(event_ops(&read_events(Some(&dir), 6)), vec![3, 4, 5, 6, 7, 8]);
    assert_eq!(event_ops(&read_events(Some(&dir), 3)), vec![6, 7, 8]);
}

#[test]
fn non_event_files_are_never_read() {
    let dir = temp_dir("names");
    write_lines(&dir.join("swaps.2026-12-21.jsonl"), &[good_line(1)]);
    let secret = json!({"event": "start", "message": "SECRETFILE"}).to_string();
    write_lines(&dir.join("secret.jsonl"), std::slice::from_ref(&secret));
    write_lines(&dir.join("swaps.txt"), &[secret]);
    let answer = read_events(Some(&dir), 50);
    assert!(!answer.to_string().contains("SECRETFILE"));
    assert_eq!(event_ops(&answer), vec![1]);
}

#[test]
fn large_files_are_tail_bounded() {
    let dir = temp_dir("tail");
    let first = json!({"event": "end", "op": 1, "message": "FIRSTLINE"}).to_string();
    let padding = "x".repeat(300_000);
    let middle = json!({"event": "end", "op": 2, "message": padding}).to_string();
    let path = dir.join("swaps.2026-12-21.jsonl");
    write_lines(&path, &[first, middle, good_line(3)]);
    assert!(std::fs::metadata(&path).expect("metadata").len() > TAIL_BYTES);
    let answer = read_events(Some(&dir), 50);
    assert!(!answer.to_string().contains("FIRSTLINE"));
    assert_eq!(event_ops(&answer), vec![3]);
}

#[tokio::test]
async fn route_requires_key_and_reports_configuration() {
    let dir = temp_dir("route");
    write_lines(&dir.join("swaps.2026-12-21.jsonl"), &[good_line(1)]);
    let server = TestServer::start_with(&["A"], vec![fake_backend("A")], |cfg| {
        cfg.events_dir = Some(dir.clone());
        cfg.api_key = "k1".to_string();
    })
    .await
    .expect("server");

    let response = server.response(get_request(&server, None)).await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    let response = server.response(get_request(&server, Some("Bearer k1"))).await;
    assert_eq!(response.status(), StatusCode::OK);
    let content_type = response
        .headers()
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .expect("content type");
    assert!(content_type.starts_with("application/json"));
    let answer = json_body(response).await;
    assert_eq!(answer["enabled"].as_bool(), Some(true));
    assert_eq!(event_ops(&answer), vec![1]);
    drop(server);

    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server without events directory");
    let response = server.response(get_request(&server, None)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let answer = json_body(response).await;
    assert_eq!(answer["enabled"].as_bool(), Some(false));
    assert_eq!(answer["events"], json!([]));
}
