//! Read-only `GET /api/events?limit=N` behind `gates::check_auth`: with a
//! configured directory it reads only plain `swaps.*.jsonl` files there, newest
//! filename first and at most two files (the previous only when needed), each
//! tail-read to 262144 bytes when larger; `limit` defaults to 50, caps at 500,
//! and zero/negative/non-numeric values become 50. Invalid JSON, non-objects,
//! and objects without a string `event` are skipped; kept objects expose only
//! the 13 whitelisted keys. The 200 JSON answer contains the newest `limit`
//! events oldest first, with enabled-empty for a missing/unreadable directory
//! and disabled when unconfigured. This is W5's sibling for
//! `docs/web-ui-design.md` section 2.1's swap line.

use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use axum::extract::{OriginalUri, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use axum::routing::get;
use axum::Router;
use serde_json::{json, Map, Value};

use super::body::json_response;
use super::gates;
use super::Shared;

pub const EVENT_KEYS: [&str; 13] = [
    "cards",
    "duration_s",
    "event",
    "for_model",
    "kind",
    "level",
    "message",
    "model",
    "op",
    "replica",
    "result",
    "target",
    "timestamp",
];
pub const DEFAULT_LIMIT: usize = 50;
pub const MAX_LIMIT: usize = 500;
pub const TAIL_BYTES: u64 = 262_144;

#[must_use]
pub fn parse_limit(query: &str) -> usize {
    for pair in query.split('&') {
        let Some((key, value)) = pair.split_once('=') else {
            continue;
        };
        if key == "limit" {
            return value
                .parse::<usize>()
                .ok()
                .filter(|limit| *limit > 0)
                .map_or(DEFAULT_LIMIT, |limit| limit.min(MAX_LIMIT));
        }
    }
    DEFAULT_LIMIT
}

#[must_use]
pub fn read_events(dir: Option<&Path>, limit: usize) -> Value {
    let Some(dir) = dir else {
        return json!({"enabled": false, "events": []});
    };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return json!({"enabled": true, "events": []});
    };
    let mut files: Vec<(String, PathBuf)> = entries
        .filter_map(|entry| {
            let entry = entry.ok()?;
            if !entry.file_type().ok()?.is_file() {
                return None;
            }
            let name = entry.file_name();
            let name = name.to_str()?;
            if !(name.starts_with("swaps.") && std::path::Path::new(name).extension().is_some_and(|ext| ext == "jsonl"))
            {
                return None;
            }
            Some((name.to_owned(), entry.path()))
        })
        .collect();
    files.sort_by(|left, right| right.0.cmp(&left.0));
    let Some((_, newest)) = files.first() else {
        return json!({"enabled": true, "events": []});
    };

    let mut events = read_file_events(newest);
    if events.len() < limit {
        if let Some((_, previous)) = files.get(1) {
            let mut older = read_file_events(previous);
            older.append(&mut events);
            events = older;
        }
    }
    if events.len() > limit {
        events = events.split_off(events.len() - limit);
    }
    json!({"enabled": true, "events": events})
}

fn read_file_events(path: &Path) -> Vec<Value> {
    let Ok(mut file) = std::fs::File::open(path) else {
        return Vec::new();
    };
    let Ok(metadata) = file.metadata() else {
        return Vec::new();
    };
    let len = metadata.len();
    let mut bytes = Vec::new();
    if len > TAIL_BYTES {
        if file.seek(SeekFrom::End(-TAIL_BYTES.cast_signed())).is_err() {
            return Vec::new();
        }
        if file.read_to_end(&mut bytes).is_err() {
            return Vec::new();
        }
        let Some(newline) = bytes.iter().position(|byte| *byte == b'\n') else {
            return Vec::new();
        };
        bytes = bytes.split_off(newline + 1);
    } else if file.read_to_end(&mut bytes).is_err() {
        return Vec::new();
    }

    bytes
        .split(|byte| *byte == b'\n')
        .filter_map(|line| {
            let value: Value = serde_json::from_slice(line).ok()?;
            let object = value.as_object()?;
            object.get("event").and_then(Value::as_str)?;
            let mut reduced = Map::new();
            for key in EVENT_KEYS {
                if let Some(value) = object.get(key) {
                    reduced.insert(key.to_owned(), value.clone());
                }
            }
            Some(Value::Object(reduced))
        })
        .collect()
}

#[must_use = "these routes do nothing unless they are merged into the app"]
pub(crate) fn router(shared: Shared) -> Router {
    Router::new().route("/api/events", get(list_events)).with_state(shared)
}

async fn list_events(State(shared): State<Shared>, OriginalUri(uri): OriginalUri, headers: HeaderMap) -> Response {
    if let Some(deny) = gates::check_auth(&shared, &headers) {
        return deny;
    }
    let limit = parse_limit(uri.query().unwrap_or(""));
    let dir = shared.cfg.events_dir.clone();
    let configured = dir.is_some();
    let data = match tokio::task::spawn_blocking(move || read_events(dir.as_deref(), limit)).await {
        Ok(data) => data,
        Err(_) => json!({"enabled": configured, "events": []}),
    };
    json_response(StatusCode::OK, &data.to_string())
}
