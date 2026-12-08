//! The `shaper_corpus.jsonl` reader, its field accessors and the event texts
//! for the run-8c replay crate (`shaping_la7_end.rs`); mirrors the 8a reader
//! in `shaping_la7_shaper.rs` - integration tests are separate crates. The
//! replay uses every item, so nothing here reads as dead code.
//!
//! Run 8e moved the replay driver (`replay` and its pass, plan and finish
//! checks) from `shaping_la7_end.rs` in here, so the run-8e named-port crates
//! (`shaping_la7_ports.rs`, `shaping_la7_ports_2.rs`) drive one session
//! through the Shaper with the same code instead of copying it. `replay`
//! returns the Shaper's own output as `Shaped`, pinned against the session's
//! record before it is handed back. Run 8g split the driver and the
//! `ShapeConfig` mapping out into `driver.rs` (which loads the mapping as
//! `mapping.rs` and the Qwen dialect and the marks as the sibling
//! `dialect.rs`); the crates that use them load both files with `#[path]`.

use flowtilla_models::parse::{Event, EventKind};
use serde_json::{Map, Value};
use std::fs;
use std::path::PathBuf;

pub fn corpus() -> Vec<(usize, Map<String, Value>)> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join("shaping_la7")
        .join("shaper_corpus.jsonl");
    let text = fs::read_to_string(path).expect("the corpus file must exist");
    text.lines()
        .enumerate()
        .skip(1)
        .map(|(idx, line)| {
            let line_no = idx + 1;
            let v: Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("line {line_no}: {e}"));
            let Value::Object(map) = v else {
                panic!("line {line_no}: a session must be a JSON object");
            };
            (line_no, map)
        })
        .collect()
}

pub fn as_obj<'a>(v: &'a Value, line: usize, what: &str) -> &'a Map<String, Value> {
    let Value::Object(map) = v else {
        panic!("{what} at line {line} must be a JSON object");
    };
    map
}

pub fn field<'a>(map: &'a Map<String, Value>, key: &str, line: usize, what: &str) -> &'a Value {
    map.get(key)
        .unwrap_or_else(|| panic!("line {line}: the {what} must hold \"{key}\""))
}

pub fn as_str<'a>(v: &'a Value, line: usize, what: &str) -> &'a str {
    v.as_str()
        .unwrap_or_else(|| panic!("line {line}: the {what} must be a string"))
}

pub fn as_i64(v: &Value, line: usize, what: &str) -> i64 {
    v.as_i64()
        .unwrap_or_else(|| panic!("line {line}: the {what} must be an integer"))
}

pub fn as_ids(v: &Value, line: usize, what: &str) -> Vec<u32> {
    v.as_array()
        .unwrap_or_else(|| panic!("line {line}: the {what} must be an array of ids"))
        .iter()
        .map(|id| u32::try_from(as_i64(id, line, &format!("{what} id"))).unwrap_or_else(|_| panic!("an id in range")))
        .collect()
}

pub fn opt_str(v: &Value) -> Option<String> {
    if v.is_null() {
        None
    } else {
        Some(v.as_str().expect("a string").to_string())
    }
}

pub fn corpus_event_text(ev: &Map<String, Value>, line: usize) -> String {
    let kind = as_str(field(ev, "event", line, "an Event's kind"), line, "the Event kind");
    let text = as_str(field(ev, "text", line, "an event"), line, "the text");
    match kind {
        "content" | "reasoning" => format!("{kind} {text:?}"),
        "tool_args" => {
            let name = as_str(field(ev, "name", line, "a call"), line, "the call name");
            format!("{kind} {name} {text:?}")
        }
        "tool_call" | "tool_start" => {
            let name = as_str(field(ev, "name", line, "a call"), line, "the call name");
            let args = field(ev, "arguments", line, "a call").to_string();
            format!("{kind} {name} {args}")
        }
        other => panic!("line {line}: unknown Event kind {other:?}"),
    }
}

pub fn rust_event_text(ev: &Event) -> String {
    let kind = match ev.kind {
        EventKind::Reasoning => "reasoning",
        EventKind::Content => "content",
        EventKind::ToolCall => "tool_call",
        EventKind::ToolStart => "tool_start",
        EventKind::ToolArgs => "tool_args",
    };
    if ev.kind == EventKind::ToolArgs {
        return format!("{kind} {} {:?}", ev.call.as_ref().map_or("", |c| &c.name), ev.text);
    }
    match &ev.call {
        None => format!("{kind} {:?}", ev.text),
        Some(c) => format!("{kind} {} {}", c.name, c.arguments),
    }
}

/// The corpus's non-ping events, in order, as text - without the
/// `{"finish": true}` line, which is the done dict itself (compared as one).
pub fn expected_events(events: &[Value], line: usize) -> Vec<String> {
    events
        .iter()
        .filter(|v| {
            let ev = as_obj(v, line, "an event");
            field(ev, "kind", line, "an event") == "event"
                && as_obj(field(ev, "tag", line, "an event's tag"), line, "an event tag").get("finish")
                    != Some(&Value::Bool(true))
        })
        .map(|v| corpus_event_text(as_obj(v, line, "an event"), line))
        .collect()
}

/// A pass's recorded sampling value, as the Shaper's 0-means-absent field.
pub fn sampled(map: &Map<String, Value>, key: &str) -> i64 {
    map.get(key).map_or(0, |v| v.as_i64().expect("a sampled integer"))
}
