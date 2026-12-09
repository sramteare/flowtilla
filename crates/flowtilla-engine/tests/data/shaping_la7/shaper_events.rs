//! The corpus's events and the Rust events as comparable strings, for the
//! run-8b opening and one-pass replay crates, split out of
//! `shaping_la7_shaper.rs` in run 8g and loaded with `#[path]` (as
//! `rv_c2b.rs:30` does); both crates use both texts.

use crate::shaper_read::{as_str, field};
use flowtilla_models::parse::{Event, EventKind};
use serde_json::{Map, Value};

/// The corpus's pass-0 events as comparable strings: the kind the Event
/// carries, its text debug-quoted, and for a call its name and arguments.
pub fn corpus_event_text(ev: &Map<String, Value>, line: usize) -> String {
    let kind = as_str(field(ev, "event", line, "an Event's kind"), line, "the Event kind");
    let text = as_str(field(ev, "text", line, "an event's text"), line, "the text");
    match kind {
        "content" | "reasoning" => format!("{kind} {text:?}"),
        "tool_args" => {
            let name = as_str(field(ev, "name", line, "a call's name"), line, "the call name");
            format!("{kind} {name} {text:?}")
        }
        "tool_call" | "tool_start" => {
            let name = as_str(field(ev, "name", line, "a call's name"), line, "the call name");
            let args = field(ev, "arguments", line, "a call's arguments").to_string();
            format!("{kind} {name} {args}")
        }
        other => panic!("line {line}: unknown Event kind {other:?}"),
    }
}

/// A Rust event as the same string.
pub fn rust_event_text(ev: &Event) -> String {
    let kind = match ev.kind {
        EventKind::Reasoning => "reasoning",
        EventKind::Content => "content",
        EventKind::ToolCall => "tool_call",
        EventKind::ToolStart => "tool_start",
        EventKind::ToolArgs => "tool_args",
    };
    if ev.kind == EventKind::ToolArgs {
        let name = ev.call.as_ref().map_or("", |c| c.name.as_str());
        return format!("{kind} {name} {:?}", ev.text);
    }
    match &ev.call {
        None => format!("{kind} {:?}", ev.text),
        Some(c) => format!("{kind} {} {}", c.name, c.arguments),
    }
}
