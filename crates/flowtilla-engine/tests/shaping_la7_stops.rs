// Tests for `flowtilla_engine::shaping::stops` (BASALT `serve/util/text.py`
// T108-140, `serve/service.py` S1751-1764 and S2377-2378).
//
// `stop_corpus_replay` replays the sessions of
// `tests/data/shaping_la7/stop_corpus.jsonl`, recorded from the real Python
// (see that directory's README): every matcher session's push outputs, flush
// and final hit, and every cut session's batch outputs, exact against the
// corpus. The recorded flush is checked through `finish_stops`, which emits
// exactly that text when nothing matched and a tail is held (S2377-2378).
// The reader refuses unknown shapes: unknown session or event kinds, unknown
// fields, missing fields.
//
// `matcher_holds_back_only_a_possible_prefix` ports BASALT
// `serve/tests/test_server.py::test_matcher_holds_back_only_a_possible_prefix`
// (L614).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::shaping::{cut, finish_stops, StopMatcher};
use flowtilla_models::parse::{Event, EventKind, ToolCall};
use serde_json::{Map, Value};
use std::fs;
use std::path::PathBuf;

fn corpus_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join("shaping_la7")
        .join("stop_corpus.jsonl")
}

fn as_obj<'a>(v: &'a Value, line: usize, what: &str) -> &'a Map<String, Value> {
    let Value::Object(map) = v else {
        panic!("line {line}: {what} must be a JSON object");
    };
    map
}

fn field<'a>(map: &'a Map<String, Value>, key: &str, line: usize, what: &str) -> &'a Value {
    match map.get(key) {
        Some(v) => v,
        None => panic!("line {line}: {what} has no \"{key}\""),
    }
}

fn as_str<'a>(v: &'a Value, line: usize, what: &str) -> &'a str {
    let Value::String(s) = v else {
        panic!("line {line}: {what} must be a string");
    };
    s.as_str()
}

fn as_str_vec(v: &Value, line: usize, what: &str) -> Vec<String> {
    let Value::Array(items) = v else {
        panic!("line {line}: {what} must be a list of strings");
    };
    items.iter().map(|i| as_str(i, line, what).to_string()).collect()
}

/// A recorded event, refusing any shape the format does not define.
fn event_from(v: &Value, line: usize) -> Event {
    let map = as_obj(v, line, "an event");
    let kind = match as_str(field(map, "kind", line, "an event"), line, "an event's kind") {
        "content" => EventKind::Content,
        "reasoning" => EventKind::Reasoning,
        "tool_call" => EventKind::ToolCall,
        other => panic!("line {line}: unknown event kind {other:?}"),
    };
    let mut allowed: Vec<&str> = vec!["kind", "text"];
    if kind == EventKind::ToolCall {
        allowed.push("name");
        allowed.push("arguments");
    }
    for key in map.keys() {
        assert!(
            allowed.contains(&key.as_str()),
            "line {line}: unknown event field {key:?}"
        );
    }
    let text = as_str(field(map, "text", line, "an event"), line, "an event's text").to_string();
    let call = if kind == EventKind::ToolCall {
        let name = as_str(field(map, "name", line, "a tool_call event"), line, "a call's name").to_string();
        let Value::Object(args) = field(map, "arguments", line, "a tool_call event") else {
            panic!("line {line}: a call's arguments must be a JSON object");
        };
        let arguments = Value::Object(args.clone());
        Some(ToolCall {
            name,
            arguments,
            id: String::new(),
        })
    } else {
        None
    };
    Event { kind, text, call }
}

fn event_list(v: &Value, line: usize, what: &str) -> Vec<Event> {
    let Value::Array(items) = v else {
        panic!("line {line}: {what} must be a list of events");
    };
    items.iter().map(|i| event_from(i, line)).collect()
}

struct Counts {
    match_sessions: usize,
    pushes: usize,
    cut_sessions: usize,
    batches: usize,
    out_events: usize,
}

/// Replays the corpus: every push output, flush, hit and cut output exact.
#[test]
fn stop_corpus_replay() {
    let text = fs::read_to_string(corpus_path()).unwrap();
    let mut counts = Counts {
        match_sessions: 0,
        pushes: 0,
        cut_sessions: 0,
        batches: 0,
        out_events: 0,
    };
    for (idx, line) in text.lines().enumerate() {
        let line_no = idx + 1;
        if line_no == 1 {
            let header: Value = serde_json::from_str(line).unwrap();
            assert!(header.get("header").is_some(), "the first corpus line is the header");
            continue;
        }
        let session: Value = serde_json::from_str(line).unwrap();
        let map = as_obj(&session, line_no, "a session");
        match as_str(field(map, "kind", line_no, "a session"), line_no, "a session kind") {
            "match" => {
                counts.match_sessions += 1;
                let stops = as_str_vec(field(map, "stops", line_no, "a match session"), line_no, "the stops");
                let chunks = as_str_vec(field(map, "chunks", line_no, "a match session"), line_no, "the chunks");
                let pushes = as_str_vec(
                    field(map, "pushes", line_no, "a match session"),
                    line_no,
                    "the push outputs",
                );
                let flush = as_str(
                    field(map, "flush", line_no, "a match session"),
                    line_no,
                    "the flush output",
                );
                let hit_value = field(map, "hit", line_no, "a match session");
                let hit = if hit_value.is_null() {
                    None
                } else {
                    Some(as_str(hit_value, line_no, "the hit"))
                };
                assert_eq!(chunks.len(), pushes.len(), "line {line_no}: one push output per chunk");
                let mut m = StopMatcher::new(stops.clone());
                for (n, (chunk, want)) in chunks.iter().zip(&pushes).enumerate() {
                    counts.pushes += 1;
                    assert_eq!(m.push(chunk), *want, "line {line_no}: push #{n} of stops {stops:?}");
                }
                let want_finish = if hit.is_none() && !flush.is_empty() {
                    Some(Event {
                        kind: EventKind::Content,
                        text: flush.to_string(),
                        call: None,
                    })
                } else {
                    None
                };
                assert_eq!(
                    finish_stops(Some(&mut m)),
                    want_finish,
                    "line {line_no}: finish_stops of stops {stops:?} chunks {chunks:?}"
                );
                assert_eq!(m.hit(), hit, "line {line_no}: hit of stops {stops:?} chunks {chunks:?}");
                assert!(m.held().is_empty(), "line {line_no}: nothing is held after the finish");
            }
            "cut" => {
                counts.cut_sessions += 1;
                let stops = as_str_vec(field(map, "stops", line_no, "a cut session"), line_no, "the stops");
                let Value::Array(batches) = field(map, "batches", line_no, "a cut session") else {
                    panic!("line {line_no}: batches must be a list of event lists");
                };
                let Value::Array(outs) = field(map, "outs", line_no, "a cut session") else {
                    panic!("line {line_no}: outs must be a list of event lists");
                };
                assert_eq!(batches.len(), outs.len(), "line {line_no}: one output per batch");
                let mut matcher = if stops.is_empty() {
                    None
                } else {
                    Some(StopMatcher::new(stops.clone()))
                };
                for (n, (batch, want)) in batches.iter().zip(outs).enumerate() {
                    counts.batches += 1;
                    let evs = event_list(batch, line_no, "a batch");
                    let want = event_list(want, line_no, "a batch output");
                    counts.out_events += want.len();
                    let got = cut(matcher.as_mut(), evs.clone());
                    assert_eq!(got, want, "line {line_no}: cut of batch #{n} of stops {stops:?}");
                }
            }
            other => panic!("line {line_no}: unknown session kind {other:?}"),
        }
    }
    println!(
        "stop corpus: {} matcher sessions, {} pushes; {} cut sessions, {} batches, {} out events",
        counts.match_sessions, counts.pushes, counts.cut_sessions, counts.batches, counts.out_events
    );
}

/// BASALT `serve/tests/test_server.py`
/// `test_matcher_holds_back_only_a_possible_prefix` (L614): "<" may start
/// "</s>", so only "<" is held; "b" shows it was not, and the held "<b"
/// comes back; a stop that matches leaves nothing after it.
#[test]
fn matcher_holds_back_only_a_possible_prefix() {
    let mut m = StopMatcher::new(vec!["</s>".to_string()]);
    assert_eq!(m.push("a <"), "a "); // "<" may start "</s>"
    assert_eq!(m.push("b"), "<b"); // it did not
    assert_eq!(m.push("c </"), "c ");
    assert_eq!(m.push("s> d"), "");
    assert_eq!(m.hit(), Some("</s>"));
    assert_eq!(m.push("more"), "");
}
