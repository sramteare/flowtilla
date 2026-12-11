// Parity test for `flowtilla_models::qwen_dialect::QwenParser`.
//
// The Qwen dialect's parser (serve/models/qwen.py:27-28) is the default-config
// `serve.frontend.OutputParser`, so the recorded sessions of
// `tests/data/qwen4/parser_corpus.jsonl` whose `class` is `OutputParser` are
// exactly what `QwenParser` must reproduce. This test replays each of them
// through `QwenParser` - every event kind, text and call name/arguments,
// byte-exact against the recorded Python - with the replay helper copied from
// `tests/qwen4_output_parser.rs`. The corpus's `Qwen4Parser` sessions belong to
// the Qwen4 dialect (its marks), so this test counts and skips them; the `fn`
// records are Qwen4's pure functions, left to the qwen4 tests.
//
// The corpus is REUSED, never regenerated here: its header names the encoding
// (`format`) and the input cap, and the reader refuses (never skips) any shape
// it does not know.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_models::parse::{Event, EventKind};
use flowtilla_models::qwen_dialect::QwenParser;
use serde_json::Value;
use std::path::PathBuf;

/// The part of a parser the session replay drives, so the reader is the same
/// shape as the one in `tests/qwen4_output_parser.rs`.
trait ParserLike {
    fn feed(&mut self, delta: &str, final_: bool) -> Vec<Event>;
    fn finish(&mut self) -> Vec<Event>;
    fn set_buf(&mut self, value: String);
}

impl ParserLike for QwenParser {
    fn feed(&mut self, delta: &str, final_: bool) -> Vec<Event> {
        QwenParser::feed(self, delta, final_)
    }

    fn finish(&mut self) -> Vec<Event> {
        QwenParser::finish(self)
    }

    fn set_buf(&mut self, value: String) {
        QwenParser::set_buf(self, value);
    }
}

fn corpus_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join("qwen4")
        .join("parser_corpus.jsonl")
}

fn kind_of(s: &str) -> Option<EventKind> {
    match s {
        "reasoning" => Some(EventKind::Reasoning),
        "content" => Some(EventKind::Content),
        "tool_call" => Some(EventKind::ToolCall),
        "tool_start" => Some(EventKind::ToolStart),
        "tool_args" => Some(EventKind::ToolArgs),
        _ => None,
    }
}

fn kind_name(kind: EventKind) -> &'static str {
    match kind {
        EventKind::Reasoning => "reasoning",
        EventKind::Content => "content",
        EventKind::ToolCall => "tool_call",
        EventKind::ToolStart => "tool_start",
        EventKind::ToolArgs => "tool_args",
    }
}

/// One event as printed in a mismatch line.
fn repr(kind: EventKind, text: &str, call: Option<(&str, &Value)>) -> String {
    let kind = kind_name(kind);
    match call {
        Some((name, args)) => format!("[{kind:?}, {text:?}, {name:?}, {args}]"),
        None => format!("[{kind:?}, {text:?}]"),
    }
}

/// A wanted event: kind, text, and the recorded call if the event has one.
struct Want {
    kind: EventKind,
    text: String,
    call: Option<(String, Value)>,
}

/// What the corpus reader collected: what it refused (each one fails the test
/// with the session name), the (session, call, got, want) mismatches, and the
/// session counts.
struct Corpus {
    refusals: Vec<String>,
    mismatches: Vec<String>,
    replayed: usize,
    skipped_qwen4: usize,
    fn_records: usize,
}

fn got_repr(e: &Event) -> String {
    match &e.call {
        Some(c) => repr(e.kind, &e.text, Some((&c.name, &c.arguments))),
        None => repr(e.kind, &e.text, None),
    }
}

fn want_repr(w: &Want) -> String {
    match &w.call {
        Some((name, args)) => repr(w.kind, &w.text, Some((name.as_str(), args))),
        None => repr(w.kind, &w.text, None),
    }
}

/// Reads the recorded event array, refusing (never skipping) any shape the
/// header's `format` description does not allow: an event is `[kind, text]`,
/// or `[kind, text, name, arguments]` when it has a call.
fn read_want(evts: &[Value], session: &str, ci: usize, refusals: &mut Vec<String>) -> Option<Vec<Want>> {
    let mut wants = Vec::new();
    for (ei, e) in evts.iter().enumerate() {
        let Some(arr) = e.as_array() else {
            refusals.push(format!("{session}: call {ci} event {ei}: not an array"));
            return None;
        };
        let Some(kind) = arr.first().and_then(Value::as_str).and_then(kind_of) else {
            let shown = arr.first().map_or_else(|| "<none>".to_string(), Value::to_string);
            refusals.push(format!("{session}: call {ci} event {ei}: unknown event kind {shown}"));
            return None;
        };
        let Some(text) = arr.get(1).and_then(Value::as_str) else {
            refusals.push(format!("{session}: call {ci} event {ei}: text is not a string"));
            return None;
        };
        let text = text.to_string();
        let call = match arr.len() {
            2 => None,
            4 => {
                let Some(name) = arr[2].as_str() else {
                    refusals.push(format!("{session}: call {ci} event {ei}: call name is not a string"));
                    return None;
                };
                Some((name.to_string(), arr[3].clone()))
            }
            n => {
                refusals.push(format!(
                    "{session}: call {ci} event {ei}: unknown event shape ({n} fields)"
                ));
                return None;
            }
        };
        wants.push(Want { kind, text, call });
    }
    Some(wants)
}

/// Compares the events of one replayed call with the recorded ones, recording
/// a mismatch per differing event.
fn compare_events(got: &[Event], wants: &[Want], session: &str, label: &str, corpus: &mut Corpus) {
    if got.len() != wants.len() {
        corpus.mismatches.push(format!(
            "{session}: {label}: got {} events [{}], want {} [{}]",
            got.len(),
            got.iter().map(got_repr).collect::<Vec<_>>().join(", "),
            wants.len(),
            wants.iter().map(want_repr).collect::<Vec<_>>().join(", ")
        ));
        return;
    }
    for (ei, (g, w)) in got.iter().zip(wants.iter()).enumerate() {
        let call_ok = match (&w.call, &g.call) {
            (None, None) => true,
            (Some((wn, wa)), Some(gc)) => gc.name == *wn && gc.arguments == *wa,
            _ => false,
        };
        if g.kind != w.kind || g.text != w.text || !call_ok {
            corpus.mismatches.push(format!(
                "{session}: {label}: event {ei}: got {}, want {}",
                got_repr(g),
                want_repr(w)
            ));
        }
    }
}

/// One recorded call: a feed `["f", delta, final, events]`, a finish
/// `["x", events]`, or a buffer assignment `["b", value]` (the `buf` setter;
/// it returns nothing), compared event by event. `false` means the reader
/// refused the call: the session is over.
fn replay_call(parser: &mut dyn ParserLike, call: &Value, session: &str, ci: usize, corpus: &mut Corpus) -> bool {
    let Some(arr) = call.as_array() else {
        corpus.refusals.push(format!("{session}: call {ci}: not an array"));
        return false;
    };
    if arr.first().is_some_and(|t| t == "b") {
        let Some(value) = arr.get(1).and_then(Value::as_str) else {
            corpus
                .refusals
                .push(format!("{session}: call {ci}: a buf set is not [\"b\", string]"));
            return false;
        };
        parser.set_buf(value.to_string());
        return true;
    }
    let (feed, want_events): (Option<(&Value, &Value)>, &Value) = match arr.first().and_then(Value::as_str) {
        Some("f") if arr.len() == 4 => (Some((&arr[1], &arr[2])), &arr[3]),
        Some("x") if arr.len() == 2 => (None, &arr[1]),
        other => {
            let shown = other.map_or_else(|| "<none>".to_string(), ToString::to_string);
            corpus
                .refusals
                .push(format!("{session}: call {ci}: unknown call tag {shown}"));
            return false;
        }
    };
    let Some(evts) = want_events.as_array() else {
        corpus
            .refusals
            .push(format!("{session}: call {ci}: events is not an array"));
        return false;
    };
    let Some(wants) = read_want(evts, session, ci, &mut corpus.refusals) else {
        return false;
    };
    let got = match feed {
        Some((delta, final_)) => {
            if let (Some(d), Some(f)) = (delta.as_str(), final_.as_bool()) {
                parser.feed(d, f)
            } else {
                corpus
                    .refusals
                    .push(format!("{session}: call {ci}: feed is not (string, bool)"));
                return false;
            }
        }
        None => parser.finish(),
    };
    compare_events(&got, &wants, session, &format!("call {ci}"), corpus);
    true
}

/// One recorded session of the named class: the `OutputParser` sessions are
/// replayed through `QwenParser`, the `Qwen4Parser` ones are counted and
/// skipped (they belong to the Qwen4 dialect), and any other class is refused.
fn replay_session(value: &Value, class: &str, session: &str, corpus: &mut Corpus) {
    if class == "Qwen4Parser" {
        corpus.skipped_qwen4 += 1;
        return;
    }
    if class != "OutputParser" {
        corpus.refusals.push(format!("{session}: unknown class {class:?}"));
        return;
    }
    let Some(thinking) = value["thinking"].as_bool() else {
        corpus.refusals.push(format!("{session}: thinking is not a bool"));
        return;
    };
    let Some(stream_tools) = value["stream_tools"].as_bool() else {
        corpus.refusals.push(format!("{session}: stream_tools is not a bool"));
        return;
    };
    let tools = value["tools"].clone();
    if !tools.is_null() && !tools.is_array() {
        corpus
            .refusals
            .push(format!("{session}: tools is neither null nor an array"));
        return;
    }
    let Some(calls) = value["calls"].as_array() else {
        corpus.refusals.push(format!("{session}: calls is not an array"));
        return;
    };
    let mut parser: Box<dyn ParserLike> = Box::new(QwenParser::new(
        thinking,
        if tools.is_null() { None } else { Some(&tools) },
        stream_tools,
    ));
    corpus.replayed += 1;
    // Every recorded call is an outermost one: replayed one to one, no pair
    // joining anywhere.
    let mut ci = 0;
    while ci < calls.len() {
        if !replay_call(parser.as_mut(), &calls[ci], session, ci, corpus) {
            return;
        }
        ci += 1;
    }
}

#[test]
fn parser_corpus() {
    let text = std::fs::read_to_string(corpus_path()).expect("the corpus must exist");
    let mut corpus = Corpus {
        refusals: Vec::new(),
        mismatches: Vec::new(),
        replayed: 0,
        skipped_qwen4: 0,
        fn_records: 0,
    };
    for (li, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("corpus line {}: {e}", li + 1));
        if li == 0 {
            // The header first: its `format` field is the encoding this reader
            // implements (a session is {name, class, thinking, tools,
            // stream_tools, calls}; a feed is ["f", delta, final, events], a
            // finish is ["x", events], a buf assignment is ["b", value]).
            let fmt = value["header"]["format"]
                .as_str()
                .unwrap_or_else(|| panic!("corpus has no header.format"));
            assert!(
                fmt.contains("\"f\"") && fmt.contains("\"x\"") && fmt.contains("\"b\""),
                "unexpected header format: {fmt}"
            );
            continue;
        }
        let session = value["name"].as_str().unwrap_or("<unnamed>").to_string();
        if value.get("fn").is_some() {
            // Function records are Qwen4's pure functions, not parser sessions.
            corpus.fn_records += 1;
            continue;
        }
        // The reader refuses any class other than the two it knows, and never
        // skips one silently.
        let Some(class) = value["class"].as_str() else {
            corpus.refusals.push(format!("{session}: unknown class (missing)"));
            continue;
        };
        replay_session(&value, class, &session, &mut corpus);
    }
    let Corpus {
        refusals,
        mismatches,
        replayed,
        skipped_qwen4,
        fn_records,
    } = &corpus;
    println!(
        "corpus: {replayed} QwenParser (OutputParser) sessions replayed, {skipped_qwen4} Qwen4Parser \
         sessions skipped, {fn_records} fn records left to the qwen4 tests"
    );
    if !refusals.is_empty() {
        for r in refusals {
            println!("REFUSED: {r}");
        }
        panic!("the corpus reader refused {} records", refusals.len());
    }
    if !mismatches.is_empty() {
        for m in mismatches {
            println!("MISMATCH: {m}");
        }
        panic!("{} mismatches against the recorded Python", mismatches.len());
    }
    assert_eq!(*replayed, 815, "the corpus holds 815 OutputParser sessions");
    assert_eq!(*skipped_qwen4, 169, "the corpus holds 169 Qwen4Parser sessions");
}
