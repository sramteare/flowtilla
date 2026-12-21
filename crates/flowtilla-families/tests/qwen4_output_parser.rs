// Tests for `flowtilla_models::parse::OutputParser` (BASALT
// `serve/frontend.py:1466-1982`).
//
// `parser_corpus` replays the sessions of
// `tests/data/qwen4/parser_corpus.jsonl` - every event kind, text and call
// name/arguments, byte-exact against the recorded Python, the `Qwen4Parser`
// sessions (`serve/models/qwen4.py:88-106`) through the same reader behind
// the `ParserLike` trait; every recorded call is the outermost `feed`/`finish`
// of its session and its events are the ones the Python caller received, the
// `Qwen4Parser` ones through `_event_text` (qwen4.py:102-106) as recorded.
// `fn_records` replays the corpus's `fn`
// records against `effort_level` and `as_text` (qwen4.py:61-75, 129-133).
// The two
// `test_large_*`/`test_stream_tools_*` tests port the large-input tests of
// `BASALT/serve/tests/test_quoted_call_values.py` (the sessions the corpus
// header lists under `dropped_over_8000_chars`): the inputs are built in
// code, the parser's output is asserted as the Python test does, and the
// scaling test asserts a RATIO bound (never absolute milliseconds).
//
// The Python test's event-by-event parity against its `ReferenceOutputParser`
// subclass needs the Python reference and cannot be ported; the corpus (the
// same kind of input fed at cut patterns, byte-exact against the real
// Python) covers that parity for every session but the dropped large ones.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_families::qwen4::dialect::{as_text, effort_level, Qwen4Parser};
use flowtilla_models::effort::EffortInput;
use flowtilla_models::parse::{
    Event, EventKind, OutputParser, ParserState, CALL_END, CALL_START, FUNC_END, FUNC_START, PARAM_END, PARAM_START,
};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::Duration;

/// The part of a parser the session replay drives, so one reader replays
/// both recorded classes (`OutputParser` and `Qwen4Parser`).
trait ParserLike {
    fn feed(&mut self, delta: &str, final_: bool) -> Vec<Event>;
    fn finish(&mut self) -> Vec<Event>;
    fn set_buf(&mut self, value: String);
}

impl ParserLike for OutputParser {
    fn feed(&mut self, delta: &str, final_: bool) -> Vec<Event> {
        OutputParser::feed(self, delta, final_)
    }

    fn finish(&mut self) -> Vec<Event> {
        OutputParser::finish(self)
    }

    fn set_buf(&mut self, value: String) {
        OutputParser::set_buf(self, value);
    }
}

impl ParserLike for Qwen4Parser {
    fn feed(&mut self, delta: &str, final_: bool) -> Vec<Event> {
        Qwen4Parser::feed(self, delta, final_)
    }

    fn finish(&mut self) -> Vec<Event> {
        Qwen4Parser::finish(self)
    }

    fn set_buf(&mut self, value: String) {
        Qwen4Parser::set_buf(self, value);
    }
}

fn corpus_path() -> PathBuf {
    PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../flowtilla-models/tests/data/qwen4/parser_corpus.jsonl"
    ))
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

/// What the corpus reader collected: what it refused (each one fails the
/// test with the session name), the (session, call, got, want) mismatches,
/// and the session counts per class.
struct Corpus {
    refusals: Vec<String>,
    mismatches: Vec<String>,
    replayed: usize,
    replayed_qwen: usize,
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
/// or `[kind, text, name, arguments]` when it has a call. The wants are read
/// raw: every recorded call is the outermost one of its session, so its
/// events already are what the Python caller received.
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

/// Compares the events of one replayed call with the recorded ones,
/// recording a mismatch per differing event.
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

/// One recorded session of the named class: the init arguments are read
/// with the same refusal discipline, the parser of that class is built, then
/// every call is replayed and compared.
fn replay_session(value: &Value, class: &str, session: &str, corpus: &mut Corpus) {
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
    let mut parser: Box<dyn ParserLike> = match class {
        "OutputParser" => {
            corpus.replayed += 1;
            Box::new(OutputParser::new(
                thinking,
                if tools.is_null() { None } else { Some(&tools) },
                stream_tools,
            ))
        }
        "Qwen4Parser" => {
            corpus.replayed_qwen += 1;
            Box::new(Qwen4Parser::new(
                thinking,
                if tools.is_null() { None } else { Some(&tools) },
                stream_tools,
            ))
        }
        other => {
            corpus.refusals.push(format!("{session}: unknown class {other:?}"));
            return;
        }
    };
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
        replayed_qwen: 0,
        fn_records: 0,
    };
    for (li, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("corpus line {}: {e}", li + 1));
        if li == 0 {
            // The header first: its `format` field is the encoding this
            // reader implements (a session is {name, class, thinking,
            // tools, stream_tools, calls}; a feed is ["f", delta, final,
            // events], a finish is ["x", events], a buf assignment is
            // ["b", value]).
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
            // Function records are replayed by the fn_records test.
            corpus.fn_records += 1;
            continue;
        }
        // The reader refuses any class other than the two it knows, and
        // never skips one silently.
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
        replayed_qwen,
        fn_records,
    } = &corpus;
    println!(
        "corpus: {replayed} OutputParser and {replayed_qwen} Qwen4Parser sessions replayed, 0 skipped, \
         {fn_records} fn records left to the fn_records test"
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
    assert_eq!(*replayed_qwen, 169, "the corpus holds 169 Qwen4Parser sessions");
}

/// Python's `buf` setter keeps `sp` a code-point index (`value[self.sp:]`
/// never fails); Rust keeps a byte offset, so a shorter or multi-byte new
/// buffer must not make the next scan panic. The expected events are the
/// recorded Python's for exactly this scenario (`stream_tools=True`, no
/// tools, `feed("<tool_call>\\n<function=w>\\n<parameter=p>\\nabc")`,
/// `set_buf`, `feed("y", false)`, `finish()`): the three streamed pieces,
/// then nothing.
#[test]
fn set_buf_shorter_or_multibyte_buffer_does_not_panic() {
    let expected = vec![
        (EventKind::ToolStart, String::new()),
        (EventKind::ToolArgs, "{".to_string()),
        (EventKind::ToolArgs, "\"p\":".to_string()),
    ];
    for value in ["x", "é"] {
        let mut parser = OutputParser::new(false, None, true);
        let events = parser.feed("<tool_call>\n<function=w>\n<parameter=p>\nabc", false);
        let got: Vec<(EventKind, String)> = events.iter().map(|e| (e.kind, e.text.clone())).collect();
        assert_eq!(got, expected, "the streamed pieces before the buf set ({value:?})");
        parser.set_buf(value.to_string());
        assert!(
            parser.feed("y", false).is_empty(),
            "the held raw value streams nothing ({value:?})"
        );
        assert!(
            parser.finish().is_empty(),
            "an announced unfinished call ends silently ({value:?})"
        );
    }
}

/// Python's `buf` setter keeps `sp` a code-point index, so after
/// `set_buf("é" * 39 + "ab")` the window `value[self.sp:]` with `sp` = 27 is
/// the last 12 é plus the two held bytes. The expected events are the Python
/// reference's (`serve/frontend.py` `OutputParser`, `stream_tools=True`, no
/// tools) for exactly this scenario; a byte-offset `sp` (27) lands inside an
/// é and shifts the emitted argument text.
#[test]
fn set_buf_maps_sp_by_characters() {
    let mut parser = OutputParser::new(false, None, true);
    let events = parser.feed("<tool_call>\n<function=w>\n<parameter=p>\nabc", false);
    let got: Vec<(EventKind, String)> = events.iter().map(|e| (e.kind, e.text.clone())).collect();
    assert_eq!(
        got,
        vec![
            (EventKind::ToolStart, String::new()),
            (EventKind::ToolArgs, "{".to_string()),
            (EventKind::ToolArgs, "\"p\":".to_string()),
        ],
        "the streamed pieces before the buf set"
    );
    parser.set_buf("é".repeat(39) + "ab");
    let param_end = concat!("</param", "eter>");
    let held = concat!("ab", "d");
    let events = parser.feed(&format!("d\n{param_end}\n</function>\n</tool_call>"), false);
    let got: Vec<(EventKind, String)> = events.iter().map(|e| (e.kind, e.text.clone())).collect();
    assert_eq!(
        got,
        vec![
            (EventKind::ToolArgs, format!("\"{}{held}\"", "é".repeat(12))),
            (EventKind::ToolArgs, "}".to_string()),
            (
                EventKind::Content,
                format!(
                    "<tool_call>{}{held}\n{param_end}\n</function>\n</tool_call>",
                    "é".repeat(39)
                )
            ),
        ],
        "sp stays a character index across the buf set"
    );
    assert!(parser.finish().is_empty(), "the call completed, finish streams nothing");
}

/// The `SCHEMA` of the Python test module (write: path, content).
fn schema_write() -> Value {
    json!({"name": "write", "parameters": {"properties": {
        "path": {"type": "string"}, "content": {"type": "string"}}}})
}

/// The `raw_schema` of the Python scaling test (write: path, content, meta,
/// `replace_all`).
fn schema_raw() -> Value {
    json!({"name": "write", "parameters": {"properties": {
        "path": {"type": "string"}, "content": {"type": "string"},
        "meta": {"type": "object"}, "replace_all": {"type": "boolean"}}}})
}

/// Python `json.dumps` of the `meta` dict, separators and all: the input the
/// Python test embeds verbatim in the call text.
fn meta_json(items: usize) -> String {
    let list = (0..items).map(|i| i.to_string()).collect::<Vec<_>>().join(", ");
    format!("{{\"items\": [{list}], \"ok\": true}}")
}

/// Feeds `text` in `size`-sized chunks (the Python steps over `range(0,
/// len(text), size)`: the payloads here are ASCII) and finishes.
fn replay_chunks(text: &str, size: usize, tools: &Value, stream_tools: bool) -> Vec<Event> {
    let mut parser = OutputParser::new(false, Some(tools), stream_tools);
    let mut events = Vec::new();
    for chunk in text.as_bytes().chunks(size) {
        let piece = std::str::from_utf8(chunk).expect("the payloads are ASCII");
        events.extend(parser.feed(piece, false));
    }
    events.extend(parser.finish());
    events
}

/// The Python test
/// `test_quoted_call_values.test_large_multichunk_tool_call_and_external_buf_access`
/// (:162-218), built in code: a 41043-char call fed in 7-byte chunks for
/// both `stream_tools` values, mid-call `parser.buf` reads, an external `buf`
/// mutation in the call state, and an unterminated call on `finish()`.
#[test]
fn test_large_multichunk_tool_call_and_external_buf_access() {
    let schema = json!([{"name": "write", "parameters": {"properties": {
        "content": {"type": "string"}, "meta": {"type": "object"}}}}]);
    let big = "line with some code and text 0123456789\n".repeat(1000);
    let meta = json!({"items": (0..200).collect::<Vec<i64>>(), "ok": true});
    let text = format!(
        "before\n{CALL_START}\n{FUNC_START}write>\n{PARAM_START}content>\n{big}\n{PARAM_END}\n\
         {PARAM_START}meta>\n{}\n{PARAM_END}\n{FUNC_END}\n{CALL_END}after",
        meta_json(200)
    );
    assert_eq!(text.chars().count(), 41_043, "the Python test builds exactly this text");
    let expected = json!({"content": big, "meta": meta});

    for stream in [false, true] {
        let mut parser = OutputParser::new(false, Some(&schema), stream);
        let mut events = Vec::new();
        let mut checked_buf = false;
        for (i, chunk) in text.as_bytes().chunks(7).enumerate() {
            let pos = i * 7;
            events.extend(parser.feed(std::str::from_utf8(chunk).unwrap(), false));
            if !checked_buf && parser.state() == ParserState::Call && pos > 500 {
                // Reading parser.buf mid-call must materialize buffered
                // chunks accurately (the Python's comment).
                assert!(
                    parser.buf().contains("line with some code"),
                    "buf lost the call body (stream {stream})"
                );
                checked_buf = true;
            }
        }
        events.extend(parser.finish());
        assert!(
            checked_buf,
            "the parser never sat in the call state with a visible body (stream {stream})"
        );
        let calls: Vec<&Event> = events.iter().filter(|e| e.kind == EventKind::ToolCall).collect();
        assert_eq!(calls.len(), 1, "one tool_call (stream {stream})");
        let call = calls[0].call.as_ref().unwrap();
        assert_eq!(call.arguments, expected, "the call arguments (stream {stream})");
        let content: String = events
            .iter()
            .filter(|e| e.kind == EventKind::Content)
            .map(|e| e.text.as_str())
            .collect();
        assert_eq!(content, "beforeafter", "the content around the call (stream {stream})");
        if stream {
            let streamed: String = events
                .iter()
                .filter(|e| e.kind == EventKind::ToolArgs)
                .map(|e| e.text.as_str())
                .collect();
            let parsed: Value = serde_json::from_str(&streamed).expect("the streamed pieces must be valid JSON");
            assert_eq!(parsed, expected, "the streamed arguments (stream {stream})");
        }
    }

    // External buf mutation while in call state keeps the close-tag
    // tracking consistent (Python :204-212).
    let write = json!([schema_write()]);
    let mut p = OutputParser::new(false, Some(&write), false);
    p.feed(
        &format!("{CALL_START}\n{FUNC_START}write>\n{PARAM_START}path>\na.txt\n{PARAM_END}\n"),
        false,
    );
    assert_eq!(p.state(), ParserState::Call);
    let extended = format!("{}{FUNC_END}\n{CALL_END}", p.buf());
    p.set_buf(extended);
    let mut events = p.feed("", false);
    events.extend(p.finish());
    let calls: Vec<&Event> = events.iter().filter(|e| e.kind == EventKind::ToolCall).collect();
    assert_eq!(calls.len(), 1, "the mutated buffer still ends the call");
    assert_eq!(calls[0].call.as_ref().unwrap().arguments, json!({"path": "a.txt"}));

    // An unterminated call flushes the buffered parts as content on
    // finish() (Python :214-218).
    let mut p2 = OutputParser::new(false, Some(&write), false);
    p2.feed(&format!("{CALL_START}\n{FUNC_START}write>\n"), false);
    for _ in 0..5 {
        assert!(p2.feed("chunk ", false).is_empty(), "an open call holds every chunk");
    }
    let ev = p2.finish();
    assert_eq!(
        ev.iter().map(|e| (e.kind, e.text.clone())).collect::<Vec<_>>(),
        vec![(
            EventKind::Content,
            format!("{CALL_START}\n{FUNC_START}write>\n{}", "chunk ".repeat(5))
        )]
    );
}

/// The three large payloads of the Python test
/// `test_quoted_call_values.test_stream_tools_event_by_event_parity_and_linear_scaling`
/// (:383-401) at a scale factor: 64 KiB raw JSON, a quoted `</tool_call>` in
/// a string value, and a quoted whole close inside one.
fn scaling_case(label: &str, scale: usize) -> String {
    match label {
        "raw_json" => {
            let item = format!("\"{}\"", "x".repeat(16));
            let items = vec![item; 3000 * scale].join(", ");
            let big_json = format!("{{\"items\": [{items}]}}");
            format!(
                "{CALL_START}\n{FUNC_START}write>\n{PARAM_START}meta>\n{big_json}\n{PARAM_END}\n\
                 {FUNC_END}\n{CALL_END}"
            )
        }
        "quoted_call_end" => {
            let big_str = "abcd".repeat(16000 * scale);
            format!(
                "{CALL_START}\n{FUNC_START}write>\n{PARAM_START}content>\nquoted {CALL_END}\n{big_str}\n\
                 {PARAM_END}\n{FUNC_END}\n{CALL_END}"
            )
        }
        _ => {
            let big_str = "abcd".repeat(16000 * scale);
            format!(
                "{CALL_START}\n{FUNC_START}write>\n{PARAM_START}content>\n{PARAM_END}\n{FUNC_END}\n{CALL_END}\n\
                 {big_str}\n{PARAM_END}\n{FUNC_END}\n{CALL_END}"
            )
        }
    }
}

/// The Python perf loop (:390-401): feed 4 characters at a time, expect
/// exactly one call and the streamed pieces to parse to its arguments.
fn run_scaling_case(payload: &str) -> Vec<Event> {
    let tools = json!([schema_raw()]);
    replay_chunks(payload, 4, &tools, true)
}

fn assert_case_output(label: &str, events: &[Event]) {
    let calls: Vec<&Event> = events.iter().filter(|e| e.kind == EventKind::ToolCall).collect();
    assert_eq!(calls.len(), 1, "{label}: exactly one tool_call");
    let streamed: String = events
        .iter()
        .filter(|e| e.kind == EventKind::ToolArgs)
        .map(|e| e.text.as_str())
        .collect();
    let parsed: Value = serde_json::from_str(&streamed).unwrap_or_else(|e| panic!("{label}: streamed args broke: {e}"));
    assert_eq!(
        parsed,
        calls[0].call.as_ref().unwrap().arguments,
        "{label}: streamed args differ from the call"
    );
}

/// The calling thread's on-CPU nanoseconds: the first field of
/// `/proc/thread-self/schedstat` (the kernel's `se.sum_exec_runtime` of this
/// thread). `None` ONLY when that file does not exist - a non-Linux system,
/// or a kernel without `CONFIG_SCHED_INFO` - which makes the scaling test
/// skip its timing part; wall time is never a stand-in. A file that exists
/// but cannot be read or parsed breaks a settled expectation and panics.
fn thread_cpu_nanos() -> Option<u128> {
    let raw = match std::fs::read_to_string("/proc/thread-self/schedstat") {
        Ok(raw) => raw,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => panic!("/proc/thread-self/schedstat exists but cannot be read: {e}"),
    };
    let first = raw
        .split_whitespace()
        .next()
        .unwrap_or_else(|| panic!("/proc/thread-self/schedstat holds no field at all: {raw:?}"));
    Some(first.parse::<u128>().unwrap_or_else(|e| {
        panic!("/proc/thread-self/schedstat's first field {first:?} is not an on-CPU nanosecond count: {e}")
    }))
}

/// One scaling run timed by the thread's own CPU time; the caller has
/// checked that `/proc/thread-self/schedstat` exists.
fn run_scaling_case_cpu(payload: &str) -> Duration {
    let before = thread_cpu_nanos().expect("schedstat existence checked before timing");
    run_scaling_case(payload);
    let after = thread_cpu_nanos().expect("schedstat still there inside one timed run");
    Duration::from_nanos_u128(after.saturating_sub(before))
}

/// The Python test's O(N) claim: 4x the input under about 8x the work (a
/// linear parser is ~4x; the quadratic rescan this guards against is ~16x,
/// so the bound 8 separates them), at 1x the payloads; ratios only, never
/// absolute milliseconds. What is measured is the test thread's OWN CPU
/// time (the on-CPU nanoseconds of `/proc/thread-self/schedstat` before and
/// after each run), never wall time: wall time charges the parser for every
/// microsecond this thread spent preempted behind other load on the lane,
/// which is not the parser's doing and is what made the ratio flaky. Per
/// size the MINIMUM of 7 rounds whose runs alternate 1x, 4x, 1x, 4x, ...
/// is the statistic: preemption and disturbance can only add CPU time, so
/// the minimum is the least-disturbed run. When
/// `/proc/thread-self/schedstat` does not exist the timing part is SKIPPED
/// (correctness is still asserted, one line says why) - never replaced by
/// wall time.
#[test]
fn test_stream_tools_event_by_event_parity_and_linear_scaling() {
    let timed = thread_cpu_nanos().is_some();
    for label in ["raw_json", "quoted_call_end", "quoted_whole_close"] {
        let one = scaling_case(label, 1);
        let four = scaling_case(label, 4);
        assert!(
            four.len() > 3 * one.len(),
            "4x must hold the same kind of input, 4x over"
        );

        // Correctness first (this doubles as the cache warm-up).
        assert_case_output(label, &run_scaling_case(&one));
        assert_case_output(label, &run_scaling_case(&four));

        if !timed {
            println!(
                "{label}: SKIPPING the timing part: /proc/thread-self/schedstat does not \
                 exist (not Linux, or a kernel without CONFIG_SCHED_INFO), and wall time \
                 is never a stand-in for the parser's own CPU time"
            );
            continue;
        }

        let mut one_time = Duration::MAX;
        let mut four_time = Duration::MAX;
        for _ in 0..7 {
            one_time = one_time.min(run_scaling_case_cpu(&one));
            four_time = four_time.min(run_scaling_case_cpu(&four));
        }
        let ratio = four_time.as_secs_f64() / one_time.as_secs_f64().max(f64::MIN_POSITIVE);
        println!("{label}: min thread-cpu 1x {one_time:?}, 4x {four_time:?}, ratio {ratio:.2} (bound: under 8)");
        assert!(
            four_time < one_time.mul_f64(8.0),
            "{label}: 4x the input took {ratio:.2}x the thread CPU time (bound: under 8)"
        );
    }
}

/// One `fn` record of the corpus: `effort_level` takes an `input` that is a
/// string or an int and records its `output`, or the `error` spelled as the
/// generator spells an exception (`"%s: %s" % (type name, str)`, so the
/// message carries the `ValueError: ` prefix); `_as_text` takes a JSON value
/// and records its output value. An unknown `fn` is refused, never skipped.
#[test]
fn fn_records() {
    let text = std::fs::read_to_string(corpus_path()).expect("the corpus must exist");
    let mut refusals: Vec<String> = Vec::new();
    let mut mismatches: Vec<String> = Vec::new();
    let mut effort_records = 0;
    let mut as_text_records = 0;
    for (li, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("corpus line {}: {e}", li + 1));
        let Some(fname) = value.get("fn").and_then(Value::as_str) else {
            continue;
        };
        let name = value["name"].as_str().unwrap_or("<unnamed>").to_string();
        match fname {
            "effort_level" => {
                effort_records += 1;
                let input = if let Some(n) = value["input"].as_i64() {
                    EffortInput::Int(n)
                } else if let Some(s) = value["input"].as_str() {
                    EffortInput::Str(s.to_string())
                } else {
                    refusals.push(format!("{name}: effort_level input is neither an int nor a string"));
                    continue;
                };
                match effort_level(&input) {
                    Ok(got) => match value.get("output").and_then(Value::as_str) {
                        Some(want) => {
                            if got != want {
                                mismatches.push(format!("{name}: effort_level: got {got:?}, want {want:?}"));
                            }
                        }
                        None => refusals.push(format!("{name}: effort_level: no output string recorded")),
                    },
                    Err(got) => match value.get("error").and_then(Value::as_str) {
                        Some(want) => {
                            let spelled = format!("ValueError: {got}");
                            if spelled != want {
                                mismatches.push(format!("{name}: effort_level: got {spelled:?}, want {want:?}"));
                            }
                        }
                        None => refusals.push(format!("{name}: effort_level: no error string recorded")),
                    },
                }
            }
            "_as_text" => {
                as_text_records += 1;
                let got = as_text(&value["input"]);
                if got != value["output"] {
                    mismatches.push(format!("{name}: _as_text: got {got}, want {}", value["output"]));
                }
            }
            other => refusals.push(format!("{name}: unknown fn {other:?}")),
        }
    }
    println!("fn records: {effort_records} effort_level and {as_text_records} _as_text records replayed");
    if !refusals.is_empty() {
        for r in &refusals {
            println!("REFUSED: {r}");
        }
        panic!("the fn reader refused {} records", refusals.len());
    }
    if !mismatches.is_empty() {
        for m in &mismatches {
            println!("MISMATCH: {m}");
        }
        panic!("{} fn mismatches against the recorded Python", mismatches.len());
    }
    assert_eq!(effort_records, 9, "the corpus holds 9 effort_level records");
    assert_eq!(as_text_records, 10, "the corpus holds 10 _as_text records");
}

/// The read-only code-tracker getters of `OutputParser` (the Shaper's hook):
/// these values come from the real Python `OutputParser`/`Qwen4Parser`, the
/// `ends_in_a_quote(parser)` reading of `parser.line` and `parser.dquotes`
/// (`BASALT/serve/frontend.py:1444`): each feed is `final=false` and the
/// asserts follow it - the lone open quote ends the answer inside itself,
/// the closing quote does not, and the newline finishes the line and counts
/// its two quotes.
#[test]
fn code_track_getters_on_output_parser() {
    let mut parser = OutputParser::new(false, None, false);
    parser.feed("say \"", false);
    assert_eq!(parser.code_line(), "say \"");
    assert_eq!(parser.code_dquotes(), 0);
    assert!(parser.ends_in_a_quote(), "the lone quote is an open quote");
    parser.feed("hi\"", false);
    assert_eq!(parser.code_line(), "say \"hi\"");
    assert_eq!(parser.code_dquotes(), 0);
    assert!(!parser.ends_in_a_quote(), "the closing quote opens nothing");
    parser.feed("\nnext ", false);
    assert_eq!(parser.code_line(), "next ");
    assert_eq!(parser.code_dquotes(), 2);
    assert!(!parser.ends_in_a_quote(), "the line ends on a space");
}

/// The same, through the `Qwen4Parser` pass-throughs: these values come from
/// the real Python `OutputParser`/`Qwen4Parser` at
/// `BASALT/serve/frontend.py:1444`, each feed `final=false` with the asserts
/// after it.
#[test]
fn code_track_getters_on_qwen4_parser() {
    let mut parser = Qwen4Parser::new(false, None, false);
    parser.feed("say \"", false);
    assert_eq!(parser.code_line(), "say \"");
    assert_eq!(parser.code_dquotes(), 0);
    assert!(parser.ends_in_a_quote(), "the lone quote is an open quote");
    parser.feed("hi\"", false);
    assert_eq!(parser.code_line(), "say \"hi\"");
    assert_eq!(parser.code_dquotes(), 0);
    assert!(!parser.ends_in_a_quote(), "the closing quote opens nothing");
    parser.feed("\nnext ", false);
    assert_eq!(parser.code_line(), "next ");
    assert_eq!(parser.code_dquotes(), 2);
    assert!(!parser.ends_in_a_quote(), "the line ends on a space");
}
