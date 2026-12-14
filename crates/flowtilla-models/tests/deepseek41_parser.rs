// Tests for `flowtilla_models::deepseek41_dialect::DeepseekParser` (basalt @
// 0db0a4faa `serve/models/deepseek41.py` 62-233).
//
// `parser_corpus` replays the sessions of
// `tests/data/deepseek41/parser_corpus.jsonl` - every event kind, text and
// call name/arguments byte-exact against the recorded Python, and the state
// after every recorded call - through the same reader discipline as
// `tests/qwen4_output_parser.rs`: a session is
// {"name", "class", "thinking", "tools", "stream_tools", "calls"}; a call is
// ["f", delta, false, events] (a feed; the final flag is always false,
// `DeepseekParser.feed` takes none), ["x", events] (a finish) or ["b", value]
// (a buffer assignment - the corpus holds none and the Rust surface has no
// setter, so a "b" is refused); an ["s", {"state": ...}] record follows every
// recorded call and holds `parser.state` after it; an event is [kind, text]
// or [kind, text, name, arguments] when it has a call. The call id is left
// out of the corpus (it is a random uuid in Python), so it is not compared.
//
// The three focused tests below pin the properties the plants of
// `tests/data/deepseek41/plants_r4.sh` break, each one built from a corpus
// session's own input (`synthetic.stream_tools_false`,
// `synthetic.unterminated_value_string` and
// `synthetic.malformed_param_tag`), fed whole instead of in cuts.

use flowtilla_models::deepseek41_dialect::DeepseekParser;
use flowtilla_models::parse::{Event, EventKind, ParserState, ToolCall};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn corpus_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join("deepseek41")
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

fn state_name(state: ParserState) -> &'static str {
    match state {
        ParserState::Reasoning => "reasoning",
        ParserState::Content => "content",
        ParserState::Call => "call",
    }
}

fn state_of(s: &str) -> Option<ParserState> {
    match s {
        "reasoning" => Some(ParserState::Reasoning),
        "content" => Some(ParserState::Content),
        "call" => Some(ParserState::Call),
        _ => None,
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
/// the session count, and the session count per module (the name prefix
/// before the first dot).
struct Corpus {
    refusals: Vec<String>,
    mismatches: Vec<String>,
    replayed: usize,
    per_module: BTreeMap<String, usize>,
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

/// One recorded call: a feed `["f", delta, false, events]` or a finish
/// `["x", events]`, compared event by event. A `["b", value]` is refused (the
/// corpus holds none). `false` means the reader refused the call: the
/// session is over.
fn replay_call(parser: &mut DeepseekParser, call: &Value, session: &str, ci: usize, corpus: &mut Corpus) -> bool {
    let Some(arr) = call.as_array() else {
        corpus.refusals.push(format!("{session}: call {ci}: not an array"));
        return false;
    };
    let (feed, want_events): (Option<&Value>, &Value) = match arr.first().and_then(Value::as_str) {
        Some("f") if arr.len() == 4 => (Some(&arr[1]), &arr[3]),
        Some("x") if arr.len() == 2 => (None, &arr[1]),
        Some("b") => {
            corpus.refusals.push(format!(
                "{session}: call {ci}: a buf assignment is refused (no \"b\" record is recorded \
                 and the parser has no buf setter)"
            ));
            return false;
        }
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
        Some(delta) => {
            let Some(delta) = delta.as_str() else {
                corpus
                    .refusals
                    .push(format!("{session}: call {ci}: feed delta is not a string"));
                return false;
            };
            // The header records the final flag as always false: `DeepseekParser.feed` takes none.
            if arr[2].as_bool() != Some(false) {
                corpus
                    .refusals
                    .push(format!("{session}: call {ci}: the final flag is not false"));
                return false;
            }
            parser.feed(delta)
        }
        None => parser.finish(),
    };
    compare_events(&got, &wants, session, &format!("call {ci}"), corpus);
    true
}

/// One recorded session: the init arguments are read with the same refusal
/// discipline, the parser is built, then every call is replayed and compared,
/// each one followed by its `["s", {"state": ...}]` record.
fn replay_session(value: &Value, session: &str, corpus: &mut Corpus) {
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
    let tools_ref = if tools.is_null() { None } else { Some(&tools) };
    let mut parser = DeepseekParser::new(thinking, tools_ref, stream_tools);
    let module = session.split('.').next().unwrap_or(session).to_string();
    *corpus.per_module.entry(module).or_insert(0) += 1;
    let mut ci = 0;
    while ci < calls.len() {
        if calls[ci].as_array().and_then(|arr| arr.first()).and_then(Value::as_str) == Some("s") {
            corpus
                .refusals
                .push(format!("{session}: call {ci}: a state record with no call before it"));
            return;
        }
        if !replay_call(&mut parser, &calls[ci], session, ci, corpus) {
            return;
        }
        ci += 1;
        // Every recorded call is followed by its state record holding
        // parser.state after it.
        let Some(state_rec) = calls.get(ci) else {
            corpus
                .refusals
                .push(format!("{session}: call {} has no state record", ci - 1));
            return;
        };
        let Some(arr) = state_rec.as_array() else {
            corpus
                .refusals
                .push(format!("{session}: call {}: the state record is not an array", ci - 1));
            return;
        };
        if arr.first().and_then(Value::as_str) != Some("s") {
            corpus
                .refusals
                .push(format!("{session}: call {}: expected a state record after it", ci - 1));
            return;
        }
        let Some(recorded) = arr
            .get(1)
            .and_then(Value::as_object)
            .and_then(|o| o.get("state"))
            .and_then(Value::as_str)
        else {
            corpus.refusals.push(format!(
                "{session}: call {}: the state record has no state string",
                ci - 1
            ));
            return;
        };
        let Some(want) = state_of(recorded) else {
            corpus
                .refusals
                .push(format!("{session}: call {}: unknown state {recorded:?}", ci - 1));
            return;
        };
        let got = parser.state();
        if got != want {
            corpus.mismatches.push(format!(
                "{session}: call {}: state after it: got {}, want {}",
                ci - 1,
                state_name(got),
                state_name(want)
            ));
        }
        ci += 1;
    }
}

/// The corpus of the real Python's own sessions and the synthetic ones:
/// every session replayed one call at a time, every event and every recorded
/// state compared, no session skipped.
#[test]
fn parser_corpus() {
    let text = std::fs::read_to_string(corpus_path()).unwrap_or_else(|e| panic!("the corpus must exist: {e}"));
    let mut corpus = Corpus {
        refusals: Vec::new(),
        mismatches: Vec::new(),
        replayed: 0,
        per_module: BTreeMap::new(),
    };
    for (li, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("corpus line {}: {e}", li + 1));
        if li == 0 {
            // The header first: its `format` field is the encoding this
            // reader implements (a session is {name, class, thinking, tools,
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
        // The reader refuses any class other than the one it knows, and
        // never skips one silently.
        let Some(class) = value["class"].as_str() else {
            corpus.refusals.push(format!("{session}: unknown class (missing)"));
            continue;
        };
        if class != "DeepseekParser" {
            corpus.refusals.push(format!("{session}: unknown class {class:?}"));
            continue;
        }
        corpus.replayed += 1;
        replay_session(&value, &session, &mut corpus);
    }
    let Corpus {
        refusals,
        mismatches,
        replayed,
        per_module,
    } = &corpus;
    let modules: Vec<String> = per_module.iter().map(|(m, n)| format!("{m}: {n}")).collect();
    println!(
        "corpus: {replayed} DeepseekParser sessions replayed, 0 skipped, per module [{}]",
        modules.join(", ")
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
    assert_eq!(*replayed, 142, "the corpus holds 142 DeepseekParser sessions");
    assert_eq!(
        per_module.get("test_deepseek41_dialect"),
        Some(&74),
        "the corpus holds 74 reference-test sessions"
    );
    assert_eq!(
        per_module.get("synthetic"),
        Some(&68),
        "the corpus holds 68 synthetic sessions"
    );
}

/// The input of the corpus's `synthetic.stream_tools_false` case, fed whole:
/// with `stream_tools=False` the parser emits nothing but the finished call;
/// with it on, the same text streams the JSON pieces in order.
#[test]
fn stream_tools_false_streams_only_the_call() {
    let text = concat!(
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n",
        "<｜DSML｜ parameter name=\"s\" string=\"true\">ab</｜DSML｜ parameter>\n",
        "<｜DSML｜ parameter name=\"n\" string=\"false\">1</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    );
    let call = ToolCall {
        name: "f".to_string(),
        arguments: json!({"s": "ab", "n": 1}),
        id: String::new(),
    };
    let mut parser = DeepseekParser::new(false, None, false);
    let events = parser.feed(text);
    assert_eq!(
        events,
        vec![Event {
            kind: EventKind::ToolCall,
            text: String::new(),
            call: Some(call),
        }],
        "stream_tools=False emits only the finished call"
    );
    assert_eq!(parser.state(), ParserState::Content);
    assert!(parser.finish().is_empty(), "the call ended inside the text");

    let mut streaming = DeepseekParser::new(false, None, true);
    let events = streaming.feed(text);
    let pieces: Vec<(EventKind, String)> = events.iter().map(|e| (e.kind, e.text.clone())).collect();
    assert_eq!(
        pieces,
        vec![
            (EventKind::ToolStart, String::new()),
            (EventKind::ToolArgs, "{".to_string()),
            (EventKind::ToolArgs, "\"s\":".to_string()),
            (EventKind::ToolArgs, "\"".to_string()),
            (EventKind::ToolArgs, "ab\"".to_string()),
            (EventKind::ToolArgs, ",\"n\":".to_string()),
            (EventKind::ToolArgs, "1".to_string()),
            (EventKind::ToolArgs, "}".to_string()),
            (EventKind::ToolCall, String::new()),
        ],
        "stream_tools=True streams the JSON pieces in order"
    );
    assert!(streaming.finish().is_empty(), "the streamed call ended inside the text");
}

/// The input of the corpus's `synthetic.unterminated_value_string` case, fed
/// whole and then finished: a call cut off inside its string value closes the
/// streamed JSON (`"}`) without a `tool_call`, and the state stays `call`.
#[test]
fn unfinished_call_finishes_without_tool_call() {
    let text = concat!(
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n",
        "<｜DSML｜ parameter name=\"s\" string=\"true\">abc"
    );
    let mut parser = DeepseekParser::new(false, None, true);
    let events = parser.feed(text);
    let pieces: Vec<(EventKind, String)> = events.iter().map(|e| (e.kind, e.text.clone())).collect();
    assert_eq!(
        pieces,
        vec![
            (EventKind::ToolStart, String::new()),
            (EventKind::ToolArgs, "{".to_string()),
            (EventKind::ToolArgs, "\"s\":".to_string()),
            (EventKind::ToolArgs, "\"".to_string()),
            (EventKind::ToolArgs, "abc".to_string()),
        ],
        "the feed streams the call head and the value text"
    );
    assert_eq!(parser.state(), ParserState::Call);
    let events = parser.finish();
    let pieces: Vec<(EventKind, String)> = events.iter().map(|e| (e.kind, e.text.clone())).collect();
    assert_eq!(
        pieces,
        vec![
            (EventKind::ToolArgs, "\"".to_string()),
            (EventKind::ToolArgs, "}".to_string()),
        ],
        "the finish closes the value and the JSON, with no tool_call"
    );
    assert!(
        !events.iter().any(|e| e.kind == EventKind::ToolCall),
        "a cut-off call is never announced"
    );
    assert_eq!(parser.state(), ParserState::Call, "finish does not move the state");
}

/// The input of the corpus's `synthetic.malformed_param_tag` case, fed whole:
/// a parameter tag without its `string` attribute is not a parameter - the
/// streamed JSON closes with `}` (no `tool_call`) and the rest of the text is
/// content.
#[test]
fn malformed_invoke_closes_the_json_without_tool_call() {
    let text = concat!(
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n",
        "<｜DSML｜ parameter name=\"x\">1Hello after."
    );
    let mut parser = DeepseekParser::new(false, None, true);
    let events = parser.feed(text);
    let pieces: Vec<(EventKind, String, Option<String>)> = events
        .iter()
        .map(|e| (e.kind, e.text.clone(), e.call.as_ref().map(|c| c.name.clone())))
        .collect();
    assert_eq!(
        pieces,
        vec![
            (EventKind::ToolStart, String::new(), Some("f".to_string())),
            (EventKind::ToolArgs, "{".to_string(), Some("f".to_string())),
            (EventKind::ToolArgs, "}".to_string(), Some("f".to_string())),
            (
                EventKind::Content,
                "\n<｜DSML｜ parameter name=\"x\">1Hello after.".to_string(),
                None,
            ),
        ],
        "the malformed tag closes the JSON and the text becomes content"
    );
    assert_eq!(parser.state(), ParserState::Content);
    assert!(parser.finish().is_empty(), "the malformed text left nothing held");
}

/// A call cut off inside a non-string parameter's value: the `finish` closes
/// the streamed JSON with the held value as Python's `json.dumps(pvalue)`
/// escapes it - `ensure_ascii=True`, so `é` becomes `\u00e9` - and announces no
/// `tool_call`. The corpus's `unfinished_call_finishes_without_tool_call` is a
/// string parameter with ASCII text, so it never reaches this escaping.
#[test]
fn unfinished_nonstring_value_finishes_escaped() {
    let text = concat!(
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n",
        "<｜DSML｜ parameter name=\"s\" string=\"false\">{\"k\":\"é\"}"
    );
    let mut parser = DeepseekParser::new(false, None, true);
    let events = parser.feed(text);
    let pieces: Vec<(EventKind, String)> = events.iter().map(|e| (e.kind, e.text.clone())).collect();
    assert_eq!(
        pieces,
        vec![
            (EventKind::ToolStart, String::new()),
            (EventKind::ToolArgs, "{".to_string()),
            (EventKind::ToolArgs, "\"s\":".to_string()),
        ],
        "the feed streams the head and the key, holding the non-string value"
    );
    assert_eq!(parser.state(), ParserState::Call);
    let events = parser.finish();
    let pieces: Vec<(EventKind, String)> = events.iter().map(|e| (e.kind, e.text.clone())).collect();
    assert_eq!(
        pieces,
        vec![
            (EventKind::ToolArgs, r#""{\"k\":\"\u00e9\"}""#.to_string()),
            (EventKind::ToolArgs, "}".to_string()),
        ],
        "the finish emits the held value as Python's ensure_ascii json.dumps"
    );
    assert!(
        !events.iter().any(|e| e.kind == EventKind::ToolCall),
        "a cut-off call is never announced"
    );
}

/// Python's `lstrip` consumes a U+001C separator before the invoke head, so a
/// call block whose opener is followed by the separator still parses into a
/// call; Rust's `trim_start` would leave the separator and treat the block as
/// content.
#[test]
fn invoke_head_after_u001c_separator_is_scanned() {
    let text = concat!(
        "<｜DSML｜ calls>\u{1c}<｜DSML｜ invoke name=\"f\">\n",
        "<｜DSML｜ parameter name=\"s\" string=\"true\">v</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    );
    let call = ToolCall {
        name: "f".to_string(),
        arguments: json!({"s": "v"}),
        id: String::new(),
    };
    let mut parser = DeepseekParser::new(false, None, false);
    let events = parser.feed(text);
    assert_eq!(
        events,
        vec![Event {
            kind: EventKind::ToolCall,
            text: String::new(),
            call: Some(call),
        }],
        "Python's lstrip consumes U+001C before the invoke head"
    );
    assert_eq!(parser.state(), ParserState::Content);
}
