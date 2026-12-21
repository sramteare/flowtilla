// Tests for `flowtilla_engine::shaping::close` (BASALT `serve/service.py`
// S2161-2222, the close plan of the run loop).
//
// `close_corpus_replay` replays the cases of
// `tests/data/shaping_la7/close_corpus.jsonl`, recorded from the real Python
// (see that directory's README): every case runs the copied S2161-2222 block
// with the REAL `serve.util.text.ByteTokenizer` and the REAL dialect
// objects; the replay runs `plan_close` over the same inputs with the models
// `ByteTokenizer` and the `DialectTexts` of the corpus header, and every
// outcome must be exact. The reader refuses unknown shapes: unknown case
// kinds, ends, dialects and outcomes, missing fields, fields a branch does
// not read, and extra ids on a case that writes nothing.
// `close_constructors_match_header` pins the two Rust constructors against
// the header's dialect record.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::shaping::{plan_close, CloseOutcome, DialectTexts, PassEnd, ShapeEncode};
use flowtilla_models::byte_tok::ByteTokenizer;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

#[path = "support/dialects.rs"]
mod dialects;

fn corpus_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join("shaping_la7")
        .join("close_corpus.jsonl")
}

/// The corpus text as its header map and its case lines.
type Cases = Vec<(usize, Map<String, Value>)>;

fn corpus() -> (Map<String, Value>, Cases) {
    let text = fs::read_to_string(corpus_path()).expect("the corpus file must exist");
    let mut lines = text.lines().enumerate();
    let header_line = lines.next().expect("line 1 is the header").1;
    let Value::Object(mut root) = serde_json::from_str(header_line).expect("the header is JSON") else {
        panic!("the header line must be a JSON object");
    };
    let Some(Value::Object(header)) = root.remove("header") else {
        panic!("the header line must hold a \"header\" object");
    };
    let cases = lines
        .map(|(idx, line)| {
            let line_no = idx + 1;
            let v: Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("line {line_no}: {e}"));
            (line_no, as_obj(&v, line_no, "a case").clone())
        })
        .collect();
    (header, cases)
}

fn as_obj<'a>(v: &'a Value, line: usize, what: &str) -> &'a Map<String, Value> {
    let Value::Object(map) = v else {
        panic!("{what} at line {line} must be a JSON object");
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

fn as_bool(v: &Value, line: usize, what: &str) -> bool {
    let Value::Bool(b) = v else {
        panic!("line {line}: {what} must be a boolean");
    };
    *b
}

fn as_i64(v: &Value, line: usize, what: &str) -> i64 {
    let Value::Number(n) = v else {
        panic!("line {line}: {what} must be an integer");
    };
    n.as_i64()
        .unwrap_or_else(|| panic!("line {line}: {what} is out of i64 range"))
}

fn as_usize(v: &Value, line: usize, what: &str) -> usize {
    let Value::Number(n) = v else {
        panic!("line {line}: {what} must be an integer");
    };
    let x = n.as_u64().unwrap_or(u64::MAX);
    usize::try_from(x).unwrap_or_else(|_| panic!("line {line}: {what} {x} is out of range"))
}

fn as_ids(v: &Value, line: usize, what: &str) -> Vec<u32> {
    let Value::Array(items) = v else {
        panic!("line {line}: {what} must be a list of token ids");
    };
    items
        .iter()
        .map(|i| {
            let Value::Number(n) = i else {
                panic!("line {line}: a token id must be a number");
            };
            let x = n.as_u64().unwrap_or(u64::MAX);
            u32::try_from(x).unwrap_or_else(|_| panic!("line {line}: token id {x} is out of range"))
        })
        .collect()
}

/// The header's `dialects` record: every dialect name to the texts `close.rs`
/// reads (the Python classes `serve.models.{qwen, qwen4, inkling2}` held
/// them; the header is the one source, so no dialect table lives in Rust).
fn header_dialects(header: &Map<String, Value>) -> HashMap<String, DialectTexts> {
    let rec = as_obj(field(header, "dialects", 1, "the header"), 1, "the dialects record");
    let mut out = HashMap::new();
    for (name, v) in rec {
        let d = as_obj(v, 1, &format!("the {name} dialect record"));
        let texts = DialectTexts {
            reasoning_close: as_str(field(d, "reasoning_close", 1, name), 1, &format!("{name} close")).to_string(),
            reasoning_wrap_up: as_str(field(d, "reasoning_wrap_up", 1, name), 1, &format!("{name} wrap-up"))
                .to_string(),
            answer_lead: as_str(field(d, "answer_lead", 1, name), 1, &format!("{name} answer lead")).to_string(),
            call_newlines: as_usize(field(d, "call_newlines", 1, name), 1, &format!("{name} call newlines")),
            thinks_in_blocks: as_bool(
                field(d, "thinks_in_blocks", 1, name),
                1,
                &format!("{name} block thinking"),
            ),
            call_closes_message: false,
        };
        assert!(
            out.insert(name.clone(), texts).is_none(),
            "line 1: dialect {name} recorded twice"
        );
    }
    out
}

/// The keys a case of each end may hold, and the write-outcome keys on top.
fn case_end(map: &Map<String, Value>, line: usize) -> &'static str {
    match as_str(field(map, "end", line, "a case"), line, "the end") {
        "ended_thinking" => "ended_thinking",
        "wrap" => "wrap",
        "resumed" => "resumed",
        "quoted" => "quoted",
        "call_open" => "call_open",
        other => panic!("line {line}: unknown end {other:?}"),
    }
}

/// The `PassEnd` of a case, refusing fields its branch does not read.
fn pass_end(map: &Map<String, Value>, line: usize, end: &str) -> PassEnd {
    let unexpected = |key: &str| -> ! { panic!("line {line}: the {end} case must not hold \"{key}\"") };
    match end {
        "ended_thinking" | "resumed" => {}
        "wrap" => {
            for k in ["marker", "tail", "parser_in_content"] {
                if map.contains_key(k) {
                    unexpected(k);
                }
            }
        }
        "quoted" => {
            for k in ["looped", "asked", "tail", "parser_in_content"] {
                if map.contains_key(k) {
                    unexpected(k);
                }
            }
        }
        "call_open" => {
            for k in ["looped", "asked", "marker"] {
                if map.contains_key(k) {
                    unexpected(k);
                }
            }
        }
        other => panic!("line {line}: unknown end {other:?}"),
    }
    match end {
        "ended_thinking" => PassEnd::EndedThinking,
        "wrap" => PassEnd::Wrap {
            looped: as_bool(field(map, "looped", line, "a wrap case"), line, "looped"),
            asked: as_bool(field(map, "asked", line, "a wrap case"), line, "asked"),
        },
        "resumed" => PassEnd::Resumed,
        "quoted" => PassEnd::Quoted {
            marker: as_str(field(map, "marker", line, "a quoted case"), line, "the marker").to_string(),
        },
        _ => PassEnd::CallOpen {
            tail: as_str(field(map, "tail", line, "a call_open case"), line, "the tail").to_string(),
            parser_in_content: as_bool(
                field(map, "parser_in_content", line, "a call_open case"),
                line,
                "parser_in_content",
            ),
        },
    }
}

#[derive(Default)]
struct Counts {
    cases: usize,
    write: usize,
    stop: usize,
    length: usize,
    per_dialect: HashMap<String, usize>,
}

#[test]
fn close_corpus_replay() {
    let (header, cases) = corpus();
    assert_eq!(
        as_usize(field(&header, "cases", 1, "the header"), 1, "the case count"),
        cases.len(),
        "the header count is the number of case lines"
    );
    assert_eq!(
        as_str(field(&header, "tokenizer", 1, "the header"), 1, "the tokenizer"),
        "serve.util.text.ByteTokenizer",
        "the corpus was recorded with the byte tokenizer"
    );
    let dialects = header_dialects(&header);
    let tok = ByteTokenizer::new();
    let mut counts = Counts::default();
    for (line_no, map) in &cases {
        let line = *line_no;
        counts.cases += 1;
        assert_eq!(
            as_str(field(map, "kind", line, "a case"), line, "the kind"),
            "close",
            "line {line}: unknown case kind"
        );
        let dialect_name = as_str(field(map, "dialect", line, "a case"), line, "the dialect").to_string();
        *counts.per_dialect.entry(dialect_name.clone()).or_default() += 1;
        let Some(dialect) = dialects.get(&dialect_name) else {
            panic!("line {line}: unknown dialect {dialect_name:?} (not in the header)");
        };
        let end_kind = case_end(map, line);
        let end = pass_end(map, line, end_kind);
        let force = match field(map, "force", line, "a case") {
            Value::Null => None,
            Value::String(s) => Some(s.as_str()),
            Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_) => {
                panic!("line {line}: the force must be null or a string")
            }
        };
        let max_new = as_i64(field(map, "max_new", line, "a case"), line, "max_new");
        let n = as_i64(field(map, "n", line, "a case"), line, "n");
        let wrap_up_fits = as_bool(field(map, "wrap_up_fits", line, "a case"), line, "wrap_up_fits");
        for k in ["looped", "asked"] {
            assert!(
                end_kind == "wrap" || !map.contains_key(k),
                "line {line}: the {end_kind} case must not hold \"{k}\""
            );
        }
        let got = plan_close(&end, dialect, force, &tok, max_new, n, wrap_up_fits);
        let want = match as_str(field(map, "outcome", line, "a case"), line, "the outcome") {
            "write" => {
                counts.write += 1;
                CloseOutcome::Write {
                    extra: as_ids(field(map, "extra", line, "a write case"), line, "the extra ids"),
                    close_n: as_usize(field(map, "close_n", line, "a write case"), line, "close_n"),
                    closed_early: as_bool(field(map, "closed_early", line, "a write case"), line, "closed_early"),
                }
            }
            "stop" => {
                counts.stop += 1;
                for k in ["extra", "close_n", "closed_early"] {
                    assert!(!map.contains_key(k), "line {line}: the stop case must not hold \"{k}\"");
                }
                CloseOutcome::Stop
            }
            "length" => {
                counts.length += 1;
                for k in ["extra", "close_n", "closed_early"] {
                    assert!(
                        !map.contains_key(k),
                        "line {line}: the length case must not hold \"{k}\""
                    );
                }
                CloseOutcome::Length
            }
            other => panic!("line {line}: unknown outcome {other:?}"),
        };
        assert_eq!(got, want, "line {line}: case {map:?}");
    }
    let mut names: Vec<&String> = counts.per_dialect.keys().collect();
    names.sort();
    let per = names
        .iter()
        .map(|n| format!("{n} {}", counts.per_dialect[*n]))
        .collect::<Vec<_>>()
        .join(", ");
    println!(
        "close corpus: {} cases ({} write, {} stop, {} length; {per})",
        counts.cases, counts.write, counts.stop, counts.length
    );
}

/// The Rust `DialectTexts` constructors hold what the real Python dialect
/// classes recorded in the corpus header (`qwen.py` L13-14, `qwen4.py`
/// L113-114 over the base class; the block-structured inkling2 has no Rust
/// constructor and is read from the header alone).
#[test]
fn close_constructors_match_header() {
    let (header, _) = corpus();
    let dialects = header_dialects(&header);
    for (name, built) in [("qwen", dialects::qwen_texts()), ("qwen4", dialects::qwen4_texts())] {
        let Some(recorded) = dialects.get(name) else {
            panic!("the header must record {name}");
        };
        assert_eq!(built, *recorded, "the Rust {name} texts are the header's");
    }
}

#[test]
fn call_closes_message_closes_a_reply_message_before_the_opening() {
    let tok = ByteTokenizer::new();
    let dialect = DialectTexts {
        reasoning_close: "<|eom|><|start|>assistant".to_string(),
        reasoning_wrap_up: String::new(),
        answer_lead: String::new(),
        call_newlines: 0,
        thinks_in_blocks: false,
        call_closes_message: true,
    };
    let force = " to=get_weather<|message|>";
    let encode = |text: &str| <ByteTokenizer as ShapeEncode>::encode(&tok, text, true);
    let close_ids = encode(&dialect.reasoning_close);
    let force_ids = encode(force);
    let write = |dialect: &DialectTexts, parser_in_content: bool| match plan_close(
        &PassEnd::CallOpen {
            tail: String::new(),
            parser_in_content,
        },
        dialect,
        Some(force),
        &tok,
        128,
        0,
        false,
    ) {
        CloseOutcome::Write { extra, close_n, .. } => (extra, close_n),
        other @ (CloseOutcome::Stop | CloseOutcome::Length) => panic!("the call open must write: {other:?}"),
    };

    let (extra, close_n) = write(&dialect, true);
    let want_close_n = close_ids.len();
    let mut want = close_ids;
    want.extend(force_ids.clone());
    assert_eq!(extra, want);
    assert_eq!(close_n, want_close_n);

    assert_eq!(write(&dialect, false), (force_ids.clone(), 0));
    let mut without_flag = dialect.clone();
    without_flag.call_closes_message = false;
    assert_eq!(write(&without_flag, true), (force_ids, 0));
}
