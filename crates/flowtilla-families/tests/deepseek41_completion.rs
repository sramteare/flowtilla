//! Parity tests for `flowtilla_families::deepseek41::completion` (the V4.1
//! completion parser) against the BASALT Python reference.
//!
//! Golden: `tests/data/deepseek41/encoding_corpus.jsonl`, whose cases whose
//! `fn` is `parse_tool_calls` (5) or `parse_message_from_completion_text`
//! (6) are fed to the Rust functions with the case's `args` (the indices are
//! Python code-point offsets) and compared to `result` as a `serde_json`
//! value, or, for an error case, to the exact `error.message` carried by
//! `EncodeError`.

use flowtilla_families::deepseek41::completion::{parse_message_from_completion_text, parse_tool_calls};
use serde_json::{json, Value};
use std::fs;

fn data_path(rel: &str) -> String {
    format!(
        "{}/{}",
        concat!(env!("CARGO_MANIFEST_DIR"), "/../flowtilla-models/tests/data/deepseek41"),
        rel
    )
}

/// Every case line of `encoding_corpus.jsonl`; the `{"header": ...}` line and
/// blanks are skipped.
fn read_cases() -> Vec<Value> {
    let path = data_path("encoding_corpus.jsonl");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut cases = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("{path}: {e}"));
        if value.get("header").is_none() {
            cases.push(value);
        }
    }
    cases
}

/// The cases whose `fn` is `fn_name`, in file order.
fn cases_for(fn_name: &str) -> Vec<Value> {
    read_cases()
        .into_iter()
        .filter(|case| case.get("fn").and_then(Value::as_str) == Some(fn_name))
        .collect()
}

fn string_field<'a>(value: &'a Value, key: &str, what: &str) -> &'a str {
    value
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("{what}: missing string field '{key}'"))
}

/// The case's non-negative integer argument as a `usize` (Python's `int`).
fn index_field(value: &Value, key: &str, what: &str) -> usize {
    let raw = value
        .get(key)
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("{what}: field '{key}' is not a non-negative integer"));
    usize::try_from(raw).unwrap_or_else(|e| panic!("{what}: {e}"))
}

/// The case's `error.message`, when the case records one.
fn error_message(case: &Value) -> Option<&str> {
    case.get("error")
        .and_then(|error| error.get("message"))
        .and_then(Value::as_str)
}

#[test]
fn parse_tool_calls_matches_the_corpus() {
    let cases = cases_for("parse_tool_calls");
    println!("parse_tool_calls: {} corpus cases", cases.len());
    assert!(!cases.is_empty(), "the corpus has no parse_tool_calls cases");
    assert_eq!(cases.len(), 5, "the corpus has 5 parse_tool_calls cases");

    let mut fails: Vec<String> = Vec::new();
    let mut checked = 0usize;
    for case in &cases {
        let id = string_field(case, "id", "case");
        let args = case.get("args").unwrap_or_else(|| panic!("{id}: missing args"));
        let index = index_field(args, "index", id);
        let text = string_field(args, "text", id);
        let want = case.get("result");
        match parse_tool_calls(index, text) {
            Ok((new_index, stop_token, tool_calls)) => {
                let got = json!([new_index, stop_token, tool_calls]);
                match (want, error_message(case)) {
                    (Some(want), None) => {
                        if &got != want {
                            fails.push(format!("{id}: got {got}, expected {want}"));
                        }
                        checked += 1;
                    }
                    (None, Some(want)) => {
                        fails.push(format!("{id}: returned {got}, expected the error {want:?}"));
                    }
                    _ => fails.push(format!("{id}: malformed corpus case")),
                }
            }
            Err(error) => match error_message(case) {
                Some(want) if want == error.0 => checked += 1,
                Some(want) => {
                    fails.push(format!(
                        "{id}: error message differs: got {:?}, expected {want:?}",
                        error.0
                    ));
                }
                None => fails.push(format!("{id}: unexpected refusal: {}", error.0)),
            },
        }
    }
    for fail in &fails {
        println!("MISMATCH: {fail}");
    }
    assert!(fails.is_empty(), "{} mismatches", fails.len());
    assert_eq!(checked, cases.len(), "every corpus case was compared");
}

#[test]
fn parse_message_from_completion_text_matches_the_corpus() {
    let cases = cases_for("parse_message_from_completion_text");
    println!("parse_message_from_completion_text: {} corpus cases", cases.len());
    assert!(
        !cases.is_empty(),
        "the corpus has no parse_message_from_completion_text cases"
    );
    assert_eq!(
        cases.len(),
        6,
        "the corpus has 6 parse_message_from_completion_text cases"
    );

    let mut fails: Vec<String> = Vec::new();
    let mut checked = 0usize;
    for case in &cases {
        let id = string_field(case, "id", "case");
        let args = case.get("args").unwrap_or_else(|| panic!("{id}: missing args"));
        let text = string_field(args, "text", id);
        let thinking_mode = string_field(args, "thinking_mode", id);
        let want = case.get("result");
        match parse_message_from_completion_text(text, thinking_mode) {
            Ok(got) => match (want, error_message(case)) {
                (Some(want), None) => {
                    if &got != want {
                        fails.push(format!("{id}: got {got}, expected {want}"));
                    }
                    checked += 1;
                }
                (None, Some(want)) => {
                    fails.push(format!("{id}: returned {got}, expected the error {want:?}"));
                }
                _ => fails.push(format!("{id}: malformed corpus case")),
            },
            Err(error) => match error_message(case) {
                Some(want) if want == error.0 => checked += 1,
                Some(want) => {
                    fails.push(format!(
                        "{id}: error message differs: got {:?}, expected {want:?}",
                        error.0
                    ));
                }
                None => fails.push(format!("{id}: unexpected refusal: {}", error.0)),
            },
        }
    }
    for fail in &fails {
        println!("MISMATCH: {fail}");
    }
    assert!(fails.is_empty(), "{} mismatches", fails.len());
    assert_eq!(checked, cases.len(), "every corpus case was compared");
}
