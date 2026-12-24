#[path = "support/inkling2_corpus.rs"]
mod inkling2_corpus;

use flowtilla_families::inkling2::parser::Inkling2Parser;
use flowtilla_models::parse::{Event, EventKind};
use inkling2_corpus::{merged, parser_corpus, record, row_deltas, starts};
use serde_json::{json, Value};

fn replay(row: &Value, section: &[Value]) -> (Vec<Vec<Event>>, Vec<Event>) {
    let stream_tools = row["stream_tools"]
        .as_bool()
        .unwrap_or_else(|| panic!("stream_tools is not a boolean: {row}"));
    let mut parser = Inkling2Parser::new(true, row.get("tools"), stream_tools);
    let mut calls = Vec::new();
    let mut events = Vec::new();
    for delta in row_deltas(section, row) {
        let returned = parser.feed(&delta);
        events.extend(returned.iter().cloned());
        calls.push(returned);
    }
    let returned = parser.finish();
    events.extend(returned.iter().cloned());
    calls.push(returned);
    (calls, events)
}

fn recorded_calls(calls: &[Vec<Event>]) -> Value {
    Value::Array(
        calls
            .iter()
            .map(|events| Value::Array(events.iter().map(record).collect()))
            .collect(),
    )
}

fn mismatch(row: &Value, expected: &Value, got: &Value) -> String {
    format!(
        "name={} width={} stream_tools={} expected={expected} got={got}",
        row["name"], row["width"], row["stream_tools"]
    )
}

fn check_per_delta(row: &Value, calls: &[Vec<Event>], failures: &mut Vec<String>) {
    let expected = row["per_delta"].clone();
    let got = recorded_calls(calls);
    if got != expected {
        failures.push(mismatch(row, &expected, &got));
    }
}

fn check_merged(row: &Value, events: &[Event], failures: &mut Vec<String>) {
    let expected = json!({"merged": row["merged"], "starts": row["starts"]});
    let got = json!({"merged": merged(events), "starts": starts(events)});
    if got != expected {
        failures.push(mismatch(row, &expected, &got));
    }
}

#[test]
fn parser_per_delta_matches_python() {
    let corpus = parser_corpus();
    let rows = corpus["parser"]
        .as_array()
        .unwrap_or_else(|| panic!("parser section is an array"));
    let rows_with_per_delta: Vec<&Value> = rows
        .iter()
        .filter(|row| row.get("per_delta").and_then(Value::as_array).is_some())
        .collect();
    assert_ne!(rows_with_per_delta.as_slice(), [] as [&Value; 0]);
    let mut compared = 0;
    let mut failures = Vec::new();
    for row in rows_with_per_delta.iter().copied() {
        let (calls, _) = replay(row, rows);
        check_per_delta(row, &calls, &mut failures);
        compared += 1;
    }
    assert_eq!(compared, rows_with_per_delta.len());
    assert!(compared > 0);
    assert!(
        failures.is_empty(),
        "{} per-delta mismatch(es):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn parser_merged_matches_python() {
    let corpus = parser_corpus();
    let rows = corpus["parser"]
        .as_array()
        .unwrap_or_else(|| panic!("parser section is an array"));
    assert_ne!(rows.as_slice(), [] as [Value; 0]);
    let mut compared = 0;
    let mut failures = Vec::new();
    for row in rows {
        let (_, events) = replay(row, rows);
        check_merged(row, &events, &mut failures);
        compared += 1;
    }
    assert_eq!(compared, rows.len());
    assert!(compared > 0);
    assert!(
        failures.is_empty(),
        "{} merged mismatch(es):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn parser_stall_rows_match_python() {
    let corpus = parser_corpus();
    let rows = corpus["stall"]["parser"]
        .as_array()
        .unwrap_or_else(|| panic!("stall parser section is an array"));
    assert_ne!(rows.as_slice(), [] as [Value; 0]);
    let mut compared = 0;
    let mut failures = Vec::new();
    for row in rows {
        let (calls, events) = replay(row, rows);
        check_per_delta(row, &calls, &mut failures);
        check_merged(row, &events, &mut failures);
        compared += 1;
    }
    assert_eq!(compared, rows.len());
    assert!(compared > 0);
    assert!(
        failures.is_empty(),
        "{} stall mismatch(es):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn xml_and_native_calls_get_distinct_ids() {
    let tools = json!([{"name":"f"},{"name":"g"}]);
    let mut parser = Inkling2Parser::new(true, Some(&tools), false);
    let feed = r#"<|message_model|><|content_text|><invoke name="f"><parameter name="a">1</parameter></invoke><|end_message|><|message_model|>g<|content_invoke_tool_json|>{"name":"g","args":{}}<|end_message|>"#;
    let mut events = parser.feed(feed);
    events.extend(parser.finish());
    let calls: Vec<_> = events
        .into_iter()
        .filter(|event| event.kind == EventKind::ToolCall)
        .filter_map(|event| event.call)
        .collect();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].name, "f");
    assert_eq!(calls[1].name, "g");
    assert_ne!(calls[0].id, calls[1].id);
}
