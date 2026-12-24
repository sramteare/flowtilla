#[path = "support/inkling2_corpus.rs"]
mod inkling2_corpus;

use flowtilla_families::inkling2::blocks::Blocks;
use flowtilla_families::inkling2::dialect::{END, HEADER, TOOL_ERROR, TOOL_JSON, TOOL_TEXT};
use flowtilla_models::parse::{Event, EventKind};
use inkling2_corpus::{merged, parser_corpus, record, row_deltas, starts};
use serde_json::{json, Value};

fn replay(row: &Value, section: &[Value]) -> (Vec<Vec<Event>>, Vec<Event>) {
    let stream_tools = row["stream_tools"]
        .as_bool()
        .unwrap_or_else(|| panic!("stream_tools is not a boolean: {row}"));
    let mut parser = Blocks::new(true, row.get("tools"), stream_tools);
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

fn synthetic_branch_failures() -> Vec<String> {
    let mut failures = Vec::new();
    let tools = json!([{"name": "header"}]);
    let mut parser = Blocks::new(true, Some(&tools), true);
    let delta = format!("{HEADER}header{TOOL_JSON}{{\"name\":\"json\",\"args\":{{}}}}{END}");
    let mut events = parser.feed(&delta);
    events.extend(parser.finish());
    let names: Vec<&str> = events
        .iter()
        .filter(|event| matches!(event.kind, EventKind::ToolStart | EventKind::ToolArgs))
        .map(|event| event.call.as_ref().map_or("", |call| call.name.as_str()))
        .collect();
    if names.as_slice() != ["json", "json"] {
        let got = Value::Array(events.iter().map(record).collect());
        failures.push(format!(
            "synthetic rename expected names [\"json\", \"json\"] got {got}"
        ));
    }
    let mut parser = Blocks::new(true, Some(&tools), true);
    let mut events = parser.feed(&format!("{HEADER}{TOOL_ERROR}oops{END}"));
    events.extend(parser.finish());
    let expected = json!([{"kind": "content", "text": "oops", "call": null}]);
    let got = Value::Array(events.iter().map(record).collect());
    if got != expected {
        failures.push(format!("synthetic TOOL_ERROR expected {expected} got {got}"));
    }
    let mut parser = Blocks::new(true, Some(&tools), true);
    let mut events = parser.feed(&format!("{HEADER}{TOOL_TEXT}text{END}"));
    events.extend(parser.finish());
    let expected = json!([{"kind": "content", "text": "text", "call": null}]);
    let got = Value::Array(events.iter().map(record).collect());
    if got != expected {
        failures.push(format!("synthetic TOOL_TEXT expected {expected} got {got}"));
    }
    failures
}

#[test]
fn blocks_per_delta_matches_python() {
    let corpus = parser_corpus();
    let rows = corpus["blocks"]
        .as_array()
        .unwrap_or_else(|| panic!("blocks section is an array"));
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
    failures.extend(synthetic_branch_failures());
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
fn blocks_merged_matches_python() {
    let corpus = parser_corpus();
    let rows = corpus["blocks"]
        .as_array()
        .unwrap_or_else(|| panic!("blocks section is an array"));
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
fn blocks_stall_rows_match_python() {
    let corpus = parser_corpus();
    let rows = corpus["stall"]["blocks"]
        .as_array()
        .unwrap_or_else(|| panic!("stall blocks section is an array"));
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
