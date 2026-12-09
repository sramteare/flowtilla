// PR #2 finding PF-1: `py_float` (parse.rs) must print Python's
// `float.__repr__` in the exponential branch (no doubled dot). Driven end to
// end through `OutputParser` with `stream_tools = true`: the concatenated
// `tool_args` deltas are `json.dumps` of the decoded arguments, so every
// float parameter goes through `py_float`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_models::parse::{
    EventKind, OutputParser, CALL_END, CALL_START, FUNC_END, FUNC_START, PARAM_END, PARAM_START,
};
use serde_json::{json, Value};

fn tool_f() -> Value {
    json!({"name": "f", "parameters": {"properties": {"x": {"type": "number"}}}})
}

/// Feeds one complete Qwen XML call for `x = {value}`, finishes, and returns
/// the concatenated `tool_args` text of the streamed call.
fn streamed_args(value: &str) -> String {
    let tools = json!([tool_f()]);
    let mut parser = OutputParser::new(false, Some(&tools), true);
    let text = format!("{CALL_START}\n{FUNC_START}f>\n{PARAM_START}x>\n{value}\n{PARAM_END}\n{FUNC_END}\n{CALL_END}");
    let mut events = parser.feed(&text, false);
    events.extend(parser.finish());
    let calls = events.iter().filter(|e| e.kind == EventKind::ToolCall).count();
    assert_eq!(calls, 1, "case {value}: the feed must complete exactly one call");
    events
        .iter()
        .filter(|e| e.kind == EventKind::ToolArgs)
        .map(|e| e.text.as_str())
        .collect()
}

// Python 3 `repr(float(v))` of each input, checked with python3.
#[test]
fn case_0_00001() {
    let args = streamed_args("0.00001");
    assert_eq!(args, r#"{"x":1e-05}"#, "case 0.00001: Python prints '1e-05'");
}

#[test]
fn case_2_5e_minus_7() {
    let args = streamed_args("2.5e-7");
    assert_eq!(args, r#"{"x":2.5e-07}"#, "case 2.5e-7: Python prints '2.5e-07'");
}

#[test]
fn case_1e16() {
    let args = streamed_args("1e16");
    assert_eq!(args, r#"{"x":1e+16}"#, "case 1e16: Python prints '1e+16'");
}

#[test]
fn case_minus_3_5e_minus_10() {
    let args = streamed_args("-3.5e-10");
    assert_eq!(args, r#"{"x":-3.5e-10}"#, "case -3.5e-10: Python prints '-3.5e-10'");
}

#[test]
fn case_1_5e16() {
    let args = streamed_args("1.5e16");
    assert_eq!(args, r#"{"x":1.5e+16}"#, "case 1.5e16: Python prints '1.5e+16'");
}

#[test]
fn case_0_5_plain() {
    let args = streamed_args("0.5");
    assert_eq!(args, r#"{"x":0.5}"#, "case 0.5: Python prints '0.5'");
}
