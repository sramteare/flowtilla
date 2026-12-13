//! Parity tests for the R1d helpers of `flowtilla_models::deepseek41_encoding`:
//! `render_reasoning_effort`, `render_tools`, `encode_arguments_to_dsml` and
//! `find_last_user_index`.
//!
//! Goldens: `tests/data/deepseek41/encoding_corpus.jsonl`, the `helpers`
//! cases of those four functions, generated from the real Python
//! (basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py`) by
//! `gen_deepseek41_encoding_corpus.py`. Every case line is
//! `{"id", "fn", "args", "result"}` or `{"id", "fn", "args", "error"}`; an
//! error case compares the exact `error.message` against
//! [`flowtilla_models::deepseek41_encoding::EncodeError`].
//!
//! ORDER. The generator stores every entry with `sort_keys=True`
//! (gen_deepseek41_encoding_corpus.py:1005), which sorts dict keys
//! alphabetically and loses the insertion order Python saw. For
//! `render_tools` that order is part of the answer: `to_json` is
//! `json.dumps` (insertion order) and the golden's schema line shows the
//! fixture's order (gen_deepseek41_encoding_corpus.py:85-95: `name`,
//! `description`, `parameters` with `type`, `properties`, `required`). The
//! two `render_tools` cases therefore restore the fixture's order with
//! [`restore_tool_order`] before the call; the golden itself is untouched.
//! The other three functions read their args by key or over arrays (which
//! keep their order under `sort_keys`), so their stored args reproduce the
//! Python input as-is.

use flowtilla_models::deepseek41_encoding::{
    encode_arguments_to_dsml, find_last_user_index, render_reasoning_effort, render_tools,
};
use serde_json::Value;
use std::fs;

const CORPUS_REL: &str = "encoding_corpus.jsonl";

const EFFORT_FN: &str = "render_reasoning_effort";
const TOOLS_FN: &str = "render_tools";
const ARGS_FN: &str = "encode_arguments_to_dsml";
const LAST_USER_FN: &str = "find_last_user_index";

fn data_path(rel: &str) -> String {
    format!("{}/tests/data/deepseek41/{}", env!("CARGO_MANIFEST_DIR"), rel)
}

/// Every case line of `encoding_corpus.jsonl`; the `{"header": ...}` line and
/// blanks are skipped.
fn read_cases() -> Vec<Value> {
    let path = data_path(CORPUS_REL);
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

/// The number of corpus lines whose `"fn"` field is `fn_name`, counted by a
/// raw scan of the file text (independent of the parsed dispatch, so a
/// dispatch that drops cases cannot hide behind it).
fn corpus_line_count(fn_name: &str) -> usize {
    let path = data_path(CORPUS_REL);
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let needle = format!("\"fn\": \"{fn_name}\"");
    text.lines().filter(|line| line.contains(&needle)).count()
}

fn id_of(case: &Value) -> &str {
    case["id"]
        .as_str()
        .unwrap_or_else(|| panic!("case without an id: {case}"))
}

fn args_of<'a>(case: &'a Value, key: &str) -> &'a Value {
    &case["args"][key]
}

fn result_str(case: &Value) -> &str {
    case["result"]
        .as_str()
        .unwrap_or_else(|| panic!("{}: result is not a string", id_of(case)))
}

/// The argument fields of a `render_reasoning_effort` case, mapped onto the
/// Rust signature: `index` an int, `thinking_mode` a str, and `effort` a
/// JSON value where null is Python `None`.
fn effort_call_args(case: &Value) -> (i64, String, Option<Value>) {
    let args = &case["args"];
    let index = args["index"]
        .as_i64()
        .unwrap_or_else(|| panic!("{}: index is not an int", id_of(case)));
    let thinking_mode = args["thinking_mode"]
        .as_str()
        .unwrap_or_else(|| panic!("{}: thinking_mode is not a string", id_of(case)))
        .to_string();
    let effort = args.get("effort").filter(|v| !v.is_null()).cloned();
    (index, thinking_mode, effort)
}

/// Compare one case's outcome (a `Result<String, EncodeError>` against the
/// golden's `result` string or `error.message`) and record mismatches.
fn check_string_case(
    case: &Value,
    got: &Result<String, flowtilla_models::deepseek41_encoding::EncodeError>,
    fails: &mut Vec<String>,
) {
    let id = id_of(case);
    if let Some(error) = case.get("error") {
        let want = error["message"]
            .as_str()
            .unwrap_or_else(|| panic!("{id}: error case without a message"));
        match got {
            Ok(text) => fails.push(format!("{id}: expected error {want:?}, got Ok({text:?})")),
            Err(e) => {
                if &e.0 != want {
                    fails.push(format!("{id}: message {:?}, want {want:?}", e.0));
                }
            }
        }
    } else {
        match got {
            Ok(text) => {
                if text != result_str(case) {
                    fails.push(format!(
                        "{id}: string mismatch\n  got:  {text:?}\n  want: {:?}",
                        result_str(case)
                    ));
                }
            }
            Err(e) => fails.push(format!("{id}: unexpected error {:?}", e.0)),
        }
    }
}

/// Reorder a tool dict's keys into the generator fixture's insertion order
/// (gen_deepseek41_encoding_corpus.py:85-95): `name`, `description`,
/// `parameters` (with `type`, `properties`, `required` inside), then any
/// further key in its stored order. See the module doc for why.
fn restore_tool_order(tool: &Value) -> Value {
    fn ordered(map: &serde_json::Map<String, Value>, first: &[&str]) -> Value {
        let mut out = serde_json::Map::new();
        for key in first {
            if let Some(v) = map.get(*key) {
                out.insert((*key).to_string(), v.clone());
            }
        }
        for (k, v) in map {
            if !out.contains_key(k) {
                out.insert(k.clone(), v.clone());
            }
        }
        Value::Object(out)
    }
    let map = tool
        .as_object()
        .unwrap_or_else(|| panic!("{}: tool is not an object", tool));
    let mut restored = ordered(map, &["name", "description", "parameters"]);
    if let Some(params) = restored.get_mut("parameters") {
        let pm = params
            .as_object()
            .cloned()
            .unwrap_or_else(|| panic!("parameters is not an object"));
        *params = ordered(&pm, &["type", "properties", "required"]);
    }
    restored
}

#[test]
fn render_reasoning_effort_matches_the_golden() {
    let cases = read_cases();
    let mut checked = 0usize;
    let mut fails = Vec::new();
    for case in &cases {
        if case["fn"].as_str() != Some(EFFORT_FN) {
            continue;
        }
        checked += 1;
        let (index, thinking_mode, effort) = effort_call_args(case);
        let got = render_reasoning_effort(index, &thinking_mode, effort.as_ref());
        check_string_case(case, &got, &mut fails);
    }
    println!("{EFFORT_FN}: {checked} cases");
    assert!(checked > 0, "no {EFFORT_FN} cases dispatched");
    assert_eq!(
        checked,
        corpus_line_count(EFFORT_FN),
        "{EFFORT_FN} dispatch dropped cases"
    );
    assert!(fails.is_empty(), "{} mismatch(es):\n{}", fails.len(), fails.join("\n"));
}

#[test]
fn render_tools_matches_the_golden() {
    let cases = read_cases();
    let mut checked = 0usize;
    let mut fails = Vec::new();
    for case in &cases {
        if case["fn"].as_str() != Some(TOOLS_FN) {
            continue;
        }
        checked += 1;
        let tools = args_of(case, "tools")
            .as_array()
            .unwrap_or_else(|| panic!("{}: tools is not an array", id_of(case)));
        let restored: Vec<Value> = tools.iter().map(restore_tool_order).collect();
        let got = render_tools(&restored);
        check_string_case(case, &Ok(got), &mut fails);
    }
    println!("{TOOLS_FN}: {checked} cases");
    assert!(checked > 0, "no {TOOLS_FN} cases dispatched");
    assert_eq!(
        checked,
        corpus_line_count(TOOLS_FN),
        "{TOOLS_FN} dispatch dropped cases"
    );
    assert!(fails.is_empty(), "{} mismatch(es):\n{}", fails.len(), fails.join("\n"));
}

#[test]
fn encode_arguments_to_dsml_matches_the_golden() {
    let cases = read_cases();
    let mut checked = 0usize;
    let mut fails = Vec::new();
    for case in &cases {
        if case["fn"].as_str() != Some(ARGS_FN) {
            continue;
        }
        checked += 1;
        let tool_call = args_of(case, "tool_call");
        let got = encode_arguments_to_dsml(tool_call);
        check_string_case(case, &got, &mut fails);
    }
    println!("{ARGS_FN}: {checked} cases");
    assert!(checked > 0, "no {ARGS_FN} cases dispatched");
    assert_eq!(checked, corpus_line_count(ARGS_FN), "{ARGS_FN} dispatch dropped cases");
    assert!(fails.is_empty(), "{} mismatch(es):\n{}", fails.len(), fails.join("\n"));
}

#[test]
fn find_last_user_index_matches_the_golden() {
    let cases = read_cases();
    let mut checked = 0usize;
    let mut fails = Vec::new();
    for case in &cases {
        if case["fn"].as_str() != Some(LAST_USER_FN) {
            continue;
        }
        checked += 1;
        let id = id_of(case);
        let messages = args_of(case, "messages")
            .as_array()
            .unwrap_or_else(|| panic!("{id}: messages is not an array"));
        let got = find_last_user_index(messages);
        let want = &case["result"];
        if Value::from(got) != *want {
            fails.push(format!("{id}: got {got}, want {want}"));
        }
    }
    println!("{LAST_USER_FN}: {checked} cases");
    assert!(checked > 0, "no {LAST_USER_FN} cases dispatched");
    assert_eq!(
        checked,
        corpus_line_count(LAST_USER_FN),
        "{LAST_USER_FN} dispatch dropped cases"
    );
    assert!(fails.is_empty(), "{} mismatch(es):\n{}", fails.len(), fails.join("\n"));
}
