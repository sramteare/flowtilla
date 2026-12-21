#![allow(clippy::unwrap_used, clippy::expect_used)]
//! The ERNIE 5.5 Flash goldens: the corpus of `tools/ernie55_fixtures.py`
//! over the Python reference (basalt @ v0.10.0,
//! `serve/models/ernie55.py::Ernie55Template` and
//! `serve/models/ernie55.py::Ernie55Parser`) replayed through the port -
//! the `Ernie55Template` render cases and the `Ernie55Parser` cases.
//!
//! The corpus records what Python's `Ernie55Template.render` and
//! `Ernie55Parser` do with each case (the `cuts` of the Python tests' `parse`
//! helper for the parser); the replay below feeds the same pieces and
//! compares the same figures.

use flowtilla_families::ernie55::dialect::{Ernie55Parser, Ernie55Template, TemplateArgs, TemplateError};
use flowtilla_models::parse::py_json_dumps_text_value;
use flowtilla_models::parse::EventKind;
use serde_json::{json, Value};

/// The corpus, relative to this crate's directory (the tests run with the
/// package root as the working directory).
const CORPUS: &str = "tests/data/ernie55/goldens.json";

/// Parser cases whose finished call carries a value `serde_json::Value`
/// cannot hold: a non-finite float (`$py_float`) or an int outside
/// i64/u64 (`$py_int`). The shared `ToolCall.arguments` type is out of
/// scope, so those calls keep the fallback; the streamed text and every
/// other part of the case are still checked exactly.
const SHARED_ARGUMENTS_DEVIATIONS: &[&str] = &[
    "decode_integer_count_NaN",
    "decode_integer_count_NaN_step1",
    "decode_integer_count_NaN_step2",
    "decode_integer_count_NaN_step3",
    "decode_integer_count_NaN_step7",
    "decode_integer_count_Infinity",
    "decode_integer_count_Infinity_step1",
    "decode_integer_count_Infinity_step2",
    "decode_integer_count_Infinity_step3",
    "decode_integer_count_Infinity_step7",
    "decode_integer_count_-Infinity",
    "decode_integer_count_-Infinity_step1",
    "decode_integer_count_-Infinity_step2",
    "decode_integer_count_-Infinity_step3",
    "decode_integer_count_-Infinity_step7",
    "decode_number_ratio_NaN",
    "decode_number_ratio_NaN_step1",
    "decode_number_ratio_NaN_step2",
    "decode_number_ratio_NaN_step3",
    "decode_number_ratio_NaN_step7",
    "decode_number_ratio_Infinity",
    "decode_number_ratio_Infinity_step1",
    "decode_number_ratio_Infinity_step2",
    "decode_number_ratio_Infinity_step3",
    "decode_number_ratio_Infinity_step7",
    "decode_number_ratio_-Infinity",
    "decode_number_ratio_-Infinity_step1",
    "decode_number_ratio_-Infinity_step2",
    "decode_number_ratio_-Infinity_step3",
    "decode_number_ratio_-Infinity_step7",
    "decode_boolean_flag_NaN",
    "decode_boolean_flag_NaN_step1",
    "decode_boolean_flag_NaN_step2",
    "decode_boolean_flag_NaN_step3",
    "decode_boolean_flag_NaN_step7",
    "decode_boolean_flag_Infinity",
    "decode_boolean_flag_Infinity_step1",
    "decode_boolean_flag_Infinity_step2",
    "decode_boolean_flag_Infinity_step3",
    "decode_boolean_flag_Infinity_step7",
    "decode_boolean_flag_-Infinity",
    "decode_boolean_flag_-Infinity_step1",
    "decode_boolean_flag_-Infinity_step2",
    "decode_boolean_flag_-Infinity_step3",
    "decode_boolean_flag_-Infinity_step7",
    "decode_untyped_unknown_NaN",
    "decode_untyped_unknown_NaN_step1",
    "decode_untyped_unknown_NaN_step2",
    "decode_untyped_unknown_NaN_step3",
    "decode_untyped_unknown_NaN_step7",
    "decode_untyped_unknown_Infinity",
    "decode_untyped_unknown_Infinity_step1",
    "decode_untyped_unknown_Infinity_step2",
    "decode_untyped_unknown_Infinity_step3",
    "decode_untyped_unknown_Infinity_step7",
    "decode_untyped_unknown_-Infinity",
    "decode_untyped_unknown_-Infinity_step1",
    "decode_untyped_unknown_-Infinity_step2",
    "decode_untyped_unknown_-Infinity_step3",
    "decode_untyped_unknown_-Infinity_step7",
    "decode_pyjson_untyped_unknown_list_nan",
    "decode_pyjson_untyped_unknown_list_nan_step1",
    "decode_pyjson_untyped_unknown_list_nan_step2",
    "decode_pyjson_untyped_unknown_list_nan_step3",
    "decode_pyjson_untyped_unknown_list_nan_step7",
    "decode_pyjson_untyped_unknown_object_infinity",
    "decode_pyjson_untyped_unknown_object_infinity_step1",
    "decode_pyjson_untyped_unknown_object_infinity_step2",
    "decode_pyjson_untyped_unknown_object_infinity_step3",
    "decode_pyjson_untyped_unknown_object_infinity_step7",
    "decode_pyjson_untyped_unknown_overflow",
    "decode_pyjson_untyped_unknown_overflow_step1",
    "decode_pyjson_untyped_unknown_overflow_step2",
    "decode_pyjson_untyped_unknown_overflow_step3",
    "decode_pyjson_untyped_unknown_overflow_step7",
    "decode_pyjson_untyped_unknown_big_int",
    "decode_pyjson_untyped_unknown_big_int_step1",
    "decode_pyjson_untyped_unknown_big_int_step2",
    "decode_pyjson_untyped_unknown_big_int_step3",
    "decode_pyjson_untyped_unknown_big_int_step7",
    "decode_pyjson_integer_count_list_nan",
    "decode_pyjson_integer_count_list_nan_step1",
    "decode_pyjson_integer_count_list_nan_step2",
    "decode_pyjson_integer_count_list_nan_step3",
    "decode_pyjson_integer_count_list_nan_step7",
    "decode_pyjson_integer_count_object_infinity",
    "decode_pyjson_integer_count_object_infinity_step1",
    "decode_pyjson_integer_count_object_infinity_step2",
    "decode_pyjson_integer_count_object_infinity_step3",
    "decode_pyjson_integer_count_object_infinity_step7",
    "decode_pyjson_integer_count_overflow",
    "decode_pyjson_integer_count_overflow_step1",
    "decode_pyjson_integer_count_overflow_step2",
    "decode_pyjson_integer_count_overflow_step3",
    "decode_pyjson_integer_count_overflow_step7",
    "decode_pyjson_integer_count_big_int",
    "decode_pyjson_integer_count_big_int_step1",
    "decode_pyjson_integer_count_big_int_step2",
    "decode_pyjson_integer_count_big_int_step3",
    "decode_pyjson_integer_count_big_int_step7",
];

/// ERNIE-specific parser cases whose decoded parameter is a string
/// holding a lone surrogate: Python's `json.loads` keeps the lone
/// surrogate, but a Rust `String` cannot hold it, so the port keeps
/// the raw-text fallback (see `check_call`).
const SURROGATE_ARGUMENTS_DEVIATIONS: &[&str] = &[
    "decode_pyjson_untyped_unknown_lone_surrogate",
    "decode_pyjson_untyped_unknown_lone_surrogate_step1",
    "decode_pyjson_untyped_unknown_lone_surrogate_step2",
    "decode_pyjson_untyped_unknown_lone_surrogate_step3",
    "decode_pyjson_untyped_unknown_lone_surrogate_step7",
];

/// Render cases whose Python result a Rust `String` cannot hold: a lone
/// surrogate in the rendered text. The port answers a request error
/// naming the surrogate instead.
const RENDER_DEVIATIONS: &[&str] = &["render_args_lone_surrogate"];

/// The corpus as its `renders` and `parsers` arrays.
fn corpus() -> (Vec<Value>, Vec<Value>) {
    let text = std::fs::read_to_string(CORPUS).unwrap_or_else(|e| panic!("read {CORPUS}: {e}"));
    let corpus: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{CORPUS}: {e}"));
    let renders = corpus
        .get("renders")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_else(|| panic!("{CORPUS}: no renders"));
    let parsers = corpus
        .get("parsers")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_else(|| panic!("{CORPUS}: no parsers"));
    (renders, parsers)
}

/// The corpus's `kwargs` as [`TemplateArgs`]: each key the template names,
/// absent keys left at the template's own default.
fn args_from(kwargs: &Value) -> TemplateArgs<'_> {
    let obj = kwargs.as_object();
    TemplateArgs {
        add_generation_prompt: obj
            .and_then(|o| o.get("add_generation_prompt"))
            .and_then(Value::as_bool)
            .unwrap_or(true),
        enable_thinking: obj.and_then(|o| o.get("enable_thinking")),
        reasoning_effort: obj.and_then(|o| o.get("reasoning_effort")),
        preserve_thinking: obj.and_then(|o| o.get("preserve_thinking")).and_then(Value::as_bool),
        parallel_tool_calls: obj.and_then(|o| o.get("parallel_tool_calls")),
        sort_keys: obj.and_then(|o| o.get("sort_keys")).and_then(Value::as_bool),
    }
}

/// Python's exception class of a render case as the port's [`TemplateError`]:
/// a `ValueError` (and its `JSONDecodeError` subclass) is the request's
/// fault, a `TypeError` is fatal.
fn template_error(case: &Value) -> TemplateError {
    let message = case.get("message").and_then(Value::as_str).unwrap_or_default();
    match case.get("error").and_then(Value::as_str) {
        Some("TypeError") => TemplateError::Fatal(message.to_string()),
        _ => TemplateError::Request(message.to_string()),
    }
}

/// Every render case of the corpus, byte for byte: the rendered text on the
/// `ok` cases, the exception's class and message on the refused ones.
#[test]
fn the_render_goldens_match() {
    let (renders, _) = corpus();
    let template = Ernie55Template;
    let mut seen_deviations: Vec<&str> = Vec::new();
    for case in &renders {
        let name = case.get("name").and_then(Value::as_str).unwrap_or_default();
        let messages = case.get("messages").unwrap_or(&Value::Null);
        let kwargs = case.get("kwargs").cloned().unwrap_or_else(|| json!({}));
        let args = args_from(&kwargs);
        let got = template.render(messages, kwargs.get("tools"), &args);
        if RENDER_DEVIATIONS.contains(&name) {
            seen_deviations.push(name);
            assert_eq!(
                case.get("ok").and_then(Value::as_bool),
                Some(true),
                "{name}: Python renders it"
            );
            let err = got.expect_err("{name}: a lone surrogate cannot be held");
            let TemplateError::Request(message) = &err else {
                panic!("{name}: a request error naming the surrogate, got {err}");
            };
            assert!(
                message.contains("lone surrogate") && message.contains("ud800"),
                "{name}: the error names the surrogate: {message}"
            );
        } else if case.get("ok").and_then(Value::as_bool) == Some(true) {
            let want = case.get("text").and_then(Value::as_str).unwrap_or_default();
            assert_eq!(
                got.unwrap_or_else(|e| panic!("{name}: the render refused: {e}")),
                want,
                "{name}: the rendered prompt"
            );
        } else {
            let want = template_error(case);
            assert_eq!(got.expect_err("{name}: the render should refuse"), want, "{name}");
        }
    }
    assert_eq!(
        renders.len(),
        83,
        "the corpus carries the render cases: {}",
        renders.len()
    );
    seen_deviations.sort_unstable();
    let mut want_deviations: Vec<&str> = RENDER_DEVIATIONS.to_vec();
    want_deviations.sort_unstable();
    assert_eq!(seen_deviations, want_deviations, "the render deviations seen");
    println!("RENDER_DEVIATIONS: {} case(s)", RENDER_DEVIATIONS.len());
}

/// A golden's tagged `arguments` as a `serde_json::Value`, or `None` when a
/// tagged value cannot be held: a `$py_float`, a `$py_int` outside
/// i64/u64, or a `$py_str` (a string holding a lone surrogate, which a
/// Rust `String` cannot hold). A `$py_int` within u64 untags to the
/// `u64` number.
fn untag(value: &Value) -> Option<Value> {
    match value {
        Value::Object(map) if map.len() == 1 => {
            if let Some(tag) = map.get("$py_float") {
                let _ = tag;
                return None;
            }
            if let Some(tag) = map.get("$py_str") {
                let _ = tag;
                return None;
            }
            if let Some(digits) = map.get("$py_int").and_then(Value::as_str) {
                return digits
                    .parse::<i64>()
                    .ok()
                    .map(|n| Value::Number(n.into()))
                    .or_else(|| digits.parse::<u64>().ok().map(|n| Value::Number(n.into())));
            }
            untag_object(map)
        }
        Value::Object(map) => untag_object(map),
        Value::Array(items) => items.iter().map(untag).collect::<Option<Vec<_>>>().map(Value::Array),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => Some(value.clone()),
    }
}

fn untag_object(map: &serde_json::Map<String, Value>) -> Option<Value> {
    map.iter()
        .map(|(k, v)| untag(v).map(|v| (k.clone(), v)))
        .collect::<Option<Vec<_>>>()
        .map(|entries| {
            let mut out = serde_json::Map::new();
            for (k, v) in entries {
                out.insert(k, v);
            }
            Value::Object(out)
        })
}

/// One finished call against its golden: the name and, when the golden's
/// tagged `arguments` can be held as a `serde_json::Value`, the arguments
/// and their `arguments_json` text. Returns whether the call deviates
/// because `serde_json::Value` cannot hold a tagged value. A
/// [`SURROGATE_ARGUMENTS_DEVIATIONS`] case asserts the raw-text fallback
/// the port produces instead of the tagged arguments.
fn check_call(name: &str, want: &Value, got: &Value) -> bool {
    assert_eq!(want.get("name"), got.get("name"), "{name}: the call name");
    let want_arguments = want.get("arguments").unwrap_or_else(|| panic!("{name}: arguments"));
    if let Some(expected) = untag(want_arguments) {
        assert_eq!(got.get("arguments"), Some(&expected), "{name}: the call arguments");
        let want_json = want
            .get("arguments_json")
            .and_then(Value::as_str)
            .unwrap_or_else(|| panic!("{name}: arguments_json"));
        assert_eq!(
            py_json_dumps_text_value(got.get("arguments").unwrap_or_else(|| panic!("{name}: arguments"))),
            want_json,
            "{name}: the call arguments_json"
        );
        false
    } else if SURROGATE_ARGUMENTS_DEVIATIONS.contains(&name) {
        // Python's `json.loads` of the raw parameter text `"\ud800"`
        // (backslash-u as literal characters) decodes to a string holding
        // a lone surrogate, which Python keeps: the golden records it as
        // `{"$py_str": "\\ud800"}` and its `arguments_json` as the
        // lone-surrogate-spelled `{"unknown": "\ud800"}`. A Rust
        // `String` cannot hold a lone surrogate, and neither `serde_json`
        // nor `PyJson` parses it, so `decode_param_py`
        // (crates/flowtilla-families/src/ernie55/dialect.rs) falls back
        // to `decode_param`, whose `serde_json` failure keeps the raw
        // text verbatim - the 8-character string `"\ud800"` including
        // its quotes - as the argument. Assert exactly that.
        assert_eq!(
            want_arguments,
            &json!({"unknown": {"$py_str": "\\ud800"}}),
            "{name}: the golden arguments keep Python's lone surrogate"
        );
        assert_eq!(
            want.get("arguments_json").and_then(Value::as_str),
            Some("{\"unknown\": \"\\ud800\"}"),
            "{name}: the golden arguments_json"
        );
        assert_eq!(
            got.get("arguments"),
            Some(&json!({"unknown": "\"\\ud800\""})),
            "{name}: the call arguments (raw-text fallback)"
        );
        true
    } else {
        assert!(
            SHARED_ARGUMENTS_DEVIATIONS.contains(&name),
            "{name}: an unrepresentable call is not in SHARED_ARGUMENTS_DEVIATIONS or SURROGATE_ARGUMENTS_DEVIATIONS"
        );
        true
    }
}

/// Replay one parser case, returning the joined reasoning and content,
/// the finished calls and the streamed arguments in `tool_start` order.
fn replay_case(case: &Value) -> (String, String, Vec<Value>, Vec<Value>) {
    let text = case.get("text").and_then(Value::as_str).unwrap_or_default();
    let thinking = case.get("thinking").and_then(Value::as_bool).unwrap_or(true);
    let stream_tools = case.get("stream_tools").and_then(Value::as_bool).unwrap_or(true);
    let tools = case.get("tools").cloned();
    let cuts: Vec<usize> = case
        .get("cuts")
        .and_then(Value::as_array)
        .map(|list| {
            list.iter()
                .filter_map(Value::as_u64)
                .filter_map(|n| usize::try_from(n).ok())
                .collect()
        })
        .unwrap_or_default();

    let mut parser = Ernie55Parser::new(thinking, tools.as_ref(), stream_tools);
    let mut events = Vec::new();
    let mut last = 0;
    for cut in cuts.iter().copied().chain(std::iter::once(text.chars().count())) {
        let start = byte_of(text, last);
        let end = byte_of(text, cut);
        events.extend(parser.feed(&text[start..end]));
        last = cut;
    }
    events.extend(parser.finish());

    let reasoning: String = events
        .iter()
        .filter(|e| e.kind == EventKind::Reasoning)
        .map(|e| e.text.as_str())
        .collect();
    let content: String = events
        .iter()
        .filter(|e| e.kind == EventKind::Content)
        .map(|e| e.text.as_str())
        .collect();
    let calls: Vec<Value> = events
        .iter()
        .filter(|e| e.kind == EventKind::ToolCall)
        .filter_map(|e| {
            e.call.as_ref()?;
            Some(json!({ "name": e.call.as_ref().unwrap().name, "arguments": e.call.as_ref().unwrap().arguments }))
        })
        .collect();
    // The streamed arguments per call, in `tool_start` order.
    let mut order: Vec<String> = Vec::new();
    let mut streamed: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for event in &events {
        match event.kind {
            EventKind::ToolStart => {
                if let Some(call) = &event.call {
                    if !order.contains(&call.id) {
                        order.push(call.id.clone());
                        streamed.insert(call.id.clone(), String::new());
                    }
                }
            }
            EventKind::ToolArgs => {
                if let Some(call) = &event.call {
                    streamed.entry(call.id.clone()).or_default().push_str(&event.text);
                }
            }
            EventKind::Reasoning | EventKind::Content | EventKind::ToolCall => {}
        }
    }
    let streamed: Vec<Value> = order
        .iter()
        .map(|id| json!(streamed.get(id).cloned().unwrap_or_default()))
        .collect();
    (reasoning, content, calls, streamed)
}

/// Every parser case of the corpus: the text fed in the case's pieces, the
/// events collected, and the same figures the corpus records - the joined
/// reasoning and content, the finished calls (name and arguments) and each
/// call's streamed `tool_args` text in `tool_start` order.
#[test]
fn the_parser_goldens_match() {
    let (_, parsers) = corpus();
    let mut seen_deviations: Vec<&str> = Vec::new();
    let mut seen_surrogate_deviations: Vec<&str> = Vec::new();
    for case in &parsers {
        let name = case.get("name").and_then(Value::as_str).unwrap_or_default();
        let (reasoning, content, calls, streamed) = replay_case(case);

        assert_eq!(
            case.get("reasoning").and_then(Value::as_str),
            Some(reasoning.as_str()),
            "{name}: the reasoning"
        );
        assert_eq!(
            case.get("content").and_then(Value::as_str),
            Some(content.as_str()),
            "{name}: the content"
        );
        let want_calls = case
            .get("calls")
            .and_then(Value::as_array)
            .unwrap_or_else(|| panic!("{name}: the calls"));
        assert_eq!(want_calls.len(), calls.len(), "{name}: the number of calls");
        let mut case_deviates = false;
        for (want, got) in want_calls.iter().zip(&calls) {
            case_deviates |= check_call(name, want, got);
        }
        if case_deviates {
            if SURROGATE_ARGUMENTS_DEVIATIONS.contains(&name) {
                seen_surrogate_deviations.push(name);
            } else {
                seen_deviations.push(name);
            }
        }
        if SURROGATE_ARGUMENTS_DEVIATIONS.contains(&name) {
            // The streamed text cannot agree with the golden: Python
            // streams `json.dumps` of the lone-surrogate string, recorded
            // with the surrogate spelled `\\uXXXX`, while the port
            // streams `py_json_dumps_text_value` of its raw-text
            // fallback (the 8-character `"\ud800"` including quotes,
            // JSON-escaped as `"\"\\ud800\""`). Assert the golden's
            // escaped spelling and the port's streamed text exactly.
            assert_eq!(
                case.get("streamed").and_then(Value::as_array),
                Some(&vec![json!("{\"unknown\":\"\\ud800\"}")]),
                "{name}: the golden streamed arguments (lone surrogate escaped)"
            );
            assert_eq!(
                streamed,
                vec![json!("{\"unknown\":\"\\\"\\\\ud800\\\"\"}")],
                "{name}: the streamed arguments (raw-text fallback)"
            );
        } else {
            assert_eq!(
                case.get("streamed").and_then(Value::as_array),
                Some(&streamed),
                "{name}: the streamed arguments"
            );
        }
    }
    assert_eq!(
        parsers.len(),
        449,
        "the corpus carries the parser cases: {}",
        parsers.len()
    );
    seen_deviations.sort_unstable();
    let mut want_deviations: Vec<&str> = SHARED_ARGUMENTS_DEVIATIONS.to_vec();
    want_deviations.sort_unstable();
    assert_eq!(seen_deviations, want_deviations, "the shared-arguments deviations seen");
    println!(
        "SHARED_ARGUMENTS_DEVIATIONS: {} case(s)",
        SHARED_ARGUMENTS_DEVIATIONS.len()
    );
    seen_surrogate_deviations.sort_unstable();
    let mut want_surrogate_deviations: Vec<&str> = SURROGATE_ARGUMENTS_DEVIATIONS.to_vec();
    want_surrogate_deviations.sort_unstable();
    assert_eq!(
        seen_surrogate_deviations, want_surrogate_deviations,
        "the surrogate-arguments deviations seen"
    );
    println!(
        "SURROGATE_ARGUMENTS_DEVIATIONS: {} case(s)",
        SURROGATE_ARGUMENTS_DEVIATIONS.len()
    );
}

/// The character offset `cut` as a byte offset (the corpus cuts by character,
/// as Python does; the port feeds slices).
fn byte_of(text: &str, cut: usize) -> usize {
    text.char_indices().nth(cut).map_or(text.len(), |(i, _)| i)
}
