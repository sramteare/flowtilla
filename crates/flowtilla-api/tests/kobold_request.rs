#![allow(clippy::expect_used, clippy::unwrap_used, clippy::too_many_lines)]

use std::path::Path;

use flowtilla_api::openai::kobold::kobold_request;
use flowtilla_api::openai::request::ChatDefaults;
use flowtilla_engine::generate::Prompt;
use serde_json::{json, Map, Value};

#[test]
fn golden_kobold_requests() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../flowtilla-server/tests/data/kobold/answers.json");
    let golden: Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect("the Kobold golden file must be readable"))
            .expect("the Kobold golden file must be JSON");
    let cases = golden["cases"].as_array().expect("golden cases must be a list");
    let selected: Vec<&Value> = cases
        .iter()
        .filter(|case| {
            matches!(
                case["path"].as_str(),
                Some("/api/v1/generate" | "/api/extra/generate/stream")
            )
        })
        .collect();
    assert_eq!(selected.len(), 65, "generate and stream case count");

    let gaps = ["off_tfs", "off_dynatemp", "s_stop_int_item", "s_stop_five"];
    for name in gaps {
        assert!(
            cases.iter().any(|case| case["name"].as_str() == Some(name)),
            "GAPS case {name} must exist in the golden file"
        );
    }

    let defaults = ChatDefaults::default();
    for case in selected {
        let name = case["name"].as_str().expect("case name must be a string");
        if matches!(name, "off_tfs" | "off_dynatemp") {
            continue;
        }
        let body = case["body"].as_object().expect("case body must be an object");
        let gbnf_grammar = case["flags"]["gbnf_grammar"].as_bool().unwrap_or(false);
        let result = kobold_request(body, None, &defaults, gbnf_grammar);

        if matches!(name, "s_stop_int_item" | "s_stop_five") {
            let expected = case["answer"][0]["error"]["message"]
                .as_str()
                .expect("the first SSE frame must carry the stop error");
            let Err(message) = result else {
                panic!("{name}: Rust must refuse the stop items before streaming");
            };
            assert_eq!(&message, expected, "{name}");
            continue;
        }

        match case["status"].as_u64().expect("status must be an integer") {
            400 => {
                let expected = case["answer"]["error"]["message"]
                    .as_str()
                    .expect("a 400 golden answer must carry its error message");
                let Err(message) = result else {
                    panic!("{name}: expected the golden 400 error");
                };
                assert_eq!(&message, expected, "{name}");
            }
            200 => {
                let ask = result.unwrap_or_else(|message| panic!("{name}: {message}"));
                let engine = case["engine"].as_object().expect("engine must be an object");
                let prompt = engine["prompt"].as_str().expect("engine prompt must be a string");
                assert_eq!(ask.request.input, Prompt::Text(prompt.to_string()), "{name}: prompt");

                let sampling = engine["sampling"]
                    .as_object()
                    .expect("engine sampling must be an object");
                let actual_sampling = [
                    (
                        "temperature",
                        serde_json::to_value(ask.request.sampling.temperature).expect("temperature must serialize"),
                    ),
                    (
                        "top_k",
                        serde_json::to_value(ask.request.sampling.top_k).expect("top_k must serialize"),
                    ),
                    (
                        "top_p",
                        serde_json::to_value(ask.request.sampling.top_p).expect("top_p must serialize"),
                    ),
                    (
                        "min_p",
                        serde_json::to_value(ask.request.sampling.min_p).expect("min_p must serialize"),
                    ),
                    (
                        "repetition_penalty",
                        serde_json::to_value(ask.request.sampling.repeat_penalty)
                            .expect("repetition_penalty must serialize"),
                    ),
                    (
                        "penalty_last_n",
                        serde_json::to_value(ask.request.sampling.penalty_last_n)
                            .expect("penalty_last_n must serialize"),
                    ),
                    (
                        "seed",
                        serde_json::to_value(ask.request.sampling.seed).expect("seed must serialize"),
                    ),
                ];
                for (key, actual) in actual_sampling {
                    match sampling.get(key) {
                        None | Some(Value::Null) => {
                            assert!(actual.is_null(), "{name}: {key} must be None, got {actual}");
                        }
                        Some(expected) => assert_eq!(&actual, expected, "{name}: {key}"),
                    }
                }

                let expected_stop = match sampling.get("stop") {
                    None | Some(Value::Null) => Vec::new(),
                    Some(Value::Array(items)) => items
                        .iter()
                        .map(|item| item.as_str().expect("engine stop items must be strings").to_string())
                        .filter(|item| !item.is_empty())
                        .collect(),
                    Some(Value::String(item)) if item.is_empty() => Vec::new(),
                    Some(Value::String(item)) => vec![item.clone()],
                    Some(other) => panic!("{name}: unexpected engine stop value {other}"),
                };
                assert_eq!(ask.request.stop, expected_stop, "{name}: stop");

                let actual_grammar = ask.request.grammar.as_deref().map(|grammar| {
                    serde_json::from_str::<Value>(grammar).expect("the Rust grammar must be compact JSON")
                });
                let expected_grammar = sampling.get("_grammar").filter(|grammar| !grammar.is_null()).cloned();
                assert_eq!(actual_grammar, expected_grammar, "{name}: grammar");

                let expected_keep_stop = body.get("trim_stop") == Some(&Value::Bool(false));
                assert_eq!(ask.keep_stop, expected_keep_stop, "{name}: keep_stop");
            }
            status => panic!("{name}: unexpected golden status {status}"),
        }
    }
}

#[test]
fn max_length_reads_like_python_int() {
    let cases: Vec<(Option<Value>, Result<u32, String>)> = vec![
        (None, Ok(0)),
        (Some(Value::Null), Ok(0)),
        (Some(json!(false)), Ok(0)),
        (Some(json!(0)), Ok(0)),
        (Some(json!("")), Ok(0)),
        (Some(json!([])), Ok(0)),
        (Some(json!({})), Ok(0)),
        (Some(json!(true)), Ok(1)),
        (Some(json!(8)), Ok(8)),
        (Some(json!(3.9)), Ok(3)),
        (Some(json!(-5)), Ok(0)),
        (Some(json!("3")), Ok(3)),
        (Some(json!(" 3 ")), Ok(3)),
        (Some(json!("+3")), Ok(3)),
        (Some(json!("1_0")), Ok(10)),
        (Some(json!(1e30)), Ok(u32::MAX)),
        (
            Some(json!("abc")),
            Err("invalid literal for int() with base 10: 'abc'".to_string()),
        ),
        (
            Some(json!("3.5")),
            Err("invalid literal for int() with base 10: '3.5'".to_string()),
        ),
        (
            Some(json!("1__0")),
            Err("invalid literal for int() with base 10: '1__0'".to_string()),
        ),
        (
            Some(json!([1])),
            Err("int() argument must be a string, a bytes-like object or a real number, not 'list'".to_string()),
        ),
        (
            Some(json!({"a": 1})),
            Err("int() argument must be a string, a bytes-like object or a real number, not 'dict'".to_string()),
        ),
    ];
    for (value, expected) in cases {
        let mut body = Map::new();
        body.insert("prompt".to_string(), json!("x"));
        if let Some(value) = value {
            body.insert("max_length".to_string(), value);
        }
        let result = kobold_request(&body, None, &ChatDefaults::default(), false);
        match expected {
            Ok(expected) => {
                let ask = result.unwrap_or_else(|message| panic!("body {body:?} should succeed: {message}"));
                assert_eq!(ask.request.max_new, expected, "body: {body:?}");
            }
            Err(expected) => {
                let Err(actual) = result else {
                    panic!("body {body:?} should fail");
                };
                assert_eq!(actual, expected, "body: {body:?}");
            }
        }
    }
}

#[test]
fn rep_pen_range_zero_with_false() {
    let body = json!({"prompt": "x", "rep_pen": 1.1, "rep_pen_range": false})
        .as_object()
        .expect("body must be an object")
        .clone();
    let ask = kobold_request(&body, None, &ChatDefaults::default(), false).expect("the false range is Python's zero");
    assert_eq!(ask.request.sampling.penalty_last_n, Some(4096));

    let body = json!({"prompt": "x", "rep_pen": "1.1", "rep_pen_range": 0})
        .as_object()
        .expect("body must be an object")
        .clone();
    let Err(message) = kobold_request(&body, None, &ChatDefaults::default(), false) else {
        panic!("a string repetition_penalty must be refused");
    };
    assert!(
        message.contains("repetition_penalty"),
        "the error must name repetition_penalty: {message}"
    );
}
