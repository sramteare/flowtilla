#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use axum::body::to_bytes;
use flowtilla_engine::generate::{FinishReason, Prompt};
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

#[path = "support/raw_scripted.rs"]
mod raw_scripted;

use raw_scripted::{load_golden, script_for, Script, Scripted, GOLDEN_USAGE};

fn expected_stop(case: &Value) -> Vec<String> {
    match &case["engine"]["sampling"]["stop"] {
        Value::String(stop) if stop.is_empty() => Vec::new(),
        Value::String(stop) => vec![stop.clone()],
        Value::Array(stops) => stops
            .iter()
            .filter_map(Value::as_str)
            .filter(|stop| !stop.is_empty())
            .map(str::to_string)
            .collect(),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::Object(_) => Vec::new(),
    }
}

async fn post_raw(server: &TestServer, path: &str, body: &Value) -> (u16, Vec<u8>) {
    let request = server.build_post(path, body.to_string().into_bytes(), &[]);
    let response = server.response(request).await;
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), 10 << 20)
        .await
        .expect("the body reads")
        .to_vec();
    (status, bytes)
}

async fn run_case(case: &Value, constants: &Value) {
    let name = case["name"].as_str().expect("case name");
    let backend = Scripted::new("basalt", vec![script_for(case, constants)]);
    let gbnf_grammar = case["flags"]["gbnf_grammar"].as_bool().unwrap_or(false);
    let server = raw_scripted::raised_with(&["basalt"], vec![backend.clone()], move |config| {
        config.gbnf_grammar = gbnf_grammar;
    })
    .await;
    let (status, bytes) = post_raw(&server, "/api/v1/generate", &case["body"]).await;
    let expected_status =
        u16::try_from(case["status"].as_u64().expect("golden status")).expect("golden status fits u16");
    assert_eq!(status, expected_status, "{name}: status");
    let expected_raw = case["raw"]
        .as_str()
        .unwrap_or_else(|| panic!("{name}: raw golden is missing"));
    assert_eq!(bytes.as_slice(), expected_raw.as_bytes(), "{name}: raw body");
    if expected_status == 200 {
        let seen = backend.seen().unwrap_or_else(|| panic!("{name}: engine was not asked"));
        let prompt = case["engine"]["prompt"]
            .as_str()
            .unwrap_or_else(|| panic!("{name}: engine prompt"));
        assert_eq!(seen.input, Prompt::Text(prompt.to_string()), "{name}: engine input");
        assert_eq!(seen.stop, expected_stop(case), "{name}: engine stop");
    }
}

#[tokio::test]
async fn golden_generate_cases() {
    let golden = load_golden();
    let constants = &golden["constants"];
    let cases = golden["cases"].as_array().expect("golden cases");
    for gap in ["off_tfs", "off_dynatemp"] {
        assert!(
            cases.iter().any(|case| case["name"].as_str() == Some(gap)),
            "missing golden gap {gap}"
        );
    }
    // The --more-samplers gate is not ported; these two golden cases are gaps.
    let selected: Vec<&Value> = cases
        .iter()
        .filter(|case| case["path"].as_str() == Some("/api/v1/generate"))
        .filter(|case| !matches!(case["name"].as_str(), Some("off_tfs" | "off_dynatemp")))
        .collect();
    assert_eq!(selected.len(), 52, "the non-streamed KoboldCpp golden count");
    for case in selected {
        run_case(case, constants).await;
    }
}

fn one_word(content: &'static str) -> Script {
    Script {
        content,
        usage: GOLDEN_USAGE,
        finish: FinishReason::Stop,
        stop_sequence: None,
    }
}

#[tokio::test]
async fn a_two_model_server_serves_the_shown_model_without_a_name() {
    let first = Scripted::new("A", vec![one_word("alpha")]);
    let second = Scripted::new("B", vec![one_word("beta")]);
    let server = raw_scripted::raised_with(&["A", "B"], vec![first, second], |_| {}).await;
    let (status, bytes) = post_raw(&server, "/api/v1/generate", &json!({"prompt": "x"})).await;
    assert_eq!(status, 200);
    let answer: Value = serde_json::from_slice(&bytes).expect("the first answer is JSON");
    assert_eq!(answer["results"][0]["text"].as_str(), Some("alpha"));
    let (status, bytes) = post_raw(&server, "/api/v1/generate", &json!({"prompt": "x", "model": "B"})).await;
    assert_eq!(status, 200);
    let answer: Value = serde_json::from_slice(&bytes).expect("the second answer is JSON");
    assert_eq!(answer["results"][0]["text"].as_str(), Some("beta"));
}
