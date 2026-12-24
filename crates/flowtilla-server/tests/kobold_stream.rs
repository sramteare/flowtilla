#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use axum::body::to_bytes;
use flowtilla_engine::generate::FinishReason;
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

#[path = "support/raw_scripted.rs"]
mod raw_scripted;

use raw_scripted::{load_golden, script_for, Script, Scripted, GOLDEN_USAGE};

const STREAM_PATH: &str = "/api/extra/generate/stream";

struct Reply {
    status: u16,
    content_type: Option<String>,
    bytes: Vec<u8>,
}

async fn post_stream(server: &TestServer, body: &Value) -> Reply {
    let request = server.build_post(STREAM_PATH, body.to_string().into_bytes(), &[]);
    let response = server.response(request).await;
    let status = response.status().as_u16();
    let content_type = response
        .headers()
        .get("content-type")
        .map(|value| value.to_str().expect("content type is text").to_string());
    let bytes = to_bytes(response.into_body(), 10 << 20)
        .await
        .expect("the body reads")
        .to_vec();
    Reply {
        status,
        content_type,
        bytes,
    }
}

fn stream_frames(bytes: &[u8]) -> Vec<Value> {
    std::str::from_utf8(bytes)
        .expect("SSE is UTF-8")
        .split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("a JSON data frame"))
        .collect()
}

fn golden_error_message(case: &Value) -> String {
    let answer = &case["answer"];
    let first = answer.as_array().and_then(|frames| frames.first()).unwrap_or(answer);
    first["error"]["message"]
        .as_str()
        .unwrap_or_else(|| panic!("{}: golden error message", case["name"]))
        .to_string()
}

async fn run_stream_case(case: &Value, constants: &Value) {
    let name = case["name"].as_str().expect("case name");
    let expected_status =
        u16::try_from(case["status"].as_u64().expect("golden status")).expect("golden status fits u16");
    let expected_raw = case["raw"].as_str().expect("raw golden is present");
    let golden_frames = if expected_status == 200 {
        stream_frames(expected_raw.as_bytes())
    } else {
        Vec::new()
    };
    let golden_final = golden_frames.last();
    let script = script_for(case, constants);
    if let Some(final_frame) = golden_final {
        let expected_finish = if final_frame["finish_reason"].as_str() == Some("length") {
            FinishReason::Length
        } else {
            FinishReason::Stop
        };
        assert_eq!(script.finish, expected_finish, "{name}: scripted finish");
        let golden_text = final_frame["text"].as_str().expect("final golden text");
        let stop = constants["STOP"].as_str().expect("STOP is a string");
        let expected_content = if case["body"]["trim_stop"].as_bool() == Some(false) && golden_text.ends_with(stop) {
            &golden_text[..golden_text.len() - stop.len()]
        } else {
            golden_text
        };
        assert_eq!(script.content, expected_content, "{name}: scripted text");
    }
    let token_count = script.content.chars().count();
    let backend = Scripted::new("basalt", vec![script]);
    let gbnf_grammar = case["flags"]["gbnf_grammar"].as_bool().unwrap_or(false);
    let server = raw_scripted::raised_with(&["basalt"], vec![backend], move |config| {
        config.gbnf_grammar = gbnf_grammar;
    })
    .await;
    let reply = post_stream(&server, &case["body"]).await;
    assert_eq!(reply.status, expected_status, "{name}: status");
    assert_eq!(reply.bytes.as_slice(), expected_raw.as_bytes(), "{name}: raw body");
    if expected_status == 200 {
        assert!(
            reply
                .content_type
                .as_deref()
                .is_some_and(|value| value.starts_with("text/event-stream")),
            "{name}: content type"
        );
        assert!(
            !String::from_utf8_lossy(&reply.bytes).contains("[DONE]"),
            "{name}: no [DONE]"
        );
        let frames = stream_frames(&reply.bytes);
        assert_eq!(
            frames.iter().filter(|frame| frame.get("token").is_some()).count(),
            token_count,
            "{name}: one token frame per character"
        );
        let final_frame = frames.last().expect("final stream frame");
        let golden_final = golden_final.expect("golden final frame");
        assert_eq!(final_frame["text"], golden_final["text"], "{name}: final text");
        assert_eq!(
            final_frame["finish_reason"], golden_final["finish_reason"],
            "{name}: final finish"
        );
    }
}

#[tokio::test]
async fn kobold_stream_matches_python_goldens() {
    let golden = load_golden();
    let constants = &golden["constants"];
    let cases = golden["cases"].as_array().expect("golden cases");
    let stream: Vec<&Value> = cases
        .iter()
        .filter(|case| case["path"].as_str() == Some(STREAM_PATH))
        .collect();
    assert_eq!(stream.len(), 10, "the streamed KoboldCpp golden count");
    for gap in ["s_stop_int_item", "s_stop_five"] {
        assert!(
            stream.iter().any(|case| case["name"].as_str() == Some(gap)),
            "missing golden gap {gap}"
        );
    }
    // Python checks these stop items after opening the stream and answers 200
    // with an error frame; Rust refuses them before the stream (test 3c).
    let selected: Vec<&Value> = stream
        .into_iter()
        .filter(|case| !matches!(case["name"].as_str(), Some("s_stop_int_item" | "s_stop_five")))
        .collect();
    assert_eq!(selected.len(), 8, "the streamed golden cases outside the gaps");
    for case in selected {
        run_stream_case(case, constants).await;
    }
}

#[tokio::test]
async fn a_stream_that_fails_after_a_token_ends_with_the_error_frame_and_done() {
    let backend = Scripted::new_failing("basalt", "O");
    let server = raw_scripted::raised_with(&["basalt"], vec![backend], |_| {}).await;
    let reply = post_stream(&server, &json!({"prompt": "x"})).await;
    assert_eq!(reply.status, 200);
    let text = std::str::from_utf8(&reply.bytes).expect("SSE is UTF-8");
    assert_eq!(text.split("\n\n").next(), Some("data: {\"token\": \"O\"}"));
    assert!(
        text.ends_with("\n\ndata: [DONE]\n\n"),
        "the error stream ends with [DONE]"
    );
    assert!(text.contains("\"error\""), "the stream contains an error frame");
}

#[tokio::test]
async fn stop_items_are_refused_before_the_stream() {
    let golden = load_golden();
    let constants = &golden["constants"];
    let cases = golden["cases"].as_array().expect("golden cases");
    for name in ["s_stop_int_item", "s_stop_five"] {
        let case = cases
            .iter()
            .find(|case| case["name"].as_str() == Some(name))
            .expect("named golden gap");
        let backend = Scripted::new("basalt", vec![script_for(case, constants)]);
        let server = raw_scripted::raised_with(&["basalt"], vec![backend], |_| {}).await;
        let reply = post_stream(&server, &case["body"]).await;
        assert_eq!(reply.status, 400, "{name}: status");
        assert!(
            reply
                .content_type
                .as_deref()
                .is_some_and(|value| value.starts_with("application/json")),
            "{name}: content type"
        );
        let body: Value = serde_json::from_slice(&reply.bytes).expect("the refusal is JSON");
        let expected = golden_error_message(case);
        assert_eq!(
            body["error"]["message"].as_str(),
            Some(expected.as_str()),
            "{name}: error message"
        );
    }
}

#[tokio::test]
async fn trim_stop_false_keeps_the_stop_in_the_final_text_only() {
    let golden = load_golden();
    let constants = &golden["constants"];
    let stop = constants["STOP"].as_str().expect("STOP is a string");
    let script = Script {
        content: "Once upon a time, in a village ",
        usage: GOLDEN_USAGE,
        finish: FinishReason::Stop,
        stop_sequence: Some(raw_scripted::leak(stop.to_string())),
    };
    let backend = Scripted::new("basalt", vec![script]);
    let server = raw_scripted::raised_with(&["basalt"], vec![backend], |_| {}).await;
    let body = json!({
        "prompt": "Tell me a story.",
        "stop_sequence": [stop],
        "trim_stop": false
    });
    let reply = post_stream(&server, &body).await;
    assert_eq!(reply.status, 200);
    let frames = stream_frames(&reply.bytes);
    let token_text = frames
        .iter()
        .filter_map(|frame| frame["token"].as_str())
        .collect::<String>();
    assert_eq!(token_text, "Once upon a time, in a village ");
    let expected = format!("Once upon a time, in a village {stop}");
    let final_frame = frames.last().expect("final stream frame");
    assert_eq!(final_frame["text"].as_str(), Some(expected.as_str()));
    assert_eq!(final_frame["finish_reason"].as_str(), Some("stop"));
    assert!(!String::from_utf8_lossy(&reply.bytes).contains("[DONE]"));
}
