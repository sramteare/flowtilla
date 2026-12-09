//! Tests of the generic `OpenAI`-HTTP child adapter (`openai_child::stream`):
//! the request body per prompt kind, the SSE decoder, the chunk parser against
//! every recorded fixture, and `forward` against the scripted fake
//! (`tests/fake_openai/fake.rs`).
//!
//! The fake runs on plain std threads; every test uses the default
//! current-thread runtime and is bounded by `tokio::time::timeout` where it
//! awaits (the pure decoder/parser tests terminate without awaiting).

#![allow(clippy::unwrap_used, clippy::expect_used)]

// The shared fake also serves other test binaries; nothing of it may read as
// dead code here, so the tests below use every part of it.
#[path = "fake_openai/fake.rs"]
mod fake;

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::time::Duration;

use fake::{fixture, sse_steps, start, Route, Step};
use flowtilla_engine::generate::{
    channel, ChatMessage, ContentPart, Delta, FinishReason, GenEvent, GenRequest, Prompt, ReasoningSpec, Role,
    Sampling, Timings, TokenLogprob, ToolCall, ToolCallDelta, ToolChoice, ToolSpec, Usage,
};
use flowtilla_engine::openai_child::stream::{child_chat_body, forward, http_error, parse_chunk, SseDecoder, SseEvent};
use flowtilla_engine::outcome::EngineError;
use serde_json::{json, Value};

async fn bounded<T>(future: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(20), future)
        .await
        .expect("the test stayed inside its bound")
}

/// A float within a hair of `b`: the fixture numbers are parsed twice over
/// (JSON text to `f64`), so exact equality would be luck.
fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

fn chat_req() -> GenRequest {
    GenRequest {
        input: Prompt::Messages(vec![ChatMessage {
            role: Role::User,
            content: vec![ContentPart::Text("hi".to_string())],
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }]),
        max_new: 16,
        ..GenRequest::text(String::new(), 0)
    }
}

// ------------------------------------------------------------ child_chat_body

/// The request whose body is the golden of the Messages path.
fn golden_req() -> GenRequest {
    GenRequest {
        input: Prompt::Messages(vec![
            ChatMessage {
                role: Role::System,
                content: vec![ContentPart::Text("be brief".to_string())],
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: Role::User,
                content: vec![
                    ContentPart::Text("look".to_string()),
                    ContentPart::Image {
                        url: "http://x/y.png".to_string(),
                    },
                ],
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: Role::Assistant,
                content: Vec::new(),
                tool_calls: vec![ToolCall {
                    id: "c1".to_string(),
                    name: "lookup".to_string(),
                    arguments: "{\"q\":\"x\"}".to_string(),
                }],
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: Role::Tool,
                content: vec![ContentPart::Text("ok".to_string())],
                tool_calls: Vec::new(),
                tool_call_id: Some("c1".to_string()),
                name: Some("lookup".to_string()),
            },
        ]),
        max_new: 64,
        sampling: Sampling {
            temperature: Some(0.7),
            top_p: Some(0.9),
            top_k: Some(40),
            min_p: Some(0.05),
            repeat_penalty: Some(1.1),
            presence_penalty: Some(0.2),
            frequency_penalty: Some(0.3),
            penalty_last_n: None,
            seed: Some(7),
            logit_bias: vec![(42, 1.5)],
            extra: BTreeMap::new(),
        },
        stop: vec!["END".to_string()],
        logprobs: Some(2),
        tools: vec![ToolSpec {
            name: "lookup".to_string(),
            description: Some("look it up".to_string()),
            parameters_json: r#"{"type":"object"}"#.to_string(),
        }],
        tool_choice: ToolChoice::Named("lookup".to_string()),
        grammar: Some("root ::= \"a\"".to_string()),
        session: Some("sess-1".to_string()),
        reasoning: ReasoningSpec {
            effort: Some("low".to_string()),
            budget_tokens: Some(8),
            thinking: true,
            raw: false,
        },
    }
}

fn golden_body() -> Value {
    let (path, body) = child_chat_body("model.gguf", &golden_req()).expect("valid body");
    assert_eq!(path, "/v1/chat/completions");
    serde_json::from_str(&body).expect("body is JSON")
}

#[test]
fn child_chat_body_messages_tools_protocol_golden() {
    let got = golden_body();
    assert_eq!(got["model"], json!("model.gguf"));
    assert_eq!(got["max_tokens"], json!(64));
    assert_eq!(got["stream"], json!(true));
    assert_eq!(got["stream_options"], json!({"include_usage": true}));
    assert_eq!(
        got["messages"],
        json!([
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "http://x/y.png"}}
            ]},
            {"role": "assistant", "content": [], "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "lookup", "arguments": "{\"q\":\"x\"}"}}
            ]},
            {"role": "tool", "content": "ok", "tool_call_id": "c1", "name": "lookup"}
        ])
    );
    assert_eq!(got["stop"], json!(["END"]));
    assert_eq!(got["logprobs"], json!(true));
    assert_eq!(got["top_logprobs"], json!(2));
    assert_eq!(
        got["tools"],
        json!([{"type": "function", "function": {
            "name": "lookup", "description": "look it up",
            "parameters": {"type": "object"}
        }}])
    );
    // A named tool goes as the word every engine understands, with only that
    // tool offered (fix 8 of the review: llama.cpp falls back to auto on the
    // object form, `common/chat.cpp` L322-334).
    assert_eq!(got["tool_choice"], json!("required"));
    // Engine extensions, not `OpenAI` protocol: LB3 never sends them (LB1's
    // profiles do).
    assert!(got.get("grammar").is_none(), "grammar must not be sent");
    assert!(got.get("session").is_none(), "session must not be sent");
    assert!(
        got.get("reasoning").is_none() && got.get("thinking_budget").is_none(),
        "reasoning must not be sent"
    );
}

#[test]
fn child_chat_body_sampling_golden() {
    let got = golden_body();
    // The sampling numbers are `f64` (`generate.rs`), so the body carries the
    // double that went in; `approx` only absorbs the round trip through text.
    assert!(approx(got["temperature"].as_f64().unwrap(), 0.7));
    assert!(approx(got["top_p"].as_f64().unwrap(), 0.9));
    assert_eq!(got["top_k"], json!(40));
    assert!(approx(got["min_p"].as_f64().unwrap(), 0.05));
    assert!(approx(got["repeat_penalty"].as_f64().unwrap(), 1.1));
    assert!(approx(got["presence_penalty"].as_f64().unwrap(), 0.2));
    assert!(approx(got["frequency_penalty"].as_f64().unwrap(), 0.3));
    assert_eq!(got["seed"], json!(7));
    assert!(approx(got["logit_bias"]["42"].as_f64().unwrap(), 1.5));
}

#[test]
fn child_chat_body_sends_temperature_as_the_double_it_was_given() {
    // The sampling numbers are `f64` (`generate.rs`): a request builder that
    // cast one through `f32` would put 0.10000000149011612 on the wire.
    let mut req = chat_req();
    req.sampling = Sampling {
        temperature: Some(0.1),
        ..Sampling::default()
    };
    let (_, body) = child_chat_body("m", &req).expect("valid body");
    let body: Value = serde_json::from_str(&body).expect("body is JSON");
    assert_eq!(body["temperature"], serde_json::json!(0.1));
}

#[test]
fn child_chat_body_text_prompt() {
    let req = GenRequest::text("hello there".to_string(), 32);
    let (path, body) = child_chat_body("m", &req).expect("valid body");
    assert_eq!(path, "/v1/completions");
    let got: Value = serde_json::from_str(&body).expect("body is JSON");
    assert_eq!(got["prompt"], json!("hello there"));
    assert_eq!(got["max_tokens"], json!(32));
    assert_eq!(got["stream"], json!(true));
    assert_eq!(got["stream_options"], json!({"include_usage": true}));
    // The absent words stay absent: no sampling, no stop, no tool choice.
    assert!(got.get("stop").is_none(), "empty stop is omitted");
    assert!(got.get("tool_choice").is_none(), "Auto without tools is omitted");
    assert!(got.get("temperature").is_none());
    assert!(got.get("logprobs").is_none());
    assert!(got.get("messages").is_none());
}

#[test]
fn child_chat_body_zero_cap_omits_max_tokens() {
    // `max_new == 0` is "no cap": llama.cpp would read a sent 0 as "generate no
    // token" and SGLang/vLLM would refuse it.
    let cap = |max_new: u32| {
        let mut req = chat_req();
        req.max_new = max_new;
        let (_, body) = child_chat_body("m", &req).expect("valid body");
        serde_json::from_str::<Value>(&body).expect("body is JSON")
    };
    let uncapped = cap(0);
    assert!(uncapped.get("max_tokens").is_none(), "0 means no cap: {uncapped}");
    assert_eq!(cap(64)["max_tokens"], json!(64));
}

#[test]
fn child_chat_body_tokens_prompt_is_int_array() {
    let mut req = GenRequest::text(String::new(), 8);
    req.input = Prompt::Tokens(vec![1, 2, 3]);
    let (path, body) = child_chat_body("m", &req).expect("valid body");
    assert_eq!(path, "/v1/completions");
    let got: Value = serde_json::from_str(&body).expect("body is JSON");
    assert_eq!(got["prompt"], json!([1, 2, 3]));
    // Completions ask for logprobs as a plain count.
    req.logprobs = Some(3);
    let (_, body) = child_chat_body("m", &req).expect("valid body");
    let got: Value = serde_json::from_str(&body).expect("body is JSON");
    assert_eq!(got["logprobs"], json!(3));
    assert!(got.get("top_logprobs").is_none());
}

fn tool(name: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        description: None,
        parameters_json: "{}".to_string(),
    }
}

#[test]
fn child_chat_body_tool_choice_forms() {
    let named = |choice: ToolChoice| {
        let mut req = chat_req();
        req.tools = vec![tool("g"), tool("f")];
        req.tool_choice = choice;
        let (_, body) = child_chat_body("m", &req).expect("valid body");
        serde_json::from_str::<Value>(&body).expect("body is JSON")
    };
    assert_eq!(named(ToolChoice::Auto)["tool_choice"], json!("auto"));
    assert_eq!(named(ToolChoice::None)["tool_choice"], json!("none"));
    assert_eq!(named(ToolChoice::Required)["tool_choice"], json!("required"));
    // A named tool: the word "required" and only that tool - the object form
    // is what no engine but OpenAI honours, so the choice travels as the list.
    let named_f = named(ToolChoice::Named("f".to_string()));
    assert_eq!(named_f["tool_choice"], json!("required"));
    assert_eq!(
        named_f["tools"],
        json!([{"type": "function", "function": {"name": "f", "parameters": {}}}])
    );
    // Naming a tool the request does not offer cannot be honoured.
    let mut req = chat_req();
    req.tools = vec![tool("f")];
    req.tool_choice = ToolChoice::Named("nope".to_string());
    let err = child_chat_body("m", &req).expect_err("a name no tool has is refused");
    let EngineError::Failed { status, kind, message } = err else {
        panic!("not a Failed: {err:?}");
    };
    assert_eq!(status, None);
    assert_eq!(kind, "invalid_request_error");
    assert!(message.contains("nope"), "the name is in the message: {message}");
    // Auto with no tools at all: no tool_choice word.
    let (_, body) = child_chat_body("m", &chat_req()).expect("valid body");
    let got: Value = serde_json::from_str(&body).expect("body is JSON");
    assert!(got.get("tool_choice").is_none());
}

#[test]
fn child_chat_body_omits_tool_choice_without_tools() {
    // A choice among no tools is nothing to say: every engine takes a
    // `tool_choice` with no `tools` as a bad request.
    for (word, choice) in [
        ("auto", ToolChoice::Auto),
        ("none", ToolChoice::None),
        ("required", ToolChoice::Required),
    ] {
        let mut req = chat_req();
        req.tool_choice = choice;
        let (_, body) = child_chat_body("m", &req).expect("valid body");
        let got: Value = serde_json::from_str(&body).expect("body is JSON");
        assert!(got.get("tools").is_none(), "{word}: no tools");
        assert!(got.get("tool_choice").is_none(), "{word}: no tool_choice");
    }
}

#[test]
fn child_chat_body_leaves_out_non_finite_numbers() {
    // `json!` of a NaN or an infinity is `null`, which no engine reads as
    // "unset", so a non-finite field is not sent at all.
    let mut req = chat_req();
    req.sampling = Sampling {
        temperature: Some(f64::NAN),
        top_p: Some(f64::INFINITY),
        min_p: Some(0.05),
        repeat_penalty: Some(f64::NEG_INFINITY),
        logit_bias: vec![(1, f64::NAN), (2, 1.5)],
        ..Sampling::default()
    };
    let (_, body) = child_chat_body("m", &req).expect("valid body");
    let got: Value = serde_json::from_str(&body).expect("body is JSON");
    assert!(got.get("temperature").is_none(), "NaN temperature is left out");
    assert!(got.get("top_p").is_none(), "infinite top_p is left out");
    assert!(
        got.get("repeat_penalty").is_none() && got.get("repetition_penalty").is_none(),
        "an infinite penalty is left out under both names"
    );
    assert!(
        approx(got["min_p"].as_f64().unwrap(), f64::from(0.05f32)),
        "a finite one goes"
    );
    assert_eq!(got["logit_bias"], json!({"2": 1.5}), "the NaN bias entry is left out");
}

#[test]
fn child_chat_body_sends_both_repeat_penalty_names() {
    let got = golden_body();
    // llama.cpp reads `repeat_penalty`, SGLang and vLLM read
    // `repetition_penalty`, and each ignores the other's key.
    assert!(approx(got["repeat_penalty"].as_f64().unwrap(), 1.1));
    assert_eq!(
        got["repeat_penalty"], got["repetition_penalty"],
        "one value under both names"
    );
    // Unset stays unset under both names.
    let (_, body) = child_chat_body("m", &chat_req()).expect("valid body");
    let got: Value = serde_json::from_str(&body).expect("body is JSON");
    assert!(got.get("repeat_penalty").is_none() && got.get("repetition_penalty").is_none());
}

#[test]
fn child_chat_body_refuses_a_tool_with_bad_schema() {
    let mut req = chat_req();
    req.tools = vec![ToolSpec {
        name: "broken".to_string(),
        description: None,
        parameters_json: "{oops".to_string(),
    }];
    let err = child_chat_body("m", &req).expect_err("a schema that is not valid JSON is refused");
    let EngineError::Failed { status, kind, message } = err else {
        panic!("not a Failed: {err:?}");
    };
    assert_eq!(status, None);
    assert_eq!(kind, "invalid_request_error");
    assert!(message.contains("broken"), "the tool is named: {message}");
}

// ------------------------------------------------------------------ decoder

#[test]
fn decoder_splits_two_events_at_every_byte_boundary() {
    let wire = b"data: {\"a\":1}\n\ndata: [DONE]\n\n";
    for split in 0..=wire.len() {
        let mut decoder = SseDecoder::new();
        let mut events = Vec::new();
        events.extend(decoder.push(&wire[..split]).expect("push 1"));
        events.extend(decoder.push(&wire[split..]).expect("push 2"));
        assert_eq!(
            events,
            vec![SseEvent::Data("{\"a\":1}".to_string()), SseEvent::Done],
            "split at {split}"
        );
    }
}

#[test]
fn decoder_accepts_crlf_line_ends() {
    let mut decoder = SseDecoder::new();
    let events = decoder
        .push(b"data: {\"a\":1}\r\n\r\ndata: [DONE]\r\n\r\n")
        .expect("push");
    assert_eq!(events, vec![SseEvent::Data("{\"a\":1}".to_string()), SseEvent::Done]);
}

#[test]
fn decoder_ignores_the_ping_comment() {
    let mut decoder = SseDecoder::new();
    let ping = decoder.push(b":\n\n").expect("ping");
    assert!(ping.is_empty(), "the ping yields no events");
    let events = decoder.push(b"data: x\n\n:\n\ndata: [DONE]\n\n").expect("push");
    assert_eq!(events, vec![SseEvent::Data("x".to_string()), SseEvent::Done]);
}

#[test]
fn decoder_joins_multiline_data_and_ignores_other_fields() {
    let mut decoder = SseDecoder::new();
    let events = decoder
        .push(b"event: message\nid: 7\ndata: one\ndata: two\n\n")
        .expect("push");
    assert_eq!(events, vec![SseEvent::Data("one\ntwo".to_string())]);
}

#[test]
fn decoder_splits_a_field_colon_without_space() {
    let mut decoder = SseDecoder::new();
    let events = decoder.push(b"data:{\"a\":1}\n\n").expect("push");
    assert_eq!(events, vec![SseEvent::Data("{\"a\":1}".to_string())]);
}

#[test]
fn decoder_strips_a_leading_bom() {
    let mut decoder = SseDecoder::new();
    let events = decoder.push(b"\xef\xbb\xbfdata: {\"a\":1}\n\n").expect("push");
    assert_eq!(events, vec![SseEvent::Data("{\"a\":1}".to_string())]);
    let events = decoder.push(b"data: [DONE]\n\n").expect("push");
    assert_eq!(events, vec![SseEvent::Done], "only the first line can carry it");
}

#[test]
fn decoder_dispatches_an_empty_data_field() {
    // A `data` field with no value (with or without the colon) is still a data
    // field, so the blank line dispatches an event with empty data; a line that
    // is not a data field does not.
    let mut decoder = SseDecoder::new();
    let events = decoder.push(b"event: message\n\n").expect("no data, no event");
    assert!(events.is_empty(), "a non-data field dispatches nothing");
    let events = decoder.push(b"data\n\n").expect("data with no colon");
    assert_eq!(events, vec![SseEvent::Data(String::new())]);
    let events = decoder.push(b"data:\n\n").expect("data with an empty value");
    assert_eq!(events, vec![SseEvent::Data(String::new())]);
    let events = decoder.push(b"data:\ndata: x\n\n").expect("empty then text");
    assert_eq!(events, vec![SseEvent::Data("\nx".to_string())]);
}

#[test]
fn decoder_bounds_an_incomplete_line_at_16_mib() {
    let mut decoder = SseDecoder::new();
    let chunk = vec![b'x'; 8 * 1024 * 1024];
    decoder.push(&chunk).expect("8 MiB, no newline yet");
    decoder.push(&chunk).expect("16 MiB, still at the bound");
    let err = decoder.push(b"y").expect_err("one byte past 16 MiB without a line end");
    assert!(
        matches!(&err, EngineError::Failed { kind, .. } if kind == "stream"),
        "{err:?}"
    );
}

// -------------------------------------------------------------- parse_chunk

fn sse_fixture_lines(rel: &str) -> Vec<String> {
    let resp = fixture(rel);
    let text = String::from_utf8_lossy(&resp.body).into_owned();
    text.split("\n\n")
        .map(str::trim)
        .filter(|e| !e.is_empty() && !e.starts_with(':'))
        .map(|e| {
            e.strip_prefix("data: ")
                .or_else(|| e.strip_prefix("data:"))
                .expect("data line")
        })
        .filter(|d| *d != "[DONE]")
        .map(str::to_string)
        .collect()
}

#[test]
fn parse_chunk_of_every_engine_ok_stream() {
    for (dir, want_timings) in [("llama_server", Some((35.2, 48.7))), ("vllm", None), ("sglang", None)] {
        let mut content = String::new();
        let mut finish = None;
        let mut usage = None;
        let mut timings = None;
        for line in sse_fixture_lines(&format!("{dir}/chat_stream_ok.sse")) {
            let chunk = parse_chunk(&line).unwrap_or_else(|e| panic!("{dir}: {line}: {e}"));
            content.push_str(&chunk.delta.content);
            if let Some(f) = chunk.finish {
                finish = Some(f);
            }
            if let Some(u) = chunk.usage {
                usage = Some(u);
            }
            if let Some(t) = chunk.timings {
                timings = Some(t);
            }
        }
        assert_eq!(content, "Hello!", "{dir}: the content concatenates");
        assert_eq!(finish, Some(FinishReason::Stop), "{dir}: finish");
        assert_eq!(
            usage,
            Some(Usage {
                prompt_tokens: 12,
                completion_tokens: 4,
                cached_tokens: 0
            }),
            "{dir}: usage"
        );
        match (want_timings, timings) {
            (Some((p, g)), Some(t)) => {
                assert_eq!(
                    t,
                    Timings {
                        prompt_ms: p,
                        generate_ms: g
                    },
                    "{dir}: llama timings"
                );
            }
            (None, None) => {}
            _ => panic!("{dir}: timings {timings:?}"),
        }
    }
}

#[test]
fn parse_chunk_of_every_engine_error_shape() {
    let want = [
        (
            "llama_server",
            Some(500u16),
            "server_error",
            "failed to decode: an internal error occurred",
        ),
        (
            "vllm",
            Some(400),
            "BadRequestError",
            "1 validation error: 'messages' Field required",
        ),
        (
            "sglang",
            Some(400),
            "BadRequestError",
            "1 validation error: 'messages' Field required",
        ),
    ];
    for (dir, status, kind, message) in want {
        let lines = sse_fixture_lines(&format!("{dir}/chat_stream_error_mid.sse"));
        let err_line = lines.iter().find(|l| l.contains("error")).expect("the error event");
        let err = parse_chunk(err_line).expect_err("an error event is an error");
        let EngineError::Failed {
            status: got_status,
            kind: got_kind,
            message: got_message,
        } = &err
        else {
            panic!("{dir}: not a Failed: {err:?}");
        };
        assert_eq!(*got_status, status, "{dir}: status");
        assert_eq!(got_kind, kind, "{dir}: kind");
        assert_eq!(got_message, message, "{dir}: message");
    }
}

#[test]
fn parse_chunk_usage_null_is_no_usage() {
    let chunk = parse_chunk(r#"{"choices":[{"index":0,"delta":{"content":"x"},"finish_reason":null}],"usage":null}"#)
        .expect("usage null parses");
    assert_eq!(chunk.usage, None);
    assert_eq!(chunk.delta.content, "x");
}

#[test]
fn parse_chunk_usage_only_chunk_is_valid() {
    let chunk = parse_chunk(
        r#"{"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3,
           "prompt_tokens_details":{"cached_tokens":1}}}"#,
    )
    .expect("usage-only chunk");
    assert_eq!(chunk.delta, Delta::default());
    assert_eq!(
        chunk.usage,
        Some(Usage {
            prompt_tokens: 1,
            completion_tokens: 2,
            cached_tokens: 1
        })
    );
}

#[test]
fn parse_chunk_malformed_json_is_a_failed() {
    let err = parse_chunk("{oops").expect_err("malformed");
    let EngineError::Failed { status, kind, message } = err else {
        panic!("not a Failed: {err:?}");
    };
    assert_eq!(status, None);
    assert_eq!(kind, "stream");
    assert!(message.contains("malformed"), "{message}");
    let err = parse_chunk("3").expect_err("not an object");
    assert!(matches!(err, EngineError::Failed { .. }));
}

#[test]
fn parse_chunk_tool_calls_and_logprobs() {
    let chunk = parse_chunk(
        r#"{"choices":[{"index":0,"delta":{
             "tool_calls":[{"index":1,"id":"c1","function":{"name":"f","arguments":"{\"a\""}}]},
           "logprobs":{"content":[
             {"id":7,"token":"a","logprob":-0.5,"bytes":[97],"top_logprobs":[
               {"id":7,"token":"a","logprob":-0.5,"bytes":[97]},
               {"id":9,"token":"b","logprob":-1.5,"bytes":[98]}]},
             {"token":"b","logprob":-1.5,"bytes":[98],"top_logprobs":[
               {"token":"b","bytes":[98],"logprob":-1.5,"top_logprobs":[]}]}]}}],
         "usage":null}"#,
    )
    .expect("tool-call and logprob chunk");
    assert_eq!(
        chunk.delta.tool_calls,
        vec![ToolCallDelta {
            index: 1,
            id: Some("c1".to_string()),
            name: Some("f".to_string()),
            arguments: "{\"a\"".to_string(),
        }]
    );
    // llama.cpp names the sampled token's id `id`; the second entry is
    // `SGLang`'s id-less shape and is skipped rather than answered with the top
    // candidate's id (which is the sampled token only by luck).
    assert_eq!(
        chunk.delta.logprobs,
        vec![TokenLogprob {
            token: 7,
            logprob: -0.5
        }]
    );
}

#[test]
fn parse_chunk_finish_words() {
    let finish = |word: &str| {
        parse_chunk(&format!(
            r#"{{"choices":[{{"index":0,"delta":{{}},"finish_reason":"{word}"}}]}}"#
        ))
        .expect("chunk")
        .finish
    };
    assert_eq!(finish("stop"), Some(FinishReason::Stop));
    assert_eq!(finish("length"), Some(FinishReason::Length));
    assert_eq!(finish("tool_calls"), Some(FinishReason::ToolCalls));
    assert_eq!(finish("content_filter"), Some(FinishReason::Stop));
    assert_eq!(finish("function_call"), Some(FinishReason::ToolCalls));
    assert_eq!(finish("whatever"), Some(FinishReason::Error));
}

#[test]
fn http_error_maps_the_first_error_fixture() {
    let resp = fixture("llama_server/chat_first_error.resp");
    let err = http_error(resp.status, &resp.body);
    let EngineError::Failed { status, kind, message } = err else {
        panic!("not a Failed: {err:?}");
    };
    assert_eq!(status, Some(500));
    assert_eq!(kind, "server_error");
    assert_eq!(message, "unable to process the prompt: decoding failed");
}

#[test]
fn http_error_falls_back_to_status_and_text_truncated() {
    let err = http_error(503, b"engine is loading");
    let EngineError::Failed { status, kind, message } = err else {
        panic!("not a Failed: {err:?}");
    };
    assert_eq!(status, Some(503));
    assert_eq!(kind, "http_error");
    assert!(message.contains("503") && message.contains("engine is loading"));
    let big = vec![b'x'; 5000];
    let EngineError::Failed { message, .. } = http_error(500, &big) else {
        panic!("not a Failed");
    };
    assert!(message.contains("(truncated)"), "{message}");
    assert!(message.len() < 5000, "the body text is bounded");
}

#[test]
fn http_error_reads_an_unwrapped_body_and_keeps_the_status() {
    // SGLang answers a refusal with the error object itself, no "error"
    // wrapper (`serving_base.py` L200-216).
    let err = http_error(
        400,
        br#"{"object":"error","message":"no such model","type":"BadRequestError","param":null,"code":400}"#,
    );
    let EngineError::Failed { status, kind, message } = err else {
        panic!("not a Failed: {err:?}");
    };
    assert_eq!(status, Some(400));
    assert_eq!(kind, "BadRequestError");
    assert_eq!(message, "no such model");
    // An error object with no numeric code keeps the HTTP status.
    let err = http_error(503, br#"{"error":{"message":"busy","type":"server_error"}}"#);
    let EngineError::Failed { status, kind, message } = err else {
        panic!("not a Failed: {err:?}");
    };
    assert_eq!(status, Some(503), "the HTTP status stands in for no code");
    assert_eq!(kind, "server_error");
    assert_eq!(message, "busy");
}

// ------------------------------------------------------------------ forward

async fn collect_until_terminal(stream: &mut flowtilla_engine::generate::GenStream) -> Vec<GenEvent> {
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        let terminal = matches!(event, GenEvent::Done { .. } | GenEvent::Error(_));
        events.push(event);
        if terminal {
            break;
        }
    }
    events
}

fn content_of(events: &[GenEvent]) -> String {
    events
        .iter()
        .map(|e| match e {
            GenEvent::Delta(d) => d.content.clone(),
            GenEvent::Done { .. } | GenEvent::Error(_) => String::new(),
        })
        .collect()
}

fn addr(port: u16) -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], port))
}

/// A head bound wide enough that no test below waits on it: only the
/// head-bound tests pass a short one.
const EAGER_HEAD: Duration = Duration::from_secs(30);

fn spawn_forward(
    port: u16,
    req: &flowtilla_engine::generate::GenRequest,
    producer: flowtilla_engine::generate::Producer,
    stall: Duration,
    head: Duration,
) -> tokio::task::JoinHandle<()> {
    let req = std::sync::Arc::new(req.clone());
    tokio::spawn(async move {
        forward(addr(port), "m", &req, producer, stall, head).await;
    })
}

#[tokio::test]
async fn forward_streams_each_engines_ok_stream() {
    let run = async {
        for (dir, want_timings) in [("llama_server", true), ("vllm", false), ("sglang", false)] {
            let resp = fixture(&format!("{dir}/chat_stream_ok.sse"));
            let f = start(vec![Route::post("/v1/chat/completions", vec![sse_steps(&resp)])]);
            let (mut stream, producer) = channel();
            let req = chat_req();
            let h = spawn_forward(f.port, &req, producer, Duration::from_secs(5), EAGER_HEAD);
            let events = collect_until_terminal(&mut stream).await;
            h.await.expect("forward returns");
            assert_eq!(content_of(&events), "Hello!", "{dir}: deltas in order");
            let last = events.last().expect("a terminal event");
            match last {
                GenEvent::Done {
                    finish_reason,
                    usage,
                    timings,
                } => {
                    assert_eq!(*finish_reason, FinishReason::Stop, "{dir}: finish");
                    assert_eq!(
                        *usage,
                        Usage {
                            prompt_tokens: 12,
                            completion_tokens: 4,
                            cached_tokens: 0
                        },
                        "{dir}: usage"
                    );
                    if want_timings {
                        assert_eq!(
                            *timings,
                            Timings {
                                prompt_ms: 35.2,
                                generate_ms: 48.7
                            },
                            "{dir}: llama timings"
                        );
                    } else {
                        assert_eq!(*timings, Timings::default(), "{dir}: no timings");
                    }
                }
                GenEvent::Error(e) => panic!("{dir}: errored: {e}"),
                GenEvent::Delta(_) => panic!("delta last"),
            }
            assert!(stream.wait_ended(Duration::from_secs(1)).await, "{dir}: ended");
            // The recorded POST is the child_chat_body JSON with the JSON
            // headers.
            let (path, body) = child_chat_body("m", &req).expect("valid body");
            let seen = f.requests();
            assert_eq!(seen.len(), 1, "{dir}: one request");
            assert_eq!(seen[0].method, "POST");
            assert_eq!(seen[0].path, path);
            assert!(seen[0].query.is_empty(), "{dir}: no query string");
            let got: Value = serde_json::from_slice(&seen[0].body).expect("recorded body is JSON");
            let want: Value = serde_json::from_str(&body).expect("built body is JSON");
            assert_eq!(got, want, "{dir}: the recorded POST body");
            assert!(
                seen[0]
                    .headers
                    .contains(&("content-type".to_string(), "application/json".to_string())),
                "{dir}: content type: {:?}",
                seen[0].headers
            );
            assert!(
                seen[0]
                    .headers
                    .contains(&("accept".to_string(), "text/event-stream".to_string())),
                "{dir}: accept: {:?}",
                seen[0].headers
            );
        }
    };
    bounded(run).await;
}

#[tokio::test]
async fn forward_reports_a_mid_stream_error() {
    let run = async {
        for (dir, kind, message) in [
            (
                "llama_server",
                "server_error",
                "failed to decode: an internal error occurred",
            ),
            (
                "vllm",
                "BadRequestError",
                "1 validation error: 'messages' Field required",
            ),
            (
                "sglang",
                "BadRequestError",
                "1 validation error: 'messages' Field required",
            ),
        ] {
            let resp = fixture(&format!("{dir}/chat_stream_error_mid.sse"));
            let f = start(vec![Route::post("/v1/chat/completions", vec![sse_steps(&resp)])]);
            let (mut stream, producer) = channel();
            let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_secs(5), EAGER_HEAD);
            let events = collect_until_terminal(&mut stream).await;
            h.await.expect("forward returns");
            assert_eq!(content_of(&events), "Hello", "{dir}: the deltas before the error");
            match events.last().expect("a terminal event") {
                GenEvent::Error(EngineError::Failed {
                    status,
                    kind: k,
                    message: m,
                }) => {
                    assert_eq!(*status, Some(if kind == "server_error" { 500 } else { 400 }));
                    assert_eq!(k, kind, "{dir}: kind");
                    assert_eq!(m, message, "{dir}: the fixture's message");
                }
                GenEvent::Error(other) => panic!("{dir}: wrong error: {other:?}"),
                last @ (GenEvent::Delta(_) | GenEvent::Done { .. }) => {
                    panic!("{dir}: not an error end: {last:?}")
                }
            }
            assert!(stream.wait_ended(Duration::from_secs(1)).await, "{dir}: ended");
        }
    };
    bounded(run).await;
}

#[tokio::test]
async fn forward_ignores_the_llama_ping() {
    let run = async {
        let resp = fixture("llama_server/chat_stream_ping.sse");
        let f = start(vec![Route::post("/v1/chat/completions", vec![sse_steps(&resp)])]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_secs(5), EAGER_HEAD);
        let events = collect_until_terminal(&mut stream).await;
        h.await.expect("forward returns");
        assert_eq!(content_of(&events), "Hello", "the ping is not content");
        assert!(
            matches!(
                events.last(),
                Some(GenEvent::Done {
                    finish_reason: FinishReason::Stop,
                    ..
                })
            ),
            "done after the ping: {:?}",
            events.last()
        );
        drop(f);
    };
    bounded(run).await;
}

#[tokio::test]
async fn forward_reports_a_first_error_response() {
    let run = async {
        let resp = fixture("llama_server/chat_first_error.resp");
        let f = start(vec![
            Route::post("/v1/chat/completions", vec![vec![Step::Send(resp)]]),
            // The real engine also answers GET /health; this request never
            // asks it, the route is only here to show the fake routes it.
            Route::get(
                "/health",
                vec![vec![Step::Send(fixture("llama_server/health_ok.resp"))]],
            ),
        ]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_secs(2), EAGER_HEAD);
        let events = collect_until_terminal(&mut stream).await;
        h.await.expect("forward returns");
        assert_eq!(events.len(), 1, "no delta before the error");
        match &events[0] {
            GenEvent::Error(EngineError::Failed { status, kind, message }) => {
                assert_eq!(*status, Some(500), "the engine's status");
                assert_eq!(kind, "server_error");
                assert_eq!(message, "unable to process the prompt: decoding failed");
            }
            GenEvent::Error(other) => panic!("wrong error: {other:?}"),
            other @ (GenEvent::Delta(_) | GenEvent::Done { .. }) => {
                panic!("not an error: {other:?}")
            }
        }
        assert!(stream.wait_ended(Duration::from_secs(1)).await);
    };
    bounded(run).await;
}

#[tokio::test]
async fn forward_stalls_out() {
    let run = async {
        let steps = vec![
            Step::SseHead(200),
            Step::Chunk(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n".to_vec()),
            Step::Stall(Duration::from_secs(3)),
        ];
        let f = start(vec![Route::post("/v1/chat/completions", vec![steps])]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_millis(300), EAGER_HEAD);
        let events = collect_until_terminal(&mut stream).await;
        tokio::time::timeout(Duration::from_secs(1), h)
            .await
            .expect("forward returns within 1 s")
            .expect("no panic");
        assert_eq!(content_of(&events), "a", "the delta before the stall");
        match events.last().expect("a terminal event") {
            GenEvent::Error(EngineError::TimedOut { op, after_s }) => {
                assert_eq!(*op, "stream");
                assert_eq!(*after_s, 0, "300 ms is 0 whole seconds");
            }
            GenEvent::Error(other) => panic!("not a timeout: {other:?}"),
            other @ (GenEvent::Delta(_) | GenEvent::Done { .. }) => {
                panic!("not a timeout: {other:?}")
            }
        }
    };
    bounded(run).await;
}

#[tokio::test]
async fn forward_long_reply_within_the_per_frame_bound() {
    let run = async {
        // The stall is one frame's bound, not the reply's: 8 frames 100 ms
        // apart make a 800 ms reply, and no single frame takes 300 ms.
        let mut steps = vec![Step::SseHead(200)];
        for i in 0..8 {
            steps.push(Step::Stall(Duration::from_millis(100)));
            steps.push(Step::Chunk(
                format!("data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{i}\"}}}}]}}\n\n").into_bytes(),
            ));
        }
        steps.push(Step::Chunk(b"data: [DONE]\n\n".to_vec()));
        let f = start(vec![Route::post("/v1/chat/completions", vec![steps])]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_millis(300), EAGER_HEAD);
        let events = collect_until_terminal(&mut stream).await;
        h.await.expect("forward returns");
        assert_eq!(content_of(&events), "01234567", "every delta of the slow reply");
        assert!(
            matches!(
                events.last(),
                Some(GenEvent::Done {
                    finish_reason: FinishReason::Stop,
                    ..
                })
            ),
            "the reply ends done: {:?}",
            events.last()
        );
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
    };
    bounded(run).await;
}

#[tokio::test]
async fn forward_a_disconnect_is_an_early_end() {
    let run = async {
        let steps = vec![
            Step::SseHead(200),
            Step::Chunk(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n".to_vec()),
            Step::Close,
        ];
        let f = start(vec![Route::post("/v1/chat/completions", vec![steps])]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_secs(5), EAGER_HEAD);
        let events = collect_until_terminal(&mut stream).await;
        h.await.expect("forward returns");
        assert_eq!(content_of(&events), "a", "the delta before the disconnect");
        match events.last().expect("a terminal event") {
            GenEvent::Error(EngineError::Failed { message, .. }) => {
                assert_eq!(message, "the stream ended before it finished");
            }
            GenEvent::Error(other) => panic!("not an error: {other:?}"),
            other @ (GenEvent::Delta(_) | GenEvent::Done { .. }) => {
                panic!("not an error: {other:?}")
            }
        }
    };
    bounded(run).await;
}

#[tokio::test]
async fn forward_a_kill_mid_stream_is_an_early_end() {
    let run = async {
        let steps = vec![
            Step::SseHead(200),
            Step::Chunk(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n".to_vec()),
            Step::Stall(Duration::from_secs(10)),
        ];
        let f = start(vec![Route::post("/v1/chat/completions", vec![steps])]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_secs(30), EAGER_HEAD);
        let first = stream.next().await.expect("the first delta");
        assert!(matches!(&first, GenEvent::Delta(d) if d.content == "a"));
        f.kill(); // the engine process died: every socket is cut.
        let started = std::time::Instant::now();
        let events = collect_until_terminal(&mut stream).await;
        tokio::time::timeout(Duration::from_secs(1), h)
            .await
            .expect("forward returns within 1 s of the kill")
            .expect("no panic");
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(
            matches!(
                events.last(),
                Some(GenEvent::Error(EngineError::Failed { message, .. }))
                    if message == "the stream ended before it finished"
            ),
            "the kill ends the stream: {:?}",
            events.last()
        );
    };
    bounded(run).await;
}

#[tokio::test]
async fn forward_cancel_mid_stall_returns_fast() {
    let run = async {
        let steps = vec![
            Step::SseHead(200),
            Step::Chunk(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n".to_vec()),
            Step::Stall(Duration::from_secs(2)),
            Step::Chunk(b"data: [DONE]\n\n".to_vec()),
        ];
        let f = start(vec![Route::post("/v1/chat/completions", vec![steps])]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_secs(30), EAGER_HEAD);
        let first = stream.next().await.expect("the first delta");
        assert!(matches!(&first, GenEvent::Delta(d) if d.content == "a"));
        stream.cancel();
        let started = std::time::Instant::now();
        tokio::time::timeout(Duration::from_millis(200), h)
            .await
            .expect("forward returned within 200 ms of the cancel")
            .expect("no panic");
        assert!(started.elapsed() < Duration::from_millis(200));
        // The cancel is reported as an end: the stream's last event is the
        // engine's own `Done{Cancel}`, and the request is released.
        let events = collect_until_terminal(&mut stream).await;
        assert!(
            matches!(
                events.last(),
                Some(GenEvent::Done {
                    finish_reason: FinishReason::Cancel,
                    ..
                })
            ),
            "the cancel ends the stream: {:?}",
            events.last()
        );
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
        // The fake sees the request it was answering; its proof that the
        // connection is gone is that `forward` returned at all: dropping the
        // connection is what ends the request. The fake exposes no failed
        // write, so the return time above is the observable proof, and the
        // fake cannot record anything after (its next Chunk write to the
        // dropped socket fails on the fake's side, unseen here).
        let seen = f.requests();
        assert_eq!(seen.len(), 1, "the fake logged the POST");
        assert_eq!(seen[0].method, "POST");
        assert_eq!(seen[0].path, "/v1/chat/completions");
    };
    bounded(run).await;
}

/// The fake holds the response headers while a `Stall` step runs before its
/// `SseHead`, which is what llama.cpp does while it processes the prompt: its
/// stream route awaits the first result before it starts the stream
/// (`tools/server/server-context.cpp` L5474-5489), so `send_request` is the
/// wait a long prefill (or a dead engine) is spent in.
fn head_holding_steps() -> Vec<Step> {
    vec![
        Step::Stall(Duration::from_secs(3)),
        Step::SseHead(200),
        Step::Chunk(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n".to_vec()),
        Step::Chunk(b"data: [DONE]\n\n".to_vec()),
    ]
}

#[tokio::test]
async fn forward_cancel_before_the_head_returns_fast() {
    let run = async {
        let f = start(vec![Route::post("/v1/chat/completions", vec![head_holding_steps()])]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(
            f.port,
            &chat_req(),
            producer,
            Duration::from_secs(30),
            Duration::from_secs(30),
        );
        // The request is with the fake, whose headers are still held back.
        tokio::time::sleep(Duration::from_millis(200)).await;
        stream.cancel();
        let started = std::time::Instant::now();
        tokio::time::timeout(Duration::from_millis(300), h)
            .await
            .expect("forward returned within 300 ms of the cancel")
            .expect("no panic");
        assert!(
            started.elapsed() < Duration::from_millis(300),
            "the wait for the headers is cancellable"
        );
        let events = collect_until_terminal(&mut stream).await;
        assert!(
            matches!(
                events.last(),
                Some(GenEvent::Done {
                    finish_reason: FinishReason::Cancel,
                    ..
                })
            ),
            "the cancel before the head ends the stream too: {:?}",
            events.last()
        );
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
        let seen = f.requests();
        assert_eq!(seen.len(), 1, "the fake logged the POST it never answered");
    };
    bounded(run).await;
}

#[tokio::test]
async fn forward_head_bound_is_a_first_token_timeout() {
    let run = async {
        let f = start(vec![Route::post("/v1/chat/completions", vec![head_holding_steps()])]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(
            f.port,
            &chat_req(),
            producer,
            Duration::from_secs(30),
            Duration::from_millis(300),
        );
        let started = std::time::Instant::now();
        let events = collect_until_terminal(&mut stream).await;
        tokio::time::timeout(Duration::from_secs(1), h)
            .await
            .expect("forward returns within 1 s of the head bound")
            .expect("no panic");
        assert!(started.elapsed() < Duration::from_secs(1));
        assert_eq!(events.len(), 1, "nothing before the headers");
        match &events[0] {
            GenEvent::Error(EngineError::TimedOut { op, after_s }) => {
                assert_eq!(*op, "first_token");
                assert_eq!(*after_s, 0, "300 ms is 0 whole seconds");
            }
            other @ (GenEvent::Error(_) | GenEvent::Delta(_) | GenEvent::Done { .. }) => {
                panic!("not a first_token timeout: {other:?}")
            }
        }
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
    };
    bounded(run).await;
}

#[tokio::test]
async fn forward_cancel_is_checked_between_fast_frames() {
    let run = async {
        // A stream that answers faster than the cancel poll period must not
        // starve the check: the tick is one interval, not a sleep restarted by
        // every frame. 40 frames 10 ms apart (well under the 64-slot channel,
        // so it is the cancel and not a full channel that ends this).
        let mut steps = vec![Step::SseHead(200)];
        for _ in 0..40 {
            steps.push(Step::Stall(Duration::from_millis(10)));
            steps.push(Step::Chunk(
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n".to_vec(),
            ));
        }
        steps.push(Step::Chunk(b"data: [DONE]\n\n".to_vec()));
        let f = start(vec![Route::post("/v1/chat/completions", vec![steps])]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_secs(30), EAGER_HEAD);
        let first = stream.next().await.expect("the first delta");
        assert!(matches!(&first, GenEvent::Delta(d) if d.content == "a"));
        stream.cancel();
        let started = std::time::Instant::now();
        tokio::time::timeout(Duration::from_millis(200), h)
            .await
            .expect("forward returns within 200 ms of the cancel, however fast the frames come")
            .expect("no panic");
        assert!(
            started.elapsed() < Duration::from_millis(200),
            "the cancel poll runs between fast frames"
        );
        let events = collect_until_terminal(&mut stream).await;
        assert!(
            matches!(
                events.last(),
                Some(GenEvent::Done {
                    finish_reason: FinishReason::Cancel,
                    ..
                })
            ),
            "the cancel ends the stream: {:?}",
            events.last()
        );
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
    };
    bounded(run).await;
}
