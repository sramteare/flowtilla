#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use flowtilla_api::responses::assembler::{Assembler, Start};
use flowtilla_engine::generate::{
    ChannelEntry, Delta, FinishReason, LogprobAlt, LogprobEntry, LpChannel, ToolCallDelta, Usage,
};
use serde_json::{Map, Value};

const GOLDEN: &str = include_str!("data/logprobs/responses.json");

fn cases() -> Vec<Value> {
    let parsed: Value = serde_json::from_str(GOLDEN).expect("parse the Responses logprobs goldens");
    parsed["cases"]
        .as_array()
        .expect("the goldens hold a cases array")
        .clone()
}

fn id_source() -> impl FnMut(&str) -> String {
    let mut n = 0u32;
    move |prefix: &str| {
        let id = format!("{prefix}_{n:032x}");
        n += 1;
        id
    }
}

fn count(value: &Value, what: &str) -> u32 {
    let n = value.as_u64().unwrap_or_else(|| panic!("`{what}` is a number"));
    u32::try_from(n).unwrap_or_else(|_| panic!("`{what}` fits a u32"))
}

fn bytes_of(value: &Value) -> Vec<u8> {
    value
        .as_array()
        .expect("bytes is an array")
        .iter()
        .map(|byte| {
            let n = count(byte, "a byte");
            u8::try_from(n).expect("a byte fits a u8")
        })
        .collect()
}

fn entry_of(value: &Value) -> LogprobEntry {
    LogprobEntry {
        token: value["token"].as_str().expect("entry token").to_string(),
        logprob: value["logprob"].as_f64().expect("entry logprob"),
        bytes: bytes_of(&value["bytes"]),
        top_logprobs: value["top_logprobs"]
            .as_array()
            .expect("top_logprobs is an array")
            .iter()
            .map(|alt| LogprobAlt {
                token: alt["token"].as_str().expect("alternative token").to_string(),
                logprob: alt["logprob"].as_f64().expect("alternative logprob"),
                bytes: bytes_of(&alt["bytes"]),
            })
            .collect(),
    }
}

fn delta_of(value: &Value) -> Delta {
    let tool_calls = value["tool_calls"]
        .as_array()
        .map(|calls| {
            calls
                .iter()
                .map(|call| ToolCallDelta {
                    index: count(&call["index"], "a call index"),
                    id: call["id"].as_str().map(str::to_string),
                    name: call["name"].as_str().map(str::to_string),
                    arguments: call["arguments"].as_str().unwrap_or("").to_string(),
                })
                .collect()
        })
        .unwrap_or_default();
    let lp = value["lp"]
        .as_array()
        .expect("lp is an array")
        .iter()
        .map(|entry| {
            let channel = match entry["channel"].as_str().expect("lp channel") {
                "content" => LpChannel::Content,
                "reasoning" => LpChannel::Reasoning,
                "tool" => LpChannel::Tool(count(&entry["index"], "a tool lp index")),
                other => panic!("unknown lp channel {other}"),
            };
            ChannelEntry {
                channel,
                entry: entry_of(&entry["entry"]),
            }
        })
        .collect();
    Delta {
        content: value["content"].as_str().unwrap_or("").to_string(),
        reasoning: value["reasoning"].as_str().unwrap_or("").to_string(),
        tool_calls,
        lp,
        ..Delta::default()
    }
}

fn run(case: &Value) -> (Vec<(String, String)>, String) {
    let request: Map<String, Value> =
        serde_json::from_value(case["request"].clone()).expect("request is a JSON object");
    let want_lp = case["want_lp"].as_bool().expect("want_lp is a boolean");
    let mut asm = Assembler::new(
        Start {
            req: &request,
            model: "basalt",
            prompt_tokens: 3,
            names: vec![],
            encrypted: false,
            id: "resp_test".into(),
            created_at: 1_700_000_000,
            want_lp,
        },
        id_source(),
    );
    let mut events = asm.start();
    let deltas = case["deltas"].as_array().expect("deltas is an array");
    for delta in deltas {
        events.extend(asm.delta(&delta_of(delta)));
    }
    let any_tool_calls = deltas
        .iter()
        .any(|delta| delta["tool_calls"].as_array().is_some_and(|calls| !calls.is_empty()));
    let reason = match case["done"]["finish"].as_str().expect("done.finish") {
        "length" => FinishReason::Length,
        "stop" if any_tool_calls => FinishReason::ToolCalls,
        "stop" => FinishReason::Stop,
        other => panic!("unknown finish {other}"),
    };
    events.extend(asm.finish(
        reason,
        Usage {
            prompt_tokens: 3,
            completion_tokens: count(&case["done"]["completion_tokens"], "completion tokens"),
            cached_tokens: 0,
            ..Usage::default()
        },
        0,
        1_700_000_000,
    ));
    let events = events
        .iter()
        .map(|event| (event.kind.to_string(), event.data.clone()))
        .collect();
    (events, asm.snapshot())
}

fn golden_events(case: &Value) -> Vec<(String, String)> {
    case["events"]
        .as_array()
        .expect("events is an array")
        .iter()
        .map(|event| {
            (
                event[0].as_str().expect("event type").to_string(),
                event[1].as_str().expect("event data").to_string(),
            )
        })
        .collect()
}

#[test]
fn responses_events_match_python() {
    for case in cases() {
        let name = case["name"].as_str().expect("case name");
        let (events, snapshot) = run(&case);
        let golden = golden_events(&case);
        assert_eq!(events.len(), golden.len(), "{name}: event count");
        let mut accepted_call_done = false;
        for (at, (got, want)) in events.iter().zip(&golden).enumerate() {
            assert_eq!(got.0, want.0, "{name}: event {at} type");
            let parsed_want = if name == "streamed_call" && got.0 == "response.output_item.done" {
                Some(serde_json::from_str::<Value>(&want.1).expect("golden event data is JSON"))
            } else {
                None
            };
            let is_call_done = parsed_want
                .as_ref()
                .is_some_and(|event| event["item"]["type"] == "function_call");
            if !is_call_done {
                assert_eq!(got.1, want.1, "{name}: event {at} data");
                continue;
            }
            // IR-5: `serve/api/responses.py::Assembler.finish` adds these entries after close.
            assert!(!accepted_call_done, "{name}: multiple call done events");
            accepted_call_done = true;
            let got_event: Value = serde_json::from_str(&got.1).expect("Rust event data is JSON");
            let want_event = parsed_want.expect("golden event data");
            let mut got_fields = got_event.clone();
            let mut want_fields = want_event.clone();
            got_fields["item"]
                .as_object_mut()
                .expect("Rust item is an object")
                .remove("logprobs");
            want_fields["item"]
                .as_object_mut()
                .expect("Python item is an object")
                .remove("logprobs");
            assert_eq!(got_fields, want_fields, "{name}: event {at} data except item.logprobs");
            let got_lps = got_event["item"]["logprobs"]
                .as_array()
                .expect("Rust item logprobs is an array");
            let want_lps = want_event["item"]["logprobs"]
                .as_array()
                .expect("Python item logprobs is an array");
            assert!(
                got_lps.len() >= want_lps.len(),
                "{name}: event {at} Rust logprobs are shorter"
            );
            assert_eq!(
                &got_lps[..want_lps.len()],
                want_lps.as_slice(),
                "{name}: event {at} logprobs prefix"
            );
            let collected: Value = serde_json::from_str(&snapshot).expect("collected body is JSON");
            let collected_call = collected["output"]
                .as_array()
                .expect("collected output is an array")
                .iter()
                .find(|item| item["type"] == "function_call")
                .expect("collected function call item");
            let collected_lps = collected_call["logprobs"]
                .as_array()
                .expect("collected item logprobs is an array");
            assert!(
                collected_lps.len() >= want_lps.len(),
                "{name}: collected logprobs are shorter"
            );
            assert_eq!(
                &collected_lps[..want_lps.len()],
                want_lps.as_slice(),
                "{name}: collected logprobs prefix"
            );
            assert_eq!(
                &got_lps[want_lps.len()..],
                &collected_lps[want_lps.len()..],
                "{name}: event {at} logprobs tail"
            );
        }
        if name == "streamed_call" {
            assert!(accepted_call_done, "{name}: call done event missing");
        }
    }
}

#[test]
fn responses_collect_matches_python() {
    for case in cases() {
        let name = case["name"].as_str().expect("case name");
        let (_, snapshot) = run(&case);
        assert_eq!(
            snapshot,
            case["collect"].as_str().expect("collect text"),
            "{name}: collected body"
        );
    }
}
