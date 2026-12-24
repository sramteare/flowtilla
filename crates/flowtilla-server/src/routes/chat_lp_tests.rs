#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::super::turn::{End, Format, Meta};
use super::ChatFormat;
use flowtilla_engine::generate::{
    ChannelEntry, Delta, FinishReason, LogprobAlt, LogprobEntry, LpChannel, ToolCallDelta, Usage,
};
use serde_json::Value;
use std::sync::Arc;

fn cases() -> Vec<Value> {
    let root: Value = serde_json::from_str(include_str!("../../tests/data/logprobs/chat.json")).unwrap();
    root["cases"].as_array().unwrap().clone()
}

fn bytes(value: &Value) -> Vec<u8> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|byte| u8::try_from(byte.as_u64().unwrap()).unwrap())
        .collect()
}

fn entry(value: &Value) -> LogprobEntry {
    LogprobEntry {
        token: value["token"].as_str().unwrap().to_string(),
        logprob: value["logprob"].as_f64().unwrap(),
        bytes: bytes(&value["bytes"]),
        top_logprobs: value["top_logprobs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|alternative| LogprobAlt {
                token: alternative["token"].as_str().unwrap().to_string(),
                logprob: alternative["logprob"].as_f64().unwrap(),
                bytes: bytes(&alternative["bytes"]),
            })
            .collect(),
    }
}

fn lp_entries(value: &Value) -> Vec<ChannelEntry> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|value| {
            let channel = match value["channel"].as_str().unwrap() {
                "reasoning" => LpChannel::Reasoning,
                "content" => LpChannel::Content,
                "tool" => LpChannel::Tool(u32::try_from(value["index"].as_u64().unwrap()).unwrap()),
                channel => panic!("unknown logprobs channel {channel}"),
            };
            ChannelEntry {
                channel,
                entry: entry(&value["entry"]),
            }
        })
        .collect()
}

fn tool_calls(value: &Value) -> Vec<ToolCallDelta> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|call| ToolCallDelta {
            index: u32::try_from(call["index"].as_u64().unwrap()).unwrap(),
            id: call["id"].as_str().map(str::to_string),
            name: call["name"].as_str().map(str::to_string),
            arguments: call["arguments"].as_str().unwrap().to_string(),
        })
        .collect()
}

fn parse_delta(value: &Value) -> Delta {
    Delta {
        content: value["content"].as_str().unwrap().to_string(),
        reasoning: value["reasoning"].as_str().unwrap().to_string(),
        tool_calls: tool_calls(&value["tool_calls"]),
        lp: lp_entries(&value["lp"]),
        ..Default::default()
    }
}

fn run_case(case: &Value) -> (Vec<String>, String) {
    let format = ChatFormat {
        include_usage: false,
        stopping: Arc::new(|| false),
        want_lp: case["want_lp"].as_bool().unwrap(),
    };
    let mut writer = format.writer(Meta {
        id: "chatcmpl-test".to_string(),
        model: "basalt".to_string(),
        created: 0,
    });
    let mut frames = writer.opening();
    for golden_delta in case["deltas"].as_array().unwrap() {
        frames.extend(writer.delta(&parse_delta(golden_delta)));
    }
    let done = &case["done"];
    let last_chunk: Value =
        serde_json::from_str(case["chunks"].as_array().unwrap().last().unwrap().as_str().unwrap()).unwrap();
    let finish_reason = match last_chunk["choices"][0]["finish_reason"].as_str().unwrap() {
        "stop" => FinishReason::Stop,
        "length" => FinishReason::Length,
        "tool_calls" => FinishReason::ToolCalls,
        finish => panic!("unknown finish reason {finish}"),
    };
    frames.extend(writer.finish(&End {
        finish_reason,
        usage: Usage {
            prompt_tokens: 3,
            completion_tokens: u32::try_from(done["completion_tokens"].as_u64().unwrap()).unwrap(),
            cached_tokens: 0,
            ..Default::default()
        },
        timings: None,
        stop_sequence: None,
    }));
    let collected = writer.collected();
    (frames, collected)
}

fn expected_frames(case: &Value) -> Vec<String> {
    let mut expected = case["chunks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|chunk| format!("data: {}\n\n", chunk.as_str().unwrap()))
        .collect::<Vec<_>>();
    expected.push("data: [DONE]\n\n".to_string());
    expected
}

#[test]
fn chat_stream_matches_python() {
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        let (frames, _) = run_case(&case);
        let expected = expected_frames(&case);
        let mismatch = frames
            .iter()
            .zip(&expected)
            .position(|(actual, expected)| actual != expected)
            .unwrap_or_else(|| frames.len().min(expected.len()));
        assert_eq!(frames, expected, "case {name} frame {mismatch}");
    }
}

#[test]
fn chat_collect_matches_python() {
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        let (_, collected) = run_case(&case);
        assert_eq!(collected, case["collect"].as_str().unwrap(), "case {name}");
    }
}
