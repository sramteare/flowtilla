use flowtilla_api::anthropic::collect::collect;
use flowtilla_api::anthropic::events::{End, EventWriter, Frame};
use flowtilla_engine::generate::{
    ChannelEntry, Delta, FinishReason, LogprobAlt, LogprobEntry, LpChannel, ToolCallDelta, Usage,
};
use serde_json::Value;

const GOLDEN: &str = include_str!("data/logprobs/anthropic.json");

fn cases() -> Vec<Value> {
    let document: Value = serde_json::from_str(GOLDEN).unwrap_or_else(|error| panic!("invalid golden: {error}"));
    document["cases"]
        .as_array()
        .cloned()
        .unwrap_or_else(|| panic!("the golden has no cases array"))
}

fn text(value: &Value, key: &str) -> String {
    value[key].as_str().unwrap_or_default().to_owned()
}

fn index(value: &Value) -> u32 {
    u32::try_from(value.as_u64().unwrap_or_default()).unwrap_or_default()
}

fn bytes(value: &Value) -> Vec<u8> {
    value
        .as_array()
        .map(|items| {
            items
                .iter()
                .map(|item| u8::try_from(item.as_u64().unwrap_or_default()).unwrap_or_default())
                .collect()
        })
        .unwrap_or_default()
}

fn alt(value: &Value) -> LogprobAlt {
    LogprobAlt {
        token: text(value, "token"),
        logprob: value["logprob"].as_f64().unwrap_or_default(),
        bytes: bytes(&value["bytes"]),
    }
}

fn entry(value: &Value) -> LogprobEntry {
    LogprobEntry {
        token: text(value, "token"),
        logprob: value["logprob"].as_f64().unwrap_or_default(),
        bytes: bytes(&value["bytes"]),
        top_logprobs: value["top_logprobs"]
            .as_array()
            .map(|items| items.iter().map(alt).collect())
            .unwrap_or_default(),
    }
}

fn delta(value: &Value) -> Delta {
    let tool_calls = value["tool_calls"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|tool| ToolCallDelta {
            index: index(&tool["index"]),
            id: tool["id"].as_str().map(str::to_owned),
            name: tool["name"].as_str().map(str::to_owned),
            arguments: text(tool, "arguments"),
        })
        .collect();
    let lp = value["lp"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|item| {
            let channel = match item["channel"].as_str().unwrap_or_default() {
                "reasoning" => LpChannel::Reasoning,
                "content" => LpChannel::Content,
                "tool" => LpChannel::Tool(index(&item["index"])),
                other => panic!("unknown logprobs channel: {other}"),
            };
            ChannelEntry {
                channel,
                entry: entry(&item["entry"]),
            }
        })
        .collect();
    Delta {
        content: text(value, "content"),
        reasoning: text(value, "reasoning"),
        tool_calls,
        lp,
        ..Delta::default()
    }
}

fn frames_of(case: &Value) -> Vec<Frame> {
    let deltas = case["deltas"]
        .as_array()
        .unwrap_or_else(|| panic!("the case has no deltas"));
    let mut writer = EventWriter::new("msg_test".into(), "basalt".into(), Some(3))
        .with_logprobs(case["want_lp"].as_bool().unwrap_or(false));
    let mut frames = writer.opening();
    for value in deltas {
        frames.extend(writer.delta(&delta(value)));
    }
    let calls = writer.calls();
    let refs: Vec<&str> = calls.iter().map(String::as_str).collect();
    let has_tools = deltas
        .iter()
        .any(|value| value["tool_calls"].as_array().is_some_and(|calls| !calls.is_empty()));
    let reason = match case["done"]["finish"].as_str().unwrap_or_default() {
        "length" => FinishReason::Length,
        "stop" if has_tools => FinishReason::ToolCalls,
        "stop" => FinishReason::Stop,
        other => panic!("unknown finish reason: {other}"),
    };
    frames.extend(writer.finish(&End {
        reason,
        usage: Usage {
            prompt_tokens: 3,
            completion_tokens: index(&case["done"]["completion_tokens"]),
            cached_tokens: 0,
            ..Usage::default()
        },
        timings: None,
        stop_sequence: None,
        calls: &refs,
    }));
    frames
}

#[test]
fn anthropic_events_match_python() {
    for case in cases() {
        let name = case["name"].as_str().unwrap_or_default();
        let frames = frames_of(&case);
        let expected = case["events"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: the case has no events"));
        assert_eq!(frames.len(), expected.len(), "{name}: frame count");
        for (index, (frame, expected)) in frames.iter().zip(expected).enumerate() {
            let expected_name = expected[0].as_str().unwrap_or_default();
            let expected_data = expected[1].as_str().unwrap_or_default();
            assert_eq!(frame.event, expected_name, "{name}: event {index} name");
            assert!(
                frame.data == expected_data,
                "{name}: event {index} data mismatch\nactual: {}\nexpected: {}",
                frame.data,
                expected_data
            );
        }
    }
}

#[test]
fn anthropic_collect_matches_python() {
    for case in cases() {
        let name = case["name"].as_str().unwrap_or_default();
        let frames = frames_of(&case);
        let expected = case["collect"].as_str().unwrap_or_default();
        assert_eq!(collect(&frames), expected, "{name}: collected message");
    }
}
