use std::collections::BTreeMap;

use flowtilla_engine::generate::{LogprobAlt, LogprobEntry};
use flowtilla_engine::logprob_json::{entry_json, part_json};
use serde_json::Value;

fn required<T>(value: Option<T>) -> T {
    match value {
        Some(value) => value,
        None => panic!("missing golden value"),
    }
}

fn ok<T, E: std::fmt::Debug>(value: Result<T, E>) -> T {
    match value {
        Ok(value) => value,
        Err(error) => panic!("golden error: {error:?}"),
    }
}

fn bytes(value: &Value) -> Vec<u8> {
    required(value.as_array())
        .iter()
        .map(|byte| ok(u8::try_from(required(byte.as_u64()))))
        .collect()
}

fn parse_alt(value: &Value) -> LogprobAlt {
    LogprobAlt {
        token: required(value["token"].as_str()).to_string(),
        logprob: required(value["logprob"].as_f64()),
        bytes: bytes(&value["bytes"]),
    }
}

fn parse_entry(value: &Value) -> LogprobEntry {
    LogprobEntry {
        token: required(value["token"].as_str()).to_string(),
        logprob: required(value["logprob"].as_f64()),
        bytes: bytes(&value["bytes"]),
        top_logprobs: required(value["top_logprobs"].as_array())
            .iter()
            .map(parse_alt)
            .collect(),
    }
}

fn parse_entries(value: &Value) -> Vec<LogprobEntry> {
    required(value.as_array()).iter().map(parse_entry).collect()
}

#[test]
fn entry_json_matches_python() {
    let golden: Value = ok(serde_json::from_str(include_str!("data/logprobs/channels.json")));
    let entries = required(golden["entries"].as_array());
    assert_eq!(entries.len(), 20);
    for item in entries {
        let expected = required(item["expected"].as_str());
        let parsed: Value = ok(serde_json::from_str(expected));
        let entry = parse_entry(&parsed);
        assert_eq!(entry_json(&entry).as_str(), expected);
    }
}

#[test]
fn part_json_matches_python() {
    let golden: Value = ok(serde_json::from_str(include_str!("data/logprobs/channels.json")));
    let parts = required(golden["parts"].as_array());
    assert_eq!(parts.len(), 5);
    for item in parts {
        let content = parse_entries(&item["content"]);
        let reasoning = parse_entries(&item["reasoning"]);
        let mut tools = BTreeMap::new();
        for (index, entries) in required(item["tools"].as_object()) {
            tools.insert(ok(index.parse::<u32>()), parse_entries(entries));
        }
        let expected = required(item["expected"].as_str());
        assert_eq!(part_json(&content, &reasoning, &tools).as_str(), expected);
    }
}
