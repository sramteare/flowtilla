use flowtilla_families::inkling2::dialect::{END, HEADER, TEXT, THINK};
use flowtilla_models::parse::{Event, EventKind};
use serde_json::{json, Value};

pub fn parser_corpus() -> Value {
    let text = include_str!("../data/inkling2/parser_corpus.json");
    serde_json::from_str(text).unwrap_or_else(|error| panic!("parse Inkling 2 parser corpus: {error}"))
}

fn recovered_text(section: &[Value], row: &Value) -> Option<String> {
    let merged = row["merged"].as_array()?;
    if merged.len() != 1 {
        return None;
    }
    let kind = merged[0][0].as_str()?;
    let body = merged[0][1].as_str()?;
    let content_text = format!("{HEADER}{TEXT}{body}{END}");
    let reasoning_text = format!("{HEADER}{THINK}{body}{END}");
    let found = section
        .iter()
        .filter(|candidate| candidate["width"].is_null())
        .filter_map(|candidate| candidate["deltas"][0].as_str())
        .any(|text| text == content_text.as_str() || text == reasoning_text.as_str());
    if found {
        Some(if kind == "reasoning" {
            reasoning_text
        } else {
            content_text
        })
    } else {
        None
    }
}

pub fn row_deltas(section: &[Value], row: &Value) -> Vec<String> {
    if let Some(deltas) = row.get("deltas").and_then(Value::as_array) {
        return deltas
            .iter()
            .map(|delta| {
                delta
                    .as_str()
                    .unwrap_or_else(|| panic!("delta is not a string: {delta}"))
                    .to_string()
            })
            .collect();
    }
    let name = row["name"]
        .as_str()
        .unwrap_or_else(|| panic!("row name is not a string: {row}"));
    let source = section
        .iter()
        .find(|candidate| candidate["name"].as_str() == Some(name) && candidate["width"].is_null());
    let text = match source {
        Some(source) => source["deltas"][0]
            .as_str()
            .unwrap_or_else(|| panic!("source delta is not a string for {name}"))
            .to_string(),
        None => recovered_text(section, row).unwrap_or_else(|| panic!("no null-width source row for {name}")),
    };
    let width = usize::try_from(
        row["width"]
            .as_u64()
            .unwrap_or_else(|| panic!("row width is not an integer: {row}")),
    )
    .unwrap_or_else(|error| panic!("row width does not fit usize: {error}"));
    assert!(width > 0, "row width must be positive: {row}");
    let chars: Vec<char> = text.chars().collect();
    chars.chunks(width).map(|chunk| chunk.iter().collect()).collect()
}

pub fn record(event: &Event) -> Value {
    let kind = match event.kind {
        EventKind::Reasoning => "reasoning",
        EventKind::Content => "content",
        EventKind::ToolCall => "tool_call",
        EventKind::ToolStart => "tool_start",
        EventKind::ToolArgs => "tool_args",
    };
    let call = event.call.as_ref().map_or(Value::Null, |call| {
        json!({
            "name": call.name.clone(),
            "arguments": call.arguments.clone(),
        })
    });
    json!({
        "kind": kind,
        "text": event.text.clone(),
        "call": call,
    })
}

pub fn merged(events: &[Event]) -> Value {
    let mut result: Vec<Value> = Vec::new();
    for event in events {
        match event.kind {
            EventKind::ToolStart => {}
            EventKind::ToolCall => {
                let call = event.call.as_ref().unwrap_or_else(|| panic!("tool_call has a call"));
                result.push(json!(["call", call.name.clone(), call.arguments.clone()]));
            }
            EventKind::ToolArgs => {
                if let Some(last) = result.last_mut() {
                    if last[0].as_str() == Some("args") {
                        let text = last[1].as_str().unwrap_or_default().to_string() + &event.text;
                        last[1] = Value::String(text);
                        continue;
                    }
                }
                result.push(json!(["args", event.text.clone()]));
            }
            EventKind::Reasoning | EventKind::Content => {
                let kind = if event.kind == EventKind::Reasoning {
                    "reasoning"
                } else {
                    "content"
                };
                if let Some(last) = result.last_mut() {
                    if last[0].as_str() == Some(kind) {
                        let text = last[1].as_str().unwrap_or_default().to_string() + &event.text;
                        last[1] = Value::String(text);
                        continue;
                    }
                }
                result.push(json!([kind, event.text.clone()]));
            }
        }
    }
    Value::Array(result)
}

pub fn starts(events: &[Event]) -> Value {
    Value::Array(
        events
            .iter()
            .filter(|event| event.kind == EventKind::ToolStart)
            .map(|event| {
                Value::String(
                    event
                        .call
                        .as_ref()
                        .unwrap_or_else(|| panic!("tool_start has a call"))
                        .name
                        .clone(),
                )
            })
            .collect(),
    )
}
