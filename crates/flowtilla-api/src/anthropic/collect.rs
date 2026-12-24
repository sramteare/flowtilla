//! The message body folded from the frames a writer produced (lane D, LD2): the
//! answer of a request that was streamed and collected back into one message.
//!
//! Python: basalt @ 0db0a4faa `serve/api/anthropic.py` 112-173
//! (`anthropic_collect`). The body here is that function's message, as Python's
//! `json.dumps(..., ensure_ascii=False)` writes it: the message's key order,
//! and within a `tool_use` block the key order of the JSON text its pieces made
//! (`serde_json`'s `preserve_order` is on in this workspace, so the object the
//! pieces parse into keeps it).
//!
//! A tool call whose JSON never parses is dropped, as is one the stream left
//! open (`serve/api/anthropic.py` 148-153 and 163-164): a call the output ended
//! inside has no input to give. A call announced and never fed keeps the empty
//! input it was opened with. A `stop_reason` left null becomes `end_turn`
//! (168-169), and frames with no `message_start` collect into the empty message
//! the Python builds (155-157 and 165-167).
//!
//! Basalt's logprobs are folded from every frame that carries them and appended
//! to the collected message as its last key, after `timings`.

use std::collections::BTreeMap;

use flowtilla_engine::generate::{LogprobAlt, LogprobEntry};
use flowtilla_engine::logprob_json::part_json;
use serde_json::Value;

use crate::anthropic::events::{py_value, Frame};
use crate::errors::py_string;

/// One `content` item as the body gathers it.
enum Block {
    /// A `thinking` block: its text, gathered.
    Thinking { text: String },
    /// A `text` block: its text, gathered.
    Text { text: String },
    /// A `tool_use` block: its id and name, the pieces gathered as `json` while
    /// they are unparsed (`None` once they are parsed, or when no piece ever
    /// came), and the `input` they parsed into.
    Tool {
        id: String,
        name: String,
        json: Option<String>,
        input: Option<Value>,
    },
}

/// basalt @ 0db0a4faa `serve/api/anthropic.py` 112-173: the message body folded
/// from the frames a writer produced.
#[must_use]
pub fn collect(frames: &[Frame]) -> String {
    let mut id: Option<String> = None;
    let mut model: Option<String> = None;
    let mut blocks: Vec<Block> = Vec::new();
    let mut stop_reason: Option<String> = None;
    let mut stop_sequence: Option<String> = None;
    let mut input_tokens = 0_u64;
    let mut output_tokens = 0_u64;
    let mut cache_read_input_tokens = 0_u64;
    let mut timings: Option<Value> = None;
    let mut lps: Option<Vec<LogprobEntry>> = None;
    let mut lps_reasoning = Vec::new();
    let mut lps_tools: BTreeMap<u32, Vec<LogprobEntry>> = BTreeMap::new();
    let mut tool_n = -1_i64;
    for frame in frames {
        // A frame whose data is not JSON is no frame: the writer writes none.
        let Ok(event) = serde_json::from_str::<Value>(&frame.data) else {
            continue;
        };
        if frame.event == "content_block_start" && event["content_block"]["type"].as_str() == Some("tool_use") {
            tool_n += 1;
        }
        if event.get("logprobs").is_some() {
            let content = lps.get_or_insert_with(Vec::new);
            if frame.event == "message_delta" {
                let part = &event["logprobs"];
                content.extend(entries(&part["content"]));
                lps_reasoning.extend(entries(&part["reasoning_content"]));
                for call in part["tool_calls"].as_array().into_iter().flatten() {
                    let index = u32::try_from(call["index"].as_u64().unwrap_or_default()).unwrap_or_default();
                    lps_tools.entry(index).or_default().extend(entries(&call["content"]));
                }
            } else {
                match event["delta"]["type"].as_str() {
                    Some("text_delta") => content.extend(entries(&event["logprobs"])),
                    Some("thinking_delta") => lps_reasoning.extend(entries(&event["logprobs"])),
                    _ => {
                        let index = u32::try_from(tool_n).unwrap_or_default();
                        lps_tools.entry(index).or_default().extend(entries(&event["logprobs"]));
                    }
                }
            }
        }
        match frame.event {
            "message_start" => {
                let message = &event["message"];
                id = message["id"].as_str().map(str::to_owned);
                model = message["model"].as_str().map(str::to_owned);
            }
            "content_block_start" => blocks.push(block_of(&event["content_block"])),
            "content_block_delta" => gather(blocks.last_mut(), &event["delta"]),
            "content_block_stop" => close(&mut blocks),
            "message_delta" => {
                let delta = &event["delta"];
                stop_reason = delta["stop_reason"].as_str().map(str::to_owned);
                stop_sequence = delta["stop_sequence"].as_str().map(str::to_owned);
                let usage = &event["usage"];
                input_tokens = usage["input_tokens"].as_u64().unwrap_or_default();
                output_tokens = usage["output_tokens"].as_u64().unwrap_or_default();
                cache_read_input_tokens = usage["cache_read_input_tokens"].as_u64().unwrap_or_default();
                // The engine's timings, as the frame carried them: basalt puts
                // the dict it was given into the message unchanged
                // (`serve/api/anthropic.py` 161-162), so this passes it through.
                timings = event.get("timings").cloned();
            }
            // `message_stop`, and any name this folds nothing of.
            _ => {}
        }
    }
    // A block the stream left open with pieces that never parsed is dropped, as
    // the Python drops it (`serve/api/anthropic.py` 163-164).
    if matches!(blocks.last(), Some(Block::Tool { json: Some(_), .. })) {
        blocks.pop();
    }
    let content: Vec<String> = blocks.iter().map(block_json).collect();
    let timings_text = match timings {
        Some(timings) => format!(", \"timings\": {}", py_value(&timings)),
        None => String::new(),
    };
    let logprobs_text = match lps {
        Some(content) => format!(", \"logprobs\": {}", part_json(&content, &lps_reasoning, &lps_tools)),
        None => String::new(),
    };
    let stop_sequence_text = match stop_sequence {
        Some(text) => py_string(&text),
        None => "null".to_owned(),
    };
    // The message's keys in the order basalt's dict holds them, and the whole
    // body left open: `timings` rides before the closing brace, as Python adds
    // it last (`serve/api/anthropic.py` 161-162).
    let mut body = format!(
        "{{\"id\": {}, \"type\": \"message\", \"role\": \"assistant\", \"model\": {}, \"content\": [{}], \
         \"stop_reason\": {}, \"stop_sequence\": {}, \"usage\": {{\"input_tokens\": {input_tokens}, \
         \"output_tokens\": {output_tokens}, \"cache_read_input_tokens\": {cache_read_input_tokens}}}",
        py_string(id.as_deref().unwrap_or_default()),
        py_string(model.as_deref().unwrap_or_default()),
        content.join(", "),
        py_string(stop_reason.as_deref().unwrap_or("end_turn")),
        stop_sequence_text,
    );
    body.push_str(&timings_text);
    body.push_str(&logprobs_text);
    body.push('}');
    body
}

fn entries(value: &Value) -> Vec<LogprobEntry> {
    value
        .as_array()
        .map(|items| items.iter().map(entry).collect())
        .unwrap_or_default()
}

fn entry(value: &Value) -> LogprobEntry {
    LogprobEntry {
        token: value["token"].as_str().unwrap_or_default().to_owned(),
        logprob: value["logprob"].as_f64().unwrap_or_default(),
        bytes: bytes(&value["bytes"]),
        top_logprobs: value["top_logprobs"]
            .as_array()
            .map(|items| items.iter().map(alt).collect())
            .unwrap_or_default(),
    }
}

fn alt(value: &Value) -> LogprobAlt {
    LogprobAlt {
        token: value["token"].as_str().unwrap_or_default().to_owned(),
        logprob: value["logprob"].as_f64().unwrap_or_default(),
        bytes: bytes(&value["bytes"]),
    }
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

/// One `content_block_start`'s block, empty as the stream opens it
/// (`serve/api/anthropic.py` 139: `blocks.append(dict(e["content_block"]))`).
fn block_of(block: &Value) -> Block {
    match block["type"].as_str() {
        Some("tool_use") => Block::Tool {
            id: block["id"].as_str().unwrap_or_default().to_owned(),
            name: block["name"].as_str().unwrap_or_default().to_owned(),
            json: None,
            input: None,
        },
        Some("thinking") => Block::Thinking { text: String::new() },
        _ => Block::Text { text: String::new() },
    }
}

/// One `content_block_delta` gathered into the block last opened: its text
/// appended, or its JSON piece kept for the parse at the block's close
/// (`serve/api/anthropic.py` 140-147). A delta no block of its kind is open
/// under gathers nowhere, as there is nothing to gather it into.
fn gather(block: Option<&mut Block>, delta: &Value) {
    match (block, delta["type"].as_str()) {
        (Some(Block::Text { text }), Some("text_delta")) => {
            text.push_str(delta["text"].as_str().unwrap_or_default());
        }
        (Some(Block::Thinking { text }), Some("thinking_delta")) => {
            text.push_str(delta["thinking"].as_str().unwrap_or_default());
        }
        (Some(Block::Tool { json, .. }), Some("input_json_delta")) => {
            json.get_or_insert_with(String::new)
                .push_str(delta["partial_json"].as_str().unwrap_or_default());
        }
        _ => {}
    }
}

/// A `content_block_stop`: the pieces of the last block parsed into its
/// `input`, or the block dropped when they never parse - a call the output ended
/// inside has no input to give (`serve/api/anthropic.py` 148-153).
fn close(blocks: &mut Vec<Block>) {
    // The block last opened, taken out: it goes back unless its JSON is broken.
    let Some(mut last) = blocks.pop() else {
        return;
    };
    let kept = match &mut last {
        Block::Tool { json, input, .. } => match json.take() {
            // A call fed no argument keeps the empty input it was opened with.
            None => true,
            Some(text) => {
                // `json.loads(b.pop("_json") or "{}")`
                // (`serve/api/anthropic.py` 151): a call fed one empty piece has
                // the empty input, not a broken one.
                let source = if text.is_empty() { "{}" } else { text.as_str() };
                match serde_json::from_str::<Value>(source) {
                    Ok(value) => {
                        *input = Some(value);
                        true
                    }
                    Err(_) => false,
                }
            }
        },
        // A `text` or `thinking` block: there is nothing to parse.
        Block::Thinking { .. } | Block::Text { .. } => true,
    };
    if kept {
        blocks.push(last);
    }
}

/// One gathered block as the body's `content` holds it: the block's keys in the
/// order the stream opened it, its text gathered, and for a call the input its
/// pieces parsed into.
fn block_json(block: &Block) -> String {
    match block {
        Block::Thinking { text } => format!(
            "{{\"type\": \"thinking\", \"thinking\": {}, \"signature\": \"\"}}",
            py_string(text),
        ),
        Block::Text { text } => format!("{{\"type\": \"text\", \"text\": {}}}", py_string(text)),
        Block::Tool { id, name, input, .. } => {
            let input = match input {
                Some(value) => py_value(value),
                None => "{}".to_owned(),
            };
            format!(
                "{{\"type\": \"tool_use\", \"id\": {}, \"name\": {}, \"input\": {}}}",
                py_string(id),
                py_string(name),
                input,
            )
        }
    }
}
