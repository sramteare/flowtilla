//! Later rounds port the tool and tool-call helpers (basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py` 78-303).

// ---- R1b ----

/// Python truthiness of a JSON value: null and false are falsy, the empty
/// string, array and object are falsy, and the number 0 is falsy. Suffixed to
/// stay distinct from helpers the parallel rounds may add to this module.
fn py_truthy_r1b(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Null => false,
        serde_json::Value::Bool(flag) => *flag,
        serde_json::Value::Number(number) => number.as_f64().is_none_or(|f| f != 0.0),
        serde_json::Value::String(text) => !text.is_empty(),
        serde_json::Value::Array(items) => !items.is_empty(),
        serde_json::Value::Object(map) => !map.is_empty(),
    }
}

/// The dict-key form of a JSON value: a string stays as it is, anything else
/// uses its JSON text. Python keys by the value itself; the corpus only uses
/// string ids.
fn json_key_r1b(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(text) => text.clone(),
        serde_json::Value::Null
        | serde_json::Value::Bool(_)
        | serde_json::Value::Number(_)
        | serde_json::Value::Array(_)
        | serde_json::Value::Object(_) => value.to_string(),
    }
}

/// Merge tool messages into the preceding user message as `tool_result`
/// content blocks; other roles pass through unchanged.
///
/// basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py` 187-233
#[must_use]
pub fn merge_tool_messages(messages: &serde_json::Value) -> serde_json::Value {
    let mut merged: Vec<serde_json::Value> = Vec::new();
    for msg in messages.as_array().into_iter().flatten() {
        // Python deep-copies every message before touching it.
        let msg = msg.clone();
        let role = msg.get("role").and_then(serde_json::Value::as_str).unwrap_or("");
        if role == "tool" {
            let content = msg
                .get("content")
                .cloned()
                .unwrap_or(serde_json::Value::String(String::new()));
            // A tool message carrying content_blocks and a non-string content
            // encodes the blocks themselves as the tool result's content.
            let content = match msg.get("content_blocks") {
                Some(blocks)
                    if py_truthy_r1b(blocks) && !msg.get("content").is_some_and(serde_json::Value::is_string) =>
                {
                    blocks.clone()
                }
                _ => content,
            };
            let tool_block = serde_json::json!({
                "type": "tool_result",
                "tool_use_id": msg
                    .get("tool_call_id")
                    .cloned()
                    .unwrap_or(serde_json::Value::String(String::new())),
                "content": content,
            });
            // Fold into the previous message when it is already a merged
            // user message; otherwise start a new one.
            let folds_in = merged.last().is_some_and(|last| {
                last.get("role").and_then(serde_json::Value::as_str) == Some("user")
                    && last.get("content_blocks").is_some()
            });
            if folds_in {
                if let Some(blocks) = merged
                    .last_mut()
                    .and_then(|last| last.get_mut("content_blocks"))
                    .and_then(serde_json::Value::as_array_mut)
                {
                    blocks.push(tool_block);
                }
            } else {
                merged.push(serde_json::json!({
                    "role": "user",
                    "content_blocks": [tool_block],
                }));
            }
        } else if role == "user" {
            // A user message always ends up with content_blocks: keep the
            // given blocks, or wrap the content as one text block.
            let content_blocks = match msg.get("content_blocks") {
                Some(blocks) if !blocks.is_null() => blocks.clone(),
                _ => {
                    let content = msg
                        .get("content")
                        .cloned()
                        .unwrap_or(serde_json::Value::String(String::new()));
                    if content.is_array() {
                        content
                    } else {
                        serde_json::json!([{"type": "text", "text": content}])
                    }
                }
            };
            // Extend the previous message when it is a user message without
            // a task (an unmerged user turn); otherwise append this one.
            let folds_in = merged.last().is_some_and(|last| {
                last.get("role").and_then(serde_json::Value::as_str) == Some("user")
                    && last.get("content_blocks").is_some()
                    && last.get("task").is_none_or(serde_json::Value::is_null)
            });
            if folds_in {
                if let (Some(blocks), Some(extra)) = (
                    merged
                        .last_mut()
                        .and_then(|last| last.get_mut("content_blocks"))
                        .and_then(serde_json::Value::as_array_mut),
                    content_blocks.as_array(),
                ) {
                    blocks.extend(extra.iter().cloned());
                }
            } else {
                // Keep the structured content and every message-level field.
                let mut new_msg = msg;
                if let Some(map) = new_msg.as_object_mut() {
                    map.insert("content_blocks".to_string(), content_blocks);
                }
                merged.push(new_msg);
            }
        } else {
            merged.push(msg);
        }
    }
    serde_json::Value::Array(merged)
}

/// Put the `tool_result` blocks of each user message back into the
/// `tool_calls` order of the preceding assistant message.
///
/// basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py` 236-269
#[must_use]
pub fn sort_tool_results_by_call_order(messages: &serde_json::Value) -> serde_json::Value {
    let mut last_tool_call_order: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    // Python mutates the caller's list in place and returns it; the port
    // clones, mutates the clone and returns that.
    let mut out = messages.clone();
    for msg in out.as_array_mut().into_iter().flatten() {
        let role = msg.get("role").and_then(serde_json::Value::as_str).unwrap_or("");
        if role == "assistant" && msg.get("tool_calls").is_some_and(py_truthy_r1b) {
            // A new assistant turn with tool calls resets the order map.
            last_tool_call_order.clear();
            if let Some(calls) = msg.get("tool_calls").and_then(serde_json::Value::as_array) {
                for (idx, call) in calls.iter().enumerate() {
                    // Python: `tc.get("id") or tc.get("function", {}).get("id", "")`.
                    let tc_id = [
                        call.get("id"),
                        call.get("function").and_then(|function| function.get("id")),
                    ]
                    .into_iter()
                    .flatten()
                    .find(|value| py_truthy_r1b(value));
                    if let Some(tc_id) = tc_id {
                        last_tool_call_order.insert(json_key_r1b(tc_id), idx);
                    }
                }
            }
        } else if role == "user" && msg.get("content_blocks").is_some_and(py_truthy_r1b) {
            if let Some(blocks) = msg.get("content_blocks").and_then(serde_json::Value::as_array) {
                let is_tool_result = |block: &serde_json::Value| {
                    block.get("type").and_then(serde_json::Value::as_str) == Some("tool_result")
                };
                let tool_count = blocks.iter().filter(|b| is_tool_result(b)).count();
                // Only a message with several results and a known call order
                // is reordered; a single result is left where it is.
                if tool_count > 1 && !last_tool_call_order.is_empty() {
                    let mut sorted: Vec<serde_json::Value> =
                        blocks.iter().filter(|b| is_tool_result(b)).cloned().collect();
                    // Python's `sorted` is stable, as `sort_by_key` is.
                    sorted.sort_by_key(|block| {
                        last_tool_call_order
                            .get(
                                block
                                    .get("tool_use_id")
                                    .and_then(serde_json::Value::as_str)
                                    .unwrap_or(""),
                            )
                            .copied()
                            .unwrap_or(0)
                    });
                    let mut next = 0usize;
                    // The sorted results take the slots the tool_result
                    // blocks occupied; every other block keeps its place.
                    let new_blocks: Vec<serde_json::Value> = blocks
                        .iter()
                        .map(|block| {
                            if is_tool_result(block) {
                                let taken = sorted[next].clone();
                                next += 1;
                                taken
                            } else {
                                block.clone()
                            }
                        })
                        .collect();
                    if let Some(map) = msg.as_object_mut() {
                        map.insert("content_blocks".to_string(), serde_json::Value::Array(new_blocks));
                    }
                }
            }
        }
    }
    out
}

/// Convert `<image>path</image>` text into standard content blocks: one text
/// block per run between the images and one `image_url` block per tag.
///
/// basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py` 276-300
///
/// # Errors
///
/// [`EncodeError`](crate::deepseek41_encoding::EncodeError) carries the exact
/// message of Python's `ValueError`: `Malformed <image>path</image> tag` when
/// a tag marker survives the match pass, and `Image path must not be empty`
/// for an empty path.
pub fn parse_tagged_text(text: &str) -> Result<serde_json::Value, crate::deepseek41_encoding::EncodeError> {
    // Python's IMAGE_TAG_PATTERN is `re.compile(r"<image>(.*?)</image>",
    // re.DOTALL)` (basalt @ 0db0a4faa serve/models/deepseek41_encoding.py 42);
    // the regex is not ported as a const, this is the same pattern.
    let pattern = fancy_regex::Regex::new(r"(?s)<image>(.*?)</image>")
        .map_err(|err| crate::deepseek41_encoding::EncodeError(err.to_string()))?;
    let matches: Vec<fancy_regex::Captures> = pattern
        .captures_iter(text)
        .map(|found| found.map_err(|err| crate::deepseek41_encoding::EncodeError(err.to_string())))
        .collect::<Result<Vec<_>, _>>()?;
    let remaining = pattern.replace_all(text, "");
    if remaining.contains("<image>") || remaining.contains("</image>") {
        return Err(crate::deepseek41_encoding::EncodeError(
            "Malformed <image>path</image> tag".to_string(),
        ));
    }
    if matches.is_empty() {
        return Ok(serde_json::Value::String(text.to_string()));
    }
    let mut blocks: Vec<serde_json::Value> = Vec::new();
    let mut cursor = 0usize;
    for caps in &matches {
        // Group 0 is the whole `<image>path</image>` match; it always
        // participates for this pattern.
        let Some(found) = caps.get(0) else { continue };
        if found.start() > cursor {
            blocks.push(serde_json::json!({"type": "text", "text": &text[cursor..found.start()]}));
        }
        let path = caps.get(1).map_or("", |group| group.as_str());
        if path.is_empty() {
            return Err(crate::deepseek41_encoding::EncodeError(
                "Image path must not be empty".to_string(),
            ));
        }
        blocks.push(serde_json::json!({
            "type": "image_url",
            "image_url": {"url": path},
        }));
        cursor = found.end();
    }
    if cursor < text.len() {
        blocks.push(serde_json::json!({"type": "text", "text": &text[cursor..]}));
    }
    Ok(serde_json::Value::Array(blocks))
}
