//! Image-block helpers ported from basalt @ 0db0a4faa
//! `serve/models/deepseek41_encoding.py` 303-399, plus the hand-rolled
//! scanner for the Python's `IMAGE_TAG_PATTERN` (line 42).
//!
//! A port of MIT-licensed code vendored by Basalt (see NOTICE): the logic
//! follows the Python, the docs are this crate's own.

use serde_json::{Map, Value};

use crate::deepseek41::encoding::{EncodeError, IMAGE_PLACEHOLDER};

/// The hand-rolled scanner for the Python's `IMAGE_TAG_PATTERN`
/// (`<image>(.*?)</image>`, DOTALL; basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 42): every leftmost non-greedy
/// `<image>...</image>` span as `(start, end, content)`, with byte offsets
/// into `text` and the text between the tags. A match's content may itself
/// contain `<image>` (the regex expands to the first closing tag); an
/// opening tag with no later closing tag yields no match.
#[must_use]
pub fn find_image_tags(text: &str) -> Vec<(usize, usize, &str)> {
    const OPEN: &str = "<image>";
    const CLOSE: &str = "</image>";
    let mut spans = Vec::new();
    let mut cursor = 0;
    while let Some(open) = text[cursor..].find(OPEN) {
        let start = cursor + open;
        let body = start + OPEN.len();
        match text[body..].find(CLOSE) {
            Some(close) => {
                let end = body + close + CLOSE.len();
                spans.push((start, end, &text[body..body + close]));
                cursor = end;
            }
            // No closing tag after this opening tag, so none can follow
            // either and the regex would find no further match.
            None => break,
        }
    }
    spans
}

/// Python truthiness: `if x:` and `x or y`.
fn is_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_none_or(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Whether a content block is an OpenAI/Anthropic/internal image (Python
/// `_is_image_block`, basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 303-305). A non-object block has no
/// `"type"` key and so is not an image block.
fn is_image_block(block: &Value) -> bool {
    block
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|kind| kind == "image" || kind == "image_url")
}

/// Normalize one supported image block into an internal image record (Python
/// `_extract_image`, basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 308-323).
///
/// # Errors
///
/// [`EncodeError`] carrying Python's message when the record ends up with no
/// truthy `source`, `url` or `data`.
fn extract_image(block: &Value) -> Result<Value, EncodeError> {
    let mut record = Map::new();
    record.insert("type".to_owned(), Value::String("image".to_owned()));
    if block.get("type").and_then(Value::as_str) == Some("image_url") {
        let image_url = block.get("image_url");
        let url = match image_url {
            Some(Value::String(s)) => Value::String(s.clone()),
            Some(v) if v.is_object() => v.get("url").cloned().unwrap_or_else(|| Value::String(String::new())),
            // Python's `(image_url or {})` maps a falsy value (None, {}) to
            // {}; a truthy non-string, non-dict would crash Python's `.get`,
            // so it is refused here as having no source.
            _ => Value::String(String::new()),
        };
        record.insert("url".to_owned(), url);
    } else {
        for key in ["source", "url", "data"] {
            if let Some(value) = block.get(key) {
                record.insert((*key).to_owned(), value.clone());
            }
        }
    }
    let has_source = ["source", "url", "data"]
        .iter()
        .any(|key| record.get(*key).is_some_and(is_truthy));
    if !has_source {
        return Err(EncodeError("Image block does not contain a valid source".to_owned()));
    }
    Ok(Value::Object(record))
}

/// Reject user-supplied image placeholder tokens in the textual fields of a
/// message (Python `_validate_no_image_sp_tokens`, basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 358-370).
///
/// # Errors
///
/// [`EncodeError`] carrying Python's message when `content` or
/// `reasoning_content` is a string that contains the placeholder.
fn validate_no_image_sp_tokens(msg: &Value) -> Result<(), EncodeError> {
    if msg
        .get("content")
        .and_then(Value::as_str)
        .is_some_and(|content| content.contains(IMAGE_PLACEHOLDER))
    {
        return Err(EncodeError(format!(
            "Message content contains image special token '{IMAGE_PLACEHOLDER}'. \
             Images should be provided as image content blocks."
        )));
    }
    if msg
        .get("reasoning_content")
        .and_then(Value::as_str)
        .is_some_and(|content| content.contains(IMAGE_PLACEHOLDER))
    {
        return Err(EncodeError(format!(
            "reasoning_content contains image special token '{IMAGE_PLACEHOLDER}'"
        )));
    }
    Ok(())
}

/// Replace image blocks and collect their records in one ordered traversal
/// (Python `_process_image_blocks`, basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 326-355). A `tool_result` block whose
/// content is a list is processed recursively; every other block passes
/// through unchanged.
///
/// # Errors
///
/// Propagates [`extract_image`]'s and the text-placeholder rejection's
/// errors.
fn process_image_blocks(blocks: &[Value]) -> Result<(Vec<Value>, Vec<Value>), EncodeError> {
    let mut new_blocks: Vec<Value> = Vec::new();
    let mut images: Vec<Value> = Vec::new();
    for block in blocks {
        if !block.is_object() {
            new_blocks.push(block.clone());
            continue;
        }
        if is_image_block(block) {
            let mut placeholder = Map::new();
            placeholder.insert("type".to_owned(), Value::String("text".to_owned()));
            placeholder.insert("text".to_owned(), Value::String(IMAGE_PLACEHOLDER.to_owned()));
            new_blocks.push(Value::Object(placeholder));
            images.push(extract_image(block)?);
        } else if block.get("type").and_then(Value::as_str) == Some("tool_result")
            && block.get("content").is_some_and(Value::is_array)
        {
            // Python's `copy.copy` is shallow; cloning the whole block is
            // equivalent here because the caller works on its own deepcopy.
            let mut block = block.clone();
            let nested = block
                .get("content")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let (content, nested_images) = process_image_blocks(&nested)?;
            if let Some(obj) = block.as_object_mut() {
                obj.insert("content".to_owned(), Value::Array(content));
            }
            new_blocks.push(block);
            images.extend(nested_images);
        } else if block.get("type").and_then(Value::as_str) == Some("text") {
            let text = block.get("text").and_then(Value::as_str).unwrap_or("");
            if text.contains(IMAGE_PLACEHOLDER) {
                return Err(EncodeError(format!(
                    "Text block contains image placeholder '{IMAGE_PLACEHOLDER}': \
                     '{}'. Images should be separate content blocks.",
                    text.chars().take(100).collect::<String>()
                )));
            }
            new_blocks.push(block.clone());
        } else {
            new_blocks.push(block.clone());
        }
    }
    Ok((new_blocks, images))
}

/// Normalize image blocks and return their records in prompt order (Python
/// `process_image_messages`, basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 373-399): the processed messages (a
/// list content moves to `content_blocks`, and a non-string `content` is
/// rebuilt from the text blocks) and the collected image records, exactly as
/// the Python returns the pair. The input is deep-copied like Python's
/// `copy.deepcopy`, and `messages` is borrowed, so the caller's value cannot
/// change.
///
/// # Errors
///
/// [`EncodeError`] carrying Python's message for every `ValueError` the
/// Python raises (a placeholder token in `content` or `reasoning_content`, a
/// text block carrying the placeholder, an image block with no source).
/// Also refused here, as a deliberate choice: a `messages` that is not a JSON
/// array — in Python that is an uncaught `TypeError` (`for msg in messages`),
/// with no golden case for it.
pub fn process_image_messages(messages: &Value) -> Result<(Vec<Value>, Vec<Value>), EncodeError> {
    let Some(msgs) = messages.as_array() else {
        return Err(EncodeError(
            "process_image_messages: `messages` must be a JSON array".to_owned(),
        ));
    };
    let mut processed: Vec<Value> = Vec::new();
    let mut images: Vec<Value> = Vec::new();
    for msg in msgs {
        let mut msg = msg.clone();
        validate_no_image_sp_tokens(&msg)?;
        if let Some(obj) = msg.as_object_mut() {
            // Python: `msg["content_blocks"] = msg.pop("content")` — the list
            // moves from `content` to the new `content_blocks` key.
            let is_list = obj.get("content").is_some_and(Value::is_array);
            if is_list && !obj.contains_key("content_blocks") {
                if let Some(content) = obj.remove("content") {
                    obj.insert("content_blocks".to_owned(), content);
                }
            }
        }
        if msg.get("content_blocks").is_some_and(is_truthy) {
            let blocks = msg
                .get("content_blocks")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let (content_blocks, message_images) = process_image_blocks(&blocks)?;
            images.extend(message_images);
            let texts: Vec<String> = content_blocks
                .iter()
                .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
                .map(|block| block.get("text").and_then(Value::as_str).unwrap_or("").to_owned())
                .collect();
            let joined = texts.join("\n\n");
            if let Some(obj) = msg.as_object_mut() {
                obj.insert("content_blocks".to_owned(), Value::Array(content_blocks));
                // Python: only a non-string `content` is rebuilt from the
                // text blocks; a string one is left alone.
                if !obj.get("content").is_some_and(Value::is_string) {
                    obj.insert("content".to_owned(), Value::String(joined));
                }
            }
        }
        processed.push(msg);
    }
    Ok((processed, images))
}
