//! Dialect-neutral restoration of control-token marks in rendered prompts.
//!
//! A dialect's literal tags (Python `frontend.literal_tags`, basalt @ 0db0a4faa
//! `serve/frontend.py` 271-275) pair each tag's text with ONE single-character
//! mark; the Jinja and `DeepSeek` renders both emit those marks, while Qwen4's
//! encoder path does not use them at all (basalt @ 0db0a4faa `serve/service.py`
//! 1374-1376). This module ports Python's `unmark_think_literals` (basalt @
//! 0db0a4faa `serve/frontend.py` 537-555): every mark is restored to its tag
//! text and the tags' spans are reported for plain-text encoding.
//!
//! Python's spans are CHARACTER offsets into the restored output; this port
//! returns UTF-8 BYTE offsets, matching the byte-based `plain` of the engine's
//! renderers (crates/flowtilla-engine/src/basalt/render.rs).

use std::collections::HashMap;

/// Python `frontend.unmark_think_literals` (basalt @ 0db0a4faa
/// `serve/frontend.py` 537-555) with the tags of one dialect (`tags` as
/// `flowtilla_models::qwen_dialect::literal_tags` returns it: tag text, mark
/// char). The prompt with every mark restored to its tag text, plus the
/// restored tags' (start, end) BYTE spans in the output. Marks map back to
/// tags by inverting the list, so when two tags share a mark the LAST one
/// wins (Python's `{v: k ...}` dict inversion, basalt @ 0db0a4faa
/// `serve/frontend.py` 383-391). No mark found: the prompt unchanged, no
/// spans.
#[must_use]
pub fn unmark_think_literals(prompt: &str, tags: &[(String, char)]) -> (String, Vec<(usize, usize)>) {
    let mut marks: HashMap<char, String> = HashMap::new();
    for (tag, mark) in tags {
        marks.insert(*mark, tag.clone());
    }
    if marks.is_empty() {
        return (prompt.to_string(), Vec::new());
    }
    let all_non_ascii = marks.keys().all(|m| !m.is_ascii());
    if all_non_ascii && prompt.is_ascii() {
        return (prompt.to_string(), Vec::new());
    }
    let mut out = String::new();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut taken = 0usize;
    for (idx, ch) in prompt.char_indices() {
        if let Some(tag) = marks.get(&ch) {
            out.push_str(&prompt[taken..idx]);
            let start = out.len();
            out.push_str(tag);
            spans.push((start, out.len()));
            taken = idx + ch.len_utf8();
        }
    }
    if spans.is_empty() {
        return (prompt.to_string(), Vec::new());
    }
    out.push_str(&prompt[taken..]);
    (out, spans)
}

use serde_json::{Map, Value};

/// Python's `TOOL_LITERAL_TAGS` (basalt @ 0db0a4faa `serve/frontend.py`
/// 264-265): an assistant message keeps these four as written text, since a
/// client replaying raw call text sends the tokens the model wrote.
const TOOL_LITERAL_TAGS: [&str; 4] = ["</tool_call>", "<tool_call>", "<tool_response>", "</tool_response>"];

/// Python's `_TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE` (basalt @ 0db0a4faa
/// `serve/frontend.py` 457).
const TOOL_RESULT_OPEN: &str = "<tool_response>";
const TOOL_RESULT_CLOSE: &str = "</tool_response>";

/// Python's `_mark_with` (basalt @ 0db0a4faa `serve/frontend.py` 401-412):
/// every tag the text contains is replaced, sequentially, in the tag list's
/// order — Python's sequential path, which its single regex pass only takes
/// when `_can_single_pass` (basalt @ 0db0a4faa `serve/frontend.py` 316) proves
/// it equal. An empty tag is skipped (real tag sets never hold one).
#[must_use]
fn mark_text_with(text: &str, tags: &[(String, char)]) -> String {
    let mut out = text.to_string();
    for (tag, mark) in tags {
        if tag.is_empty() || !out.contains(tag.as_str()) {
            continue;
        }
        let mark = mark.to_string();
        out = out.replace(tag.as_str(), &mark);
    }
    out
}

/// Python's `_is_source` (basalt @ 0db0a4faa `serve/frontend.py` 434-438): an
/// image or video item's source (a path, URL or base64 data URL) never reaches
/// the prompt as text, so it is neither scanned nor marked.
#[must_use]
fn is_source(item: &Map<String, Value>, key: &str) -> bool {
    key == "source" && matches!(item.get("type").and_then(Value::as_str), Some("image" | "video"))
}

/// Python's `_mark_deep_with` (basalt @ 0db0a4faa `serve/frontend.py`
/// 419-427): strings are marked, objects keep their key order and skip an
/// image/video `source`, lists are mapped element-wise, anything else comes
/// back as it is.
#[must_use]
fn mark_deep_with(v: &Value, tags: &[(String, char)]) -> Value {
    match v {
        Value::String(s) => Value::String(mark_text_with(s, tags)),
        Value::Object(obj) => {
            let mut out = Map::new();
            for (k, x) in obj {
                let marked = if is_source(obj, k) {
                    x.clone()
                } else {
                    mark_deep_with(x, tags)
                };
                out.insert(k.clone(), marked);
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(|x| mark_deep_with(x, tags)).collect()),
        Value::Null | Value::Bool(_) | Value::Number(_) => v.clone(),
    }
}

/// Python's `_has_tag_with` (basalt @ 0db0a4faa `serve/frontend.py`
/// 440-455): does any tag occur in any string inside the value, skipping an
/// image/video `source`?
#[must_use]
fn has_tag_with(v: &Value, tags: &[(String, char)]) -> bool {
    match v {
        Value::String(s) => tags.iter().any(|(tag, _)| s.contains(tag.as_str())),
        Value::Object(obj) => obj.iter().any(|(k, x)| !is_source(obj, k) && has_tag_with(x, tags)),
        Value::Array(arr) => arr.iter().any(|x| has_tag_with(x, tags)),
        Value::Null | Value::Bool(_) | Value::Number(_) => false,
    }
}

/// Python's `_keep_tool_result_wrap` (basalt @ 0db0a4faa `serve/frontend.py`
/// 460-490): a user message whose whole text is `<tool_response>...</tool_response>`
/// (a client that formats a tool result the way the template does) keeps that
/// outer pair as the markers, since the template tells such a turn from a
/// question by exactly that pair; only the text inside is marked. `None`: not
/// such a message.
#[must_use]
fn keep_tool_result_wrap(content: &Value, tags: &[(String, char)]) -> Option<Value> {
    let wrapped = |text: &str| -> bool {
        let body = text.trim();
        body.len() >= TOOL_RESULT_OPEN.len() + TOOL_RESULT_CLOSE.len()
            && body.starts_with(TOOL_RESULT_OPEN)
            && body.ends_with(TOOL_RESULT_CLOSE)
    };
    let wrap = |text: &str, first: bool, last: bool| -> Option<String> {
        let i = if first {
            text.find(TOOL_RESULT_OPEN)? + TOOL_RESULT_OPEN.len()
        } else {
            0
        };
        let j = if last {
            text.rfind(TOOL_RESULT_CLOSE)?
        } else {
            text.len()
        };
        let mut out = String::new();
        if first {
            out.push_str(&mark_text_with(&text[..i - TOOL_RESULT_OPEN.len()], tags));
            out.push_str(TOOL_RESULT_OPEN);
        }
        out.push_str(&mark_text_with(&text[i..j], tags));
        if last {
            out.push_str(TOOL_RESULT_CLOSE);
            out.push_str(&mark_text_with(&text[j + TOOL_RESULT_CLOSE.len()..], tags));
        }
        Some(out)
    };
    if let Value::String(text) = content {
        if wrapped(text) {
            return wrap(text, true, true).map(Value::String);
        }
        return None;
    }
    let arr = content.as_array()?;
    if arr.is_empty() {
        return None;
    }
    for x in arr {
        let obj = x.as_object()?;
        let has_text = obj.get("text").is_some_and(Value::is_string);
        let is_image = obj.get("type").and_then(Value::as_str) == Some("image");
        if !has_text && !is_image {
            return None;
        }
    }
    let texts: Vec<&str> = arr
        .iter()
        .map(|x| x.get("text").and_then(Value::as_str).unwrap_or(""))
        .collect();
    let joined = texts.concat();
    if !wrapped(&joined)
        || !texts[0].trim_start().starts_with(TOOL_RESULT_OPEN)
        || !texts[texts.len() - 1].trim_end().ends_with(TOOL_RESULT_CLOSE)
    {
        return None;
    }
    if arr.len() == 1 {
        let mut obj = arr[0].as_object()?.clone();
        obj.insert("text".to_string(), Value::String(wrap(texts[0], true, true)?));
        return Some(Value::Array(vec![Value::Object(obj)]));
    }
    let mut out = Vec::new();
    let mut head = arr[0].as_object()?.clone();
    head.insert("text".to_string(), Value::String(wrap(texts[0], true, false)?));
    out.push(Value::Object(head));
    for x in &arr[1..arr.len() - 1] {
        out.push(mark_deep_with(x, tags));
    }
    let mut tail = arr[arr.len() - 1].as_object()?.clone();
    tail.insert(
        "text".to_string(),
        Value::String(wrap(texts[texts.len() - 1], false, true)?),
    );
    out.push(Value::Object(tail));
    Some(Value::Array(out))
}

/// Python's `mark_think_literals` (basalt @ 0db0a4faa `serve/frontend.py`
/// 493-532) as `(messages, tools, changed)`: the literal tags in their text
/// swapped for `tags`' marks; the inputs cloned unchanged when there are none.
/// An assistant message opening with a whole `<think>...</think>` block keeps
/// it, and its answer keeps the tool tags of a call a client replays; its
/// thinking keeps every tag as text. Objects keep their input key order.
#[must_use]
pub fn mark_think_literals(
    messages: &[Value],
    tools: Option<&Value>,
    tags: &[(String, char)],
) -> (Vec<Value>, Option<Value>, bool) {
    let tagged = messages.iter().any(|m| has_tag_with(m, tags)) || tools.is_some_and(|t| has_tag_with(t, tags));
    if tags.is_empty() || !tagged {
        return (messages.to_vec(), tools.cloned(), false);
    }
    let own: Vec<(String, char)> = tags
        .iter()
        .filter(|(tag, _)| !TOOL_LITERAL_TAGS.contains(&tag.as_str()))
        .cloned()
        .collect();
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        let mut m = m.clone();
        let content = m.get("content").cloned();
        let assistant = m.get("role").and_then(Value::as_str) == Some("assistant");
        let mine: &[(String, char)] = if assistant { &own } else { tags };
        if let Value::Object(obj) = &mut m {
            let entries: Vec<(String, Value)> = obj.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
            for (k, v) in entries {
                if k == "role" {
                    continue;
                }
                let marked = if assistant && k == "reasoning_content" {
                    mark_deep_with(&v, tags)
                } else {
                    mark_deep_with(&v, mine)
                };
                obj.insert(k, marked);
            }
        }
        if m.get("role").and_then(Value::as_str) == Some("user") {
            if let Some(content) = &content {
                if let Some(kept) = keep_tool_result_wrap(content, tags) {
                    if let Value::Object(obj) = &mut m {
                        obj.insert("content".to_string(), kept);
                    }
                }
            }
        }
        if assistant {
            if let Some(Value::String(text)) = &content {
                if text.trim_start().starts_with("<think>") && text.contains("</think>") {
                    if let (Some(a), Some(b)) = (text.find("<think>"), text.find("</think>")) {
                        let i = a + "<think>".len();
                        let mut new_content = String::new();
                        new_content.push_str(&text[..i]);
                        new_content.push_str(&mark_text_with(text.get(i..b).unwrap_or(""), &own));
                        new_content.push_str("</think>");
                        new_content.push_str(&mark_text_with(text.get(b + "</think>".len()..).unwrap_or(""), &own));
                        if let Value::Object(obj) = &mut m {
                            obj.insert("content".to_string(), Value::String(new_content));
                        }
                    }
                }
            }
        }
        out.push(m);
    }
    (out, tools.map(|t| mark_deep_with(t, tags)), true)
}

use crate::bpe::Bpe;

/// Python `control_literals` (basalt @ 0db0a4faa `serve/util/text.py` 43-49),
/// the SECOND branch: the tokenizer has no `control_tokens`, so the control
/// literals are read off `special_tokens` — the special literals that are read
/// as tokens only when asked to parse them. For each special literal in
/// [`Bpe::special_literals`] order (the Python dict's first-insertion order),
/// the non-empty ones are kept when their encoding differs between
/// `parse_special` off and on: a type 4 (`USER_DEFINED`) literal always matches,
/// so both encodings agree and it is dropped; a type 3 (`CONTROL`) literal only
/// matches with `parse_special` on, so the two differ and it is kept. Both
/// encodings are the no-span call (empty `plain` spans and `cuts`). An `Err`
/// from either side never happens for a special's own text — that text is a
/// vocabulary entry — so this returns only the Ok-and-different literals; the
/// Python would raise on an `Err` instead.
#[must_use]
pub fn control_literals(tok: &Bpe) -> Vec<String> {
    let mut out = Vec::new();
    for s in tok.special_literals() {
        if s.is_empty() {
            continue;
        }
        let Ok(plain_ids) = tok.encode(s, false, &[], &[]) else {
            continue;
        };
        let Ok(parsed_ids) = tok.encode(s, true, &[], &[]) else {
            continue;
        };
        if plain_ids != parsed_ids {
            out.push(s.clone());
        }
    }
    out
}
