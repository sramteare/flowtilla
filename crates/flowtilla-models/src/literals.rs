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
