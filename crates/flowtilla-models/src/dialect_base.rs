//! Python's `Dialect` base-class members that several families share: the
//! `Caps` shape, `template_kwargs` and `literal_tags` (basalt
//! @ 0db0a4faa `serve/models/__init__.py`, `serve/models/qwen.py` and
//! `serve/frontend.py`).

use crate::effort::EffortInput;
use serde_json::{Map, Value};

/// Python `Dialect.caps` as the `Qwen` class sets it (basalt @ 0db0a4faa
/// `serve/models/qwen.py:21-22`): what the model's template does with a
/// conversation, as llama.cpp's `/props` `chat_template_caps` names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // the five bools are the Python's five capability questions, each its own switch
pub struct Caps {
    /// `supports_tool_calls`
    pub supports_tool_calls: bool,
    /// `supports_parallel_tool_calls`
    pub supports_parallel_tool_calls: bool,
    /// `supports_reasoning_effort`
    pub supports_reasoning_effort: bool,
    /// `supports_system_role`
    pub supports_system_role: bool,
    /// `supports_preserve_reasoning`
    pub supports_preserve_reasoning: bool,
}

/// Python `Dialect.template_kwargs` (basalt @ 0db0a4faa
/// `serve/models/__init__.py:44-51`), which `Qwen` inherits unchanged: the
/// frontend's template kwargs as this model's template names them.
/// `preserve_reasoning` (keep earlier turns' thinking in the prompt) becomes
/// the template's own `preserve_thinking` switch; a dict without it is
/// returned unchanged, and an existing `preserve_thinking` key keeps its
/// position (Python updates it in place).
///
/// Python's `dict.pop` leaves the other keys in order and appends the new one,
/// so the removal is a `shift_remove`: with `serde_json`'s `preserve_order`
/// feature, the plain `remove` is a swap-remove and would move the map's last
/// entry into the removed slot.
#[must_use]
pub fn template_kwargs(kwargs: &Map<String, Value>) -> Map<String, Value> {
    if !kwargs.contains_key("preserve_reasoning") {
        return kwargs.clone();
    }
    let mut out = kwargs.clone();
    if let Some(value) = out.shift_remove("preserve_reasoning") {
        out.insert("preserve_thinking".to_string(), value);
    }
    out
}

/// Python `frontend.LITERAL_TAGS` (basalt @ 0db0a4faa `serve/frontend.py:258-266`),
/// the union of `THINK_TAGS` (258), `VISION_TAGS` (260-261) and
/// `TOOL_LITERAL_TAGS` (264-265), in the dict order the two merges give.
const LITERAL_TAGS: [(&str, char); 10] = [
    ("<think>", '\u{F0E01}'),
    ("</think>", '\u{F0E02}'),
    ("<|vision_start|>", '\u{F0E03}'),
    ("<|image_pad|>", '\u{F0E04}'),
    ("<|vision_end|>", '\u{F0E05}'),
    ("<|video_pad|>", '\u{F0E06}'),
    ("</tool_call>", '\u{F0E07}'),
    ("<tool_call>", '\u{F0E08}'),
    ("<tool_response>", '\u{F0E09}'),
    ("</tool_response>", '\u{F0E0A}'),
];

/// Python `frontend.CONTROL_MARK0` (basalt @ 0db0a4faa `serve/frontend.py:268`):
/// control-token marks start here.
const CONTROL_MARK0: u32 = 0xF0E10;

/// Python `frontend.literal_tags` (basalt @ 0db0a4faa `serve/frontend.py:271-275`),
/// which `Qwen.literal_tags` (basalt @ 0db0a4faa `serve/models/qwen.py:30-31`)
/// delegates to: `LITERAL_TAGS` plus a mark for each control token's text in
/// `controls` that is not already one, the marks `chr(CONTROL_MARK0 + k)` over
/// the filtered order, then every tag sorted longest-first (Python's stable
/// `sorted` keeps ties in insertion order: `LITERAL_TAGS` first, then the new
/// controls).
///
/// Python builds a dict, so a control listed twice stays ONE entry: it keeps
/// the position of its first appearance and takes the mark of its LAST one,
/// while `k` still advances over every occurrence (the `enumerate` runs over
/// the filtered sequence, duplicates included).
#[must_use]
pub fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
    let mut tags: Vec<(String, char)> = LITERAL_TAGS.iter().map(|(t, m)| ((*t).to_string(), *m)).collect();
    let mut k = 0u32;
    for &c in controls {
        if LITERAL_TAGS.iter().any(|(t, _)| *t == c) {
            continue;
        }
        let mark = char::from_u32(CONTROL_MARK0 + k).unwrap_or(char::REPLACEMENT_CHARACTER);
        k += 1;
        match tags.iter_mut().find(|(t, _)| t == c) {
            Some(slot) => slot.1 = mark,
            None => tags.push((c.to_string(), mark)),
        }
    }
    tags.sort_by_key(|pair| std::cmp::Reverse(pair.0.chars().count()));
    tags
}

/// Python's base `Dialect.effort_level` (basalt @ 0db0a4faa
/// `serve/models/__init__.py:53-57`) for a level that is not a string: `None`
/// is returned unchanged, and an `int` is what Python's `ValueError` rejects.
/// A string level answers itself unchanged.
///
/// # Errors
///
/// Python's `ValueError` message for an int:
/// `f"unknown reasoning effort {level!r}: use none, low, medium, high or max"`,
/// whose `{level!r}` of an int is its decimal.
pub fn effort_not_text(level: &EffortInput) -> Result<String, String> {
    match level {
        // Python returns `None` unchanged; a `String` cannot hold `None`, so answer the empty string.
        EffortInput::Null => Ok(String::new()),
        EffortInput::Int(n) => Err(format!(
            "unknown reasoning effort {n}: use none, low, medium, high or max"
        )),
        EffortInput::Str(s) => Ok(s.clone()),
    }
}
