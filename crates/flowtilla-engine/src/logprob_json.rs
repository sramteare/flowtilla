//! JSON text for logprobs entries and `logprobs` parts, matching Python's
//! `json.dumps(x, ensure_ascii=False)` as used by basalt's
//! `serve/api/logprobs.py`:
//!
//! ```python
//! def entry(tok, t: Token) -> dict:                                     # 57-64
//!     def one(tid: int, lp: float) -> dict:
//!         raw = tok.token_bytes(tid) if hasattr(tok, "token_bytes") else tok.decode([tid]).encode("utf-8")
//!         return {"token": raw.decode("utf-8", errors="replace"), "logprob": lp, "bytes": list(raw)}
//!     lp, alts = t.lp
//!     return {**one(int(t), lp), "top_logprobs": [one(i, v) for i, v in alts]}
//!
//! def logprobs_part(content: list, reasoning: list, tools: dict) -> dict:   # 66-73
//!     part = {"content": content[:]}
//!     if reasoning:
//!         part["reasoning_content"] = reasoning[:]
//!     if tools:
//!         part["tool_calls"] = [{"index": i, "content": tools[i][:]} for i in sorted(tools)]
//!     return part
//! ```

use std::fmt::Write as _;

use crate::generate::{LogprobAlt, LogprobEntry};

/// Formats a float exactly as Python's `repr` does.
#[must_use]
pub fn py_float(x: f64) -> String {
    flowtilla_models::pyfmt::repr(x)
}

/// Python `json.dumps` of a string with `ensure_ascii=False`: the minimal
/// escapes (`"`, `\`, the six short controls, other controls as `\u00xx`),
/// every other character as itself.
pub(crate) fn json_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{c:04x}", c = c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Dumps one alternative in the same shape and order as Python's `one`.
fn alt_json(alt: &LogprobAlt) -> String {
    format!(
        "{{\"token\": {}, \"logprob\": {}, \"bytes\": {:?}}}",
        json_string(&alt.token),
        py_float(alt.logprob),
        alt.bytes
    )
}

/// Dumps a logprobs entry with Python's key order and separators.
#[must_use]
pub fn entry_json(e: &LogprobEntry) -> String {
    let top_logprobs = e.top_logprobs.iter().map(alt_json).collect::<Vec<_>>().join(", ");
    format!(
        "{{\"token\": {}, \"logprob\": {}, \"bytes\": {:?}, \"top_logprobs\": [{}]}}",
        json_string(&e.token),
        py_float(e.logprob),
        e.bytes,
        top_logprobs
    )
}

/// Dumps a slice of logprobs entries as a JSON array.
#[must_use]
pub fn entries_json(es: &[LogprobEntry]) -> String {
    let entries = es.iter().map(entry_json).collect::<Vec<_>>().join(", ");
    format!("[{entries}]")
}

/// Dumps the `logprobs` part, including optional reasoning and tool calls.
#[must_use]
pub fn part_json(
    content: &[LogprobEntry],
    reasoning: &[LogprobEntry],
    tools: &std::collections::BTreeMap<u32, Vec<LogprobEntry>>,
) -> String {
    let mut fields = vec![format!("\"content\": {}", entries_json(content))];
    if !reasoning.is_empty() {
        fields.push(format!("\"reasoning_content\": {}", entries_json(reasoning)));
    }
    if !tools.is_empty() {
        let tool_calls = tools
            .iter()
            .map(|(index, entries)| format!("{{\"index\": {index}, \"content\": {}}}", entries_json(entries)))
            .collect::<Vec<_>>()
            .join(", ");
        fields.push(format!("\"tool_calls\": [{tool_calls}]"));
    }
    format!("{{{}}}", fields.join(", "))
}
