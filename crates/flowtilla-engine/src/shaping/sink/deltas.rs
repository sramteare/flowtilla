//! The Shaper events -> [`Delta`] mapping (LE1 step 2), the way
//! `serve/api/openai.py` 125-145 (basalt @ 0db0a4faa) maps them to streamed
//! chunks: reasoning text to `reasoning`, content text to `content`,
//! `tool_start` to the call's first fragment with the next index (the id is
//! remembered for its `tool_args`), `tool_args` to an argument fragment of
//! that index, a `tool_call` of a streamed id to nothing (the client already
//! has it), and a `tool_call` of an id never streamed to one whole fragment
//! with the arguments as Python's `json.dumps(..., ensure_ascii=False)`
//! writes them ([`flowtilla_models::jinja::py_json_dumps`]: the same default
//! separators `", "` / `": "` as Python - `serde_json::to_string` would write
//! them without the spaces).

use std::collections::HashMap;
use std::fmt::Write as _;

use flowtilla_models::parse::{Event, EventKind};

use crate::generate::{Delta, ToolCallDelta};

/// The openai.py 131-144 tables: which call ids streamed at which index, and
/// the next free index.
#[derive(Default)]
pub(crate) struct CallStream {
    /// `streamed`: the id -> index of every announced call.
    streamed: HashMap<String, u32>,
    /// `calls`: the next index.
    next: u32,
}

impl CallStream {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Append every event's Delta part, openai.py 127-145.
    pub(crate) fn apply(&mut self, events: Vec<Event>, delta: &mut Delta) {
        for ev in events {
            match ev.kind {
                EventKind::Reasoning => delta.reasoning.push_str(&ev.text),
                EventKind::Content => delta.content.push_str(&ev.text),
                EventKind::ToolStart => {
                    let Some(call) = ev.call else { continue };
                    let index = self.next;
                    self.next += 1;
                    self.streamed.insert(call.id.clone(), index);
                    delta.tool_calls.push(ToolCallDelta {
                        index,
                        id: Some(call.id),
                        name: Some(call.name),
                        arguments: String::new(),
                    });
                }
                EventKind::ToolArgs => {
                    let Some(call) = ev.call else { continue };
                    let index = if let Some(seen) = self.streamed.get(&call.id).copied() {
                        seen
                    } else {
                        // Python raises a KeyError here (openai.py 138: an
                        // id never announced); this seam must not panic, so
                        // the fragment opens its own index with the call's
                        // id and name instead of losing the text.
                        let fresh = self.next;
                        self.next += 1;
                        self.streamed.insert(call.id.clone(), fresh);
                        delta.tool_calls.push(ToolCallDelta {
                            index: fresh,
                            id: Some(call.id.clone()),
                            name: Some(call.name.clone()),
                            arguments: String::new(),
                        });
                        fresh
                    };
                    delta.tool_calls.push(ToolCallDelta {
                        index,
                        id: None,
                        name: None,
                        arguments: ev.text,
                    });
                }
                EventKind::ToolCall => {
                    let Some(call) = ev.call else { continue };
                    if self.streamed.contains_key(&call.id) {
                        // A `tool_call` of a streamed id: nothing (the
                        // client already streamed it; openai.py 139-140 only
                        // marks it finished).
                        continue;
                    }
                    let index = self.next;
                    self.next += 1;
                    let arguments = py_dumps(&call.arguments);
                    delta.tool_calls.push(ToolCallDelta {
                        index,
                        id: Some(call.id),
                        name: Some(call.name),
                        arguments,
                    });
                }
            }
        }
    }
}

/// The whole call's arguments as Python's
/// `json.dumps(ev.call.arguments, ensure_ascii=False)` writes them
/// (openai.py 142): the default separators `", "` and `": "` (`serde_json`'s
/// `to_string` writes them without those spaces), a float through Python's
/// `repr`, and non-ASCII text unescaped. `flowtilla_models::jinja` has the
/// same dump, but it speaks `minijinja`'s value, not `serde_json`'s.
fn py_dumps(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Null => "null".to_string(),
        serde_json::Value::Bool(flag) => if *flag { "true" } else { "false" }.to_string(),
        serde_json::Value::Number(number) => {
            if number.is_i64() || number.is_u64() {
                number.to_string()
            } else {
                flowtilla_models::pyfmt::repr(number.as_f64().unwrap_or(f64::NAN))
            }
        }
        serde_json::Value::String(text) => json_string(text),
        serde_json::Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(py_dumps).collect();
            format!("[{}]", parts.join(", "))
        }
        serde_json::Value::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(key, item)| format!("{}: {}", json_string(key), py_dumps(item)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

/// Python `json.dumps` of a string with `ensure_ascii=False`: the minimal
/// escapes (`"`, `\`, the six short controls, other controls as `\u00xx`),
/// every other character as itself.
fn json_string(text: &str) -> String {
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
