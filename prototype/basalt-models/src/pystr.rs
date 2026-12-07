//! Python's `str()` / `repr()` for the values a chat template can hold, used by the `string`
//! filter (jinja2's `string` filter is `soft_str`, i.e. Python's `str()`).

use basalt_pyfmt::repr as py_repr;
use minijinja::value::{Value as MValue, ValueKind};
use serde_json::Value as J;

/// `str(value)` the way Python does it: `None`, `True`/`False`, `repr` floats, and Python's
/// `repr` for lists and dicts. Undefined becomes the empty string, like jinja2's `soft_str`.
pub fn py_str(v: &MValue) -> String {
    if v.is_undefined() {
        return String::new();
    }
    match v.kind() {
        ValueKind::None => "None".to_string(),
        ValueKind::String => match v.as_str() {
            Some(s) => s.to_string(),
            None => v.to_string(),
        },
        _ => match serde_json::to_value(v) {
            Ok(j) => py_repr_json(&j),
            Err(_) => v.to_string(),
        },
    }
}

/// `repr()` of a JSON value: dicts and lists use Python's `repr` of their items.
pub fn py_repr_json(j: &J) -> String {
    match j {
        J::Null => "None".to_string(),
        J::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        J::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(u) = n.as_u64() {
                u.to_string()
            } else if let Some(f) = n.as_f64() {
                py_repr(f)
            } else {
                n.to_string()
            }
        }
        J::String(s) => py_repr_str(s),
        J::Array(items) => {
            let inner: Vec<String> = items.iter().map(py_repr_json).collect();
            format!("[{}]", inner.join(", "))
        }
        J::Object(map) => {
            let inner: Vec<String> = map
                .iter()
                .map(|(k, v)| format!("{}: {}", py_repr_str(k), py_repr_json(v)))
                .collect();
            format!("{{{}}}", inner.join(", "))
        }
    }
}

/// Python's `repr()` of a string: single quotes unless that would need escaping and double
/// quotes would not, control characters escaped, everything else kept.
pub fn py_repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c == '\u{7f}' => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}