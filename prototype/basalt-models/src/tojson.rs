//! The `tojson` filter: `json.dumps(x, ensure_ascii=False, indent=None, separators=None,
//! sort_keys=False)` from `serve/frontend.py:60-61`, including the `indent`, `separators` and
//! `sort_keys` arguments the templates pass. Floats go through [`basalt_pyfmt::repr`] so they
//! print exactly like Python's `repr`.

use basalt_pyfmt::repr as py_repr;
use minijinja::value::{Kwargs, Rest, Value};
use minijinja::{Error, ErrorKind};
use serde_json::Value as J;

/// How `json.dumps` was asked to indent.
enum Indent {
    None,
    Unit(String),
}

struct Opts {
    ensure_ascii: bool,
    sort_keys: bool,
    indent: Indent,
    item_sep: String,
    key_sep: String,
}

/// The filter. Accepts the piped value plus the keyword arguments `ensure_ascii`, `indent`,
/// `separators` and `sort_keys` (positional arguments are accepted in Python's order too).
pub fn tojson(args: Rest<Value>) -> Result<String, Error> {
    let (args, kwargs): (&[Value], Kwargs) = minijinja::value::from_args(&args)?;
    let first = args
        .first()
        .ok_or_else(|| Error::new(ErrorKind::MissingArgument, "tojson expects a value"))?;
    let value = serde_json::to_value(first)
        .map_err(|e| Error::new(ErrorKind::BadSerialization, format!("tojson: {e}")))?;

    let mut pos = args.iter().skip(1);
    let ensure_ascii: Option<bool> = match kwargs.get("ensure_ascii")? {
        Some(v) => Some(bool_of(&v)?),
        None => pos.next().and_then(|v| bool_of(v).ok()),
    };
    let sort_keys: Option<bool> = match kwargs.get("sort_keys")? {
        Some(v) => Some(bool_of(&v)?),
        None => pos.next().and_then(|v| bool_of(v).ok()),
    };
    let indent_value: Option<Value> = match kwargs.get("indent")? {
        Some(v) => Some(v),
        None => pos.next().cloned(),
    };
    let separators_value: Option<Value> = match kwargs.get("separators")? {
        Some(v) => Some(v),
        None => pos.next().cloned(),
    };
    kwargs.assert_all_used()?;

    let indent = match indent_value {
        None => Indent::None,
        Some(v) if v.is_none() || v.is_undefined() => Indent::None,
        Some(v) => {
            let j = serde_json::to_value(&v).map_err(|e| err_bad(e))?;
            match &j {
                J::Number(n) => Indent::Unit(" ".repeat(n.as_u64().unwrap_or(0) as usize)),
                J::String(s) => Indent::Unit(s.clone()),
                other => {
                    return Err(Error::new(
                        ErrorKind::InvalidOperation,
                        format!("tojson: indent must be a number or a string, got {other}"),
                    ))
                }
            }
        }
    };

    let mut separators: Option<(String, String)> = None;
    if let Some(v) = separators_value {
        if !v.is_none() && !v.is_undefined() {
            let j = serde_json::to_value(&v).map_err(|e| err_bad(e))?;
            let items = j.as_array().cloned().unwrap_or_default();
            if items.len() != 2 {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "tojson: separators must be a 2-tuple",
                ));
            }
            let a = items[0].as_str().ok_or_else(|| {
                Error::new(ErrorKind::InvalidOperation, "tojson: separators must be strings")
            })?;
            let b = items[1]
                .as_str()
                .ok_or_else(|| {
                    Error::new(ErrorKind::InvalidOperation, "tojson: separators must be strings")
                })?
                .to_string();
            separators = Some((a.to_string(), b));
        }
    }

    let indent_on = !matches!(indent, Indent::None);
    let (item_sep, key_sep) = match separators {
        Some((a, b)) => (a, b),
        None => (
            if indent_on { "," } else { ", " }.to_string(),
            if indent_on { ": " } else { ": " }.to_string(),
        ),
    };

    let opts = Opts {
        ensure_ascii: ensure_ascii.unwrap_or(false),
        sort_keys: sort_keys.unwrap_or(false),
        indent,
        item_sep,
        key_sep,
    };

    let mut out = String::new();
    write_value(&value, 0, &opts, &mut out);
    Ok(out)
}

fn err_bad(e: serde_json::Error) -> Error {
    Error::new(ErrorKind::BadSerialization, format!("tojson: {e}"))
}

fn bool_of(v: &Value) -> Result<bool, Error> {
    serde_json::to_value(v)
        .ok()
        .and_then(|j| j.as_bool())
        .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "tojson: expected a boolean"))
}

fn write_value(v: &J, level: usize, opts: &Opts, out: &mut String) {
    match v {
        J::Null => out.push_str("null"),
        J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        J::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64() {
                out.push_str(&py_repr(f));
            } else {
                out.push_str(&n.to_string());
            }
        }
        J::String(s) => write_string(s, opts.ensure_ascii, out),
        J::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(&opts.item_sep);
                }
                newline_indent(opts, level + 1, out);
                write_value(item, level + 1, opts, out);
            }
            closing(opts, level, out);
            out.push(']');
        }
        J::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            let mut keys: Vec<&String> = map.keys().collect();
            if opts.sort_keys {
                keys.sort();
            }
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(&opts.item_sep);
                }
                newline_indent(opts, level + 1, out);
                write_string(k, opts.ensure_ascii, out);
                out.push_str(&opts.key_sep);
                write_value(&map[*k], level + 1, opts, out);
            }
            closing(opts, level, out);
            out.push('}');
        }
    }
}

fn newline_indent(opts: &Opts, level: usize, out: &mut String) {
    if let Indent::Unit(unit) = &opts.indent {
        out.push('\n');
        for _ in 0..level {
            out.push_str(unit);
        }
    }
}

fn closing(opts: &Opts, level: usize, out: &mut String) {
    if let Indent::Unit(unit) = &opts.indent {
        out.push('\n');
        for _ in 0..level.saturating_sub(1) {
            out.push_str(unit);
        }
    }
}

/// JSON string encoding as CPython's `json.encoder.pyencode_basestring` does.
fn write_string(s: &str, ensure_ascii: bool, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        let n = c as u32;
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ if n < 0x20 => {
                out.push_str(&format!("\\u{n:04x}"));
            }
            _ if ensure_ascii && n > 0x7f => {
                if n <= 0xffff {
                    out.push_str(&format!("\\u{n:04x}"));
                } else {
                    let m = n - 0x10000;
                    out.push_str(&format!("\\u{:04x}\\u{:04x}", 0xd800 + (m >> 10), 0xdc00 + (m & 0x3ff)));
                }
            }
            _ => out.push(c),
        }
    }
    out.push('"');
}