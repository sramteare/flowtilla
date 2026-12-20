//! Chat-template rendering on minijinja, mirroring the Python `ChatTemplate` of
//! `serve/frontend.py:28-72`: a sandboxed Jinja2 environment with `trim_blocks` and `lstrip_blocks` on,
//! the `loopcontrols` extension, a `tojson` filter backed by Python's `json.dumps` semantics
//! (`ensure_ascii=False`, no HTML escaping), a `raise_exception(msg)` global that surfaces as
//! [`TemplateError::Request`] (Python's `TemplateRequestError`), and Python `str()` printing rules.
//! The Python environment has no autoescaping, so neither has this one (item 8): `|safe` is inert.
//!
//! The `{% generation %}` / `{% endgeneration %}` block of transformers' training-mask extension:
//! Python registers it as an extension whose body renders as it is (`serve/frontend.py` 41-53), so
//! [`ChatTemplate::new`] rewrites each tag to the equivalent `{% if true %}` / `{% endif %}` before
//! compiling it, keeping the tags' whitespace-control marks; [`ChatTemplate::source`] still answers
//! the original text.

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::sync::{Arc, OnceLock};

use minijinja::value::{DynObject, Enumerator, Kwargs, Object, ObjectExt, ObjectRepr, Rest, Value, ValueKind};
use minijinja::{Environment, Error, ErrorKind, Output, State, UndefinedBehavior};

use crate::pyfmt;

/// A compiled chat template, ready to render.
#[derive(Debug)]
pub struct ChatTemplate {
    env: Environment<'static>,
    /// The template's own source text, as compiled: Python's `Template.source`
    /// (`serve/frontend.py` 65: `self.source = source`), which the server's
    /// `/props` answers as `chat_template` for a Jinja render.
    source: String,
}

/// Why rendering failed.
#[derive(Debug)]
pub enum TemplateError {
    /// The template called `raise_exception(msg)`; `msg` is exactly the Python message
    /// (Python raises `TemplateRequestError`).
    Request(String),
    /// Any other error from template compilation or rendering.
    Template(String),
}

impl ChatTemplate {
    /// Compile a template from its source.
    ///
    /// # Errors
    ///
    /// [`TemplateError::Template`] when the source does not parse.
    pub fn new(source: &str) -> Result<Self, TemplateError> {
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        // jinja2's default `Undefined` prints as empty and is falsy, and an attribute access
        // or a subscript on it is an error: that is minijinja's `Lenient` (item 6).
        env.set_undefined_behavior(UndefinedBehavior::Lenient);
        // Python's methods on strings, maps and sequences (`startswith`, `endswith`, ...) (item 2).
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        // `{{ x }}` and `|string` print with Python's `str()` (item 4); autoescape stays off
        // (item 8), so the formatter never escapes.
        env.set_formatter(py_formatter);
        // Python's `json.dumps` `tojson`, replacing minijinja's HTML-escaping one (item 3).
        env.add_filter("tojson", tojson_filter);
        env.add_filter("string", string_filter);
        // `raise_exception(msg)` (item 5): the message travels as the error detail and the
        // [`RequestMarker`] in its source chain marks it, so that [`map_render_error`] turns
        // exactly this error back into a [`TemplateError::Request`].
        env.add_function("raise_exception", raise_exception);
        let owned = source.to_string();
        env.add_template_owned("chat", rewrite_generation_tags(source))
            .map_err(|err| TemplateError::Template(err.to_string()))?;
        Ok(Self { env, source: owned })
    }

    /// The template's own source text, as compiled - Python's `Template.source`
    /// (`serve/frontend.py` 65), which `/props`'s `chat_template` answers
    /// verbatim for a Jinja render.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Render the template.
    ///
    /// `messages`: a JSON array; `tools`: `None` = Python `None`; `kwargs`: extra template variables
    /// (`enable_thinking`, `reasoning_effort`, ...), `None` values included.
    ///
    /// # Errors
    ///
    /// [`TemplateError::Request`] when the template raises its exception (`raise_exception`),
    /// [`TemplateError::Template`] for any other render error.
    pub fn render(
        &self,
        messages: &serde_json::Value,
        tools: Option<&serde_json::Value>,
        add_generation_prompt: bool,
        kwargs: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<String, TemplateError> {
        let mut ctx: BTreeMap<String, Value> = BTreeMap::new();
        ctx.insert("messages".to_string(), to_minijinja(messages));
        ctx.insert("tools".to_string(), tools.map_or_else(|| Value::from(()), to_minijinja));
        ctx.insert("add_generation_prompt".to_string(), Value::from(add_generation_prompt));
        for (key, value) in kwargs {
            ctx.insert(key.clone(), to_minijinja(value));
        }
        let template = self
            .env
            .get_template("chat")
            .map_err(|err| TemplateError::Template(err.to_string()))?;
        template.render(ctx).map_err(|err| map_render_error(&err))
    }
}

/// The tag syntax of the `{% generation %}` block: `{%` + an optional `-`/`+` + whitespace + the
/// tag name + whitespace + an optional `-`/`+` + `%}`.
const GENERATION_TAG: &str =
    r"\{%(?<left>[-+]?)(?<open_ws>\s*)(?<tag>endgeneration|generation)(?<close_ws>\s*)(?<right>[-+]?)%\}";

/// The pattern, compiled once. The pattern is a constant, so a failure here is a bug in this file;
/// panicking mirrors what the Python reference does at import (parse.rs's `compile`).
fn generation_tag_pattern() -> &'static fancy_regex::Regex {
    static RE: OnceLock<fancy_regex::Regex> = OnceLock::new();
    RE.get_or_init(|| match fancy_regex::Regex::new(GENERATION_TAG) {
        Ok(re) => re,
        Err(err) => panic!("the generation-tag pattern does not compile: {err}"),
    })
}

/// Rewrite the `{% generation %}` / `{% endgeneration %}` tags of the source [`ChatTemplate::new`]
/// compiles: Python's `_Generation` extension (`serve/frontend.py` 41-53) renders the block's body
/// as it is, so `{% generation %}` becomes `{% if true %}` and `{% endgeneration %}` becomes
/// `{% endif %}`, keeping the tags' own whitespace-control marks (`{%-`, `-%}`, `{%+`, `+%}`)
/// exactly. The match is on the tag syntax, so the word inside a string literal or a comment is
/// untouched; [`ChatTemplate::source`] still answers the original text.
fn rewrite_generation_tags(source: &str) -> String {
    generation_tag_pattern()
        .replace_all(source, |caps: &fancy_regex::Captures| {
            let name = if caps.name("tag").is_some_and(|tag| tag.as_str() == "endgeneration") {
                "endif"
            } else {
                "if true"
            };
            format!(
                "{{%{}{}{}{}{}%}}",
                caps.name("left").map_or("", |m| m.as_str()),
                caps.name("open_ws").map_or("", |m| m.as_str()),
                name,
                caps.name("close_ws").map_or("", |m| m.as_str()),
                caps.name("right").map_or("", |m| m.as_str()),
            )
        })
        .into_owned()
}

/// The marker [`raise_exception`] attaches to its error: of all the `InvalidOperation`
/// errors only this one is Python's `TemplateRequestError`; every other one (minijinja's
/// own, e.g. adding incompatible types, and the `tojson` argument errors) is a plain
/// template error, as it is in Python.
#[derive(Debug)]
struct RequestMarker;

impl std::fmt::Display for RequestMarker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("raise_exception")
    }
}

impl std::error::Error for RequestMarker {}

fn map_render_error(err: &Error) -> TemplateError {
    if has_request_marker(err) {
        TemplateError::Request(err.detail().map_or_else(|| err.to_string(), str::to_string))
    } else {
        TemplateError::Template(err.to_string())
    }
}

/// Whether `err` carries a [`RequestMarker`] somewhere in its `source()` chain.
fn has_request_marker(err: &Error) -> bool {
    let mut source = std::error::Error::source(err);
    while let Some(err) = source {
        if err.downcast_ref::<RequestMarker>().is_some() {
            return true;
        }
        source = err.source();
    }
    false
}

/// The template's `raise_exception` global: Python raises `TemplateRequestError(message)`.
fn raise_exception(message: String) -> Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, message).with_source(RequestMarker))
}

/// A JSON value as a minijinja value. `serde_json` here has `preserve_order`, and minijinja's
/// own serde conversion would build `BTreeMap` objects (sorted keys): [`PyMap`] keeps the
/// request's key order instead, which `tojson` and `|items` print.
fn to_minijinja(value: &serde_json::Value) -> Value {
    match value {
        serde_json::Value::Null => Value::from(()),
        serde_json::Value::Bool(b) => Value::from(*b),
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                Value::from(u)
            } else if let Some(i) = n.as_i64() {
                Value::from(i)
            } else {
                n.as_f64().map_or_else(|| Value::from(()), Value::from)
            }
        }
        serde_json::Value::String(s) => Value::from(s.as_str()),
        serde_json::Value::Array(items) => Value::from_object(PySeq(items.iter().map(to_minijinja).collect())),
        serde_json::Value::Object(map) => Value::from_object(PyMap(
            map.iter()
                .map(|(key, item)| (key.clone(), to_minijinja(item)))
                .collect(),
        )),
    }
}

/// A JSON object with its keys in request order: minijinja's built-in map objects sort
/// (and `preserve_order` is a disabled feature that may not be enabled here).
#[derive(Debug)]
struct PyMap(Vec<(String, Value)>);

impl Object for PyMap {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Map
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        self.get_value_by_str(key.as_str()?)
    }

    fn get_value_by_str(self: &Arc<Self>, key: &str) -> Option<Value> {
        self.0
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.clone())
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        self.mapped_key_value_enumerator(|this| {
            Box::new(
                this.0
                    .iter()
                    .map(|(key, value)| (Value::from(key.clone()), value.clone())),
            )
        })
    }

    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        Some(self.0.len())
    }

    /// minijinja's `~` and `{{ }}`-outside-the-formatter stringification print an object through
    /// `Display`, which for an object calls [`Object::render`]. The default map repr is minijinja's
    /// own `{"a": 1}`; Python's `str({"a": 1})` is `{'a': 1}`, so `render` writes [`py_repr`].
    fn render(self: &Arc<Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&py_repr(&Value::from_dyn_object(Arc::clone(self))))
    }
}

/// A JSON array: a `Vec`-backed seq object so it can override [`Object::render`] to print Python's
/// `str()` of a list (minijinja's built-in seq object prints its own repr, e.g. `["low"]` where
/// Python gives `['low']`). Iteration, indexing, `length`, `loop`, `|first`/`|last`, slicing and
/// `in` all come from `ObjectRepr::Seq` plus the enumerator below.
#[derive(Debug)]
struct PySeq(Vec<Value>);

impl Object for PySeq {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Seq
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        // Negative indexes are normalized to positive ones by minijinja before `get_value`
        // is called for a `Seq` object, so the key here is a plain index.
        self.0.get(usize::try_from(key.clone()).ok()?).cloned()
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Values(self.0.clone())
    }

    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        Some(self.0.len())
    }

    fn render(self: &Arc<Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&py_repr(&Value::from_dyn_object(Arc::clone(self))))
    }
}

/// The environment formatter: `{{ x }}` prints with Python's `str()` (item 4).
fn py_formatter(out: &mut Output, _state: &State, value: &Value) -> Result<(), Error> {
    out.write_str(&py_str(value))
        .map_err(|_| Error::new(ErrorKind::WriteFailure, "printing the value failed"))
}

/// The `string` filter: Python's `str(value)`, like jinja2's.
fn string_filter(value: &Value) -> String {
    py_str(value)
}

/// Python's `str(value)`: `None`, `True`, `False`, floats via [`pyfmt::repr`], containers as
/// their repr, undefined empty, a string itself.
fn py_str(value: &Value) -> String {
    let kind = value.kind();
    if kind == ValueKind::String {
        return value.as_str().map_or_else(String::new, str::to_string);
    }
    if kind == ValueKind::Undefined {
        return String::new();
    }
    py_repr(value)
}

/// Python's `repr(value)`, the spelling `str()` gives every value but a string. Values are the
/// JSON ones from [`to_minijinja`]: [`ValueKind::Bytes`], [`ValueKind::Plain`] and
/// [`ValueKind::Invalid`] cannot occur and fall back to minijinja's own spelling.
fn py_repr(value: &Value) -> String {
    let kind = value.kind();
    if kind == ValueKind::Undefined {
        // What `str([undefined])` shows in jinja2: the element's repr.
        "Undefined".to_string()
    } else if kind == ValueKind::None {
        "None".to_string()
    } else if kind == ValueKind::Bool {
        if value.is_true() {
            "True".to_string()
        } else {
            "False".to_string()
        }
    } else if kind == ValueKind::Number {
        py_number(value)
    } else if kind == ValueKind::String {
        value.as_str().map_or_else(String::new, pyfmt::py_repr_str)
    } else if kind == ValueKind::Seq || kind == ValueKind::Iterable {
        let mut out = String::from("[");
        if let Ok(items) = value.try_iter() {
            for (index, item) in items.enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                out.push_str(&py_repr(&item));
            }
        }
        out.push(']');
        out
    } else if kind == ValueKind::Map {
        let mut out = String::from("{");
        if let Some(pairs) = value.as_object().and_then(DynObject::try_iter_pairs) {
            for (index, (key, item)) in pairs.enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                let _ = write!(out, "{}: {}", py_repr(&key), py_repr(&item));
            }
        }
        out.push('}');
        out
    } else {
        value.to_string()
    }
}

/// A number as Python spells it: an int as an int, a float via [`pyfmt::repr`].
fn py_number(value: &Value) -> String {
    if value.is_integer() {
        value.to_string()
    } else {
        pyfmt::repr(f64::try_from(value.clone()).unwrap_or(f64::NAN))
    }
}

/// The options of Python's `json.dumps` beyond the value.
#[derive(Debug)]
struct JsonOpts {
    ensure_ascii: bool,
    indent: Option<String>,
    item_sep: String,
    key_sep: String,
    sort_keys: bool,
}

/// `json.dumps(v, ensure_ascii=False)`: default separators `", "` and `": "`, keys in request
/// order, ints as ints, floats via [`pyfmt::repr`], strings escaped the Python way, nothing
/// HTML-escaped.
#[must_use]
pub fn py_json_dumps(value: &Value) -> String {
    let opts = JsonOpts {
        ensure_ascii: false,
        indent: None,
        item_sep: ", ".to_string(),
        key_sep: ": ".to_string(),
        sort_keys: false,
    };
    let mut out = String::new();
    write_json(&mut out, value, &opts, 0);
    out
}

/// The `tojson` filter (frontend.py:58-60):
/// `json.dumps(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)`. The
/// template corpus uses the plain filter; the named arguments are supported as Python takes
/// them, positionally or by name.
fn tojson_filter(value: &Value, args: Rest<Value>, mut kwargs: Kwargs) -> Result<String, Error> {
    let Rest(values) = args;
    let ensure_ascii = option_arg(&values, 0, &mut kwargs, "ensure_ascii")?.is_some_and(|v| v.is_true());
    let indent_arg = option_arg(&values, 1, &mut kwargs, "indent")?;
    let separators_arg = option_arg(&values, 2, &mut kwargs, "separators")?;
    let sort_keys = option_arg(&values, 3, &mut kwargs, "sort_keys")?.is_some_and(|v| v.is_true());

    let indent = match indent_arg.filter(|v| !v.is_none()) {
        Some(v) => {
            if let Some(s) = v.as_str() {
                Some(s.to_string())
            } else if v.is_integer() {
                let n = i64::try_from(v.clone()).unwrap_or(0).max(0);
                Some(" ".repeat(usize::try_from(n).unwrap_or(0)))
            } else {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "indent must be an integer or a string",
                ));
            }
        }
        None => None,
    };
    // Python: `separators=None` means `(",", ": ")` with an indent, `(", ", ": ")` without.
    let (item_sep, key_sep) = match separators_arg.filter(|v| !v.is_none()) {
        Some(v) => {
            let mut items = v.try_iter().map_err(|_| {
                Error::new(
                    ErrorKind::InvalidOperation,
                    "separators must be a sequence of two strings",
                )
            })?;
            let item = items
                .next()
                .and_then(|v| v.as_str().map(str::to_string))
                .ok_or_else(|| {
                    Error::new(
                        ErrorKind::InvalidOperation,
                        "separators must be a sequence of two strings",
                    )
                })?;
            let key = items
                .next()
                .and_then(|v| v.as_str().map(str::to_string))
                .ok_or_else(|| {
                    Error::new(
                        ErrorKind::InvalidOperation,
                        "separators must be a sequence of two strings",
                    )
                })?;
            if items.next().is_some() {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "separators must be a sequence of two strings",
                ));
            }
            (item, key)
        }
        None => {
            if indent.is_some() {
                (",".to_string(), ": ".to_string())
            } else {
                (", ".to_string(), ": ".to_string())
            }
        }
    };

    let opts = JsonOpts {
        ensure_ascii,
        indent,
        item_sep,
        key_sep,
        sort_keys,
    };
    assert_json_defined(value)?;
    let mut out = String::new();
    write_json(&mut out, value, &opts, 0);
    Ok(out)
}

/// The refusal Python's `json.dumps` makes at an undefined value — `TypeError: Object of type
/// Undefined is not JSON serializable`, from the value itself or anything nested in it — as the
/// plain template error it is (never a `TemplateRequestError`).
fn assert_json_defined(value: &Value) -> Result<(), Error> {
    let kind = value.kind();
    if kind == ValueKind::Undefined {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "Object of type Undefined is not JSON serializable",
        ));
    }
    if kind == ValueKind::Seq || kind == ValueKind::Iterable {
        if let Ok(items) = value.try_iter() {
            for item in items {
                assert_json_defined(&item)?;
            }
        }
    } else if kind == ValueKind::Map {
        if let Some(pairs) = value.as_object().and_then(DynObject::try_iter_pairs) {
            for (_key, item) in pairs {
                assert_json_defined(&item)?;
            }
        }
    }
    Ok(())
}

fn option_arg(args: &[Value], index: usize, kwargs: &mut Kwargs, name: &str) -> Result<Option<Value>, Error> {
    if let Some(value) = args.get(index) {
        return Ok(Some(value.clone()));
    }
    if kwargs.has(name) {
        kwargs.get::<Value>(name).map(Some)
    } else {
        Ok(None)
    }
}

/// One value as `json.dumps` writes it at nesting `level`.
fn write_json(out: &mut String, value: &Value, opts: &JsonOpts, level: usize) {
    let kind = value.kind();
    if kind == ValueKind::None || kind == ValueKind::Undefined {
        // Undefined cannot reach `tojson` in the corpus (Python's `json.dumps` would refuse it).
        out.push_str("null");
    } else if kind == ValueKind::Bool {
        out.push_str(if value.is_true() { "true" } else { "false" });
    } else if kind == ValueKind::Number {
        py_json_number(value, out);
    } else if kind == ValueKind::String {
        if let Some(s) = value.as_str() {
            py_json_escaped(out, s, opts.ensure_ascii);
        }
    } else if kind == ValueKind::Seq || kind == ValueKind::Iterable {
        out.push('[');
        let mut count = 0usize;
        if let Ok(items) = value.try_iter() {
            for item in items {
                json_separator(out, opts, &mut count);
                newline_indent(out, opts, level + 1);
                write_json(out, &item, opts, level + 1);
            }
        }
        close_container(out, opts, level, count);
        out.push(']');
    } else if kind == ValueKind::Map {
        out.push('{');
        let mut count = 0usize;
        let mut entries: Vec<(Value, Value)> = value
            .as_object()
            .and_then(DynObject::try_iter_pairs)
            .map_or_else(Vec::new, std::iter::Iterator::collect);
        if opts.sort_keys {
            entries.sort_by_key(|(key, _)| py_str(key));
        }
        for (key, item) in entries {
            json_separator(out, opts, &mut count);
            newline_indent(out, opts, level + 1);
            if let Some(s) = key.as_str() {
                py_json_escaped(out, s, opts.ensure_ascii);
            } else {
                // Python converts a non-string key with `str()`.
                py_json_escaped(out, &py_str(&key), opts.ensure_ascii);
            }
            out.push_str(&opts.key_sep);
            write_json(out, &item, opts, level + 1);
        }
        close_container(out, opts, level, count);
        out.push('}');
    } else {
        // Bytes, plain and invalid objects: not JSON values; dump them as their string form.
        py_json_escaped(out, &value.to_string(), opts.ensure_ascii);
    }
}

fn json_separator(out: &mut String, opts: &JsonOpts, count: &mut usize) {
    if *count > 0 {
        out.push_str(&opts.item_sep);
    }
    *count += 1;
}

fn newline_indent(out: &mut String, opts: &JsonOpts, level: usize) {
    if let Some(indent) = &opts.indent {
        out.push('\n');
        for _ in 0..level {
            out.push_str(indent);
        }
    }
}

fn close_container(out: &mut String, opts: &JsonOpts, level: usize, count: usize) {
    if count > 0 {
        newline_indent(out, opts, level);
    }
}

/// A number as `json.dumps` writes it: ints as ints, floats via their Python repr, and the
/// three spellings `json.dumps` gives the non-finite ones.
fn py_json_number(value: &Value, out: &mut String) {
    if value.is_integer() {
        let _ = write!(out, "{value}");
        return;
    }
    let f = f64::try_from(value.clone()).unwrap_or(f64::NAN);
    if f.is_nan() {
        out.push_str("NaN");
    } else if f.is_infinite() {
        out.push_str(if f < 0.0 { "-Infinity" } else { "Infinity" });
    } else {
        let _ = write!(out, "{}", pyfmt::repr(f));
    }
}

/// A string as `json.dumps` escapes it: `\"`, `\\`, `\n`, `\r`, `\t`, `\b`, `\f`, the other
/// control characters as lowercase `\u00xx`, and with `ensure_ascii` every character above
/// `~` as `\uXXXX` (astral ones as a surrogate pair). Nothing HTML is escaped, so `<`, `>`,
/// `&` and `'` stay as they are.
fn py_json_escaped(out: &mut String, s: &str, ensure_ascii: bool) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c if ensure_ascii && u32::from(c) > 0x7e => {
                for unit in c.encode_utf16(&mut [0u16; 2]) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::py_json_dumps;
    use super::{py_str, to_minijinja, ChatTemplate};
    use serde_json::{json, Map};

    /// Render `source` the way the reference does: no messages, no tools, no generation prompt.
    fn render_plain(source: &str) -> String {
        let template = match ChatTemplate::new(source) {
            Ok(template) => template,
            Err(err) => panic!("compiling {source:?} failed: {err:?}"),
        };
        match template.render(&json!([]), None, false, &Map::new()) {
            Ok(text) => text,
            Err(err) => panic!("rendering {source:?} failed: {err:?}"),
        }
    }

    #[test]
    fn source_keeps_the_generation_tags() {
        let source = "x{% generation %}y{% endgeneration %}z";
        let template = match ChatTemplate::new(source) {
            Ok(template) => template,
            Err(err) => panic!("compiling failed: {err:?}"),
        };
        assert_eq!(template.source(), source);
    }

    #[test]
    fn generation_tag_renders_its_body_as_is() {
        // Python (reference environment, `serve/frontend.py`'s ChatTemplate, the same templates):
        //   'A{% generation %}B{% endgeneration %}C'                    -> 'ABC'
        //   'A{%- generation -%}B{%- endgeneration -%}C'                -> 'ABC'
        //   'start\n{%- generation %}\nbody\n{%- endgeneration %}\nend' -> 'startbodyend'
        //   'A{%+ generation +%}B{%+ endgeneration +%}C'                -> 'ABC'
        // and the word inside a string literal or a comment is untouched:
        //   "{{ 'generation' }}{# endgeneration #}{% generation %}OK{% endgeneration %}"
        //                                                                -> 'generationOK'
        let templates = [
            ("A{% generation %}B{% endgeneration %}C", "ABC"),
            ("A{%- generation -%}B{%- endgeneration -%}C", "ABC"),
            (
                "start\n{%- generation %}\nbody\n{%- endgeneration %}\nend",
                "startbodyend",
            ),
            ("A{%+ generation +%}B{%+ endgeneration +%}C", "ABC"),
            (
                "{{ 'generation' }}{# endgeneration #}{% generation %}OK{% endgeneration %}",
                "generationOK",
            ),
        ];
        for (source, want) in templates {
            assert_eq!(render_plain(source), want, "source {source:?}");
        }
    }

    #[test]
    fn tojson_keeps_key_order() {
        let v = to_minijinja(&json!({"z": 1, "a": {"y": 2, "b": 3}}));
        assert_eq!(py_json_dumps(&v), r#"{"z": 1, "a": {"y": 2, "b": 3}}"#);
    }

    #[test]
    fn str_of_the_python_spellings() {
        assert_eq!(py_str(&to_minijinja(&json!(null))), "None");
        assert_eq!(
            py_str(&to_minijinja(&json!([1, "a", null, [1.5]]))),
            "[1, 'a', None, [1.5]]"
        );
    }
}
