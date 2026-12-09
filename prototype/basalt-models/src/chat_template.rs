//! The chat template renderer: a port of `serve/frontend.py:30-71` (`ChatTemplate`).
//!
//! The Python reference renders with `jinja2.ImmutableSandboxedEnvironment(trim_blocks=True,
//! lstrip_blocks=True, extensions=[loopcontrols, _Generation])`, a `tojson` filter that is
//! `json.dumps(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)` and a
//! `raise_exception(message)` global. This module reproduces that with `minijinja`.

use minijinja::{Environment, Error, ErrorKind};
use serde_json::{Map, Value};

/// The bundled template, byte-identical to `serve/chat_template.jinja` of the reference.
pub const BUNDLED_TEMPLATE: &str = include_str!("../templates/chat_template.jinja");

/// Name the compiled template is cached under inside the environment.
const TEMPLATE_NAME: &str = "<basalt-chat-template>";

/// A compiled chat template.
pub struct ChatTemplate {
    env: Environment<'static>,
    prepared: String,
}

impl ChatTemplate {
    /// Compile `source`. The `{% generation %}` / `{% endgeneration %}` tags are rewritten into
    /// `{% if true %}` / `{% endif %}` (that block only renders its body) and one trailing newline
    /// is dropped, which is what jinja2's `keep_trailing_newline=False` does.
    pub fn new(source: &str) -> Result<Self, Error> {
        let prepared = prepare_source(source);
        let mut env = build_env();
        env.add_template_owned(TEMPLATE_NAME.to_string(), prepared.clone())?;
        // fail early on a syntax error, like the reference does in its constructor
        env.get_template(TEMPLATE_NAME)?;
        Ok(Self { env, prepared })
    }

    /// The source this template was compiled from, after the `{% generation %}` rewrite.
    pub fn prepared_source(&self) -> &str {
        &self.prepared
    }

    /// Render like `ChatTemplate.render(messages, tools, add_generation_prompt, **kwargs)`.
    pub fn render(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        add_generation_prompt: bool,
        kwargs: &Map<String, Value>,
    ) -> Result<String, Error> {
        let mut ctx = Map::new();
        ctx.insert("messages".to_string(), messages.clone());
        ctx.insert(
            "tools".to_string(),
            match tools {
                Some(t) => t.clone(),
                None => Value::Null,
            },
        );
        ctx.insert(
            "add_generation_prompt".to_string(),
            Value::Bool(add_generation_prompt),
        );
        for (k, v) in kwargs {
            ctx.insert(k.clone(), v.clone());
        }
        let template = self.env.get_template(TEMPLATE_NAME)?;
        template.render(Value::Object(ctx))
    }
}

/// The message a `raise_exception(msg)` call carries, if this error is one.
pub fn error_message(e: &Error) -> Option<&str> {
    e.detail()
}

fn build_env() -> Environment<'static> {
    let mut env = Environment::new();
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    // no auto escaping anywhere: the reference never escapes
    env.set_unknown_method_callback(unknown_method);
    env.add_filter("tojson", crate::tojson::tojson);
    // jinja2's `string` filter is Python's `str()`, which reprs floats, lists and dicts
    env.add_filter("string", |v: minijinja::value::Value| -> String {
        crate::pystr::py_str(&v)
    });
    env.add_function("raise_exception", raise_exception);
    // jinja2's `iterable` test is "iter(value) does not raise TypeError", and iter(None) does:
    // minijinja happily iterates None as empty, which would take the wrong branch.
    env.add_test("iterable", |v: &minijinja::value::Value| -> bool {
        !v.is_none() && v.try_iter().is_ok()
    });
    env
}

/// Python methods on primitives (`.startswith`, `.strip`, `.split`, `.get`, `.items`, ...), and
/// for anything else jinja2's `UndefinedError` message: `'str object' has no attribute 'items'`.
fn unknown_method(
    _state: &minijinja::State,
    value: &minijinja::value::Value,
    method: &str,
    args: &[minijinja::value::Value],
) -> Result<minijinja::value::Value, Error> {
    match minijinja_contrib::pycompat::unknown_method_callback(_state, value, method, args) {
        Ok(v) => Ok(v),
        Err(_) => Err(Error::new(
            ErrorKind::UndefinedError,
            format!(
                "'{} object' has no attribute '{}'",
                py_type_name(value),
                method
            ),
        )),
    }
}

/// The Python type name jinja2 puts in its `UndefinedError` message.
fn py_type_name(v: &minijinja::value::Value) -> &'static str {
    use minijinja::value::ValueKind;
    match v.kind() {
        ValueKind::Undefined => "UndefinedType",
        ValueKind::None => "NoneType",
        ValueKind::Bool => "bool",
        ValueKind::Number => {
            if v.is_integer() {
                "int"
            } else {
                "float"
            }
        }
        ValueKind::String => "str",
        ValueKind::Bytes => "bytes",
        ValueKind::Seq => "list",
        ValueKind::Map => "dict",
        _ => "object",
    }
}

fn raise_exception(message: String) -> Result<(), Error> {
    Err(Error::new(ErrorKind::InvalidOperation, message))
}

/// Rewrite `{% generation %}`/`{% endgeneration %}` (with any whitespace-control dashes) into
/// `{% if true %}`/`{% endif %}`, then drop one trailing newline.
fn prepare_source(source: &str) -> String {
    let mut out = String::with_capacity(source.len() + 16);
    let bytes = source.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if source[i..].starts_with("{%") {
            if let Some(tag) = tag(source, i) {
                if tag.word == "generation" || tag.word == "endgeneration" {
                    out.push_str("{%");
                    if tag.dash_left {
                        out.push('-');
                    }
                    out.push(' ');
                    out.push_str(if tag.word == "generation" {
                        "if true"
                    } else {
                        "endif"
                    });
                    out.push(' ');
                    if tag.dash_right {
                        out.push('-');
                    }
                    out.push_str("%}");
                    i = tag.end;
                    continue;
                }
            }
        }
        let c = source[i..].chars().next().unwrap();
        out.push(c);
        i += c.len_utf8();
    }
    match out.strip_suffix('\n') {
        Some(stripped) => stripped.to_string(),
        None => out,
    }
}

struct Tag<'a> {
    end: usize,
    word: &'a str,
    dash_left: bool,
    dash_right: bool,
}

/// If `source[i..]` starts with a `{% ... %}` tag whose first word is a plain identifier, return
/// that tag.
fn tag(source: &str, i: usize) -> Option<Tag<'_>> {
    let bytes = source.as_bytes();
    let mut j = i + 2;
    let mut dash_left = false;
    if j < bytes.len() && bytes[j] == b'-' {
        dash_left = true;
        j += 1;
    }
    while j < bytes.len() && (bytes[j] as char).is_ascii_whitespace() {
        j += 1;
    }
    let word_start = j;
    while j < bytes.len() && (bytes[j] as char).is_ascii_alphanumeric() {
        j += 1;
    }
    if j == word_start {
        return None;
    }
    let word = &source[word_start..j];
    let mut k = j;
    while k < bytes.len() && (bytes[k] as char).is_ascii_whitespace() {
        k += 1;
    }
    let mut dash_right = false;
    if k < bytes.len() && bytes[k] == b'-' {
        dash_right = true;
        k += 1;
    }
    while k < bytes.len() && (bytes[k] as char).is_ascii_whitespace() {
        k += 1;
    }
    if source[k..].starts_with("%}") {
        Some(Tag {
            end: k + 2,
            word,
            dash_left,
            dash_right,
        })
    } else {
        None
    }
}