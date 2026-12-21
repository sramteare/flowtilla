//! Mistral 5 prompt rendering: `Mistral5Template.render_spans`
//! (`serve/models/mistral5.py::Mistral5Template.render_spans`).

use serde_json::{Map, Value};

pub const BOS: &str = "<s>";
pub const EOS: &str = "</s>";
pub const INST: &str = "[INST]";
pub const INST_END: &str = "[/INST]";
pub const SYSTEM: &str = "[SYSTEM_PROMPT]";
pub const SYSTEM_END: &str = "[/SYSTEM_PROMPT]";
pub const TOOLS: &str = "[AVAILABLE_TOOLS]";
pub const TOOLS_END: &str = "[/AVAILABLE_TOOLS]";
pub const RESULTS: &str = "[TOOL_RESULTS]";
pub const RESULTS_END: &str = "[/TOOL_RESULTS]";
pub const SETTINGS: &str = "[MODEL_SETTINGS]";
pub const SETTINGS_END: &str = "[/MODEL_SETTINGS]";
pub const THINK: &str = "[THINK]";
pub const THINK_END: &str = "[/THINK]";
pub const CALL: &str = "[TOOL_CALLS]";
pub const ARGS: &str = "[ARGS]";
pub const IMAGE: &str = "[IMG]";
pub const EFFORTS: &[&str] = &["low", "high", "max"];
pub const TURN_JOIN: &str = "\n\n";

/// One piece of a message's content (`serve/models/mistral5.py::_text`):
/// text, a picture, or (assistant only) a kept thinking block.
#[derive(Debug, Clone)]
enum Piece {
    Text(String),
    Image,
    Thinking(String),
}

/// Python truthiness for a JSON value: `None`, `false`, `0`, `""`, `[]`
/// and `{}` are falsy.
fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i != 0
            } else if let Some(u) = n.as_u64() {
                u != 0
            } else if let Some(f) = n.as_f64() {
                f != 0.0
            } else {
                true
            }
        }
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `value.get(key)` for a JSON object, else `None`.
fn get_field<'a>(value: &'a Value, key: &str) -> Option<&'a Value> {
    value.as_object()?.get(key)
}

/// Python's `repr` of a JSON value for the `unknown role {role!r}` error:
/// a missing or null role prints `None`, a string uses
/// [`flowtilla_models::pyfmt::py_repr_str`], a number its text.
fn py_repr_value(role: Option<&Value>) -> String {
    match role {
        None | Some(Value::Null) => String::from("None"),
        Some(Value::String(s)) => flowtilla_models::pyfmt::py_repr_str(s),
        Some(Value::Bool(true)) => String::from("True"),
        Some(Value::Bool(false)) => String::from("False"),
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::Array(items)) => {
            let mut out = String::from("[");
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&py_repr_value(Some(item)));
            }
            out.push(']');
            out
        }
        Some(Value::Object(map)) => {
            let mut out = String::from("{");
            for (i, (key, value)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&flowtilla_models::pyfmt::py_repr_str(key));
                out.push_str(": ");
                out.push_str(&py_repr_value(Some(value)));
            }
            out.push('}');
            out
        }
    }
}

/// A message's content as its pieces: text strings and one picture per image
/// part (`serve/models/mistral5.py::_text`). Content that is neither null, a
/// string nor a list returns no pieces.
fn text_pieces(content: Option<&Value>) -> Vec<Piece> {
    let Some(content) = content else {
        return Vec::new();
    };
    if let Some(text) = content.as_str() {
        return if text.is_empty() {
            Vec::new()
        } else {
            vec![Piece::Text(text.to_owned())]
        };
    }
    let Some(parts) = content.as_array() else {
        return Vec::new();
    };
    let mut out: Vec<Piece> = Vec::new();
    for part in parts {
        let Some(obj) = part.as_object() else {
            continue;
        };
        if obj.get("type").and_then(Value::as_str) == Some("image") {
            out.push(Piece::Image);
        } else if let Some(text) = obj.get("text") {
            if py_truthy(text) {
                if let Some(text) = text.as_str() {
                    if let Some(Piece::Text(last)) = out.last_mut() {
                        last.push_str(text);
                    } else {
                        out.push(Piece::Text(text.to_owned()));
                    }
                }
            }
        }
    }
    out
}

/// Add one message's pieces to its turn's: a blank line between its text and
/// the text right before it; none after a picture or a thinking block
/// (`serve/models/mistral5.py::_join`).
fn join_pieces(out: &mut Vec<Piece>, pieces: &[Piece]) {
    for (n, piece) in pieces.iter().enumerate() {
        if let Piece::Text(text) = piece {
            if let Some(Piece::Text(last)) = out.last_mut() {
                if n == 0 {
                    last.push_str(TURN_JOIN);
                }
                last.push_str(text);
                continue;
            }
        }
        out.push(piece.clone());
    }
}

/// One flat tool dict as the settings' tools block writes it
/// (`serve/models/mistral5.py::_tool`): `type`, then `function` with `name`,
/// `description`, `parameters`.
fn tool_value(t: &Value) -> Value {
    let pick = |key: &str, default: Value| get_field(t, key).cloned().unwrap_or(default);
    let mut function = Map::new();
    function.insert("name".to_owned(), pick("name", Value::String(String::new())));
    function.insert(
        "description".to_owned(),
        pick("description", Value::String(String::new())),
    );
    function.insert("parameters".to_owned(), pick("parameters", Value::Object(Map::new())));
    let mut tool = Map::new();
    tool.insert("type".to_owned(), Value::String(String::from("function")));
    tool.insert("function".to_owned(), Value::Object(function));
    Value::Object(tool)
}

/// Tool-call arguments (`serve/models/mistral5.py::_arguments`): a string is
/// parsed as JSON, and kept as a string when it does not parse.
///
/// `rust_differs`: Python's `json.loads` also accepts `NaN`, `Infinity` and
/// `-Infinity`; `serde_json` does not, so such a string stays a string here
/// where Python would dump it back as a bare constant. Integers beyond the
/// i64/u64 range likewise parse as f64 here (this `serde_json` has no
/// `arbitrary_precision`) where Python keeps them exact, so such arguments
/// dump as floats instead of the exact integers. `-0` parses as the integer
/// `0` in Python but as the float `-0.0` here, so it dumps as `-0.0`.
fn arguments_value(a: &Value) -> Value {
    if let Some(text) = a.as_str() {
        serde_json::from_str::<Value>(text).unwrap_or_else(|_| Value::String(text.to_owned()))
    } else {
        a.clone()
    }
}

fn render_system(segs: &mut Vec<(String, bool)>, m: &Value) {
    ctl(segs, SYSTEM);
    for piece in text_pieces(get_field(m, "content")) {
        if let Piece::Text(text) = piece {
            data(segs, &text);
        }
    }
    ctl(segs, SYSTEM_END);
}

fn render_user(
    segs: &mut Vec<(String, bool)>,
    run: &[Value],
    tools: Option<&Value>,
    effort: &str,
    json_schema: Option<&Value>,
    head_done: &mut bool,
) {
    if !*head_done {
        if let Some(tools) = tools {
            if py_truthy(tools) {
                if let Some(list) = tools.as_array() {
                    let rendered: Vec<Value> = list.iter().map(tool_value).collect();
                    ctl(segs, TOOLS);
                    data(
                        segs,
                        &flowtilla_models::parse::py_json_dumps_value(&Value::Array(rendered)),
                    );
                    ctl(segs, TOOLS_END);
                }
            }
        }
        ctl(segs, SETTINGS);
        let mut settings = Map::new();
        if let Some(schema) = json_schema.filter(|schema| !matches!(schema, Value::Null)) {
            settings.insert("json_schema".to_owned(), schema.clone());
        }
        settings.insert("reasoning_effort".to_owned(), Value::String(effort.to_owned()));
        data(
            segs,
            &flowtilla_models::parse::py_json_dumps_value(&Value::Object(settings)),
        );
        ctl(segs, SETTINGS_END);
        *head_done = true;
    }
    let mut pieces: Vec<Piece> = Vec::new();
    for u in run {
        let message_pieces = text_pieces(get_field(u, "content"));
        join_pieces(&mut pieces, &message_pieces);
    }
    if pieces.len() > 1
        && matches!(pieces.last(), Some(Piece::Image))
        && pieces[..pieces.len() - 1].iter().all(|p| matches!(p, Piece::Text(_)))
    {
        let mut led = vec![Piece::Image];
        led.extend(pieces[..pieces.len() - 1].iter().cloned());
        pieces = led;
    }
    ctl(segs, INST);
    for piece in &pieces {
        match piece {
            Piece::Text(text) | Piece::Thinking(text) => data(segs, text),
            Piece::Image => ctl(segs, IMAGE),
        }
    }
    ctl(segs, INST_END);
}

fn render_assistant(
    segs: &mut Vec<(String, bool)>,
    run: &[Value],
    first: usize,
    last_user: Option<usize>,
    preserve_thinking: Option<bool>,
) -> Result<(), String> {
    let mut pieces: Vec<Piece> = Vec::new();
    for (offset, a) in run.iter().enumerate() {
        let n = first + offset;
        if let Some(rc) = get_field(a, "reasoning_content") {
            let after_last_user = last_user.is_none_or(|last| n > last);
            if py_truthy(rc) && (preserve_thinking != Some(false) || after_last_user) {
                if let Some(rc) = rc.as_str() {
                    pieces.push(Piece::Thinking(rc.to_owned()));
                }
            }
        }
        let text_pieces = text_pieces(get_field(a, "content"));
        if text_pieces.iter().any(|p| matches!(p, Piece::Image)) {
            return Err(String::from("an assistant message cannot hold an image"));
        }
        let text: String = text_pieces
            .iter()
            .filter_map(|p| match p {
                Piece::Text(text) if !text.is_empty() => Some(text.as_str()),
                Piece::Text(_) | Piece::Image | Piece::Thinking(_) => None,
            })
            .collect();
        if !text.is_empty() {
            join_pieces(&mut pieces, &[Piece::Text(text)]);
        }
    }
    if let Some(Piece::Text(last)) = pieces.last_mut() {
        *last = last.trim_end_matches(' ').to_owned();
    }
    for piece in &pieces {
        match piece {
            Piece::Thinking(text) => {
                ctl(segs, THINK);
                data(segs, text);
                ctl(segs, THINK_END);
            }
            Piece::Text(text) => data(segs, text),
            Piece::Image => ctl(segs, IMAGE),
        }
    }
    for a in run {
        let Some(calls) = get_field(a, "tool_calls") else {
            continue;
        };
        if !py_truthy(calls) {
            continue;
        }
        let Some(list) = calls.as_array() else {
            continue;
        };
        for c in list {
            let f: &Value = match c.as_object() {
                Some(obj) => obj.get("function").unwrap_or(c),
                None => c,
            };
            let name = get_field(f, "name").and_then(Value::as_str).unwrap_or("");
            let dumped = match get_field(f, "arguments") {
                Some(arguments) => flowtilla_models::parse::py_json_dumps_value(&arguments_value(arguments)),
                None => flowtilla_models::parse::py_json_dumps_value(&Value::Object(Map::new())),
            };
            ctl(segs, CALL);
            data(segs, name);
            ctl(segs, ARGS);
            data(segs, &dumped);
        }
    }
    ctl(segs, EOS);
    Ok(())
}

fn render_tool(segs: &mut Vec<(String, bool)>, m: &Value) {
    ctl(segs, RESULTS);
    for piece in text_pieces(get_field(m, "content")) {
        match piece {
            Piece::Text(text) | Piece::Thinking(text) => data(segs, &text),
            Piece::Image => ctl(segs, IMAGE),
        }
    }
    ctl(segs, RESULTS_END);
}

/// The return of [`render_spans`]: prompt, plain spans, cuts.
pub type RenderedSpans = (String, Vec<(usize, usize)>, Vec<usize>);

/// Append a template-owned segment (`ctl` in the Python).
fn ctl(segs: &mut Vec<(String, bool)>, token: &str) {
    segs.push((token.to_owned(), true));
}

/// Append a data segment (`data` in the Python): only when non-empty.
fn data(segs: &mut Vec<(String, bool)>, text: &str) {
    if !text.is_empty() {
        segs.push((text.to_owned(), false));
    }
}

/// Render messages as `Mistral5Template.render_spans`
/// (`serve/models/mistral5.py::Mistral5Template.render_spans`) returns them:
/// the prompt, the plain (non-special) spans and the cuts between segments,
/// in UTF-8 byte offsets.
///
/// `enable_thinking` is `Some(false)` only for Python's `is False`;
/// `preserve_thinking` of `None` is Python's default `True` (only
/// `Some(false)` is `is False`); `reasoning_effort` of `None` or `""` is
/// Python's falsy default. `json_schema` of `Some(Value::Null)` is Python's
/// `None`: no schema is written. `add_generation_prompt` is accepted and ignored
/// by Python and is left out.
///
/// # Errors
///
/// The `TemplateRequestError` message, byte for byte, for an effort outside
/// `EFFORTS`, an image in an assistant message, or an unknown role.
pub fn render_spans(
    messages: &Value,
    tools: Option<&Value>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    preserve_thinking: Option<bool>,
    json_schema: Option<&Value>,
) -> Result<RenderedSpans, String> {
    let effort: String = if enable_thinking == Some(false) {
        String::from("low")
    } else if let Some(effort) = reasoning_effort.filter(|e| !e.is_empty()) {
        effort.to_owned()
    } else {
        String::from("high")
    };
    if !EFFORTS.contains(&effort.as_str()) {
        return Err(format!(
            "reasoning_effort {}: use one of {}",
            flowtilla_models::pyfmt::py_repr_str(&effort),
            EFFORTS.join(", ")
        ));
    }
    let Some(msgs) = messages.as_array() else {
        return Err(String::from("messages is not a list"));
    };
    let last_user = msgs
        .iter()
        .rposition(|m| get_field(m, "role").and_then(Value::as_str) == Some("user"));

    let mut segs: Vec<(String, bool)> = vec![(String::from(BOS), true)];
    let mut head_done = false;
    let mut i = 0usize;
    while i < msgs.len() {
        let m = &msgs[i];
        let role = get_field(m, "role").and_then(Value::as_str);
        let mut end = i + 1;
        if matches!(role, Some("user" | "assistant")) {
            while end < msgs.len() && get_field(&msgs[end], "role").and_then(Value::as_str) == role {
                end += 1;
            }
        }
        let run = &msgs[i..end];
        let first = i;
        i = end;
        match role {
            Some("system") => render_system(&mut segs, m),
            Some("user") => render_user(&mut segs, run, tools, &effort, json_schema, &mut head_done),
            Some("assistant") => render_assistant(&mut segs, run, first, last_user, preserve_thinking)?,
            Some("tool") => render_tool(&mut segs, m),
            _ => {
                return Err(format!("unknown role {}", py_repr_value(get_field(m, "role"))));
            }
        }
    }
    let mut prompt = String::new();
    let mut plain: Vec<(usize, usize)> = Vec::new();
    let mut cuts: Vec<usize> = Vec::new();
    let mut at = 0usize;
    for (text, special) in &segs {
        if !special {
            plain.push((at, at + text.len()));
        }
        prompt.push_str(text);
        at += text.len();
        cuts.push(at);
    }
    cuts.pop();
    Ok((prompt, plain, cuts))
}
