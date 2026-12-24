use std::fmt::Write as _;

use serde_json::{json, Map, Value};

use flowtilla_engine::generate::{GenRequest, Prompt, ReasoningSpec, ToolChoice};
use flowtilla_engine::media::ImageSources;

use super::request::{
    compact, number, request_grammar, sampling_of, stop_of, with_defaults, with_think_false, ChatDefaults,
};

/// What the route needs besides the engine request.
///
/// Python: `serve/handler.py::Handler._kobold_generate` `_kobold_generate`.
#[derive(Debug, Clone, PartialEq)]
pub struct KoboldAsk {
    /// The engine request; Python: `serve/handler.py::Handler._kobold_generate`.
    pub request: GenRequest,
    /// `trim_stop: false`: the stop string that ended the generation stays at the text's end (koboldcpp's default, true, cuts it).
    /// Python: `serve/handler.py::Handler._kobold_generate`.
    pub keep_stop: bool,
}

/// Python's `int(x or 0)` for `max_length`, with the route's `max_new` clamping.
///
/// Python: `serve/handler.py::Handler._kobold_generate` and the recorded Python 3.14 conversion rules.
fn max_new_of(fields: &Map<String, Value>) -> Result<u32, String> {
    let Some(value) = fields.get("max_length") else {
        return Ok(0);
    };
    match value {
        Value::Null | Value::Bool(false) => Ok(0),
        Value::Bool(true) => Ok(1),
        Value::Number(number) => {
            let Some(value) = number.as_f64() else {
                return if number.is_u64() { Ok(u32::MAX) } else { Ok(0) };
            };
            if value <= 0.0 {
                Ok(0)
            } else if value >= f64::from(u32::MAX) {
                Ok(u32::MAX)
            } else {
                Ok(value.trunc().to_string().parse::<u32>().unwrap_or(u32::MAX))
            }
        }
        Value::String(text) if text.is_empty() => Ok(0),
        Value::String(text) => python_int_string(text),
        Value::Array(items) if items.is_empty() => Ok(0),
        Value::Array(_) => {
            Err("int() argument must be a string, a bytes-like object or a real number, not 'list'".to_string())
        }
        Value::Object(map) if map.is_empty() => Ok(0),
        Value::Object(_) => {
            Err("int() argument must be a string, a bytes-like object or a real number, not 'dict'".to_string())
        }
    }
}

/// Python's string-to-`int` conversion, including its underscore grammar and original-text error.
///
/// Python: `serve/handler.py::Handler._kobold_generate`, recorded Python 3.14 `int()` behavior.
fn python_int_string(original: &str) -> Result<u32, String> {
    let invalid = || format!("invalid literal for int() with base 10: {}", py_repr(original));
    let text = original.trim();
    let (negative, digits) = match text.as_bytes().first() {
        Some(b'+') => (false, &text[1..]),
        Some(b'-') => (true, &text[1..]),
        _ => (false, text),
    };
    let bytes = digits.as_bytes();
    let mut value = 0_u64;
    let mut saw_digit = false;
    let mut previous_digit = false;
    let cap = u64::from(u32::MAX) + 1;
    for (index, byte) in bytes.iter().copied().enumerate() {
        if byte.is_ascii_digit() {
            saw_digit = true;
            previous_digit = true;
            if !negative {
                value = value.saturating_mul(10).saturating_add(u64::from(byte - b'0')).min(cap);
            }
        } else if byte == b'_' && previous_digit && matches!(bytes.get(index + 1), Some(next) if next.is_ascii_digit())
        {
            previous_digit = false;
        } else {
            return Err(invalid());
        }
    }
    if !saw_digit {
        return Err(invalid());
    }
    if negative {
        Ok(0)
    } else {
        Ok(u32::try_from(value).unwrap_or(u32::MAX))
    }
}

/// Python `repr` for the original string in an `int()` conversion error.
///
/// Python: `serve/handler.py::Handler._kobold_generate`, recorded Python 3.14 string representation.
fn py_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut repr = String::new();
    repr.push(quote);
    for ch in text.chars() {
        match ch {
            '\\' => repr.push_str("\\\\"),
            '\n' => repr.push_str("\\n"),
            '\r' => repr.push_str("\\r"),
            '\t' => repr.push_str("\\t"),
            ch if ch == quote => {
                repr.push('\\');
                repr.push(ch);
            }
            ch if u32::from(ch) < 0x20 || u32::from(ch) == 0x7f => {
                let code = u32::from(ch);
                let _ = write!(repr, "\\x{code:02x}");
            }
            ch if ch.is_control() || (ch.is_whitespace() && ch != ' ') => {
                let code = u32::from(ch);
                if code <= 0xff {
                    let _ = write!(repr, "\\x{code:02x}");
                } else if code <= 0xffff {
                    let _ = write!(repr, "\\u{code:04x}");
                } else {
                    let _ = write!(repr, "\\U{code:08x}");
                }
            }
            ch => repr.push(ch),
        }
    }
    repr.push(quote);
    repr
}

/// The request's own dynatemp pair, checked before the named sampling keys.
///
/// Python: `serve/handler.py::Handler._sampling_from_raw` `_sampling_from_raw` crossed-pair check.
fn check_dynatemp(fields: &Map<String, Value>) -> Result<(), String> {
    let low = fields.get("dynatemp_min").and_then(number);
    let high = fields.get("dynatemp_max").and_then(number);
    if let (Some(low), Some(high)) = (low, high) {
        if low > high {
            return Err("dynatemp_min must not exceed dynatemp_max".to_string());
        }
    }
    Ok(())
}

/// `KoboldCpp`'s fixed sampler order, including the `sampler_order` fallback.
///
/// Python: `serve/handler.py::Handler._sampling_from_raw` and `serve/config.py::checked_sampling`.
fn check_samplers_order(fields: &Map<String, Value>) -> Result<(), String> {
    let order = match fields.get("samplers_order") {
        None | Some(Value::Null) => fields.get("sampler_order"),
        Some(order) => Some(order),
    };
    let Some(order) = order.filter(|order| !order.is_null()) else {
        return Ok(());
    };
    let default_names = ["rep_pen", "top_k", "top_a", "tfs", "typical", "top_p", "temp"];
    let default_indices = [6_u64, 0, 1, 3, 4, 2, 5];
    let accepted = if let Value::Array(items) = order {
        if items.len() == default_names.len() {
            let integers = items
                .iter()
                .zip(default_indices)
                .all(|(value, expected)| {
                    matches!(value, Value::Number(number) if (number.is_i64() || number.is_u64()) && number.as_u64() == Some(expected))
                });
            let names = items
                .iter()
                .zip(default_names)
                .all(|(value, expected)| value.as_str() == Some(expected));
            integers || names
        } else {
            false
        }
    } else {
        false
    };
    if accepted {
        Ok(())
    } else {
        Err("samplers_order: only the default order (koboldcpp's [6,0,1,3,4,2,5] = rep_pen,top_k,top_a,tfs,typical,top_p,temp) is supported; the engine's chain is fixed".to_string())
    }
}

/// Translate a `KoboldCpp` generate body into the engine request or its Python 400 text.
///
/// Python: `serve/handler.py::Handler._kobold_generate` `_kobold_generate` and
/// `serve/handler.py::Handler._sampling_from_raw` `_sampling_from_raw`.
///
/// # Errors
///
/// The Python route's `ValueError` message for each refused body.
pub fn kobold_request(
    fields: &Map<String, Value>,
    session: Option<String>,
    defaults: &ChatDefaults,
    gbnf_grammar: bool,
) -> Result<KoboldAsk, String> {
    let prompt = match fields.get("prompt") {
        Some(Value::String(prompt)) => prompt.clone(),
        Some(_) | None => return Err("prompt: a string".to_string()),
    };
    let max_new = max_new_of(fields)?;
    check_dynatemp(fields)?;

    let mut merged = fields.clone();
    for (source, destination) in [
        ("rep_pen", "repetition_penalty"),
        ("rep_pen_range", "penalty_last_n"),
        ("sampler_seed", "seed"),
    ] {
        let value = merged.get(source).filter(|value| !value.is_null()).cloned();
        if let Some(value) = value {
            merged.insert(destination.to_string(), value);
        }
    }
    let range_is_zero = fields
        .get("rep_pen_range")
        .is_some_and(|value| matches!(value, Value::Bool(false)) || number(value) == Some(0.0));
    if range_is_zero {
        if let Some(rep_pen) = fields.get("rep_pen").and_then(number) {
            if rep_pen.to_bits() != 1.0_f64.to_bits() {
                merged.insert("penalty_last_n".to_string(), json!(4096));
            }
        }
    }
    let sampling = sampling_of(&merged)?;
    check_samplers_order(fields)?;
    let grammar = compact(request_grammar(fields, gbnf_grammar)?.map(|spec| with_think_false(&spec)))?;

    let stop_sequence = fields.get("stop_sequence");
    if matches!(stop_sequence, Some(value) if !value.is_null() && !value.is_array()) {
        return Err("stop_sequence: a list of strings".to_string());
    }
    let keep_stop = match fields.get("trim_stop") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(value)) => !*value,
        Some(_) => return Err("trim_stop: true or false".to_string()),
    };
    let stop = match stop_sequence {
        Some(Value::Array(items)) if !items.is_empty() => {
            let mut stop_fields = Map::new();
            stop_fields.insert("stop".to_string(), Value::Array(items.clone()));
            stop_of(&stop_fields)?
        }
        _ => Vec::new(),
    };
    let sampling = with_defaults(&sampling, &defaults.sampling);
    let request = GenRequest {
        input: Prompt::Text(prompt),
        max_new,
        sampling,
        stop,
        logprobs: None,
        tools: Vec::new(),
        tool_choice: ToolChoice::Auto,
        grammar,
        response_format: None,
        session,
        pin_session: false,
        reasoning: ReasoningSpec {
            raw: true,
            thinking: false,
            ..ReasoningSpec::default()
        },
        stream_tools: true,
        tag: None,
        render_ok: false,
        image_access: ImageSources::default(),
        video_max_tokens: None,
        answer_now: None,
    };
    Ok(KoboldAsk { request, keep_stop })
}
