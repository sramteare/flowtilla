//! The Mistral 5 dialect's class attributes and pure functions
//! (`serve/models/mistral5.py::Mistral5`).

use serde_json::{Map, Value};

use flowtilla_models::dialect_base::Caps;

/// Python `Mistral5.name` (`serve/models/mistral5.py::Mistral5`).
pub const NAME: &str = "mistral5";

/// Python `Mistral5.image_pad` (`serve/models/mistral5.py::Mistral5`): the
/// module's `IMAGE`.
pub const IMAGE_PAD: &str = crate::mistral5::render::IMAGE;

/// Python `Mistral5.vision_layers_key` (`serve/models/mistral5.py::Mistral5`).
pub const VISION_LAYERS_KEY: &str = "mistral5.vision.block_count";

/// Python `Mistral5.caps` (`serve/models/mistral5.py::Mistral5`): tool calls,
/// parallel tool calls, reasoning effort, system role and preserved reasoning
/// all supported.
pub const CAPS: Caps = Caps {
    supports_tool_calls: true,
    supports_parallel_tool_calls: true,
    supports_reasoning_effort: true,
    supports_system_role: true,
    supports_preserve_reasoning: true,
};

/// Python `Mistral5.effort_level` (`serve/models/mistral5.py::Mistral5.effort_level`):
/// the frontend's level as the settings name it - low, high (also medium, the
/// release's default) and max; an unknown text passes through unchanged. A
/// level that is all ASCII digits is Python's `int` case and refuses.
///
/// # Errors
///
/// Python's `ValueError` text for a digit level, with the integer's repr:
/// `"007"` refuses as `7`.
pub fn effort_level(level: &str) -> Result<String, String> {
    if !level.is_empty() && level.bytes().all(|b| b.is_ascii_digit()) {
        let digits = level.trim_start_matches('0');
        let number = if digits.is_empty() { "0" } else { digits };
        return Err(format!(
            "unknown reasoning effort {number}: use none, low, medium, high or max"
        ));
    }
    Ok(match level {
        "minimal" | "low" => "low".to_string(),
        "medium" | "high" => "high".to_string(),
        "xhigh" | "max" => "max".to_string(),
        other => other.to_string(),
    })
}

/// Python `Mistral5.format_kwargs` (`serve/models/mistral5.py::Mistral5.format_kwargs`):
/// the schema the settings state for a JSON response format - the request's
/// own for `json_schema`, or any object or array for `json_object`; `None`
/// for anything else, where Python answers `{}`.
///
/// # Errors
///
/// Python raises `KeyError`/`TypeError` when a `json_schema` format lacks
/// `json_schema` or `schema`, or `json_schema` is not a dict; those become
/// `Err` here.
pub fn format_kwargs(response_format: Option<&Value>) -> Result<Option<Value>, String> {
    let Some(format) = response_format else {
        return Ok(None);
    };
    let kind = format.as_object().and_then(|o| o.get("type")).and_then(Value::as_str);
    match kind {
        Some("json_schema") => {
            let Some(schema) = format
                .as_object()
                .and_then(|o| o.get("json_schema"))
                .and_then(Value::as_object)
                .and_then(|inner| inner.get("schema"))
            else {
                return Err(String::from("json_schema response format needs a json_schema.schema"));
            };
            let mut out = Map::new();
            out.insert("json_schema".to_string(), schema.clone());
            Ok(Some(Value::Object(out)))
        }
        Some("json_object") => {
            // Python's `JSON_VALUE` (`serve/models/mistral5.py`): any object
            // or array.
            let mut object = Map::new();
            object.insert("type".to_string(), Value::String(String::from("object")));
            let mut array = Map::new();
            array.insert("type".to_string(), Value::String(String::from("array")));
            let mut value = Map::new();
            value.insert(
                "anyOf".to_string(),
                Value::Array(vec![Value::Object(object), Value::Object(array)]),
            );
            let mut out = Map::new();
            out.insert("json_schema".to_string(), Value::Object(value));
            Ok(Some(Value::Object(out)))
        }
        _ => Ok(None),
    }
}

/// Python `Mistral5.forced_opening` (`serve/models/mistral5.py::Mistral5.forced_opening`):
/// `CALL` alone for no name (or an empty one), else `CALL + name + ARGS`.
#[must_use]
pub fn forced_opening(name: Option<&str>) -> String {
    match name {
        Some(name) if !name.is_empty() => {
            format!(
                "{}{}{}",
                crate::mistral5::render::CALL,
                name,
                crate::mistral5::render::ARGS
            )
        }
        _ => crate::mistral5::render::CALL.to_string(),
    }
}

/// Python `Mistral5.literal_tags` (`serve/models/mistral5.py::Mistral5.literal_tags`):
/// `frontend.literal_tags` unchanged.
#[must_use]
pub fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
    flowtilla_models::dialect_base::literal_tags(controls)
}
