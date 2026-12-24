use std::cmp::Reverse;

use serde_json::{Map, Value};

use flowtilla_models::dialect_base::Caps;
use flowtilla_models::effort::EffortInput;
use flowtilla_models::parse::py_json_dumps_text;

/// The model-turn header from `serve/models/inkling2.py::HEADER`.
pub const HEADER: &str = "<|message_model|>";
/// The thinking opener from `serve/models/inkling2.py::THINK`.
pub const THINK: &str = "<|content_thinking|>";
/// The text opener from `serve/models/inkling2.py::TEXT`.
pub const TEXT: &str = "<|content_text|>";
/// The tool-error opener from `serve/models/inkling2.py::TOOL_ERROR`.
pub const TOOL_ERROR: &str = "<|content_tool_error|>";
/// The tool-text opener from `serve/models/inkling2.py::TOOL_TEXT`.
pub const TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
/// The tool-JSON opener from `serve/models/inkling2.py::TOOL_JSON`.
pub const TOOL_JSON: &str = "<|content_invoke_tool_json|>";
/// The message end from `serve/models/inkling2.py::END`.
pub const END: &str = "<|end_message|>";
/// The sampling-end marker from `serve/models/inkling2.py::END_TURN`.
pub const END_TURN: &str = "<|content_model_end_sampling|>";
/// The image opener from `serve/models/inkling2.py::IMAGE`.
pub const IMAGE: &str = "<|content_image|>";
/// The image padding token from `serve/models/inkling2.py::IMAGE_PAD`.
pub const IMAGE_PAD: &str = "<|unused_200054|>";

/// The dialect's own tokens from `serve/models/inkling2.py::OWN_TOKENS`.
pub const OWN_TOKENS: [&str; 16] = [
    "<|endoftext|>",
    "<|message_user|>",
    HEADER,
    "<|message_system|>",
    "<|message_tool|>",
    TEXT,
    IMAGE,
    END_TURN,
    THINK,
    END,
    TOOL_ERROR,
    "<|content_xml|>",
    "<|begin_of_text|>",
    TOOL_JSON,
    TOOL_TEXT,
    IMAGE_PAD,
];

/// The first private-use mark from `serve/models/inkling2.py::MARK0`.
pub const MARK0: u32 = 0xF2400;
/// The maximum numeric effort from `serve/models/inkling2.py::MAX_EFFORT`.
pub const MAX_EFFORT: f64 = 0.99;

/// The architecture name from `serve/models/inkling2.py::Inkling2.name`.
pub const NAME: &str = "inkling2";
/// The stop texts from `serve/models/inkling2.py::Inkling2.stop_texts`.
pub const STOP_TEXTS: [&str; 1] = [END_TURN];
/// The reasoning closer from `serve/models/inkling2.py::Inkling2.reasoning_close`.
pub const REASONING_CLOSE: &str = END;
/// The answer lead from `serve/models/inkling2.py::Inkling2.answer_lead`.
pub const ANSWER_LEAD: &str = HEADER;
/// The reasoning ban from `serve/models/inkling2.py::Inkling2.reasoning_ban`.
pub const REASONING_BAN: &str = THINK;
/// The call-newline count from `serve/models/inkling2.py::Inkling2.call_newlines`.
pub const CALL_NEWLINES: usize = 0;
/// The image start from `serve/models/inkling2.py::Inkling2.image_start`.
pub const IMAGE_START: &str = IMAGE;

/// The capabilities from `serve/models/inkling2.py::Inkling2.caps`.
pub const CAPS: Caps = Caps {
    supports_tool_calls: true,
    supports_parallel_tool_calls: true,
    supports_reasoning_effort: true,
    supports_system_role: true,
    supports_preserve_reasoning: true,
};

/// Whether thinking is emitted in blocks (`serve/models/inkling2.py::Inkling2.thinks_in_blocks`).
pub const THINKS_IN_BLOCKS: bool = true;
/// Whether minimal effort is available (`serve/models/inkling2.py::Inkling2.minimal_effort`).
pub const MINIMAL_EFFORT: bool = true;
/// Whether the none effort level is available (`serve/models/inkling2.py::Inkling2.none_effort`).
pub const NONE_EFFORT: bool = true;
/// Whether the engine reads images directly (`serve/models/inkling2.py::Inkling2.in_engine_vision`).
pub const IN_ENGINE_VISION: bool = true;

/// Python `serve/models/inkling2.py::Inkling2.effort_level`.
#[must_use]
pub fn effort_level(level: &EffortInput) -> Value {
    match level {
        EffortInput::Int(n) => {
            let level = Value::from(*n).as_f64().unwrap_or(f64::NAN);
            Value::from((level / 100.0).min(MAX_EFFORT))
        }
        EffortInput::Str(s) => Value::String(s.clone()),
        EffortInput::Null => Value::Null,
    }
}

/// Python `serve/models/inkling2.py::Inkling2.template_kwargs`.
#[must_use]
pub fn template_kwargs(kwargs: &Map<String, Value>) -> Map<String, Value> {
    let mut out = kwargs.clone();
    if out.shift_remove("enable_thinking") == Some(Value::Bool(false)) {
        out.insert("reasoning_effort".to_string(), Value::String("none".to_string()));
    }
    let _ = out.shift_remove("preserve_reasoning");
    out
}

/// Python `serve/models/inkling2.py::Inkling2.forced_opening`.
#[must_use]
pub fn forced_opening(name: Option<&str>) -> String {
    match name {
        None => HEADER.to_string(),
        Some(name) => {
            let mut out = String::from(HEADER);
            out.push_str(name);
            out.push_str(TOOL_JSON);
            out.push_str("{\"name\":");
            out.push_str(&py_json_dumps_text(name));
            out.push_str(",\"args\":");
            out
        }
    }
}

/// Python `serve/models/inkling2.py::Inkling2.literal_tags`.
#[must_use]
pub fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
    let own = OWN_TOKENS
        .iter()
        .enumerate()
        .map(|(k, token)| {
            let mark = u32::try_from(k)
                .ok()
                .and_then(|index| MARK0.checked_add(index))
                .and_then(char::from_u32)
                .unwrap_or(char::REPLACEMENT_CHARACTER);
            ((*token).to_string(), mark)
        })
        .collect::<Vec<_>>();
    let mut tags = flowtilla_models::dialect_base::literal_tags(controls);
    for (token, mark) in own {
        if let Some(index) = tags.iter().position(|(tag, _)| tag == &token) {
            tags[index].1 = mark;
        } else {
            tags.push((token, mark));
        }
    }
    tags.sort_by_key(|pair| Reverse(pair.0.chars().count()));
    tags
}
