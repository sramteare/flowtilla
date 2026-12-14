//! The DeepSeek-V4.1 dialect of BASALT: the `DeepSeek41` class of
//! `serve/models/deepseek41.py` (basalt @ 0db0a4faa) - the DSML call
//! constants, the class attributes and the pure functions of the dialect.
//! The output parser (`serve/models/deepseek41.py:62-235`) and the encoder
//! template (37-60, which needs `encode_messages`) are later rounds.
//!
//! Every citation is to basalt @ 0db0a4faa.

use serde_json::{Map, Value};

use crate::qwen_dialect::Caps;

// ---------------------------------------------------------------- class attributes

/// Python `DeepSeek41.name` (basalt @ 0db0a4faa `serve/models/deepseek41.py:238`).
pub const NAME: &str = "deepseek41";

/// Python `EOS` (basalt @ 0db0a4faa `serve/models/deepseek41.py:18`): the
/// encoder's end-of-sentence token, `enc.eos_token`.
pub const EOS: &str = crate::deepseek41_encoding::EOS_TOKEN;

/// Python `THINK_END` (basalt @ 0db0a4faa `serve/models/deepseek41.py:19`):
/// the encoder's thinking-end token, `enc.thinking_end_token`.
pub const THINK_END: &str = crate::deepseek41_encoding::THINKING_END_TOKEN;

/// Python `CALLS_START` (basalt @ 0db0a4faa `serve/models/deepseek41.py:20`):
/// `<` + the DSML token + the encoder's `calls` block name + `>`.
pub const CALLS_START: &str = concat!("<", "｜DSML｜", " calls", ">");

/// Python `CALLS_END` (basalt @ 0db0a4faa `serve/models/deepseek41.py:21`).
pub const CALLS_END: &str = concat!("</", "｜DSML｜", " calls", ">");

/// Python `INVOKE_START` (basalt @ 0db0a4faa `serve/models/deepseek41.py:22`).
pub const INVOKE_START: &str = concat!("<", "｜DSML｜", " invoke");

/// Python `INVOKE_END` (basalt @ 0db0a4faa `serve/models/deepseek41.py:23`).
pub const INVOKE_END: &str = concat!("</", "｜DSML｜", " invoke", ">");

/// Python `PARAM_START` (basalt @ 0db0a4faa `serve/models/deepseek41.py:24`).
pub const PARAM_START: &str = concat!("<", "｜DSML｜", " parameter");

/// Python `PARAM_END` (basalt @ 0db0a4faa `serve/models/deepseek41.py:25`).
pub const PARAM_END: &str = concat!("</", "｜DSML｜", " parameter", ">");

/// Python `CALLS_GAP` (basalt @ 0db0a4faa `serve/models/deepseek41.py:26`):
/// the blank line between the answer and the call block.
pub const CALLS_GAP: &str = "\n\n";

/// Python `INVOKE_PREFIX` (basalt @ 0db0a4faa `serve/models/deepseek41.py:29`):
/// `INVOKE_START` plus ` name="`, the text a held-back invoke head starts with.
pub const INVOKE_PREFIX: &str = concat!("<", "｜DSML｜", " invoke", " name=\"");

/// Python `PARAM_PREFIX` (basalt @ 0db0a4faa `serve/models/deepseek41.py:30`):
/// `PARAM_START` plus ` name="`.
pub const PARAM_PREFIX: &str = concat!("<", "｜DSML｜", " parameter", " name=\"");

/// Python `DSML_MARK` (basalt @ 0db0a4faa `serve/models/deepseek41.py:31`):
/// the private-use mark that stands for the DSML marker while a message renders.
pub const DSML_MARK: char = '\u{F2000}';

/// Python `EFFORTS` (basalt @ 0db0a4faa `serve/models/deepseek41.py:34`): the
/// frontend's reasoning levels as the encoder's scale; `medium` maps to
/// `None`, the encoder's default (its `high`).
pub const EFFORTS: [(&str, Option<&str>); 4] = [
    ("low", Some("low")),
    ("medium", None),
    ("high", Some("high")),
    ("max", Some("max")),
];

/// Python `DeepSeek41.caps` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:241-242`), as the `Caps` of
/// [`crate::qwen_dialect`]: DSML tools with several invokes per block,
/// effort 1-100 or low/high/max, a system message, and `drop_thinking`.
pub const CAPS: Caps = Caps {
    supports_tool_calls: true,
    supports_parallel_tool_calls: true,
    supports_reasoning_effort: true,
    supports_system_role: true,
    supports_preserve_reasoning: true,
};

/// Python `DeepSeek41.in_engine_vision` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:253`).
pub const IN_ENGINE_VISION: bool = true;

/// Python `DeepSeek41.image_pad` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:254`): the encoder's image placeholder.
pub const IMAGE_PAD: &str = crate::deepseek41_encoding::IMAGE_PLACEHOLDER;

/// Python `DeepSeek41.image_start` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:255`): the empty string.
pub const IMAGE_START: &str = "";

/// Python `DeepSeek41.stop_texts` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:256`): the end-of-sentence token alone.
pub const STOP_TEXTS: [&str; 1] = [EOS];

/// Python `DeepSeek41.reasoning_close` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:257`): a newline plus `THINK_END`.
pub const REASONING_CLOSE: &str = "\n</think>";

/// Python `DeepSeek41.forced_call_ends_reply` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:258`).
pub const FORCED_CALL_ENDS_REPLY: bool = true;

/// Python `DeepSeek41.nothink_lead` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:259`): `CALLS_GAP`.
pub const NOTHINK_LEAD: &str = CALLS_GAP;

// ---------------------------------------------------------------- pure functions

/// The `level` argument of Python's `effort_level` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:244-245`): what the frontend holds - `None`,
/// an `int` or a `str`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EffortInput {
    /// Python's `None`.
    Null,
    /// A Python `int`.
    Int(i64),
    /// A Python `str`.
    Str(String),
}

/// Python `DeepSeek41.effort_level` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:244-245`): the identity - the frontend's level
/// reaches the encoder unchanged, `None`, `int` or `str` alike.
#[must_use]
pub fn effort_level(level: &EffortInput) -> EffortInput {
    level.clone()
}

/// Python's truthiness of a JSON value, for the `not` of `template_kwargs`:
/// `None`, `False`, `0`, `""`, `[]` and `{}` are false, everything else true.
/// A number is false only when it is zero; an integral float counts as its
/// integer (`serde_json`'s `as_i64` accepts integral floats).
fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_i64() != Some(0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python `DeepSeek41.template_kwargs` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:247-252`): the frontend's template kwargs as
/// the encoder's template names them - `preserve_reasoning` (keep earlier
/// turns' thinking in the prompt) becomes `drop_thinking`, its negation; a
/// dict without the key is returned unchanged.
///
/// Python's `out.pop` leaves the other keys in order and appends the new one,
/// so the removal is a `shift_remove` (the `serde_json` `preserve_order` feature).
#[must_use]
pub fn template_kwargs(kwargs: &Map<String, Value>) -> Map<String, Value> {
    if !kwargs.contains_key("preserve_reasoning") {
        return kwargs.clone();
    }
    let mut out = kwargs.clone();
    if let Some(value) = out.shift_remove("preserve_reasoning") {
        out.insert("drop_thinking".to_string(), Value::Bool(!py_truthy(&value)));
    }
    out
}

/// Python `DeepSeek41.forced_opening` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:271-273`): the text that opens a call to tool
/// `name` (`None` or empty: any tool), for a forced tool choice. The name is
/// spelled out as the frontend holds it, quotes and all.
#[must_use]
pub fn forced_opening(name: Option<&str>) -> String {
    let head = format!("{CALLS_START}\n{INVOKE_START} name=\"");
    match name {
        Some(n) if !n.is_empty() => format!("{head}{n}\">\n"),
        _ => head,
    }
}

/// Python `DeepSeek41.literal_tags` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:267-269`): the frontend's literal tags
/// ([`crate::qwen_dialect::literal_tags`], basalt @ 0db0a4faa
/// `serve/frontend.py:271-275`) plus the DSML token mapped to `DSML_MARK`,
/// every tag sorted longest-first by code-point count (Python's stable
/// `sorted`). The dict merge gives a control that IS the DSML token its
/// `DSML_MARK` at its own position.
#[must_use]
pub fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
    let mut tags = crate::qwen_dialect::literal_tags(controls);
    match tags
        .iter_mut()
        .find(|(tag, _)| tag == crate::deepseek41_encoding::DSML_TOKEN)
    {
        Some(slot) => slot.1 = DSML_MARK,
        None => tags.push((crate::deepseek41_encoding::DSML_TOKEN.to_string(), DSML_MARK)),
    }
    tags.sort_by_key(|pair| std::cmp::Reverse(pair.0.chars().count()));
    tags
}
