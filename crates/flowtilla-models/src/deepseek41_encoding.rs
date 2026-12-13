//! Ported from deepseek-ai/DeepSeek-V4.1-Flash-1017 encoding/encoding.py (MIT License, Copyright (c) 2023 DeepSeek; see NOTICE), as vendored by Basalt (basalt @ 0db0a4faa serve/models/deepseek41_encoding.py).
//!
//! The special tokens, task tokens and message templates of the V4.1 chat
//! format, plus the error and option types the later rounds share. The
//! templates keep their `{placeholders}` verbatim; the rendering rounds fill
//! them in by hand.

// Special tokens (basalt @ 0db0a4faa serve/models/deepseek41_encoding.py
// 31-41). The image tag regex is not a const; the images round owns it.
pub const BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
pub const EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
pub const THINKING_START_TOKEN: &str = "<think>";
pub const THINKING_END_TOKEN: &str = "</think>";
pub const DSML_TOKEN: &str = "｜DSML｜";

pub const USER_SP_TOKEN: &str = "<｜User｜>";
pub const ASSISTANT_SP_TOKEN: &str = "<｜Assistant｜>";
pub const LATEST_REMINDER_SP_TOKEN: &str = "<｜latest_reminder｜>";

pub const IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";

/// The task special tokens of the internal classification tasks, in the
/// Python's dict order (basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py`
/// 45-53).
pub const DS_TASK_SP_TOKENS: [(&str, &str); 6] = [
    ("action", "<｜action｜>"),
    ("query", "<｜query｜>"),
    ("authority", "<｜authority｜>"),
    ("domain", "<｜domain｜>"),
    ("title", "<｜title｜>"),
    ("read_url", "<｜read_url｜>"),
];

/// The special token for an internal task name, `None` when the name is not
/// one of the six (Python's `DS_TASK_SP_TOKENS.get(name)`).
#[must_use]
pub fn task_token(name: &str) -> Option<&'static str> {
    DS_TASK_SP_TOKENS
        .iter()
        .find(|(task, _)| *task == name)
        .map(|(_, token)| *token)
}

/// Whether `name` is one of the six internal task names (Python's
/// `VALID_TASKS`).
#[must_use]
pub fn is_valid_task(name: &str) -> bool {
    task_token(name).is_some()
}

// Message templates (basalt @ 0db0a4faa serve/models/deepseek41_encoding.py
// 59-71); the `{placeholders}` stay verbatim.
pub const SYSTEM_MSG_TEMPLATE: &str = "{content}";
pub const USER_MSG_TEMPLATE: &str = "{content}";
pub const LATEST_REMINDER_MSG_TEMPLATE: &str = "{content}";
/// The Python builds this one as `"{reasoning}{content}{tool_calls}" + eos_token`.
pub const ASSISTANT_MSG_TEMPLATE: &str = "{reasoning}{content}{tool_calls}<｜end▁of▁sentence｜>";
pub const ASSISTANT_MSG_WO_EOS_TEMPLATE: &str = "{reasoning}{content}{tool_calls}";
pub const THINKING_TEMPLATE: &str = "{reasoning_content}";
pub const RESPONSE_FORMAT_TEMPLATE: &str =
    "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema}";
pub const TOOL_OUTPUT_TEMPLATE: &str = "<tool_result>{content}</tool_result>";

/// Carries the exact message of the Python exception; `Display` prints it.
#[derive(Debug)]
pub struct EncodeError(pub String);

impl std::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EncodeError {}

/// The two values `encode_messages` accepts for `thinking_mode` (Python 599).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Thinking,
    Chat,
}

impl Mode {
    /// The mode named by `s` (basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py`
    /// 599-600).
    ///
    /// # Errors
    ///
    /// Any other string: Python raises a `ValueError` whose message is
    /// `Invalid thinking_mode` followed by the offending value in backticks.
    pub fn parse(s: &str) -> Result<Mode, EncodeError> {
        match s {
            "thinking" => Ok(Mode::Thinking),
            "chat" => Ok(Mode::Chat),
            other => Err(EncodeError(format!("Invalid thinking_mode `{other}`"))),
        }
    }
}

/// The keyword arguments of `encode_messages` (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 815-822).
#[derive(Debug)]
pub struct EncodeOptions {
    /// Python has no default for this (a required argument); [`Default`]
    /// picks [`Mode::Thinking`].
    pub thinking_mode: Mode,
    /// Python's `reasoning_effort`: a string or an int, `None` when absent.
    pub reasoning_effort: Option<serde_json::Value>,
    /// Python default `True`.
    pub drop_thinking: bool,
    /// Python default `True`.
    pub add_default_bos_token: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            thinking_mode: Mode::Thinking,
            reasoning_effort: None,
            drop_thinking: true,
            add_default_bos_token: true,
        }
    }
}
