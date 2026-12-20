//! The Qwen family.

use flowtilla_engine::family::DialectSpec;

pub mod dialect;
pub mod engines;

/// The Qwen dialect's stop texts (`qwen.py`: `stop_texts`), as
/// `dialect::STOP_TEXTS` spells them.
pub const STOP_TEXTS: [&str; 2] = crate::qwen::dialect::STOP_TEXTS;

/// Python's `Qwen` class attributes as a [`DialectSpec`]; each field names
/// where its value comes from.
pub static SPEC: DialectSpec = DialectSpec {
    // qwen.py: `name = "qwen"`.
    name: crate::qwen::dialect::NAME,
    // qwen.py: `stop_texts`.
    stop_texts: &STOP_TEXTS,
    // qwen.py: `reasoning_close`.
    reasoning_close: crate::qwen::dialect::REASONING_CLOSE,
    // qwen.py: `reasoning_wrap_up`.
    reasoning_wrap_up: crate::qwen::dialect::REASONING_WRAP_UP,
    // base default (inherited from `Dialect`).
    answer_lead: crate::qwen::dialect::ANSWER_LEAD,
    // base default (inherited from `Dialect`).
    reasoning_ban: crate::qwen::dialect::REASONING_BAN,
    // base default (inherited from `Dialect`).
    forced_call_ends_reply: crate::qwen::dialect::FORCED_CALL_ENDS_REPLY,
    // base default (inherited from `Dialect`).
    nothink_lead: crate::qwen::dialect::NOTHINK_LEAD,
    // base default (inherited from `Dialect`).
    call_newlines: 2,
    // base default (inherited from `Dialect`).
    thinks_in_blocks: crate::qwen::dialect::THINKS_IN_BLOCKS,
    // base default (inherited from `Dialect`).
    minimal_effort: crate::qwen::dialect::MINIMAL_EFFORT,
    // base default (inherited from `Dialect`).
    image_pad: crate::qwen::dialect::IMAGE_PAD,
    // base default (inherited from `Dialect`).
    image_start: crate::qwen::dialect::IMAGE_START,
    // qwen.py: `video_pad`.
    video_pad: crate::qwen::dialect::VIDEO_PAD,
    // qwen.py: `video_marker`.
    video_marker: crate::qwen::dialect::VIDEO_MARKER,
    // base default (inherited from `Dialect`).
    video_max_tokens: 0,
    // base default.
    vision_layers_key: "",
    // base default (inherited from `Dialect`).
    marked_controls: &crate::qwen::dialect::MARKED_CONTROLS,
    // qwen.py: `caps` (all true).
    caps: crate::qwen::dialect::CAPS,
};
