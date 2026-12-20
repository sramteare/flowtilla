//! The Qwen4 family.

use flowtilla_engine::family::DialectSpec;

pub mod dialect;
pub mod encoding;
pub mod engines;

/// The dialect's stop texts both ported Qwen dialects spell
/// (`stop_texts` in `qwen4.py` and `qwen.py`), as
/// `crate::qwen::dialect::STOP_TEXTS` spells them.
pub const STOP_TEXTS: [&str; 2] = crate::qwen::dialect::STOP_TEXTS;

/// The tags the reply parser reads by id, in Python's `MARKED` order
/// (`qwen4.py`).
pub const MARKED_TAGS: [&str; 4] = ["<think>", "</think>", "<tool_call>", "</tool_call>"];

/// Python's `Qwen4` class attributes as a [`DialectSpec`]; `Qwen4` subclasses
/// `Qwen`, so fields it does not set come from `qwen.py` or the base
/// `Dialect` default. Each field names where its value comes from.
pub static SPEC: DialectSpec = DialectSpec {
    // qwen4.py: `name = "qwen4"`.
    name: "qwen4",
    // qwen4.py: `reasoning_close`.
    reasoning_close: "</think>",
    // base default (inherited from `Dialect`).
    answer_lead: crate::qwen::dialect::ANSWER_LEAD,
    // qwen4.py: `reasoning_wrap_up`.
    reasoning_wrap_up: "\n\nI have thought about this long enough; time to give my answer.</think>",
    // qwen.py: `stop_texts` (inherited from `Qwen`).
    stop_texts: &STOP_TEXTS,
    // base default (inherited from `Dialect`).
    reasoning_ban: crate::qwen::dialect::REASONING_BAN,
    // base default (inherited from `Dialect`).
    forced_call_ends_reply: crate::qwen::dialect::FORCED_CALL_ENDS_REPLY,
    // qwen4.py: `video_max_tokens`.
    video_max_tokens: crate::qwen4::dialect::VIDEO_MAX_TOKENS,
    // base default (inherited from `Dialect`).
    nothink_lead: crate::qwen::dialect::NOTHINK_LEAD,
    // base default (inherited from `Dialect`).
    call_newlines: 2,
    // base default (inherited from `Dialect`).
    thinks_in_blocks: crate::qwen::dialect::THINKS_IN_BLOCKS,
    // qwen4.py: `marked_controls = MARKED`.
    marked_controls: &MARKED_TAGS,
    // base default (inherited from `Dialect`).
    minimal_effort: crate::qwen::dialect::MINIMAL_EFFORT,
    // base default (inherited from `Dialect`).
    image_pad: crate::qwen::dialect::IMAGE_PAD,
    // base default (inherited from `Dialect`).
    image_start: crate::qwen::dialect::IMAGE_START,
    // qwen.py: `video_pad` (inherited from `Qwen`).
    video_pad: crate::qwen::dialect::VIDEO_PAD,
    // qwen.py: `video_marker` (inherited from `Qwen`).
    video_marker: crate::qwen::dialect::VIDEO_MARKER,
    // base default.
    vision_layers_key: "",
    // qwen.py: `caps` (inherited from `Qwen`, all true).
    caps: crate::qwen::dialect::CAPS,
};
