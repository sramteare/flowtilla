//! The Gemma 4 family.

use flowtilla_engine::family::DialectSpec;

pub mod dialect;
pub mod engines;

/// The `Gemma4` dialect's stop texts (`gemma4.py`:
/// `stop_texts = (END_TURN, EOS, RESPONSE)`).
pub const GEMMA4_STOP_TEXTS: [&str; 3] = [
    crate::gemma4::dialect::END_TURN,
    crate::gemma4::dialect::EOS,
    crate::gemma4::dialect::RESPONSE,
];

/// Python's `Gemma4` class attributes as a [`DialectSpec`]; each field names
/// where its value comes from.
pub static SPEC: DialectSpec = DialectSpec {
    // gemma4.py: `name = "gemma4"`.
    name: crate::gemma4::dialect::NAME,
    // gemma4.py: `stop_texts`.
    stop_texts: &GEMMA4_STOP_TEXTS,
    // gemma4.py: `reasoning_close`.
    reasoning_close: crate::gemma4::dialect::REASONING_CLOSE,
    // base default.
    reasoning_wrap_up: "",
    // base default.
    answer_lead: "",
    // base default.
    reasoning_ban: crate::gemma4::dialect::REASONING_BAN,
    // base default.
    forced_call_ends_reply: crate::gemma4::dialect::FORCED_CALL_ENDS_REPLY,
    // base default.
    nothink_lead: crate::gemma4::dialect::NOTHINK_LEAD,
    // gemma4.py: `call_newlines`.
    call_newlines: crate::gemma4::dialect::CALL_NEWLINES,
    // base default.
    thinks_in_blocks: false,
    // base default.
    minimal_effort: false,
    // gemma4.py: `image_pad`.
    image_pad: crate::gemma4::dialect::IMAGE_PAD,
    // gemma4.py: `image_start`.
    image_start: crate::gemma4::dialect::IMAGE,
    // base default.
    video_pad: "",
    // base default.
    video_marker: "",
    // base default.
    video_max_tokens: 0,
    // base default.
    vision_layers_key: "",
    // base default.
    marked_controls: &[],
    // gemma4.py: `caps`.
    caps: crate::gemma4::dialect::CAPS,
};
