//! The Mistral 5 family.

use flowtilla_engine::family::DialectSpec;

pub mod dialect;
pub mod engines;
pub mod parser;
pub mod render;

/// The `Mistral5` dialect's stop texts (`mistral5.py`: `stop_texts = (EOS,)`).
pub const MISTRAL5_STOP_TEXTS: [&str; 1] = [crate::mistral5::render::EOS];

/// Python's `Mistral5` class attributes as a [`DialectSpec`]; each field
/// names where its value comes from.
pub static SPEC: DialectSpec = DialectSpec {
    // mistral5.py: `name = "mistral5"`.
    name: crate::mistral5::dialect::NAME,
    // mistral5.py: `stop_texts`.
    stop_texts: &MISTRAL5_STOP_TEXTS,
    // mistral5.py: `reasoning_close`.
    reasoning_close: crate::mistral5::render::THINK_END,
    // base default.
    reasoning_wrap_up: "",
    // base default.
    answer_lead: "",
    // mistral5.py: `reasoning_ban`.
    reasoning_ban: crate::mistral5::render::THINK,
    // base default.
    forced_call_ends_reply: false,
    // base default.
    nothink_lead: "",
    // mistral5.py: `call_newlines`.
    call_newlines: 0,
    // base default.
    thinks_in_blocks: false,
    // base default.
    minimal_effort: false,
    // mistral5.py: `image_pad`.
    image_pad: crate::mistral5::dialect::IMAGE_PAD,
    // mistral5.py: `image_start`.
    image_start: "",
    // base default.
    video_pad: "",
    // base default.
    video_marker: "",
    // base default.
    video_max_tokens: 0,
    // mistral5.py: `vision_layers_key`.
    vision_layers_key: crate::mistral5::dialect::VISION_LAYERS_KEY,
    // base default.
    marked_controls: &[],
    // mistral5.py: `caps` (all true).
    caps: crate::mistral5::dialect::CAPS,
};
