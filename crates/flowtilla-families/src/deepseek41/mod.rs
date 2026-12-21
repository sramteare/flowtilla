//! The `DeepSeek41` family.

use flowtilla_engine::family::DialectSpec;

pub mod completion;
pub mod dialect;
pub mod encoding;
pub mod engines;
pub mod images;
pub mod tools;

/// The `DeepSeek41` dialect's stop texts (`deepseek41.py`:
/// `stop_texts = (EOS,)`, the encoder's end-of-sentence token).
pub const DEEPSEEK41_STOP_TEXTS: [&str; 1] = [crate::deepseek41::dialect::EOS];

/// Python's `DeepSeek41` class attributes as a [`DialectSpec`]; each field
/// names where its value comes from.
pub static SPEC: DialectSpec = DialectSpec {
    // deepseek41.py: `name = "deepseek41"`.
    name: crate::deepseek41::dialect::NAME,
    // deepseek41.py: `stop_texts`.
    stop_texts: &DEEPSEEK41_STOP_TEXTS,
    // deepseek41.py: `reasoning_close`.
    reasoning_close: crate::deepseek41::dialect::REASONING_CLOSE,
    // base default.
    reasoning_wrap_up: "",
    // base default.
    answer_lead: "",
    // base default.
    reasoning_ban: "",
    // deepseek41.py: `forced_call_ends_reply`.
    forced_call_ends_reply: crate::deepseek41::dialect::FORCED_CALL_ENDS_REPLY,
    // deepseek41.py: `nothink_lead`.
    nothink_lead: crate::deepseek41::dialect::NOTHINK_LEAD,
    // base default.
    call_newlines: 2,
    // base default.
    thinks_in_blocks: false,
    // base default.
    minimal_effort: false,
    // deepseek41.py: `image_pad`.
    image_pad: crate::deepseek41::dialect::IMAGE_PAD,
    // deepseek41.py: `image_start`.
    image_start: crate::deepseek41::dialect::IMAGE_START,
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
    // deepseek41.py: `caps` (all true).
    caps: crate::deepseek41::dialect::CAPS,
};
