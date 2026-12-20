//! The Qwen family.

use flowtilla_engine::family::DialectSpec;

pub mod engines;

/// The Qwen dialect's stop texts (`qwen.py`: `stop_texts`), as
/// `qwen_dialect::STOP_TEXTS` spells them.
pub const STOP_TEXTS: [&str; 2] = flowtilla_models::qwen_dialect::STOP_TEXTS;

/// Python's `Qwen` class attributes as a [`DialectSpec`]; each field names
/// where its value comes from.
pub static SPEC: DialectSpec = DialectSpec {
    // qwen.py: `name = "qwen"`.
    name: flowtilla_models::qwen_dialect::NAME,
    // qwen.py: `stop_texts`.
    stop_texts: &STOP_TEXTS,
    // qwen.py: `reasoning_close`.
    reasoning_close: flowtilla_models::qwen_dialect::REASONING_CLOSE,
    // qwen.py: `reasoning_wrap_up`.
    reasoning_wrap_up: flowtilla_models::qwen_dialect::REASONING_WRAP_UP,
    // base default (inherited from `Dialect`).
    answer_lead: flowtilla_models::qwen_dialect::ANSWER_LEAD,
    // base default (inherited from `Dialect`).
    reasoning_ban: flowtilla_models::qwen_dialect::REASONING_BAN,
    // base default (inherited from `Dialect`).
    forced_call_ends_reply: flowtilla_models::qwen_dialect::FORCED_CALL_ENDS_REPLY,
    // base default (inherited from `Dialect`).
    nothink_lead: flowtilla_models::qwen_dialect::NOTHINK_LEAD,
    // base default (inherited from `Dialect`).
    call_newlines: 2,
    // base default (inherited from `Dialect`).
    thinks_in_blocks: flowtilla_models::qwen_dialect::THINKS_IN_BLOCKS,
    // base default (inherited from `Dialect`).
    minimal_effort: flowtilla_models::qwen_dialect::MINIMAL_EFFORT,
    // base default (inherited from `Dialect`).
    image_pad: flowtilla_models::qwen_dialect::IMAGE_PAD,
    // base default (inherited from `Dialect`).
    image_start: flowtilla_models::qwen_dialect::IMAGE_START,
    // qwen.py: `video_pad`.
    video_pad: flowtilla_models::qwen_dialect::VIDEO_PAD,
    // qwen.py: `video_marker`.
    video_marker: flowtilla_models::qwen_dialect::VIDEO_MARKER,
    // base default (inherited from `Dialect`).
    video_max_tokens: 0,
    // base default.
    vision_layers_key: "",
    // base default (inherited from `Dialect`).
    marked_controls: &flowtilla_models::qwen_dialect::MARKED_CONTROLS,
    // qwen.py: `caps` (all true).
    caps: flowtilla_models::qwen_dialect::CAPS,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_fields_match_the_models_crate_constants() {
        assert_eq!(SPEC.name, flowtilla_models::qwen_dialect::NAME);
        assert_eq!(SPEC.stop_texts, flowtilla_models::qwen_dialect::STOP_TEXTS);
        assert_eq!(SPEC.reasoning_close, flowtilla_models::qwen_dialect::REASONING_CLOSE);
        assert_eq!(
            SPEC.reasoning_wrap_up,
            flowtilla_models::qwen_dialect::REASONING_WRAP_UP
        );
        assert_eq!(SPEC.answer_lead, flowtilla_models::qwen_dialect::ANSWER_LEAD);
        assert_eq!(SPEC.reasoning_ban, flowtilla_models::qwen_dialect::REASONING_BAN);
        assert_eq!(
            SPEC.forced_call_ends_reply,
            flowtilla_models::qwen_dialect::FORCED_CALL_ENDS_REPLY
        );
        assert_eq!(SPEC.nothink_lead, flowtilla_models::qwen_dialect::NOTHINK_LEAD);
        assert_eq!(
            i32::try_from(SPEC.call_newlines).unwrap_or(i32::MAX),
            flowtilla_models::qwen_dialect::CALL_NEWLINES
        );
        assert_eq!(SPEC.thinks_in_blocks, flowtilla_models::qwen_dialect::THINKS_IN_BLOCKS);
        assert_eq!(SPEC.minimal_effort, flowtilla_models::qwen_dialect::MINIMAL_EFFORT);
        assert_eq!(SPEC.image_pad, flowtilla_models::qwen_dialect::IMAGE_PAD);
        assert_eq!(SPEC.image_start, flowtilla_models::qwen_dialect::IMAGE_START);
        assert_eq!(SPEC.video_pad, flowtilla_models::qwen_dialect::VIDEO_PAD);
        assert_eq!(SPEC.video_marker, flowtilla_models::qwen_dialect::VIDEO_MARKER);
        assert_eq!(
            i32::try_from(SPEC.video_max_tokens).unwrap_or(i32::MAX),
            flowtilla_models::qwen_dialect::VIDEO_MAX_TOKENS
        );
        assert_eq!(SPEC.marked_controls, flowtilla_models::qwen_dialect::MARKED_CONTROLS);
        assert_eq!(SPEC.caps, flowtilla_models::qwen_dialect::CAPS);
    }
}
