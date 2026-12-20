//! The Qwen4 family.

use flowtilla_engine::family::DialectSpec;

pub mod engines;

/// The dialect's stop texts both ported Qwen dialects spell
/// (`stop_texts` in `qwen4.py` and `qwen.py`), as
/// `qwen_dialect::STOP_TEXTS` spells them.
pub const STOP_TEXTS: [&str; 2] = flowtilla_models::qwen_dialect::STOP_TEXTS;

/// The tags the reply parser reads by id, in Python's `MARKED` order
/// (`qwen4.py`).
pub const MARKED_TAGS: [&str; 4] = ["<think>", "</think>", "<tool_call>", "</tool_call>"];

/// Python's `Qwen4` class attributes as a [`DialectSpec`]; `Qwen4` subclasses
/// `Qwen`, so fields it does not set come from `qwen.py` or the base
/// `Dialect` default. Each field names where its value comes from.
pub static SPEC: DialectSpec = DialectSpec {
    // qwen4.py: `name = "qwen4"`.
    name: "qwen4",
    // qwen.py: `stop_texts` (inherited from `Qwen`).
    stop_texts: &STOP_TEXTS,
    // qwen4.py: `reasoning_close`.
    reasoning_close: "</think>",
    // qwen4.py: `reasoning_wrap_up`.
    reasoning_wrap_up: "\n\nI have thought about this long enough; time to give my answer.</think>",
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
    // qwen.py: `video_pad` (inherited from `Qwen`).
    video_pad: flowtilla_models::qwen_dialect::VIDEO_PAD,
    // qwen.py: `video_marker` (inherited from `Qwen`).
    video_marker: flowtilla_models::qwen_dialect::VIDEO_MARKER,
    // qwen4.py: `video_max_tokens`.
    video_max_tokens: flowtilla_models::qwen4_dialect::VIDEO_MAX_TOKENS,
    // base default.
    vision_layers_key: "",
    // qwen4.py: `marked_controls = MARKED`.
    marked_controls: &MARKED_TAGS,
    // qwen.py: `caps` (inherited from `Qwen`, all true).
    caps: flowtilla_models::qwen_dialect::CAPS,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_fields_match_the_models_crate_constants() {
        assert_eq!(SPEC.stop_texts, flowtilla_models::qwen_dialect::STOP_TEXTS);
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
        assert_eq!(SPEC.video_max_tokens, flowtilla_models::qwen4_dialect::VIDEO_MAX_TOKENS);
        assert_eq!(SPEC.marked_controls, MARKED_TAGS);
        let marked: Vec<&str> = flowtilla_models::qwen4_dialect::MARKED
            .iter()
            .map(|(tag, _)| *tag)
            .collect();
        assert_eq!(SPEC.marked_controls, marked.as_slice());
        assert_eq!(SPEC.caps, flowtilla_models::qwen_dialect::CAPS);
    }
}
