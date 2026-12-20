//! The Gemma 4 family.

use flowtilla_engine::family::DialectSpec;

pub mod engines;

/// The `Gemma4` dialect's stop texts (`gemma4.py`:
/// `stop_texts = (END_TURN, EOS, RESPONSE)`).
pub const GEMMA4_STOP_TEXTS: [&str; 3] = [
    flowtilla_models::gemma4_dialect::END_TURN,
    flowtilla_models::gemma4_dialect::EOS,
    flowtilla_models::gemma4_dialect::RESPONSE,
];

/// Python's `Gemma4` class attributes as a [`DialectSpec`]; each field names
/// where its value comes from.
pub static SPEC: DialectSpec = DialectSpec {
    // gemma4.py: `name = "gemma4"`.
    name: flowtilla_models::gemma4_dialect::NAME,
    // gemma4.py: `stop_texts`.
    stop_texts: &GEMMA4_STOP_TEXTS,
    // gemma4.py: `reasoning_close`.
    reasoning_close: flowtilla_models::gemma4_dialect::REASONING_CLOSE,
    // base default.
    reasoning_wrap_up: "",
    // base default.
    answer_lead: "",
    // base default.
    reasoning_ban: flowtilla_models::gemma4_dialect::REASONING_BAN,
    // base default.
    forced_call_ends_reply: flowtilla_models::gemma4_dialect::FORCED_CALL_ENDS_REPLY,
    // base default.
    nothink_lead: flowtilla_models::gemma4_dialect::NOTHINK_LEAD,
    // gemma4.py: `call_newlines`.
    call_newlines: flowtilla_models::gemma4_dialect::CALL_NEWLINES,
    // base default.
    thinks_in_blocks: false,
    // base default.
    minimal_effort: false,
    // gemma4.py: `image_pad`.
    image_pad: flowtilla_models::gemma4_dialect::IMAGE_PAD,
    // gemma4.py: `image_start`.
    image_start: flowtilla_models::gemma4_dialect::IMAGE,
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
    caps: flowtilla_models::gemma4_dialect::CAPS,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_fields_match_the_models_crate_constants() {
        assert_eq!(SPEC.name, flowtilla_models::gemma4_dialect::NAME);
        assert_eq!(SPEC.stop_texts, flowtilla_models::gemma4_dialect::STOP_TEXTS);
        assert_eq!(SPEC.reasoning_close, flowtilla_models::gemma4_dialect::REASONING_CLOSE);
        assert_eq!(SPEC.reasoning_ban, flowtilla_models::gemma4_dialect::REASONING_BAN);
        assert_eq!(
            SPEC.forced_call_ends_reply,
            flowtilla_models::gemma4_dialect::FORCED_CALL_ENDS_REPLY
        );
        assert_eq!(SPEC.nothink_lead, flowtilla_models::gemma4_dialect::NOTHINK_LEAD);
        assert_eq!(SPEC.call_newlines, flowtilla_models::gemma4_dialect::CALL_NEWLINES);
        assert_eq!(SPEC.image_pad, flowtilla_models::gemma4_dialect::IMAGE_PAD);
        assert_eq!(SPEC.image_start, flowtilla_models::gemma4_dialect::IMAGE);
        assert_eq!(SPEC.caps, flowtilla_models::gemma4_dialect::CAPS);
    }
}
