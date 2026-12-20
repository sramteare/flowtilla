//! The `DeepSeek41` family.

use flowtilla_engine::family::DialectSpec;

pub mod engines;

/// The `DeepSeek41` dialect's stop texts (`deepseek41.py`:
/// `stop_texts = (EOS,)`, the encoder's end-of-sentence token).
pub const DEEPSEEK41_STOP_TEXTS: [&str; 1] = [flowtilla_models::deepseek41_dialect::EOS];

/// Python's `DeepSeek41` class attributes as a [`DialectSpec`]; each field
/// names where its value comes from.
pub static SPEC: DialectSpec = DialectSpec {
    // deepseek41.py: `name = "deepseek41"`.
    name: flowtilla_models::deepseek41_dialect::NAME,
    // deepseek41.py: `stop_texts`.
    stop_texts: &DEEPSEEK41_STOP_TEXTS,
    // deepseek41.py: `reasoning_close`.
    reasoning_close: flowtilla_models::deepseek41_dialect::REASONING_CLOSE,
    // base default.
    reasoning_wrap_up: "",
    // base default.
    answer_lead: "",
    // base default.
    reasoning_ban: "",
    // deepseek41.py: `forced_call_ends_reply`.
    forced_call_ends_reply: flowtilla_models::deepseek41_dialect::FORCED_CALL_ENDS_REPLY,
    // deepseek41.py: `nothink_lead`.
    nothink_lead: flowtilla_models::deepseek41_dialect::NOTHINK_LEAD,
    // base default.
    call_newlines: 2,
    // base default.
    thinks_in_blocks: false,
    // base default.
    minimal_effort: false,
    // deepseek41.py: `image_pad`.
    image_pad: flowtilla_models::deepseek41_dialect::IMAGE_PAD,
    // deepseek41.py: `image_start`.
    image_start: flowtilla_models::deepseek41_dialect::IMAGE_START,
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
    caps: flowtilla_models::deepseek41_dialect::CAPS,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_fields_match_the_models_crate_constants() {
        assert_eq!(SPEC.name, flowtilla_models::deepseek41_dialect::NAME);
        assert_eq!(SPEC.stop_texts, flowtilla_models::deepseek41_dialect::STOP_TEXTS);
        assert_eq!(
            SPEC.reasoning_close,
            flowtilla_models::deepseek41_dialect::REASONING_CLOSE
        );
        assert_eq!(
            SPEC.forced_call_ends_reply,
            flowtilla_models::deepseek41_dialect::FORCED_CALL_ENDS_REPLY
        );
        assert_eq!(SPEC.nothink_lead, flowtilla_models::deepseek41_dialect::NOTHINK_LEAD);
        assert_eq!(SPEC.image_pad, flowtilla_models::deepseek41_dialect::IMAGE_PAD);
        assert_eq!(SPEC.image_start, flowtilla_models::deepseek41_dialect::IMAGE_START);
        assert_eq!(SPEC.caps, flowtilla_models::deepseek41_dialect::CAPS);
    }
}
