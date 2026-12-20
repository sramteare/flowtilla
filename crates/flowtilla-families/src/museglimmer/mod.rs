//! The `MuseGlimmer` family.

use flowtilla_engine::family::DialectSpec;

pub mod engines;

/// The `MuseGlimmer` dialect's stop texts (`museglimmer.py`:
/// `stop_texts = (EOT, END_TEXT)`).
pub const MUSEGLIMMER_STOP_TEXTS: [&str; 2] = [
    flowtilla_models::museglimmer_dialect::EOT,
    flowtilla_models::museglimmer_dialect::END_TEXT,
];

/// Python's `MuseGlimmer` class attributes as a [`DialectSpec`]; each field
/// names where its value comes from.
pub static SPEC: DialectSpec = DialectSpec {
    // museglimmer.py: `name = "museglimmer"`.
    name: flowtilla_models::museglimmer_dialect::NAME,
    // museglimmer.py: `stop_texts`.
    stop_texts: &MUSEGLIMMER_STOP_TEXTS,
    // museglimmer.py: `reasoning_close`.
    reasoning_close: flowtilla_models::museglimmer_dialect::REASONING_CLOSE,
    // base default.
    reasoning_wrap_up: "",
    // museglimmer.py: `answer_lead`.
    answer_lead: flowtilla_models::museglimmer_dialect::ANSWER_LEAD,
    // base default.
    reasoning_ban: "",
    // base default.
    forced_call_ends_reply: false,
    // base default.
    nothink_lead: "",
    // museglimmer.py: `call_newlines`.
    call_newlines: 0,
    // base default.
    thinks_in_blocks: false,
    // base default.
    minimal_effort: false,
    // museglimmer.py: `image_pad`.
    image_pad: flowtilla_models::museglimmer_dialect::IMAGE_PAD,
    // museglimmer.py: `image_start`.
    image_start: "",
    // museglimmer.py: `video_pad`.
    video_pad: flowtilla_models::museglimmer_dialect::VIDEO_PAD,
    // museglimmer.py: `video_marker`.
    video_marker: flowtilla_models::museglimmer_dialect::VIDEO_MARKER,
    // base default.
    video_max_tokens: 0,
    // museglimmer.py: `vision_layers_key`.
    vision_layers_key: flowtilla_models::museglimmer_dialect::VISION_LAYERS_KEY,
    // base default.
    marked_controls: &[],
    // museglimmer.py: `caps` (all true).
    caps: flowtilla_models::museglimmer_dialect::CAPS,
};
