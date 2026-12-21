//! The `Ernie55` family.

use flowtilla_engine::family::DialectSpec;

pub mod dialect;
pub mod engines;
pub(crate) mod pyjson;

/// The `Ernie55` dialect's stop texts (`serve/models/ernie55.py::Ernie55.stop_texts`:
/// `stop_texts = (END, MASK)`).
pub const ERNIE55_STOP_TEXTS: [&str; 2] = [crate::ernie55::dialect::END, crate::ernie55::dialect::MASK];

/// Python's `Ernie55` class attributes as a [`DialectSpec`]; each field
/// names where its value comes from.
pub static SPEC: DialectSpec = DialectSpec {
    // `serve/models/ernie55.py::Ernie55.name`
    name: crate::ernie55::dialect::NAME,
    // `serve/models/ernie55.py::Ernie55.stop_texts`
    stop_texts: &ERNIE55_STOP_TEXTS,
    // `serve/models/ernie55.py::Ernie55.reasoning_close`
    reasoning_close: crate::ernie55::dialect::REASONING_CLOSE,
    // base default.
    reasoning_wrap_up: "",
    // base default.
    answer_lead: "",
    // base default.
    reasoning_ban: "",
    // `serve/models/ernie55.py::Ernie55.forced_call_ends_reply`
    forced_call_ends_reply: crate::ernie55::dialect::FORCED_CALL_ENDS_REPLY,
    // base default.
    nothink_lead: "",
    // `serve/models/ernie55.py::Ernie55.call_newlines`
    call_newlines: crate::ernie55::dialect::CALL_NEWLINES,
    // base default.
    thinks_in_blocks: false,
    // base default.
    minimal_effort: false,
    // base default.
    image_pad: crate::ernie55::dialect::IMAGE_PAD,
    // base default.
    image_start: crate::ernie55::dialect::IMAGE_START,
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
    // `serve/models/ernie55.py::Ernie55.caps`
    caps: crate::ernie55::dialect::CAPS,
};
