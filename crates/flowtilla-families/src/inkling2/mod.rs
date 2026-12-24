//! The `Inkling2` family.

use flowtilla_engine::family::DialectSpec;

/// The parser and dialect helpers from `serve/models/inkling2.py::Inkling2`.
pub mod dialect;

/// The block parser from `serve/models/inkling2.py::_Blocks`.
pub mod blocks;

/// The composite parser from `serve/models/inkling2.py::Inkling2Parser`.
pub mod parser;

/// The XML-written call parser from `serve/models/inkling2.py::_XmlCalls`.
pub mod xml_calls;

/// The engine renderer from `serve/models/inkling2.py::Inkling2.template`.
pub mod engines;

/// The stop texts from `serve/models/inkling2.py::Inkling2.stop_texts`.
pub const INKLING2_STOP_TEXTS: [&str; 1] = crate::inkling2::dialect::STOP_TEXTS;

/// The class attributes from `serve/models/inkling2.py::Inkling2` as a [`DialectSpec`].
pub static SPEC: DialectSpec = DialectSpec {
    // serve/models/inkling2.py::Inkling2.name
    name: crate::inkling2::dialect::NAME,
    // serve/models/inkling2.py::Inkling2.stop_texts
    stop_texts: &INKLING2_STOP_TEXTS,
    // serve/models/inkling2.py::Inkling2.reasoning_close
    reasoning_close: crate::inkling2::dialect::REASONING_CLOSE,
    // serve/models/inkling2.py::Inkling2.reasoning_wrap_up (base default)
    reasoning_wrap_up: "",
    // serve/models/inkling2.py::Inkling2.answer_lead
    answer_lead: crate::inkling2::dialect::ANSWER_LEAD,
    // serve/models/inkling2.py::Inkling2.reasoning_ban
    reasoning_ban: crate::inkling2::dialect::REASONING_BAN,
    // base default
    forced_call_ends_reply: false,
    // base default
    nothink_lead: "",
    // serve/models/inkling2.py::Inkling2.call_newlines
    call_newlines: crate::inkling2::dialect::CALL_NEWLINES,
    // serve/models/inkling2.py::Inkling2.thinks_in_blocks
    thinks_in_blocks: crate::inkling2::dialect::THINKS_IN_BLOCKS,
    // serve/models/inkling2.py::Inkling2.minimal_effort
    minimal_effort: crate::inkling2::dialect::MINIMAL_EFFORT,
    // serve/models/inkling2.py::Inkling2.image_pad
    image_pad: crate::inkling2::dialect::IMAGE_PAD,
    // serve/models/inkling2.py::Inkling2.image_start
    image_start: crate::inkling2::dialect::IMAGE_START,
    // base default
    video_pad: "",
    // base default
    video_marker: "",
    // base default
    video_max_tokens: 0,
    // base default
    vision_layers_key: "",
    // base default
    marked_controls: &[],
    // serve/models/inkling2.py::Inkling2.caps
    caps: crate::inkling2::dialect::CAPS,
};
