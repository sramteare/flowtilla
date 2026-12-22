//! The `Glm5Next` family.

use flowtilla_engine::family::DialectSpec;

/// The parser and dialect helpers from `serve/models/glm5next.py::GlmParser` and `::Glm5Next`.
pub mod dialect;
/// The engine renderer and family wiring from `serve/models/glm5next.py::Glm5Next.template`.
pub mod engines;

/// The stop texts from `serve/models/glm5next.py::Glm5Next.stop_texts`.
pub const GLM5NEXT_STOP_TEXTS: [&str; 3] = crate::glm5next::dialect::STOP_TEXTS;

/// The class attributes from `serve/models/glm5next.py::Glm5Next` as a [`DialectSpec`].
pub static SPEC: DialectSpec = DialectSpec {
    // serve/models/glm5next.py::Glm5Next.name
    name: crate::glm5next::dialect::NAME,
    // serve/models/glm5next.py::Glm5Next.stop_texts
    stop_texts: &GLM5NEXT_STOP_TEXTS,
    // serve/models/glm5next.py::Glm5Next.reasoning_close
    reasoning_close: crate::glm5next::dialect::REASONING_CLOSE,
    // base default
    reasoning_wrap_up: "",
    // base default
    answer_lead: "",
    // base default
    reasoning_ban: "",
    // base default
    forced_call_ends_reply: false,
    // base default
    nothink_lead: "",
    // serve/models/glm5next.py::Glm5Next.call_newlines
    call_newlines: crate::glm5next::dialect::CALL_NEWLINES,
    // base default
    thinks_in_blocks: false,
    // base default
    minimal_effort: false,
    // serve/models/glm5next.py::Glm5Next.image_pad
    image_pad: crate::glm5next::dialect::IMAGE_PAD,
    // serve/models/glm5next.py::Glm5Next.image_start
    image_start: crate::glm5next::dialect::IMAGE_START,
    // serve/models/glm5next.py::Glm5Next.video_pad
    video_pad: crate::glm5next::dialect::VIDEO_PAD,
    // serve/models/glm5next.py::Glm5Next.video_marker
    video_marker: crate::glm5next::dialect::VIDEO_MARKER,
    // base default
    video_max_tokens: 0,
    // base default
    vision_layers_key: "",
    // base default
    marked_controls: &[],
    // serve/models/glm5next.py::Glm5Next.caps
    caps: crate::glm5next::dialect::CAPS,
};
