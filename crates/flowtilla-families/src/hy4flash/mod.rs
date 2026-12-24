//! The Hy4-flash family.

use std::sync::OnceLock;

use flowtilla_engine::family::DialectSpec;

use dialect::Tags;

/// The parser and dialect helpers from serve/models/hy4flash.py.
pub mod dialect;
/// The engine renderer and family wiring from serve/models/hy4flash.py.
pub mod engines;

/// The class attributes from `serve/models/hy4flash.py::Hy4Flash` for the official suffix.
pub static SPEC: DialectSpec = DialectSpec {
    name: dialect::NAME,
    stop_texts: &["<｜hy_end:opensource｜>"],
    reasoning_close: "</think:opensource>",
    reasoning_wrap_up: "",
    answer_lead: "",
    reasoning_ban: "",
    forced_call_ends_reply: false,
    nothink_lead: "",
    call_newlines: dialect::CALL_NEWLINES,
    thinks_in_blocks: false,
    minimal_effort: false,
    image_pad: "<｜hy_image▁pad:opensource｜>",
    image_start: "<｜hy_image▁start:opensource｜>",
    video_pad: "",
    video_marker: "",
    video_max_tokens: 0,
    vision_layers_key: "",
    marked_controls: &[],
    caps: dialect::CAPS,
};

static PACK_SPEC: OnceLock<(String, &'static DialectSpec)> = OnceLock::new();

fn leaked_spec(tags: &Tags) -> &'static DialectSpec {
    let end: &'static str = Box::leak(tags.end.clone().into_boxed_str());
    let think_end: &'static str = Box::leak(tags.think_end.clone().into_boxed_str());
    let image_pad: &'static str = Box::leak(tags.image_pad.clone().into_boxed_str());
    let image_start: &'static str = Box::leak(tags.image_start.clone().into_boxed_str());
    let stop_texts: &'static [&'static str] = Box::leak(Box::new([end]));
    Box::leak(Box::new(DialectSpec {
        name: dialect::NAME,
        stop_texts,
        reasoning_close: think_end,
        reasoning_wrap_up: "",
        answer_lead: "",
        reasoning_ban: "",
        forced_call_ends_reply: false,
        nothink_lead: "",
        call_newlines: dialect::CALL_NEWLINES,
        thinks_in_blocks: false,
        minimal_effort: false,
        image_pad,
        image_start,
        video_pad: "",
        video_marker: "",
        video_max_tokens: 0,
        vision_layers_key: "",
        marked_controls: &[],
        caps: dialect::CAPS,
    }))
}

/// The dialect attributes for the suffix carried by a pack template.
///
/// The first non-official suffix is built once and kept. Another suffix,
/// only a test asks for one because [`activate`] refuses a second suffix,
/// is built and leaked on each call.
#[must_use]
pub fn spec_for(tags: &Tags) -> &'static DialectSpec {
    if tags.suffix == dialect::OFFICIAL_SUFFIX {
        return &SPEC;
    }
    let (suffix, spec) = PACK_SPEC.get_or_init(|| (tags.suffix.clone(), leaked_spec(tags)));
    if *suffix == tags.suffix {
        spec
    } else {
        leaked_spec(tags)
    }
}

static ACTIVE: OnceLock<Tags> = OnceLock::new();

/// Activate the one Hy4-flash suffix that this process can serve.
///
/// Python keeps tags per dialect object; the Rust family's associated functions
/// have no object, so one process holds one Hy4 suffix.
///
/// # Errors
///
/// Returns the template's suffix error, or refuses a different suffix beside
/// the one already active in this process.
pub fn activate(source: &str) -> Result<&'static Tags, String> {
    activate_suffix(&dialect::suffix_of(source)?)
}

/// Activate `suffix` as this process's one Hy4 suffix (see `activate`).
///
/// # Errors
///
/// Refuses a suffix different from the one already active.
pub fn activate_suffix(new: &str) -> Result<&'static Tags, String> {
    let tags = ACTIVE.get_or_init(|| Tags::new(new));
    if tags.suffix != new {
        let old = &tags.suffix;
        return Err(format!(
            "a Hy4-flash pack with token suffix {new:?} cannot be served beside one with {old:?} in one process"
        ));
    }
    Ok(tags)
}

/// The active tags, or the official tags before activation.
///
/// One process holds one Hy4 suffix because the family's associated functions
/// cannot carry a per-dialect-object tags value as Python does.
#[must_use]
pub fn active() -> Tags {
    ACTIVE
        .get()
        .cloned()
        .unwrap_or_else(|| Tags::new(dialect::OFFICIAL_SUFFIX))
}
