//! Test-only copies of the engine's deleted per-family dialect values:
//! the `DialectTexts` constructors of `shaping/close.rs`, the `ShapeDialect`
//! constructors of `shaping/shaper.rs`, the `MediaDialect` constants of
//! `basalt/vision/prompt.rs`,
//! as plain functions and constants. Production code builds these values
//! from a family's `DialectSpec` (`DialectTexts::of`, `ShapeDialect::of`,
//! `MediaDialect::of`, the families' `media()`); engine tests still pin the
//! old values, and may name the models crate's constants until T2.2-T2.4.
//! Included with `#[path]` by the tests that use it.

use flowtilla_engine::basalt::vision::prompt::{no_video_text, MediaDialect};
use flowtilla_engine::shaping::{DialectTexts, ShapeDialect};
/// Test-only copy of the `DeepSeek41` dialect values the engine tests still pin,
/// copied verbatim from `flowtilla_families::deepseek41::{dialect,encoding}`:
/// the engine tests cannot depend on the families crate.
pub mod deepseek41 {

    /// Python `CALLS_GAP` (basalt @ 0db0a4faa `serve/models/deepseek41.py:26`):
    /// the blank line between the answer and the call block.
    pub const CALLS_GAP: &str = "\n\n";
    /// Python `DeepSeek41.reasoning_close` (basalt @ 0db0a4faa
    /// `serve/models/deepseek41.py:257`): a newline plus `THINK_END`.
    pub const REASONING_CLOSE: &str = "\n</think>";
    /// Python `DeepSeek41.forced_call_ends_reply` (basalt @ 0db0a4faa
    /// `serve/models/deepseek41.py:258`).
    pub const FORCED_CALL_ENDS_REPLY: bool = true;
    /// Python `DeepSeek41.nothink_lead` (basalt @ 0db0a4faa
    /// `serve/models/deepseek41.py:259`): `CALLS_GAP`.
    pub const NOTHINK_LEAD: &str = CALLS_GAP;
    pub const IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";
}

/// Test-only copy of the `Gemma4` dialect values the engine tests still pin,
/// copied verbatim from `flowtilla_families::gemma4::dialect`:
/// the engine tests cannot depend on the families crate.
pub mod gemma4 {

    /// Python `CLOSE` (gemma4.py:24): closes the thinking; also the dialect's
    /// `reasoning_close` (gemma4.py:391).
    pub const CLOSE: &str = "<channel|>";
    /// Python `IMAGE` (gemma4.py:31): the block's open around an image's pad; the
    /// dialect's `image_start` (gemma4.py:394).
    pub const IMAGE: &str = "<|image>";
    /// Python `IMAGE_PAD` (gemma4.py:32): the prompt token that stands for one row
    /// of an image's embeddings; also the dialect's `image_pad` (gemma4.py:393).
    pub const IMAGE_PAD: &str = "<|image|>";
    /// Python `Gemma4.reasoning_close` (gemma4.py:391): [`CLOSE`].
    pub const REASONING_CLOSE: &str = CLOSE;
    /// Python `Dialect.reasoning_ban` (`serve/models/__init__.py`:24), inherited
    /// unchanged by `Gemma4`: the dialect bans nothing.
    pub const REASONING_BAN: &str = "";
    /// Python `Dialect.forced_call_ends_reply` (`serve/models/__init__.py`:25),
    /// inherited unchanged by `Gemma4`.
    pub const FORCED_CALL_ENDS_REPLY: bool = false;
    /// Python `Dialect.nothink_lead` (`serve/models/__init__.py`:26), inherited
    /// unchanged by `Gemma4`.
    pub const NOTHINK_LEAD: &str = "";
}

/// Test-only copy of the `MuseGlimmer` dialect values the engine tests still pin,
/// copied verbatim from `flowtilla_families::museglimmer::dialect`:
/// the engine tests cannot depend on the families crate.
pub mod museglimmer {

    /// Python `IMAGE_PAD` (basalt v0.10.0 museglimmer.py:38).
    pub const IMAGE_PAD: &str = "<|patch|>";
    /// Python `VIDEO_PAD` (basalt v0.10.0 museglimmer.py:39).
    pub const VIDEO_PAD: &str = "<|video|>";
    /// Python `IMAGE_START` (basalt v0.10.0 museglimmer.py:40).
    pub const IMAGE_START: &str = "<|image_start|>";
    /// Python `IMAGE_END` (basalt v0.10.0 museglimmer.py:40).
    pub const IMAGE_END: &str = "<|image_end|>";
    /// Python `VID_START` (basalt v0.10.0 museglimmer.py:41).
    pub const VID_START: &str = "<|vid_start|>";
    /// Python `VID_END` (basalt v0.10.0 museglimmer.py:41).
    pub const VID_END: &str = "<|vid_end|>";
    /// Python `VID_SEP` (basalt v0.10.0 museglimmer.py:41).
    pub const VID_SEP: &str = "<|vid_frame_separator|>";
    /// Python `MuseGlimmer.reasoning_close` (basalt v0.10.0 museglimmer.py:241):
    /// reasoning that reached its budget ends its message; the next message opens
    /// and the model names its recipient. `concat!` takes literals only, so the
    /// three fragments are spelled out; `EOM`, `START` and `ROLE` above hold the
    /// same strings (the corpus test pins all four).
    pub const REASONING_CLOSE: &str = concat!("<|eom|>", "<|start|>", "assistant");
    /// Python `MuseGlimmer.video_marker` (basalt v0.10.0 museglimmer.py:247).
    pub const VIDEO_MARKER: &str = VIDEO_PAD;
    /// Python `video_text` (basalt v0.10.0 museglimmer.py:193-197): one video in
    /// place of the template's `<|video|>`: `<|vid_start|>`, per two-frame group
    /// `Time: {t:.1f}s` and a `<|video|>` per row, the groups joined by
    /// `<|vid_frame_separator|>`, then `<|vid_end|>`. `times`: each group's first
    /// frame's time in seconds. `f"{t:.1f}"` is Python's correctly rounded
    /// one-decimal format, which Rust's `{t:.1}` gives (round-half-to-even on the
    /// exact binary value; only a NaN would differ, and a frame time is never
    /// one).
    #[must_use]
    pub fn video_text(times: &[f64], rows: usize) -> String {
        let pad = VIDEO_PAD.repeat(rows);
        let groups: Vec<String> = times.iter().map(|t| format!("Time: {t:.1}s{pad}")).collect();
        format!("{VID_START}{}{VID_END}", groups.join(VID_SEP))
    }
}

/// The Qwen values (`BASALT/serve/models/qwen.py` L13-14) over the base
/// class: no answer lead (L22) and two call newlines (L26).
#[must_use]
pub fn qwen_texts() -> DialectTexts {
    DialectTexts {
        reasoning_close: "\n</think>\n\n".to_string(),
        reasoning_wrap_up: "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"
            .to_string(),
        answer_lead: String::new(),
        call_newlines: 2,
        thinks_in_blocks: false,
        call_closes_message: false,
    }
}

/// The Qwen4 values (`BASALT/serve/models/qwen4.py` L113-114) over the
/// base class: no answer lead (L22) and two call newlines (L26).
#[must_use]
pub fn qwen4_texts() -> DialectTexts {
    DialectTexts {
        reasoning_close: "</think>".to_string(),
        reasoning_wrap_up: "\n\nI have thought about this long enough; time to give my answer.</think>".to_string(),
        answer_lead: String::new(),
        call_newlines: 2,
        thinks_in_blocks: false,
        call_closes_message: false,
    }
}

/// The DeepSeek-V4.1 values (`BASALT/serve/models/deepseek41.py`
/// L237-262) over the base class: the close `"\n</think>"` (L257,
/// `deepseek41::REASONING_CLOSE`), and the
/// base class's own for the rest - no wrap-up (L21), no answer lead
/// (L22), two call newlines (L26) and no thinking blocks (L35);
/// DeepSeek sets none of them.
#[must_use]
pub fn deepseek41_texts() -> DialectTexts {
    DialectTexts {
        reasoning_close: deepseek41::REASONING_CLOSE.to_string(),
        reasoning_wrap_up: String::new(),
        answer_lead: String::new(),
        call_newlines: 2,
        thinks_in_blocks: false,
        call_closes_message: false,
    }
}

/// The Gemma 4 values (`BASALT/serve/models/gemma4.py` L388-399) over the
/// base class: the close `"<channel|>"` (L391,
/// `gemma4::REASONING_CLOSE`), and the base
/// class's own for the rest - no wrap-up (L21), no answer lead (L22) and
/// no thinking blocks (L35) - except `call_newlines` `0` (L392: a call
/// follows the thinking's close or the answer directly).
#[must_use]
pub fn gemma4_texts() -> DialectTexts {
    DialectTexts {
        reasoning_close: gemma4::REASONING_CLOSE.to_string(),
        reasoning_wrap_up: String::new(),
        answer_lead: String::new(),
        call_newlines: 0,
        thinks_in_blocks: false,
        call_closes_message: false,
    }
}

/// The Muse Glimmer values (`BASALT/serve/models/museglimmer.py`
/// L241-243) over the base class: the close is `EOM + START + ROLE`
/// (L241, `museglimmer::REASONING_CLOSE`) -
/// reasoning that reached its budget ends its message, the next message
/// opens and the model names its recipient - and the base class's own for
/// the rest: no wrap-up (L21), no answer lead (L22), zero call newlines
/// (L243) and no thinking blocks (L35).
#[must_use]
pub fn museglimmer_texts() -> DialectTexts {
    DialectTexts {
        reasoning_close: museglimmer::REASONING_CLOSE.to_string(),
        reasoning_wrap_up: String::new(),
        answer_lead: String::new(),
        call_newlines: 0,
        thinks_in_blocks: false,
        call_closes_message: false,
    }
}

/// The DeepSeek-V4.1 dialect's values (`BASALT/serve/models/deepseek41.py`
/// L237-262) over the base class, built from MF2's constants:
/// `reasoning_ban` stays the base class's empty (L24: DeepSeek sets
/// none), `forced_call_ends_reply` is `FORCED_CALL_ENDS_REPLY` (L258) and
/// `no_think_lead` is `NOTHINK_LEAD` (L259, the `CALLS_GAP` `"\n\n"`).
/// The `stop_ids` are the caller's: the dialect's one stop text
/// (`STOP_TEXTS = (EOS,)`, L256) encoded `parse_special=True` by the
/// `stop_ids` property (`serve/service.py` 156-161) needs the model's
/// tokenizer, which only the kit's caller holds.
#[must_use]
pub fn deepseek41_dialect(stop_ids: Vec<u32>) -> ShapeDialect {
    ShapeDialect {
        texts: deepseek41_texts(),
        stop_ids,
        reasoning_ban: String::new(),
        forced_call_ends_reply: deepseek41::FORCED_CALL_ENDS_REPLY,
        no_think_lead: deepseek41::NOTHINK_LEAD.to_string(),
        none_effort: false,
    }
}

/// The Gemma 4 dialect's values (`BASALT/serve/models/gemma4.py`
/// L388-399) over the base class: `reasoning_ban` stays the base class's
/// empty (L24: Gemma4 sets none), `forced_call_ends_reply` is the base
/// class's `false` (L25) and `no_think_lead` the base class's `""` (L26).
/// The `stop_ids` are the caller's: the dialect's three stop texts
/// (`STOP_TEXTS = (END_TURN, EOS, RESPONSE)`, L390) encoded
/// `parse_special=True` by the `stop_ids` property (`serve/service.py`
/// 156-161) need the model's tokenizer, which only the kit's caller holds.
#[must_use]
pub fn gemma4_dialect(stop_ids: Vec<u32>) -> ShapeDialect {
    ShapeDialect {
        texts: gemma4_texts(),
        stop_ids,
        reasoning_ban: gemma4::REASONING_BAN.to_string(),
        forced_call_ends_reply: gemma4::FORCED_CALL_ENDS_REPLY,
        no_think_lead: gemma4::NOTHINK_LEAD.to_string(),
        none_effort: false,
    }
}

/// The Muse Glimmer dialect's values (`BASALT/serve/models/museglimmer.py`
/// L238-243, the base class `BASALT/serve/models/__init__.py` L20-35):
/// the texts of `museglimmer_texts`, `reasoning_ban` stays the
/// base class's empty (L24: Muse Glimmer sets none),
/// `forced_call_ends_reply` is the base class's false (L25) and
/// `no_think_lead` the base class's empty (L26). The `stop_ids` are the
/// caller's: the dialect's stop texts (`STOP_TEXTS = (EOT, END_TEXT)`,
/// L239) encoded `parse_special=True` by the `stop_ids` property
/// (`serve/service.py` 156-161) need the model's tokenizer, which only
/// the kit's caller holds.
#[must_use]
pub fn museglimmer_dialect(stop_ids: Vec<u32>) -> ShapeDialect {
    ShapeDialect {
        texts: museglimmer_texts(),
        stop_ids,
        reasoning_ban: String::new(),
        forced_call_ends_reply: false,
        no_think_lead: String::new(),
        none_effort: false,
    }
}

/// Test-only copy of the Qwen dialect values the `QWEN` media constant
/// pins, copied verbatim from `flowtilla_families::qwen::dialect`: the
/// engine tests cannot depend on the families crate.
pub mod qwen {

    /// Python `Qwen.video_pad` (basalt @ 0db0a4faa `serve/models/qwen.py:16`).
    pub const VIDEO_PAD: &str = "<|video_pad|>";
    /// Python `Qwen.video_marker` (basalt @ 0db0a4faa `serve/models/qwen.py:17`).
    pub const VIDEO_MARKER: &str = "<|vision_start|><|video_pad|><|vision_end|>";
    /// Python `Dialect.image_pad` (basalt @ 0db0a4faa `serve/models/__init__.py:28`),
    /// inherited unchanged by `Qwen`.
    pub const IMAGE_PAD: &str = "<|image_pad|>";
    /// Python `Dialect.image_start` (basalt @ 0db0a4faa `serve/models/__init__.py:29`),
    /// inherited unchanged by `Qwen`.
    pub const IMAGE_START: &str = "<|vision_start|>";
    /// Python's `f"{x:.1f}"` for a finite-or-not float: Rust's `{:.1}` agrees with
    /// Python for every finite value and for both infinities; only NaN differs
    /// (Python spells it `nan`, Rust `NaN`).
    fn py_fixed_1(x: f64) -> String {
        if x.is_nan() {
            return "nan".to_string();
        }
        format!("{x:.1}")
    }
    /// Python `Qwen.video_text` (basalt @ 0db0a4faa `serve/models/qwen.py:33-36`):
    /// the prompt text for a video in place of `video_marker` - per two-frame
    /// group its time (seconds, `f"{t:.1f}"`) and its run of `rows` `video_pad`
    /// tokens between its own `<|vision_start|>` and `<|vision_end|>`.
    #[must_use]
    pub fn video_text(times: &[f64], rows: usize) -> String {
        let mut out = String::new();
        for &t in times {
            out.push('<');
            out.push_str(&py_fixed_1(t));
            out.push_str(" seconds><|vision_start|>");
            out.push_str(&VIDEO_PAD.repeat(rows));
            out.push_str("<|vision_end|>");
        }
        out
    }
}

/// The Qwen dialect's media values (basalt @ 0db0a4faa `serve/models/qwen.py`
/// 16-17, 33-36 over `serve/models/__init__.py` 28-32): the Qwen3.8 family.
pub const QWEN: MediaDialect = MediaDialect {
    image_pad: qwen::IMAGE_PAD,
    image_start: qwen::IMAGE_START,
    video_pad: qwen::VIDEO_PAD,
    video_marker: qwen::VIDEO_MARKER,
    video_text: qwen::video_text,
    video_max_tokens: 0,
    image_wrap: None,
};

/// The `DeepSeek41` family reads no video (`serve/models/deepseek41.py`
/// 237-255: `video_pad` inherits the base "" ), and its image pad is the
/// encoder's placeholder with every pad an image row (`image_start` "").
pub const DEEPSEEK41: MediaDialect = MediaDialect {
    image_pad: deepseek41::IMAGE_PLACEHOLDER,
    image_start: "",
    video_pad: "",
    video_marker: "",
    video_text: no_video_text,
    video_max_tokens: 0,
    image_wrap: None,
};

/// The Muse Glimmer dialect's media values (basalt @ v0.10.0
/// `serve/models/museglimmer.py` 237-248: `image_pad` `IMAGE_PAD`, `image_start`
/// "" - every pad is an image row, `video_pad`/`video_marker` `VIDEO_PAD`,
/// `video_text` the dialect's own groups' text, no video budget of its own)
/// with the `image_ids` wrap (`museglimmer.py` 186-190, 277-278): an image's
/// pad run is `<|image_start|>`, the rows and `<|image_end|>` - the template's
/// marker carries no start token, so the wrap says which run is an image.
pub const MUSEGLIMMER: MediaDialect = MediaDialect {
    image_pad: museglimmer::IMAGE_PAD,
    image_start: "",
    video_pad: museglimmer::VIDEO_PAD,
    video_marker: museglimmer::VIDEO_MARKER,
    video_text: museglimmer::video_text,
    video_max_tokens: 0,
    image_wrap: Some((museglimmer::IMAGE_START, museglimmer::IMAGE_END)),
};

/// The `Gemma4` family reads no video (`serve/models/gemma4.py` 388-395:
/// `video_pad` inherits the base "" ); its image pad is `<|image|>` and the
/// token its pad run follows is `<|image>` - the renderer expands the
/// template's `<|image|>` to the `<|image><|image|><image|>` block the
/// expansion reads (serve/models/gemma4.py 362-364, 393-394).
pub const GEMMA4: MediaDialect = MediaDialect {
    image_pad: gemma4::IMAGE_PAD,
    image_start: gemma4::IMAGE,
    video_pad: "",
    video_marker: "",
    video_text: no_video_text,
    video_max_tokens: 0,
    image_wrap: None,
};

// Keep every item whole in each including test, as the shared
// `renderers.rs` helpers are kept whole with `const _` namings.
const _: fn() -> DialectTexts = qwen_texts;
const _: fn() -> DialectTexts = qwen4_texts;
const _: fn() -> DialectTexts = deepseek41_texts;
const _: fn() -> DialectTexts = gemma4_texts;
const _: fn() -> DialectTexts = museglimmer_texts;
const _: fn(Vec<u32>) -> ShapeDialect = deepseek41_dialect;
const _: fn(Vec<u32>) -> ShapeDialect = gemma4_dialect;
const _: fn(Vec<u32>) -> ShapeDialect = museglimmer_dialect;
const _: &MediaDialect = &QWEN;
const _: &MediaDialect = &DEEPSEEK41;
const _: &MediaDialect = &MUSEGLIMMER;
const _: &MediaDialect = &GEMMA4;
