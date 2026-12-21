//! Test-only copies of the engine's deleted per-family dialect values:
//! the `DialectTexts` constructors of `shaping/close.rs`, the `ShapeDialect`
//! constructors of `shaping/shaper.rs`, the `MediaDialect` constants of
//! `basalt/vision/prompt.rs` and the Qwen4 dialect's `effort_level`,
//! as plain functions and constants. Production code builds these values
//! from a family's `DialectSpec` (`DialectTexts::of`, `ShapeDialect::of`,
//! `MediaDialect::of`, the families' `media()`); engine tests still pin the
//! old values, and may name the models crate's constants until T2.2-T2.4.
//! Included with `#[path]` by the tests that use it.

use flowtilla_engine::basalt::vision::prompt::{no_video_text, MediaDialect};
use flowtilla_engine::shaping::{DialectTexts, ShapeDialect};
use flowtilla_families::qwen4::dialect::effort_level;
use flowtilla_models::effort::EffortInput;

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
/// `flowtilla_families::deepseek41::dialect::REASONING_CLOSE`), and the
/// base class's own for the rest - no wrap-up (L21), no answer lead
/// (L22), two call newlines (L26) and no thinking blocks (L35);
/// DeepSeek sets none of them.
#[must_use]
pub fn deepseek41_texts() -> DialectTexts {
    DialectTexts {
        reasoning_close: flowtilla_families::deepseek41::dialect::REASONING_CLOSE.to_string(),
        reasoning_wrap_up: String::new(),
        answer_lead: String::new(),
        call_newlines: 2,
        thinks_in_blocks: false,
        call_closes_message: false,
    }
}

/// The Gemma 4 values (`BASALT/serve/models/gemma4.py` L388-399) over the
/// base class: the close `"<channel|>"` (L391,
/// `flowtilla_families::gemma4::dialect::REASONING_CLOSE`), and the base
/// class's own for the rest - no wrap-up (L21), no answer lead (L22) and
/// no thinking blocks (L35) - except `call_newlines` `0` (L392: a call
/// follows the thinking's close or the answer directly).
#[must_use]
pub fn gemma4_texts() -> DialectTexts {
    DialectTexts {
        reasoning_close: flowtilla_families::gemma4::dialect::REASONING_CLOSE.to_string(),
        reasoning_wrap_up: String::new(),
        answer_lead: String::new(),
        call_newlines: 0,
        thinks_in_blocks: false,
        call_closes_message: false,
    }
}

/// The Muse Glimmer values (`BASALT/serve/models/museglimmer.py`
/// L241-243) over the base class: the close is `EOM + START + ROLE`
/// (L241, `flowtilla_families::museglimmer::dialect::REASONING_CLOSE`) -
/// reasoning that reached its budget ends its message, the next message
/// opens and the model names its recipient - and the base class's own for
/// the rest: no wrap-up (L21), no answer lead (L22), zero call newlines
/// (L243) and no thinking blocks (L35).
#[must_use]
pub fn museglimmer_texts() -> DialectTexts {
    DialectTexts {
        reasoning_close: flowtilla_families::museglimmer::dialect::REASONING_CLOSE.to_string(),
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
        forced_call_ends_reply: flowtilla_families::deepseek41::dialect::FORCED_CALL_ENDS_REPLY,
        no_think_lead: flowtilla_families::deepseek41::dialect::NOTHINK_LEAD.to_string(),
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
        reasoning_ban: flowtilla_families::gemma4::dialect::REASONING_BAN.to_string(),
        forced_call_ends_reply: flowtilla_families::gemma4::dialect::FORCED_CALL_ENDS_REPLY,
        no_think_lead: flowtilla_families::gemma4::dialect::NOTHINK_LEAD.to_string(),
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

/// The Qwen dialect's media values (basalt @ 0db0a4faa `serve/models/qwen.py`
/// 16-17, 33-36 over `serve/models/__init__.py` 28-32): the Qwen3.8 family.
pub const QWEN: MediaDialect = MediaDialect {
    image_pad: flowtilla_families::qwen::dialect::IMAGE_PAD,
    image_start: flowtilla_families::qwen::dialect::IMAGE_START,
    video_pad: flowtilla_families::qwen::dialect::VIDEO_PAD,
    video_marker: flowtilla_families::qwen::dialect::VIDEO_MARKER,
    video_text: flowtilla_families::qwen::dialect::video_text,
    video_max_tokens: 0,
    image_wrap: None,
};

/// The Qwen4 dialect's media values (basalt @ 0db0a4faa `serve/models/qwen4.py`
/// 117, 122-124): the Qwen3.8 values with the video processor's own budget and
/// the marker's pad-only replacement.
pub const QWEN4: MediaDialect = MediaDialect {
    video_text: flowtilla_families::qwen4::dialect::video_text,
    video_max_tokens: flowtilla_families::qwen4::dialect::VIDEO_MAX_TOKENS,
    ..QWEN
};

/// The `DeepSeek41` family reads no video (`serve/models/deepseek41.py`
/// 237-255: `video_pad` inherits the base "" ), and its image pad is the
/// encoder's placeholder with every pad an image row (`image_start` "").
pub const DEEPSEEK41: MediaDialect = MediaDialect {
    image_pad: flowtilla_families::deepseek41::encoding::IMAGE_PLACEHOLDER,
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
    image_pad: flowtilla_families::museglimmer::dialect::IMAGE_PAD,
    image_start: "",
    video_pad: flowtilla_families::museglimmer::dialect::VIDEO_PAD,
    video_marker: flowtilla_families::museglimmer::dialect::VIDEO_MARKER,
    video_text: flowtilla_families::museglimmer::dialect::video_text,
    video_max_tokens: 0,
    image_wrap: Some((
        flowtilla_families::museglimmer::dialect::IMAGE_START,
        flowtilla_families::museglimmer::dialect::IMAGE_END,
    )),
};

/// The `Gemma4` family reads no video (`serve/models/gemma4.py` 388-395:
/// `video_pad` inherits the base "" ); its image pad is `<|image|>` and the
/// token its pad run follows is `<|image>` - the renderer expands the
/// template's `<|image|>` to the `<|image><|image|><image|>` block the
/// expansion reads (serve/models/gemma4.py 362-364, 393-394).
pub const GEMMA4: MediaDialect = MediaDialect {
    image_pad: flowtilla_families::gemma4::dialect::IMAGE_PAD,
    image_start: flowtilla_families::gemma4::dialect::IMAGE,
    video_pad: "",
    video_marker: "",
    video_text: no_video_text,
    video_max_tokens: 0,
    image_wrap: None,
};

/// The Qwen4 dialect's `effort_level` (`basalt @ 0db0a4faa, serve/models/qwen4.py`
/// 129-133): the frontend's level as the Qwen4 template takes it; the `Err` is
/// Python's `ValueError`.
///
/// Python's `effort_kwargs` (`serve/frontend.py` 115-127) hands the dialect an
/// `int` for a value that is a run of digits 1..=100 - the number the client
/// sent, or the number's text - and the Qwen4 dialect refuses an int
/// (`serve/models/qwen4.py` 129-133) with `unknown reasoning effort {n}: use
/// none, low, medium, high or max`. Every other level is the string it is.
/// `effort_kind` (`crates/flowtilla-api/src/openai/request.rs` 2144-2151) is
/// the one helper the Anthropic, Chat Completions and Responses translations
/// all admit a digit 1..=100 through, and the engine's `ReasoningSpec::effort`
/// carries it as text, so this is the last seam that can still tell Python's
/// two types apart - and the one place a numeric effort has to be fixed for
/// all three routes at once.
///
/// # Errors
/// The Qwen4 dialect's `unknown reasoning effort` message for a numeric level.
pub fn qwen4_effort_hook(level: &str) -> Result<String, String> {
    let typed = if level.bytes().all(|b| b.is_ascii_digit()) && !level.is_empty() {
        match level.parse::<i64>() {
            Ok(number) => EffortInput::Int(number),
            Err(_) => EffortInput::Str(level.to_string()),
        }
    } else {
        EffortInput::Str(level.to_string())
    };
    effort_level(&typed)
}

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
const _: &MediaDialect = &QWEN4;
const _: &MediaDialect = &DEEPSEEK41;
const _: &MediaDialect = &MUSEGLIMMER;
const _: &MediaDialect = &GEMMA4;
const _: fn(&str) -> Result<String, String> = qwen4_effort_hook;
