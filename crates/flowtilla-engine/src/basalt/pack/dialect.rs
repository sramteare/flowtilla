//! The dialect a pack's architecture and chat template pick (basalt @ 0db0a4faa
//! `serve/models/__init__.py` 84-118 `dialect_for`): the five ported dialects, the known-but-
//! unported architectures that refuse that model only, and Python's refusal for an
//! architecture nothing knows.

use std::fmt::Write as _;

use flowtilla_models::jinja::ChatTemplate;
use serde_json::{json, Value};

use super::errors::PackError;

/// The chat dialect a pack renders with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DialectKind {
    /// The plain chat-template dialect (basalt @ 0db0a4faa `serve/models/qwen.py` `Qwen`).
    Qwen,
    /// Qwen4's dialect (basalt @ 0db0a4faa `serve/models/qwen4.py` `Qwen4`).
    Qwen4,
    /// DeepSeek-V4.1's dialect (basalt @ 0db0a4faa `serve/models/deepseek41.py` `DeepSeek41`).
    DeepSeek41,
    /// Gemma 4's dialect (basalt @ 0db0a4faa `serve/models/gemma4.py` `Gemma4`).
    Gemma4,
    /// Muse Glimmer's dialect (basalt @ 0db0a4faa `serve/models/museglimmer.py` `MuseGlimmer`).
    MuseGlimmer,
}

impl DialectKind {
    /// The dialect's `video_pad`: the prompt token for one row of a video group,
    /// `""` for a model that reads no video (basalt @ 0db0a4faa
    /// `serve/models/__init__.py` 30 - the base dialect's `video_pad = ""`, "the
    /// model reads no video"; `serve/models/qwen.py` 16 - the Qwen family's
    /// `"<|video_pad|>"`; `serve/models/qwen4.py` 109 - `Qwen4(Qwen)`, inheriting
    /// it; `serve/models/deepseek41.py` 237 - `DeepSeek41(Dialect)` without the
    /// attribute, so the base's `""`; `serve/models/gemma4.py` 388 - `Gemma4(Dialect)`
    /// without the attribute either; `serve/models/museglimmer.py` 246 -
    /// `MuseGlimmer(Dialect)`'s `video_pad = VIDEO_PAD`). The route's media check reads it as
    /// `reads_video` (`serve/service.py` 1451-1452: `if not self.dialect.video_pad`
    /// refuses "this model reads no video", `MV1b` slice 1).
    #[must_use]
    pub fn video_pad(self) -> &'static str {
        VIDEO
            .iter()
            .find(|&&(kind, _, _)| kind == self)
            .map_or("", |&(_, pad, _)| pad)
    }

    /// The dialect's `video_max_tokens`: the dialect's own video budget, `0`
    /// reading as "the server's" (basalt @ 0db0a4faa
    /// `serve/models/__init__.py` 32 - the base dialect's `0`, "one video's
    /// merged tokens when --video-max-tokens is not given (0: the server's)";
    /// `serve/models/qwen4.py` 117 - Qwen4's `12288`, the video processor's
    /// own budget; `serve/models/qwen.py`, `deepseek41.py`, `gemma4.py` and
    /// `museglimmer.py`
    /// inherit the base's `0`). `serve/server.py` 503 resolves
    /// `a.video_max_tokens or dialect.video_max_tokens or VIDEO_MAX_TOKENS`:
    /// [`video_max_tokens`](crate::basalt::vision::video::video_max_tokens)
    /// takes this as its `dialect` argument, the zero reading as unset there
    /// (`MV1b` slice 4).
    #[must_use]
    pub fn video_max_tokens(self) -> i64 {
        VIDEO
            .iter()
            .find(|&&(kind, _, _)| kind == self)
            .map_or(0, |&(_, _, max)| max)
    }
}

/// The families' `video_pad` and `video_max_tokens` values, as their
/// `DialectSpec`s carry them, pinned by
/// `flowtilla-families/tests/engine_values.rs`.
const VIDEO: [(DialectKind, &str, i64); 5] = [
    (DialectKind::Qwen, "<|video_pad|>", 0),
    (DialectKind::Qwen4, "<|video_pad|>", 12288),
    (DialectKind::DeepSeek41, "", 0),
    (DialectKind::Gemma4, "", 0),
    (DialectKind::MuseGlimmer, "<|video|>", 0),
];

/// The architectures Python has a dialect for but this build has not ported yet
/// (basalt @ 0db0a4faa `serve/models/__init__.py` 89-107): one of them refuses that model
/// only, never the start (condition 3) - MF2 ports them.
const NOT_PORTED: [&str; 6] = [
    "ernie55",
    "glm5next",
    "glm5-next",
    "hy4flash",
    "hy_v4_flash",
    "inkling2",
];

/// The architectures that take the plain dialect when no Qwen4 signal is present
/// (basalt @ 0db0a4faa `serve/models/__init__.py` 109: `("qwen4exp", "qwen35", "qwen35moe",
/// None)`).
const QWEN_ARCHS: [&str; 3] = ["qwen4exp", "qwen35", "qwen35moe"];

/// The protocol value that names Qwen4's chat (basalt @ 0db0a4faa `serve/models/qwen4.py` 16
/// `QWEN4_PROTOCOL`).
const QWEN4_PROTOCOL: &str = "qwen4";

/// The dialect of a model file's architecture (basalt @ 0db0a4faa `serve/models/__init__.py`
/// 84-118 `dialect_for`, the ported dialects): `DeepSeek41` for the architecture `deepseek41`
/// and `Gemma4` for the architecture `gemma4`, whichever the `template` and the `protocol`
/// are (Python's branches read neither); `MuseGlimmer` for the architecture `museglimmer`
/// (basalt @ v0.10.0 `serve/models/__init__.py` 123 - added after 0db0a4faa; likewise neither
/// the `template` nor the `protocol` is read); Qwen4 when
/// the pack's `protocol` is `qwen4` or
/// its `template` renders `[{"role": "user", "content": "x"}]` with `enable_thinking` false
/// ending with `<think></think>` (basalt @ 0db0a4faa `serve/models/qwen4.py` 136-142
/// `is_qwen4_template`); the Qwen architectures (`qwen4exp`, `qwen35`, `qwen35moe`, and `None`,
/// the mock engine's pack-less start) otherwise; a known-but-unported architecture answers
/// [`PackError::NotPorted`], naming it (it refuses that model only, never the start -
/// condition 3); any other answers Python's `no dialect for architecture 'x'`, with Python's
/// repr quoting.
///
/// # Errors
///
/// [`PackError::NotPorted`] for an unported architecture, [`PackError::NoDialect`] for an
/// unknown one.
pub fn dialect_for(
    arch: Option<&str>,
    template: Option<&str>,
    protocol: Option<&str>,
) -> Result<DialectKind, PackError> {
    if let Some(arch) = arch {
        if NOT_PORTED.contains(&arch) {
            return Err(PackError::NotPorted { arch: arch.to_string() });
        }
        if arch == "deepseek41" {
            return Ok(DialectKind::DeepSeek41);
        }
        if arch == "gemma4" {
            return Ok(DialectKind::Gemma4);
        }
        if arch == "museglimmer" {
            return Ok(DialectKind::MuseGlimmer);
        }
        if !QWEN_ARCHS.contains(&arch) {
            return Err(PackError::NoDialect { arch: py_repr(arch) });
        }
    }
    let qwen4 = protocol == Some(QWEN4_PROTOCOL) || template.is_some_and(is_qwen4_template);
    Ok(if qwen4 { DialectKind::Qwen4 } else { DialectKind::Qwen })
}

/// A template that writes thinking off as `<think></think>` (Qwen4's; Qwen3.5's writes it with
/// newlines, which the check refuses): render `[{"role": "user", "content": "x"}]` with
/// `enable_thinking` false through [`ChatTemplate`] - whose `render` mirrors Python's
/// `ChatTemplate.render` (basalt @ 0db0a4faa `serve/frontend.py` 68-71), `add_generation_prompt`
/// true being its default - and look at the ending. A template that cannot render this is not
/// Qwen4's (basalt @ 0db0a4faa `serve/models/qwen4.py` 136-142 catches every exception).
#[must_use]
pub fn is_qwen4_template(source: &str) -> bool {
    let Ok(template) = ChatTemplate::new(source) else {
        return false;
    };
    let messages = json!([{"role": "user", "content": "x"}]);
    let mut kwargs = serde_json::Map::new();
    kwargs.insert("enable_thinking".to_string(), Value::Bool(false));
    match template.render(&messages, None, true, &kwargs) {
        Ok(prompt) => prompt.ends_with("<think></think>"),
        Err(_) => false,
    }
}

/// Python's `repr` of a string, as `f"no dialect for architecture {arch!r}"` writes it
/// (basalt @ 0db0a4faa `serve/models/__init__.py` 118): single quotes, unless the text holds a
/// single quote and no double quote, then double quotes; the backslash and the chosen quote
/// escaped, the control characters by name, everything else as it is (Python also escapes
/// unprintable non-ASCII as `\xNN`/`\uXXXX`/`\UNNNNNNNN`; an architecture never carries one).
#[must_use]
pub fn py_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::new();
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            _ if c == quote => {
                out.push('\\');
                out.push(c);
            }
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}
