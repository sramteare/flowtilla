//! The family registry: Python's `dialect_for`, in its order.

use std::fmt::Write as _;

use flowtilla_engine::basalt::pack::PackError;
use flowtilla_engine::family::{Claim, DynFamily};
use flowtilla_models::jinja::ChatTemplate;
use serde_json::{json, Value};

use crate::deepseek41::engines::basalt::DEEPSEEK41;
use crate::ernie55::engines::basalt::ERNIE55;
use crate::gemma4::engines::basalt::GEMMA4;
use crate::glm5next::engines::basalt::GLM5NEXT;
use crate::hy4flash::engines::basalt::HY4FLASH;
use crate::inkling2::engines::basalt::INKLING2;
use crate::mistral5::engines::basalt::MISTRAL5;
use crate::museglimmer::engines::basalt::MUSEGLIMMER;
use crate::qwen::engines::basalt::QWEN;
use crate::qwen4::engines::basalt::QWEN4;

/// The ported families, in selection order: named architectures first, then
/// Qwen4 before Qwen, so Qwen4's template probe runs only for Qwen
/// architectures.
pub static FAMILIES: &[&dyn DynFamily] = &[
    &DEEPSEEK41,
    &ERNIE55,
    &GEMMA4,
    &GLM5NEXT,
    &HY4FLASH,
    &INKLING2,
    &MISTRAL5,
    &MUSEGLIMMER,
    &QWEN4,
    &QWEN,
];

/// Known to Python, not ported here (refuses that model only). The
/// engine's list.
pub const NOT_PORTED: &[&str] = &[];

/// The family selected for a pack, and how it was chosen.
pub struct Selected {
    /// The family that claimed the pack.
    pub family: &'static dyn DynFamily,
    /// How it was chosen; tests assert it (the Qwen4 template probe in
    /// particular).
    pub claim: Claim,
}

/// Python's `dialect_for`, in its order: `NOT_PORTED` first, then the first
/// entry whose claim is not [`Claim::No`]; nothing claims answers
/// [`PackError::NoDialect`]. An arch of `None` always reaches Qwen4 or Qwen.
///
/// # Errors
///
/// [`PackError::NotPorted`] for an unported architecture,
/// [`PackError::NoDialect`] for an unknown one.
pub fn dialect_for(arch: Option<&str>, template: Option<&str>, protocol: Option<&str>) -> Result<Selected, PackError> {
    if let Some(arch) = arch {
        if NOT_PORTED.contains(&arch) {
            return Err(PackError::NotPorted { arch: arch.to_string() });
        }
    }
    for family in FAMILIES {
        let claim = family.claims(arch, template, protocol);
        if claim != Claim::No {
            return Ok(Selected { family: *family, claim });
        }
    }
    Err(PackError::NoDialect {
        // `None` always claims (Qwen4 or Qwen), so this is only reached
        // for a named arch.
        arch: arch.map_or_else(|| String::from("None"), py_repr),
    })
}

/// The protocol value that names Qwen4's chat (basalt @ 0db0a4faa `serve/models/qwen4.py` 16
/// `QWEN4_PROTOCOL`).
pub(crate) const QWEN4_PROTOCOL: &str = "qwen4";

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
