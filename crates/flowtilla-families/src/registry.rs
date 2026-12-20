//! The family registry: Python's `dialect_for`, in its order.

use flowtilla_engine::basalt::pack::{py_repr, PackError};
use flowtilla_engine::family::{Claim, DynFamily};

use crate::deepseek41::engines::basalt::DEEPSEEK41;
use crate::gemma4::engines::basalt::GEMMA4;
use crate::museglimmer::engines::basalt::MUSEGLIMMER;
use crate::qwen::engines::basalt::QWEN;
use crate::qwen4::engines::basalt::QWEN4;

/// The ported families, in selection order: named architectures first, then
/// Qwen4 before Qwen, so Qwen4's template probe runs only for Qwen
/// architectures.
pub static FAMILIES: &[&dyn DynFamily] = &[&DEEPSEEK41, &GEMMA4, &MUSEGLIMMER, &QWEN4, &QWEN];

/// Known to Python, not ported here (refuses that model only). The engine's
/// list plus `"mistral5"`, which Python has a dialect for.
pub const NOT_PORTED: &[&str] = &[
    "ernie55",
    "glm5next",
    "glm5-next",
    "hy4flash",
    "hy_v4_flash",
    "mistral5",
    "inkling2",
];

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
