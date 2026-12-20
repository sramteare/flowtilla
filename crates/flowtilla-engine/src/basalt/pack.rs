//! The Basalt pack reader (PK1a): `.basalt` model files as basalt @ 0db0a4faa reads them -
//! the index of `tools/model_file.py` 277-321 `ModelFile` (its refusals carry Python's texts),
//! the settings of `serve/engine/modelfile.py` ([`pack_info`], [`cache_dir`],
//! [`with_conversation_dir`]) and the dialect choice of `serve/models/__init__.py` 84-118
//! ([`dialect_for`]).
//!
//! Only the header, the `meta` and the `tokenizer/*` sections are read at start-up; the weights
//! are never touched. Nothing here creates, deletes or cleans a folder (condition 1): the start
//! makes the cache directory, as `model_config` does.
//!
//! [`Section::sha256`] is the digest the index STORES per section; [`Pack::verify`] is the only
//! place the bytes are hashed against it, and [`PackInfo::cache_dir_name`] names the cache
//! folder from the stored digest alone, as Python's `cache_dir` does.
//!
//! The module is a facade over five siblings, and the cycle gate (plan §7.11) shapes the split:
//! the children read the leaves ([`layout`], [`errors`]) and each other through
//! this facade's re-exports only, never `super` back into here.
//!
//! # Divergences from Python
//!
//! - Section read cap: [`pack_info`] refuses a `meta` or `tokenizer/*` section whose index
//!   entry claims more than 256 MiB ([`PackError::SectionTooLarge`]), before reading or
//!   allocating anything. Python reads every section whole (`tools/model_file.py` 303-307
//!   `read`). Real packs carry a few MiB in each, so the cap only refuses a corrupt or hostile
//!   index entry, which would otherwise make the start allocate up to the whole file and could
//!   push the machine into the OOM killer. The refusal covers that model only (condition 3).

mod dialect;
mod errors;
mod file;
mod index;
mod layout;

pub use dialect::{dialect_for, is_qwen4_template, py_repr, DialectKind};
pub use errors::{PackError, Section};
pub use file::{cache_dir, pack_info, with_conversation_dir, Pack, PackInfo};

/// The sha256 of `data`, as Python's `hashlib.sha256(data).digest()`: the digest every
/// section's index entry stores (basalt @ 0db0a4faa `tools/model_file.py` 29).
#[must_use]
pub fn sha256(data: &[u8]) -> [u8; 32] {
    use sha2::Digest as _;
    sha2::Sha256::digest(data).into()
}
