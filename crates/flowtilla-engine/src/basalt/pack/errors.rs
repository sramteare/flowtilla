//! The two shapes every part of the pack reader answers with: [`Section`], one index entry,
//! and [`PackError`], why a pack could not be read or a dialect could not be chosen. The texts
//! Python raises carry over verbatim where Python has one (basalt @ 0db0a4faa
//! `tools/model_file.py` 284-291, `serve/engine/modelfile.py` 66-67, `serve/models/__init__.py`
//! 118); the rest answer in the reader's own words, named in each variant's doc. A leaf module:
//! [`super::index`] and [`super::file`] build these, and it reads neither.

use std::fmt::{self, Display, Formatter};
use std::path::Path;

use super::layout;

/// One section of a pack, as its index entry stores it (basalt @ 0db0a4faa `tools/model_file.py`
/// 29, `ENTRY = struct.Struct("<64sQQ32s16s")`).
#[derive(Debug, Clone)]
pub struct Section {
    /// Where the section's bytes start in the file.
    pub offset: u64,
    /// How many bytes the section holds.
    pub size: u64,
    /// The sha256 the index stores for the section's bytes.
    pub sha256: [u8; 32],
}

/// Why a pack could not be read.
#[derive(Debug)]
pub enum PackError {
    /// The file could not be read: `{path}: {err}`. Python's `FileNotFoundError` and the
    /// engine's `OSError` land here.
    Io { path: String, err: std::io::Error },
    /// Not a pack: `{path}: not a .basalt model file` (`model_file.py` 284).
    BadMagic { path: String },
    /// A version this build does not read: `{path}: .basalt version {version}, this build reads
    /// version 2`, plus Python's `; upgrade it with tools/migrations/basalt_v1_to_v2.py` when
    /// the version is below 2 (`model_file.py` 286-288).
    BadVersion { path: String, version: u32 },
    /// The file is shorter than its header declares: `{path}: truncated ({got} of {want} bytes)`
    /// (`model_file.py` 290-291).
    Truncated { path: String, got: u64, want: u64 },
    /// The header window cannot hold the index: `{path}: the section index needs {need} bytes,
    /// the file provides {got}`. Python fails with a `struct.error` here.
    IndexShort { path: String, got: usize, need: usize },
    /// More sections than a header window holds: `{path}: {n} sections, a header holds at most
    /// {MAX_SECTIONS}`. Python fails with a `struct.error` here.
    TooManySections { path: String, n: u32 },
    /// A section name that is not valid UTF-8: `{path}: section name {index} is not valid
    /// UTF-8`. Python fails with a `UnicodeDecodeError` here (`model_file.py` 295).
    BadName { path: String, index: usize },
    /// A section that reaches past `file_bytes`: `{path}: section '{name}' reaches {end}, past
    /// file_bytes {file_bytes}`. Python accepts the index and answers short bytes from `read`.
    SectionOutside {
        path: String,
        name: String,
        end: u64,
        file_bytes: u64,
    },
    /// The pack has no such section: `{path}: no section '{name}'`. Python raises `KeyError`.
    MissingSection { path: String, name: String },
    /// A section `pack_info` reads (meta, `tokenizer/*`) larger than `INFO_SECTION_CAP`:
    /// `{path}: section '{name}' is {size} bytes, over the {cap} a meta or tokenizer section may
    /// hold`. Python reads it whole (basalt @ 0db0a4faa `tools/model_file.py` 303-307); a corrupt
    /// index entry would make the start allocate up to the whole file, so this refuses that
    /// model only (condition 3).
    SectionTooLarge {
        path: String,
        name: String,
        size: u64,
        cap: u64,
    },
    /// No tokenizer sections: `{path}: no tokenizer sections` (modelfile.py:66-67).
    NoTokenizer { path: String },
    /// The meta section is not valid JSON: `{path}: the meta section is not valid JSON ({err})`.
    /// Python fails with a `json.JSONDecodeError` here (modelfile.py:98).
    BadMeta { path: String, err: String },
    /// The meta section parses but is not shaped as Python reads it: `{path}: {what}`. The meta is
    /// not a JSON object, or its `gguf_kv` is a truthy non-object; Python fails with an
    /// `AttributeError` at `meta.get(...)` (modelfile.py 110-113). A falsy `gguf_kv` (null, false,
    /// 0, "", []) is not an error: Python's `or {}` reads it as an empty one.
    MetaShape { path: String, what: String },
    /// An architecture Python has a dialect for but this build has not ported yet:
    /// `architecture '{arch}' is not ported yet`. It refuses that model only, never the start
    /// (condition 3); MF2 ports them.
    NotPorted { arch: String },
    /// An architecture nothing knows: `no dialect for architecture 'x'`, with Python's repr
    /// quoting (serve/models/__init__.py:118).
    NoDialect { arch: String },
}

impl Display for PackError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, err } => write!(f, "{path}: {err}"),
            Self::BadMagic { path } => write!(f, "{path}: not a .basalt model file"),
            Self::BadVersion { path, version } => {
                write!(
                    f,
                    "{path}: .basalt version {version}, this build reads version {}",
                    layout::VERSION
                )?;
                if *version < layout::VERSION {
                    write!(f, "; upgrade it with {}", layout::MIGRATION)?;
                }
                Ok(())
            }
            Self::Truncated { path, got, want } => {
                write!(f, "{path}: truncated ({got} of {want} bytes)")
            }
            Self::IndexShort { path, got, need } => {
                write!(
                    f,
                    "{path}: the section index needs {need} bytes, the file provides {got}"
                )
            }
            Self::TooManySections { path, n } => {
                write!(
                    f,
                    "{path}: {n} sections, a header holds at most {}",
                    layout::MAX_SECTIONS
                )
            }
            Self::BadName { path, index } => {
                write!(f, "{path}: section name {index} is not valid UTF-8")
            }
            Self::SectionOutside {
                path,
                name,
                end,
                file_bytes,
            } => {
                write!(
                    f,
                    "{path}: section '{name}' reaches {end}, past file_bytes {file_bytes}"
                )
            }
            Self::MissingSection { path, name } => write!(f, "{path}: no section '{name}'"),
            Self::SectionTooLarge { path, name, size, cap } => write!(
                f,
                "{path}: section '{name}' is {size} bytes, over the {cap} a meta or tokenizer section may hold"
            ),
            Self::NoTokenizer { path } => write!(f, "{path}: no tokenizer sections"),
            Self::BadMeta { path, err } => {
                write!(f, "{path}: the meta section is not valid JSON ({err})")
            }
            Self::MetaShape { path, what } => write!(f, "{path}: {what}"),
            Self::NotPorted { arch } => write!(f, "architecture '{arch}' is not ported yet"),
            Self::NoDialect { arch } => write!(f, "no dialect for architecture {arch}"),
        }
    }
}

impl std::error::Error for PackError {}

/// Equality for a test's `Result<DialectKind, PackError>` comparison: two errors are equal
/// when they are the same variant with the same text; two `Io` errors are never equal
/// (`std::io::Error` has no equality).
impl PartialEq for PackError {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Io { .. }, Self::Io { .. }) => false,
            _ => std::mem::discriminant(self) == std::mem::discriminant(other) && self.to_string() == other.to_string(),
        }
    }
}

/// An I/O failure as a [`PackError::Io`], naming the file.
pub(super) fn io_error(path: &Path, err: std::io::Error) -> PackError {
    PackError::Io {
        path: path.display().to_string(),
        err,
    }
}
