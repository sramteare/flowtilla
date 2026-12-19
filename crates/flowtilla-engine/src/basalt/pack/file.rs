//! The open pack and what it implies for a start (basalt @ 0db0a4faa `tools/model_file.py`
//! 277-321 `ModelFile` for the reader, `serve/engine/modelfile.py` 26-69 and 95-118 for the
//! settings): [`Pack`] reads one section's bytes or verifies its digest, [`PackInfo`] carries
//! the cache dir name, the arch, the chat protocol, the model name, the sampling defaults and
//! the tokenizer sections, and [`with_conversation_dir`] builds the engine words. Nothing here
//! creates or deletes a folder (condition 1): the start makes the cache directory, as
//! `model_config` does.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use super::errors::{io_error, PackError, Section};
use super::index::open_index;
use sha2::{Digest as _, Sha256};

/// The chunk `verify` hashes the section in (Python reads `COPY_CHUNK` = 64 MiB, basalt @
/// 0db0a4faa `tools/model_file.py` 31; the chunk size is unobservable - the digest and the
/// early-end answer are the same).
const VERIFY_CHUNK: usize = 1 << 20;

/// The tokenizer sections the server reads, in Python's order (basalt @ 0db0a4faa
/// `serve/engine/modelfile.py` 62-69 `TOKENIZER_SECTIONS`).
const TOKENIZER_SECTIONS: [&str; 5] = [
    "vocab.json",
    "merges.txt",
    "token_type.json",
    "tokenizer.json",
    "chat_template.jinja",
];

/// The GGUF sampling keys and the request field each one defaults
/// (basalt @ 0db0a4faa `serve/engine/modelfile.py` 18-21 `GGUF_SAMPLING`).
const GGUF_SAMPLING: [(&str, &str); 6] = [
    ("general.sampling.temp", "temperature"),
    ("general.sampling.top_p", "top_p"),
    ("general.sampling.top_k", "top_k"),
    ("general.sampling.min_p", "min_p"),
    ("general.sampling.penalty_repeat", "repetition_penalty"),
    ("general.sampling.penalty_last_n", "penalty_last_n"),
];

/// The pre-tokenizers that name their protocol (basalt @ 0db0a4faa `serve/models/__init__.py`
/// 11 `PROTOCOL_PRETOKENIZERS`).
const PROTOCOL_PRETOKENIZERS: [(&str, &str); 1] = [("qwen4", "qwen4")];

/// An open `.basalt` pack: the path its sections are read from, the version its header declared
/// and the index.
#[derive(Debug)]
pub struct Pack {
    /// The path the pack was opened from, as given.
    pub path: PathBuf,
    /// The version the header declared (always 2 once open).
    pub version: u32,
    sections: BTreeMap<String, Section>,
}

impl Pack {
    /// Open the pack at `path`: the magic, the version, the truncation check and the index of
    /// basalt @ 0db0a4faa `tools/model_file.py` 277-295 `ModelFile.__init__`, plus the index
    /// checks the shape adds (`n <= MAX_SECTIONS`, the index inside the window, names UTF-8,
    /// every section inside `file_bytes`).
    ///
    /// # Errors
    ///
    /// [`PackError::Io`] when the file cannot be read; [`PackError::BadMagic`],
    /// [`PackError::BadVersion`] and [`PackError::Truncated`] with Python's texts;
    /// [`PackError::TooManySections`], [`PackError::IndexShort`], [`PackError::BadName`] and
    /// [`PackError::SectionOutside`] for an index the shape refuses.
    pub fn open(path: &Path) -> Result<Pack, PackError> {
        let (version, sections) = open_index(path)?;
        Ok(Pack {
            path: path.to_path_buf(),
            version,
            sections,
        })
    }

    /// The section names, sorted. Python's `names()` (basalt @ 0db0a4faa `tools/model_file.py`
    /// 297-298) answers them in index order; the reader keeps them sorted and the fixtures
    /// compare them sorted.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.sections.keys().map(String::as_str)
    }

    /// One section's index entry, `None` when the pack has no such section. Python raises
    /// `KeyError`; the reader answers `None` and [`Pack::read`] turns a missing name into
    /// [`PackError::MissingSection`].
    #[must_use]
    pub fn section(&self, name: &str) -> Option<&Section> {
        self.sections.get(name)
    }

    /// Read one section's bytes (basalt @ 0db0a4faa `tools/model_file.py` 303-307 `read`).
    ///
    /// # Errors
    ///
    /// [`PackError::MissingSection`] when the pack has no such section; [`PackError::Io`] when
    /// the file cannot be read (an intact pack's index proves the bytes are there).
    pub fn read(&self, name: &str) -> Result<Vec<u8>, PackError> {
        let section = self.section(name).ok_or_else(|| PackError::MissingSection {
            path: self.path.display().to_string(),
            name: name.to_string(),
        })?;
        let mut file = File::open(&self.path).map_err(|err| io_error(&self.path, err))?;
        file.seek(SeekFrom::Start(section.offset))
            .map_err(|err| io_error(&self.path, err))?;
        let mut buf = vec![0u8; usize::try_from(section.size).unwrap_or_default()];
        file.read_exact(&mut buf).map_err(|err| io_error(&self.path, err))?;
        Ok(buf)
    }

    /// Whether the section's bytes hash to the digest its index entry stores (basalt @ 0db0a4faa
    /// `tools/model_file.py` 307-321 `verify`): the bytes are streamed, and a file that ends
    /// early verifies false, as Python's does.
    ///
    /// # Errors
    ///
    /// [`PackError::MissingSection`] when the pack has no such section; [`PackError::Io`] when
    /// the file cannot be read.
    pub fn verify(&self, name: &str) -> Result<bool, PackError> {
        let section = self.section(name).ok_or_else(|| PackError::MissingSection {
            path: self.path.display().to_string(),
            name: name.to_string(),
        })?;
        let mut file = File::open(&self.path).map_err(|err| io_error(&self.path, err))?;
        file.seek(SeekFrom::Start(section.offset))
            .map_err(|err| io_error(&self.path, err))?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; VERIFY_CHUNK];
        let mut left = section.size;
        while left > 0 {
            let want = usize::min(buf.len(), usize::try_from(left).unwrap_or(usize::MAX));
            match file.read(&mut buf[..want]) {
                Ok(0) => return Ok(false),
                Ok(read) => {
                    hasher.update(&buf[..read]);
                    left -= read as u64;
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(io_error(&self.path, e)),
            }
        }
        Ok(<[u8; 32]>::from(hasher.finalize()) == section.sha256)
    }
}

/// What one open pack implies (basalt @ 0db0a4faa `serve/engine/modelfile.py` 95-118
/// `model_config`, without the engine words and the vision sidecar).
#[derive(Debug)]
pub struct PackInfo {
    /// The whole `meta` section, parsed.
    pub meta: Value,
    /// `gguf_kv` `general.architecture`; `None` when the pack does not name one.
    pub arch: Option<String>,
    /// The pack's chat protocol (basalt @ 0db0a4faa `serve/models/__init__.py` 8-15
    /// `chat_protocol`).
    pub chat_protocol: Option<String>,
    /// The alias, else the meta's `name`, else `"basalt"`.
    pub model_name: String,
    /// The `general.sampling.*` defaults by request field, float32s shortened.
    pub sampling: Map<String, Value>,
    /// The `tokenizer/*` sections by file name (the absent ones skipped).
    pub tokenizer: BTreeMap<String, Vec<u8>>,
    /// The stored meta digest in hex, first 16 characters: Python's cache folder name
    /// (basalt @ 0db0a4faa `serve/engine/modelfile.py` 26-32 `cache_dir`). The digest is the
    /// one the index STORES, not one recomputed from the bytes.
    pub cache_dir_name: String,
}

/// The JSON kind of a value, as the shape refusals name it.
fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "JSON null",
        Value::Bool(_) => "a JSON boolean",
        Value::Number(_) => "a JSON number",
        Value::String(_) => "a JSON string",
        Value::Array(_) => "a JSON array",
        Value::Object(_) => "a JSON object",
    }
}

/// Python's truth of a decoded JSON value, for `meta.get("gguf_kv") or {}`.
fn python_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Read what a pack implies (basalt @ 0db0a4faa `serve/engine/modelfile.py` 95-118): the meta
/// section, the arch and protocol it names, the model name (`alias` wins, else the meta's
/// `name`, else `"basalt"` - an empty one falls through, as Python's `or` does), the sampling
/// defaults and the tokenizer sections. A pack without `tokenizer/vocab.json` is refused with
/// Python's text.
///
/// # Errors
///
/// Whatever [`Pack::read`] answers for `meta` or a tokenizer section, plus
/// [`PackError::BadMeta`] when the meta section is not valid JSON, [`PackError::MetaShape`] when
/// it parses but is not a JSON object or its `gguf_kv` is a truthy non-object (Python raises
/// there), and [`PackError::NoTokenizer`] when the pack has no `tokenizer/vocab.json`.
pub fn pack_info(pack: &Pack, alias: Option<&str>) -> Result<PackInfo, PackError> {
    let meta: Value = serde_json::from_slice(&read_capped(pack, "meta")?).map_err(|err| PackError::BadMeta {
        path: pack.path.display().to_string(),
        err: err.to_string(),
    })?;
    // `meta.get(...)` raises for a meta that is not a JSON object, and `(meta.get("gguf_kv") or {})`
    // raises at its first `.get` for a TRUTHY non-object; a falsy one reads as `{}`
    // (modelfile.py 110-113).
    let Some(meta_map) = meta.as_object() else {
        return Err(PackError::MetaShape {
            path: pack.path.display().to_string(),
            what: format!("the meta section is {}, not an object", json_kind(&meta)),
        });
    };
    let kv = match meta_map.get("gguf_kv") {
        Some(Value::Object(map)) => Value::Object(map.clone()),
        Some(other) if python_truthy(other) => {
            return Err(PackError::MetaShape {
                path: pack.path.display().to_string(),
                what: format!("the meta's gguf_kv is {}, not an object", json_kind(other)),
            });
        }
        _ => Value::Object(Map::new()),
    };

    let arch = kv
        .get("general.architecture")
        .and_then(Value::as_str)
        .map(str::to_string);
    let chat_protocol = kv
        .get("tokenizer.chat_protocol")
        .and_then(Value::as_str)
        // Python's `or` (serve/models/__init__.py 15): an empty protocol falls through too.
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            let pre = kv.get("tokenizer.ggml.pre").and_then(Value::as_str);
            PROTOCOL_PRETOKENIZERS
                .iter()
                .find(|(token, _)| Some(*token) == pre)
                .map(|(_, protocol)| (*protocol).to_string())
        });
    let model_name = alias
        .filter(|s| !s.is_empty())
        .or_else(|| meta.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()))
        .unwrap_or("basalt")
        .to_string();

    let mut sampling = Map::new();
    for (key, field) in GGUF_SAMPLING {
        if let Some(value) = kv.get(key).filter(|v| !v.is_null()) {
            sampling.insert((*field).to_string(), short_f32(value.clone()));
        }
    }

    if pack.section("tokenizer/vocab.json").is_none() {
        return Err(PackError::NoTokenizer {
            path: pack.path.display().to_string(),
        });
    }
    let mut tokenizer = BTreeMap::new();
    for name in TOKENIZER_SECTIONS {
        let section = format!("tokenizer/{name}");
        if pack.section(&section).is_some() {
            tokenizer.insert(name.to_string(), read_capped(pack, &section)?);
        }
    }

    let cache_dir_name = match pack.section("meta") {
        Some(section) => hex_prefix(&section.sha256, 16),
        None => {
            return Err(PackError::MissingSection {
                path: pack.path.display().to_string(),
                name: "meta".to_string(),
            });
        }
    };

    Ok(PackInfo {
        meta,
        arch,
        chat_protocol,
        model_name,
        sampling,
        tokenizer,
        cache_dir_name,
    })
}

/// A GGUF float32 as the shortest decimal that is the same float32 (basalt @ 0db0a4faa
/// `serve/engine/modelfile.py` 44-53 `_short`): 0.949999988079071 -> 0.95. Non-floats pass
/// through; a float no short decimal reaches passes through too, as Python's does.
fn short_f32(value: Value) -> Value {
    let Value::Number(number) = &value else {
        return value;
    };
    if !number.is_f64() {
        return value;
    }
    let Some(v) = number.as_f64() else {
        return value;
    };
    let target = f32_rounded(v).to_bits();
    for digits in 1..=9 {
        // `{:.*e}` writes `digits` significant digits, as Python's `f"{v:.{digits}g}"` does;
        // both parse back to the same float32 when they mean the same number.
        let text = format!("{:.*e}", digits - 1, v);
        if let Ok(parsed) = text.parse::<f64>() {
            if f32_rounded(parsed).to_bits() == target {
                return Value::from(parsed);
            }
        }
    }
    value
}

/// The float32 `v` rounds to under round-to-nearest-ties-to-even - the rounding Python's
/// `struct.pack("<f", v)` applies - as the exact f64 that value occupies, so a comparison can
/// use the bits and no float cast: the grid is 2^(e-23) inside the float32 normal range and
/// the float32 subnormal step 2^-149 below it, `e` being the value's own exponent. A value
/// past the float32 range answers an infinity, where Python's pack raises; a pack's sampling
/// keys are nowhere near it.
fn f32_rounded(v: f64) -> f64 {
    if !v.is_finite() {
        return v;
    }
    let abs = v.abs();
    if abs.to_bits() == 0 {
        return v;
    }
    // The f64's own exponent field, unbiased; the field is at most 2047, so the conversion
    // cannot fail, and it is exact where `log2().floor()` could round across a power of two.
    let e = i32::try_from((abs.to_bits() >> 52) & 0x7ff).unwrap_or(0) - 1023;
    if e >= 128 {
        return f64::INFINITY * if v.is_sign_negative() { -1.0 } else { 1.0 };
    }
    let scale = if e >= -126 { 2f64.powi(e - 23) } else { 2f64.powi(-149) };
    let sign = if v.is_sign_negative() { -1.0 } else { 1.0 };
    // `abs / scale` lands in [2^23, 2^24) (or below 2^23 on the subnormal grid): a power-of-two
    // divisor keeps it exact, and the ties-even rounding is the float32's own.
    (abs / scale).round_ties_even() * scale * sign
}

/// The model's cache directory: `root` (main.rs gives `$HOME/.cache/basalt`) joined with the
/// stored meta digest prefix (basalt @ 0db0a4faa `serve/engine/modelfile.py` 26-32). Nothing
/// is created here (condition 1).
#[must_use]
pub fn cache_dir(root: &Path, info: &PackInfo) -> PathBuf {
    root.join(&info.cache_dir_name)
}

/// `words` plus the default conversation directory (inside the model cache folder `cdir`) when
/// the disk budget is above zero and no directory is named (basalt @ 0db0a4faa
/// `serve/engine/modelfile.py` 35-41 `with_conversation_dir`).
#[must_use]
pub fn with_conversation_dir(words: Vec<String>, cdir: &Path) -> Vec<String> {
    let budget = flag_value(&words, "--conversation-cache-disk-mib");
    let named = flag_value(&words, "--conversation-cache-dir").is_some();
    match budget {
        Some(budget) if is_positive_int(budget) && !named => {
            let mut words = words;
            words.push("--conversation-cache-dir".to_string());
            words.push(cdir.join("conversations").to_string_lossy().into_owned());
            words
        }
        _ => words,
    }
}

/// The word after the last `flag`; `None` when absent or when no word follows (basalt @
/// 0db0a4faa `serve/engine/flags.py` 10-13 `flag_value`: the engine's parser lets a later one
/// win).
fn flag_value<'a>(words: &'a [String], flag: &str) -> Option<&'a str> {
    words
        .iter()
        .rposition(|word| word == flag)
        .and_then(|index| words.get(index + 1))
        .map(String::as_str)
}

/// Whether Python's `budget and budget.isdigit() and int(budget) > 0` holds for `budget`:
/// ASCII digits only (Python's `isdigit` also takes Unicode digits; a pack's budget never
/// carries one), and a value above zero.
fn is_positive_int(budget: &str) -> bool {
    !budget.is_empty() && budget.chars().all(|c| c.is_ascii_digit()) && budget.chars().any(|c| c != '0')
}

/// `bytes` in lower-case hex, first `len` characters (Python's `bytes.hex()[:len]`).
fn hex_prefix(bytes: &[u8], len: usize) -> String {
    const HEX: [u8; 16] = *b"0123456789abcdef";
    let mut out = String::with_capacity(len);
    for b in bytes.iter().take(len.div_ceil(2)) {
        out.push(char::from(HEX[usize::from(*b >> 4)]));
        out.push(char::from(HEX[usize::from(*b & 0x0f)]));
    }
    out
}

/// The most bytes one section `pack_info` reads may hold: meta and the tokenizer files are a
/// few MiB in every real pack, so 256 MiB refuses only a corrupt or hostile index entry, before
/// anything is allocated (`PackError::SectionTooLarge`).
pub(super) const INFO_SECTION_CAP: u64 = 256 << 20;

/// [`Pack::read`] for the sections `pack_info` reads, refused above [`INFO_SECTION_CAP`].
fn read_capped(pack: &Pack, name: &str) -> Result<Vec<u8>, PackError> {
    if let Some(section) = pack.section(name) {
        if section.size > INFO_SECTION_CAP {
            return Err(PackError::SectionTooLarge {
                path: pack.path.display().to_string(),
                name: name.to_string(),
                size: section.size,
                cap: INFO_SECTION_CAP,
            });
        }
    }
    pack.read(name)
}
