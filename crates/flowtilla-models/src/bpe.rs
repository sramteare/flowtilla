//! Byte-level BPE tokenizer for the Qwen4-35B-A3B, Qwen3.8, DeepSeek-V4.1
//! and Muse Glimmer packs.
//!
//! Rust port of the `Tokenizer` class in BASALT `tools/tokenizer.py`: the two
//! `QWEN35_PATTERN` pres (`"qwen4"` with `ignore_merges` on and `"qwen35"`
//! with `ignore_merges` off, `tools/tokenizer.py:97,136-137`), the
//! `"joyai-llm"` pre of the three `JOYAI_PATTERNS` regexes applied IN TURN
//! (`tools/tokenizer.py:49-54,91`, `ignore_merges` off - `"joyai-llm"` is not
//! in `IGNORE_MERGES`) and the `"museglimmer"` pre of the one
//! `MUSEGLIMMER_PATTERN` regex - the o200k split `INKLING2_PATTERNS`
//! (`tools/tokenizer.py:58-66,92`) - with `ignore_merges` on (it IS in
//! `IGNORE_MERGES`, `tools/tokenizer.py::IGNORE_MERGES`), and the
//! `"mistral5"`, `"tekken"`, `"glm4"` and `"glm5"` pres of the one
//! `MISTRAL5_PATTERN` or `GLM4_PATTERN` regex - Tekken v15's own pattern or
//! `ChatGLM` 4's one regex (`tools/tokenizer.py::MISTRAL5_PATTERNS` or
//! `tools/tokenizer.py::GLM4_PATTERNS`) - with `ignore_merges` on (all names
//! ARE in `IGNORE_MERGES`, `tools/tokenizer.py::IGNORE_MERGES`).
//! And the `"gemma4"` pre, the Python's `SentencePiece` path
//! (`tools/tokenizer.py::SENTENCEPIECE`): the span between special tokens is
//! one piece, which starts from its characters - each a one-character entry,
//! else its bytes' `<0xNN>` fallback tokens (type 6), U+2581 read as a space -
//! and merges by rank; a `<0xNN>` token decodes to that byte. Pinned by
//! `tests/gemma4_spm.rs` against `tools/spm_tokenizer_fixtures.py`'s goldens.
//!
//! Function map (Python lines of `tools/tokenizer.py`, basalt @ 0db0a4faa):
//! * [`bytes_to_unicode`] — `bytes_to_unicode` (17-28).
//! * [`Bpe::from_parts`] — `Tokenizer.__init__` (103-158) plus `tokenizer_of`
//!   in `serve/server.py:351-366`.
//! * [`Bpe::encode`] — `encode` and `_encode_matching` (303-341).
//! * `Bpe::encode_run` — `_encode_run` (294-301); `Bpe::encode_plain` —
//!   `_encode_plain` (256-281); `Bpe::split` — `_split` (237-254).
//! * `Bpe::bpe_short` — `_bpe` (180-197); `Bpe::bpe_heap` — `_bpe_heap` (199-233).
//! * `Bpe::spm_symbols` — `_spm_symbols`.
//! * [`Bpe::token_bytes`] — `token_bytes` (343-363); [`Bpe::decode`] —
//!   `decode` (365-366).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// The `qwen35` pre-tokenizer, verbatim from `tools/tokenizer.py:36-45
/// (QWEN35_PATTERN)` — the split both ported pres use
/// (`tools/tokenizer.py:123` falls back to it for `"qwen35"` and `"qwen4"`).
///
/// Public for the coverage test in `tests/qwen_tokenizer.rs`: the one-pattern
/// path of [`Bpe::split`] keeps the gaps and the tail, so it equals Python's
/// `findall` (`tools/tokenizer.py:238-239`, which DROPS the text between
/// matches) only while this pattern's matches cover every byte of the text;
/// that test compiles this exact text and pins the coverage on every corpus
/// text.
pub const QWEN35_PATTERN: &str = concat!(
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+",
    "|\\p{N}",
    "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*",
    "|\\s*[\\r\\n]+",
    "|\\s+(?!\\S)",
    "|\\s+"
);

/// The `museglimmer` pre-tokenizer, verbatim from `tools/tokenizer.py:58-66
/// (INKLING2_PATTERNS)`: the o200k split `OpenAI`'s `tokenizer.json` carries
/// (llama.cpp maps it to `LLAMA_VOCAB_PRE_TYPE_GPT4O`), which BASALT serves
/// under the `"museglimmer"` pre (`PRE_PATTERNS`, `tools/tokenizer.py:91-92`)
/// with `ignore_merges` on (it is in `IGNORE_MERGES`,
/// `tools/tokenizer.py:97`). The seven alternatives are the seven raw strings
/// the Python list holds; `concat!` joins them into the one pattern string,
/// as [`QWEN35_PATTERN`] joins its own.
///
/// Public for the parity test in `tests/museglimmer_tokenizer.rs`: it pins
/// this exact text against the pattern the reference recorded, and the pieces
/// its `find_iter` cuts - which tile every corpus text, the way the qwen
/// coverage test holds of [`QWEN35_PATTERN`].
pub const MUSEGLIMMER_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// The `mistral5` and `tekken` pre-tokenizers, verbatim from
/// `tools/tokenizer.py::MISTRAL5_PATTERNS`: Tekken v15's own pattern - the
/// GPT-4o letter classes, digits in right-aligned runs of three, applied by
/// tiktoken (a piece that is an entry is that token). Both names share this
/// one pattern (`tools/tokenizer.py::PRE_PATTERNS`) and both are in
/// `IGNORE_MERGES` (`tools/tokenizer.py::IGNORE_MERGES`), so
/// `ignore_merges` is on for both. The eight alternatives are the eight raw
/// strings the Python list holds; `concat!` joins them into the one pattern
/// string, as [`MUSEGLIMMER_PATTERN`] joins its own.
///
/// Public for the parity test in `tests/mistral5_split.rs`: it pins this
/// exact text against the pattern the reference recorded, and the pieces
/// its `find_iter` cuts - which tile every corpus text, the way the qwen
/// coverage test holds of [`QWEN35_PATTERN`].
pub const MISTRAL5_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))",
    r"|\p{N}{1,2}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// The `glm4` and `glm5` pre-tokenizers, verbatim from
/// `tools/tokenizer.py::GLM4_PATTERNS`: `ChatGLM` 4's one regex, with digit runs
/// of up to three and the letter class `\p{L}` without `\p{M}`. Both names
/// share this one pattern (`tools/tokenizer.py::PRE_PATTERNS`) and both are in
/// `IGNORE_MERGES` (`tools/tokenizer.py::IGNORE_MERGES`), so `ignore_merges`
/// is on for both. The seven alternatives are the seven raw strings the Python
/// list holds; `concat!` joins them into the one pattern string, as
/// [`MISTRAL5_PATTERN`] joins its own.
///
/// Public for the parity test in `tests/glm_split.rs`: it pins this exact text
/// against the pattern the reference recorded, and the pieces its `find_iter`
/// cuts - which tile every corpus text.
pub const GLM4_PATTERN: &str = concat!(
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
    r"|[^\r\n\p{L}\p{N}]?\p{L}+",
    r"|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// The `joyai-llm` pre-tokenizer, verbatim from `tools/tokenizer.py:49-53
/// (JOYAI_PATTERNS)` - the comment at 47-48 states the semantics: the regexes
/// apply in turn, each one splitting the pieces the previous left; text a
/// regex does not match stays a piece for the next. Digit runs of up to three,
/// then CJK Unified Ideographs / Hiragana / Katakana runs, then the
/// letter/punctuation/whitespace regex. The second pattern's escapes are
/// Rust `\u{...}` escapes of the compiler, resolved to the very characters
/// the Python's non-raw string holds (the third pattern is a raw string in
/// both languages; `r##"..."##` because it contains `"#`).
const JOYAI_PATTERNS: [&str; 3] = [
    r"\p{N}{1,3}",
    "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+",
    r##"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##,
];

/// The `gemma4` pre-tokenizer, verbatim from `tools/tokenizer.py::PRE_PATTERNS["gemma4"]`: the whole span between
/// special tokens is one piece.
pub const GEMMA4_PATTERN: &str = r"(?s).+";

/// One pre-tokenizer this port runs: Python's `PRE_PATTERNS` entry (or the
/// `QWEN35_PATTERN` fallback) and whether the name is in `IGNORE_MERGES`
/// (`tools/tokenizer.py`).
pub struct PreTokenizer {
    pub name: &'static str,
    pub patterns: &'static [&'static str],
    pub ignore_merges: bool,
    /// The name is in the Python's `SENTENCEPIECE`
    /// (`tools/tokenizer.py::SENTENCEPIECE`): pieces start from one-character
    /// entries or `<0xNN>` byte-fallback tokens.
    pub sentencepiece: bool,
}

/// The ported pre-tokenizers. `"gemma4"` is the `SentencePiece` path
/// (`sentencepiece: true`).
///
/// `self._res = [regex.compile(p) for p in PRE_PATTERNS.get(pre,
/// [QWEN35_PATTERN])]` (`tools/tokenizer.py:136`): the qwen35 split is the
/// one-pattern fallback, so `"qwen4"` and `"qwen35"` both hold
/// `[QWEN35_PATTERN]` — `"qwen4"` with `ignore_merges` on and `"qwen35"`
/// with `ignore_merges` off (`tools/tokenizer.py:97,136-137`) — `"joyai-llm"`
/// is the three-pattern `JOYAI_PATTERNS` list, applied IN TURN
/// (`tools/tokenizer.py:49-54,91`), and `"museglimmer"` and `"inkling2"` are
/// the one-pattern `INKLING2_PATTERNS` entry, the o200k split
/// (`tools/tokenizer.py:58-66,91-92`), with `ignore_merges` on, and
/// `"mistral5"` and `"tekken"` are the one-pattern `MISTRAL5_PATTERNS`
/// entry (`tools/tokenizer.py::MISTRAL5_PATTERNS`), with `ignore_merges` on.
/// `"glm4"` and `"glm5"` are the one-pattern `GLM4_PATTERNS` entry
/// (`tools/tokenizer.py::GLM4_PATTERNS`), with `ignore_merges` on.
/// `self.ignore_merges = pre in IGNORE_MERGES` (`tools/tokenizer.py:137`)
/// with `IGNORE_MERGES = {"inkling2", "glm4", "glm5", "qwen4", "mistral5",
/// "tekken", "museglimmer"}` (`tools/tokenizer.py::IGNORE_MERGES`): of the
/// ported pres qwen4, museglimmer, inkling2, mistral5, tekken, glm4 and glm5 are in —
/// `"qwen35"`
/// and `"joyai-llm"` are NOT, so a
/// piece that is a vocabulary entry still goes through the ranked merges.
/// Any other pre is refused instead of silently encoding the wrong way.
pub const PRE_TOKENIZERS: &[PreTokenizer] = &[
    PreTokenizer {
        name: "qwen4",
        patterns: &[QWEN35_PATTERN],
        ignore_merges: true,
        sentencepiece: false,
    },
    PreTokenizer {
        name: "qwen35",
        patterns: &[QWEN35_PATTERN],
        ignore_merges: false,
        sentencepiece: false,
    },
    PreTokenizer {
        name: "joyai-llm",
        patterns: &JOYAI_PATTERNS,
        ignore_merges: false,
        sentencepiece: false,
    },
    // hy_v4 shares JOYAI_PATTERNS and is not in IGNORE_MERGES (tools/tokenizer.py:55,91,97).
    PreTokenizer {
        name: "hy_v4",
        patterns: &JOYAI_PATTERNS,
        ignore_merges: false,
        sentencepiece: false,
    },
    PreTokenizer {
        name: "museglimmer",
        patterns: &[MUSEGLIMMER_PATTERN],
        ignore_merges: true,
        sentencepiece: false,
    },
    PreTokenizer {
        name: "inkling2",
        patterns: &[MUSEGLIMMER_PATTERN],
        ignore_merges: true,
        sentencepiece: false,
    },
    PreTokenizer {
        name: "mistral5",
        patterns: &[MISTRAL5_PATTERN],
        ignore_merges: true,
        sentencepiece: false,
    },
    PreTokenizer {
        name: "tekken",
        patterns: &[MISTRAL5_PATTERN],
        ignore_merges: true,
        sentencepiece: false,
    },
    PreTokenizer {
        name: "glm4",
        patterns: &[GLM4_PATTERN],
        ignore_merges: true,
        sentencepiece: false,
    },
    PreTokenizer {
        name: "glm5",
        patterns: &[GLM4_PATTERN],
        ignore_merges: true,
        sentencepiece: false,
    },
    PreTokenizer {
        name: "gemma4",
        patterns: &[GEMMA4_PATTERN],
        ignore_merges: false,
        sentencepiece: true,
    },
];

/// `_bpe`'s `HEAP_MIN = 64` (`tools/tokenizer.py:199`): longer words merge through the heap.
const HEAP_MIN: usize = 64;

/// Why [`Bpe::from_parts`] or [`Bpe::encode`] refuses its inputs, or why an id
/// lookup failed. One variant per refusal the Python `Tokenizer` raises
/// (`__init__` and the encode path), plus the malformed-input, bad-id,
/// bad-offset and outside-the-port pre-tokenizer cases.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BpeError {
    /// `vocabulary has duplicate tokens`: the same token string twice.
    DuplicateToken(String),
    /// `merge %d is not a pair`: a merges line that does not split into exactly two tokens.
    MergeNotPair(usize, String),
    /// `merge %d names a token outside the vocabulary`.
    MergeUnknownToken(usize, String),
    /// `vocab.json`/`token_type.json` is not the JSON the pack's `tokenizer/`
    /// sections must hold. It is also the kind of the per-id refusal of
    /// [`Bpe::token_bytes`]: a token with a character outside the byte
    /// alphabet fails only when THAT id's bytes are asked for, as the
    /// Python's lazy `token_bytes` raises only then.
    BadJson(String),
    /// A token id outside the vocabulary, the Python's `IndexError`.
    IdOutOfRange(u32),
    /// The pre-tokenizer failed to compile (the Python raises at `__init__`
    /// too).
    BadPattern(String),
    /// A match attempt of the pre-tokenizer or the literal alternation failed
    /// during encoding; the Python raises out of the iterator there, so no
    /// silent stop.
    RegexMatch(String),
    /// BPE produced a token outside the vocabulary, the Python's `KeyError`
    /// in `_encode_plain` (`tools/tokenizer.py:274-279`).
    TokenOutsideVocab(String),
    /// `token_type.json` holds a type 3/4 entry (or, under a `SentencePiece`
    /// pre, a type 6 entry) at an index without a token: the Python's
    /// `IndexError` in `__init__`.
    TypesBeyondTokens(usize),
    /// `a SentencePiece vocabulary needs a byte-fallback token for every byte`:
    /// the type-6 tokens cover this many distinct bytes, not 256.
    NoByteFallback(usize),
    /// A type-6 token whose characters 3..5 are not a hex byte: the Python's
    /// `ValueError` from `int(tokens[i][3:5], 16)`.
    BadByteToken(usize, String),
    /// `token_type.json` is shorter than the vocabulary under a `SentencePiece`
    /// pre: the Python's `IndexError` at `types[i]`.
    TypesShorterThanTokens(usize),
    /// An index that must become a `u32` token id does not fit.
    IdOverflow(usize),
    /// A `plain` endpoint or a cut of [`Bpe::encode`] lies past the end of
    /// the text or inside a character; Python's code-point slicing cannot be
    /// misused this way, so the port refuses instead.
    BadOffset(usize),
    /// The `pre` of [`Bpe::from_parts`] names a pre-tokenizer this port does
    /// not cover: `"qwen4"` and `"qwen35"` (the same `QWEN35_PATTERN` split,
    /// the first with `ignore_merges` on and the second off), `"joyai-llm"`
    /// and `"hy_v4"` (the three `JOYAI_PATTERNS` regexes applied in turn),
    /// `"museglimmer"` and `"inkling2"` (the one `MUSEGLIMMER_PATTERN` regex,
    /// the o200k split), `"mistral5"`, `"tekken"`, `"glm4"` and `"glm5"`
    /// (the one `MISTRAL5_PATTERN` or `GLM4_PATTERN` regex, respectively
    /// `tools/tokenizer.py::MISTRAL5_PATTERNS` or
    /// `tools/tokenizer.py::GLM4_PATTERNS`, `ignore_merges` on), and
    /// `"gemma4"` (the `SentencePiece` path) are ported; every other pre is
    /// refused, not encoded as if it were one of them.
    UnsupportedPre(String),
}

impl std::fmt::Display for BpeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DuplicateToken(token) => write!(f, "vocabulary has duplicate token: {token:?}"),
            Self::MergeNotPair(i, line) => write!(f, "merge {i} is not a pair: {line:?}"),
            Self::MergeUnknownToken(i, line) => {
                write!(f, "merge {i} names a token outside the vocabulary: {line:?}")
            }
            Self::BadJson(msg) => write!(f, "bad tokenizer data: {msg}"),
            Self::IdOutOfRange(id) => write!(f, "token id {id} is outside the vocabulary"),
            Self::BadPattern(msg) => write!(f, "pre-tokenizer pattern: {msg}"),
            Self::RegexMatch(msg) => write!(f, "regex match attempt failed: {msg}"),
            Self::TokenOutsideVocab(token) => {
                write!(f, "BPE produced a token outside the vocabulary: {token:?}")
            }
            Self::TypesBeyondTokens(i) => {
                write!(f, "token_type.json entry {i} has no token in the vocabulary")
            }
            Self::NoByteFallback(n) => {
                write!(
                    f,
                    "a SentencePiece vocabulary needs a byte-fallback token for every byte ({n} of 256)"
                )
            }
            Self::BadByteToken(i, token) => {
                write!(f, "token {i} is a byte-fallback token with a bad spelling: {token:?}")
            }
            Self::TypesShorterThanTokens(i) => write!(f, "token_type.json has no entry for token {i}"),
            Self::IdOverflow(i) => write!(f, "index {i} does not fit a u32 token id"),
            Self::BadOffset(x) => write!(f, "offset {x} is past the end of the text or not on a char boundary"),
            Self::UnsupportedPre(pre) => write!(f, "unsupported pre-tokenizer: {pre:?}"),
        }
    }
}

impl std::error::Error for BpeError {}

/// The GPT-2 byte encoder, `bytes_to_unicode` (`tools/tokenizer.py:17-28`):
/// bytes 33..126, 161..172 and 174..255 spell themselves, the other 68 shift
/// to code points 256+n in byte order; a wrong order is invisible in the ids.
#[must_use]
pub fn bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut n: u32 = 0;
    for b in 0u32..256 {
        let code = if is_printable_byte(b) {
            b
        } else {
            let c = 256 + n;
            n += 1;
            c
        };
        table[usize::try_from(b).unwrap_or(usize::MAX)] = char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER);
    }
    table
}

/// The three printable ranges of [`bytes_to_unicode`].
fn is_printable_byte(b: u32) -> bool {
    (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b)
}

/// The Python's `UNICODE_TO_BYTE` (`tools/tokenizer.py:31`): the exact inverse
/// of [`bytes_to_unicode`] — only the 188 printable bytes spell themselves,
/// and the 68 shifted ones are the code points 256+n in byte order. U+0000 to
/// U+0020, U+007F to U+00A0 and U+00AD have no entry.
fn unicode_to_byte(c: char) -> Option<u8> {
    let cp = u32::from(c);
    if cp < 256 {
        // Only a printable byte spells itself: a non-printable code point
        // below 256 is NOT in the table.
        if is_printable_byte(cp) {
            u8::try_from(cp).ok()
        } else {
            None
        }
    } else if (256..256 + 68).contains(&cp) {
        let mut n = cp - 256;
        for b in 0u32..256 {
            if !is_printable_byte(b) {
                if n == 0 {
                    return u8::try_from(b).ok();
                }
                n -= 1;
            }
        }
        None
    } else {
        None
    }
}

/// `_one_character` (`tools/tokenizer.py`): a token spelled in the byte alphabet that is one whole UTF-8 character.
fn one_character(spelled: &str) -> bool {
    if spelled.is_empty() {
        return false;
    }
    let mut raw = Vec::with_capacity(spelled.len());
    for c in spelled.chars() {
        let Some(b) = unicode_to_byte(c) else {
            return false;
        };
        raw.push(b);
    }
    match std::str::from_utf8(&raw) {
        Ok(text) => text.chars().count() == 1,
        Err(_) => false,
    }
}

/// [`sentencepiece_parts`]'s answer: the byte-fallback tokens (index = byte),
/// the one-character entries, and every type-6 id with its byte.
type SentencePieceParts = (Vec<String>, HashSet<String>, Vec<(usize, u8)>);

/// The `SentencePiece` setup of `Tokenizer.__init__`
/// (`tools/tokenizer.py::SENTENCEPIECE`): `self.byte_tokens` from the type-6
/// tokens (`int(tokens[i][3:5], 16)`, a later token for a byte wins), the
/// refusal unless all 256 bytes are covered, then `self.chars`, the
/// one-character entries whose type is not 3, 4 or 6. All three are empty
/// when `enabled` is false (every byte-level pre).
fn sentencepiece_parts(
    tokens: &[Option<String>],
    types: &[i64],
    enabled: bool,
) -> Result<SentencePieceParts, BpeError> {
    if !enabled {
        return Ok((Vec::new(), HashSet::new(), Vec::new()));
    }
    let mut by_byte: Vec<Option<String>> = vec![None; 256];
    let mut byte_of_id = Vec::new();
    let mut chars = HashSet::new();
    for (i, ty) in types.iter().enumerate() {
        if *ty != 6 {
            continue;
        }
        let Some(Some(token)) = tokens.get(i) else {
            return Err(BpeError::TypesBeyondTokens(i));
        };
        let hex: String = token.chars().skip(3).take(2).collect();
        let b = u8::from_str_radix(&hex, 16).map_err(|_| BpeError::BadByteToken(i, token.clone()))?;
        by_byte[usize::from(b)] = Some(token.clone());
        byte_of_id.push((i, b));
    }
    let covered = by_byte.iter().filter(|token| token.is_some()).count();
    if covered != 256 {
        return Err(BpeError::NoByteFallback(covered));
    }
    for (i, token) in tokens.iter().enumerate() {
        let token = token
            .as_deref()
            .ok_or_else(|| BpeError::BadJson(format!("id {i} has no token")))?;
        let ty = *types.get(i).ok_or(BpeError::TypesShorterThanTokens(i))?;
        if ty != 3 && ty != 4 && ty != 6 && one_character(token) {
            chars.insert(token.to_string());
        }
    }
    let byte_tokens = by_byte.into_iter().flatten().collect();
    Ok((byte_tokens, chars, byte_of_id))
}

/// The Python's `regex.escape` for the alternation literals.
fn escape_literal(lit: &str) -> String {
    let mut out = String::with_capacity(lit.len() + 4);
    for c in lit.chars() {
        if "|()[]{}*+?.^$\\/".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// One entry of the special-literal alternation (`__init__`'s token types 3
/// and 4, `tools/tokenizer.py:140-151`).
#[derive(Clone, Debug)]
struct SpecialLiteral {
    /// The literal as stored in the vocabulary, matched against raw text.
    text: String,
}

/// `_alt` (`tools/tokenizer.py:154-158`): the literals joined longest first so
/// a long literal cannot lose to a shorter prefix; `Ok(None)` when empty. A
/// literal that will not compile is [`BpeError::BadPattern`], never a hidden
/// None (a None alternation would silently make specials never match).
fn alt(literals: &[SpecialLiteral]) -> Result<Option<fancy_regex::Regex>, BpeError> {
    if literals.is_empty() {
        return Ok(None);
    }
    let mut order: Vec<&SpecialLiteral> = literals.iter().collect();
    order.sort_by_key(|s| Reverse(s.text.chars().count()));
    let joined = order
        .iter()
        .map(|s| escape_literal(&s.text))
        .collect::<Vec<_>>()
        .join("|");
    fancy_regex::Regex::new(&joined)
        .map(Some)
        .map_err(|e| BpeError::BadPattern(e.to_string()))
}

/// `_bpe`'s `best_rank` local: the rank of the current best pair.
fn best_rank(best: Option<(u32, usize)>) -> u32 {
    match best {
        Some((rank, _)) => rank,
        None => u32::MAX,
    }
}

/// The merge rank of the pair of symbols interned at `a` and `b`.
fn pair_rank(syms: &[String], ranks: &HashMap<(String, String), u32>, a: usize, b: usize) -> Option<u32> {
    let left = syms.get(a)?.clone();
    let right = syms.get(b)?.clone();
    ranks.get(&(left, right)).copied()
}

/// The vocabulary symbol table of one `_bpe_heap` run: symbols are strings,
/// interned as ids so heap entries stay copyable. The ids are `usize` (the
/// Python compares the pair strings on equal (rank, position), which cannot
/// change the result, because only one entry for one position is ever
/// un-stale), so no id can silently saturate: an interned symbol is always a
/// valid index into `syms`.
fn intern(syms: &mut Vec<String>, names: &mut HashMap<String, usize>, s: String) -> usize {
    if let Some(&i) = names.get(&s) {
        return i;
    }
    let i = syms.len();
    syms.push(s.clone());
    names.insert(s, i);
    i
}

/// The `_bpe_heap` pair ordering: `(rank, position)` ascending, so the lowest
/// rank merges first and the leftmost pair wins on equal ranks, as the
/// Python's heap tuple `(rank, index, left, right)` does.
fn heap_key(rank: u32, pos: usize, left: usize, right: usize) -> Reverse<(u32, usize, usize, usize)> {
    Reverse((rank, pos, left, right))
}

/// Byte-level BPE tokenizer, the `QWEN35_PATTERN`, the `JOYAI_PATTERNS`, the
/// `MUSEGLIMMER_PATTERN`, the `MISTRAL5_PATTERN` or the `GLM4_PATTERN` split,
/// `ignore_merges` as [`Bpe::from_parts`] sets it from the `pre`.
pub struct Bpe {
    /// token string -> id, the Python `self.ids`.
    encoder: HashMap<String, u32>,
    /// id -> its raw bytes, or the reason that id has none: one entry per
    /// id, with the failure kept per id, as the Python's lazy `token_bytes`
    /// (`tools/tokenizer.py:343-363`) computes each id's bytes only when they
    /// are asked for.
    token_bytes_table: Vec<Result<Vec<u8>, BpeError>>,
    /// pair of token strings -> merge rank, lower merges first (`self.ranks`).
    ranks: HashMap<(String, String), u32>,
    /// `self.ignore_merges` (`tools/tokenizer.py:137`): `from_parts` sets it
    /// per pre — `"qwen4"`, `"museglimmer"`, `"inkling2"`, `"mistral5"`,
    /// `"tekken"`, `"glm4"` and `"glm5"` are in the Python's `IGNORE_MERGES`
    /// (`tools/tokenizer.py::IGNORE_MERGES`), while `"qwen35"`, `"joyai-llm"`,
    /// `"hy_v4"` and `"gemma4"` are not.
    ignore_merges: bool,
    /// `self.sentencepiece` (`tools/tokenizer.py::SENTENCEPIECE`).
    sentencepiece: bool,
    /// `self.byte_tokens`: index = byte, 256 entries under a `SentencePiece` pre,
    /// empty otherwise.
    byte_tokens: Vec<String>,
    /// `self.chars`: the one-character entries a piece starts from.
    chars: HashSet<String>,
    /// token -> id of the type 3/4 literals (`self.special_tokens`).
    special_ids: HashMap<String, u32>,
    /// The special literals in the Python dict's order, `Tokenizer.__init__`
    /// (`tools/tokenizer.py` 142-146): the dict is filled in id order and a
    /// repeated key keeps its FIRST place (its value becomes the last id), so
    /// this list pushes a literal only the first time it is seen.
    special_order: Vec<String>,
    /// the type 4 literals and the type 3 + 4 literals, longest first.
    always_re: Option<fancy_regex::Regex>,
    all_re: Option<fancy_regex::Regex>,
    /// `self._res` (`tools/tokenizer.py:123`): the compiled pre-tokenizer
    /// patterns. A list, because Python's `_split` (237-254) applies several
    /// regexes IN TURN - each one splitting only the pieces the previous left.
    patterns: Vec<fancy_regex::Regex>,
}

impl std::fmt::Debug for Bpe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bpe")
            .field("vocab_size", &self.encoder.len())
            .field("merges", &self.ranks.len())
            .field("specials", &self.special_ids.len())
            .finish_non_exhaustive()
    }
}

impl Bpe {
    /// Read the three sections the pack's `tokenizer/` directory holds, as
    /// `tokenizer_of` (`serve/server.py:351-366`) hands them to
    /// `Tokenizer.__init__` (`tools/tokenizer.py:103-158`): `vocab.json` (a
    /// token -> id object), `merges.txt` (one `left right` merge per line,
    /// split on `'\n'` exactly as Python does) and `token_type.json` (a list
    /// of ints). `pre` is the `pre` field of the pack's
    /// `tokenizer/tokenizer.json`; `tokenizer_of` defaults it to `"qwen35"`
    /// when that file is absent. This port covers exactly the pres in
    /// [`PRE_TOKENIZERS`], and no other pre.
    ///
    /// # Errors
    ///
    /// [`BpeError::UnsupportedPre`] when `pre` names a pre-tokenizer other
    /// than `"qwen4"`, `"qwen35"`, `"joyai-llm"`, `"hy_v4"`, `"museglimmer"`,
    /// `"inkling2"`, `"mistral5"`, `"tekken"`, `"glm4"`, `"glm5"` or
    /// `"gemma4"`;
    /// [`BpeError::BadJson`] when
    /// a file is not the JSON shape or the vocab ids do not cover `0..len`
    /// once each;
    /// [`BpeError::DuplicateToken`] for a repeated token;
    /// [`BpeError::MergeNotPair`] and [`BpeError::MergeUnknownToken`] for a
    /// bad merge line; [`BpeError::TypesBeyondTokens`] when `token_type.json`
    /// holds a type 3/4 entry past the vocabulary; [`BpeError::IdOverflow`]
    /// when a token index does not fit a `u32` id; [`BpeError::BadPattern`]
    /// when the pre-tokenizer or a special alternation does not compile;
    /// [`BpeError::NoByteFallback`] when a `SentencePiece` vocabulary does not
    /// have a byte-fallback token for every byte;
    /// [`BpeError::BadByteToken`] when a type-6 token has a bad byte spelling;
    /// [`BpeError::TypesShorterThanTokens`] when `token_type.json` is shorter
    /// than the vocabulary under a `SentencePiece` pre.
    pub fn from_parts(vocab_json: &str, merges_txt: &str, token_type_json: &str, pre: &str) -> Result<Bpe, BpeError> {
        let Some(entry) = PRE_TOKENIZERS.iter().find(|entry| entry.name == pre) else {
            return Err(BpeError::UnsupportedPre(pre.to_string()));
        };
        let ignore_merges = entry.ignore_merges;
        let patterns = entry
            .patterns
            .iter()
            .map(|p| fancy_regex::Regex::new(p))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| BpeError::BadPattern(e.to_string()))?;

        let value: serde_json::Value =
            serde_json::from_str(vocab_json).map_err(|e| BpeError::BadJson(e.to_string()))?;
        let map = value
            .as_object()
            .ok_or_else(|| BpeError::BadJson("vocab.json is not a JSON object".to_string()))?;
        let mut tokens: Vec<Option<String>> = vec![None; map.len()];
        for (token, id) in map {
            let raw = id.as_u64().ok_or_else(|| {
                BpeError::BadJson(format!("vocab.json id of {token:?} is not a non-negative integer"))
            })?;
            let idx = usize::try_from(raw)
                .map_err(|_| BpeError::BadJson(format!("vocab.json id of {token:?} is out of range")))?;
            if idx >= tokens.len() {
                return Err(BpeError::BadJson(format!(
                    "vocab.json id {raw} of {token:?} is outside 0..{}",
                    tokens.len()
                )));
            }
            tokens[idx] = Some(token.clone());
        }
        let mut encoder: HashMap<String, u32> = HashMap::with_capacity(tokens.len());
        for (i, token) in tokens.iter().enumerate() {
            let id = u32::try_from(i)
                .map_err(|_| BpeError::BadJson(format!("vocabulary of {} is too large", tokens.len())))?;
            let token = token
                .as_ref()
                .ok_or_else(|| BpeError::BadJson(format!("vocab.json leaves id {i} without a token")))?;
            if encoder.insert(token.clone(), id).is_some() {
                return Err(BpeError::DuplicateToken(token.clone()));
            }
        }

        let mut ranks: HashMap<(String, String), u32> = HashMap::new();
        for (i, line) in merges_txt.split('\n').enumerate() {
            let rank = u32::try_from(i).map_err(|_| BpeError::MergeNotPair(i, line.to_string()))?;
            let parts: Vec<&str> = line.split(' ').collect();
            if parts.len() != 2 {
                return Err(BpeError::MergeNotPair(i, line.to_string()));
            }
            if !encoder.contains_key(parts[0]) || !encoder.contains_key(parts[1]) {
                return Err(BpeError::MergeUnknownToken(i, line.to_string()));
            }
            // A repeated pair keeps its last rank, as the Python's dict does.
            ranks.insert((parts[0].to_string(), parts[1].to_string()), rank);
        }

        let types: Vec<i64> = serde_json::from_str(token_type_json).map_err(|e| BpeError::BadJson(e.to_string()))?;

        let (byte_tokens, chars, byte_of_id) = sentencepiece_parts(&tokens, &types, entry.sentencepiece)?;

        // The special tokens: GGUF token types 3 (CONTROL, matched only with
        // parse_special) and 4 (USER_DEFINED, always), __init__ 140-151. The
        // alternation is longest literal first.
        let mut always_entries: Vec<SpecialLiteral> = Vec::new();
        let mut all_entries: Vec<SpecialLiteral> = Vec::new();
        let mut special_ids: HashMap<String, u32> = HashMap::new();
        let mut special_order: Vec<String> = Vec::new();
        for (i, ty) in types.iter().enumerate() {
            if *ty != 3 && *ty != 4 {
                continue;
            }
            let Some(Some(token)) = tokens.get(i) else {
                // more types than tokens: the Python's IndexError.
                return Err(BpeError::TypesBeyondTokens(i));
            };
            let Ok(id) = u32::try_from(i) else {
                return Err(BpeError::IdOverflow(i));
            };
            // The Python's dict insert in id order: the last entry wins. The
            // order list keeps the dict's first-insertion place, so a literal
            // is pushed only the first time it is seen (`tools/tokenizer.py`
            // 142-146: a repeated key keeps its first place).
            if !special_ids.contains_key(token) {
                special_order.push(token.clone());
            }
            special_ids.insert(token.clone(), id);
            if *ty == 4 {
                always_entries.push(SpecialLiteral { text: token.clone() });
            }
            all_entries.push(SpecialLiteral { text: token.clone() });
        }

        let mut token_bytes_table = build_token_bytes(&tokens, &special_ids);
        for (i, b) in byte_of_id {
            token_bytes_table[i] = Ok(vec![b]);
        }
        let bpe = Bpe {
            encoder,
            token_bytes_table,
            ranks,
            ignore_merges,
            sentencepiece: entry.sentencepiece,
            byte_tokens,
            chars,
            special_ids,
            special_order,
            always_re: alt(&always_entries)?,
            all_re: alt(&all_entries)?,
            patterns,
        };
        Ok(bpe)
    }

    /// The token count, `len(self.tokens)`.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.encoder.len()
    }

    /// The type 3/4 special literals in the Python dict's order
    /// (`self.special_tokens`, `Tokenizer.__init__` `tools/tokenizer.py`
    /// 142-146): id order, with a repeated literal keeping the place of its
    /// FIRST appearance. `serve/util/text.py` 43-49 `control_literals` reads
    /// them off in this order.
    #[must_use]
    pub fn special_literals(&self) -> &[String] {
        &self.special_order
    }

    /// `Tokenizer.encode` (`tools/tokenizer.py:347-360`): emit literal
    /// special matches as single tokens and BPE the rest. Type 4 literals
    /// always match; type 3 only when `parse_special` is set. `plain` (start,
    /// end) spans and `cuts` are UTF-8 byte offsets on char boundaries: a
    /// special whose match starts inside a merged `plain` span stays ordinary
    /// text, and the text between two `cuts` is pre-tokenized on its own.
    ///
    /// # Errors
    ///
    /// [`BpeError::BadOffset`] when a `plain` endpoint or a cut lies past the
    /// end of `text` or inside a character; [`BpeError::RegexMatch`] when a
    /// match attempt fails; [`BpeError::TokenOutsideVocab`] when BPE produces
    /// a token outside the vocabulary.
    pub fn encode(
        &self,
        text: &str,
        parse_special: bool,
        plain: &[(usize, usize)],
        cuts: &[usize],
    ) -> Result<Vec<u32>, BpeError> {
        // Refuse bad offsets before any work: no snapping, no panic at the
        // slicing below.
        for &(a, b) in plain {
            if !Self::offset_ok(text, a) {
                return Err(BpeError::BadOffset(a));
            }
            if !Self::offset_ok(text, b) {
                return Err(BpeError::BadOffset(b));
            }
        }
        for &c in cuts {
            if !Self::offset_ok(text, c) {
                return Err(BpeError::BadOffset(c));
            }
        }
        // `encode` picks the alternation; a None pattern matches nothing, as in Python.
        let Some(pat) = (if parse_special {
            self.all_re.as_ref()
        } else {
            self.always_re.as_ref()
        }) else {
            let mut sorted: Vec<usize> = cuts.to_vec();
            sorted.sort_unstable();
            return self.encode_run(text, 0, text.len(), &sorted);
        };
        // `_encode_matching` (`tools/tokenizer.py:305-345`): merge the plain
        // spans. The `a < b` filter drops the empty spans, as the Python does.
        let mut spans: Vec<(usize, usize)> = plain.iter().copied().filter(|(a, b)| a < b).collect();
        spans.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
        for (a, b) in spans {
            match merged.last_mut() {
                Some(last) if a <= last.1 => {
                    if b > last.1 {
                        last.1 = b;
                    }
                }
                _ => merged.push((a, b)),
            }
        }
        let (span_starts, span_ends): (Vec<usize>, Vec<usize>) = merged.into_iter().unzip();
        let n_spans = span_starts.len();
        let mut cuts: Vec<usize> = cuts.to_vec();
        cuts.sort_unstable();

        let mut out: Vec<u32> = Vec::new();
        let mut pos = 0usize;
        let mut j = 0usize;
        for m in pat.find_iter(text) {
            // A failed match attempt raises in the Python.
            let m = m.map_err(|e| BpeError::RegexMatch(e.to_string()))?;
            let start = m.start();
            if n_spans > 0 {
                while j < n_spans && span_ends[j] <= start {
                    j += 1;
                }
                if j < n_spans && span_starts[j] <= start {
                    continue; // inside a merged plain span, by design
                }
            }
            if start > pos {
                out.extend(self.encode_run(text, pos, start, &cuts)?);
            }
            let Some(&id) = self.special_ids.get(m.as_str()) else {
                continue; // unreachable: the alternation holds exactly these literals
            };
            out.push(id);
            pos = m.end();
        }
        if pos < text.len() {
            out.extend(self.encode_run(text, pos, text.len(), &cuts)?);
        }
        Ok(out)
    }

    /// A usable byte offset into `text`: not past the end, and on a char
    /// boundary.
    fn offset_ok(text: &str, x: usize) -> bool {
        x <= text.len() && text.is_char_boundary(x)
    }

    /// `_encode_run` (`tools/tokenizer.py:294-303`): `text[a:b]` BPE-d,
    /// pre-tokenized afresh at each cut strictly inside it. `a`, `b` and the
    /// cuts in range are `encode`-validated offsets, so the slicing below
    /// cannot panic. With a == b the bisect bounds cross (a cut at a gives
    /// 1 and 0): Python's `cuts[1:0]` is empty, Rust's `&cuts[1..0]` would
    /// panic, so crossed bounds mean no cuts.
    fn encode_run(&self, text: &str, a: usize, b: usize, cuts: &[usize]) -> Result<Vec<u32>, BpeError> {
        let mut out: Vec<u32> = Vec::new();
        let mut lo = a;
        let end = Self::cut_end(cuts, b);
        let start = Self::cut_start(cuts, a).min(end);
        for &c in &cuts[start..end] {
            out.extend(self.encode_plain(&text[lo..c])?);
            lo = c;
        }
        out.extend(self.encode_plain(&text[lo..b])?);
        Ok(out)
    }

    /// `bisect.bisect_right(cuts, a)` (`_encode_run`'s lower bound).
    fn cut_start(cuts: &[usize], a: usize) -> usize {
        cuts.partition_point(|&c| c <= a)
    }

    /// `bisect.bisect_left(cuts, b)` (`_encode_run`'s upper bound).
    fn cut_end(cuts: &[usize], b: usize) -> usize {
        cuts.partition_point(|&c| c < b)
    }

    /// `_encode_plain` (`tools/tokenizer.py:263-282`): split, then one token
    /// for a piece whose byte-mapped spelling is a vocabulary entry
    /// (`ignore_merges`), else merge it. A merged token missing from the
    /// vocabulary is the Python's `KeyError`, here [`BpeError::TokenOutsideVocab`].
    fn encode_plain(&self, piece: &str) -> Result<Vec<u32>, BpeError> {
        let mut out: Vec<u32> = Vec::new();
        let table = bytes_to_unicode();
        for part in self.split(piece)? {
            if self.sentencepiece {
                for tok in self.bpe_symbols(self.spm_symbols(part)) {
                    let Some(&id) = self.encoder.get(&tok) else {
                        return Err(BpeError::TokenOutsideVocab(tok));
                    };
                    out.push(id);
                }
                continue;
            }
            let mapped: String = part.as_bytes().iter().map(|&b| table[usize::from(b)]).collect();
            let mut got: Vec<u32> = Vec::new();
            if self.ignore_merges {
                if let Some(&whole) = self.encoder.get(&mapped) {
                    if !self.special_ids.contains_key(&mapped) {
                        got.push(whole);
                    }
                }
            }
            if got.is_empty() {
                for tok in self.bpe(&mapped) {
                    let Some(&id) = self.encoder.get(&tok) else {
                        // the Python's KeyError at _encode_plain:279.
                        return Err(BpeError::TokenOutsideVocab(tok));
                    };
                    got.push(id);
                }
            }
            out.extend(got);
        }
        Ok(out)
    }

    /// `_split` (`tools/tokenizer.py:253-270`). One pattern: `findall` — every
    /// non-overlapping match in order, exactly as the single-pattern case ran
    /// before the pattern list existed (the `QWEN35_PATTERN`,
    /// `MUSEGLIMMER_PATTERN` or `MISTRAL5_PATTERN` the ported pres hold
    /// tiles the text, so no gap or
    /// tail ever appears there and this is `findall` byte for byte). Several
    /// patterns: applied IN TURN, each one
    /// splitting only the pieces the previous left - per piece, the text a
    /// match does not cover before it (the GAP) and after its last match (the
    /// TAIL) stays a piece for the next regex, and an EMPTY match is skipped
    /// (`m.end() > m.start()`), so it never adds an empty piece. The method is
    /// public so the corpus tests can compare pieces.
    ///
    /// # Errors
    ///
    /// [`BpeError::RegexMatch`] when a match attempt of any pattern fails;
    /// the Python raises out of the iterator there, so no silent stop.
    pub fn split<'a>(&self, text: &'a str) -> Result<Vec<&'a str>, BpeError> {
        if self.patterns.len() == 1 {
            let mut pieces: Vec<&str> = Vec::new();
            let mut pos = 0usize;
            for m in self.patterns[0].find_iter(text) {
                // A failed match attempt raises in the Python.
                let m = m.map_err(|e| BpeError::RegexMatch(e.to_string()))?;
                if m.start() > pos {
                    pieces.push(&text[pos..m.start()]);
                }
                pieces.push(&text[m.start()..m.end()]);
                pos = m.end();
            }
            if pos < text.len() {
                pieces.push(&text[pos..]);
            }
            return Ok(pieces);
        }
        let mut pieces: Vec<&str> = vec![text];
        for rx in &self.patterns {
            let mut next: Vec<&str> = Vec::new();
            for p in &pieces {
                let mut pos = 0usize;
                for m in rx.find_iter(p) {
                    // A failed match attempt raises in the Python.
                    let m = m.map_err(|e| BpeError::RegexMatch(e.to_string()))?;
                    if m.start() > pos {
                        next.push(&p[pos..m.start()]);
                    }
                    if m.end() > m.start() {
                        next.push(&p[m.start()..m.end()]);
                    }
                    pos = m.end();
                }
                if pos < p.len() {
                    next.push(&p[pos..]);
                }
            }
            pieces = next;
        }
        Ok(pieces)
    }

    /// `_bpe`/`_bpe_heap` (`tools/tokenizer.py:180-242`): merge `word` (already
    /// byte-mapped) by lowest rank first, leftmost pair on ties. The Python's
    /// `len(word)` counts code points of the mapped word, and a mapped symbol
    /// at U+0080 or above is 2 bytes in UTF-8, so the heap threshold counts
    /// characters, not bytes.
    fn bpe(&self, word: &str) -> Vec<String> {
        self.bpe_symbols(word.chars().map(String::from).collect())
    }

    /// Merge a list of symbols by lowest rank first, leftmost pair on ties.
    /// The symbols are the characters of a byte-mapped word or, on the
    /// `SentencePiece` path, `spm_symbols`.
    fn bpe_symbols(&self, parts: Vec<String>) -> Vec<String> {
        if parts.len() > HEAP_MIN {
            self.bpe_heap(parts)
        } else {
            self.bpe_short(parts)
        }
    }

    /// `_bpe` (`tools/tokenizer.py:180-197`): rescan, lowest rank first, and
    /// on equal ranks the leftmost pair (strict `<`). The symbols are the
    /// characters of a byte-mapped word or, on the `SentencePiece` path,
    /// `spm_symbols`.
    fn bpe_short(&self, mut parts: Vec<String>) -> Vec<String> {
        while parts.len() > 1 {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..parts.len() - 1 {
                if let Some(&rank) = self.ranks.get(&(parts[i].clone(), parts[i + 1].clone())) {
                    if rank < best_rank(best) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, at)) = best else { break };
            let joined = parts[at].clone() + &parts[at + 1];
            parts[at] = joined;
            parts.remove(at + 1);
        }
        parts
    }

    /// `_bpe_heap` (`tools/tokenizer.py:199-242`): the same result in O(n log n):
    /// a linked list of symbols and a heap of ranked pairs keyed (rank,
    /// position); stale pairs are skipped. The symbols are the characters of
    /// a byte-mapped word or, on the `SentencePiece` path, `spm_symbols`.
    fn bpe_heap(&self, parts: Vec<String>) -> Vec<String> {
        let mut syms: Vec<String> = Vec::new();
        let mut names: HashMap<String, usize> = HashMap::new();
        let count = parts.len();
        let mut at: Vec<usize> = Vec::with_capacity(count);
        for part in parts {
            let id = intern(&mut syms, &mut names, part);
            at.push(id);
        }
        let mut next: Vec<usize> = (1..=count).collect();
        let mut prev: Vec<usize> = (0..count).map(|i| i.wrapping_sub(1)).collect();
        let mut dead: Vec<bool> = vec![false; count];
        let mut heap: BinaryHeap<Reverse<(u32, usize, usize, usize)>> = BinaryHeap::new();
        for i in 0..count.saturating_sub(1) {
            let (a, b) = (at[i], at[i + 1]);
            if let Some(rank) = pair_rank(&syms, &self.ranks, a, b) {
                heap.push(heap_key(rank, i, a, b));
            }
        }
        // Every left/right id below was interned, so its lookup in `syms`
        // hits; the lookups are only written with `get` to stay infallible.
        while let Some(Reverse((_, pos, left, right))) = heap.pop() {
            if pos >= count || dead[pos] || at[pos] != left {
                continue; // stale pair: the symbol at pos moved on
            }
            let mate = next[pos];
            if mate >= count || dead[mate] || at[mate] != right {
                continue; // stale pair: the right neighbour moved on
            }
            let left_sym = syms.get(left).cloned().unwrap_or_default();
            let right_sym = syms.get(right).cloned().unwrap_or_default();
            let joined_str = left_sym + &right_sym;
            let joined = intern(&mut syms, &mut names, joined_str);
            at[pos] = joined;
            dead[mate] = true;
            let tail = next[mate];
            next[pos] = tail;
            if tail < count {
                prev[tail] = pos;
                if let Some(new_rank) = pair_rank(&syms, &self.ranks, at[pos], at[tail]) {
                    heap.push(heap_key(new_rank, pos, at[pos], at[tail]));
                }
            }
            let back = prev[pos];
            if back < count && !dead[back] {
                if let Some(new_rank) = pair_rank(&syms, &self.ranks, at[back], at[pos]) {
                    heap.push(heap_key(new_rank, back, at[back], at[pos]));
                }
            }
        }
        (0..count)
            .filter(|&idx| !dead[idx])
            .map(|idx| syms.get(at[idx]).cloned().unwrap_or_default())
            .collect()
    }

    /// `_spm_symbols` (`tools/tokenizer.py`): each character of the piece
    /// (U+2581 read as a space) as its one-character entry, else its bytes'
    /// fallback tokens.
    fn spm_symbols(&self, piece: &str) -> Vec<String> {
        let table = bytes_to_unicode();
        let mut out: Vec<String> = Vec::new();
        for ch in piece.chars() {
            let ch = if ch == '\u{2581}' { ' ' } else { ch };
            let mut buf = [0u8; 4];
            let raw = ch.encode_utf8(&mut buf).as_bytes();
            let spelled: String = raw.iter().map(|&b| table[usize::from(b)]).collect();
            if self.chars.contains(&spelled) {
                out.push(spelled);
            } else {
                for &b in raw {
                    out.push(self.byte_tokens[usize::from(b)].clone());
                }
            }
        }
        out
    }

    /// `token_bytes` (`tools/tokenizer.py:343-363`): the raw bytes of one
    /// token, or the reason that id has none.
    ///
    /// # Errors
    ///
    /// [`BpeError::IdOutOfRange`] when `id` is not below the vocabulary size;
    /// [`BpeError::BadJson`] when THAT token holds a character outside the
    /// byte alphabet (the Python's lazy `KeyError` — only this id refuses).
    pub fn token_bytes(&self, id: u32) -> Result<Vec<u8>, BpeError> {
        match self.token_bytes_table.get(usize::try_from(id).unwrap_or(usize::MAX)) {
            Some(Ok(bytes)) => Ok(bytes.clone()),
            Some(Err(e)) => Err(e.clone()),
            None => Err(BpeError::IdOutOfRange(id)),
        }
    }

    /// `decode(ids, errors="replace")` (`tools/tokenizer.py:371-372`):
    /// invalid UTF-8 becomes U+FFFD.
    ///
    /// # Errors
    ///
    /// [`BpeError::IdOutOfRange`] when an id is not below the vocabulary
    /// size; [`BpeError::BadJson`] when an id's token holds a character
    /// outside the byte alphabet.
    pub fn decode(&self, ids: &[u32]) -> Result<String, BpeError> {
        let mut buf: Vec<u8> = Vec::new();
        for &id in ids {
            buf.extend(self.token_bytes(id)?);
        }
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }
}

/// id -> raw bytes or the reason that id has none: `token_bytes`
/// (`tools/tokenizer.py:343-363`) computed per id, with each id's own
/// failure kept for it. The Python is lazy and raises `KeyError` only when
/// the bytes of a token outside the byte alphabet are asked for, so
/// `from_parts` must not refuse the whole vocabulary for one such token.
fn build_token_bytes(tokens: &[Option<String>], special_ids: &HashMap<String, u32>) -> Vec<Result<Vec<u8>, BpeError>> {
    tokens
        .iter()
        .enumerate()
        .map(|(i, token)| match token.as_deref() {
            None => Err(BpeError::BadJson(format!("id {i} has no token"))),
            Some(token) => token_bytes_of(i, token, special_ids),
        })
        .collect()
}

/// The bytes of one id: every character of its spelling is a byte-alphabet
/// character, or the whole text is the literal of that very special token
/// (a special's text is the literal itself).
fn token_bytes_of(i: usize, token: &str, special_ids: &HashMap<String, u32>) -> Result<Vec<u8>, BpeError> {
    let id = u32::try_from(i).map_err(|_| BpeError::BadJson("vocabulary too large".to_string()))?;
    let mut raw: Vec<u8> = Vec::with_capacity(token.len());
    for c in token.chars() {
        if let Some(b) = unicode_to_byte(c) {
            raw.push(b);
        } else if special_ids.get(token) == Some(&id) {
            return Ok(token.as_bytes().to_vec());
        } else {
            return Err(BpeError::BadJson(format!(
                "token {i} contains a character outside the byte alphabet: {c:?}"
            )));
        }
    }
    Ok(raw)
}

/// The split-semantics tests of [`Bpe::split`]: synthetic pattern lists
/// pinning what Python's `_split` does with SEVERAL regexes (basalt @
/// 0db0a4faa tools/tokenizer.py:237-254) - each one splitting only the pieces
/// the previous left, gaps and tails kept, empty matches skipped. The real
/// `JOYAI_PATTERNS` list is pinned against the derived texts in
/// `tests/joyai_split.rs`, and against the pack corpus in
/// `tests/deepseek41_tokenizer.rs`.
///
/// Every expected piece list below came from running Python's own `_split`
/// on these pattern lists and texts (the generator command; the pieces were
/// never hand-written):
///
/// ```text
/// $BASALT/.venv/bin/python - "$BASALT" <<'PY'
/// import sys
/// sys.path.insert(0, sys.argv[1] + "/tools")
/// import regex, tokenizer
/// CASES = {
///     "in_turn":        ([r"\p{N}{1,3}", "[一-龥]+", "[A-Za-z]+"], "ab123cd漢"),
///     "empty_skip":     ([r"\p{N}{1,3}", "z*"], "ab"),
///     "empty_mixed":    ([r"\p{N}{1,3}", r"\p{L}*"], "a1b"),
///     "tail":           ([r"[A-Za-z]+", r"\p{P}+"], "ab12"),
///     "gaps":           ([r"[0-9]+", r"[A-Za-z]+"], "ab12cd"),
///     "empty_text":     ([r"\p{N}{1,3}", "[A-Za-z]+"], ""),
///     "no_regex2":      ([r"\p{N}{1,3}", "[一-龥]+", "[A-Za-z]+"], "ab123"),
///     "no_regex1":      ([r"\p{N}{1,3}", "[一-龥]+", "[A-Za-z]+"], "漢字"),
///     "single_pattern": ([r"\S+|\s+"], "ab cd"),
/// }
/// for name, (pats, text) in CASES.items():
///     tok = tokenizer.Tokenizer(["a"], [], pre="joyai-llm")
///     tok._res = [regex.compile(p) for p in pats]   # tools/tokenizer.py:123
///     print(name, tok._split(text))                 # tools/tokenizer.py:237-254
/// PY
/// ```
#[cfg(test)]
mod tests {
    use super::*;

    /// A `Bpe` holding nothing but the given patterns: [`Bpe::split`] reads
    /// no other field, and these tests pin the split, not a vocabulary.
    fn bpe_with_patterns(patterns: &[&str]) -> Bpe {
        let compiled = patterns
            .iter()
            .map(|p| match fancy_regex::Regex::new(p) {
                Ok(rx) => rx,
                Err(e) => panic!("pattern {p:?} does not compile: {e}"),
            })
            .collect();
        Bpe {
            encoder: HashMap::new(),
            token_bytes_table: Vec::new(),
            ranks: HashMap::new(),
            ignore_merges: false,
            sentencepiece: false,
            byte_tokens: Vec::new(),
            chars: HashSet::new(),
            special_ids: HashMap::new(),
            special_order: Vec::new(),
            always_re: None,
            all_re: None,
            patterns: compiled,
        }
    }

    /// The split's pieces as owned strings (the error arm panics: no case
    /// below fails a match attempt).
    fn pieces(bpe: &Bpe, text: &str) -> Vec<String> {
        match bpe.split(text) {
            Ok(ps) => ps.into_iter().map(String::from).collect(),
            Err(e) => panic!("split of {text:?} failed: {e}"),
        }
    }

    /// The synthetic three-pattern list the mechanism cases share: it mirrors
    /// `JOYAI_PATTERNS`' shape - digit runs, CJK runs, letters - so each case
    /// below exercises one behaviour of the IN-TURN loop.
    const SYNTH: [&str; 3] = [r"\p{N}{1,3}", "[一-龥]+", "[A-Za-z]+"];

    #[test]
    fn pre_tokenizers_table_lists_the_ported_pres_once_each() {
        let names: Vec<&str> = PRE_TOKENIZERS.iter().map(|entry| entry.name).collect();
        assert_eq!(
            names,
            [
                "qwen4",
                "qwen35",
                "joyai-llm",
                "hy_v4",
                "museglimmer",
                "inkling2",
                "mistral5",
                "tekken",
                "glm4",
                "glm5",
                "gemma4",
            ]
        );
        let ignoring: Vec<&str> = PRE_TOKENIZERS
            .iter()
            .filter(|entry| entry.ignore_merges)
            .map(|entry| entry.name)
            .collect();
        assert_eq!(
            ignoring,
            ["qwen4", "museglimmer", "inkling2", "mistral5", "tekken", "glm4", "glm5"]
        );
        let spm: Vec<&str> = PRE_TOKENIZERS
            .iter()
            .filter(|e| e.sentencepiece)
            .map(|e| e.name)
            .collect();
        assert_eq!(spm, ["gemma4"]);
        let mut seen: Vec<&str> = Vec::new();
        for entry in PRE_TOKENIZERS {
            assert!(
                !seen.contains(&entry.name),
                "duplicate pre-tokenizer name: {:?}",
                entry.name
            );
            seen.push(entry.name);
        }
    }

    #[test]
    fn split_applies_each_pattern_only_to_the_pieces_the_previous_left() {
        // "ab123cd漢": regex 1 pulls "123" out and leaves the gaps "ab" and
        // "cd漢"; regex 2 pulls "漢" out of the piece "cd漢" it was left;
        // regex 3 keeps "ab" and "cd" whole. Python: ['ab', '123', 'cd', '漢'].
        let bpe = bpe_with_patterns(&SYNTH);
        assert_eq!(pieces(&bpe, "ab123cd漢"), ["ab", "123", "cd", "漢"]);
    }

    #[test]
    fn split_keeps_a_text_the_first_pattern_does_not_match() {
        // "漢字" has no digit, so \p{N}{1,3} matches nothing and regex 2 gets
        // the whole text as its one piece (and matches it); regex 3 leaves it
        // as the tail. Python: ['漢字'].
        let bpe = bpe_with_patterns(&SYNTH);
        assert_eq!(pieces(&bpe, "漢字"), ["漢字"]);
    }

    #[test]
    fn split_keeps_a_text_the_second_pattern_does_not_match() {
        // "ab123" has no CJK, so regex 2 leaves both pieces of regex 1 alone
        // and regex 3 matches only "ab", leaving "123" as the tail.
        // Python: ['ab', '123'].
        let bpe = bpe_with_patterns(&SYNTH);
        assert_eq!(pieces(&bpe, "ab123"), ["ab", "123"]);
    }

    #[test]
    fn split_keeps_the_gaps_and_the_tail_of_every_pass() {
        // "ab12cd" under [0-9]+ then [A-Za-z]+: the gap "ab" before "12" and
        // the tail "cd" after it stay pieces of regex 2, which matches only
        // "ab" and "cd". Python: ['ab', '12', 'cd']. The same with the tail
        // alone: "ab12" under [A-Za-z]+ then \p{P}+ - regex 1 leaves the
        // digit tail "12" and regex 2 does not match it. Python: ['ab', '12'].
        let bpe = bpe_with_patterns(&[r"[0-9]+", r"[A-Za-z]+"]);
        assert_eq!(pieces(&bpe, "ab12cd"), ["ab", "12", "cd"]);
        let bpe = bpe_with_patterns(&[r"[A-Za-z]+", r"\p{P}+"]);
        assert_eq!(pieces(&bpe, "ab12"), ["ab", "12"]);
    }

    #[test]
    fn split_skips_empty_matches() {
        // "z*" matches empty at every position; Python skips those matches
        // (`m.end() > m.start()`), so the gaps between them are the pieces.
        // Python: ['a', 'b'] - keeping the empties would answer ['', 'a',
        // '', 'b', ''].
        let bpe = bpe_with_patterns(&[r"\p{N}{1,3}", "z*"]);
        assert_eq!(pieces(&bpe, "ab"), ["a", "b"]);
        // The same with a pattern that also matches: \p{L}* on "a1b" matches
        // "a" and "b" and empty between and around them; the empties drop and
        // the digit stays a one-character gap. Python: ['a', '1', 'b'].
        let bpe = bpe_with_patterns(&[r"\p{N}{1,3}", r"\p{L}*"]);
        assert_eq!(pieces(&bpe, "a1b"), ["a", "1", "b"]);
    }

    #[test]
    fn split_of_empty_text_is_no_pieces() {
        // pieces = [text] = [""], and no regex matches nor tails an empty
        // piece, so the list empties. Python: [].
        let bpe = bpe_with_patterns(&SYNTH);
        assert_eq!(pieces(&bpe, ""), Vec::<String>::new());
    }

    #[test]
    fn split_of_a_one_pattern_list_is_the_findall_path() {
        // A single pattern keeps today's path: \S+|\s+ tiles "ab cd", so
        // findall, gaps and tail, answer ['ab', ' ', 'cd'] either way.
        let bpe = bpe_with_patterns(&[r"\S+|\s+"]);
        assert_eq!(pieces(&bpe, "ab cd"), ["ab", " ", "cd"]);
    }
}
