//! The incremental detokenizer: the `Detokenizer` of `BASALT/serve/util/text.py`
//! (T52-84, `__init__` T57-59, `pending` T62-65, `push` T68-84) and
//! `ByteTokenizer.decode` (T36-40), with the BPE's `token_bytes`
//! (`BASALT/tools/tokenizer.py:343`) on the incremental side.
//!
//! Two paths, both ported, chosen once at construction like Python's
//! `hasattr(tok, "token_bytes")` (T59):
//!
//! - **incremental** (a tokenizer with `token_bytes`, the BPE): each token's
//!   bytes go through [`Utf8Inc`], a byte-exact port of `CPython`'s incremental
//!   UTF-8 decoder with `errors="replace"`, which holds a split multi-byte
//!   character across calls (T75-76);
//! - **re-decode** (a tokenizer without it, `ByteTokenizer`): all ids are
//!   decoded again per push; a text ending in U+FFFD returns `""` (the split
//!   character is held), otherwise the new chars since `sent` (T77-84, where
//!   `sent` counts CHARS, Python `len`).
//!
//! A mark (`marks`, `{id: text}`) is a control token written as a mark of its
//! own; a mark first flushes a split character: the held bytes become U+FFFD
//! through `inc.decode(b"", final=True)` + `mark` on the inc path (T70-71),
//! and the held text + `mark` with `ids`/`sent` reset on the re-decode path
//! (T72-74).

use std::collections::HashMap;

use flowtilla_models::bpe::Bpe;
use flowtilla_models::byte_tok::{ByteTokenizer, SPECIALS};

/// U+FFFD, the replacement character Python's `errors="replace"` emits.
const REPLACEMENT: char = '\u{FFFD}';

/// U+FFFD in UTF-8, what a failed id contributes to a [`ShapeTok::decode`]
/// text where the Python raises.
const REPLACEMENT_BYTES: [u8; 3] = [0xEF, 0xBF, 0xBD];

/// The tokenizer seam the [`Detokenizer`] reads through.
///
/// [`ShapeTok::token_bytes`] returning `None` *is* the `hasattr` test of
/// Python's `Detokenizer.__init__` (T59): `None` means this tokenizer has no
/// `token_bytes` at all, so the detokenizer takes the re-decode path (an
/// implementation must answer the same way for every id, as an attribute
/// either exists or does not).
///
/// [`ShapeTok::decode`] is Python's `decode(ids, errors="replace")`. The
/// models API reports an id out of range as an error where the Python raises
/// (`IndexError`/`KeyError`); this port never raises, so such an id becomes
/// U+FFFD text instead - the corpus cannot cover that case, because recording
/// it from Python would crash the recording.
pub trait ShapeTok {
    /// `token_bytes` (`tools/tokenizer.py:343`): the raw bytes of one token,
    /// or `None` when this tokenizer has no `token_bytes` at all.
    fn token_bytes(&self, id: u32) -> Option<Vec<u8>>;

    /// `decode(ids, errors="replace")`: invalid UTF-8 becomes U+FFFD; an id
    /// the tokenizer cannot resolve (out of range, where the Python raises)
    /// contributes U+FFFD text.
    fn decode(&self, ids: &[u32]) -> String;
}

impl ShapeTok for Bpe {
    fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        // A BPE always HAS token_bytes, so the answer is always Some; an id
        // whose bytes the models API refuses (out of range, or a token
        // outside the byte alphabet) contributes U+FFFD text - the Python
        // raises there, so this case is documented, not corporised.
        Some(self.token_bytes(id).unwrap_or_else(|_| REPLACEMENT_BYTES.to_vec()))
    }

    fn decode(&self, ids: &[u32]) -> String {
        // `decode(ids, errors="replace")` (tools/tokenizer.py:371-372): the
        // token bytes concatenated, then U+FFFD per maximal invalid subpart.
        let mut raw: Vec<u8> = Vec::new();
        for &id in ids {
            match self.token_bytes(id) {
                Ok(bytes) => raw.extend_from_slice(&bytes),
                Err(_) => raw.extend_from_slice(&REPLACEMENT_BYTES),
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}

impl ShapeTok for ByteTokenizer {
    fn token_bytes(&self, _id: u32) -> Option<Vec<u8>> {
        // The Python's ByteTokenizer has no `token_bytes` attribute
        // (text.py:10-40): the Detokenizer takes the re-decode path.
        None
    }

    fn decode(&self, ids: &[u32]) -> String {
        // `ByteTokenizer.decode` (text.py T36-40): id < 256 is one raw byte,
        // id >= 256 expands to `SPECIALS[id - 256]`, then the bytes decode
        // with errors="replace". An id at or above 256 + SPECIALS.len() is
        // the Python's IndexError (text.py:39) - here it contributes U+FFFD.
        let mut raw: Vec<u8> = Vec::new();
        for &t in ids {
            if let Ok(b) = u8::try_from(t) {
                raw.push(b);
            } else if let Some(s) = SPECIALS.get(usize::try_from(t - 256).unwrap_or(usize::MAX)) {
                raw.extend_from_slice(s.as_bytes());
            } else {
                raw.extend_from_slice(&REPLACEMENT_BYTES);
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}

/// The allowed second-byte range of a multi-byte lead byte, `None` for every
/// byte that cannot start a sequence. `CPython`'s ranges exclude the overlong
/// leads (C0/C1) and anything past U+10FFFF (F0 takes 90..=BF, F4 takes
/// 80..=8F, F5..FF start nothing). ED takes the loose 80..=BF here: the
/// surrogates are refused only when their sequence COMPLETES
/// ([`is_surrogate_prefix`]), which is what lets `CPython` hold `ED A0` as a
/// tail instead of replacing it on the spot.
fn second_range(first: u8) -> Option<(u8, u8)> {
    match first {
        0xC2..=0xDF | 0xE1..=0xEF | 0xF1..=0xF3 => Some((0x80, 0xBF)),
        0xE0 => Some((0xA0, 0xBF)),
        0xF0 => Some((0x90, 0xBF)),
        0xF4 => Some((0x80, 0x8F)),
        _ => None,
    }
}

/// The held-or-completed sequence is `CPython`'s loose surrogate prefix
/// `ED A0..BF [80..BF]`: valid per [`second_range`], rejected at completion
/// or at the next failure, where the maximal subpart shrinks to the ED lead
/// (and every byte after it, none of which is a lead byte, is its own
/// subpart - so `ED A0 80` is three U+FFFDs, a flushed `ED A0` is two).
fn is_surrogate_prefix(buf: &[u8]) -> bool {
    buf.first() == Some(&0xED) && buf.get(1).is_some_and(|b| (0xA0..=0xBF).contains(b))
}

/// The total length of the sequence a valid lead byte starts.
fn seq_len(first: u8) -> usize {
    match first {
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => 1,
    }
}

/// `CPython`'s incremental UTF-8 decoder with `errors="replace"`
/// (`codecs.getincrementaldecoder("utf-8")(errors="replace")`, the `self.inc`
/// of `Detokenizer.__init__`, T59), byte-exact.
///
/// A valid but incomplete tail is held across calls (`CPython`'s
/// `getstate()[0]`, what [`Utf8Inc::pending`] reports); `final_` turns a held
/// tail into U+FFFDs. Each *maximal invalid subpart* becomes exactly one
/// U+FFFD, `CPython`'s rule - the same one Rust's [`String::from_utf8_lossy`]
/// applies to a whole buffer: an invalid start byte (0x80..=0xC1, 0xF5..=0xFF)
/// is a subpart alone, and a valid prefix cut by an out-of-range continuation
/// is one subpart (so `E0 80` is two U+FFFDs - `E0`, then the stray `80` -
/// while `E1 80` `41` is one, the `E1 80`). The one place `CPython` differs
/// from the lossy decode of what the buffer alone shows: the surrogate lead
/// keeps its loose continuation (`ED A0..BF` is HELD, not replaced), and the
/// surrogate is refused at completion with the subpart shrunk to the lead -
/// [`is_surrogate_prefix`].
#[derive(Debug, Default, Clone)]
pub struct Utf8Inc {
    /// The held bytes: a valid-but-incomplete sequence (1..=3 bytes) or the
    /// loose surrogate prefix, never anything else - invalid bytes are
    /// replaced on the spot.
    buf: Vec<u8>,
}

impl Utf8Inc {
    #[must_use]
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// `decode(bytes, final_)`: the text this call produces. A trailing valid
    /// but incomplete sequence is held (returned nothing, pending until the
    /// next call); with `final_` it is instead flushed as U+FFFDs - one, or
    /// two for a held surrogate prefix - and empties.
    pub fn decode(&mut self, bytes: &[u8], final_: bool) -> String {
        let mut out = String::new();
        let mut i = 0_usize;
        while i < bytes.len() {
            if self.buf.is_empty() {
                if bytes[i] < 0x80 {
                    out.push(char::from(bytes[i]));
                    i += 1;
                    continue;
                }
                if second_range(bytes[i]).is_none() {
                    out.push(REPLACEMENT);
                    i += 1;
                    continue;
                }
                self.buf.push(bytes[i]);
                i += 1;
            }
            let want = seq_len(self.buf[0]);
            while self.buf.len() < want && i < bytes.len() {
                let b = bytes[i];
                let ok = if self.buf.len() == 1 {
                    second_range(self.buf[0]).is_some_and(|(lo, hi)| lo <= b && b <= hi)
                } else {
                    (0x80..=0xBF).contains(&b)
                };
                if !ok {
                    break;
                }
                self.buf.push(b);
                i += 1;
            }
            if self.buf.len() == want {
                if is_surrogate_prefix(&self.buf) {
                    self.fail_subpart(&mut out);
                } else if let Ok(text) = std::str::from_utf8(&self.buf) {
                    out.push_str(text);
                    self.buf.clear();
                } else {
                    out.push(REPLACEMENT);
                    self.buf.clear();
                }
            } else if i < bytes.len() {
                // A byte that cannot continue the held prefix: the failed
                // sequence is the maximal subpart and this byte is
                // re-processed fresh (the loop does not consume it here).
                self.fail_subpart(&mut out);
            }
        }
        if final_ && !self.buf.is_empty() {
            self.fail_subpart(&mut out);
        }
        out
    }

    /// The sequence so far failed: one U+FFFD for its maximal subpart, then
    /// empty. The shrunk case is [`is_surrogate_prefix`]: the ED lead errors
    /// alone and every byte held after it - none of which starts a sequence -
    /// is its own U+FFFD, so a completed surrogate is three and a flushed or
    /// cut `ED A0..` is two; every other failed prefix is one.
    fn fail_subpart(&mut self, out: &mut String) {
        let n = if is_surrogate_prefix(&self.buf) {
            self.buf.len()
        } else {
            1
        };
        for _ in 0..n {
            out.push(REPLACEMENT);
        }
        self.buf.clear();
    }

    /// `getstate()[0] != b""`: a character is split across the calls so far,
    /// its first bytes held.
    #[must_use]
    pub fn pending(&self) -> bool {
        !self.buf.is_empty()
    }
}

/// Constant-time incremental detokenizing (`Detokenizer`, T52-84): token
/// bytes through [`Utf8Inc`] when the tokenizer has them, re-decode of all
/// ids when it does not. See the module doc of `shaping::detok` for both
/// paths and the mark flush.
#[derive(Debug)]
pub struct Detokenizer<'a, T: ShapeTok> {
    tok: &'a T,
    ids: Vec<u32>,
    /// CHARS already handed out on the re-decode path (Python `len`, T83).
    sent: usize,
    marks: HashMap<u32, String>,
    /// `Some` on the inc path, chosen once like Python's `hasattr` (T59).
    inc: Option<Utf8Inc>,
}

impl<'a, T: ShapeTok> Detokenizer<'a, T> {
    /// `Detokenizer(tok, marks)` (T57-59). The path is fixed here, probed
    /// through [`ShapeTok::token_bytes`] (id 0): the trait's contract is that
    /// the answer is a property of the tokenizer, not of the id.
    #[must_use]
    pub fn new(tok: &'a T, marks: HashMap<u32, String>) -> Self {
        let inc = tok.token_bytes(0).map(|_| Utf8Inc::new());
        Self {
            tok,
            ids: Vec::new(),
            sent: 0,
            marks,
            inc,
        }
    }

    /// `pending` (T62-65): on the inc path the held split character in the
    /// incremental decoder; on the re-decode path a text that ends in U+FFFD.
    #[must_use]
    pub fn pending(&self) -> bool {
        match &self.inc {
            Some(inc) => inc.pending(),
            None => self.tok.decode(&self.ids).ends_with(REPLACEMENT),
        }
    }

    /// `push` (T68-84): a mark first flushes a split character (T69-74);
    /// otherwise the inc path feeds `token_bytes` through the incremental
    /// decoder (T75-76), and the re-decode path decodes all ids again and
    /// returns the new chars unless the text ends in U+FFFD (T77-84).
    pub fn push(&mut self, id: u32) -> String {
        if let Some(mark) = self.marks.get(&id).cloned() {
            // a split character before it is cut there (T69)
            if let Some(inc) = &mut self.inc {
                return inc.decode(b"", true) + &mark;
            }
            let held = chars_from(&self.tok.decode(&self.ids), self.sent);
            self.ids.clear();
            self.sent = 0;
            return held + &mark;
        }
        if let Some(inc) = &mut self.inc {
            let bytes = self.tok.token_bytes(id).unwrap_or_default();
            return inc.decode(&bytes, false);
        }
        self.ids.push(id);
        let text = self.tok.decode(&self.ids);
        if text.ends_with(REPLACEMENT) {
            return String::new();
        }
        let delta = chars_from(&text, self.sent);
        self.sent = text.chars().count();
        delta
    }
}

/// `text[sent:]` by CHARS, Python's `str` indexing (T72, T83).
fn chars_from(text: &str, from_chars: usize) -> String {
    text.chars().skip(from_chars).collect()
}
