//! Byte tokenizer, a port of `serve/util/text.py:10-40` of the Python
//! reference (`class ByteTokenizer`): ids 0..=255 are single UTF-8 bytes,
//! ids >= 256 are the specials, `256 + i` is `SPECIALS[i]`.
//!
//! The `plain` spans and `cuts` of [`ByteTokenizer::encode`] are UTF-8 *byte*
//! offsets, not the code-point indices the Python indexes `text` with: byte
//! offsets are the convention [`crate::bpe::Bpe::encode`] uses, so every
//! tokenizer in this crate shares one offset convention. A special at byte
//! offset `i` is skipped when `a <= i < b` for some `plain` span `(a, b)` —
//! the same test as the Python's code-point check once the offsets are
//! converted. One id per byte means a cut changes nothing (`text.py:22`), so
//! `cuts` are validated and ignored.

/// The specials, in id order: id `256 + i` is `SPECIALS[i]` (`text.py:12-13`).
pub const SPECIALS: [&str; 7] = [
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|vision_start|>",
    "<|image_pad|>",
    "<|vision_end|>",
    "<|video_pad|>",
];

/// Why [`ByteTokenizer::encode`] or [`ByteTokenizer::decode`] refuses its
/// input. One variant per refusal the Python raises on those paths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ByteTokError {
    /// A `plain` endpoint or a cut of [`ByteTokenizer::encode`] lies past the
    /// end of the text or inside a character; the Python slices by code point
    /// and cannot be misused this way, so the port refuses instead.
    BadOffset(usize),
    /// A [`ByteTokenizer::decode`] id at or above `256 + SPECIALS.len()`: the
    /// Python's `IndexError` (`text.py:39`).
    IdOutOfRange(u32),
}

impl std::fmt::Display for ByteTokError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadOffset(x) => {
                write!(f, "offset {x} is past the end of the text or not on a char boundary")
            }
            Self::IdOutOfRange(id) => write!(f, "id {id} is outside the special range"),
        }
    }
}

impl std::error::Error for ByteTokError {}

/// A tokenizer without the pack: one id per UTF-8 byte, specials as ids >= 256.
#[derive(Debug, Default, Clone, Copy)]
pub struct ByteTokenizer;

impl ByteTokenizer {
    /// Python's `ALWAYS` (`text.py:15`): the specials matched even without
    /// `parse_special`. Empty in the Python, so empty here.
    const ALWAYS: [&str; 0] = [];

    #[must_use]
    pub fn new() -> Self {
        ByteTokenizer
    }

    /// `ByteTokenizer.encode` (`text.py:21-34`): a special becomes a single
    /// id `256 + k` only when `parse_special` is set and its start is not
    /// inside a `plain` span; every other character contributes its UTF-8
    /// bytes, one id each. `plain` spans are half-open `(start, end)` UTF-8
    /// byte offsets on char boundaries; `cuts` are byte offsets too, accepted
    /// and ignored (`text.py:22`: with one id per byte a cut changes nothing).
    ///
    /// # Errors
    ///
    /// [`ByteTokError::BadOffset`] when a `plain` endpoint or a cut lies past
    /// the end of `text` or inside a character.
    pub fn encode(
        &self,
        text: &str,
        parse_special: bool,
        plain: &[(usize, usize)],
        cuts: &[usize],
    ) -> Result<Vec<u32>, ByteTokError> {
        // Refuse bad offsets up front, before any walking.
        for &(a, b) in plain {
            if !Self::offset_ok(text, a) {
                return Err(ByteTokError::BadOffset(a));
            }
            if !Self::offset_ok(text, b) {
                return Err(ByteTokError::BadOffset(b));
            }
        }
        for &c in cuts {
            if !Self::offset_ok(text, c) {
                return Err(ByteTokError::BadOffset(c));
            }
        }
        let mut out: Vec<u32> = Vec::new();
        let mut i = 0usize;
        while i < text.len() {
            let mut matched = false;
            if parse_special {
                for (k, s) in SPECIALS.iter().enumerate() {
                    if !text[i..].starts_with(s) {
                        continue;
                    }
                    if plain.iter().any(|&(a, b)| a <= i && i < b) {
                        continue; // inside a plain span: ordinary bytes
                    }
                    let Ok(id) = u32::try_from(k) else {
                        continue; // unreachable: SPECIALS holds 7 entries
                    };
                    out.push(256 + id);
                    i += s.len();
                    matched = true;
                    break;
                }
            }
            if !matched {
                // i is always a char boundary here (0, or the end of a
                // matched special or character), so Some is guaranteed.
                let Some(ch) = text[i..].chars().next() else {
                    break;
                };
                let mut buf = [0u8; 4];
                out.extend(ch.encode_utf8(&mut buf).bytes().map(u32::from));
                i += ch.len_utf8();
            }
        }
        Ok(out)
    }

    /// `ByteTokenizer.decode` (`text.py:36-40`): specials expand to their
    /// bytes, then the byte stream is UTF-8-decoded with invalid sequences
    /// replaced the way Python's `errors="replace"` does.
    ///
    /// # Errors
    ///
    /// [`ByteTokError::IdOutOfRange`] when an id is at or above
    /// `256 + SPECIALS.len()`, the Python's `IndexError`.
    pub fn decode(&self, ids: &[u32]) -> Result<String, ByteTokError> {
        let mut raw: Vec<u8> = Vec::new();
        for &t in ids {
            if t >= 256 {
                let s = SPECIALS
                    .get(usize::try_from(t - 256).unwrap_or(usize::MAX))
                    .ok_or(ByteTokError::IdOutOfRange(t))?;
                raw.extend_from_slice(s.as_bytes());
            } else {
                raw.push(u8::try_from(t).map_err(|_| ByteTokError::IdOutOfRange(t))?);
            }
        }
        Ok(String::from_utf8_lossy(&raw).into_owned())
    }

    /// `control_tokens` (`text.py:17-19`): the specials not in `ALWAYS` —
    /// with `ALWAYS` empty in the Python, all of [`SPECIALS`]. This is what
    /// `control_literals` (`text.py:43-49`) reads off a tokenizer.
    #[must_use]
    pub fn control_tokens(&self) -> Vec<&'static str> {
        SPECIALS.iter().copied().filter(|s| !Self::ALWAYS.contains(s)).collect()
    }

    /// A usable byte offset into `text`: not past the end, and on a char
    /// boundary.
    fn offset_ok(text: &str, x: usize) -> bool {
        x <= text.len() && text.is_char_boundary(x)
    }
}
