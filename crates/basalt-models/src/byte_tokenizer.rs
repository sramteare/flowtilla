//! Byte tokenizer, a port of `serve/util/text.py:10-40` of the Python reference.
//!
//! ids 0..=255 are single UTF-8 bytes; ids >= 256 are the specials, `256 + index` into
//! [`SPECIALS`]. `encode` walks the text by Unicode code point (Python indexes `text` and the
//! `plain` spans by character, not by byte) and `decode` rebuilds the byte stream, replacing
//! invalid UTF-8 the way `bytes.decode("utf-8", "replace")` does.

/// The specials, in id order: id `256 + i` is `SPECIALS[i]`.
pub const SPECIALS: [&str; 7] = [
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|vision_start|>",
    "<|image_pad|>",
    "<|vision_end|>",
    "<|video_pad|>",
];

/// A tokenizer without the pack: one id per UTF-8 byte, specials as ids >= 256.
#[derive(Debug, Default, Clone, Copy)]
pub struct ByteTokenizer;

impl ByteTokenizer {
    pub fn new() -> Self {
        ByteTokenizer
    }

    /// Encode `text`. A special is matched only when `parse_special` is true and the code point
    /// index is not inside one of the `plain` spans (spans are half-open, in code points).
    pub fn encode(&self, text: &str, parse_special: bool, plain: &[(usize, usize)]) -> Vec<u32> {
        let chars: Vec<char> = text.chars().collect();
        let mut out: Vec<u32> = Vec::new();
        let mut i = 0usize;
        while i < chars.len() {
            let mut matched = false;
            if parse_special {
                for (k, s) in SPECIALS.iter().enumerate() {
                    let sp: Vec<char> = s.chars().collect();
                    if i + sp.len() > chars.len() {
                        continue;
                    }
                    if chars[i..i + sp.len()] != sp[..] {
                        continue;
                    }
                    if plain.iter().any(|&(a, b)| a <= i && i < b) {
                        continue;
                    }
                    out.push(256 + k as u32);
                    i += sp.len();
                    matched = true;
                    break;
                }
            }
            if !matched {
                let mut buf = [0u8; 4];
                out.extend(chars[i].encode_utf8(&mut buf).bytes().map(u32::from));
                i += 1;
            }
        }
        out
    }

    /// Decode ids back to bytes, then to a String with invalid UTF-8 replaced by U+FFFD
    /// (Python's `errors="replace"`).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut raw: Vec<u8> = Vec::new();
        for &t in ids {
            if t >= 256 {
                let s = SPECIALS
                    .get((t - 256) as usize)
                    .unwrap_or_else(|| panic!("decode: special id {} out of range", t));
                raw.extend_from_slice(s.as_bytes());
            } else {
                raw.push(t as u8);
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}