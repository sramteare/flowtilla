//! Chat templates, tokenizers and dialect output parsers shared by several
//! engine adapters, and the encodings they depend on. Phase 2 (`docs/plan.md` §3).

#![forbid(unsafe_code)]

pub mod bpe;
pub mod byte_tok;
pub mod jinja;
pub mod literals;
pub mod parse;
pub mod pyfmt;
pub mod qwen4_dialect;
pub mod qwen4_encoding;
pub mod qwen_dialect;
