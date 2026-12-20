//! Chat templates, tokenizers and dialect output parsers shared by several
//! engine adapters, and the encodings they depend on. Phase 2 (`docs/plan.md` §3).

#![forbid(unsafe_code)]

pub mod bpe;
pub mod byte_tok;
pub mod dialect_base;
pub mod dialect_shared;
pub mod effort;
pub mod gemma4_dialect;
pub mod jinja;
pub mod literals;
pub mod museglimmer_dialect;
pub mod parse;
pub mod pyfmt;
pub mod vision;
