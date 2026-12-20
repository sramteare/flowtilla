//! Chat templates, tokenizers and dialect output parsers shared by several
//! engine adapters, and the encodings they depend on. Phase 2 (`docs/plan.md` §3).

#![forbid(unsafe_code)]

pub mod bpe;
pub mod byte_tok;
pub mod deepseek41_completion;
pub mod deepseek41_dialect;
pub mod deepseek41_encoding;
pub mod deepseek41_images;
pub mod deepseek41_tools;
pub mod dialect_base;
pub mod dialect_shared;
pub mod effort;
pub mod gemma4_dialect;
pub mod jinja;
pub mod literals;
pub mod museglimmer_dialect;
pub mod parse;
pub mod pyfmt;
pub mod qwen4_dialect;
pub mod qwen4_encoding;
pub mod qwen_dialect;
pub mod vision;
