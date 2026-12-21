//! API types and translation: mapping engine request/response types and the
//! router's outcomes to HTTP. No router state (`docs/plan.md` §3).

#![forbid(unsafe_code)]

pub mod affinity;
pub mod anthropic;
pub mod documents;
pub mod errors;
pub mod openai;
pub mod responses;
