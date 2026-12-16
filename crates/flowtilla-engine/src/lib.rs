//! The `Backend` trait, backend capabilities, the process launch/health/readiness
//! adapters and the outcome/error types the router consumes (`docs/plan.md` §3).

#![forbid(unsafe_code)]

pub mod backend;
pub mod basalt;
pub mod bounds;
pub mod capabilities;
pub mod fake;
pub mod fake_api;
pub mod generate;
pub mod media;
pub mod mock;
pub mod openai_child;
pub mod outcome;
pub mod process;
pub mod shaping;

/// Python's `str.isdigit`/`int()` semantics; the API's request parsers share it.
/// `flowtilla-api` depends on this crate, and `deps-allowed` keeps it off
/// `flowtilla-config` directly, so the helper is re-exported here.
pub use flowtilla_config::pydigits;
