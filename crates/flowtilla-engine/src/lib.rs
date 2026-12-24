//! The `Backend` trait, backend capabilities, the process launch/health/readiness
//! adapters and the outcome/error types the router consumes (`docs/plan.md` §3).

// The workspace denies `unsafe_code` too; the engine's one audited exception
// is `basalt/suspend_cuda.rs` (the CUDA checkpoint FFI, CC1 sleep slice A),
// whose scoped allow its `[[unsafe]]` entry in tools/lint-allows.toml names.
#![deny(unsafe_code)]

pub mod backend;
pub mod basalt;
pub mod bounds;
pub mod capabilities;
pub mod dialect_spec;
pub mod fake;
pub mod fake_api;
pub mod family;
pub mod generate;
pub mod logprob_json;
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
