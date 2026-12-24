//! Adapter for engines run as child processes that serve an `OpenAI`-compatible HTTP API.

pub mod backend;
pub mod caps;
pub mod metrics;
pub mod probe;
pub mod profile;
pub mod save;
pub mod stream;
