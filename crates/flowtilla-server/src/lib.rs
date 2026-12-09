//! Wiring: HTTP routes, security, telemetry, the web UI and shutdown, plus the
//! `flowtilla` binary (`docs/plan.md` §3).

#![forbid(unsafe_code)]

pub mod routes;
mod security;
pub mod startup;
pub mod testing;
