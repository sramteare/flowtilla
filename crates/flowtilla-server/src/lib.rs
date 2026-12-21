//! Wiring: HTTP routes, security, telemetry, the web UI and shutdown, plus the
//! `flowtilla` binary (`docs/plan.md` §3).

#![forbid(unsafe_code)]

pub mod basalt_kit;
pub mod cards_sampler;
pub mod conn;
pub mod facts;
pub mod media;
pub mod model_text;
pub mod recorder;
pub mod routes;
mod security;
pub mod startup;
pub mod telemetry;
pub mod testing;
