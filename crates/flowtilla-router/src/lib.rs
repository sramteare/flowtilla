//! The router's single-owner state: placements, card choice, holds, the RAM
//! guard, scheduling, parking and the start-up registry. No HTTP and no engine
//! specifics; engines are reached only through the `Backend` trait
//! (`docs/plan.md` §3).
//!
//! The crate's one public surface is [`api`] (closing task C1, `docs/plan.md`
//! §6 C1, §7.13): every other module below is an implementation detail,
//! `pub(crate)` unless the `internals` cargo feature is on.
//!
//! **`internals` is for the router's own integration tests only.** They reach
//! the modules through the crate's own dev-dependency on itself
//! (`crates/flowtilla-router/Cargo.toml`); no other crate may turn the
//! feature on or reach through it, and the cross-crate gate
//! (`crates/flowtilla-workspace-checks/tests/router_api.rs`) fails on any
//! `flowtilla_router::<path>` in another crate that is not
//! `flowtilla_router::api`. The gate is what makes a reach-in a failure of
//! the checks: cargo unifies features across a workspace test build, so a
//! reach-in from another crate would still compile there with `internals` on.

#![forbid(unsafe_code)]

pub mod api;

// Every module but `api` is `pub` only under `internals` (the router's own
// tests only, above) and `pub(crate)` otherwise. The pair is written out per
// module - no macro - so `cargo modules` (the layer and cycle gates,
// `tests/layers.rs` and `tests/cycles.rs` in flowtilla-workspace-checks)
// keeps seeing the whole module tree in both configurations.
#[cfg(feature = "internals")]
pub mod actor;
#[cfg(not(feature = "internals"))]
pub(crate) mod actor;
#[cfg(feature = "internals")]
pub mod bounds;
#[cfg(not(feature = "internals"))]
pub(crate) mod bounds;
#[cfg(feature = "internals")]
pub mod choice;
#[cfg(not(feature = "internals"))]
pub(crate) mod choice;
#[cfg(feature = "internals")]
pub mod core;
#[cfg(not(feature = "internals"))]
pub(crate) mod core;
#[cfg(feature = "internals")]
pub mod driver;
#[cfg(not(feature = "internals"))]
pub(crate) mod driver;
#[cfg(feature = "internals")]
pub mod holds;
#[cfg(not(feature = "internals"))]
pub(crate) mod holds;
#[cfg(feature = "internals")]
pub mod load_path;
#[cfg(not(feature = "internals"))]
pub(crate) mod load_path;
#[cfg(feature = "internals")]
pub mod park;
#[cfg(not(feature = "internals"))]
pub(crate) mod park;
#[cfg(feature = "internals")]
pub mod placements;
#[cfg(not(feature = "internals"))]
pub(crate) mod placements;
#[cfg(feature = "internals")]
pub mod ram;
#[cfg(not(feature = "internals"))]
pub(crate) mod ram;
#[cfg(feature = "internals")]
pub mod ram_store;
#[cfg(not(feature = "internals"))]
pub(crate) mod ram_store;
#[cfg(feature = "internals")]
pub mod records;
#[cfg(not(feature = "internals"))]
pub(crate) mod records;
#[cfg(feature = "internals")]
pub mod registry;
#[cfg(not(feature = "internals"))]
pub(crate) mod registry;
#[cfg(feature = "internals")]
pub mod replace;
#[cfg(not(feature = "internals"))]
pub(crate) mod replace;
#[cfg(feature = "internals")]
pub mod schedule;
#[cfg(not(feature = "internals"))]
pub(crate) mod schedule;
#[cfg(feature = "internals")]
pub mod sleep;
#[cfg(not(feature = "internals"))]
pub(crate) mod sleep;
#[cfg(feature = "internals")]
pub mod swap_policy;
#[cfg(not(feature = "internals"))]
pub(crate) mod swap_policy;
#[cfg(feature = "internals")]
pub mod views;
#[cfg(not(feature = "internals"))]
pub(crate) mod views;
