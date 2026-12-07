//! The router's single-owner state: placements, card choice, holds, the RAM
//! guard, scheduling, parking and the start-up registry. No HTTP and no engine
//! specifics; engines are reached only through the `Backend` trait
//! (`docs/plan.md` §3).

#![forbid(unsafe_code)]

pub mod actor;
pub mod bounds;
pub mod choice;
pub mod core;
pub mod driver;
pub mod holds;
pub mod load_path;
pub mod park;
pub mod placements;
pub mod ram;
pub mod ram_store;
pub mod registry;
pub mod schedule;
pub mod sleep;
pub mod views;
