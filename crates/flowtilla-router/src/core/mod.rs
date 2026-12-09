//! The single-owner core: the ids, state enums, event dispatch, transition
//! tables and invariants the router is built around (`docs/plan.md` §3, §6).

pub mod dispatch;
pub mod invariants;
pub mod state;
pub mod transitions;
pub mod types;
