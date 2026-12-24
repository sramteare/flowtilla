//! The RAM check: per-replica needs, estimate, ledger slots, refuse-first, room
//! making and the floor guard (single source, `docs/plan.md` §3, tasks 10a–10b).
//!
//! Task 10a owns [`needs`]: what a load remembers (R4.1), the measurement it is
//! told (R4.3), the ledger's slots and its file text (R4.4, through the pure
//! [`crate::ram_store`]) and the estimate that is only logged (R4.5), with the
//! machine reading that carries that line. Task 10b owns [`room`]: room making
//! with the refusal before any eviction (R4.6), the floor (R4.7) and the periodic
//! floor guard (R4.8, R4.9); `RamShort`'s text is the
//! [`Outcome`](crate::core::types::Outcome) it carries (R4.10).
//!
//! The file split in two submodules when the guard landed, as `docs/plan.md` §7.4
//! asks of a module past ~400 lines; both halves are re-exported here, so the
//! crate's callers still reach every rule through `crate::ram::…`.

pub mod needs;
pub mod room;

pub use needs::{
    estimate_need, load_cards, load_ledger, measured_need, need_keys, on_load_measured, on_snapshot, save_load_need,
    save_measured_need, saved_need,
};
pub use room::{check_load, floor_of, guard_once, make_room, on_tick, Room};
