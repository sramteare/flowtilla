//! The LA3 run 6d property-test modules, glued under one parent so they can share
//! `super::` items (the files split under the 400-line rule; the brief's file plan).

#[path = "fake_batch.rs"]
pub(crate) mod fake_batch;
#[path = "fake_lines.rs"]
pub(crate) mod fake_lines;
#[path = "prop_invar.rs"]
pub(crate) mod prop_invar;
#[path = "prop_move.rs"]
pub(crate) mod prop_move;
#[path = "prop_oracle.rs"]
pub(crate) mod prop_oracle;
#[path = "prop_slot.rs"]
pub(crate) mod prop_slot;
#[path = "support.rs"]
pub(crate) mod support;
#[path = "xorshift.rs"]
pub(crate) mod xorshift;
