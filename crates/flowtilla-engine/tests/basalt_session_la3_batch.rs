#![allow(clippy::unwrap_used, clippy::expect_used)]

//! LA3 run 4: batch part A, the held prompt through the solo run (`batch.rs`, P1417-1582).
//!
//! - `replay` replays the four `heldprompt_solo_*` transcripts: the `<` lines feed `BatchCore`
//!   (PROMPT replies as `Input::Prompt`, everything else as `Input::Ctl`), the `Sends` equal the
//!   `>` lines between `STATS` and `QUIT` byte for byte, and every token of the transcript is
//!   yielded - the batch keeps the `T` that carries a stop (invariant 2).
//! - `ctl_units` pins `CtlRun`/`DrainCtl` on their own: the one STOP, the `BADM`/`BWAIT` codes,
//!   the silence window through `max(heard, batch_progress)`, the heartbeat, the drain's `until`.
//! - `gprompt` pins the `gen_keys()` rule: `gprompt=<n>` only after the first tokens and at the
//!   end of the whole key string (the design's gprompt trap), over a replayed core whose `n` the
//!   PROMPT reply set.
//!
//! Run 5a adds `admit`: the slot wait of part B, P1586-1630 (`batch_admit.rs`) - ticket,
//! wait, claim, refresh.  Run 5a2 adds `admit_back`: the claim's tail, P1633-1659 - the
//! waited-for-slot re-take and the give-way re-ask; both end at the placeholder naming 5b.
//! Run 5b1 adds `admit_send`: the admission send and its control read, P1659-1744
//! (`batch_admit_send.rs`) - the `BGEN` with the room clamp, the `BADM` endings, `BWAIT`,
//! and `ask_yield`.
//! Run 5b2 adds `admit_drain`: the outer finally's admit drain, P1819-1838
//! (`batch_end::step_final_drain`) - the STOP before the drain, the `BADM`/`BWAIT` wait
//! and its endings, and the multi-word `until` of the silence message.
//! Run 6a adds `slot_stream`: the `phase == "slot"` loop, P1745-1818 (`batch_slot.rs`) -
//! the `BP`/`BT` windows with their logprobs, the cancel and `stop_soon` BSTOP rules, the
//! silent tick, the `BDONE` hold and the solo return.
//! Run 6b adds `slot_release`: the slot release of the finally, P1847-1862 with
//! `_release_slot_when_done` P1189-1265 (`batch_release.rs`) - the BSTOP and drain, the
//! `tail - 1` hold, the cancel's 2.0 s wait with its draft-drop and the background free.
//!
//! The file splits under the 400-line rule (like `batch_solo.rs` on the src side): the modules
//! under `tests/data/basalt_session_la3/` are part of this test file.

#[path = "data/basalt_session_la3/admit.rs"]
mod admit;
#[path = "data/basalt_session_la3/admit_back.rs"]
mod admit_back;
#[path = "data/basalt_session_la3/admit_drain.rs"]
mod admit_drain;
#[path = "data/basalt_session_la3/admit_send.rs"]
mod admit_send;
#[path = "data/basalt_session_la3/ctl_units.rs"]
mod ctl_units;
#[path = "data/basalt_session_la3/early_slot.rs"]
mod early_slot;
#[path = "data/basalt_session_la3/fix1.rs"]
mod fix1;
#[path = "data/basalt_session_la3/gprompt.rs"]
mod gprompt;
#[path = "data/basalt_session_la3/left_now.rs"]
mod left_now;
#[path = "data/basalt_session_la3/replay.rs"]
mod replay;
#[path = "data/basalt_session_la3/replay_slot.rs"]
mod replay_slot;
#[path = "data/basalt_session_la3/slot_release.rs"]
mod slot_release;
#[path = "data/basalt_session_la3/slot_stream.rs"]
mod slot_stream;
#[path = "data/basalt_session_la3/support.rs"]
mod support;
