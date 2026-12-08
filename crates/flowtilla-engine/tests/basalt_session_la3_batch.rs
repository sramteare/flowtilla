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
//! wait, claim, refresh; its claim ends at the placeholder naming run 5b.
//!
//! The file splits under the 400-line rule (like `batch_solo.rs` on the src side): the modules
//! under `tests/data/basalt_session_la3/` are part of this test file.

#[path = "data/basalt_session_la3/admit.rs"]
mod admit;
#[path = "data/basalt_session_la3/ctl_units.rs"]
mod ctl_units;
#[path = "data/basalt_session_la3/fix1.rs"]
mod fix1;
#[path = "data/basalt_session_la3/gprompt.rs"]
mod gprompt;
#[path = "data/basalt_session_la3/replay.rs"]
mod replay;
#[path = "data/basalt_session_la3/support.rs"]
mod support;
