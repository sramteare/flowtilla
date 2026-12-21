//! The small enums the batch core's fields carry: where an `attach` reply lands
//! ([`AttachBack`], read by `batch_meet::after_attach`), the `_generate_batched` suspension
//! states ([`BatchState`], the `state` field) and its `phase` local ([`Phase`], P1487).  They
//! are a module of their own because a field's type may not live in a module that reaches
//! into `batch`: the impl there already depends on `batch` (module-cycle gate), and a field
//! type there would close the cycle.

use super::super::wire::{Bdone, EngineLine as L, Logprobs};
use super::drain::DrainCtl;
use super::{Now, WaitTicket};

/// Where an `attach` reply lands (the `while True` of P1585 vs part A's straight-on read).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AttachBack {
    /// Part A: the reply's match feeds the alone decision.
    Solo,
    /// The refresh re-attach returns to the wait's loop top (`batch_admit`).
    Admit,
    /// The claim's tail (P1633-1638): the take's `attach` reply continues the tail at the
    /// give-way check (P1643).
    ClaimTail,
    /// The give-way re-ask (P1652-1656): its `attach` reply reaches the admission send (P1660+).
    Admission,
}

/// The `_generate_batched` states (design "Batch states"; run 5b1 adds the admission trio).
#[derive(Clone, Debug)]
pub(super) enum BatchState {
    /// `_hold_prompt` (P1883-1898) is in flight: waiting for the `PROMPT <handle> <n>` reply,
    /// the silence window running from `since` (P1902-1907).
    Holding {
        since: Now,
    },
    /// `_take_control` (P1345-1387): waiting for the control lines.
    WaitCtl {
        ticket: WaitTicket,
        /// Part B's re-asks pass the `ctl_epoch` they left at (P1652); the first take has none.
        after_epoch: Option<i64>,
        /// The 10 s heartbeat of `_take_control` (P1354, 1383-1385).
        beat: Now,
    },
    /// `attach`/`_meet` (P1452-1460, P1910-1938): the `PMATCH` went out and its reply is
    /// drained; `snap_epoch` is the `snap` the reply records as `epoch` (P1456-1458).
    Matching {
        drain: DrainCtl,
        snap_epoch: Vec<i64>,
    },
    /// The solo run: the [`super::ctl::CtlRun`] lives in the core's `ctl` field so one step
    /// can split-borrow it against the tally and the core.
    SoloRun,
    /// The admission read on the control lines (P1687-1694): the [`super::ctl::CtlRun`] lives
    /// in the core's `ctl` field like the solo run's; `ask_yield` answers its idle polls and
    /// heartbeats (P1681-1686, P1692-1693).  `asked` is the P1679 once-per-admission flag.
    AdmitRead {
        asked: bool,
    },
    /// The slot stream of `phase == "slot"` (P1745-1818, `batch_slot`): reading this slot's
    /// lines until its `BDONE`.
    SlotStream(SlotLocals),
    /// The slot release of the consumer-left finally (P1849-1862 with
    /// `_release_slot_when_done` P1189-1265, `batch_release`): the `BSTOP` went, and the
    /// slot's lines drain to its `BDONE` (or to EOF/silence) before the request ends.
    SlotRelease(SlotRelease),
    /// The background drain of P1261-1265 after the request already ended: Python's daemon
    /// thread, here a state that reads the slot's lines until `BDONE`/EOF/silence and then
    /// frees the slot - the one `End` went in [`BatchState::SlotRelease`] (invariant 1),
    /// and `finished()` waits for this drain.
    SlotReleaseBg(SlotRelease),
    /// The room wait of a `BWAIT` refusal (P1706-1716): wakes on a board change or the 1 s
    /// poll cap (P1711), beats every 10 s (P1712-1714) and checks the cancel first (P1707).
    RoomWait {
        beat: Now,
        poll: Now,
    },
    /// The room wait's re-`_hold_prompt` (P1721): the `PROMPT` reply gives the new handle
    /// (P1722) and the wait loop's top takes over (P1723).
    Rehold {
        since: Now,
    },
    /// The slot wait of part B (P1586-1630, `batch_admit`): the top of Python's `while True`,
    /// turned once per entry and never suspended mid-turn.
    AdmitTop,
    /// `self.slot_cv.wait(timeout=10.0)` for a free slot (P1622): a board change or the cap
    /// `beat + SLOT_WAIT_S` wakes the loop top.
    AdmitWait {
        beat: Now,
    },
    /// The consumer-left `finally` (P1826-1836): the STOP went, and the drain reads on to
    /// the `DONE` (`DrainFor::Solo`, P1827-1829) or to the `BADM`/`BWAIT` (P1830-1832).
    DrainCtl {
        drain: DrainCtl,
        drain_for: DrainFor,
    },
    Ended,
}

/// The locals of the `phase == "slot"` stream (P1745-1818, the `SlotStream` state): `gen0`
/// is where the slot's windows begin (P1746), `stop_sent` the one `BSTOP` (P1488 - Python's
/// is request-wide; the state resets it with the stream, run 6a report), `going_solo` the
/// go-solo rule (P1747), `slot_lp` the `BP` lines waiting for their `BT` line (P1748),
/// `heard` and `beat` the poll's silence window and the 10 s heartbeat (P1751).
#[derive(Clone, Debug)]
pub(super) struct SlotLocals {
    pub(super) slot: usize,
    pub(super) gen0: i64,
    pub(super) stop_sent: bool,
    pub(super) going_solo: bool,
    pub(super) slot_lp: Vec<Option<Logprobs>>,
    pub(super) heard: Now,
    pub(super) beat: Now,
}

/// The locals of the slot release (P1849-1862 with `_release_slot_when_done` P1189-1265,
/// the `SlotRelease`/`SlotReleaseBg` states): `stream` is the P1851 figure (`None` when
/// `gen0` was never set - the admit drain - or nothing of the stream was out), `tail` the
/// P1207 count the slot's `BT` lines join (P1236), `heard` the drain's silence window
/// (P1206, P1223) and `until` the P1257 `now + BDONE_WAIT_S` of a drain started with the
/// cancel set - `None` for the drain that runs without end until the cancel stops it
/// (P1255) and for the background drain (P1262, which has no `stop_ev` and no end).
#[derive(Clone, Copy, Debug)]
pub(super) struct SlotRelease {
    pub(super) slot: usize,
    pub(super) stream: Option<i64>,
    pub(super) tail: i64,
    pub(super) heard: Now,
    pub(super) until: Option<Now>,
}

/// One outcome of the release's drain pass (P1209-P1240, `batch_release`); the enum lives
/// here like the `SlotRelease` locals, because a `BatchCore` method's return type belongs
/// to the `batch` module in the module graph (the cycle gate).
pub(super) enum Drain {
    /// "done" (P1237-P1239): the `BDONE` came with its fields.
    Done(Bdone),
    /// "gone" (P1223-P1233): the engine ended - EOF or the silence kill, tail 0.
    Gone,
    /// "wait" (P1214-P1215, P1240): the `stop_ev` fired or the drain ran out.
    Wait,
    /// Not yet: keep draining.
    More,
}

/// Which `phase` the consumer-left drain runs for: one `DrainCtl` state carries both the
/// solo run's drain to the `DONE` and the admission's drain to the `BADM`/`BWAIT`
/// (the outer finally, P1826-1836).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DrainFor {
    /// `phase == "solo"` (P1827): `STOP`, drain until the `DONE` (P1828-1829).
    Solo,
    /// `phase == "admit"` (P1830): `STOP`, drain until `BADM` or `BWAIT` (P1831-1832).
    Admit,
}

/// `phase` (P1487): `solo` -> `admit` -> `slot`, `"none"` once the engine is done with the
/// request; the ends' housekeeping reads it at P1826-1836 and P1847-1864.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Phase {
    /// `"none"` (P1487, P1557, P1697, P1726): the engine is done with the request.
    None,
    /// `"solo"` (P1531): the solo run is reading.
    Solo,
    /// `"admit"` (P1676): the admission read is open.
    Admit,
    /// `"slot"` (P1726): the slot stream runs (run 6).
    Slot,
}

/// What a `PROMPT` reply wait makes of one engine line: the handle and `n` of
/// `PROMPT <handle> <n>`, the ERR of a refused hold, the `PROMPT ` line that was neither, or
/// a line the prompt queue carries nothing of (P515-560).
pub(super) enum PromptReply {
    Handle { handle: i64, n: i64 },
    Err(String),
    Unreadable(String),
    None,
}

/// The classification shared by the two held-prompt reply waits: `step_holding` (P1902-1914)
/// and the room wait's re-hold (`batch_admit::step_rehold`, P1720-1723).  The wire parses a
/// `PROMPT ` line into `PromptHandle`/`PromptErr` when it can (wire.rs), so `Unreadable` is
/// Python's refused `int(f[1]), int(f[2])`; the other kinds are enumerated in the wire's
/// order (the crate denies `wildcard_enum_match_arm`).
#[must_use]
pub(super) fn prompt_reply(line: L) -> PromptReply {
    match line {
        L::PromptHandle { handle, n } => PromptReply::Handle { handle, n },
        L::PromptErr(err) => PromptReply::Err(err),
        L::Other(s) if s.starts_with("PROMPT ") => PromptReply::Unreadable(s),
        L::Logprobs(_)
        | L::Token(_)
        | L::Pt { .. }
        | L::Pp { .. }
        | L::Pl { .. }
        | L::Resume(_)
        | L::Done(_)
        | L::Badm { .. }
        | L::Bwait(_)
        | L::Bt { .. }
        | L::Bp { .. }
        | L::Bdone(_)
        | L::Yielded { .. }
        | L::Pmatch { .. }
        | L::Ready { .. }
        | L::Info(_)
        | L::Video { .. }
        | L::AutoFlags(_)
        | L::Vram(_)
        | L::Cache(_)
        | L::TraceOk(_)
        | L::TraceErr(_)
        | L::EncOk(_)
        | L::EncErr(_)
        | L::Conv(_)
        | L::Xslot(_)
        | L::Xmap(_)
        | L::Xgap(_)
        | L::Reused(_)
        | L::Err(_)
        | L::Other(_) => PromptReply::None,
    }
}
