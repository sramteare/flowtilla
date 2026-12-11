//! The slot release (P1847-1862 with `_release_slot_when_done` P1189-1265, run 6b,
//! `batch_release.rs`): a consumer leaving during the slot stream (or the admit drain's
//! `BADM <slot> 1|2`) stamps and holds the slot, BSTOPs it and drains its lines to the
//! `BDONE` - the `BT` windows join the tail (P1236) and the free holds `tail - 1` (P1249);
//! with the cancel set the request waits `BDONE_WAIT_S` (P1257, P1341) and ends now, the
//! draft counts of the DONE before it dropped (P1857-P1861), while the background drain
//! (P1261-P1265, Python's daemon thread) frees the slot when the `BDONE` comes; EOF ends
//! the gone drain done with tail 0 (P1231-P1233).

use flowtilla_engine::basalt::session::batch::BatchCore;
use flowtilla_engine::basalt::session::ctl::LOST_STEP;
use flowtilla_engine::basalt::session::{Core, End, Input, Output, SlotBoard};
use flowtilla_engine::basalt::wire::{Command, EngineLine};

use super::admit::{bgen, prompt_and_match, spec_in, step};
use super::support::{facts, t};

/// A request parked in the admission read on slot 1: `busy[0]` keeps the free solo sight
/// away (P1499-1503), so the `PMATCH` reply's claim takes slot 1 (P1603-1612) and the
/// `BGEN` opens the read (P1672-1676, P1687).
fn admitted() -> (BatchCore, SlotBoard) {
    admitted_silence(300.0) // P73's default, far from every timing these tests use
}

/// As `admitted`, but with the silence allowance in hand: the release's drain is quiet
/// from the `BSTOP` on, so a seconds-range `silence_s` arms the silence kill of
/// P1218-P1219 and P1223-P1226.
fn admitted_silence(silence_s: f64) -> (BatchCore, SlotBoard) {
    let mut board = SlotBoard::new(2);
    board.busy[0] = true;
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 8, "A"), &facts(silence_s), t(1.0));
    let out = prompt_and_match(&mut core, &mut board, 2.0);
    assert_eq!(
        out,
        vec![
            Output::Counted { n: 5, max_new: None },
            Output::Send(Command::PMatch { handle: 1 }),
            bgen(1, 8, false)
        ],
        "P1667, P1672-1674: the admission of slot 1 is open"
    );
    (core, board)
}

/// One line of this slot (the drain reads the slot's own queue, P1204).
fn slot_line(core: &mut BatchCore, board: &mut SlotBoard, now: f64, line: &str) -> Vec<Output> {
    step(core, board, now, Input::Slot(EngineLine::parse(line)))
}

/// The leave that opens the stream: `BADM 1 2` (code 2, P1745: no admission token, so
/// P1746's `gen0 = len(out)`).
fn leave_into_stream(core: &mut BatchCore, board: &mut SlotBoard, now: f64) {
    let out = step(core, board, 2.5, Input::Ctl(EngineLine::parse("BADM 1 2")));
    assert!(out.is_empty(), "P1745-P1751: the stream opens with no output: {out:?}");
    let out = slot_line(core, board, 3.0, "BT 1 5");
    assert_eq!(out, vec![Output::Token { id: 5, logprobs: None }], "P1789");
    let out = step(core, board, now, Input::ConsumerLeft);
    assert_eq!(
        out,
        vec![Output::Send(Command::BStop { slot: 1 })],
        "P1852, P1201: the release BSTOPs; the end waits for the slot (P1854-P1861): {out:?}"
    );
}

#[test]
fn a_release_counts_the_windows_and_holds_the_tail_minus_one() {
    // P1207: `tail = stream or 0` = the P1851 figure `size() + len(out) - gen0` = 5 + 1 - 0;
    // P1236: the drain's `BT` lines join their ids; P1249: the free holds `tail - 1`;
    // P1855-P1856: the line reads into `last` and carries the run final (the empty carry
    // joins nothing); P1250: the free gives the slot back.
    let (mut core, mut board) = admitted();
    leave_into_stream(&mut core, &mut board, 3.5);
    assert_eq!(board.used[1], 3.5, "P1848: the slot is stamped");
    assert_eq!(board.held[1], 0, "P1850: `_hold(slot, 0)` for the release");
    assert!(board.busy[1], "P1250: the release frees the slot only at the `BDONE`");
    assert!(!core.finished(), "P1852: the request ends when the release ends");
    let out = slot_line(&mut core, &mut board, 4.0, "BT 1 7 8");
    assert!(
        out.is_empty(),
        "P1235-P1236: the drain counts the window's tokens, it yields nothing: {out:?}"
    );
    let out = slot_line(&mut core, &mut board, 4.5, "BDONE 1 3 stop 12.5 2 3");
    assert_eq!(out.len(), 2, "P1258, P1854-P1856, P1436: PFREE and the end: {out:?}");
    assert_eq!(out[0], Output::Send(Command::PFree { handle: 1 }));
    let Output::End(End::Done { ref last }) = out[1] else {
        panic!("P1239, P1854-P1856: the `BDONE` ends done: {:?}", out[1]);
    };
    assert_eq!(last.generated, Some(3), "P1855, P1285: `generated` from `f[2]`");
    assert_eq!(
        last.finish.as_deref(),
        Some("stop"),
        "P1855, P1285: `finish` from `f[3]`"
    );
    assert_eq!(
        (last.drafts_accepted, last.drafts_offered),
        (Some(2), Some(3)),
        "P1855, P1281: the line's own counts, joined by the final carry of P1856"
    );
    assert_eq!(board.held[1], 7, "P1207, P1236, P1249: the free holds tail 6 + 2 - 1");
    assert!(
        !board.cancelled[1],
        "P1248: the cancel was never set, the free holds uncancelled"
    );
    assert_eq!(
        board.drafts[1],
        (Some(2), Some(3)),
        "P1247: the free notes the line's draft counts"
    );
    assert!(!board.busy[1], "P1250: the free gives the slot back");
    assert!(core.finished());
}

#[test]
fn a_set_cancel_ends_the_request_at_the_wait_and_the_background_frees() {
    // P1257: with the cancel set the drain runs to `now + BDONE_WAIT_S` (P1341: 2.0 s);
    // P1240: the end passes with no `BDONE` -> the request takes the `None` of P1265:
    // P1857-P1861 drops the drained DONE's draft counts (they are not this request's) and
    // zeros the carry, and the core lives in the background drain (P1261-P1265) until the
    // `BDONE` frees the slot per P1249 with `cancelled` (P1248).
    let (mut core, mut board) = admitted();
    step(&mut core, &mut board, 2.2, Input::Cancel); // remembered (P1697: the read runs on)
    let out = step(&mut core, &mut board, 2.5, Input::ConsumerLeft);
    assert_eq!(out, vec![Output::Send(Command::Stop)], "P1831: STOP before the drain");
    step(
        &mut core,
        &mut board,
        2.6,
        Input::Ctl(EngineLine::parse("DONE 8 8 5.0 160.0 stop 2 3 0")),
    ); // P1183-P1185: a DONE on the way reads into `last`
    let out = step(&mut core, &mut board, 3.0, Input::Ctl(EngineLine::parse("BADM 1 1")));
    assert_eq!(
        out,
        vec![Output::Send(Command::BStop { slot: 1 })],
        "P1852, P1201: the release BSTOPs: {out:?}"
    );
    let out = step(&mut core, &mut board, 5.0, Input::Tick); // past 3.0 + 2.0 (P1341)
    assert_eq!(out.len(), 2, "P1258, P1857-P1861: the wait ends done now: {out:?}");
    assert_eq!(out[0], Output::Send(Command::PFree { handle: 1 }));
    let Output::End(End::Done { ref last }) = out[1] else {
        panic!("P1265, P1857: the `None` ends done: {:?}", out[1]);
    };
    assert_eq!(
        last.drafts_accepted, None,
        "P1859-P1860: the DONE's drafts are not this request's"
    );
    assert_eq!(last.drafts_offered, None, "P1859-P1860: `drafts_offered` is popped too");
    assert_eq!(last.windows, None, "P1859-P1860: `windows` is popped too");
    assert_eq!(last.generated, Some(8), "P1860: the pops touch only those three keys");
    assert_eq!(last.reused, Some(0), "P1860: `reused` stays beside them");
    assert!(board.busy[1], "P1261-P1265: the background frees, the slot waits");
    assert!(
        !core.finished(),
        "P1263: the core lives until the background drain frees"
    );
    let out = slot_line(&mut core, &mut board, 5.5, "BDONE 1 3 stop 12.5 2 3");
    assert!(
        out.is_empty(),
        "P1263: the background frees with no second end: {out:?}"
    );
    assert_eq!(
        board.held[1], 0,
        "P1249: `stream` falsy (the admit drain set no `gen0`) - zero"
    );
    assert!(board.cancelled[1], "P1248-P1249: the free passes `cancelled`");
    assert_eq!(
        board.drafts[1],
        (Some(2), Some(3)),
        "P1247: the background free notes too"
    );
    assert!(!board.busy[1], "P1250: the background free gives the slot back");
    assert!(core.finished());
}

#[test]
fn the_admit_drain_release_waits_without_end_and_frees_empty() {
    // The 5b2 path: no cancel was set, so the drain has NO end (P1254-P1255) - a tick
    // waits on; `gen0` was never set (P1851: `stream = None`), so the free at the `BDONE`
    // holds `0` (P1249: `stream and tail[0]` falsifies on `stream`).
    let (mut core, mut board) = admitted();
    let out = step(&mut core, &mut board, 2.5, Input::ConsumerLeft);
    assert_eq!(out, vec![Output::Send(Command::Stop)], "P1831: STOP before the drain");
    let out = step(&mut core, &mut board, 3.0, Input::Ctl(EngineLine::parse("BADM 1 1")));
    assert_eq!(
        out,
        vec![Output::Send(Command::BStop { slot: 1 })],
        "P1833-P1834, P1852, P1201: the drained `BADM 1` releases the slot: {out:?}"
    );
    assert_eq!(board.held[1], 0, "P1850: `_hold(slot, 0)` for the release");
    assert_eq!(board.used[1], 3.0, "P1848: the slot is stamped");
    let out = step(&mut core, &mut board, 12.0, Input::Tick);
    assert!(
        out.is_empty(),
        "P1255: the no-cancel drain has no end to run out: {out:?}"
    );
    let out = slot_line(&mut core, &mut board, 12.5, "BDONE 1 2 stop 12.5");
    assert_eq!(out.len(), 2, "P1258, P1854-P1856: PFREE and the end: {out:?}");
    assert_eq!(out[0], Output::Send(Command::PFree { handle: 1 }));
    assert!(
        matches!(out[1], Output::End(End::Done { .. })),
        "P1239, P1854: the `BDONE` ends done: {:?}",
        out[1]
    );
    assert_eq!(board.held[1], 0, "P1249: no `stream`, the free holds 0");
    assert!(!board.cancelled[1], "P1248: no cancel");
    assert!(!board.busy[1], "P1250: the free gives the slot back");
    assert!(core.finished());
}

#[test]
fn the_eof_of_a_released_slot_ends_done_with_the_tail_zero() {
    // P1231-P1233: `line is None` - tail 0, "gone"; P1258-P1259: `free(None)` holds 0
    // (P1249: `tail[0]` falsy) and gives the slot back; P1857-P1861: the draft counts
    // drop; P1436: the dead engine gets no PFREE.
    let (mut core, mut board) = admitted();
    leave_into_stream(&mut core, &mut board, 3.5);
    let out = step(&mut core, &mut board, 4.0, Input::Eof);
    assert_eq!(out.len(), 1, "P1436: a dead engine is not answered a PFREE: {out:?}");
    let Output::End(End::Done { ref last }) = out[0] else {
        panic!("P1233, P1857: the gone drain ends done: {:?}", out[0]);
    };
    assert_eq!(
        last.generated, None,
        "P1857: no DONE was ever read, the default `last` ends"
    );
    assert_eq!(board.held[1], 0, "P1232, P1249: tail 0, the free holds 0");
    assert!(!board.busy[1], "P1250: the gone free gives the slot back");
    assert!(core.finished());
}

#[test]
fn the_background_drain_survives_a_tick_until_its_bdone() {
    // P1261-P1263: the background `wait()` runs `drain(float("inf"))` - the drain that
    // enters the background has NO end and no `stop_ev`, so a later `tick` is P1230's
    // plain timeout: nothing at all, until the `BDONE` frees the slot (P1263, P1249:
    // `stream` falsy - zero) with `cancelled` (P1248) and the end (P1250, P1263).
    let (mut core, mut board) = admitted();
    step(&mut core, &mut board, 2.2, Input::Cancel); // remembered (P1697: the read runs on)
    let out = step(&mut core, &mut board, 2.5, Input::ConsumerLeft);
    assert_eq!(out, vec![Output::Send(Command::Stop)], "P1831: STOP before the drain");
    let out = step(&mut core, &mut board, 3.0, Input::Ctl(EngineLine::parse("BADM 1 1")));
    assert_eq!(
        out,
        vec![Output::Send(Command::BStop { slot: 1 })],
        "P1852, P1201: the release BSTOPs"
    );
    let out = step(&mut core, &mut board, 5.0, Input::Tick); // past 3.0 + 2.0 (P1257, P1341)
    assert_eq!(out.len(), 2, "P1265, P1857-P1861: the wait ends now: {out:?}");
    assert_eq!(out[0], Output::Send(Command::PFree { handle: 1 }));
    assert!(
        matches!(out[1], Output::End(End::Done { .. })),
        "P1265: the `None` ends done: {:?}",
        out[1]
    );
    let out = step(&mut core, &mut board, 5.5, Input::Tick);
    assert!(
        out.is_empty(),
        "P1262: `drain(inf)` has no end to run out, no `stop_ev`: the poll says nothing: {out:?}"
    );
    let out = slot_line(&mut core, &mut board, 6.0, "BDONE 1 3 stop 12.5 2 3");
    assert!(
        out.is_empty(),
        "P1263: the background frees with no second end: {out:?}"
    );
    assert_eq!(board.held[1], 0, "P1249: `stream` falsy - zero");
    assert!(board.cancelled[1], "P1248: the free passes `cancelled`");
    assert_eq!(
        board.drafts[1],
        (Some(2), Some(3)),
        "P1247: the background free notes too"
    );
    assert!(!board.busy[1], "P1250: the free gives the slot back");
    assert!(core.finished());
}

#[test]
fn the_no_end_drain_dies_on_silence_with_the_zero_hold() {
    // P1254-P1255: without the cancel the drain has no end - but every poll still waits
    // at most `heard + silence - now` (P1218-P1219) and the expiry kills the engine
    // "gone" with tail 0 (P1223-P1226), end or no end; P1857-P1861 end done, P1249: the
    // zero tail falsifies and the free holds 0; P1436: the dead engine gets no PFREE.
    let (mut core, mut board) = admitted_silence(2.0); // heard 3.0, silence at 5.0 (P1206, P1218)
    let out = step(&mut core, &mut board, 2.5, Input::ConsumerLeft);
    assert_eq!(out, vec![Output::Send(Command::Stop)], "P1831: STOP before the drain");
    let out = step(&mut core, &mut board, 3.0, Input::Ctl(EngineLine::parse("BADM 1 1")));
    assert_eq!(
        out,
        vec![Output::Send(Command::BStop { slot: 1 })],
        "P1852, P1201: the release BSTOPs"
    );
    let out = step(&mut core, &mut board, 5.0, Input::Tick);
    assert_eq!(
        out.len(),
        2,
        "P1226, P1857-P1861: the kill and the gone end, no PFREE: {out:?}"
    );
    assert_eq!(
        out[0],
        Output::KillEngine {
            reason: LOST_STEP.to_string(),
        },
        "P1223-P1224: `_batch_timeout` - the engine goes: {out:?}"
    );
    assert!(
        matches!(out[1], Output::End(End::Done { .. })),
        "P1233, P1857: the gone drain ends done: {:?}",
        out[1]
    );
    assert_eq!(board.held[1], 0, "P1225, P1249: tail 0, the free holds 0");
    assert!(!board.cancelled[1], "P1248: the cancel was never set");
    assert!(!board.busy[1], "P1250: the gone free gives the slot back");
    assert!(core.finished());
}

#[test]
fn the_background_drain_dies_on_silence_and_frees_cancelled() {
    // The `stop_ev` of the no-end drain (P1255, P1214-P1215) ends the request at the
    // "wait" (P1240, P1265) and the drain lives on (P1261-P1263) - where the silence
    // (P1218-P1219) still kills the engine (P1223-P1226): P1263's `free(None)` holds 0
    // (P1225, P1249) with the cancel now set (P1248) and gives the slot back (P1250);
    // the end and the PFREE went at the "wait", the kill is all the background emits.
    let (mut core, mut board) = admitted_silence(3.0); // heard 3.0, silence at 6.0, past the 5.0 wait
    let out = step(&mut core, &mut board, 2.5, Input::ConsumerLeft);
    assert_eq!(out, vec![Output::Send(Command::Stop)], "P1831: STOP before the drain");
    let out = step(&mut core, &mut board, 3.0, Input::Ctl(EngineLine::parse("BADM 1 1")));
    assert_eq!(
        out,
        vec![Output::Send(Command::BStop { slot: 1 })],
        "P1852, P1201: the release BSTOPs"
    );
    let out = step(&mut core, &mut board, 4.0, Input::Cancel); // the `stop_ev` fires (P1214-P1215)
    assert_eq!(
        out.len(),
        2,
        "P1240, P1265: the stopped drain ends the request now: {out:?}"
    );
    assert_eq!(out[0], Output::Send(Command::PFree { handle: 1 }));
    assert!(
        matches!(out[1], Output::End(End::Done { .. })),
        "P1265, P1857-P1861: the `None` ends done: {:?}",
        out[1]
    );
    let out = step(&mut core, &mut board, 6.5, Input::Tick); // past 3.0 + 3.0 (P1218)
    assert_eq!(
        out,
        vec![Output::KillEngine {
            reason: LOST_STEP.to_string(),
        }],
        "P1223-P1224 in the background drain (P1262), and no second end: {out:?}"
    );
    assert_eq!(board.held[1], 0, "P1225, P1249: tail 0, the free holds 0");
    assert!(board.cancelled[1], "P1248: the free passes the cancel of the moment");
    assert!(!board.busy[1], "P1250, P1263: the background free gives the slot back");
    assert!(core.finished());
}
