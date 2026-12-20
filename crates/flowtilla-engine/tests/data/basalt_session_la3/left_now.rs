//! LA3 run 6e (review fixes of 5287794..9b77f56): a consumer that leaves ENDS the request at
//! the state's yield, and a `Cancel` during the final drains is KEPT.
//!
//! Python: the consumer leaving is `gen.close()`, which raises `GeneratorExit` AT the `yield`
//! the generator is suspended on - at once.  The generator suspends only at its yields, the
//! lines found here: the take loop's heartbeat `yield None` P1377 (reached only after a failed
//! take: the turn tries the lines first, P1359-P1369, and after a failed take the loop top
//! checks ONLY `cancel.is_set()`, P1373-P1374 - never the consumer's close); the slot wait has
//! no `yield None` at all in P1586-P1630 (`grep -n "yield None"` over that stretch is empty -
//! the wait is the blocking `slot_cv.wait(timeout=10.0)` of P1622, whose wakes read only
//! `cancel` at P1623; the stretch's own yields are the `yield from self._take_control` of
//! P1627, P1634 and P1652); the room wait's heartbeat `yield None` P1714 (the loop P1707-P1714
//! checks only `cancel`); the admission read's `yield t` P1691 and `yield None` P1694; the
//! solo run's `yield t` P1542 and P1562 and `yield None` P1556; the slot stream's `yield None`
//! P1769 and `yield t` P1789.  `GeneratorExit` then runs the `finally` blocks from that point
//! by `phase`: no phase drains nothing and `end_run`s the housekeeping (P1826, P1839-P1864),
//! phase solo STOPs and drains to the `DONE` (P1827-P1829), phase admit STOPs and drains to
//! the `BADM`/`BWAIT` (P1830-P1832), phase slot hands the slot to `_release_slot_when_done`
//! (P1849-P1852).  Where Python runs synchronously with no yield - `_hold_prompt`
//! (P1883-P1914), `_meet` (P1921-P1938) and the room wait's re-hold - a close cannot land: it
//! waits for the next yield state and acts on ENTERING it.
//!
//! Finding 2: `cancel` is an Event that stays set - after the drain P1826-P1832 the `finally`
//! reads it at `_solo_kept(..., cancelled=cancel.is_set())` (P1843) and passes it to
//! `_release_slot_when_done(..., cancel=cancel, wait_s=BDONE_WAIT_S)` (P1852), whose drain
//! then runs to `now + 2.0` (P1257, P1341) and whose free holds `cancelled` (P1248).  A
//! `Cancel` during the drain must therefore be recorded, not dropped.

use flowtilla_engine::basalt::session::batch::BatchCore;
use flowtilla_engine::basalt::session::{Core, End, Input, Output, SlotBoard};
use flowtilla_engine::basalt::wire::{Command, EngineLine, PmatchEntry};

use super::admit::{bgen, spec_in, step};
use super::support::{facts, t};

/// One request of conversation `A` on `max_new` 8 with its held prompt answered: `PROMPT`
/// reply, `PMATCH` reply - parked in the admission read of the claimed slot 1 (`busy[0]`
/// keeps the free solo sight away, P1499-P1503, so the reply's claim takes slot 1, P1603-P1612).
fn admitted() -> (BatchCore, SlotBoard) {
    let mut board = SlotBoard::new(2);
    board.busy[0] = true;
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 8, "A"), &facts(300.0), t(1.0));
    let mut out = step(
        &mut core,
        &mut board,
        2.0,
        Input::Prompt(EngineLine::PromptHandle { handle: 1, n: 5 }),
    );
    out.extend(step(
        &mut core,
        &mut board,
        2.0,
        Input::Ctl(EngineLine::Pmatch {
            handle: 1,
            entries: vec![
                Ok(PmatchEntry {
                    matched: 0,
                    held: 0,
                    turn: false,
                }),
                Ok(PmatchEntry {
                    matched: 1,
                    held: 0,
                    turn: false,
                }),
            ],
            raw: String::new(),
        }),
    ));
    assert_eq!(
        out,
        vec![
            Output::Counted { n: 5 },
            Output::Send(Command::PMatch { handle: 1 }),
            bgen(1, 8, false)
        ],
        "P1667, P1672-P1674: the admission of slot 1 is open"
    );
    (core, board)
}

/// (a) A close remembered in `Holding` (Python's `_hold_prompt` P1883-P1914 has no yield -
/// the close cannot land there) ends the request at ENTERING the next yield state - the take
/// loop (its yield is the heartbeat P1377) - BEFORE the first take at P1359-P1369: the lines
/// were free to take and must stay untaken, the wait ticket is never taken (`waiting` 0) and
/// the room line never entered, and the `finally` PFREEs the held prompt (P1436).
#[test]
fn a_close_remembered_in_holding_ends_the_request_before_the_first_take() {
    let mut board = SlotBoard::new(1);
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 8, "A"), &facts(300.0), t(1.0));
    let out = step(&mut core, &mut board, 2.0, Input::ConsumerLeft);
    assert!(
        out.is_empty(),
        "the close cannot land in the no-yield prompt wait (P1883-P1914): {out:?}"
    );
    let out = step(
        &mut core,
        &mut board,
        2.5,
        Input::Prompt(EngineLine::PromptHandle { handle: 1, n: 5 }),
    );
    assert_eq!(
        out.len(),
        3,
        "P1377: the close lands at the take loop's yield entry, before any take: {out:?}"
    );
    assert_eq!(
        out[1],
        Output::Send(Command::PFree { handle: 1 }),
        "P1436: the finally frees the held prompt"
    );
    assert!(
        matches!(out[2], Output::End(End::Done { .. })),
        "the take loop's `return False` end is done, not an error: {:?}",
        out[2]
    );
    assert!(core.finished());
    assert!(board.ctl_free, "no take came: the lines are still free");
    assert_eq!(board.ctl_holder, None, "the lines were never held");
    assert_eq!(board.waiting, 0, "the wait ticket was never taken, let alone kept");
    assert_eq!(board.admission.len(), 0, "the free-slot line never saw this request");
    assert!(
        board.admission.room_empty(),
        "P1489: the place is taken with a take - there was none, the room line is untouched"
    );
    assert!(!board.busy.iter().any(|busy| *busy), "no slot was ever claimed");
}

/// (b) The room wait (after a `BWAIT`) suspends at its 10 s heartbeat `yield None` (P1712-P1714);
/// the loop top (P1707) checks only `cancel`.  A close therefore ends the request AT ONCE: the
/// `finally` gives the place back (P1734-P1738 via `end_run`) and PFREEs the held prompt
/// (P1436) - and when a slot end makes the room ask due, the `PFREE` + re-`PROMPTI` of
/// P1720-P1721 never come: the generator is closed.
#[test]
fn a_close_in_the_room_wait_ends_at_once_and_the_re_ask_never_comes() {
    let (mut core, mut board) = admitted();
    let out = step(&mut core, &mut board, 2.4, Input::Ctl(EngineLine::parse("BWAIT 1")));
    assert!(out.is_empty(), "P1695-P1706: the refusal sends nothing: {out:?}");
    assert!(
        !board.admission.room_empty(),
        "P1699-P1700: `room_refused` keeps the place in the room line"
    );
    let out = step(&mut core, &mut board, 2.5, Input::ConsumerLeft);
    assert_eq!(
        out.len(),
        2,
        "P1714: the close lands at the room wait's yield at once: {out:?}"
    );
    assert_eq!(
        out[0],
        Output::Send(Command::PFree { handle: 1 }),
        "P1436: the finally PFREEs the held prompt"
    );
    assert!(
        matches!(out[1], Output::End(End::Done { .. })),
        "the closed wait is an end, not an error: {:?}",
        out[1]
    );
    assert!(core.finished());
    assert!(
        board.admission.room_empty(),
        "P1734-P1738: the part B `finally` gives the place back"
    );
    board.slot_ends += 1; // a BDONE elsewhere ends a slot (the engine task's move): the ask is due
    let out = step(&mut core, &mut board, 3.0, Input::BoardChanged);
    assert!(
        out.is_empty(),
        "the closed request sends no P1720-P1721 `PFREE` + re-hold: {out:?}"
    );
    assert!(!board.busy[1], "P1701: the refused slot went back at the `BWAIT`");
}

/// (c) The slot wait wakes only into `cancel` (P1622-P1624 has no yield of its own - see the
/// module doc); a close ends the request at once and the wake that frees a slot claims
/// nothing: the part B `finally` (P1734-P1738) gives the ticket and the place back.
#[test]
fn a_close_in_the_slot_wait_ends_at_once_and_no_slot_is_claimed() {
    let mut board = SlotBoard::new(1);
    board.busy[0] = true; // another session holds the only slot
    board.owner[0] = Some("B".to_string());
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 8, "A"), &facts(300.0), t(1.0));
    // the take of the control lines answers with `_meet`'s `PMATCH` (P1452-1460, P1921).
    let out = step(
        &mut core,
        &mut board,
        2.0,
        Input::Prompt(EngineLine::PromptHandle { handle: 1, n: 5 }),
    );
    assert_eq!(
        out,
        vec![Output::Counted { n: 5 }, Output::Send(Command::PMatch { handle: 1 })]
    );
    // the `PMATCH` reply lands the part B wait: the one slot is busy, the loop's turn gives
    // the lines back (P1614-P1621) and suspends at the `slot_cv.wait` (P1622) sending nothing.
    let out = step(
        &mut core,
        &mut board,
        2.0,
        Input::Ctl(EngineLine::Pmatch {
            handle: 1,
            entries: vec![Ok(PmatchEntry {
                matched: 0,
                held: 0,
                turn: false,
            })],
            raw: String::new(),
        }),
    );
    assert!(out.is_empty(), "the wait for the busy slot sends nothing: {out:?}");
    let out = step(&mut core, &mut board, 2.6, Input::ConsumerLeft);
    assert_eq!(
        out.len(),
        2,
        "the close ends the wait at once (P1622's suspension is where Python sees it): {out:?}"
    );
    assert_eq!(
        out[0],
        Output::Send(Command::PFree { handle: 1 }),
        "P1436: the finally PFREEs the held prompt"
    );
    assert!(
        matches!(out[1], Output::End(End::Done { .. })),
        "a closed wait ends done: {:?}",
        out[1]
    );
    assert!(core.finished());
    assert_eq!(
        board.admission.len(),
        0,
        "P1735-P1736: the `finally` gives the ticket back"
    );
    assert!(
        board.admission.room_empty(),
        "P1738: and the `finally` gives the place back"
    );
    assert!(board.busy[0], "P1607: the slot is another session's and stays so");
    assert_eq!(board.owner[0].as_deref(), Some("B"), "no claim bound slot 0 to A");
    board.busy[0] = false; // the other session ends: a wake would now claim
    board.owner[0] = None;
    let out = step(&mut core, &mut board, 3.0, Input::BoardChanged);
    assert!(out.is_empty(), "the closed request never claims, never admits: {out:?}");
}

/// (d) `_meet` (P1921-P1938) has no yield: a close during the `PMATCH` drain is kept and acts
/// when the reply ENDS the synchronous stretch - the request ends right after the reply, not
/// at the close signal, and the alone decision (P1491-P1508) is never reached.
#[test]
fn a_close_during_the_match_ends_right_after_the_reply() {
    let mut board = SlotBoard::new(1);
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 8, "A"), &facts(300.0), t(1.0));
    let out = step(
        &mut core,
        &mut board,
        2.0,
        Input::Prompt(EngineLine::PromptHandle { handle: 1, n: 5 }),
    );
    assert_eq!(
        out,
        vec![Output::Counted { n: 5 }, Output::Send(Command::PMatch { handle: 1 })],
        "P1921: the `PMATCH` of `_meet`"
    );
    let out = step(&mut core, &mut board, 2.5, Input::ConsumerLeft);
    assert!(
        out.is_empty(),
        "P1921-P1938: no yield to land on - the close waits for the reply: {out:?}"
    );
    let out = step(
        &mut core,
        &mut board,
        3.0,
        Input::Ctl(EngineLine::Pmatch {
            handle: 1,
            entries: vec![Ok(PmatchEntry {
                matched: 0,
                held: 0,
                turn: false,
            })],
            raw: String::new(),
        }),
    );
    assert_eq!(out.len(), 2, "the reply completes the synchronous `_meet`: {out:?}");
    assert_eq!(
        out[0],
        Output::Send(Command::PFree { handle: 1 }),
        "P1436: the finally PFREEs the held prompt"
    );
    assert!(
        matches!(out[1], Output::End(End::Done { .. })),
        "P1826 with `phase = none`: a plain close, ended done: {:?}",
        out[1]
    );
    assert!(core.finished(), "the alone decision is never reached");
    assert!(
        !board.busy.iter().any(|busy| *busy),
        "no solo slot, no admission: the decision never ran"
    );
}

/// (e) Finding 2 on the admission drain: the close STOPs and drains (P1831-P1832); a `Cancel`
/// during that drain is the Event the drain's ENDING still reads - `end_run`'s phase-slot arm
/// hands the released slot to `_release_slot_when_done(cancel=cancel, wait_s=BDONE_WAIT_S)`
/// (P1852), so the drain runs to `now + 2.0` (P1257, P1341: "wait", P1240) and the background
/// free holds `cancelled` (P1248).
#[test]
fn a_cancel_during_the_admission_drain_keeps_the_releases_two_second_wait() {
    let (mut core, mut board) = admitted();
    let out = step(&mut core, &mut board, 2.5, Input::ConsumerLeft);
    assert_eq!(out, vec![Output::Send(Command::Stop)], "P1831: STOP before the drain");
    let out = step(&mut core, &mut board, 2.6, Input::Cancel); // the drain does not hear it (P1230)...
    assert!(out.is_empty(), "the drain polls on: {out:?}");
    let out = step(&mut core, &mut board, 3.0, Input::Ctl(EngineLine::parse("BADM 1 1")));
    assert_eq!(
        out,
        vec![Output::Send(Command::BStop { slot: 1 })],
        "P1833-P1834, P1852, P1200-P1203: the drained `BADM 1` releases the slot: {out:?}"
    );
    assert_eq!(board.used[1], 3.0, "P1848: the slot is stamped");
    assert_eq!(board.held[1], 0, "P1850: `_hold(slot, 0)` for the release");
    let out = step(&mut core, &mut board, 5.0, Input::Tick); // the kept cancel: 3.0 + 2.0 (P1257)
    assert_eq!(
        out.len(),
        2,
        "P1257, P1240, P1265: the `until` ends the request at the wait: {out:?}"
    );
    assert_eq!(out[0], Output::Send(Command::PFree { handle: 1 }));
    assert!(
        matches!(out[1], Output::End(End::Done { .. })),
        "P1265, P1857: the `None` ends done: {:?}",
        out[1]
    );
    assert!(board.busy[1], "P1261-P1265: the background drain holds the slot");
    let out = step(
        &mut core,
        &mut board,
        5.5,
        Input::Slot(EngineLine::parse("BDONE 1 3 stop 12.5 2 3")),
    );
    assert!(out.is_empty(), "the background frees with no second end: {out:?}");
    assert!(board.cancelled[1], "P1248: the free reads the kept Event");
    assert!(!board.busy[1], "P1250: the background free gives the slot back");
    assert!(core.finished());
}

/// (f) Finding 2 on the solo drain: the close STOPs and drains to the `DONE` (P1827-P1829);
/// the `Cancel` during the drain stays set and `end_run`'s reserved arm records it with
/// `_solo_kept(..., cancelled=cancel.is_set())` (P1843) - here: the slot's `cancelled` mark.
#[test]
fn a_cancel_during_the_solo_drain_is_recorded_by_solo_kept() {
    let mut f = facts(300.0);
    f.info.solo_any_slot = true; // INFO: a solo may take any idle slot (P1504-P1508)
    let mut board = SlotBoard::new(1);
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 8, "A"), &f, t(1.0));
    let out = step(
        &mut core,
        &mut board,
        2.0,
        Input::Prompt(EngineLine::PromptHandle { handle: 1, n: 5 }),
    );
    assert_eq!(
        out,
        vec![Output::Counted { n: 5 }, Output::Send(Command::PMatch { handle: 1 })],
        "the take answers with `_meet`'s PMATCH (P1452-1460, P1921)"
    );
    let mut out = step(
        &mut core,
        &mut board,
        2.0,
        Input::Ctl(EngineLine::Pmatch {
            handle: 1,
            entries: vec![Ok(PmatchEntry {
                matched: 0,
                held: 0,
                turn: false,
            })],
            raw: String::new(),
        }),
    );
    assert!(
        matches!(out.last(), Some(Output::Send(Command::SGen { slot: 0, .. }))),
        "alone on `solo_any_slot`: the run claims slot 0 (P1504-P1520): {out:?}"
    );
    out = step(&mut core, &mut board, 2.5, Input::ConsumerLeft);
    assert_eq!(
        out,
        vec![Output::Send(Command::Stop)],
        "P1828: STOP before the solo drain"
    );
    let out = step(&mut core, &mut board, 2.6, Input::Cancel); // stays set for P1843 (P1257's Event)
    assert!(out.is_empty(), "the drain polls on: {out:?}");
    let out = step(
        &mut core,
        &mut board,
        3.5,
        Input::Ctl(EngineLine::parse("DONE 8 8 5.0 160.0 stop")),
    );
    assert_eq!(
        out.len(),
        2,
        "P1835-P1836, P1855-P1856: the drained `DONE` carries the run and ends: {out:?}"
    );
    assert_eq!(out[0], Output::Send(Command::PFree { handle: 1 }));
    assert!(
        matches!(out[1], Output::End(End::Done { .. })),
        "the drained `DONE` ends done: {:?}",
        out[1]
    );
    assert!(core.finished());
    assert!(board.cancelled[0], "P1843: `_solo_kept` records the kept Event");
    assert_eq!(board.held[0], 0, "P1875-P1881: no token came, the hold counts 0");
    assert_eq!(board.used[0], 3.5, "P1843: `_solo_kept` stamps the slot");
    assert!(!board.busy[0], "P1845: the finally frees `reserved`");
}
