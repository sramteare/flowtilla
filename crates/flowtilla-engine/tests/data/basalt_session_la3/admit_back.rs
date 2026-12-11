//! The tail of the claim (`batch_admit.rs`, P1633-1659, run 5a2): the request that waited
//! for its slot takes the control lines again (P1633-1642), the read that gave way re-asks
//! behind the waiting line (P1643-1659), and both reach the admission send (P1660+) with
//! the lines held and the slot claimed.  The engine's generation is not modelled (run 4
//! report): `slot_gen != born` never holds, so neither re-pick has code.

use flowtilla_engine::basalt::session::batch::BatchCore;
use flowtilla_engine::basalt::session::{Core, End, Input, Output, SessionError, SlotBoard, TakeResult, WaitTicket};
use flowtilla_engine::basalt::wire::{Command, EngineLine};

use super::admit::{badm_done, bgen, pmatch, prompt_and_match, spec_in, step};
use super::support::{facts, t};

#[test]
fn the_claim_after_the_slot_wait_takes_the_lines_again_and_sends() {
    // P1633-1638: the wait gave the lines back (P1619); the wake's claim takes them again
    // through the waiting line (`after_epoch` is `None` here, P1634-1637) and attaches
    // `match=slot_gen != born` false (P1638): no re-`_meet` (P1459), even though the other
    // session's hold moved the slot's epoch.  P1643 false: nothing gave way - straight to
    // the admission send (P1660+).
    let mut board = SlotBoard::new(1);
    board.busy[0] = true; // another session runs in the only slot
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 1, "A"), &facts(300.0), t(1.0));
    let out = prompt_and_match(&mut core, &mut board, 2.0);
    assert_eq!(
        out,
        vec![
            Output::Counted { n: 5, max_new: None },
            Output::Send(Command::PMatch { handle: 1 })
        ]
    );
    assert!(!core.finished(), "P1622: waiting for the free slot");
    assert!(board.ctl_free, "P1619: the wait gave the lines back");
    board.busy[0] = false; // the other session ends...
    board.hold(0, 0, false); // ... and its slot's epoch moved - still no re-`_meet` (P1459)
    let out = step(&mut core, &mut board, 3.0, Input::BoardChanged);
    assert_eq!(
        out,
        vec![bgen(0, 1, false)],
        "P1633-1638, P1643, P1660+: the claim without the lines takes them again and falls          through the un-matching attach to the send"
    );
    assert!(!core.finished());
    assert!(!board.ctl_free, "P1637: the lines are held again");
    assert_eq!(board.ctl_holder.as_deref(), Some("A"));
    assert_eq!(board.admitting, 1, "P1379: the take counts as admitting");
    assert_eq!(board.waiting, 0, "the take spent the waiting-line ticket");
    assert_eq!(
        board.owner[0].as_deref(),
        Some("A"),
        "P1608: the claim stands while the lines are re-taken"
    );
    assert!(board.busy[0]);
    assert!(!core.finished(), "P1687: the admission read is open");
    let out = badm_done(&mut core, &mut board, 3.0);
    assert_eq!(
        out[0],
        Output::Send(Command::PFree { handle: 1 }), // the finally's PFREE (P1436-1441)
    );
    assert!(
        matches!(out[1], Output::End(End::Done { .. })),
        "P1742-1744: `BADM 0` ends done"
    );
    assert!(core.finished());
    assert!(!board.busy[0], "P1863-1865: the end frees the claimed slot");
    assert!(board.ctl_free, "P1861: the finally gave the lines back");
    assert_eq!(board.admitting, 0, "P1390-1394: `_release_control` drops `admitting`");
    assert!(board.admission.room_empty(), "P1738: the place is given back");
}

/// A solo read that has just given way: the prompt, the alone decision's `GEN` (P1510),
/// the sight that moves it (a session in slot 0, a much shorter `B` and `C` waiting,
/// P1536-1548) and the `BYIELD 1` into the free slot.  The line tickets of `B` and `C`
/// come along.
fn solo_to_byield() -> (BatchCore, SlotBoard, WaitTicket, WaitTicket) {
    let mut board = SlotBoard::new(3);
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 8, "A"), &facts(300.0), t(1.0));
    step(
        &mut core,
        &mut board,
        2.0,
        Input::Prompt(EngineLine::PromptHandle { handle: 1, n: 5 }),
    );
    pmatch(&mut core, &mut board, 2.0, vec![(0, 0), (0, 0), (0, 0)]); // P1510: the solo head went out
                                                                      // the engine task: a third session takes slot 0 and two requests wait for the lines,
                                                                      // one much shorter - the sight that moves the read to give way (P1536-1548).
    board.busy[0] = true;
    let b = board.enter_waiting(Some("B".to_string()), 2);
    let c = board.enter_waiting(Some("C".to_string()), 4);
    let out = step(&mut core, &mut board, 12.5, Input::Tick);
    assert_eq!(
        out,
        vec![Output::Send(Command::BYield { slot: 1 }), Output::Heartbeat],
        "P1536-1548: the heartbeat gives way into the free slot"
    );
    (core, board, b, c)
}

/// The read of [`solo_to_byield`] handed its slot by DONE (P1560-1562) and re-asking for
/// the lines: the give-way body ran and `C` holds the line off it.  The ticket of `C`
/// waits on the control line beside it.
fn gave_way_re_asking() -> (BatchCore, SlotBoard, WaitTicket) {
    let (mut core, mut board, b, c) = solo_to_byield();
    board.leave_waiting(b); // the shorter one is admitted elsewhere: the line keeps only `C`
    step(
        &mut core,
        &mut board,
        13.0,
        Input::Ctl(EngineLine::parse("YIELDED 1 40")),
    );
    let out = step(
        &mut core,
        &mut board,
        14.0,
        Input::Ctl(EngineLine::parse("DONE 8 8 5.0 160.0 stop")),
    );
    assert!(
        out.is_empty(),
        "P1650-1652: released at the current `ctl_epoch`, the re-ask waits behind `C` - got {out:?}"
    );
    (core, board, c)
}

#[test]
fn a_read_that_gave_way_re_asks_behind_the_waiting_line() {
    // P1643-1659 over the handed-off slot: `_hold(slot, yielded[1])` and the note
    // (P1644-1645), `yielded` spent and counted (P1646-1647), the lines released (P1648-1649)
    // and taken again only past the `ctl_epoch` read at the release (P1650-1652); the
    // `attach(match=False)` (P1656) sends no `PMATCH` and the send goes out (P1660+).
    let (mut core, mut board, c) = gave_way_re_asking();
    assert_eq!(
        board.held[1], 40,
        "P1644: `_hold(slot, yielded[1])` puts the parked read back"
    );
    assert_eq!(board.epoch[1], 1, "P1644: `_hold` moves the slot's epoch");
    assert_eq!(core.yields(), 1, "P1647: the give-way is counted");
    assert!(board.ctl_free, "P1648-1649: the lines went back");
    assert!(!core.finished(), "P1652: waiting past the released epoch");
    assert_eq!(board.waiting, 2, "our re-ask and `C` wait on the line");
    assert_eq!(
        board.try_take(c, None, true),
        TakeResult::Taken,
        "P1643: the waiting request goes first"
    );
    board.release_control(); // `C` is done with the lines
    board.busy[2] = true;
    board.hold(2, 2, false); // `C`'s run moved slot 2's epoch - still no re-`_meet` (P1459)
    let out = step(&mut core, &mut board, 15.0, Input::BoardChanged);
    assert_eq!(
        out,
        vec![bgen(1, 8, false)],
        "P1652-1656, P1660+: past the released epoch the take comes and the send goes out"
    );
    let out = badm_done(&mut core, &mut board, 15.0);
    assert_eq!(
        out[0],
        Output::Send(Command::PFree { handle: 1 }),
        "the finally's PFREE (P1436-1441)"
    );
    assert!(
        matches!(out[1], Output::End(End::Done { .. })),
        "P1742-1744: `BADM 0` ends done"
    );
    assert!(core.finished());
    assert!(!board.busy[1], "P1863-1865: the end frees the handed-off slot");
    assert_eq!(
        board.owner[1].as_deref(),
        Some("A"),
        "P1560: the run continued in its reserved slot"
    );
    assert_eq!(board.admission.len(), 0, "P1735-1736: no ticket, nothing to give back");
    assert!(
        board.admission.room_empty(),
        "P1738, 5287794: the `finally` gives the place back"
    );
}

#[test]
fn a_cancel_while_re_taking_control_after_the_give_way_frees_the_slot() {
    // The re-ask waits (P1652); the cancel lands in the take's wait: no take comes (others
    // wait on the line), so the loop's cancel check leaves the line and `return False`
    // (P1373-1374) through the ends' housekeeping - the part B `finally` gives the place
    // back (P1734-1739) and the end frees the handed-off slot (P1863-1865).
    let (mut core, mut board, _c) = gave_way_re_asking();
    let out = step(&mut core, &mut board, 15.0, Input::Cancel);
    assert_eq!(out.len(), 2, "the end's housekeeping: {out:?}");
    assert_eq!(
        out[0],
        Output::Send(Command::PFree { handle: 1 }),
        "the finally PFREEs the held prompt (P1436)"
    );
    assert!(
        matches!(out[1], Output::End(End::Done { .. })),
        "a plain `return` is an end, not an error: {out:?}"
    );
    assert!(core.finished());
    assert!(!board.busy[1], "P1863-1865: the end frees the handed-off slot");
    assert_eq!(board.owner[1].as_deref(), Some("A"));
    assert_eq!(board.held[1], 40, "P1644: the give-way's hold stands");
    assert_eq!(board.waiting, 1, "our re-ask left the line - only `C` is left");
    assert!(board.admission.room_empty(), "P1738: the place is given back");
}

#[test]
fn the_give_way_holds_the_slot_with_the_default_cancelled_mark() {
    // P1644: `self._hold(slot, self._yielded[1])` passes no `cancelled` - `_hold`'s keyword
    // default `cancelled=False` (P1867-1873) applies.  The cancel arrives between the
    // `BYIELD` and the `DONE`, yet the after-DONE handoff (P1560-1562) still gives way and
    // re-holds the parked read, and the slot's cancelled mark stays as Python leaves it.
    // `C` still holds the line, so the re-ask is blocked: the parked read's hold stays
    // observable, and the remembered cancel ends the blocked take (P1373-1374).
    let (mut core, mut board, b, _c) = solo_to_byield();
    step(&mut core, &mut board, 12.6, Input::Cancel); // stored: the read goes on to its DONE
    board.leave_waiting(b); // `B` is admitted elsewhere: the line keeps only `C`
    step(
        &mut core,
        &mut board,
        13.0,
        Input::Ctl(EngineLine::parse("YIELDED 1 40")),
    );
    let out = step(
        &mut core,
        &mut board,
        14.0,
        Input::Ctl(EngineLine::parse("DONE 8 8 5.0 160.0 stop")),
    );
    assert_eq!(board.held[1], 40, "P1644: the give-way still `_hold`s the parked read");
    assert_eq!(board.epoch[1], 1, "P1644: the hold moved the epoch");
    assert!(
        !board.cancelled[1],
        "P1644, P1867-1873: `_hold` takes no `cancelled` - the keyword default false applies"
    );
    assert_eq!(
        out[0],
        Output::Send(Command::PFree { handle: 1 }),
        "the finally PFREEs the held prompt (P1436)"
    );
    assert!(
        matches!(out[1], Output::End(End::Done { .. })),
        "P1373-1374: the blocked take ends into the remembered cancel: {out:?}"
    );
    assert!(core.finished());
}

#[test]
fn the_free_take_wins_before_the_remembered_cancel() {
    // P1359-1369: the lines come before the flags.  The cancel between the `BYIELD` and the
    // `DONE` is remembered, but with nobody left on the line the re-ask has the turn
    // (P1359-1360) and takes the free lines before the loop ever looks at the cancel
    // (P1373-1374 checks it only after a turn that did not take); the `attach(match=False)`
    // (P1656) sends no `PMATCH` and the admission send follows (P1660+) - its
    // `_hold(slot, 0)` (P1675) overwrites the give-way's parked-read hold.
    let (mut core, mut board, b, c) = solo_to_byield();
    step(&mut core, &mut board, 12.6, Input::Cancel); // stored: the read goes on to its DONE
    board.leave_waiting(b); // the line empties behind the re-ask
    board.leave_waiting(c);
    step(
        &mut core,
        &mut board,
        13.0,
        Input::Ctl(EngineLine::parse("YIELDED 1 40")),
    );
    let out = step(
        &mut core,
        &mut board,
        14.0,
        Input::Ctl(EngineLine::parse("DONE 8 8 5.0 160.0 stop")),
    );
    assert_eq!(
        out,
        vec![bgen(1, 8, false)],
        "P1643-1656, P1660+: the take went on and the send followed"
    );
    assert!(
        !core.finished(),
        "the cancel is remembered but the take went on (P1359-1369)"
    );
    assert!(!board.ctl_free, "the lines are held again");
    assert_eq!(board.ctl_holder.as_deref(), Some("A"));
    assert_eq!(board.waiting, 0, "the re-ask spent its waiting-line ticket");
    assert_eq!(board.admitting, 1, "P1383-1386: the take counts as admitting");
    assert_eq!(
        board.held[1], 0,
        "P1675: the send's `_hold(slot, 0)` overwrites the parked 40"
    );
    assert_eq!(board.epoch[1], 2, "P1644 then P1675: both holds moved the epoch");
}

#[test]
fn a_core_that_never_took_the_lines_leaves_the_holders_take_at_its_end() {
    // `release_lines` frees only what its core took: core B never holds the lines, so its
    // end through `end_run`'s release (P1355-1357, reached through the public `Core::step`)
    // leaves core A's take intact - `SlotBoard::release_control` itself would free it, being
    // unconditional as Python's is (P1389-1393).
    let mut board = SlotBoard::new(1);
    let (mut a, _start) = BatchCore::start(&spec_in("hello", 8, "A"), &facts(300.0), t(1.0));
    step(
        &mut a,
        &mut board,
        2.0,
        Input::Prompt(EngineLine::PromptHandle { handle: 1, n: 5 }),
    );
    assert!(!board.ctl_free, "A took the free lines (P1480)");
    assert_eq!(board.ctl_holder.as_deref(), Some("A"));
    let (mut b, _start) = BatchCore::start(&spec_in("hello", 8, "B"), &facts(300.0), t(2.0));
    step(
        &mut b,
        &mut board,
        3.0,
        Input::Prompt(EngineLine::PromptHandle { handle: 1, n: 5 }),
    );
    assert!(!b.finished(), "B waits: A holds the lines");
    assert!(!board.ctl_free, "waiting changes nothing: A still holds");
    let out = step(&mut b, &mut board, 4.0, Input::Eof);
    assert!(
        matches!(out.as_slice(), [Output::End(End::Error(SessionError::Died))]),
        "P1355-1357: B's take loop sees the engine die: {out:?}"
    );
    assert!(b.finished());
    assert!(!board.ctl_free, "B never held the lines: A's take stands");
    assert_eq!(board.ctl_holder.as_deref(), Some("A"), "B freed nothing of A's");
    assert_eq!(board.admitting, 1, "P1390: B's end drops no admitting it never raised");
}

#[test]
fn when_it_is_not_the_turn_the_cancel_check_ends_the_re_ask() {
    // Same give-way re-ask, but `B` and `C` still wait on the line: `after_epoch` was read
    // at the release (P1650-1651) and nothing moved the epoch past it, so `waiting > 1`
    // gives no turn (P1359-1360) and no take comes; only then the loop's cancel check ends
    // the request (P1370-1374): `return False` through the ends' housekeeping.
    let (mut core, mut board, _b, _c) = solo_to_byield();
    step(&mut core, &mut board, 12.6, Input::Cancel); // stored: the read goes on to its DONE
    step(
        &mut core,
        &mut board,
        13.0,
        Input::Ctl(EngineLine::parse("YIELDED 1 40")),
    );
    let out = step(
        &mut core,
        &mut board,
        14.0,
        Input::Ctl(EngineLine::parse("DONE 8 8 5.0 160.0 stop")),
    );
    assert_eq!(board.held[1], 40, "P1644: the give-way still `_hold`s the parked read");
    assert_eq!(board.epoch[1], 1, "P1644: the hold moved the epoch");
    assert_eq!(
        out.len(),
        2,
        "the cancel's `return False` ends through the housekeeping: {out:?}"
    );
    assert_eq!(
        out[0],
        Output::Send(Command::PFree { handle: 1 }),
        "the finally PFREEs the held prompt (P1436)"
    );
    assert!(
        matches!(out[1], Output::End(End::Done { .. })),
        "P1373-1374: no turn (P1359-1360), so the cancel check lands: {out:?}"
    );
    assert!(core.finished());
    assert!(board.ctl_free, "P1648-1649: the lines stayed free from the give-way on");
    assert!(!board.busy[1], "P1863-1865: the end frees the handed-off slot");
    assert_eq!(board.waiting, 2, "ours left the line - `B` and `C` still wait on it");
}
