//! The slot wait of batch part B (`batch_admit.rs`, P1586-1630, run 5a): the ticket, the
//! wait, the claim and the refresh.  The claim's `break` lands on the claim's tail
//! (P1633-1659, `admit_back`); its end is still the placeholder: an `Engine` error naming
//! run 5b through the ends' housekeeping.

use flowtilla_engine::basalt::session::batch::BatchCore;
use flowtilla_engine::basalt::session::{Core, End, Input, Output, Prompt, SessionError, SessionSpec, SlotBoard};
use flowtilla_engine::basalt::wire::{Command, EngineLine};

use super::support::{bytes_ids, facts, t};

/// The placeholder's words (`batch_admit`'s `send_admission`).
pub(super) const RUN_5B: &str = "the batch admission send is not ported yet (LA3 run 5b)";

/// One request of a named conversation: the claim binds the slot's owner.  `max_new` 1 leaves
/// nothing to run, so the alone decision hands straight to `continue_in_slot` (P1491-1508) -
/// part B without a solo run in the way.
pub(super) fn spec_in(text: &str, max_new: i64, session: &str) -> SessionSpec {
    SessionSpec {
        prompt: Prompt::Ids(bytes_ids(text)),
        max_new,
        keys: String::new(),
        embeddings: None,
        session: Some(session.to_string()),
        pin_session: false,
    }
}

pub(super) fn step(core: &mut BatchCore, board: &mut SlotBoard, now: f64, input: Input) -> Vec<Output> {
    let mut out = Vec::new();
    core.step(t(now), input, board, &mut out);
    out
}

/// The `PROMPT` answer and the `PMATCH` reply.  The control lines are free, so the first
/// step's take runs (P1481) and sends the `PMATCH` (P1452-1460); the second lands the core
/// in the slot wait - or, with a free slot and an unopposed ticket, ends it at the
/// placeholder.
pub(super) fn prompt_and_match(core: &mut BatchCore, board: &mut SlotBoard, now: f64) -> Vec<Output> {
    let mut out = step(
        core,
        board,
        now,
        Input::Prompt(EngineLine::PromptHandle { handle: 1, n: 5 }),
    );
    out.extend(pmatch(core, board, now, vec![(0, 0)]));
    out
}

/// The `PMATCH` reply: one `match:held` pair per slot, as `apply_pmatch` demands.
pub(super) fn pmatch(core: &mut BatchCore, board: &mut SlotBoard, now: f64, pairs: Vec<(i64, i64)>) -> Vec<Output> {
    step(
        core,
        board,
        now,
        Input::Ctl(EngineLine::Pmatch {
            handle: 1,
            pairs: Some(pairs),
        }),
    )
}

pub(super) fn ended_5b(out: &[Output]) -> bool {
    out.iter().any(|o| {
        o == &Output::End(End::Error(SessionError::Engine {
            message: RUN_5B.to_string(),
            raw: RUN_5B.to_string(),
        }))
    })
}

#[test]
fn a_free_slot_with_the_tickets_turn_is_claimed_and_freed_at_the_run_5b_end() {
    // P1597-1612: the ask, the ticket, the pick, the oldest ticket's claim; P1613 reaches the
    // placeholder send; P1863-1866: the end stamps the claimed slot and frees it.
    let mut board = SlotBoard::new(1);
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 1, "A"), &facts(300.0), t(1.0));
    let out = prompt_and_match(&mut core, &mut board, 2.0);
    assert_eq!(
        out,
        vec![
            Output::Send(Command::PMatch { handle: 1 }),
            Output::Send(Command::PFree { handle: 1 }), // the finally's PFREE (P1436-1441)
            Output::End(End::Error(SessionError::Engine {
                message: RUN_5B.to_string(),
                raw: RUN_5B.to_string(),
            })),
        ],
        "P1612-1613: the claim breaks straight to the admission send, and the unported send names run 5b"
    );
    assert!(core.finished());
    assert_eq!(board.owner[0].as_deref(), Some("A"), "P1608: the claim binds the slot");
    assert!(
        !board.busy[0],
        "P1865-1866: the end frees the claimed slot (P1607 took it busy)"
    );
    assert_eq!(board.used[0], 2.0, "P1864: the end stamps `slot_used` - the claim ran");
    assert_eq!(board.admission.len(), 0, "P1610-1611: the claim left the ticket");
    assert!(
        board.ctl_free,
        "P1861: the finally gave the control lines back (the claim still held them)"
    );
    assert_eq!(board.admitting, 0, "P1390-1394: `_release_control` drops `admitting`");
}

#[test]
fn no_free_slot_releases_the_lines_and_a_board_change_after_the_other_frees_claims() {
    // P1614-1622: no claim, the lines go back (P1616-1617), the ticket waits (P1599); the
    // wake's turn (P1603-1612) claims the slot the other session left.
    let mut board = SlotBoard::new(1);
    board.busy[0] = true; // the engine task: another session runs in the only slot
    board.owner[0] = Some("B".to_string());
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 1, "A"), &facts(300.0), t(1.0));
    let out = prompt_and_match(&mut core, &mut board, 2.0);
    assert_eq!(out, vec![Output::Send(Command::PMatch { handle: 1 })]);
    assert!(!core.finished(), "P1622: waiting for the free slot");
    assert!(
        board.ctl_free,
        "P1619: the wait never holds the control lines (P1616-1617); the raw release leaves the holder name for the next take"
    );
    assert_eq!(board.admitting, 0, "P1618: the wait drops the admitting count");
    assert_eq!(
        board.admission.len(),
        1,
        "P1599: the ticket waits in the free-slot line"
    );
    board.busy[0] = false; // the other session's run ends (the engine task's move)
    board.owner[0] = None;
    let out = step(&mut core, &mut board, 3.0, Input::BoardChanged);
    assert!(ended_5b(&out), "the wake's turn reaches the placeholder send");
    assert_eq!(
        board.owner[0].as_deref(),
        Some("A"),
        "P1608: one slot, one owner - B's old binding is dropped"
    );
    assert!(!board.busy[0], "P1865-1866: freed with the placeholder end");
    assert_eq!(board.admission.len(), 0, "P1610: the claim left the ticket");
    assert!(core.finished());
}

#[test]
fn a_ticket_whose_turn_has_not_come_does_not_claim() {
    // P1605-1606: the claim needs `may_go` - the oldest ticket may take a free slot
    // (slots.py:39-41) - even with the slot free and the ticket held.
    let mut board = SlotBoard::new(1);
    let older = board.admission.join(); // an older request waits before ours
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 1, "A"), &facts(300.0), t(1.0));
    let out = prompt_and_match(&mut core, &mut board, 2.0);
    assert_eq!(out, vec![Output::Send(Command::PMatch { handle: 1 })]);
    assert!(!core.finished(), "no claim without the turn");
    assert!(board.busy.iter().all(|busy| !busy), "P1607: no slot taken");
    assert_eq!(board.admission.len(), 2, "both tickets wait, the older first");
    assert!(board.ctl_free, "P1619: the turn gave the lines back for the wait");
    board.admission.leave(older); // the older one goes: the turn comes
    let out = step(&mut core, &mut board, 3.0, Input::BoardChanged);
    assert!(ended_5b(&out), "P1605-1606: with the turn it claims");
    assert_eq!(board.owner[0].as_deref(), Some("A"));
    assert!(core.finished());
}

/// Another request takes a later place in the KV-room line and is refused, so the core's next
/// ask joins the line beside it (slots.py:48-64).  The core's own `place` (P1489) is the
/// earlier arrival, so its ask stays entitled and the ticket is kept.
fn other_waits_for_room(board: &mut SlotBoard) -> u64 {
    let other = board.admission.arrive();
    board.admission.room_refused(other, 0);
    other
}

#[test]
fn a_cancel_wakes_the_wait_and_gives_the_ticket_and_the_place_back() {
    // P1623-1625: the wait wakes into the cancel and returns; the part B `finally`
    // (P1734-1739) gives the ticket and the place back on every way out of the wait.
    let mut board = SlotBoard::new(1);
    board.busy[0] = true; // another session holds the only slot
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 1, "A"), &facts(300.0), t(1.0));
    let out = prompt_and_match(&mut core, &mut board, 2.0);
    assert_eq!(out, vec![Output::Send(Command::PMatch { handle: 1 })]);
    assert!(!core.finished());
    assert_eq!(board.admission.len(), 1, "P1599: the ticket waits");
    assert!(
        board.admission.room_empty(),
        "the ask came while nobody waited for room"
    );
    let other = other_waits_for_room(&mut board);
    step(&mut core, &mut board, 2.5, Input::BoardChanged); // P1597-1602: the ask, the ticket kept
    assert!(!core.finished());
    assert_eq!(board.admission.len(), 1, "the entitlement stands: the ticket is kept");
    assert!(
        !board.admission.room_empty(),
        "P1597: the ask took our place in the room line"
    );
    board.admission.room_leave(other); // the other request is admitted and quits the line
    board.busy[0] = false; // the other session's run ends
    step(&mut core, &mut board, 3.0, Input::Cancel);
    assert!(
        !core.finished(),
        "P1622-1623: Python reads the cancel where the wait ENDS, not at the signal"
    );
    let out = step(&mut core, &mut board, 4.0, Input::Tick);
    assert_eq!(
        out.len(),
        2,
        "P1623-1625: the cancel `return` ends through the housekeeping"
    );
    assert_eq!(
        out[0],
        Output::Send(Command::PFree { handle: 1 }),
        "the finally PFREEs the held prompt (P1436)"
    );
    assert!(
        matches!(out[1], Output::End(End::Done { .. })),
        "a plain return is an end, not an error"
    );
    assert!(core.finished());
    assert_eq!(
        board.admission.len(),
        0,
        "P1735-1736: the `finally` gives the ticket back"
    );
    assert!(
        board.admission.room_empty(),
        "P1738: and the `finally` gives the place back (the other request left of its own)"
    );
    assert!(board.busy.iter().all(|busy| !busy), "no slot was ever claimed");
    assert!(board.ctl_free, "the wait never held the lines (P1616-1617)");
}

#[test]
fn an_eof_during_the_wait_gives_the_ticket_and_the_place_back() {
    // P1734-1739: EVERY way out of the part B try runs the `finally` - also the engine
    // death the glue ends with: the free-slot line and the room line both lose the request.
    let mut board = SlotBoard::new(1);
    board.busy[0] = true;
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 1, "A"), &facts(300.0), t(1.0));
    let _ = prompt_and_match(&mut core, &mut board, 2.0);
    assert_eq!(board.admission.len(), 1, "P1599: the ticket waits");
    let other = other_waits_for_room(&mut board);
    step(&mut core, &mut board, 2.5, Input::BoardChanged);
    assert!(
        !board.admission.room_empty(),
        "P1597: the ask took our place in the room line"
    );
    board.admission.room_leave(other); // the other request quits: ours is all the line holds
    let out = step(&mut core, &mut board, 3.0, Input::Eof);
    assert_eq!(
        out,
        vec![Output::End(End::Error(SessionError::Died))],
        "the dead engine gets no PFREE (P1436's `alive()`), but the `finally` still runs"
    );
    assert!(core.finished());
    assert_eq!(board.admission.len(), 0, "P1735-1736: the ticket is given back");
    assert!(board.admission.room_empty(), "P1738: the place is given back");
}

#[test]
fn the_run_5b_placeholder_end_gives_the_ticket_and_the_place_back() {
    // P1734-1739 on the placeholder end: the claim already left the ticket (P1610) and the
    // `finally` finds nothing there, and it gives the waited-on place back.
    let mut board = SlotBoard::new(1);
    board.busy[0] = true;
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 1, "A"), &facts(300.0), t(1.0));
    let _ = prompt_and_match(&mut core, &mut board, 2.0);
    let other = other_waits_for_room(&mut board);
    step(&mut core, &mut board, 2.5, Input::BoardChanged); // the place joins the room line
    assert!(!board.admission.room_empty());
    board.admission.room_leave(other); // the other request is admitted
    board.busy[0] = false; // the slot frees; the wake's turn claims it
    let out = step(&mut core, &mut board, 3.0, Input::BoardChanged);
    assert!(ended_5b(&out));
    assert_eq!(
        board.admission.len(),
        0,
        "P1610 left the ticket at the claim, and P1735-1736 leaves nothing behind"
    );
    assert!(board.admission.room_empty(), "P1738: the place is given back");
    assert_eq!(board.owner[0].as_deref(), Some("A"));
}

#[test]
fn a_solo_finish_never_gives_back_a_place_it_never_took() {
    // P1734-1739 wraps the part B try only: a request that finishes its solo run never
    // enters part B, and its `finally` never runs - the room line is untouched.
    let mut board = SlotBoard::new(1);
    // Two earlier arrivals: this request's `place` (P1489) will be the number 2. Seed the
    // room line with a waiter UNDER that same number: if the solo end wrongly ran the
    // part B `finally`, its `room_leave(place)` would take that waiter away.
    let _first = board.admission.arrive();
    let _second = board.admission.arrive();
    board.admission.room_refused(2, 0);
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 8, "A"), &facts(300.0), t(1.0));
    step(
        &mut core,
        &mut board,
        2.0,
        Input::Prompt(EngineLine::parse("PROMPT 1 5")),
    );
    step(
        &mut core,
        &mut board,
        2.0,
        Input::Ctl(EngineLine::parse("PMATCH 1 0:0")),
    );
    // alone on the idle engine (no solo slot without `solo_any_slot`): the GEN ran; a `stop`
    // finish ends the request here (P1571-1576) - part B is never reached.
    let out = step(
        &mut core,
        &mut board,
        3.0,
        Input::Ctl(EngineLine::parse("DONE 8 8 5.0 160.0 stop")),
    );
    assert!(
        matches!(out.last(), Some(Output::End(End::Done { .. }))),
        "a stop finish ends the run: {out:?}"
    );
    assert!(core.finished());
    assert_eq!(board.admission.len(), 0, "no ticket was ever taken");
    assert!(
        !board.admission.room_empty(),
        "P1734-1739 never ran: the solo end does not `room_leave` the place"
    );
}

#[test]
fn a_moved_epoch_on_an_idle_held_slot_sends_the_core_attaching_again() {
    // P1591-1595: an idle slot this request holds whose epoch moved makes a refresh;
    // P1626-1630: the refresh takes the lines again and re-attaches (the `PMATCH` goes out);
    // P1632: the reply loops to the wait's top, whose next turn claims (P1603-1612).
    let mut board = SlotBoard::new(1);
    board.busy[0] = true; // another session runs in the only slot
    board.hold(0, 3, false); // the slot's conversation: the epoch the PMATCH snapshot reads (P1456-1458)
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 1, "A"), &facts(300.0), t(1.0));
    let out = prompt_and_match(&mut core, &mut board, 2.0);
    assert_eq!(out, vec![Output::Send(Command::PMatch { handle: 1 })]);
    assert!(!core.finished(), "the slot is busy: the request waits with its ticket");
    board.busy[0] = false; // the other session ends: idle...
    board.hold(0, 7, false); // ... holding 7 tokens at a MOVED epoch (P1867-1873)
    let out = step(&mut core, &mut board, 3.0, Input::BoardChanged);
    assert_eq!(
        out,
        vec![Output::Send(Command::PMatch { handle: 1 })],
        "P1591-1630: what the slots cover is stale - the core takes the lines again and attaches"
    );
    let out = step(
        &mut core,
        &mut board,
        4.0,
        Input::Ctl(EngineLine::Pmatch {
            handle: 1,
            pairs: Some(vec![(0, 7)]),
        }),
    );
    assert!(ended_5b(&out), "P1632: the reply loops to the top, whose turn claims");
    assert_eq!(board.owner[0].as_deref(), Some("A"), "the loop's claim binds the slot");
    assert!(!board.busy[0], "P1865-1866: freed with the placeholder end");
    assert!(core.finished());
}
