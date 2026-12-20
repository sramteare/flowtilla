//! The admission send and its control read (`batch_admit_send.rs`, P1659-1744, run 5b1):
//! the `BGEN` text with the room clamp and the hold, the room refusal, the `BADM` and `BWAIT`
//! endings with their retries, and `ask_yield` - once per admission, never at `YIELDS_MAX`.

use flowtilla_engine::basalt::session::batch::BatchCore;
use flowtilla_engine::basalt::session::{Core, End, Input, Output, SessionError, SlotBoard};
use flowtilla_engine::basalt::wire::{Command, EngineLine, Ids};

use super::admit::{badm_done, bgen, pmatch, prompt_and_match, spec_in, step};
use super::support::{facts, t};

/// One solo run parked by a `BYIELD`, its read handed to the continuation (P1560-1562) and
/// re-asking behind the waiting line (P1643-1652); when the line frees, the re-take falls
/// through (P1655 `attach(match=False)`, P1660+) to the admission send: slot 1,
/// `left = min(8, room)` (P1667).
fn admit_read_after_one_give_way() -> (BatchCore, SlotBoard) {
    let mut board = SlotBoard::new(3);
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 8, "A"), &facts(300.0), t(1.0));
    step(
        &mut core,
        &mut board,
        2.0,
        Input::Prompt(EngineLine::PromptHandle { handle: 1, n: 5 }),
    );
    pmatch(&mut core, &mut board, 2.0, vec![(0, 0), (0, 0), (0, 0)]);
    board.busy[0] = true; // a session in slot 0, two shorter requests waiting: the give-way sight
    let b = board.enter_waiting(Some("B".to_string()), 2);
    let c = board.enter_waiting(Some("C".to_string()), 4);
    step(&mut core, &mut board, 12.5, Input::Tick); // P1536-1548: the `BYIELD 1`
    step(
        &mut core,
        &mut board,
        13.0,
        Input::Ctl(EngineLine::parse("YIELDED 1 40")),
    );
    step(
        &mut core,
        &mut board,
        14.0,
        Input::Ctl(EngineLine::parse("DONE 8 8 5.0 160.0 stop")),
    ); // P1560: the handoff, and P1643-1652 re-ask behind B and C
    assert_eq!(core.yields(), 1, "P1647: the give-way counted");
    board.leave_waiting(b); // the waiting line empties behind the re-ask
    board.leave_waiting(c);
    let out = step(&mut core, &mut board, 15.0, Input::BoardChanged);
    assert_eq!(
        out,
        vec![bgen(1, 8, false)],
        "P1655-1656, P1660+: the re-take falls through to the admission send"
    );
    (core, board)
}

#[test]
fn the_bgen_names_the_slot_the_clamped_room_and_the_empty_hold() {
    // P1660-1675: `slot_ctx` 30 leaves `room = 30 - 5 - 8` (P77), so P1667 sends
    // `left = min(100, 17)`; P1671 sends `more=1` only with another waiting request; P1675's
    // `_hold(slot, 0)` overwrites the slot: held 0 and the epoch moved (P1869-1870).
    let with_waiting = |more: bool, waiting: bool| {
        let mut board = SlotBoard::new(2);
        board.busy[0] = true; // no free solo sight (P1499-1503); the claim takes slot 1
        if waiting {
            board.enter_waiting(Some("B".to_string()), 3); // P1671: `self.waiting > 0`
        }
        let mut facts_ctx = facts(300.0);
        facts_ctx.slot_context = Some(30);
        let (mut core, _start) = BatchCore::start(&spec_in("hello", 100, "A"), &facts_ctx, t(1.0));
        let out = prompt_and_match(&mut core, &mut board, 2.0);
        assert_eq!(
            out,
            vec![
                Output::Counted { n: 5 },
                Output::Send(Command::PMatch { handle: 1 }),
                bgen(1, 17, more), // the free slot is claimed in the reply's step (P1603-1612)
            ],
            "P1667, P1672-1674"
        );
        assert_eq!(board.held[1], 0, "P1675: `_hold(slot, 0)`");
        assert_eq!(board.epoch[1], 1, "P1870: `_hold` moves the slot's epoch");
        assert!(!core.finished(), "P1687: the admission read is open");
    };
    with_waiting(false, false); // P1671: nobody waits - no `more=1`
    with_waiting(true, true); // P1671: ` more=1` beside the other waiter
}

#[test]
fn a_refused_room_ends_the_request_with_the_tokens_it_has() {
    // P1661-1666: `room = 13 - 5 - 8` refuses.  With nothing out the request raises
    // `room_error(size(), slot_ctx)` (prompt.py:16-20); with tokens out P1663-1665 carries
    // the run and returns done instead.
    let mut board = SlotBoard::new(1);
    board.enter_waiting(Some("B".to_string()), 3); // not alone: no solo head (P1499-1503)
    let mut facts_ctx = facts(300.0);
    facts_ctx.slot_context = Some(13);
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 5, "A"), &facts_ctx, t(1.0));
    let out = prompt_and_match(&mut core, &mut board, 2.0);
    assert_eq!(
        out,
        vec![
            Output::Counted { n: 5 },
            Output::Send(Command::PMatch { handle: 1 }),
            Output::Send(Command::PFree { handle: 1 }), // the finally's PFREE (P1436-1441)
            Output::End(End::Error(SessionError::ContextOverflow {
                prompt: 5,
                context: 13,
                max_new: None,
                message: flowtilla_engine::basalt::session::text_prompt::room_error_text(5, 13),
                raw: flowtilla_engine::basalt::session::text_prompt::room_error_text(5, 13),
            })),
        ],
        "P1666: with nothing out the room itself refused the request"
    );
    assert!(!board.busy[0], "P1863-1865: the end frees the claimed slot");

    // The same refusal with tokens: a solo run reads two, ends on `eos` with `left` still
    // over (P1571-1577), continues (P1583) - and `out` decides the carry-and-return arm.
    let mut board = SlotBoard::new(2);
    facts_ctx.slot_context = Some(15); // `size()` is now 5 + 2 tokens: `room = 15 - 7 - 8`
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 10, "A"), &facts_ctx, t(1.0));
    let _ = prompt_and_match(&mut core, &mut board, 2.0); // P1510: the solo head
    for id in 7..=8 {
        step(
            &mut core,
            &mut board,
            2.5,
            Input::Ctl(EngineLine::parse(&format!("T {id}"))),
        );
    }
    let out = step(
        &mut core,
        &mut board,
        3.0,
        Input::Ctl(EngineLine::parse("DONE 8 8 5.0 160.0 eos")),
    );
    let end = out
        .iter()
        .find(|o| matches!(o, Output::End(_)))
        .unwrap_or_else(|| panic!("P1663-1665: the refused continue ends: {out:?}"));
    let Output::End(End::Done { last }) = end else {
        panic!("P1663: a request with tokens out returns, it is not refused: {end:?}")
    };
    assert_eq!(last.generated, Some(8), "the DONE's counts ride the Done (P1144-1145)");
    assert!(!board.busy[0], "P1863-1865: the claimed slot goes free with the end");
}

#[test]
fn a_badm_with_cont_opens_the_slot_stream() {
    // P1149-1153 with code 1: `cont` true; P1726: `phase = "slot"`; P1734-1741: the try's
    // `finally` and the release run before the stream; P1745-1751 (run 6a) opens the slot
    // stream on the claimed slot: nothing ends, nothing goes out, the stream's own `_hold`
    // (P1800) waits for the `BDONE`.
    let mut board = SlotBoard::new(1);
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 1, "A"), &facts(300.0), t(1.0));
    let out = prompt_and_match(&mut core, &mut board, 2.0);
    assert_eq!(out[2], bgen(0, 1, false), "P1672-1674: the admission went out");
    let out = step(&mut core, &mut board, 2.5, Input::Ctl(EngineLine::parse("BADM 0 1")));
    assert!(
        out.is_empty(),
        "P1734-1751: the stream opens without an end and without a send: {out:?}"
    );
    assert!(!core.finished(), "P1752: the stream loop is live");
    assert!(board.busy[0], "P1607: the stream owns the claimed slot");
    assert_eq!(
        board.epoch[0], 1,
        "P1675: only the admission's `_hold(slot, 0)` moved the epoch so far"
    );
    assert!(board.ctl_free, "P1740: the release before the stream");
    assert_eq!(board.admitting, 0, "P1740: `_release_control` drops `admitting`");
    assert!(
        board.admission.room_empty(),
        "P1738: the try's `finally` gives the place back"
    );
}

#[test]
fn a_badm_without_cont_carries_final_and_ends_done() {
    // The solo read's DONE carries drafts 2/3 and window 1; P1577 `carry_run(False)` leaves
    // them in `carry`, and P1743 `_carry_run(..., True)` joins them into `last`
    // (process.py:1295-1300): accepted 2+2, offered 3+3, windows 1+1, `carry` zeroed.
    let mut board = SlotBoard::new(2);
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 8, "A"), &facts(300.0), t(1.0));
    let _ = prompt_and_match(&mut core, &mut board, 2.0); // P1510: the solo head
    step(&mut core, &mut board, 2.5, Input::Ctl(EngineLine::parse("T 7")));
    let line = "DONE 8 8 5.0 160.0 eos 2 3 0 0 0 0 0 0 0 0 1";
    let out = step(&mut core, &mut board, 3.0, Input::Ctl(EngineLine::parse(line)));
    assert_eq!(
        out,
        vec![Output::Send(Command::BGen {
            slot: 0,
            max_new: 7, // P1667: the one read token leaves left = 8 - 1
            keys: String::new(),
            more: false,
            ids: Ids::Held {
                handle: 1,
                extra: vec![7], // P1473-1474: the read token joins the ref()
            },
        })],
        "P1577-1583, P1660+: the continue claims in the DONE's step and sends"
    );
    let out = badm_done(&mut core, &mut board, 3.0);
    assert_eq!(
        out[0],
        Output::Send(Command::PFree { handle: 1 }),
        "the finally's PFREE (P1436-1441)"
    );
    let Output::End(End::Done { last }) = &out[1] else {
        panic!("P1742-1744: `BADM 0` ends done: {:?}", out[1])
    };
    assert_eq!(
        (last.drafts_accepted, last.drafts_offered, last.windows),
        (Some(4), Some(6), Some(2)),
        "P1743: the carried counts join the last run (process.py:1295-1300)"
    );
    assert!(core.finished());
    assert!(!board.busy[0], "P1863-1865: the claimed slot goes free with the end");
    assert!(
        board.admission.room_empty(),
        "P1738: the `finally` gives the place back"
    );
    assert!(board.ctl_free, "P1740: the lines went back before the end");
}

#[test]
fn a_badm_zero_after_a_yielded_retries_through_the_give_way() {
    // P1731-1732: the read gave way in this slot and no cancel came: `continue` - the loop
    // top finds the slot still claimed (P1586) and the give-way (P1644-1656) runs: P1644
    // holds the parked read back, P1647 counts the yield, and with the lines free the
    // re-take falls through (P1655 `match=False`: the engine never lost the prompt) to a
    // second `BGEN`.
    let mut board = SlotBoard::new(1);
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 1, "A"), &facts(300.0), t(1.0));
    let out = prompt_and_match(&mut core, &mut board, 2.0);
    assert_eq!(out[2], bgen(0, 1, false), "the first admission send");
    step(&mut core, &mut board, 2.5, Input::Ctl(EngineLine::parse("YIELDED 0 7"))); // P1155-1158: noted
    let out = step(&mut core, &mut board, 3.0, Input::Ctl(EngineLine::parse("BADM 0 0")));
    assert_eq!(
        out,
        vec![bgen(0, 1, false)],
        "P1732 -> P1644-1656, P1660+: the give-way re-take sends the next admission"
    );
    assert_eq!(
        board.epoch[0], 3,
        "P1644's `_hold(slot, 7)` and P1675's fresh `_hold(slot, 0)` both moved the epoch \
         on top of the first send's - P1675 overwrites the held prefix"
    );
    assert_eq!(core.yields(), 1, "P1647: the give-way counted");
    assert_eq!(board.owner[0].as_deref(), Some("A"), "the slot was never released");
    assert!(!core.finished());
}

#[test]
fn ask_yield_sends_one_byield_per_admission() {
    // P1681-1686: the idle poll with a much shorter waiter (P1410: 2 * 2 <= 5) sends
    // `BYIELD <slot>` once; `asked` (P1679) keeps every later poll silent.
    let (mut core, mut board) = admit_read_after_one_give_way();
    board.enter_waiting(Some("D".to_string()), 2);
    let out = step(&mut core, &mut board, 16.0, Input::Tick); // P1098-1099: the idle poll
    assert_eq!(out, vec![Output::Send(Command::BYield { slot: 1 })], "P1685");
    let out = step(&mut core, &mut board, 16.5, Input::Tick);
    assert!(out.is_empty(), "P1683, P1686: `asked` - never a second BYIELD");
    assert_eq!(core.yields(), 1, "P1647 was the only count so far");
}

#[test]
fn ask_yield_is_silent_at_yields_max() {
    // The admission's own give-way (P1731 -> P1644-1656) is the second one, so the next
    // admission's read has `yields == YIELDS_MAX` (P1343) and P1683 refuses the third.
    let (mut core, mut board) = admit_read_after_one_give_way();
    let d = board.enter_waiting(Some("D".to_string()), 2);
    let out = step(&mut core, &mut board, 16.0, Input::Tick);
    assert_eq!(out, vec![Output::Send(Command::BYield { slot: 1 })], "P1685");
    step(
        &mut core,
        &mut board,
        16.5,
        Input::Ctl(EngineLine::parse("YIELDED 1 40")),
    );
    step(&mut core, &mut board, 17.0, Input::Ctl(EngineLine::parse("BADM 0 0")));
    assert_eq!(core.yields(), 2, "P1647: the admission's give-way counted");
    board.leave_waiting(d);
    let out = step(&mut core, &mut board, 18.0, Input::BoardChanged);
    assert_eq!(out, vec![bgen(1, 8, false)], "the third admission send");
    board.enter_waiting(Some("E".to_string()), 2);
    let out = step(&mut core, &mut board, 19.0, Input::Tick);
    assert!(
        out.is_empty(),
        "P1683: `yields < self.YIELDS_MAX` fails at 2 - no BYIELD"
    );
}

/// The claim, the admission send and a `BWAIT 0` refusal (P1146-1148, P1695-1706): the slot
/// went back (P1701), the lines went back (P1704) and the place stayed in the room line with
/// its refusal stamp (P1700).
fn to_room_wait() -> (BatchCore, SlotBoard) {
    let mut board = SlotBoard::new(2);
    board.busy[1] = true; // a run elsewhere keeps the engine from idling (P1709)
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 1, "A"), &facts(300.0), t(1.0));
    let out = prompt_and_match(&mut core, &mut board, 2.0);
    assert_eq!(out[2], bgen(0, 1, false), "the admission went out");
    let out = step(&mut core, &mut board, 2.5, Input::Ctl(EngineLine::parse("BWAIT 0")));
    assert!(out.is_empty(), "P1695-1706: the refusal sends no line");
    assert!(!board.busy[0], "P1701: the slot went back");
    assert!(board.ctl_free, "P1704: the lines went back");
    assert!(!board.admission.room_empty(), "P1700: the place keeps its stamp");
    (core, board)
}

#[test]
fn a_bwait_waits_for_a_slot_end_then_re_holds_and_asks_again() {
    // The stamp (P1700) holds the ask while no slot ended (P1709): the beats come every 10 s
    // (P1712-1714); `slot_ends` moving (a BDONE elsewhere, P459) lets the ask out: the prompt
    // is PFREEd and held again (P1720-1722, the new handle from the reply, the new `n`
    // discarded), and the loop top (P1723) claims and sends without re-meeting: the claim's
    // tail takes with `match=False` (P1638) and the give-way check finds nothing.
    let (mut core, mut board) = to_room_wait();
    let out = step(&mut core, &mut board, 3.0, Input::Tick);
    assert!(out.is_empty(), "P1709-1711: refused, and no 10 s passed");
    let out = step(&mut core, &mut board, 13.0, Input::Tick);
    assert_eq!(out, vec![Output::Heartbeat], "P1712-1714: the room wait beats");
    board.slot_ends += 1; // a BDONE elsewhere (P459): the stamp is stale
    let out = step(&mut core, &mut board, 13.5, Input::Tick);
    assert_eq!(
        out,
        vec![
            Output::Send(Command::PFree { handle: 1 }), // P1720
            Output::Send(Command::PromptI {
                ids: vec![104, 101, 108, 108, 111],
                img: false,
            }), // P1721: `_hold_prompt(ids, embeddings)`
        ],
        "P1709-1722: the ask is due and the prompt goes back to the engine"
    );
    let out = step(
        &mut core,
        &mut board,
        14.0,
        Input::Prompt(EngineLine::PromptHandle { handle: 9, n: 7 }),
    );
    assert_eq!(
        out,
        vec![Output::Send(Command::BGen {
            slot: 0,
            max_new: 1,
            keys: String::new(),
            more: false,
            ids: Ids::Held {
                handle: 9, // P1722: the reply's handle
                extra: Vec::new(),
            },
        })],
        "P1723, P1633-1638: the loop top claimed and sent the next admission - the claim's \
         take `attach(match=slot_gen != born)` (P1638, P1459) does not re-`_meet`"
    );
    assert_eq!(
        core.size(),
        5,
        "P1721: `handle, _ = ...` discards the new n (P1470-1471)"
    );
}

#[test]
fn a_cancel_in_the_room_wait_ends_and_the_finally_gives_the_place_back() {
    // P1707 reads the cancel at the loop top BEFORE the room question (P1709), so a wake
    // whose ask would be due still returns (P1715-1716); the `finally` (P1734-1739) gives
    // the place back and the end PFREEs the held prompt (P1436-1441).
    let (mut core, mut board) = to_room_wait();
    board.slot_ends += 1; // even with the ask due, the cancel comes first (P1707)
    step(&mut core, &mut board, 3.0, Input::Cancel);
    assert!(
        !core.finished(),
        "P1707: Python reads the cancel where the wait ENDS, not at the signal"
    );
    let out = step(&mut core, &mut board, 3.5, Input::Tick);
    assert_eq!(
        out[0],
        Output::Send(Command::PFree { handle: 1 }),
        "the finally PFREEs the held prompt (P1436)"
    );
    assert!(
        matches!(out[1], Output::End(End::Done { .. })),
        "P1715-1716: a plain return is an end, not an error: {out:?}"
    );
    assert!(
        board.admission.room_empty(),
        "P1738: the `finally` gives the place back"
    );
    assert!(!board.busy[0], "P1701: the slot was already back");
}
