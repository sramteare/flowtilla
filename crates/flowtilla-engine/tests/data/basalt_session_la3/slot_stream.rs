//! The slot stream (`batch_slot.rs`, P1745-1818, run 6a): a `BADM`'s `cont` opens the stream
//! on the claimed slot; `I::Slot` lines drive the loop - the `BT` windows yield their tokens
//! with the `BP` logprobs by position (P1775-1789), a cancel keeps the window's tokens in
//! `out` unyielded behind its one `BSTOP` (P1783-1789), `stop_soon` BSTOPs once at the loop
//! top (P1753-1755), the quiet tick's silence kills the engine with P1763's message, and the
//! `BDONE` holds the slot per P1800, carries the run and either returns done (P1818) or,
//! gone solo, returns to the solo path (P1803-1817).

use flowtilla_engine::basalt::session::batch::BatchCore;
use flowtilla_engine::basalt::session::ctl::LOST_STEP;
use flowtilla_engine::basalt::session::{Core, End, Input, Output, SessionError, SlotBoard};
use flowtilla_engine::basalt::wire::{Command, EngineLine, Ids, Logprobs};

use super::admit::{bgen, prompt_and_match, spec_in, step};
use super::support::{facts, t};

/// A request parked in the admission read on slot 1: `busy[0]` keeps the free solo sight
/// away (P1499-1503), so the `PMATCH` reply's claim takes slot 1 (P1603-1612) and the
/// `BGEN` opens the read (P1672-1676, P1687).
fn admitted() -> (BatchCore, SlotBoard) {
    let mut board = SlotBoard::new(2);
    board.busy[0] = true;
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 8, "A"), &facts(300.0), t(1.0));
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

/// End the admission read with a `BADM` of this slot: `cont_code` 1 continues with the
/// admission's token sent, 2 with none yet (P1149-1153, P1745).
fn badm_cont(core: &mut BatchCore, board: &mut SlotBoard, now: f64, cont_code: i64) -> Vec<Output> {
    let out = step(
        core,
        board,
        now,
        Input::Ctl(EngineLine::parse(&format!("BADM 1 {cont_code}"))),
    );
    assert!(out.is_empty(), "P1734-1751: the stream opens with no end: {out:?}");
    out
}

/// One line of this slot (the glue's demux hands the stream its own slot's lines, P1749).
fn slot_line(core: &mut BatchCore, board: &mut SlotBoard, now: f64, line: &str) -> Vec<Output> {
    step(core, board, now, Input::Slot(EngineLine::parse(line)))
}

fn tokens(ids: &[(i64, Option<Logprobs>)]) -> Vec<Output> {
    ids.iter()
        .map(|(id, lp)| Output::Token {
            id: *id,
            logprobs: lp.clone(),
        })
        .collect()
}

#[test]
fn the_window_tokens_come_in_order_and_the_done_holds_from_gen0() {
    // P1789 yields the window's tokens in order; P1746: `gen0 = len(out) - 1` with code 1 -
    // the admission's token `9` is the one the slot fed first; P1800: the slot holds
    // `size() + len(out) - gen0 - 1` = 5 + 3 - 0 - 1 = 7; P1798: the BDONE's own counts are
    // the request's `last` (P1272-1286), and P1806's final carry joins the empty carry.
    let (mut core, mut board) = admitted();
    let out = step(&mut core, &mut board, 2.2, Input::Ctl(EngineLine::parse("T 9")));
    assert_eq!(out, tokens(&[(9, None)]), "P1688-1691: the admission's token");
    badm_cont(&mut core, &mut board, 2.5, 1);
    let out = slot_line(&mut core, &mut board, 3.0, "BT 1 5 6");
    assert_eq!(
        out,
        tokens(&[(5, None), (6, None)]),
        "P1781, P1789: the window's tokens in order"
    );
    let out = slot_line(&mut core, &mut board, 4.0, "BDONE 1 3 stop 12.5 2 3");
    assert_eq!(out.len(), 2, "P1818, P1861, P1436: PFREE and the end: {out:?}");
    assert_eq!(out[0], Output::Send(Command::PFree { handle: 1 }));
    let Output::End(End::Done { ref last }) = out[1] else {
        panic!("P1806, P1818: the final carry ends done: {:?}", out[1]);
    };
    assert_eq!(last.generated, Some(3), "P1285: `generated` from `f[2]`");
    assert_eq!(last.finish.as_deref(), Some("stop"), "P1285: `finish` from `f[3]`");
    assert_eq!(last.decode_ms, Some(12.5), "P1285: `decode_ms` from `f[4]`");
    assert_eq!(
        (last.drafts_accepted, last.drafts_offered),
        (Some(2), Some(3)),
        "P1281: the line's own draft counts, never an earlier run's"
    );
    assert_eq!(board.held[1], 7, "P1800 with gen0 0 (P1746, code 1)");
    assert_eq!(board.epoch[1], 2, "P1870: the `_hold` of P1800 moves the epoch");
    assert_eq!(
        board.drafts[1],
        (Some(2), Some(3)),
        "P1267-1270, P1797: the slot's draft counts are noted"
    );
    assert!(!board.cancelled[1], "P1801: no cancel, the hold is not cancelled");
    assert!(!board.busy[1], "P1863-1865: `phase` is none, the end frees the slot");
    assert!(core.finished());
}

#[test]
fn a_notok_admission_moves_gen0_and_the_held_count_by_one() {
    // P1746: code 2 (`notok`, P1745) makes `gen0 = len(out)` - with nothing out the slot
    // feeds its first window token fresh; P1800 holds 5 + 2 - 0 - 1 = 6, one less than the
    // code-1 case above with the same window.
    let (mut core, mut board) = admitted();
    badm_cont(&mut core, &mut board, 2.5, 2);
    let out = slot_line(&mut core, &mut board, 3.0, "BT 1 5 6");
    assert_eq!(out, tokens(&[(5, None), (6, None)]), "P1789");
    let out = slot_line(&mut core, &mut board, 4.0, "BDONE 1 2 stop 12.5");
    let Output::End(End::Done { .. }) = out[1] else {
        panic!("P1818: the done ends: {:?}", out[1]);
    };
    assert_eq!(board.held[1], 6, "P1800 with gen0 0 (P1746, code 2): 7 - 1");
}

#[test]
fn the_bp_lines_attach_to_their_window_tokens_by_position() {
    // P1776 queues every `BP` ahead of its `BT`; P1780 gives the queue to the window and
    // P1782 pairs `lps[k]` with the k-th token - the third token, past the queue, has none.
    let (mut core, mut board) = admitted();
    badm_cont(&mut core, &mut board, 2.5, 2);
    let bp = slot_line(&mut core, &mut board, 3.0, "BP 1 5 -0.5");
    assert!(bp.is_empty(), "P1776: a kept pick's line yields nothing");
    let bp = slot_line(&mut core, &mut board, 3.1, "BP 1 6 -0.25 5:-1.5");
    assert!(bp.is_empty(), "P1776: alts ride along, nothing is yielded");
    let out = slot_line(&mut core, &mut board, 3.2, "BT 1 5 6 7");
    assert_eq!(
        out,
        tokens(&[
            (
                5,
                Some(Logprobs {
                    id: 5,
                    lp: -0.5,
                    alts: vec![]
                })
            ),
            (
                6,
                Some(Logprobs {
                    id: 6,
                    lp: -0.25,
                    alts: vec![(5, -1.5)],
                })
            ),
            (7, None),
        ]),
        "P1775-1782: the logprobs attach in order"
    );
}

#[test]
fn a_cancel_keeps_the_window_tokens_behind_its_one_bstop() {
    // P1764-1766: the poll that saw the cancel BSTOPs once; P1783-1788: the tokens of the
    // windows after it are appended to `out` and NOT yielded, and P1785-1787 send no second
    // `BSTOP`; P1800 the hold says `cancelled`; P1803 no `again` on a consumer cancel.
    let (mut core, mut board) = admitted();
    badm_cont(&mut core, &mut board, 2.5, 2);
    let mut out = slot_line(&mut core, &mut board, 3.0, "BT 1 5");
    assert_eq!(out, tokens(&[(5, None)]), "the window before the cancel yields");
    out.extend(step(&mut core, &mut board, 3.5, Input::Cancel));
    out.extend(slot_line(&mut core, &mut board, 4.0, "BT 1 6 7"));
    out.extend(slot_line(&mut core, &mut board, 5.0, "BDONE 1 3 stop 12.5"));
    let stops = out
        .iter()
        .filter(|o| **o == Output::Send(Command::BStop { slot: 1 }))
        .count();
    assert_eq!(stops, 1, "P1755, P1766, P1787: the BSTOP goes once");
    let yielded: Vec<&Output> = out.iter().filter(|o| matches!(o, Output::Token { .. })).collect();
    assert_eq!(
        yielded,
        vec![&Output::Token { id: 5, logprobs: None }],
        "P1783-1789: the cancel keeps the later tokens, it does not yield them: {out:?}"
    );
    let Some(Output::End(End::Done { .. })) = out.last() else {
        panic!("P1803: the consumer cancel refuses the `again`, P1818 returns done: {out:?}");
    };
    assert_eq!(board.held[1], 7, "P1800: the kept tokens are in `out`: 5 + 3 - 0 - 1");
    assert!(
        board.cancelled[1],
        "P1800-P1801: `_hold(..., cancelled=cancel.is_set())`"
    );
}

#[test]
fn stop_soon_bstops_once_at_the_loop_top_and_never_again() {
    // P1753-1755: the loop top sends the one `BSTOP` when `stop_soon` is set; P1790: with
    // `stop_sent` the window does not go solo; P1803-1805: `again` refuses the stream too
    // (no going solo here anyway); P1818: the `BDONE` ends done.
    let (mut core, mut board) = admitted();
    badm_cont(&mut core, &mut board, 2.5, 2);
    let mut out = slot_line(&mut core, &mut board, 3.0, "BT 1 5");
    assert_eq!(out, tokens(&[(5, None)]));
    out.extend(step(&mut core, &mut board, 3.5, Input::StopSoon));
    assert_eq!(
        out[out.len() - 1],
        Output::Send(Command::BStop { slot: 1 }),
        "P1753-1755: the loop top BSTOPs"
    );
    out.clear();
    out.extend(step(&mut core, &mut board, 3.6, Input::StopSoon));
    out.extend(step(&mut core, &mut board, 3.7, Input::Tick));
    assert!(out.is_empty(), "P1753: `stop_sent` - never a second BSTOP: {out:?}");
    let out = slot_line(&mut core, &mut board, 3.8, "BT 1 6");
    assert_eq!(out, tokens(&[(6, None)]), "P1784: only a cancel withholds tokens");
    let out = slot_line(&mut core, &mut board, 4.0, "BDONE 1 2 stop 12.5");
    assert_eq!(out[0], Output::Send(Command::PFree { handle: 1 }));
    assert!(matches!(out[1], Output::End(End::Done { .. })), "P1818: {:?}", out[1]);
    assert!(!board.busy[1], "P1863-1865: the end frees the slot");
}

#[test]
fn going_solo_the_cancel_done_returns_to_the_solo_path() {
    // P1790-1793: alone in the slot with room the stream BSTOPs and goes solo; P1803-1805:
    // the engine-stopped `BDONE ... cancel` makes it `again`; P1809-1816 stamp and free the
    // slot, `extra`/`left` move to the next run and `solo_again` counts; P1817: the loop top
    // (P1497-1502) re-takes the lines and P1510-1520 sends the solo head with `left` =
    // 64 - 2 = 62 and the `ref()` of all of `out`.
    let mut solo_facts = facts(300.0);
    solo_facts.batch.slot_cache = true; // P1402
    solo_facts.info.solo_any_slot = true; // P1403
    let mut board = SlotBoard::new(2);
    board.busy[0] = true;
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 64, "A"), &solo_facts, t(1.0));
    prompt_and_match(&mut core, &mut board, 2.0);
    badm_cont(&mut core, &mut board, 2.5, 2);
    board.busy[0] = false; // the other session ends: the slot is alone (P1408)
    let out = slot_line(&mut core, &mut board, 3.0, "BT 1 5 6");
    assert_eq!(
        out,
        vec![
            Output::Token { id: 5, logprobs: None },
            Output::Token { id: 6, logprobs: None },
            Output::Send(Command::BStop { slot: 1 }), // P1792
        ],
        "P1790-1793: alone, `left` 62: the BSTOP and `going_solo`"
    );
    let out = slot_line(&mut core, &mut board, 4.0, "BDONE 1 2 cancel 12.5");
    assert_eq!(
        out,
        vec![Output::Send(Command::SGen {
            slot: 1,
            max_new: 62, // P1815: `left = int(max_new) - len(out)`
            keys: String::new(),
            ids: Ids::Held {
                handle: 1,
                extra: vec![5, 6], // P1815: `extra = list(out)`
            },
        })],
        "P1803-1817: `again` - the solo head is the stream's next output"
    );
    assert_eq!(board.used[1], 4.0, "P1810: the freed slot is stamped");
    assert!(
        board.busy[1],
        "P1858-1862 then P1504-1508: freed, the solo claims it back"
    );
}

#[test]
fn stop_soon_before_the_cancel_done_refuses_the_again() {
    // P1805: `stop_soon` set at the `BDONE` refuses the solo return even with `going_solo`;
    // and P1753: with `going_solo` the loop top sends no second BSTOP for it.
    let mut solo_facts = facts(300.0);
    solo_facts.batch.slot_cache = true; // P1402
    solo_facts.info.solo_any_slot = true; // P1403
    let mut board = SlotBoard::new(2);
    board.busy[0] = true;
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 64, "A"), &solo_facts, t(1.0));
    prompt_and_match(&mut core, &mut board, 2.0);
    badm_cont(&mut core, &mut board, 2.5, 2);
    board.busy[0] = false;
    let out = slot_line(&mut core, &mut board, 3.0, "BT 1 5 6");
    assert_eq!(
        out.last(),
        Some(&Output::Send(Command::BStop { slot: 1 })),
        "P1792: going solo"
    );
    let out = step(&mut core, &mut board, 3.5, Input::StopSoon);
    assert!(
        out.is_empty(),
        "P1753: `going_solo` - the loop top adds no BSTOP: {out:?}"
    );
    let out = slot_line(&mut core, &mut board, 4.0, "BDONE 1 2 cancel 12.5");
    assert_eq!(out[0], Output::Send(Command::PFree { handle: 1 }));
    assert!(
        matches!(out[1], Output::End(End::Done { .. })),
        "P1805: stop_soon refuses the `again` - P1818 returns done: {:?}",
        out[1]
    );
    assert!(!board.busy[1], "P1863-1865: the end frees the slot");
}

#[test]
fn the_quiet_tick_ends_silent_with_pythons_slot_message() {
    // P1761-1763: silence from `max(heard, batch_progress)`; `_batch_timeout` kills the
    // engine (P1064-1068) - the same `KillEngine` path the other silent ends take - and the
    // message names the slot; P1762 `phase = "none"` frees the slot at the end.
    let mut board = SlotBoard::new(2);
    board.busy[0] = true;
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 8, "A"), &facts(0.5), t(1.0));
    prompt_and_match(&mut core, &mut board, 2.0);
    badm_cont(&mut core, &mut board, 2.0, 2);
    let out = step(&mut core, &mut board, 3.0, Input::Tick);
    assert_eq!(
        out,
        vec![
            Output::KillEngine {
                reason: LOST_STEP.to_string(),
            },
            Output::End(End::Error(SessionError::Silent(
                "the engine stopped answering batch slot 1; the server ended the engine".to_string(),
            ))),
        ],
        "P1763 with P1068's suffix; the killed engine gets no PFREE (P1436)"
    );
    assert!(
        !board.busy[1],
        "P1762, P1863-1865: `phase` is none, the end frees the slot"
    );
    assert!(core.finished());
}
