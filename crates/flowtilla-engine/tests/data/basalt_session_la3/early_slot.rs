//! Slot lines that beat the `BADM`: the `BGEN` goes out on stdout before the slot's
//! `BT`/`BP`/`BDONE`, and the pumps forward the channels in either order, so a slot
//! line can reach the admission read before the `BADM` admits it. Python's
//! `slot_q[slot]` (`serve/engine/process_run.py::EngineRun.read_output`) holds it
//! until the stream reads the same queue
//! (`serve/engine/process_batch.py::EngineBatch._generate_batched`); the core's
//! `slot_early` buffer does the same, and the admission drains the slot queue
//! right before every `BGEN`
//! (`serve/engine/process_batch.py::EngineBatch._generate_batched`).

use flowtilla_engine::basalt::session::batch::BatchCore;
use flowtilla_engine::basalt::session::{Core, End, Input, Output, SlotBoard};
use flowtilla_engine::basalt::wire::{Command, EngineLine};

use super::admit::{bgen, prompt_and_match, spec_in, step};
use super::support::{facts, t};

/// A request parked in the admission read on slot 1 (`busy[0]` keeps the free solo
/// sight away, so the claim takes slot 1 and the `BGEN` opens the read).
fn admitted() -> (BatchCore, SlotBoard) {
    let mut board = SlotBoard::new(2);
    board.busy[0] = true;
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 8, "A"), &facts(300.0), t(1.0));
    let out = prompt_and_match(&mut core, &mut board, 2.0);
    assert_eq!(
        out,
        vec![
            Output::Counted { n: 5 },
            Output::Send(Command::PMatch { handle: 1 }),
            bgen(1, 8, false)
        ],
        "the admission of slot 1 is open"
    );
    (core, board)
}

fn slot_line(core: &mut BatchCore, board: &mut SlotBoard, now: f64, line: &str) -> Vec<Output> {
    step(core, board, now, Input::Slot(EngineLine::parse(line)))
}

fn badm(core: &mut BatchCore, board: &mut SlotBoard, now: f64, line: &str) -> Vec<Output> {
    step(core, board, now, Input::Ctl(EngineLine::parse(line)))
}

fn token(id: i64) -> Output {
    Output::Token { id, logprobs: None }
}

#[test]
fn a_slot_lines_before_badm_replay_like_the_normal_order() {
    // Early order: BT and BDONE step in before the BADM, then the BADM opens the
    // stream and replays both - the BT's tokens and the BDONE's end.
    let (mut core, mut board) = admitted();
    let early_bt = slot_line(&mut core, &mut board, 2.2, "BT 1 5 6");
    let early_done = slot_line(&mut core, &mut board, 2.3, "BDONE 1 2 stop 12.5 2 3");
    assert!(early_bt.is_empty(), "buffered, not dropped or yielded: {early_bt:?}");
    assert!(early_done.is_empty(), "buffered, not dropped: {early_done:?}");
    let early_badm = badm(&mut core, &mut board, 2.5, "BADM 1 2");
    assert_eq!(
        early_badm.len(),
        4,
        "the replay yields both tokens and ends: {early_badm:?}"
    );
    assert_eq!(early_badm[0], token(5));
    assert_eq!(early_badm[1], token(6));
    assert_eq!(early_badm[2], Output::Send(Command::PFree { handle: 1 }));
    let Output::End(End::Done { ref last }) = early_badm[3] else {
        panic!("the replayed BDONE ends done: {:?}", early_badm[3])
    };
    assert_eq!(last.generated, Some(2));
    assert_eq!(last.finish.as_deref(), Some("stop"));
    assert_eq!((last.drafts_accepted, last.drafts_offered), (Some(2), Some(3)));
    assert!(core.finished(), "no hang: the stream ended on the replayed BDONE");
    assert!(!board.busy[1], "the end frees the slot, as in the normal order");
    assert_eq!(board.held[1], 6, "P1800: 5 + 2 - gen0 0 - 1");

    // Normal order: BADM first, then the same lines - the same tokens and End.
    let (mut core, mut board) = admitted();
    let normal = [
        badm(&mut core, &mut board, 2.5, "BADM 1 2"),
        slot_line(&mut core, &mut board, 3.0, "BT 1 5 6"),
        slot_line(&mut core, &mut board, 4.0, "BDONE 1 2 stop 12.5 2 3"),
    ];
    let normal_flat: Vec<Output> = normal.concat();
    let early_flat: Vec<Output> = [early_badm].concat();
    assert_eq!(normal_flat, early_flat, "early and normal order agree");
    assert!(core.finished());
    assert!(!board.busy[1]);
    assert_eq!(board.held[1], 6);
}

#[test]
fn a_bt_before_badm_with_the_bdone_after_still_ends_once() {
    let (mut core, mut board) = admitted();
    assert!(
        slot_line(&mut core, &mut board, 2.2, "BT 1 5 6").is_empty(),
        "the BT waits for the stream"
    );
    let out = badm(&mut core, &mut board, 2.5, "BADM 1 2");
    assert_eq!(out, vec![token(5), token(6)], "the replay yields the window");
    assert!(!core.finished(), "no BDONE yet");
    let out = slot_line(&mut core, &mut board, 3.0, "BDONE 1 2 stop 12.5");
    assert_eq!(out.len(), 2, "PFREE and the one end: {out:?}");
    assert_eq!(out[0], Output::Send(Command::PFree { handle: 1 }));
    assert!(matches!(out[1], Output::End(End::Done { .. })));
    assert!(core.finished());
    assert!(!board.busy[1]);
}

/// Pins only the buffer's slot filter: a line naming another slot is never
/// buffered (and so never replayed). A line of another slot is never routed to
/// this core in production (the glue's demux owns the per-slot queues), so
/// this says nothing about the `slot_early` replay itself.
#[test]
fn a_slot_line_for_another_slot_is_not_buffered() {
    let (mut core, mut board) = admitted();
    assert_eq!(slot_line(&mut core, &mut board, 2.2, "BT 0 99"), Vec::new());
    assert_eq!(slot_line(&mut core, &mut board, 2.3, "BDONE 0 1 stop 1.0"), Vec::new());
    let out = badm(&mut core, &mut board, 2.5, "BADM 1 2");
    assert!(
        out.is_empty(),
        "another slot's lines never reach this core's stream: {out:?}"
    );
    let out = slot_line(&mut core, &mut board, 3.0, "BT 1 5");
    assert_eq!(out, vec![token(5)], "only this slot's window yields");
    let out = slot_line(&mut core, &mut board, 4.0, "BDONE 1 1 stop 12.5");
    assert!(matches!(out[1], Output::End(End::Done { .. })));
    assert_eq!(board.held[1], 5, "P1800: 5 + 1 - gen0 0 - 1; no foreign token counted");
    assert!(core.finished());
}

/// The gave-way case (not a `BWAIT`): the admission read gives way (`BYIELD 1`),
/// a `BT` of the yielded read beats the `BADM`, `YIELDED` and `BADM 1 0` end the
/// read, and the give-way re-ask re-sends `BGEN` for the same slot. Python
/// drains the slot queue right before every `BGEN`
/// (`serve/engine/process_batch.py::EngineBatch._generate_batched`), so
/// `send_admission` clears `slot_early`: the buffered old window must never
/// replay into the new admission, and only the new `BT`'s tokens yield.
#[test]
fn a_line_buffered_before_a_give_way_is_dropped_by_the_resent_bgen() {
    // Slot 1 is claimed and slot 2 stays free, so `ask_yield` can fire.
    let mut board = SlotBoard::new(3);
    board.busy[0] = true;
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 8, "A"), &facts(300.0), t(1.0));
    let out = prompt_and_match(&mut core, &mut board, 2.0);
    assert_eq!(
        out,
        vec![
            Output::Counted { n: 5 },
            Output::Send(Command::PMatch { handle: 1 }),
            bgen(1, 8, false)
        ],
        "the admission of slot 1 is open"
    );
    let d = board.enter_waiting(Some("D".to_string()), 2); // much shorter: 2 * 2 <= 5
    let out = step(&mut core, &mut board, 3.0, Input::Tick);
    assert_eq!(
        out,
        vec![Output::Send(Command::BYield { slot: 1 })],
        "P1681-1686: the admission read gives way"
    );
    assert_eq!(
        slot_line(&mut core, &mut board, 3.2, "BT 1 42 43"),
        Vec::new(),
        "the yielded read's window is buffered, not yielded"
    );
    let out = badm(&mut core, &mut board, 3.4, "YIELDED 1 40");
    assert!(out.is_empty(), "YIELDED is noted; the read goes on: {out:?}");
    board.leave_waiting(d); // the waiting line empties behind the re-ask
    let out = badm(&mut core, &mut board, 3.6, "BADM 1 0");
    assert_eq!(
        out,
        vec![bgen(1, 8, false)],
        "P1731-1732 -> P1643-1656, P1660+: the give-way re-ask re-sends BGEN"
    );
    assert_eq!(core.yields(), 1, "P1647: the give-way counted");
    assert_eq!(
        slot_line(&mut core, &mut board, 4.0, "BT 1 7 8"),
        Vec::new(),
        "the new window buffers before its BADM"
    );
    let out = badm(&mut core, &mut board, 4.2, "BADM 1 2");
    assert_eq!(
        out,
        vec![token(7), token(8)],
        "only the new BT yields; the buffered old window (42, 43) was drained by the re-sent BGEN"
    );
    assert!(!core.finished(), "no BDONE yet");
    let out = slot_line(&mut core, &mut board, 4.5, "BDONE 1 2 stop 12.5 2 3");
    assert_eq!(out.len(), 2, "PFREE and the one end: {out:?}");
    assert_eq!(out[0], Output::Send(Command::PFree { handle: 1 }));
    let Output::End(End::Done { ref last }) = out[1] else {
        panic!("the BDONE ends done: {:?}", out[1])
    };
    assert_eq!(last.generated, Some(2));
    assert_eq!(last.finish.as_deref(), Some("stop"));
    assert!(core.finished());
    assert!(!board.busy[1], "the end frees the slot");
    assert_eq!(board.held[1], 6, "P1800: 5 + 2 - gen0 0 - 1; no old token counted");
}

#[test]
fn early_lines_replay_into_the_release_after_the_admit_drain() {
    // A BT beats the BADM in the admission read, the consumer leaves (STOP +
    // admit drain), and the BDONE beats the drained BADM: the release the BADM
    // opens replays both through its drain instead of waiting for them again.
    let (mut core, mut board) = admitted();
    assert_eq!(slot_line(&mut core, &mut board, 2.2, "BT 1 5 6"), Vec::new());
    let out = step(&mut core, &mut board, 2.4, Input::ConsumerLeft);
    assert_eq!(out, vec![Output::Send(Command::Stop)], "P1831");
    assert_eq!(
        slot_line(&mut core, &mut board, 2.6, "BDONE 1 2 stop 12.5 2 3"),
        Vec::new()
    );
    let out = badm(&mut core, &mut board, 3.0, "BADM 1 1");
    assert_eq!(
        out.len(),
        3,
        "the release BSTOPs and the replayed BDONE ends it: {out:?}"
    );
    assert_eq!(out[0], Output::Send(Command::BStop { slot: 1 }));
    assert_eq!(out[1], Output::Send(Command::PFree { handle: 1 }));
    let Output::End(End::Done { ref last }) = out[2] else {
        panic!("the replayed BDONE ends done: {:?}", out[2])
    };
    assert_eq!(last.generated, Some(2), "the replayed BDONE reads into last");
    assert_eq!((last.drafts_accepted, last.drafts_offered), (Some(2), Some(3)));
    assert!(core.finished(), "no hang: the release ended on the replay");
    assert!(!board.busy[1], "P1250: the free gives the slot back");
    assert_eq!(board.held[1], 0, "P1249: no stream figure, the free holds 0");
}
