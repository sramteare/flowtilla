//! The outer finally's admit drain (`batch_end::step_final_drain`, P1819-1838, run 5b2):
//! a consumer that leaves during the admission read (the `GeneratorExit` at one of
//! P1687-1694's `yield`s) sends the STOP (P1831) and drains to `BADM`/`BWAIT` (P1832,
//! P1166): the drained `BADM <slot> 1|2` leaves the slot held for the run-6 stream
//! (P1833-1834, P1849-1852), every other drained line carries the run and ends done
//! (P1835-1836), and the drain's silence message is Python's f-string of the tuple (P1179).

use flowtilla_engine::basalt::session::batch::BatchCore;
use flowtilla_engine::basalt::session::drain::drain_silent;
use flowtilla_engine::basalt::session::{Core, End, Input, Output, SessionError, SlotBoard};
use flowtilla_engine::basalt::wire::{Command, EngineLine};

use super::admit::{bgen, prompt_and_match, spec_in, step};
use super::support::{facts, t};

/// The slot-stream end's words (`batch_admit_send`'s `after_admit_ctl`, the P1745+ seam).
const RUN_6: &str = "the batch slot stream is not ported yet (LA3 run 6)";

/// A request parked in the admission read on slot 1: `busy[0]` keeps the free-slot solo
/// sight away (P1499-1503), so the `PMATCH` reply's claim takes slot 1 (P1603-1612) and
/// the `BGEN` opens the read (P1672-1676, P1687) the consumer then leaves.
fn admit_read_on_slot_1() -> (BatchCore, SlotBoard) {
    let mut board = SlotBoard::new(2);
    board.busy[0] = true;
    let (mut core, _start) = BatchCore::start(&spec_in("hello", 8, "A"), &facts(300.0), t(1.0));
    let out = prompt_and_match(&mut core, &mut board, 2.0);
    assert_eq!(
        out,
        vec![Output::Send(Command::PMatch { handle: 1 }), bgen(1, 8, false)],
        "P1667, P1672-1674: the admission of slot 1 is open"
    );
    (core, board)
}

/// P1831: a consumer that leaves during the admission read sends the STOP through the
/// outer finally before anything else.
fn leave(core: &mut BatchCore, board: &mut SlotBoard) {
    let out = step(core, board, 2.5, Input::ConsumerLeft);
    assert_eq!(
        out,
        vec![Output::Send(Command::Stop)],
        "P1831: STOP goes out before the drain"
    );
}

#[test]
fn a_consumer_leaving_the_admission_read_ends_done_on_badm_zero() {
    // P1832-1836: the drain waits for `BADM`/`BWAIT`; `BADM 1 0` is NOT the `1|2` arm, so
    // `drained and phase != "slot"` carries the run and the end is the solo drain's Done;
    // the try's `finally` (P1734-1739) and P1863-1865 give the place and the slot back.
    let (mut core, mut board) = admit_read_on_slot_1();
    leave(&mut core, &mut board);
    let out = step(&mut core, &mut board, 3.0, Input::Ctl(EngineLine::parse("BADM 1 0")));
    assert_eq!(out.len(), 2, "P1835-1836: PFREE and the end: {out:?}");
    assert_eq!(
        out[0],
        Output::Send(Command::PFree { handle: 1 }),
        "the finally's PFREE (P1436-1441)"
    );
    assert!(
        matches!(out[1], Output::End(End::Done { .. })),
        "P1835-1836: a drained `BADM 0` carries the final counts and ends done: {:?}",
        out[1]
    );
    assert!(core.finished());
    assert!(!board.busy[1], "P1863-1865: the end gives the slot back");
    assert!(
        board.admission.room_empty(),
        "P1738: the `finally` gives the place back"
    );
    assert!(board.ctl_free, "P1839-1840: the lines go back with the end");
}

#[test]
fn a_badm_one_from_the_admission_drain_holds_the_slot_for_run_6() {
    // P1833-1834: a drained `BADM 1 1` is the "continues" code: `phase = "slot"`, so
    // P1835-1836 carries NOTHING, and P1849-1852 hands the held-empty slot to the stream
    // - the end as `after_admit_ctl` ends run 6.
    let (mut core, mut board) = admit_read_on_slot_1();
    leave(&mut core, &mut board);
    let out = step(&mut core, &mut board, 3.0, Input::Ctl(EngineLine::parse("BADM 1 1")));
    assert_eq!(
        out,
        vec![
            Output::Send(Command::PFree { handle: 1 }), // the finally's PFREE (P1436-1441)
            Output::End(End::Error(SessionError::Engine {
                message: RUN_6.to_string(),
                raw: RUN_6.to_string(),
            })),
        ],
        "P1833-1834, P1849-1852: `BADM 1` ends run 6's way, not the carried Done"
    );
    assert!(
        board.busy[1],
        "P1849: the stream owns the slot, the end does not free it"
    );
    assert_eq!(board.held[1], 0, "P1849-1850: the slot stays held empty for the stream");
    assert_eq!(
        board.epoch[1], 2,
        "P1850: `_hold(slot, 0)` for the stream moves the epoch"
    );
}

#[test]
fn a_bwait_from_the_admission_drain_carries_final_and_ends_done() {
    // P1832: `BWAIT` is the drain's other word; P1835-1836: it is no `BADM 1|2`, so
    // `drained and phase != "slot"` carries the run and the end is the solo drain's Done.
    let (mut core, mut board) = admit_read_on_slot_1();
    leave(&mut core, &mut board);
    let out = step(&mut core, &mut board, 3.0, Input::Ctl(EngineLine::parse("BWAIT 1")));
    assert!(!out.is_empty(), "P1832: the drain answers on `BWAIT` too");
    assert_eq!(
        out[0],
        Output::Send(Command::PFree { handle: 1 }),
        "the finally's PFREE (P1436-1441)"
    );
    assert!(
        matches!(out[1], Output::End(End::Done { .. })),
        "P1835-1836: a drained `BWAIT` carries the final counts and ends done: {:?}",
        out[1]
    );
    assert!(!board.busy[1], "P1863-1865: the end gives the slot back");
    assert!(
        board.admission.room_empty(),
        "P1738: the `finally` gives the place back"
    );
}

#[test]
fn the_admit_drain_silence_message_is_pythons_f_string() {
    // P1179: the f-string prints a tuple by its `repr` and a str bare; P1068 appends the
    // suffix - both forms of `until` pinned.
    assert_eq!(
        drain_silent(&["BADM", "BWAIT"]),
        "the engine stopped answering while waiting for ('BADM', 'BWAIT'); the server ended the engine",
        "P1179, P1832: the tuple `('BADM', 'BWAIT')` prints as its repr"
    );
    assert_eq!(
        drain_silent(&["DONE"]),
        "the engine stopped answering while waiting for DONE; the server ended the engine",
        "P1179, P1829: the str `DONE` prints bare"
    );
}
