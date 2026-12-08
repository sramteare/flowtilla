//! Unit tests for `CtlRun` and `DrainCtl` (`src/basalt/session/ctl.rs`, `drain.rs`).

use flowtilla_engine::basalt::session::ctl::{CtlEnd, CtlEvent, CtlRun, PollEvents};
use flowtilla_engine::basalt::session::drain::{DrainCtl, DrainEnd};
use flowtilla_engine::basalt::session::tally::Tally;
use flowtilla_engine::basalt::session::{Input, SlotBoard};
use flowtilla_engine::basalt::wire::EngineLine;

use super::support::t;

/// A well-formed `PP` line for the control-read tests (read 10 of 100, 50 ms, 12.5 tok/s).
const PP_TEST: &str = "PP 10 100 50 12.5";

fn never(_: &SlotBoard) -> bool {
    false
}

fn solo_run(silence: f64, now: f64, flags: PollEvents) -> CtlRun {
    CtlRun::new(true, silence, 0, t(now), false, flags).0
}

fn ctl(run: &mut CtlRun, board: &SlotBoard, tally: &mut Tally, now: f64, text: &str) -> Option<CtlEnd> {
    let mut events = Vec::new();
    let end = run.step(
        t(now),
        Input::Ctl(EngineLine::parse(text)),
        board,
        &never,
        tally,
        &mut events,
    );
    assert!(events.is_empty(), "line {text}: no events with the end: {events:?}");
    end
}

fn ctl_events(run: &mut CtlRun, board: &SlotBoard, tally: &mut Tally, now: f64, text: &str) -> Vec<CtlEvent> {
    let mut events = Vec::new();
    let end = run.step(
        t(now),
        Input::Ctl(EngineLine::parse(text)),
        board,
        &never,
        tally,
        &mut events,
    );
    assert!(end.is_none(), "line {text}: unexpected end {end:?}");
    events
}

fn tick(run: &mut CtlRun, board: &SlotBoard, tally: &mut Tally, now: f64) -> (Option<CtlEnd>, Vec<CtlEvent>) {
    let mut events = Vec::new();
    let end = run.step(t(now), Input::Tick, board, &never, tally, &mut events);
    (end, events)
}

fn stops(events: &[CtlEvent]) -> usize {
    events.iter().filter(|e| matches!(e, CtlEvent::Stop)).count()
}

#[test]
fn the_stop_goes_exactly_once() {
    let board = SlotBoard::new(2);
    let mut tally = Tally::default();
    let mut run = solo_run(
        0.0,
        100.0,
        PollEvents {
            cancel: true,
            ..Default::default()
        },
    );
    // a pre-set cancel waits for the first poll or T line, as Python's loop top only checks stop_soon
    let (end, events) = tick(&mut run, &board, &mut tally, 100.1);
    assert_eq!(
        (end, stops(&events)),
        (None, 1),
        "the poll sends the one STOP (P1102-1104)"
    );
    let events = ctl_events(&mut run, &board, &mut tally, 100.2, "T 5");
    assert_eq!(
        events,
        [CtlEvent::Token { id: 5, logprobs: None }],
        "no second STOP at a T"
    );
    let events = ctl_events(&mut run, &board, &mut tally, 100.3, PP_TEST);
    assert_eq!(stops(&events), 0, "no second STOP at a PP (P1119-1121)");
    let mut events = Vec::new();
    run.step(t(100.4), Input::Cancel, &board, &never, &mut tally, &mut events);
    assert!(events.is_empty(), "a second cancel sends nothing (P1078)");
    assert_eq!(
        ctl(&mut run, &board, &mut tally, 100.5, "DONE 8 5 5.0 160.0 stop"),
        Some(CtlEnd::Done)
    );
    assert_eq!(tally.last.generated, Some(8), "the DONE parsed into the tally (P1145)");
    assert!(run.finished() && run.deadline().is_none(), "mute after the end");
    assert_eq!(
        ctl(&mut run, &board, &mut tally, 100.6, "T 9"),
        None,
        "the mute run stays mute"
    );
}

#[test]
fn stop_when_moves_the_run_at_the_token_that_saw_it() {
    let mut board = SlotBoard::new(2);
    board.waiting = 1; // others(): a waiting request (P1526-1528)
    let stop_when = |b: &SlotBoard| b.waiting > 0;
    let mut tally = Tally::default();
    let mut run = solo_run(0.0, 100.0, PollEvents::default());
    let mut events = Vec::new();
    let end = run.step(
        t(100.1),
        Input::Ctl(EngineLine::parse("T 7")),
        &board,
        &stop_when,
        &mut tally,
        &mut events,
    );
    assert_eq!(
        (end, std::mem::take(&mut events)),
        (None, vec![CtlEvent::Stop, CtlEvent::Token { id: 7, logprobs: None }]),
        "the STOP at the T and the T itself, in that order (P1101-1106): invariant 2"
    );
    let end = run.step(
        t(100.2),
        Input::Ctl(EngineLine::parse("T 8")),
        &board,
        &stop_when,
        &mut tally,
        &mut events,
    );
    assert_eq!(
        (end, events),
        (None, vec![CtlEvent::Token { id: 8, logprobs: None }]),
        "and never again"
    );
}

#[test]
fn stop_soon_sends_at_the_loop_top_of_a_solo_run_only() {
    let flags = PollEvents {
        stop_soon: true,
        ..Default::default()
    };
    let (_solo, events) = CtlRun::new(true, 0.0, 0, t(10.0), false, flags);
    assert_eq!(events, [CtlEvent::Stop], "solo: the loop top sends (P1080-1082)");
    let (_admission, events) = CtlRun::new(false, 0.0, 0, t(10.0), false, flags);
    assert!(events.is_empty(), "an admission read has no stop_soon branch (P1155)");
    let board = SlotBoard::new(2);
    let mut tally = Tally::default();
    let mut run = solo_run(0.0, 100.0, PollEvents::default());
    let mut events = Vec::new();
    run.step(t(100.1), Input::StopSoon, &board, &never, &mut tally, &mut events);
    assert_eq!(events, [CtlEvent::Stop], "the poll that sees stop_soon sends");
}

#[test]
fn admission_answers_end_the_read() {
    let board = SlotBoard::new(2);
    for (line, want) in [
        (
            "BADM 1 0",
            CtlEnd::Badm {
                cont: false,
                no_token_yet: false,
            },
        ),
        (
            "BADM 1 1",
            CtlEnd::Badm {
                cont: true,
                no_token_yet: false,
            },
        ),
        (
            "BADM 1 2",
            CtlEnd::Badm {
                cont: true,
                no_token_yet: true,
            },
        ),
        ("BWAIT 2", CtlEnd::Bwait),
    ] {
        let mut tally = Tally::default();
        let mut run = solo_run(0.0, 100.0, PollEvents::default());
        assert_eq!(ctl(&mut run, &board, &mut tally, 100.1, line), Some(want), "{line}");
        assert!(run.finished(), "{line}: the read ended");
    }
    // Python dispatches on the prefix even when the fields do not parse (P1135-1144): the
    // words are no codes it would read, so the read ends done, continuing with nothing.
    for (line, want) in [
        (
            "BADM x y",
            CtlEnd::Badm {
                cont: false,
                no_token_yet: false,
            },
        ),
        ("BWAIT z", CtlEnd::Bwait),
    ] {
        let mut tally = Tally::default();
        let mut run = solo_run(0.0, 100.0, PollEvents::default());
        assert_eq!(ctl(&mut run, &board, &mut tally, 100.1, line), Some(want), "{line}");
        assert!(run.finished(), "{line}: the read ended");
    }
}

#[test]
fn a_yielded_note_does_not_end_the_read() {
    let board = SlotBoard::new(2);
    let mut tally = Tally::default();
    let mut run = solo_run(0.0, 100.0, PollEvents::default());
    let events = ctl_events(&mut run, &board, &mut tally, 100.1, "YIELDED 1 42");
    assert_eq!(
        events,
        [CtlEvent::Yielded { slot: 1, read: 42 }],
        "noted as an event for the run to keep (P1151-1153)"
    );
    let events = ctl_events(&mut run, &board, &mut tally, 100.2, "T 1");
    assert_eq!(events, [CtlEvent::Token { id: 1, logprobs: None }], "the read goes on");
}

#[test]
fn done_ends_a_solo_read_and_only_notes_in_an_admission() {
    let board = SlotBoard::new(2);
    let mut tally = Tally::default();
    let mut admission = CtlRun::new(false, 0.0, 0, t(100.0), false, PollEvents::default()).0;
    assert!(ctl(&mut admission, &board, &mut tally, 100.1, "DONE 8 5 5.0 160.0 length").is_none());
    assert_eq!(
        tally.last.generated,
        Some(8),
        "a DONE on the way is still the last (P1145)"
    );
    assert!(
        !admission.finished(),
        "an admission read goes on after a DONE it is not of"
    );
}

#[test]
fn done_ends_a_solo_read_with_the_its_last_it_noted() {
    let board = SlotBoard::new(2);
    let mut tally = Tally::default();
    let mut run = solo_run(0.0, 100.0, PollEvents::default());
    let end = ctl(&mut run, &board, &mut tally, 100.1, "DONE 8 5 5.0 160.0 length");
    assert_eq!(
        end,
        Some(CtlEnd::Done),
        "the solo read is THIS request's: DONE ends it (P1145)"
    );
    assert!(run.finished(), "the read ended");
    assert_eq!(tally.last.generated, Some(8), "and the DONE is its last");
}

#[test]
fn an_err_marks_ctl_erred_and_dies_marks_died() {
    let board = SlotBoard::new(2);
    let mut tally = Tally::default();
    let mut run = solo_run(0.0, 100.0, PollEvents::default());
    let end = ctl(&mut run, &board, &mut tally, 100.1, "ERR nope");
    match end {
        Some(CtlEnd::Err(err)) => {
            assert_eq!(err.message, "nope", "the ERR text without its prefix (P1131)");
            assert!(
                !err.request,
                "no REQUEST_ERRS prefix: not the request's fault (P205-210)"
            );
        }
        other => panic!("an ERR is an Err end: {other:?}"),
    }
    assert!(run.ctl_erred(), "P1154-1156: it refused and is idle");
    let mut run = solo_run(0.0, 100.0, PollEvents::default());
    let mut events = Vec::new();
    let end = run.step(t(100.1), Input::Eof, &board, &never, &mut tally, &mut events);
    assert_eq!(end, Some(CtlEnd::Died), "line is None (P1099-1100)");
    assert!(!run.ctl_erred(), "dying is not refusing");
}

#[test]
fn silence_runs_from_max_of_heard_and_batch_progress() {
    let mut board = SlotBoard::new(2);
    let mut tally = Tally::default();
    // the plain window: silence 1 s, prompt 0 tokens -> expiry at heard + 1
    let mut run = solo_run(1.0, 100.0, PollEvents::default());
    assert_eq!(run.deadline(), Some(t(101.0)), "the expiry, before the 10 s beat");
    let (end, _) = tick(&mut run, &board, &mut tally, 100.99);
    assert_eq!(end, None);
    let (end, _) = tick(&mut run, &board, &mut tally, 101.0);
    assert_eq!(end, Some(CtlEnd::Silent), "the window closed (P1083-1086)");
    assert!(run.ctl_erred(), "a timeout sets _ctl_erred (P1133)");
    // the batch half: batch_progress moves the expiry later (P1088)
    board.progress_at = Some(t(100.5));
    let mut run = solo_run(1.0, 100.0, PollEvents::default());
    assert_eq!(
        run.deadline(),
        Some(t(101.0)),
        "before the first step the board is not yet read"
    );
    let (end, _) = tick(&mut run, &board, &mut tally, 101.4);
    assert_eq!(end, None, "max(100.0 heard, 100.5 progress) + 1 = 101.5");
    assert_eq!(run.deadline(), Some(t(101.5)), "the deadline says so too (invariant 5)");
    let (end, _) = tick(&mut run, &board, &mut tally, 101.5);
    assert_eq!(end, Some(CtlEnd::Silent));
}

#[test]
fn a_quiet_poll_beats_after_ten_seconds_and_idles() {
    let board = SlotBoard::new(2);
    let mut tally = Tally::default();
    let mut run = solo_run(0.0, 100.0, PollEvents::default());
    assert_eq!(
        run.deadline(),
        Some(t(110.0)),
        "silence 0 waits forever; the beat always comes"
    );
    let (end, events) = tick(&mut run, &board, &mut tally, 105.0);
    assert_eq!((end, stops(&events)), (None, 0));
    assert!(events.is_empty(), "a solo read has no idle() (P1532-1534)");
    let (end, events) = tick(&mut run, &board, &mut tally, 110.0);
    assert_eq!(
        (end, events),
        (None, vec![CtlEvent::Heartbeat]),
        "the 10 s beat (P1094-1095)"
    );
    let mut idle = CtlRun::new(true, 0.0, 0, t(100.0), true, PollEvents::default()).0;
    let (_, events) = tick(&mut idle, &board, &mut tally, 100.1);
    assert_eq!(events, [CtlEvent::Idle], "idle() on a poll that saw no line (P1094)");
}

#[test]
fn a_drain_reads_until_its_word_or_an_err() {
    let mut tally = Tally::default();
    let mut drain = DrainCtl::new(&["DONE"], 2.0, t(10.0));
    assert_eq!(drain.until(), &["DONE"][..]);
    assert_eq!(drain.deadline(), Some(t(12.0)));
    assert_eq!(
        drain.step(t(11.9), Input::Tick, &mut tally),
        None,
        "the window is not yet closed"
    );
    assert_eq!(
        drain.step(t(11.9), Input::Ctl(EngineLine::parse("T 1")), &mut tally),
        None
    );
    assert_eq!(
        drain.deadline(),
        Some(t(13.9)),
        "the window runs from the last line (P1186)"
    );
    assert_eq!(
        drain.step(
            t(12.0),
            Input::Ctl(EngineLine::parse("DONE 1 1 1.0 1.0 stop")),
            &mut tally
        ),
        Some(DrainEnd::Line(EngineLine::parse("DONE 1 1 1.0 1.0 stop")))
    );
    assert_eq!(
        tally.last.generated,
        Some(1),
        "a DONE on the way is the last (P1183-1185)"
    );
    let mut drain = DrainCtl::new(&["DONE"], 0.0, t(10.0));
    assert_eq!(drain.deadline(), None, "silence 0 waits forever (P1179-1182)");
    assert_eq!(drain.step(t(1000.0), Input::Tick, &mut tally), None);
    let mut drain = DrainCtl::new(&["DONE"], 2.0, t(10.0));
    assert_eq!(drain.step(t(12.0), Input::Tick, &mut tally), Some(DrainEnd::Silent));
    let mut drain = DrainCtl::new(&["DONE"], 2.0, t(10.0));
    assert_eq!(drain.step(t(10.1), Input::Eof, &mut tally), Some(DrainEnd::Eof));
    let mut drain = DrainCtl::new(&["DONE"], 2.0, t(10.0));
    let end = drain.step(t(10.1), Input::Ctl(EngineLine::parse("ERR nope")), &mut tally);
    assert!(matches!(end, Some(DrainEnd::Err(_))), "{end:?}");
    let mut drain = DrainCtl::new(&["DONE"], 2.0, t(10.0));
    let end = drain.step(t(10.1), Input::Ctl(EngineLine::parse("DONE junk")), &mut tally);
    assert!(
        matches!(end, Some(DrainEnd::Line(EngineLine::Other(_)))),
        "a DONE it cannot parse still starts with DONE (P1187): {end:?}"
    );
}
