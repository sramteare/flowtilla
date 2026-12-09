#![allow(clippy::unwrap_used, clippy::expect_used)]

//! The pure blocks of the LA3 run 1: the silence allowance (`allow.rs`, P74-82, 2050-2116, 1076-1094) and the
//! per-session usage tally (`tally.rs`, P751, 1287-1343).
//!
//! The tally's expected values are Python's own: `logs/harness_la3_r1.py` ran `_carry_run`,
//! `_note_first_reused` and `_carry_drafts` against a `SimpleNamespace` stub, and its prints are quoted in the
//! asserts.  Run 1's report carries the script and its full output.

use std::time::Duration;

use flowtilla_engine::basalt::session::allow::Allowance;
use flowtilla_engine::basalt::session::tally::{carry_drafts, Tally};
use flowtilla_engine::basalt::session::Now;
use flowtilla_engine::basalt::wire::Last;

fn t(s: f64) -> Now {
    Now(Duration::from_secs_f64(s))
}

#[derive(Clone, Copy)]
enum Event {
    /// Any line arriving: `heard` and `beat` move (process.py:2077).
    Heard(f64),
    /// A `T` line (process.py:2080-2081).
    Token,
    /// A well-formed `PT <n> <max_new>` (process.py:2084-2089).
    Pt(i64),
    /// A well-formed `PP` at read position, with the engine's own `tok/s` (process.py:2093-2099).
    Pp(i64, f64),
    /// A `RESUME <n>` (process.py:2123-2128).
    Resume(i64),
}

struct Row {
    name: &'static str,
    silence: f64,
    prompt_len: i64,
    events: &'static [Event],
    /// `allow` after the events.
    want_allow: f64,
    /// `expired(now, None)` at `t`, the second field being the expected answer.
    probe: (f64, bool),
}

const ROWS: &[Row] = &[
    // silence 0 is wait-forever: the formula's `if silence` branch is not taken and `expired` never fires
    // (process.py:2050-2051, 1076, 1083).
    Row {
        name: "silence 0 never expires (P2050-2051, 1076)",
        silence: 0.0,
        prompt_len: 1000,
        events: &[Event::Heard(0.0)],
        want_allow: 0.0,
        probe: (1.0e9, false),
    },
    // the first allowance is silence plus min(len, PP_CHUNK_MAX) / PP_FLOOR_TOK_S, so 40000 counts as 32768:
    // 300 + 655.36 s (process.py:76, 81, 2051).
    Row {
        name: "first allowance, capped at PP_CHUNK_MAX (P76, 81, 2051)",
        silence: 300.0,
        prompt_len: 40_000,
        events: &[Event::Heard(0.0)],
        want_allow: 300.0 + 32768.0 / 50.0,
        probe: (300.0 + 32768.0 / 50.0 - 1.0, false),
    },
    // a PP growing the allowance: the chunk since RESUME's 400 is 1000 tokens at 5 tok/s, and
    // max(silence, PP_SLACK * chunk / rate) = 600 s (process.py:2093-2099, 2123-2128).
    Row {
        name: "PP grows the allowance (P2093-2099)",
        silence: 300.0,
        prompt_len: 1000,
        events: &[Event::Heard(10.0), Event::Resume(400), Event::Pp(1400, 5.0)],
        want_allow: 600.0,
        probe: (609.999, false),
    },
    // a T resetting it to the plain silence after a PP had grown it (process.py:2080-2081).
    Row {
        name: "a T resets the allowance (P2080-2081)",
        silence: 300.0,
        prompt_len: 1000,
        events: &[Event::Heard(0.0), Event::Pp(1000, 5.0), Event::Token],
        want_allow: 300.0,
        probe: (299.0, false),
    },
    // the PT counting the engine-tokenized prompt: 100 + min(1000, 32768) / 50 = 120 s (process.py:2084-2089).
    Row {
        name: "PT counts the prompt in (P2084-2089)",
        silence: 100.0,
        prompt_len: 0,
        events: &[Event::Heard(0.0), Event::Pt(1000)],
        want_allow: 120.0,
        probe: (121.0, true),
    },
    // exactly at the boundary: `now >= heard + allow` expires, not `>` (process.py:2064-2068, 2074, 1083).
    Row {
        name: "expiry at the boundary, >= (P2064-2068, 2074, 1083)",
        silence: 10.0,
        prompt_len: 0,
        events: &[Event::Heard(0.0)],
        want_allow: 10.0,
        probe: (10.0, true),
    },
];

#[test]
fn allowance_table() {
    for row in ROWS {
        let mut a = Allowance::solo(row.silence, row.prompt_len, t(0.0));
        for event in row.events {
            match *event {
                Event::Heard(s) => a.heard(t(s)),
                Event::Token => a.on_token(),
                Event::Pt(n) => a.on_pt(n),
                Event::Pp(pos, rate) => a.on_pp(pos, rate),
                Event::Resume(n) => a.on_resume(n),
            }
        }
        assert_eq!(a.allow(), row.want_allow, "{}", row.name);
        let (now, want_expired) = row.probe;
        assert_eq!(a.expired(t(now), None), want_expired, "{}", row.name);
    }
}

#[test]
fn the_send_instant_stamps_heard_and_beat() {
    // Python stamps `heard = beat = time.monotonic()` right after the send (process.py:2052-2053, 1079):
    // starting at 0 would make the first heartbeat and the first silence check wrong.
    let a = Allowance::solo(300.0, 0, t(50.0));
    assert_eq!(a.deadline(None), Some(t(350.0))); // from the send, not from 0
    assert!(!a.beat_due(t(59.999))); // the first heartbeat is due 10 s after the send (P2077)
    assert!(a.beat_due(t(60.0)));
    let c = Allowance::control(300.0, 0, t(20.0));
    assert_eq!(c.deadline(None), Some(t(320.0))); // P1076-1079
}

#[test]
fn silence_zero_waits_forever_through_every_event() {
    let mut a = Allowance::solo(0.0, 0, t(0.0));
    a.heard(t(0.0));
    assert!(a.deadline(None).is_none());
    a.on_pt(1000); // the `else 0.0` branch (process.py:2089)
    assert_eq!(a.allow(), 0.0);
    a.on_pp(1000, 5.0); // the `silence > 0` guard keeps it (process.py:2097)
    assert_eq!(a.allow(), 0.0);
    assert!(a.deadline(None).is_none());
    assert!(!a.expired(t(1.0e9), None)); // process.py:2050, 2064
}

#[test]
fn progress_at_moves_the_window() {
    // the batch deadline runs from max(heard, batch_progress) (process.py:1083)
    let mut a = Allowance::control(300.0, 0, t(0.0));
    a.heard(t(0.0));
    assert!(!a.expired(t(299.0), None));
    assert!(a.expired(t(300.0), None)); // solo would expire here (P2074)
    assert!(!a.expired(t(400.0), Some(t(250.0)))); // the window runs from the later stamp
    assert!(!a.expired(t(549.999), Some(t(250.0)))); // not before max(heard, progress) + allow
    assert!(a.expired(t(550.0), Some(t(250.0)))); // P1083
    assert_eq!(a.deadline(Some(t(250.0))), Some(t(550.0)));
}

#[test]
fn deadline_is_the_first_yes() {
    // the glue's wake-up instant: expired() says yes exactly there (invariant 5)
    let mut a = Allowance::solo(300.0, 40_000, t(0.0));
    a.heard(t(5.0));
    let want = 5.0 + 300.0 + 32768.0 / 50.0; // P2051, P2064-2068
    assert_eq!(a.deadline(None), Some(t(want)));
    assert!(!a.expired(t(want - 0.001), None));
    assert!(a.expired(a.deadline(None).unwrap(), None));
}

#[test]
fn heartbeat_after_ten_seconds_of_quiet() {
    let mut a = Allowance::solo(300.0, 0, t(0.0));
    a.heard(t(0.0));
    assert!(!a.beat_due(t(9.999)));
    assert!(a.beat_due(t(10.0))); // process.py:2077
    a.beat(t(10.0)); // P2078
    assert!(!a.beat_due(t(19.999)));
    assert!(a.beat_due(t(20.0)));
    a.heard(t(30.0)); // any line moves the beat too (P2077)
    assert!(!a.beat_due(t(39.999)));
}

#[test]
fn pp_guards() {
    // neither a zero rate nor a chunk that goes backwards moves the allowance (process.py:2097:
    // `silence > 0 and rate > 0 and chunk > 0`)
    let mut a = Allowance::solo(300.0, 0, t(0.0));
    a.heard(t(0.0));
    a.on_pp(1000, 0.0);
    assert_eq!(a.allow(), 300.0);
    a.on_resume(500); // P2123-2128
    a.on_pp(100, 10.0); // a negative chunk
    assert_eq!(a.allow(), 300.0);
    assert_eq!(a.allow(), 300.0);
}

/// The `self.last` a DONE leaves behind, as `wire::parse_done` would build it (process.py:752-766).
fn done_last(prompt_ms: f64, drafts: Option<(i64, i64)>, reused: Option<i64>, windows: Option<i64>) -> Last {
    Last {
        generated: Some(8),
        prompt_tokens: Some(100),
        drafts_accepted: drafts.map(|(a, _)| a),
        drafts_offered: drafts.map(|(_, o)| o),
        reused,
        windows,
        prompt_ms: Some(prompt_ms),
        decode_ms: Some(40.0),
        finish: Some("eos".to_string()),
        ..Default::default()
    }
}

#[test]
fn tally_two_runs_then_a_final_one() {
    // the harness prints:
    //   after run1 carry_run: carry [2, 5, 4] first [3]
    //   after run2 carry_run: carry [5, 12, 10] first [3]
    //   after final carry_run: carry [0, 0, 0] first [] last {... 'reused': 3, 'prompt_ms': 175.0 ...}
    let mut tally = Tally::default();
    tally.note_done(done_last(100.0, Some((2, 5)), Some(3), Some(4)));
    assert_eq!(tally.read_ms, 100.0); // `read_ms` accumulates the DONE's prompt_ms (process.py:751)
    tally.carry_run(false);
    assert_eq!(tally.carry, [2, 5, 4]); // P1303-1307
    assert_eq!(tally.first, Some(3)); // the first run's reuse (P1319-1324)

    tally.run_started(); // Python takes `last0` at the same moment (P1302, 1321, 1331)
    tally.note_done(done_last(50.0, Some((3, 7)), Some(9), Some(6)));
    assert_eq!(tally.read_ms, 150.0);
    tally.note_first_reused();
    assert_eq!(tally.first, Some(3)); // `not first` holds only for the first run (P1321)
    tally.carry_run(false);
    assert_eq!(tally.carry, [5, 12, 10]); // P1303-1307

    tally.run_started();
    tally.note_done(done_last(25.0, None, None, None)); // drafts absent in this run
    assert_eq!(tally.read_ms, 175.0); // P751
    tally.carry_run(true);
    // `carry[:] = [0, 0, 0]` at the last run (process.py:1302) and `first.clear()` (P1336)
    assert_eq!(tally.carry, [0, 0, 0]);
    assert_eq!(tally.first, None);
    // the final last: run 3's DONE, no drafts and no windows of its own to grow (P1294-1300), with the first
    // run's reused and the read time of all runs (P1330-1336)
    let want = Last {
        reused: Some(3),
        prompt_ms: Some(175.0),
        ..done_last(25.0, None, None, None)
    };
    assert_eq!(tally.last, want);
}

#[test]
fn a_run_without_drafts_adds_nothing() {
    // the `is not None` guards (process.py:1292-1293): a run with neither drafts nor windows adds zero, and a
    // final run adds the zero carry to its own counts
    let mut tally = Tally::default();
    tally.note_done(done_last(60.0, None, Some(7), None));
    tally.carry_run(false);
    assert_eq!(tally.carry, [0, 0, 0]);
    assert_eq!(tally.first, Some(7));

    tally.run_started();
    tally.note_done(done_last(15.0, Some((1, 2)), Some(4), Some(3))); // windows present
    tally.carry_run(true);
    assert_eq!(tally.carry, [0, 0, 0]);
    let want = Last {
        reused: Some(7),
        prompt_ms: Some(75.0),
        ..done_last(15.0, Some((1, 2)), Some(4), Some(3))
    };
    assert_eq!(tally.last, want);
}

#[test]
fn carry_drafts_joins_both_ways() {
    // `_carry_drafts` alone (process.py:1287-1307)
    let mut carry = [2, 5, 4];
    let mut last = done_last(1.0, Some((1, 1)), None, Some(1));
    carry_drafts(&mut carry, &mut last, false); // the run adds to `carry`
    assert_eq!(carry, [3, 6, 5]);
    assert_eq!(last.drafts_accepted, Some(1));
    assert_eq!(last.windows, Some(1));
    carry_drafts(&mut carry, &mut last, true); // the last run joins `carry` into `last`
    assert_eq!(carry, [0, 0, 0]);
    assert_eq!(last.drafts_accepted, Some(4));
    assert_eq!(last.drafts_offered, Some(7));
    assert_eq!(last.windows, Some(6));
}

#[test]
fn the_flag_models_last_is_not_last0() {
    // Python's `last is not last0` (process.py:1302, 1321, 1331) is a per-session "a DONE/BDONE was parsed
    // since the run started" here
    let mut tally = Tally::default();
    assert!(!tally.done_parsed());
    tally.note_first_reused(); // `last is last0`: nothing of this run's yet (P1321)
    assert_eq!(tally.first, None);
    tally.note_done(done_last(10.0, None, Some(6), None));
    assert!(tally.done_parsed());
    tally.note_first_reused();
    assert_eq!(tally.first, Some(6));
    tally.run_started();
    assert!(!tally.done_parsed());
    let read_ms = tally.read_ms;
    tally.note_bdone(done_last(0.0, Some((1, 2)), None, Some(1))); // a BDONE parsed: it moves `last` and the
    assert!(tally.done_parsed()); // flag, never `read_ms` (process.py:1278-1286)
    assert_eq!(tally.read_ms, read_ms);
}
