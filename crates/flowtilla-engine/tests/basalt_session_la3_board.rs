#![allow(clippy::unwrap_used, clippy::expect_used)]

//! LA3 run 3: the `SlotBoard` (`board.rs`, P1345-1416 + P1867-2007 + `slots.py`).
//!
//! The `pick_slot` table (40 rows) and the `AdmissionQueue` sequences were printed by the real
//! code — `ProcessEngine.pick_slot` on a `types.SimpleNamespace` stub and the real queue — by
//! `logs/la3_r3_table.py` (the run's report carries its output); the rows are pasted below as
//! test data. The fairness rows of `try_take` and the `_meet` reply follow `process.py` by the
//! P-lines `board.rs` cites.

use flowtilla_engine::basalt::session::SlotMatch;
use flowtilla_engine::basalt::session::{
    AdmissionQueue, BatchFacts, EngineFacts, InfoFacts, SlotBoard, TakeResult, SHARED_HEAD_MIN, SOLO_AGAIN_MAX,
    SOLO_AGAIN_MIN_LEFT,
};
use flowtilla_engine::basalt::wire::{EngineLine, PmatchEntry};

const U: [f64; 4] = [0.0, 1.0, 2.0, 3.0];
const F: [bool; 4] = [false; 4];
const T_0: [bool; 4] = [true, false, false, false];
const T_1: [bool; 4] = [false, true, false, false];
const T_2: [bool; 4] = [false, false, true, false];
const T_3: [bool; 4] = [false, false, false, true];
const BUSY_01: [bool; 4] = [true, true, false, false];
const BUSY_02: [bool; 4] = [true, false, true, false];
const BUSY_ALL: [bool; 4] = [true; 4];

const NO: [Option<&str>; 4] = [None, None, None, None];
const A0: [Option<&str>; 4] = [Some("A"), None, None, None];
const A1: [Option<&str>; 4] = [None, Some("A"), None, None];
const A2: [Option<&str>; 4] = [None, None, Some("A"), None];
const A3: [Option<&str>; 4] = [None, None, None, Some("A")];
const A0A1: [Option<&str>; 4] = [Some("A"), Some("A"), None, None];
const A0A3: [Option<&str>; 4] = [Some("A"), None, None, Some("A")];
const B1: [Option<&str>; 4] = [None, Some("B"), None, None];
const ALL_B: [Option<&str>; 4] = [Some("B"), Some("B"), Some("B"), Some("B")];
const A0_B123: [Option<&str>; 4] = [Some("A"), Some("B"), Some("B"), Some("B")];
const A0_B1: [Option<&str>; 4] = [Some("A"), Some("B"), None, None];

/// One row's slot tables, exactly the stub's fields in `logs/la3_r3_table.py`.
#[derive(Clone, Copy)]
struct Tab {
    busy: [bool; 4],
    held: [i64; 4],
    used: [f64; 4],
    canc: [bool; 4],
    own: [Option<&'static str>; 4],
}

fn board4(t: &Tab) -> SlotBoard {
    let mut b = SlotBoard::new(4);
    for s in 0..4 {
        b.busy[s] = t.busy[s];
        b.held[s] = t.held[s];
        b.used[s] = t.used[s];
        b.cancelled[s] = t.canc[s];
        b.owner[s] = t.own[s].map(str::to_string);
    }
    b
}

// ---------------------------------------------------------------------------------------------
// 1. pick_slot: the Python table (P1946-1998, `logs/la3_r3_table.py`)
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Pick {
    t: Tab,
    meet: &'static [i64],
    size: i64,
    ses: Option<&'static str>,
    pin: bool,
    want: Option<usize>,
}

const fn case(
    t: Tab,
    meet: &'static [i64],
    size: i64,
    ses: Option<&'static str>,
    pin: bool,
    want: Option<usize>,
) -> Pick {
    Pick {
        t,
        meet,
        size,
        ses,
        pin,
        want,
    }
}

const fn tab(busy: [bool; 4], held: [i64; 4], used: [f64; 4], canc: [bool; 4], own: [Option<&'static str>; 4]) -> Tab {
    Tab {
        busy,
        held,
        used,
        canc,
        own,
    }
}

const PICK: &[Pick] = &[
    // own slots first: the longest held prefix, an empty slot, a cancelled turn's head (P1976-1983)
    case(
        tab(F, [10, 0, 0, 0], U, F, A0),
        &[10, 0, 0, 0],
        50,
        Some("A"),
        false,
        Some(0),
    ),
    case(
        tab(F, [10, 0, 0, 0], U, F, A0),
        &[10, 0, 0, 0],
        10,
        Some("A"),
        false,
        Some(1),
    ),
    case(
        tab(F, [20, 0, 0, 0], U, F, A0),
        &[15, 0, 0, 0],
        50,
        Some("A"),
        false,
        Some(1),
    ),
    case(
        tab(F, [0, 0, 300, 0], U, F, A1),
        &[0, 0, 0, 0],
        50,
        Some("A"),
        false,
        Some(1),
    ),
    case(
        tab(F, [0, 0, 400, 0], U, F, A0),
        &[0, 0, 400, 0],
        1000,
        Some("A"),
        false,
        Some(0),
    ),
    case(
        tab(F, [0, 0, 800, 0], U, T_2, A2),
        &[0, 0, 500, 0],
        1000,
        Some("A"),
        false,
        Some(2),
    ),
    case(
        tab(F, [0, 0, 800, 0], U, F, A2),
        &[0, 0, 500, 0],
        1000,
        Some("A"),
        false,
        Some(0),
    ),
    case(
        tab(F, [0, 0, 3000, 0], U, F, A2),
        &[0, 0, 2000, 0],
        4000,
        Some("A"),
        false,
        Some(0),
    ),
    case(
        tab(F, [100, 0, 0, 300], U, F, A0A3),
        &[100, 0, 0, 300],
        1000,
        Some("A"),
        false,
        Some(3),
    ),
    case(
        tab(F, [100, 100, 0, 0], U, F, A0A1),
        &[100, 100, 0, 0],
        500,
        Some("A"),
        false,
        Some(0),
    ),
    case(
        tab(T_0, [700, 0, 0, 0], U, F, A0A1),
        &[700, 0, 500, 0],
        1000,
        Some("A"),
        false,
        Some(1),
    ),
    case(
        tab(T_0, [0, 0, 0, 0], U, F, A0),
        &[0, 0, 0, 0],
        50,
        Some("A"),
        false,
        Some(1),
    ),
    case(
        tab(F, [0, 0, 0, 0], U, T_3, A3),
        &[0, 0, 0, 5],
        50,
        Some("A"),
        false,
        Some(3),
    ),
    // unowned: longest held prefix, a shared head, an empty slot, then the LRU (P1984-1986)
    case(
        tab(F, [500, 0, 0, 0], U, F, NO),
        &[500, 0, 0, 0],
        2000,
        None,
        false,
        Some(0),
    ),
    case(
        tab(F, [2000, 0, 0, 0], U, F, NO),
        &[1100, 0, 0, 0],
        3000,
        None,
        false,
        Some(0),
    ),
    case(
        tab(F, [0, 900, 0, 0], U, T_1, NO),
        &[0, 300, 0, 0],
        1000,
        None,
        false,
        Some(1),
    ),
    case(
        tab(F, [300, 0, 0, 0], U, F, NO),
        &[0, 0, 0, 0],
        50,
        None,
        false,
        Some(1),
    ),
    case(
        tab(F, [0, 0, 0, 0], [5.0, 1.0, 3.0, 2.0], F, NO),
        &[0, 0, 0, 0],
        50,
        None,
        false,
        Some(1),
    ),
    case(
        tab(F, [0, 0, 0, 0], [7.0, 3.0, 3.0, 9.0], F, NO),
        &[0, 0, 0, 0],
        50,
        None,
        false,
        Some(1),
    ),
    case(
        tab(F, [0, 0, 0, 0], [4.0, 4.0, 4.0, 4.0], F, NO),
        &[0, 0, 0, 0],
        50,
        None,
        false,
        Some(0),
    ),
    case(
        tab(F, [2000, 2000, 0, 0], U, T_1, NO),
        &[1200, 1200, 0, 0],
        3000,
        None,
        false,
        Some(1),
    ),
    case(
        tab(F, [2000, 2000, 0, 0], [5.0, 3.0, 9.0, 9.0], F, NO),
        &[1200, 1200, 0, 0],
        3000,
        None,
        false,
        Some(1),
    ),
    case(
        tab(F, [2000, 2000, 0, 0], [3.0, 3.0, 9.0, 9.0], F, NO),
        &[1200, 1200, 0, 0],
        3000,
        None,
        false,
        Some(0),
    ),
    case(
        tab(F, [2000, 0, 0, 0], U, F, NO),
        &[1000, 0, 0, 0],
        3000,
        None,
        false,
        Some(1),
    ),
    case(
        tab(F, [2000, 0, 0, 0], U, F, NO),
        &[1024, 0, 0, 0],
        3000,
        None,
        false,
        Some(0),
    ),
    // another session's slots: only when no unowned one is free (P1987)
    case(
        tab(F, [0, 500, 0, 0], U, F, B1),
        &[0, 500, 0, 0],
        2000,
        Some("A"),
        false,
        Some(0),
    ),
    case(
        tab(F, [500, 0, 0, 0], U, F, ALL_B),
        &[500, 0, 0, 0],
        2000,
        Some("A"),
        false,
        Some(0),
    ),
    case(
        tab(F, [0, 0, 0, 0], [9.0, 7.0, 8.0, 6.0], F, ALL_B),
        &[0, 0, 0, 0],
        50,
        Some("A"),
        false,
        Some(3),
    ),
    case(
        tab(F, [0, 500, 0, 0], U, F, A0_B123),
        &[0, 500, 0, 0],
        2000,
        Some("A"),
        false,
        Some(0),
    ),
    // pin_session (P1947-1949, 1980)
    case(
        tab(T_2, [0, 0, 0, 0], U, F, A2),
        &[0, 0, 0, 0],
        50,
        Some("A"),
        true,
        None,
    ),
    case(
        tab(F, [0, 0, 500, 0], U, F, A2),
        &[0, 0, 0, 0],
        50,
        Some("A"),
        true,
        Some(2),
    ),
    case(
        tab(F, [0, 0, 3000, 0], U, F, A2),
        &[0, 0, 2000, 0],
        4000,
        Some("A"),
        true,
        Some(2),
    ),
    case(tab(F, [0, 0, 500, 0], U, F, A2), &[0, 0, 0, 0], 50, None, true, Some(0)),
    case(
        tab(T_1, [0, 0, 0, 0], U, F, B1),
        &[0, 0, 0, 0],
        50,
        Some("A"),
        true,
        Some(0),
    ),
    case(
        tab(BUSY_01, [0, 0, 0, 0], U, F, A0_B1),
        &[0, 0, 0, 0],
        50,
        Some("A"),
        true,
        None,
    ),
    // nothing free, degenerate prompts
    case(
        tab(BUSY_ALL, [0, 0, 0, 0], U, F, NO),
        &[0, 0, 0, 0],
        50,
        Some("A"),
        false,
        None,
    ),
    case(tab(F, [10, 0, 0, 0], U, F, NO), &[10, 0, 0, 0], 0, None, false, Some(1)),
    case(tab(F, [0, 0, 0, 0], U, F, NO), &[0, 0, 0, 0], 50, None, false, Some(0)),
    case(
        tab(F, [500, 0, 0, 0], U, F, NO),
        &[500, 0, 0, 0, 999],
        2000,
        None,
        false,
        Some(0),
    ),
    case(
        tab(BUSY_02, [900, 0, 400, 0], U, F, NO),
        &[900, 0, 400, 0],
        1000,
        None,
        false,
        Some(1),
    ),
];

#[test]
fn pick_slot_matches_python() {
    let mut bad: Vec<String> = Vec::new();
    for (i, c) in PICK.iter().enumerate() {
        let board = board4(&c.t);
        let meet: Vec<SlotMatch> = c
            .meet
            .iter()
            .map(|&matched| SlotMatch { matched, turn: false })
            .collect();
        let got = board.pick_slot(&meet, c.size, c.ses, c.pin, None);
        if got != c.want {
            bad.push(format!("{i:02}: got {got:?}, Python {want:?}", want = c.want));
        }
    }
    assert!(bad.is_empty(), "pick_slot differs from Python:\n{}", bad.join("\n"));
}

#[test]
fn claim_binds_one_owner_per_slot() {
    let mut b = SlotBoard::new(2);
    b.claim_slot(0, Some("A".to_string()), Some(7));
    assert_eq!(b.owner[0].as_deref(), Some("A"));
    assert_eq!(b.thread[0], Some(7));
    b.claim_slot(0, Some("B".to_string()), Some(8)); // one slot, one owner: A is dropped (P2000-2007)
    assert_eq!((b.owner[0].as_deref(), b.thread[0]), (Some("B"), Some(8)));
    assert_eq!(b.owner[1], None);
    b.claim_slot(1, None, Some(9)); // no session: the slot is taken, nobody is bound (P2004-2005)
    assert_eq!((b.owner[1].as_deref(), b.thread[1]), (None, Some(9)));
    // a session keeps every slot it took: parallel agents run in several slots at once
    b.claim_slot(1, Some("B".to_string()), Some(10));
    assert_eq!((b.owner[0].as_deref(), b.owner[1].as_deref()), (Some("B"), Some("B")));
}

// ---------------------------------------------------------------------------------------------
// 2. AdmissionQueue: the Python sequences (slots.py, `logs/la3_r3_table.py`)
// ---------------------------------------------------------------------------------------------

#[test]
fn admission_fifo_is_first_come() {
    let mut q = AdmissionQueue::default();
    assert!(q.may_go(99)); // the empty line: `not self.waiters` (slots.py:39-41)
    let (w1, w2, w3) = (q.join(), q.join(), q.join());
    assert_eq!((w1, w2, w3), (0, 1, 2));
    assert_eq!(q.len(), 3);
    assert_eq!((q.may_go(w1), q.may_go(w2), q.may_go(w3)), (true, false, false));
    q.leave(w2);
    q.leave(w2); // not a waiter: a no-op (slots.py:35-37)
    assert_eq!(q.len(), 2);
    assert_eq!((q.may_go(w1), q.may_go(w3)), (true, false));
    q.leave(w1);
    assert!(q.may_go(w3));
    let w4 = q.join();
    assert_eq!(w4, 3); // Python's `itertools.count` never reuses a ticket
    assert_eq!((q.may_go(w3), q.may_go(w4)), (true, false)); // the newcomer waits behind w3
    q.leave(w3);
    assert!(q.may_go(w4));
    q.leave(w4);
    assert!(q.is_empty() && q.may_go(7));
}

#[test]
fn admission_room_line_orders_by_arrival() {
    let mut q = AdmissionQueue::default();
    let (a1, a2, a3) = (q.arrive(), q.arrive(), q.arrive());
    assert_eq!((a1, a2, a3), (0, 1, 2));
    assert!(q.room_may_ask(a1, 0, false)); // nobody waits for room: any request may ask
    q.room_refused(a1, 7);
    assert!(!q.room_may_ask(a1, 7, false)); // asked at `ends` 7: wait for the next slot end
    assert!(q.room_may_ask(a1, 7, true)); // ... unless no slot runs at all
    assert!(q.room_may_ask(a1, 8, false)); // a slot ended since the ask
    q.room_refused(a1, 8);
    q.room_refused(a2, 6); // a2 asked once too: it keeps its own `ends`
    assert!(!q.room_may_ask(a2, 7, false)); // only the oldest asks (slots.py:52-59)
    assert!(!q.room_may_ask(a3, 8, false));
    assert!(!q.room_may_ask(a1, 8, false));
    q.room_leave(a1);
    assert!(q.room_may_ask(a2, 6, false)); // the new head asks at once: its `ends` reset (slots.py:66-72)
    q.room_refused(a2, 9);
    q.room_leave(a2);
    assert!(q.room_may_ask(a3, 9, false));
    q.room_leave(a3);
    assert!(q.room_may_ask(a1, 9, false)); // the line empty again
    q.room_leave(a1);
    q.room_leave(a1); // never in the line: a no-op
    assert!(q.room_empty());
}

// ---------------------------------------------------------------------------------------------
// 3. control-line fairness (P1345-1395)
// ---------------------------------------------------------------------------------------------

#[test]
fn a_much_shorter_waiter_goes_first() {
    let mut b = SlotBoard::new(2);
    let long = b.enter_waiting(Some("long".to_string()), 1000);
    let short = b.enter_waiting(Some("short".to_string()), 100);
    assert_eq!(b.waiting, 2);
    // the long read yields: a waiting prompt under half as long is not held behind it (P1362-1370)
    assert_eq!(b.try_take(long, None, true), TakeResult::NotYet);
    assert!(b.ctl_free && b.ctl_holder.is_none());
    assert_eq!((b.admitting, b.ctl_epoch), (0, 0));
    assert_eq!(b.waiting, 2); // NotYet changed nothing
                              // the short one takes the lines (P1366-1368 and the acquired finally, P1379-1387)
    assert_eq!(b.try_take(short, None, true), TakeResult::Taken);
    assert_eq!((b.waiting, b.admitting, b.ctl_epoch), (1, 1, 1));
    assert!(!b.ctl_free);
    assert_eq!(b.ctl_holder.as_deref(), Some("short"));
    // the engine died: nobody takes the lines (P1353-1355)
    assert_eq!(b.try_take(long, None, false), TakeResult::NotYet);
    // the lines are held: the long one waits (Python's `acquire` times out, P1366)
    assert_eq!(b.try_take(long, None, true), TakeResult::NotYet);
    // it releases: alone, it is its turn and it goes through (P1360, P1390-1394)
    b.release_control();
    assert_eq!((b.admitting, b.ctl_epoch), (0, 1));
    assert!(b.ctl_free && b.ctl_holder.is_none());
    assert_eq!(b.try_take(long, Some(0), true), TakeResult::Taken);
    assert_eq!(b.waiting, 0);
    // a spent ticket never takes anything
    assert_eq!(b.try_take(long, None, true), TakeResult::NotYet);
    b.release_control();
    // `_release_control` (P1389-1393) is unconditional: `self.ctl.release()` always runs, so a
    // release frees the lines whoever holds them (L3a-2)
    let anon = b.enter_waiting(None, 10);
    assert_eq!(b.try_take(anon, None, true), TakeResult::Taken);
    b.release_control(); // P1393: the lines go back no matter who releases
    assert!(b.ctl_free);
    assert_eq!(b.admitting, 0);
    b.release_control(); // once more: `admitting` is floored at 0 (P1391), the lines stay free
    assert_eq!(b.admitting, 0);
    assert!(b.ctl_free);
}

#[test]
fn after_epoch_lets_the_older_waiters_go_first() {
    let mut b = SlotBoard::new(2);
    let gone = b.enter_waiting(Some("a".to_string()), 500);
    assert_eq!(b.try_take(gone, None, true), TakeResult::Taken);
    b.release_control(); // ctl_epoch is 1
    let older = b.enter_waiting(Some("b".to_string()), 500);
    let younger = b.enter_waiting(Some("c".to_string()), 500); // saw ctl_epoch 1 before waiting
                                                               // c waits for the requests already in line: after_epoch 1 is not passed yet (P1360, 1651-1652)
    assert_eq!(b.try_take(younger, Some(1), true), TakeResult::NotYet);
    assert_eq!(b.try_take(older, None, true), TakeResult::Taken);
    b.release_control(); // the lines go back before c can have them (P1390-1394)
                         // the epoch moved while c waited: its turn (and it is the only one left, P1360)
    assert_eq!(b.try_take(younger, Some(1), true), TakeResult::Taken);
    assert_eq!((b.waiting, b.admitting, b.ctl_epoch), (0, 1, 3));
}

#[test]
fn a_cancelled_waiter_leaves_the_line() {
    let mut b = SlotBoard::new(1);
    let t1 = b.enter_waiting(Some("x".to_string()), 40);
    let t2 = b.enter_waiting(Some("y".to_string()), 30);
    assert_eq!(b.waiting, 2);
    assert_eq!(b.queue_depth(), 2); // waiting + admission (P1941-1944)
    let w = b.admission.join();
    assert_eq!(b.queue_depth(), 3);
    b.leave_waiting(t1); // the cancelled pass through the `finally` (P1379-1382)
    assert_eq!((b.waiting, b.queue_depth()), (1, 2));
    assert_eq!(b.try_take(t2, None, true), TakeResult::Taken); // alone: its turn, the line free
    assert_eq!(b.queue_depth(), 1); // the admission line still waits
    b.admission.leave(w);
    assert_eq!(b.queue_depth(), 0);
    // the spent ticket is worth nothing, and a double leave never takes waiting below 0
    assert_eq!(b.try_take(t1, None, true), TakeResult::NotYet);
    b.leave_waiting(t1);
    assert_eq!(b.waiting, 0);
}

#[test]
fn leave_waiting_after_a_take_never_double_decrements() {
    // `_take_control`'s `finally` (P1378-1387) runs ONCE per call: it removes the entry if
    // present and decrements `waiting` once. `try_take`'s Taken has already run it; a later
    // `leave_waiting` for that same ticket is not a second pass through the `finally`.
    let mut b = SlotBoard::new(2);
    let a = b.enter_waiting(Some("a".to_string()), 100);
    let _other = b.enter_waiting(Some("b".to_string()), 100);
    assert_eq!(b.waiting, 2);
    assert_eq!(b.try_take(a, None, true), TakeResult::Taken); // its `finally`: waiting 2 -> 1
    assert_eq!(b.waiting, 1);
    b.leave_waiting(a); // the entry is gone: that call's `finally` already ran
    assert_eq!(b.waiting, 1); // P1378-1387: one decrement per call
}

#[test]
fn release_control_frees_the_lines_unconditionally() {
    // Python's `_release_control` (P1389-1393) is unconditional: `admitting` drops (floored at
    // 0), everybody is woken and `self.ctl.release()` ALWAYS runs - it checks nobody. A release
    // must not leave the lines held because of the holder id so every later `try_take` is a
    // `NotYet` forever (L3a-2).
    let mut b = SlotBoard::new(2);
    let holder = b.enter_waiting(Some("a".to_string()), 10);
    let next = b.enter_waiting(Some("b".to_string()), 10);
    assert_eq!(b.try_take(holder, None, true), TakeResult::Taken);
    assert!(!b.ctl_free);
    b.release_control(); // P1393: nothing checks who releases
    assert!(b.ctl_free);
    assert_eq!((b.admitting, b.ctl_holder.as_deref()), (0, None));
    assert_eq!(b.try_take(next, None, true), TakeResult::Taken); // the lines are free again
}

// ---------------------------------------------------------------------------------------------
// 4. the `_meet` reply (P1921-1938)
// ---------------------------------------------------------------------------------------------

/// Parse a line through the wire, as the real path does, and return its entries and raw line.
fn parsed(line: &str) -> (Vec<Result<PmatchEntry, String>>, String) {
    let EngineLine::Pmatch { entries, raw, .. } = EngineLine::parse(line) else {
        panic!("{line} must parse as PMATCH");
    };
    (entries, raw)
}

fn sm(matched: i64, turn: bool) -> SlotMatch {
    SlotMatch { matched, turn }
}

#[test]
fn pmatch_reply_moves_idle_held() {
    let mut b = SlotBoard::new(3);
    b.busy[1] = true;
    let (entries, raw) = parsed("PMATCH 7 5:3 9:8 0:0");
    assert_eq!(
        b.apply_pmatch(&entries, 3, &raw).unwrap(),
        vec![sm(5, false), sm(9, false), sm(0, false)]
    );
    assert_eq!(b.held[0], 3); // idle: the engine's count corrects ours (P1932-1933)
    assert_eq!(b.held[1], 0); // busy: untouched
    assert_eq!(b.held[2], 0);
    // fewer words than slots: the rest stay 0, no held correction there
    let (entries, raw) = parsed("PMATCH 8 4:2");
    assert_eq!(
        b.apply_pmatch(&entries, 3, &raw).unwrap(),
        vec![sm(4, false), sm(0, false), sm(0, false)]
    );
    assert_eq!(b.held[0], 2);
    assert_eq!(b.held[2], 0);
    // words past `batch` are never read (P1930): a malformed one there is no error
    let (entries, raw) = parsed("PMATCH 9 1:1 oops");
    assert_eq!(b.apply_pmatch(&entries, 1, &raw).unwrap(), vec![sm(1, false)]);
    // malformed: Python's `EngineError` text (P1936-1938), the slots read before the bad word
    // keeping their correction as Python's loop leaves it
    let (entries, raw) = parsed("PMATCH 9 1:1 oops:1 2:2");
    let err = b.apply_pmatch(&entries, 3, &raw).unwrap_err();
    assert_eq!(
        err,
        "the engine's reply to a prompt was not understood: PMATCH 9 1:1 oops:1 2:2"
    );
    assert_eq!(b.held[0], 1);
    assert_eq!(b.held[2], 0);
    let (entries, raw) = parsed("PMATCH 9 1:2:3");
    assert!(b.apply_pmatch(&entries, 3, &raw).is_err()); // too many values
    let (entries, raw) = parsed("PMATCH 9 1");
    assert!(b.apply_pmatch(&entries, 3, &raw).is_err()); // too few
                                                         // a bare `PMATCH <handle>` answers all-zero without an error
    let (entries, raw) = parsed("PMATCH 10");
    assert_eq!(
        b.apply_pmatch(&entries, 2, &raw).unwrap(),
        vec![sm(0, false), sm(0, false)]
    );
}

// ---------------------------------------------------------------------------------------------
// 5. held-token counts and the solo window (P1867-1881, invariant 3)
// ---------------------------------------------------------------------------------------------

#[test]
fn hold_and_solo_kept_move_the_counts() {
    let mut b = SlotBoard::new(2);
    b.hold(0, 12, false);
    assert_eq!((b.held[0], b.epoch[0], b.cancelled[0]), (12, 1, false));
    b.hold(0, -5, true); // `max(0, int(count))` and the cancelled mark (P1869-1873)
    assert_eq!((b.held[0], b.epoch[0], b.cancelled[0]), (0, 2, true));
    b.hold(9, 5, false); // a slot the engine does not run: nothing moves
    assert_eq!(b.epoch[0], 2);

    // `_solo_kept`: the prompt and every token fed, all but the last (P1875-1881)
    b.solo_kept(Some(1), 5, 3, false, 777.0);
    assert_eq!((b.held[1], b.epoch[1], b.cancelled[1]), (7, 1, false));
    assert!((b.used[1] - 777.0).abs() < 1e-9);
    // no token came: the slot keeps nothing (Python's `... if gen else 0`)
    b.solo_kept(Some(1), 5, 0, true, 888.0);
    assert_eq!((b.held[1], b.epoch[1], b.cancelled[1]), (0, 2, true));
    // a run not in a slot: the tables do not move at all
    b.solo_kept(None, 5, 3, false, 999.0);
    assert_eq!((b.held[0], b.epoch[0]), (0, 2));
    assert!(b.used[0].abs() < 1e-9);
}

fn batch_facts() -> EngineFacts {
    EngineFacts {
        can_stop: false,
        silence_s: 300.0,
        info: InfoFacts::default(),
        eos_ids: Vec::new(),
        max_context: 4096,
        // P399/P436/P447: one READY names both figures - the same context.
        known_ctx: 4096,
        batch: BatchFacts {
            continuous: false,
            slot_cache: true,
            prefill_yield_media: false,
        },
        slot_context: Some(8192),
        generation: 0,
    }
}

#[test]
fn solo_again_needs_the_engine_right_and_the_slot_empty_of_others() {
    let mut f = batch_facts();
    let mut b = SlotBoard::new(2);
    b.busy[0] = true; // alone in a slot
    assert!(b.may_go_solo(100, 0, false, &f));
    assert!(!b.may_go_solo(100, 0, true, &f)); // embeddings never go solo again (P1400)
    assert!(!b.may_go_solo(100, SOLO_AGAIN_MAX, false, &f)); // at most twice (P1399)
    assert!(b.may_go_solo(100, SOLO_AGAIN_MAX - 1, false, &f));
    assert!(!b.may_go_solo(SOLO_AGAIN_MIN_LEFT - 1, 0, false, &f)); // too few tokens left (P1400)
    assert!(b.may_go_solo(SOLO_AGAIN_MIN_LEFT, 0, false, &f));
    f.batch.slot_cache = false;
    assert!(!b.may_go_solo(100, 0, false, &f)); // needs the slot cache (P1401)
    f.batch.slot_cache = true;
    f.batch.continuous = true;
    assert!(!b.may_go_solo(100, 0, false, &f)); // never on a continuous engine (P1401)
    f.batch.continuous = false;
    f.info.slot0_solo = true;
    assert!(!b.may_go_solo(100, 0, false, &f)); // slot 0 only, and solo is not slot-free (P1402)
    f.info.solo_any_slot = true;
    assert!(b.may_go_solo(100, 0, false, &f));
    // and only while the request really is alone (P1405-1408)
    let facts = batch_facts();
    let mut two = b.clone();
    two.busy[1] = true;
    assert!(!two.may_go_solo(100, 0, false, &facts)); // two busy slots
    let mut waiting = b.clone();
    let _t = waiting.enter_waiting(Some("w".to_string()), 9);
    assert!(!waiting.may_go_solo(100, 0, false, &facts)); // somebody waits for the lines
    let mut admitting = b.clone();
    let t = admitting.enter_waiting(Some("w".to_string()), 9);
    assert_eq!(admitting.try_take(t, None, true), TakeResult::Taken);
    assert!(!admitting.may_go_solo(100, 0, false, &facts)); // somebody admits
    let mut slot_line = b.clone();
    slot_line.admission.join();
    assert!(!slot_line.may_go_solo(100, 0, false, &facts)); // somebody waits for a slot
    let mut room_line = b.clone();
    let a = room_line.admission.arrive();
    room_line.admission.room_refused(a, 1);
    assert!(!room_line.may_go_solo(100, 0, false, &facts)); // somebody waits for room
                                                            // the read-only read never changes the board
    let before = b.clone();
    assert!(b.may_go_solo(100, 0, false, &f));
    assert_eq!(b, before);
}

#[test]
fn a_waiting_short_read_is_worth_giving_way() {
    let mut b = SlotBoard::new(2);
    assert!(!b.shorter_waiting(1000, 1)); // nobody waits
    let _w = b.enter_waiting(Some("s".to_string()), 500);
    assert!(b.shorter_waiting(1000, 1)); // under half as long, and a free slot (P1413-1415)
    assert!(!b.shorter_waiting(999, 1)); // 500 * 2 is not under 999
    b.busy[1] = true;
    assert!(b.shorter_waiting(1000, 1));
    assert!(!b.shorter_waiting(1000, 2)); // one free slot left, the read would need two
    b.busy[0] = true;
    assert!(!b.shorter_waiting(1000, 1)); // no free slot left to give
}

#[test]
fn the_constants_are_pythons() {
    assert_eq!(SHARED_HEAD_MIN, 1024); // P84
    assert_eq!(SOLO_AGAIN_MAX, 2); // P1396
    assert_eq!(SOLO_AGAIN_MIN_LEFT, 32); // P1397
}
