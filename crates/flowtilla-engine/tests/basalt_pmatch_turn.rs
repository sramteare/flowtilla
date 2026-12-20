#![allow(clippy::unwrap_used, clippy::expect_used)]

//! The PMATCH `:turn` goldens: the `apply_pmatch` reply half (process_slots.py:316-338, `_meet`)
//! and the `pick_slot` own-turn rule (process_slots.py:345-404) as the real Python printed them -
//! `tools/pmatch_turn_fixtures.py` over Basalt v0.10.0, `tests/data/basalt_pmatch_turn/meet.json`
//! (19 cases), `pick_slot.json` (37 cases, incl. the `prefer` hint),
//! `slot_choice_note.json` (13), `slot_hint.json` (9) and `stamp_slot.json` (3).
//! The JSON is the Python's own output: never edit it.

use std::str::FromStr;
use std::time::Duration;

use flowtilla_engine::basalt::session::batch::BatchCore;
use flowtilla_engine::basalt::session::{
    BatchFacts, Core, EngineFacts, InfoFacts, Input, Now, Output, Prompt, SessionSpec, SlotBoard, SlotMatch, SlotStamp,
};
use flowtilla_engine::basalt::wire::{Command, EngineLine, PmatchEntry};
use serde_json::Value;

const MEET: &str = include_str!("data/basalt_pmatch_turn/meet.json");
const PICK: &str = include_str!("data/basalt_pmatch_turn/pick_slot.json");
const NOTE: &str = include_str!("data/basalt_pmatch_turn/slot_choice_note.json");
const HINT: &str = include_str!("data/basalt_pmatch_turn/slot_hint.json");
const STAMP: &str = include_str!("data/basalt_pmatch_turn/stamp_slot.json");

fn bools(v: &Value) -> Vec<bool> {
    v.as_array()
        .expect("a JSON array")
        .iter()
        .map(|x| x.as_bool().expect("a bool"))
        .collect()
}

fn ints(v: &Value) -> Vec<i64> {
    v.as_array()
        .expect("a JSON array")
        .iter()
        .map(|x| x.as_i64().expect("an int"))
        .collect()
}

fn turns(v: &Value) -> Vec<usize> {
    v.as_array()
        .expect("a JSON array")
        .iter()
        .map(|x| usize::try_from(x.as_u64().expect("an index")).expect("a slot index"))
        .collect()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("a JSON array")
        .iter()
        .map(|x| x.as_f64().expect("a float"))
        .collect()
}

fn owners(v: &Value) -> Vec<Option<String>> {
    v.as_array()
        .expect("a JSON array")
        .iter()
        .map(|x| x.as_str().map(str::to_string))
        .collect()
}

/// One `_meet` reply through the real path: parse the case's line with the wire's
/// `EngineLine` parser, then call `apply_pmatch` with its typed entries. The reply is
/// Python's - the refusal text, or the folded meet - with the idle slots' held
/// corrected as read.
fn meet_case(c: &Value) -> Result<(), String> {
    let name = c["name"].as_str().expect("the case is named");
    let batch = usize::try_from(c["batch"].as_u64().expect("the batch")).expect("the batch");
    let line = c["line"].as_str().expect("the line");
    let EngineLine::Pmatch { entries, raw, .. } = EngineLine::parse(line) else {
        return Err(format!("{name}: wire did not parse the line as PMATCH"));
    };
    let mut board = SlotBoard::new(batch);
    board.busy = bools(&c["busy"]);
    board.held = ints(&c["held_before"]);
    let got = board.apply_pmatch(&entries, batch, &raw);
    let mut bad: Vec<String> = Vec::new();
    if let Some(want) = c.get("error") {
        match got {
            Err(err) => {
                if err != want.as_str().expect("the error text") {
                    bad.push(format!("error text: got {err:?}, Python {want:?}"));
                }
            }
            Ok(meet) => bad.push(format!("refused by Python, read Ok({meet:?})")),
        }
    } else {
        let want_meet = ints(&c["meet"]);
        let want_turns = turns(&c["turns"]);
        match got {
            Ok(meet) => {
                let got_meet: Vec<i64> = meet.iter().map(|s| s.matched).collect();
                if got_meet != want_meet {
                    bad.push(format!("meet: got {got_meet:?}, Python {want_meet:?}"));
                }
                let got_turns: Vec<usize> = meet
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.turn)
                    .map(|(b, _)| b)
                    .collect();
                if got_turns != want_turns {
                    bad.push(format!("turns: got {got_turns:?}, Python {want_turns:?}"));
                }
            }
            Err(err) => bad.push(format!("read by Python, refused: {err}")),
        }
    }
    let held_after = ints(&c["held_after"]);
    if board.held != held_after {
        bad.push(format!("held: got {:?}, Python {held_after:?}", board.held));
    }
    if bad.is_empty() {
        Ok(())
    } else {
        Err(format!("{name}: {}", bad.join("; ")))
    }
}

/// One `pick_slot` row: the 4-slot board the stub carried, and the slot Python picked (null: none).
fn pick_case(c: &Value) -> Result<(), String> {
    let name = c["name"].as_str().expect("the case is named");
    let mut board = SlotBoard::new(4);
    board.busy = bools(&c["busy"]);
    board.held = ints(&c["held"]);
    board.used = floats(&c["used"]);
    board.cancelled = bools(&c["cancelled"]);
    board.owner = owners(&c["owner"]);
    let want = c["want"].as_u64().map(|w| usize::try_from(w).expect("a slot"));
    let turn_set = turns(&c["turns"]);
    let meet: Vec<SlotMatch> = ints(&c["meet"])
        .into_iter()
        .enumerate()
        .map(|(b, matched)| SlotMatch {
            matched,
            turn: turn_set.contains(&b),
        })
        .collect();
    let got = board.pick_slot(
        &meet,
        c["size"].as_i64().expect("the size"),
        c["session"].as_str(),
        c["pin"].as_bool().expect("the pin flag"),
        c["prefer"].as_u64().map(|p| usize::try_from(p).expect("a prefer slot")),
    );
    if got == want {
        Ok(())
    } else {
        Err(format!("{name}: got {got:?}, Python {want:?}"))
    }
}

#[test]
fn meet_matches_python() {
    let v: Value = serde_json::from_str(MEET).expect("the golden parses");
    let cases = v["cases"].as_array().expect("the golden carries cases");
    assert_eq!(cases.len(), 19, "the golden's case count");
    let bad: Vec<String> = cases.iter().filter_map(|c| meet_case(c).err()).collect();
    assert!(bad.is_empty(), "apply_pmatch differs from Python:\n{}", bad.join("\n"));
}

#[test]
fn pick_slot_matches_python() {
    let v: Value = serde_json::from_str(PICK).expect("the golden parses");
    let cases = v["cases"].as_array().expect("the golden carries cases");
    assert_eq!(cases.len(), 37, "the golden's case count");
    let bad: Vec<String> = cases.iter().filter_map(|c| pick_case(c).err()).collect();
    assert!(bad.is_empty(), "pick_slot differs from Python:\n{}", bad.join("\n"));
}

/// One `slot_choice_note` row: the 4-slot board the stub carried, and the note
/// Python printed (null: none). The `turns` list folds into `SlotMatch.turn`.
fn note_case(c: &Value) -> Result<(), String> {
    let name = c["name"].as_str().expect("the case is named");
    let mut board = SlotBoard::new(4);
    board.busy = bools(&c["busy"]);
    board.held = ints(&c["held"]);
    board.owner = owners(&c["owner"]);
    let turn_set = turns(&c["turns"]);
    let meet: Vec<SlotMatch> = ints(&c["meet"])
        .into_iter()
        .enumerate()
        .map(|(b, matched)| SlotMatch {
            matched,
            turn: turn_set.contains(&b),
        })
        .collect();
    let got = board.slot_choice_note(
        usize::try_from(c["slot"].as_u64().expect("the slot")).expect("the slot"),
        &meet,
        c["size"].as_i64().expect("the size"),
        c["session"].as_str(),
    );
    let want = c["want"].as_str().map(str::to_string);
    if got == want {
        Ok(())
    } else {
        Err(format!("{name}: got {got:?}, Python {want:?}"))
    }
}

#[test]
fn slot_choice_note_matches_python() {
    let v: Value = serde_json::from_str(NOTE).expect("the golden parses");
    let cases = v["cases"].as_array().expect("the golden carries cases");
    assert_eq!(cases.len(), 13, "the golden's case count");
    let bad: Vec<String> = cases.iter().filter_map(|c| note_case(c).err()).collect();
    assert!(
        bad.is_empty(),
        "slot_choice_note differs from Python:\n{}",
        bad.join("\n")
    );
}

/// One `slot_hint` row: the stamp a previous pass left, and whether Python trusts it.
fn hint_case(c: &Value) -> Result<(), String> {
    let name = c["name"].as_str().expect("the case is named");
    let mut board = SlotBoard::new(4);
    board.epoch = ints(&c["epoch"]); // a shorter table stays shorter: the guard uses min(len)
    board.busy = bools(&c["busy"]);
    // a negative slot cannot be a `usize` stamp: Python's `0 <= b` guard rejects it
    if c["stamps"]
        .as_object()
        .and_then(|s| s.get("last_slot"))
        .is_some_and(|v| v.as_array().is_some_and(|a| a[0].as_i64().is_some_and(|s| s < 0)))
    {
        return if c["want"].is_null() {
            Ok(())
        } else {
            Err(format!("{name}: negative slot, Python {want:?}", want = c["want"]))
        };
    }
    let last = c["stamps"].as_object().and_then(|s| s.get("last_slot")).map(|v| {
        let a = v.as_array().expect("a stamp is a triple");
        SlotStamp {
            slot: usize::try_from(a[0].as_u64().expect("the stamp slot")).expect("the stamp slot"),
            gen: a[1].as_i64().expect("the stamp gen"),
            epoch: a[2].as_i64().expect("the stamp epoch"),
        }
    });
    let got = board.slot_hint(last, c["gen"].as_i64().expect("the gen"));
    let want = c["want"].as_u64().map(|w| usize::try_from(w).expect("a slot"));
    if got == want {
        Ok(())
    } else {
        Err(format!("{name}: got {got:?}, Python {want:?}"))
    }
}

#[test]
fn slot_hint_matches_python() {
    let v: Value = serde_json::from_str(HINT).expect("the golden parses");
    let cases = v["cases"].as_array().expect("the golden carries cases");
    assert_eq!(cases.len(), 9, "the golden's case count");
    let bad: Vec<String> = cases.iter().filter_map(|c| hint_case(c).err()).collect();
    assert!(bad.is_empty(), "slot_hint differs from Python:\n{}", bad.join("\n"));
}

/// One `stamp_slot` row: the stamp Python records for a pass ending in `slot`.
fn stamp_case(c: &Value) -> Result<(), String> {
    let name = c["name"].as_str().expect("the case is named");
    let mut board = SlotBoard::new(4);
    board.epoch = ints(&c["epoch"]);
    let got = board.stamp_slot(
        usize::try_from(c["slot"].as_u64().expect("the slot")).expect("the slot"),
        c["gen"].as_i64().expect("the gen"),
    );
    let want = c["want"].as_object().and_then(|w| w.get("last_slot")).map(|v| {
        let a = v.as_array().expect("a stamp is a triple");
        SlotStamp {
            slot: usize::try_from(a[0].as_u64().expect("the stamp slot")).expect("the stamp slot"),
            gen: a[1].as_i64().expect("the stamp gen"),
            epoch: a[2].as_i64().expect("the stamp epoch"),
        }
    });
    if got == want {
        Ok(())
    } else {
        Err(format!("{name}: got {got:?}, Python {want:?}"))
    }
}

#[test]
fn stamp_slot_matches_python() {
    let v: Value = serde_json::from_str(STAMP).expect("the golden parses");
    let cases = v["cases"].as_array().expect("the golden carries cases");
    assert_eq!(cases.len(), 3, "the golden's case count");
    let bad: Vec<String> = cases.iter().filter_map(|c| stamp_case(c).err()).collect();
    assert!(bad.is_empty(), "stamp_slot differs from Python:\n{}", bad.join("\n"));
}

fn now(secs: f64) -> Now {
    Now(Duration::from_secs_f64(secs))
}

fn facts() -> EngineFacts {
    EngineFacts {
        can_stop: true,
        silence_s: 300.0,
        // EU2 PR2: these goldens are a V010 engine's `:turn` replies.
        info: InfoFacts {
            pmatch_turn: true,
            ..InfoFacts::default()
        },
        eos_ids: Vec::new(),
        max_context: 8192,
        known_ctx: 8192,
        batch: BatchFacts::default(),
        slot_context: None,
        generation: 0,
    }
}

fn step(core: &mut BatchCore, board: &mut SlotBoard, at: f64, input: Input) -> Vec<Output> {
    let mut out = Vec::new();
    core.step(now(at), input, board, &mut out);
    out
}

/// Drive a max_new-1 request through `PROMPT`/`PMATCH` into the admission claim.
/// Slot 1 is busy and holds 3000; slot 0 is free. `match_1` is what the PMATCH
/// says slot 1 covers. Returns every output from the PROMPT reply on.
fn admit_with(board: &mut SlotBoard, match_1: i64) -> Vec<Output> {
    let spec = SessionSpec {
        prompt: Prompt::Ids(b"hello".iter().map(|&b| i64::from(b)).collect()),
        max_new: 1,
        keys: String::new(),
        embeddings: None,
        session: Some("A".to_string()),
        pin_session: false,
        last_slot: None,
    };
    let (mut core, _start) = BatchCore::start(&spec, &facts(), now(1.0));
    let mut out = step(
        &mut core,
        board,
        2.0,
        Input::Prompt(EngineLine::PromptHandle { handle: 1, n: 5000 }),
    );
    out.extend(step(
        &mut core,
        board,
        2.0,
        Input::Ctl(EngineLine::Pmatch {
            handle: 1,
            entries: vec![
                Ok(PmatchEntry {
                    matched: 100,
                    held: 0,
                    turn: false,
                }),
                Ok(PmatchEntry {
                    matched: match_1,
                    held: 3000,
                    turn: false,
                }),
            ],
            raw: String::new(),
        }),
    ));
    assert!(board.busy[0], "admission claimed slot 0");
    out
}

fn notes(out: &[Output]) -> Vec<&String> {
    out.iter()
        .filter_map(|o| if let Output::Note(s) = o { Some(s) } else { None })
        .collect()
}

#[test]
fn admission_emits_the_golden_note_once() {
    let mut board = SlotBoard::new(2);
    board.busy = vec![false, true];
    board.held = vec![0, 3000];
    let out = admit_with(&mut board, 2000);
    let parsed = Value::from_str(NOTE).expect("the golden parses");
    let golden = parsed
        .pointer("/cases")
        .and_then(Value::as_array)
        .expect("the golden carries cases")
        .iter()
        .find(|c| c["name"] == "busy best: it is busy")
        .and_then(|c| c["want"].as_str())
        .expect("the busy golden case");
    assert_eq!(notes(&out), vec![golden], "exactly one Note, the golden text");
}

#[test]
fn admission_emits_no_note_below_the_threshold() {
    let mut board = SlotBoard::new(2);
    board.busy = vec![false, true];
    board.held = vec![0, 3000];
    let out = admit_with(&mut board, 500);
    assert!(notes(&out).is_empty(), "no Note when m < SHARED_HEAD_MIN: {out:?}");
}

fn solo_any_facts() -> EngineFacts {
    solo_any_facts_gen(0)
}

fn solo_any_facts_gen(generation: i64) -> EngineFacts {
    EngineFacts {
        can_stop: true,
        silence_s: 300.0,
        info: InfoFacts {
            solo_any_slot: true,
            ..InfoFacts::default()
        },
        eos_ids: Vec::new(),
        max_context: 8192,
        known_ctx: 8192,
        batch: BatchFacts {
            slot_cache: true,
            ..BatchFacts::default()
        },
        slot_context: None,
        generation,
    }
}

fn solo_spec(last_slot: Option<SlotStamp>) -> SessionSpec {
    SessionSpec {
        prompt: Prompt::Ids(vec![1, 2, 3]),
        max_new: 5,
        keys: String::new(),
        embeddings: None,
        session: Some("A".to_string()),
        pin_session: false,
        last_slot,
    }
}

fn pmatch_all_zero() -> Input {
    Input::Ctl(EngineLine::Pmatch {
        handle: 1,
        entries: (0..4)
            .map(|_| {
                Ok(PmatchEntry {
                    matched: 0,
                    held: 0,
                    turn: false,
                })
            })
            .collect(),
        raw: String::new(),
    })
}

fn sgen_slot(out: &[Output]) -> Option<i64> {
    out.iter().find_map(|o| match o {
        Output::Send(Command::SGen { slot, .. }) => Some(*slot),
        Output::Send(_)
        | Output::Token { .. }
        | Output::Heartbeat
        | Output::Note(_)
        | Output::Progress(_)
        | Output::Counted { .. }
        | Output::KillEngine { .. }
        | Output::End(_) => None,
    })
}

/// Drive a pass to its solo pick and return the `SGen` slot it picked.
fn solo_pick_slot(core: &mut BatchCore, board: &mut SlotBoard) -> i64 {
    let mut out = step(
        core,
        board,
        2.0,
        Input::Prompt(EngineLine::PromptHandle { handle: 1, n: 5000 }),
    );
    out.extend(step(core, board, 2.0, pmatch_all_zero()));
    sgen_slot(&out).expect("the solo pick sends an SGen")
}

fn pmatch_300_in_slot_1() -> Input {
    Input::Ctl(EngineLine::Pmatch {
        handle: 1,
        entries: [
            Ok(PmatchEntry {
                matched: 0,
                held: 0,
                turn: false,
            }),
            Ok(PmatchEntry {
                matched: 300,
                held: 900,
                turn: false,
            }),
            Ok(PmatchEntry {
                matched: 0,
                held: 0,
                turn: false,
            }),
            Ok(PmatchEntry {
                matched: 0,
                held: 0,
                turn: false,
            }),
        ]
        .into_iter()
        .collect(),
        raw: String::new(),
    })
}

/// One pass ending in slot 1 (LRU first time), stamped; returns the stamp and
/// the board as the pass left it (slot 1 free, holding 900, epoch stamped).
fn stamped_first_pass() -> (SlotStamp, SlotBoard) {
    let mut board = SlotBoard::new(4);
    board.used = vec![10.0, 1.0, 2.0, 3.0];
    let (mut core, _) = BatchCore::start(&solo_spec(None), &solo_any_facts(), now(1.0));
    assert_eq!(solo_pick_slot(&mut core, &mut board), 1, "first pass: LRU picks slot 1");
    let out = step(
        &mut core,
        &mut board,
        3.0,
        Input::Ctl(EngineLine::parse("DONE 1 5000 1.0 1.0 length")),
    );
    assert!(
        out.iter().any(|o| matches!(o, Output::End(_))),
        "the pass ends: {out:?}"
    );
    let stamp = core.last_slot().expect("the solo-in-slot pass stamps slot 1");
    assert_eq!(stamp.slot, 1);
    assert_eq!(stamp.epoch, board.epoch[1], "the stamp is taken after _hold");
    assert!(!board.busy[1], "the pass freed its slot");
    board.held[1] = 900; // slot 1 holds more than the 300 match: no held prefix
    (stamp, board)
}

/// Drive a pass carrying `stamp` to its solo pick, with slot 0 the LRU empty slot.
fn pick_with_stamp(stamp: SlotStamp, board: &mut SlotBoard, at: f64) -> Option<i64> {
    board.used = vec![0.0, 10.0, 2.0, 3.0];
    let (mut core, _) = BatchCore::start(&solo_spec(Some(stamp)), &solo_any_facts(), now(at));
    let mut out = step(
        &mut core,
        board,
        at + 1.0,
        Input::Prompt(EngineLine::PromptHandle { handle: 1, n: 5000 }),
    );
    out.extend(step(&mut core, board, at + 1.0, pmatch_300_in_slot_1()));
    sgen_slot(&out)
}

#[test]
fn stamp_carries_to_the_next_pass_pick() {
    let (stamp, mut board) = stamped_first_pass();
    assert_eq!(
        pick_with_stamp(stamp, &mut board, 4.0),
        Some(1),
        "the hint picks the stamped slot over LRU"
    );
}

#[test]
fn stamp_void_when_another_request_used_the_slot() {
    let (stamp, mut board) = stamped_first_pass();
    assert_eq!(pick_with_stamp(stamp, &mut board, 4.0), Some(1));
    // Another request used slot 1 in between: its epoch moved, the hint is void.
    board.busy[1] = false; // the second pass's run is over
    board.ctl_free = true; // its control lines are back (end_run released them)
    board.admitting = 0;
    board.waiting = 0;
    board.epoch[1] += 1;
    assert_eq!(
        pick_with_stamp(stamp, &mut board, 6.0),
        Some(0),
        "epoch moved: LRU picks slot 0"
    );
}

fn pick_with_stamp_gen(stamp: SlotStamp, board: &mut SlotBoard, at: f64, generation: i64) -> Option<i64> {
    board.used = vec![0.0, 10.0, 2.0, 3.0];
    let (mut core, _) = BatchCore::start(&solo_spec(Some(stamp)), &solo_any_facts_gen(generation), now(at));
    let mut out = step(
        &mut core,
        board,
        at + 1.0,
        Input::Prompt(EngineLine::PromptHandle { handle: 1, n: 5000 }),
    );
    out.extend(step(&mut core, board, at + 1.0, pmatch_300_in_slot_1()));
    sgen_slot(&out)
}

#[test]
fn stamp_void_when_generation_moved_and_same_generation_honoured() {
    let (mut stamp, mut board) = stamped_first_pass();
    stamp.gen = 5;
    // The board's epoch still matches the stamp: only the generation differs.
    assert_eq!(stamp.epoch, board.epoch[1]);
    let mut same_board = board.clone();
    assert_eq!(
        pick_with_stamp_gen(stamp, &mut same_board, 4.0, 5),
        Some(1),
        "same generation: the hint picks the stamped slot over LRU"
    );
    assert_eq!(
        pick_with_stamp_gen(stamp, &mut board, 6.0, 6),
        Some(0),
        "generation moved: slot_hint is None and LRU picks slot 0"
    );
}

#[test]
fn admission_pick_with_a_stamp_prefers_the_stamped_slot() {
    // Slot 1 is stamped (gen 0, epoch 0) and covers 300 of a 5000-token
    // prompt while holding 900; slot 0 is the LRU empty slot. The admission
    // pick (`batch_admit.rs`) resolves `slot_hint` as `prefer`, so it claims
    // slot 1 over slot 0.
    let mut board = SlotBoard::new(3);
    board.held = vec![0, 900, 0];
    board.used = vec![0.0, 10.0, 2.0];
    let spec = SessionSpec {
        prompt: Prompt::Ids(b"hello".iter().map(|&b| i64::from(b)).collect()),
        max_new: 1,
        keys: String::new(),
        embeddings: None,
        session: Some("A".to_string()),
        pin_session: false,
        last_slot: Some(SlotStamp {
            slot: 1,
            gen: 0,
            epoch: 0,
        }),
    };
    let (mut core, _) = BatchCore::start(&spec, &facts(), now(1.0));
    step(
        &mut core,
        &mut board,
        2.0,
        Input::Prompt(EngineLine::PromptHandle { handle: 1, n: 5000 }),
    );
    let out = step(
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
                    matched: 300,
                    held: 900,
                    turn: false,
                }),
                Ok(PmatchEntry {
                    matched: 0,
                    held: 0,
                    turn: false,
                }),
            ],
            raw: String::new(),
        }),
    );
    assert!(board.busy[1], "admission claimed the stamped slot 1: {out:?}");
    assert!(!board.busy[0], "the LRU slot 0 was not taken: {out:?}");
}

#[test]
fn first_pass_stamp_carries_the_core_generation() {
    let mut board = SlotBoard::new(4);
    board.used = vec![10.0, 1.0, 2.0, 3.0];
    let (mut core, _) = BatchCore::start(&solo_spec(None), &solo_any_facts_gen(5), now(1.0));
    assert_eq!(solo_pick_slot(&mut core, &mut board), 1);
    let out = step(
        &mut core,
        &mut board,
        3.0,
        Input::Ctl(EngineLine::parse("DONE 1 5000 1.0 1.0 length")),
    );
    assert!(
        out.iter().any(|o| matches!(o, Output::End(_))),
        "the pass ends: {out:?}"
    );
    let stamp = core.last_slot().expect("the solo-in-slot pass stamps slot 1");
    assert_eq!(stamp.slot, 1);
    assert_eq!(stamp.gen, 5, "the stamp carries the core's generation, not 0");
}

fn pmatch_for(entries: &[(i64, i64)]) -> Input {
    Input::Ctl(EngineLine::Pmatch {
        handle: 1,
        entries: entries
            .iter()
            .map(|&(matched, held)| {
                Ok(PmatchEntry {
                    matched,
                    held,
                    turn: false,
                })
            })
            .collect(),
        raw: String::new(),
    })
}

#[test]
fn solo_pick_emits_exactly_one_note_before_the_send() {
    // The session's own slot 1 covers 2000 but holds 3000, so it is not
    // continued; the solo pick falls through to the unowned LRU slot 0.
    let mut board = SlotBoard::new(4);
    board.held = vec![0, 3000, 0, 0];
    board.owner[1] = Some("A".to_string());
    board.used = vec![0.0, 10.0, 2.0, 3.0];
    let (mut core, _) = BatchCore::start(&solo_spec(None), &solo_any_facts(), now(1.0));
    let mut out = step(
        &mut core,
        &mut board,
        2.0,
        Input::Prompt(EngineLine::PromptHandle { handle: 1, n: 5000 }),
    );
    out.extend(step(
        &mut core,
        &mut board,
        2.0,
        pmatch_for(&[(100, 0), (2000, 3000), (0, 0), (0, 0)]),
    ));
    let parsed = Value::from_str(NOTE).expect("the golden parses");
    let golden = parsed
        .pointer("/cases")
        .and_then(Value::as_array)
        .expect("the golden carries cases")
        .iter()
        .find(|c| c["name"] == "parts from it, no turn checkpoint")
        .and_then(|c| c["want"].as_str())
        .expect("the parts golden case");
    assert_eq!(notes(&out), vec![golden], "exactly one Note, the golden text: {out:?}");
    let note_at = out
        .iter()
        .position(|o| matches!(o, Output::Note(_)))
        .expect("a Note was emitted");
    let send_at = out
        .iter()
        .position(|o| matches!(o, Output::Send(Command::SGen { slot: 0, .. })))
        .expect("the SGen for slot 0 follows");
    assert!(note_at < send_at, "the Note precedes the Send: {out:?}");
}

#[test]
fn yield_pick_emits_exactly_one_note_before_the_byield() {
    // A GEN (no solo slot) whose heartbeat gives way: the yield pick also
    // falls through the session's own slot 1 to the LRU unowned slot 2.
    let mut board = SlotBoard::new(4);
    board.held = vec![0, 3000, 0, 0];
    board.owner[1] = Some("A".to_string());
    board.used = vec![0.0, 10.0, 2.0, 3.0];
    let (mut core, _) = BatchCore::start(&solo_spec(None), &facts(), now(1.0));
    step(
        &mut core,
        &mut board,
        2.0,
        Input::Prompt(EngineLine::PromptHandle { handle: 1, n: 5000 }),
    );
    step(
        &mut core,
        &mut board,
        2.0,
        pmatch_for(&[(100, 0), (2000, 3000), (0, 0), (0, 0)]),
    );
    board.busy[0] = true;
    board.enter_waiting(Some("B".to_string()), 2);
    let out = step(&mut core, &mut board, 12.5, Input::Tick);
    assert_eq!(
        out,
        vec![
            Output::Note(
                "slot 2 takes a prompt of 5000 tokens (holds 0 of it); slot 1 holds 2000 of them (3000 held) but is not continued: the prompt parts from it at token 2000 of 3000 and no turn checkpoint of it ends there"
                    .to_string(),
            ),
            Output::Send(Command::BYield { slot: 2 }),
            Output::Heartbeat,
        ],
        "exactly one Note, before the BYield and the Heartbeat"
    );
}

#[test]
fn ticket_refused_admission_emits_no_note() {
    // An older ticket waits first, so this request's ticket is not may_go:
    // the pick happens but no claim (and no Note) follows.
    let mut board = SlotBoard::new(2);
    board.busy = vec![false, true];
    board.held = vec![0, 3000];
    board.admission.join();
    let spec = SessionSpec {
        prompt: Prompt::Ids(b"hello".iter().map(|&b| i64::from(b)).collect()),
        max_new: 1,
        keys: String::new(),
        embeddings: None,
        session: Some("A".to_string()),
        pin_session: false,
        last_slot: None,
    };
    let (mut core, _) = BatchCore::start(&spec, &facts(), now(1.0));
    let mut out = step(
        &mut core,
        &mut board,
        2.0,
        Input::Prompt(EngineLine::PromptHandle { handle: 1, n: 5000 }),
    );
    out.extend(step(&mut core, &mut board, 2.0, pmatch_for(&[(100, 0), (2000, 3000)])));
    assert!(notes(&out).is_empty(), "a refused ticket emits no Note: {out:?}");
    assert!(!board.busy[0], "a refused ticket claims no slot: {out:?}");
    assert_eq!(board.admission.len(), 2, "both tickets still wait");
}
