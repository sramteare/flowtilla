#![allow(clippy::unwrap_used, clippy::expect_used)]

//! The PMATCH `:turn` goldens: the `apply_pmatch` reply half (process_slots.py:316-338, `_meet`)
//! and the `pick_slot` own-turn rule (process_slots.py:345-404) as the real Python printed them -
//! `tools/pmatch_turn_fixtures.py` over Basalt v0.10.0, `tests/data/basalt_pmatch_turn/meet.json`
//! (19 cases) and `pick_slot.json` (26 cases).  The JSON is the Python's own output: never edit it.

use std::str::FromStr;
use std::time::Duration;

use flowtilla_engine::basalt::session::batch::BatchCore;
use flowtilla_engine::basalt::session::{
    BatchFacts, Core, EngineFacts, InfoFacts, Input, Now, Output, Prompt, SessionSpec, SlotBoard, SlotMatch,
};
use flowtilla_engine::basalt::wire::{EngineLine, PmatchEntry};
use serde_json::Value;

const MEET: &str = include_str!("data/basalt_pmatch_turn/meet.json");
const PICK: &str = include_str!("data/basalt_pmatch_turn/pick_slot.json");
const NOTE: &str = include_str!("data/basalt_pmatch_turn/slot_choice_note.json");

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
    assert_eq!(cases.len(), 26, "the golden's case count");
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
    assert_eq!(cases.len(), 12, "the golden's case count");
    let bad: Vec<String> = cases.iter().filter_map(|c| note_case(c).err()).collect();
    assert!(
        bad.is_empty(),
        "slot_choice_note differs from Python:\n{}",
        bad.join("\n")
    );
}

fn now(secs: f64) -> Now {
    Now(Duration::from_secs_f64(secs))
}

fn facts() -> EngineFacts {
    EngineFacts {
        can_stop: true,
        silence_s: 300.0,
        info: InfoFacts::default(),
        eos_ids: Vec::new(),
        max_context: 8192,
        known_ctx: 8192,
        batch: BatchFacts::default(),
        slot_context: None,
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
