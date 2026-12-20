#![allow(clippy::unwrap_used, clippy::expect_used)]

//! The PMATCH `:turn` goldens: the `apply_pmatch` reply half (process_slots.py:316-338, `_meet`)
//! and the `pick_slot` own-turn rule (process_slots.py:345-404) as the real Python printed them -
//! `tools/pmatch_turn_fixtures.py` over Basalt v0.10.0, `tests/data/basalt_pmatch_turn/meet.json`
//! (19 cases) and `pick_slot.json` (26 cases).  The JSON is the Python's own output: never edit it.

use flowtilla_engine::basalt::session::board::SlotMatch;
use flowtilla_engine::basalt::session::SlotBoard;
use flowtilla_engine::basalt::wire::EngineLine;
use serde_json::Value;

const MEET: &str = include_str!("data/basalt_pmatch_turn/meet.json");
const PICK: &str = include_str!("data/basalt_pmatch_turn/pick_slot.json");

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
