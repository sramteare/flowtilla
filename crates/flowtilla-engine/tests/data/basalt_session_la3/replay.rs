//! Transcript replay of `BatchCore` over the four `heldprompt_solo_*` transcripts
//! (`tests/data/basalt/README.md`: `<` lines are the engine, `>` the commands between `STATS`
//! and `QUIT`, byte for byte).

use std::collections::VecDeque;
use std::fs;

use flowtilla_engine::basalt::session::batch::BatchCore;
use flowtilla_engine::basalt::session::{Core, End, Input, Output, SessionSpec, SlotBoard};
use flowtilla_engine::basalt::wire::{EngineLine, Last};

use super::support::{facts, spec, t};

pub struct Parsed {
    pub engine_lines: VecDeque<String>,
    pub want_sends: Vec<String>,
    pub want_tokens: Vec<i64>,
}

pub fn parse_transcript(name: &str) -> Parsed {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/basalt/transcripts");
    let text = fs::read_to_string(format!("{dir}/{name}.txt")).unwrap();
    let mut engine_lines = VecDeque::new();
    let mut want_sends = Vec::new();
    let mut want_tokens = Vec::new();
    let mut between = false;
    for raw in text.lines() {
        if let Some(l) = raw.strip_prefix("< ") {
            if l.starts_with("READY ") || l.starts_with("INFO ") {
                continue;
            }
            if let Some(id) = l.strip_prefix("T ") {
                want_tokens.push(id.trim().parse().unwrap());
            }
            engine_lines.push_back(l.to_string());
        } else if let Some(l) = raw.strip_prefix("> ") {
            if l == "STATS" {
                between = true;
            } else if l == "QUIT" {
                between = false;
            } else if between {
                want_sends.push(l.to_string());
            }
        }
    }
    Parsed {
        engine_lines,
        want_sends,
        want_tokens,
    }
}

/// What the core emitted while driven.
#[derive(Default)]
pub struct Replay {
    pub sends: Vec<String>,
    pub tokens: Vec<i64>,
    pub ends: Vec<End>,
}

impl Replay {
    pub fn take(&mut self, out: Vec<Output>) {
        for o in out {
            match o {
                Output::Send(cmd) => self.sends.push(cmd.to_line().trim_end_matches('\n').to_string()),
                Output::Token { id, .. } => self.tokens.push(id),
                Output::End(end) => self.ends.push(end),
                Output::Heartbeat
                | Output::Note(_)
                | Output::Progress(_)
                | Output::Counted { .. }
                | Output::KillEngine { .. } => {}
            }
        }
    }
}

/// Feed one core until it ends or the engine runs out of lines: PROMPT replies go to
/// `Input::Prompt` (P1902), the slot's `BT`/`BP`/`BDONE` lines to `Input::Slot` (the stream
/// reads its own slot's lines only, P1749, P1763-1769), every other line to the control stream
/// (P1092); `cancel_after` injects the cancel the scenario drives, once, as soon as that many
/// tokens have been yielded (a `BT` window yields several at a time, so it is a "at least" bound).
pub fn drive(
    core: &mut BatchCore,
    board: &mut SlotBoard,
    lines: &mut VecDeque<String>,
    now: &mut f64,
    cancel_after: Option<usize>,
    replay: &mut Replay,
) {
    let mut out = Vec::new();
    let mut cancel_sent = cancel_after.is_none();
    loop {
        let input = if !cancel_sent && replay.tokens.len() >= cancel_after.unwrap_or(usize::MAX) {
            cancel_sent = true;
            Input::Cancel
        } else if core.finished() {
            break;
        } else {
            let Some(line) = lines.pop_front() else { break };
            *now += 0.001;
            let parsed = EngineLine::parse(&line);
            if matches!(parsed, EngineLine::PromptHandle { .. } | EngineLine::PromptErr(_)) {
                Input::Prompt(parsed)
            } else if matches!(
                parsed,
                EngineLine::Bt { .. } | EngineLine::Bp { .. } | EngineLine::Bdone(_)
            ) {
                Input::Slot(parsed)
            } else {
                Input::Ctl(parsed)
            }
        };
        core.step(t(*now), input, board, &mut out);
        replay.take(std::mem::take(&mut out));
    }
}

pub fn last_fields(last: &Last) -> (Option<i64>, Option<i64>, Option<String>) {
    (last.generated, last.prompt_tokens, last.finish.clone())
}

pub fn replay_one(name: &str, spec: &SessionSpec, cancel_after: Option<usize>) -> (BatchCore, Parsed, Replay) {
    let mut parsed = parse_transcript(name);
    let mut board = SlotBoard::new(2); // --max-running 2
    let mut now = 1.0;
    let (mut core, start) = BatchCore::start(spec, &facts(300.0), t(now));
    let mut replay = Replay::default();
    replay.take(start);
    drive(
        &mut core,
        &mut board,
        &mut parsed.engine_lines,
        &mut now,
        cancel_after,
        &mut replay,
    );
    (core, parsed, replay)
}

#[test]
fn heldprompt_solo_one_and_draft_counts() {
    let want = (Some(8_i64), Some(5_i64), Some("length".to_string()));
    for name in ["heldprompt_solo_one", "heldprompt_solo_draft_counts"] {
        let (core, parsed, replay) = replay_one(name, &spec("hello", 8, ""), None);
        assert_eq!(replay.sends, parsed.want_sends, "{name}: Sends");
        assert_eq!(replay.tokens, parsed.want_tokens, "{name}: every T is yielded");
        assert_eq!(replay.ends.len(), 1, "{name}: one End");
        let End::Done { last } = &replay.ends[0] else {
            panic!("{name}: {:?}", replay.ends);
        };
        assert_eq!(last_fields(last), want, "{name}: DONE fields");
        if name.ends_with("draft_counts") {
            assert_eq!((last.drafts_accepted, last.drafts_offered), (Some(8), Some(16)));
        }
        assert!(core.finished(), "{name}: finished");
    }
}

#[test]
fn heldprompt_solo_cancel() {
    let (_, parsed, replay) = replay_one("heldprompt_solo_cancel", &spec("LONGREPLY", 200, ""), Some(3));
    assert_eq!(
        parsed.want_sends,
        [
            "PROMPTI 76,79,78,71,82,69,80,76,89",
            "PMATCH 1",
            "GEN 200 #1",
            "STOP",
            "PFREE 1"
        ]
    );
    assert_eq!(
        replay.sends, parsed.want_sends,
        "cancel: the STOP sits behind the 3 tokens"
    );
    assert_eq!(
        replay.tokens, parsed.want_tokens,
        "cancel: the T that carries a stop is still yielded (P1101-1106)"
    );
    let End::Done { last } = &replay.ends[0] else {
        panic!("cancel: {:?}", replay.ends);
    };
    assert_eq!(
        last_fields(last),
        (Some(4), Some(9), Some("cancel".to_string())),
        "cancel: the DONE"
    );
}

#[test]
fn heldprompt_solo_two_sessions_on_one_board() {
    let mut parsed = parse_transcript("heldprompt_solo_two");
    let mut board = SlotBoard::new(2);
    let mut now = 1.0;
    let mut replay = Replay::default();
    let mut per_session = Vec::new();
    for spec in [spec("hello", 8, ""), spec("again", 8, "")] {
        let marks = (replay.sends.len(), replay.tokens.len());
        let (mut core, start) = BatchCore::start(&spec, &facts(300.0), t(now));
        replay.take(start);
        drive(
            &mut core,
            &mut board,
            &mut parsed.engine_lines,
            &mut now,
            None,
            &mut replay,
        );
        assert!(core.finished(), "two: session ends before the next starts");
        assert!(
            board.ctl_free && board.waiting == 0,
            "two: the line is free for the next"
        );
        per_session.push((replay.sends[marks.0..].to_vec(), replay.tokens[marks.1..].to_vec()));
    }
    assert!(parsed.engine_lines.is_empty(), "two: the whole transcript is replayed");
    assert_eq!(replay.sends, parsed.want_sends, "two: both requests' Sends");
    assert_eq!(
        per_session[0].1,
        vec![107, 44, 32, 100, 111, 110, 101, 46],
        "two: hello's tokens"
    );
    assert_eq!(
        per_session[1].1,
        vec![111, 107, 44, 32, 100, 111, 110, 101],
        "two: again's tokens"
    );
    assert_eq!(
        per_session[0].0,
        ["PROMPTI 104,101,108,108,111", "PMATCH 1", "GEN 8 #1", "PFREE 1"]
    );
    assert_eq!(
        per_session[1].0,
        ["PROMPTI 97,103,97,105,110", "PMATCH 2", "GEN 8 #2", "PFREE 2"]
    );
    assert_eq!(replay.ends.len(), 2, "two: one End per request");
    assert!(
        replay.ends.iter().all(|e| matches!(e, End::Done { .. })),
        "two: both end done"
    );
    assert!(
        board.ctl_free && board.ctl_holder.is_none(),
        "two: board free at the end"
    );
    assert!(board.busy.iter().all(|b| !*b), "two: no slot left busy");
}

/// `replay_one` on a `--continuous` engine, where even a lone request runs in a slot
/// (P1510-1512), so the wire shows `BGEN`/`BADM`/`BT`/`BDONE` instead of the solo `GEN`/`DONE`.
/// Returns the board too: the `BDONE` hold (P1800) lands on it and no `>` line shows it.
pub fn replay_slot(
    name: &str,
    spec: &SessionSpec,
    cancel_after: Option<usize>,
) -> (BatchCore, Parsed, Replay, SlotBoard) {
    let mut parsed = parse_transcript(name);
    let mut board = SlotBoard::new(2); // --max-running 2
    let mut now = 1.0;
    let mut facts = facts(300.0);
    facts.batch.continuous = true; // P1499-1503: not alone - the admission takes a slot
    let (mut core, start) = BatchCore::start(spec, &facts, t(now));
    let mut replay = Replay::default();
    replay.take(start);
    drive(
        &mut core,
        &mut board,
        &mut parsed.engine_lines,
        &mut now,
        cancel_after,
        &mut replay,
    );
    (core, parsed, replay, board)
}

#[test]
fn slot_one() {
    let (core, parsed, replay, board) = replay_slot("slot_one", &spec("hello", 8, ""), None);
    assert_eq!(
        parsed.want_sends,
        ["PROMPTI 104,101,108,108,111", "PMATCH 1", "BGEN 0 8 #1", "PFREE 1"],
        "slot_one: the head is a slot BGEN, not a solo GEN"
    );
    assert_eq!(replay.sends, parsed.want_sends, "slot_one: Sends");
    assert_eq!(
        replay.tokens,
        vec![107, 44, 32, 100, 111, 110, 101, 46],
        "slot_one: the admission's `T` then the `BT` windows yield the eight tokens in order"
    );
    assert_eq!(replay.ends.len(), 1, "slot_one: one End");
    let End::Done { last } = &replay.ends[0] else {
        panic!("slot_one: {:?}", replay.ends);
    };
    assert_eq!(
        last_fields(last),
        (Some(8), Some(5), Some("length".to_string())),
        "slot_one: BDONE 0 8 length sets generated/finish over the prompt DONE's prompt_tokens"
    );
    assert_eq!(last.decode_ms, Some(1.0), "slot_one: the BDONE's decode ms");
    assert!(
        last.drafts_accepted.is_none() && last.drafts_offered.is_none(),
        "slot_one: no --draft-counts, the BDONE carries none (P1278)"
    );
    assert_eq!(board.held[0], 12, "slot_one: P1800 holds 5 + 8 - gen0(0) - 1 = 12");
    assert!(!board.busy[0], "slot_one: the end frees the slot");
    assert!(core.finished(), "slot_one: finished");
}
