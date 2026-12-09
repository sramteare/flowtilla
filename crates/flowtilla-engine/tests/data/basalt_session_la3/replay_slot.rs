//! Transcript replay of `BatchCore` over the five `slot_*` transcripts on a `--continuous`
//! engine (`tests/data/basalt/README.md`: a continuous engine runs even a lone request in a
//! slot, P1510-1512, so the wire shows the slot lines `BGEN`/`BADM`/`BT`/`BDONE`).  The `<`
//! lines feed the core exactly as [`super::replay::drive`] routes them - the `slot_one` case
//! lives next to the held-prompt replays in `replay.rs`; the rest are here under the 400-line
//! rule.  The `>` lines between `STATS` and `QUIT` are compared byte for byte in order, and the
//! `BDONE`'s finish/decode ms/draft counts (P1272-1286) plus the P1800 hold end each session.

use flowtilla_engine::basalt::session::batch::BatchCore;
use flowtilla_engine::basalt::session::{Core, End, SlotBoard};

use super::replay::{drive, last_fields, parse_transcript, replay_slot, Replay};
use super::support::{facts, spec, t};

#[test]
fn slot_cancel() {
    // Cancel after the 3rd token: the `Input::Cancel` BSTOPs the slot once (P1764-1766), the
    // window after it keeps its token in `out` unyielded (P1783-1788) so the P1800 hold counts
    // it, and the `BDONE ... cancel` ends done (P1803, P1818).
    let (core, parsed, replay, board) = replay_slot("slot_cancel", &spec("LONGREPLY", 200, ""), Some(3));
    assert_eq!(
        parsed.want_sends,
        [
            "PROMPTI 76,79,78,71,82,69,80,76,89",
            "PMATCH 1",
            "BGEN 0 200 #1",
            "BSTOP 0",
            "PFREE 1"
        ],
        "slot_cancel: the BSTOP sits between the BGEN and the PFREE, once"
    );
    assert_eq!(replay.sends, parsed.want_sends, "slot_cancel: Sends");
    assert_eq!(replay.ends.len(), 1, "slot_cancel: one End");
    let End::Done { last } = &replay.ends[0] else {
        panic!("slot_cancel: {:?}", replay.ends);
    };
    assert_eq!(
        last_fields(last),
        (Some(5), Some(9), Some("cancel".to_string())),
        "slot_cancel: BDONE 0 5 cancel over the prompt DONE's prompt_tokens"
    );
    assert_eq!(last.decode_ms, Some(1.0), "slot_cancel: the BDONE's decode ms");
    assert_eq!(
        board.held[0], 13,
        "slot_cancel: P1800 holds 9 + 5 - gen0(0) - 1 = 13 (the withheld token stays in out)"
    );
    assert!(board.cancelled[0], "slot_cancel: P1800-1801 the hold is cancelled");
    assert!(core.finished(), "slot_cancel: finished");
}

#[test]
fn slot_draft_counts() {
    let (core, parsed, replay, board) = replay_slot("slot_draft_counts", &spec("hello", 8, ""), None);
    assert_eq!(
        parsed.want_sends,
        ["PROMPTI 104,101,108,108,111", "PMATCH 1", "BGEN 0 8 #1", "PFREE 1"],
        "slot_draft_counts: --draft-counts changes only the BDONE, not the head"
    );
    assert_eq!(replay.sends, parsed.want_sends, "slot_draft_counts: Sends");
    let End::Done { last } = &replay.ends[0] else {
        panic!("slot_draft_counts: {:?}", replay.ends);
    };
    assert_eq!(
        last_fields(last),
        (Some(8), Some(5), Some("length".to_string())),
        "slot_draft_counts: the BDONE"
    );
    assert_eq!(
        (last.drafts_accepted, last.drafts_offered),
        (Some(7), Some(14)),
        "slot_draft_counts: BDONE 0 8 length 1.0 7 14 (P1279-1280)"
    );
    assert_eq!(board.held[0], 12, "slot_draft_counts: P1800 holds 5 + 8 - 0 - 1 = 12");
    assert!(core.finished(), "slot_draft_counts: finished");
}

#[test]
fn slot_sampling() {
    let keys = " temperature=0.7 top_p=0.9 top_k=40 penalty_repeat=1.1 penalty_last_n=64 seed=7";
    let (core, parsed, replay, board) = replay_slot("slot_sampling", &spec("hello", 8, keys), None);
    assert_eq!(
        parsed.want_sends,
        [
            "PROMPTI 104,101,108,108,111",
            "PMATCH 1",
            "BGEN 0 8 temperature=0.7 top_p=0.9 top_k=40 penalty_repeat=1.1 penalty_last_n=64 seed=7 #1",
            "PFREE 1"
        ],
        "slot_sampling: the slot BGEN carries the sampling keys"
    );
    assert_eq!(replay.sends, parsed.want_sends, "slot_sampling: Sends");
    let End::Done { last } = &replay.ends[0] else {
        panic!("slot_sampling: {:?}", replay.ends);
    };
    assert_eq!(
        last_fields(last),
        (Some(8), Some(5), Some("length".to_string())),
        "slot_sampling: the BDONE"
    );
    assert_eq!(board.held[0], 12, "slot_sampling: P1800 holds 5 + 8 - 0 - 1 = 12");
    assert!(core.finished(), "slot_sampling: finished");
}

#[test]
fn slot_drafts_windows_two_sessions() {
    // Two requests, one after the other on one continuous board: `BGEN 0` then `BGEN 1`,
    // `--bdone-drafts --windows`, each ending on its own BDONE (README: requests are driven one
    // at a time, so the second claims the other slot after the first frees its own).
    let mut parsed = parse_transcript("slot_drafts_windows");
    let mut board = SlotBoard::new(2);
    let mut now = 1.0;
    let mut f = facts(300.0);
    f.batch.continuous = true; // P1499-1503
    let mut replay = Replay::default();
    let mut per = Vec::new();
    for spec in [spec("hello", 8, ""), spec("again", 8, "")] {
        let marks = (replay.sends.len(), replay.tokens.len());
        let (mut core, start) = BatchCore::start(&spec, &f, t(now));
        replay.take(start);
        drive(
            &mut core,
            &mut board,
            &mut parsed.engine_lines,
            &mut now,
            None,
            &mut replay,
        );
        assert!(core.finished(), "slot_two: session ends before the next starts");
        per.push((replay.sends[marks.0..].to_vec(), replay.tokens[marks.1..].to_vec()));
    }
    assert!(
        parsed.engine_lines.is_empty(),
        "slot_two: the whole transcript is replayed"
    );
    assert_eq!(replay.sends, parsed.want_sends, "slot_two: both requests' Sends");
    assert_eq!(
        per[0].0,
        ["PROMPTI 104,101,108,108,111", "PMATCH 1", "BGEN 0 8 #1", "PFREE 1"],
        "slot_two: hello's sends land in slot 0"
    );
    assert_eq!(
        per[1].0,
        ["PROMPTI 97,103,97,105,110", "PMATCH 2", "BGEN 1 8 #2", "PFREE 2"],
        "slot_two: again's sends land in the other slot"
    );
    assert_eq!(
        per[0].1,
        vec![107, 44, 32, 100, 111, 110, 101, 46],
        "slot_two: hello's tokens"
    );
    assert_eq!(
        per[1].1,
        vec![111, 107, 44, 32, 100, 111, 110, 101],
        "slot_two: again's tokens"
    );
    assert_eq!(replay.ends.len(), 2, "slot_two: one End per request");
    for (i, end) in replay.ends.iter().enumerate() {
        let End::Done { last } = end else {
            panic!("slot_two: end {i} is {:?}", replay.ends[i]);
        };
        assert_eq!(
            last_fields(last),
            (Some(8), Some(5), Some("length".to_string())),
            "slot_two: end {i} is the request's BDONE"
        );
        assert_eq!(last.decode_ms, Some(1.0), "slot_two: end {i} decode ms");
    }
    assert_eq!(board.held[0], 12, "slot_two: hello holds 5 + 8 - 0 - 1 = 12");
    assert_eq!(board.held[1], 12, "slot_two: again holds 5 + 8 - 0 - 1 = 12");
    assert!(board.busy.iter().all(|b| !*b), "slot_two: no slot left busy");
}
