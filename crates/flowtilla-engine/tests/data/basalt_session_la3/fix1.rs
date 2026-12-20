//! The independent review's findings, tested red before fixed (`logs/briefs/la3-r4-fix1.md`).
//! Each test's comment cites the `process.py` lines whose behaviour it asserts.

use flowtilla_engine::basalt::session::batch::BatchCore;
use flowtilla_engine::basalt::session::{
    Core, End, EngineFacts, InfoFacts, Input, Prompt, SessionError, SessionSpec, SlotBoard, TakeResult,
};
use flowtilla_engine::basalt::wire::EngineLine;

use super::replay::Replay;
use super::support::{facts, t};

/// The transcripts' facts with `INFO solo_any_slot`: the solo may claim a slot (P1504-1508).
fn facts_any_slot() -> EngineFacts {
    EngineFacts {
        info: InfoFacts {
            solo_any_slot: true,
            ..Default::default()
        },
        ..facts(300.0)
    }
}

fn spec(text: &str, max_new: i64) -> SessionSpec {
    SessionSpec {
        prompt: Prompt::Ids(text.as_bytes().iter().map(|&b| i64::from(b)).collect()),
        max_new,
        keys: String::new(),
        embeddings: None,
        session: None,
        pin_session: false,
        last_slot: None,
    }
}

fn fire(core: &mut BatchCore, board: &mut SlotBoard, now: f64, input: Input, log: &mut Replay) {
    let mut out = Vec::new();
    core.step(t(now), input, board, &mut out);
    log.take(out);
}

fn ctl_line(core: &mut BatchCore, board: &mut SlotBoard, now: f64, text: &str, log: &mut Replay) {
    fire(core, board, now, Input::Ctl(EngineLine::parse(text)), log);
}

/// Start and run through the PROMPT reply and the PMATCH answer: the alone decision sits right
/// after (P1902-1914, P1452-1460, P1491-1520).
fn to_solo(core: &mut BatchCore, board: &mut SlotBoard, log: &mut Replay) {
    fire(core, board, 1.1, Input::Prompt(EngineLine::parse("PROMPT 1 5")), log);
    ctl_line(core, board, 1.2, "PMATCH 1 0:0 0:0", log);
}

fn started(any_slot: bool) -> (BatchCore, SlotBoard, Replay) {
    let board = SlotBoard::new(2);
    let fact_set = if any_slot { facts_any_slot() } else { facts(300.0) };
    let (core, start) = BatchCore::start(&spec("hello", 8), &fact_set, t(1.0));
    let mut log = Replay::default();
    log.take(start);
    (core, board, log)
}

fn busy_count(board: &SlotBoard) -> usize {
    board.busy.iter().filter(|b| **b).count()
}

/// H1, P1855-1860: the finally of `_generate_batched` frees `reserved` on EVERY end -
/// `_solo_kept` when `reserved == solo_slot` (P1856-1857) and `slot_busy[reserved] = False`
/// always (P1858-1859). An `ERR` out of the solo read (P1154-1156: no drain, `request_err`)
/// ends the run with `reserved` still set: the slot must go free.
#[test]
fn an_err_after_sgen_frees_the_reserved_slot() {
    let (mut core, mut board, mut log) = started(true);
    to_solo(&mut core, &mut board, &mut log);
    assert_eq!(
        log.sends.last().map(String::as_str),
        Some("SGEN 0 8 #1"),
        "the claimed solo slot 0 (P1504-1508, P1510-1520)"
    );
    assert_eq!(busy_count(&board), 1, "the SGEN's slot is claimed");
    ctl_line(&mut core, &mut board, 1.3, "ERR boom", &mut log);
    assert!(
        matches!(&log.ends[..], [End::Error(SessionError::Engine { message, .. })] if message == "boom"),
        "{:?}",
        log.ends
    );
    assert_eq!(
        busy_count(&board),
        0,
        "P1855-1860: the finally frees the reserved slot on the ERR end"
    );
    assert!(
        board.held[0] > 0 || board.used[0] > 0.0,
        "P1856-1857: `_solo_kept` stamped the slot (reserved == solo_slot)"
    );
}

/// H1 with the consumer's close (P1845-1852: STOP and drain to the DONE, then the same
/// P1855-1860 release of `reserved`).
#[test]
fn a_consumer_left_after_sgen_frees_the_reserved_slot() {
    let (mut core, mut board, mut log) = started(true);
    to_solo(&mut core, &mut board, &mut log);
    ctl_line(&mut core, &mut board, 1.3, "T 7", &mut log);
    assert_eq!(log.tokens, vec![7], "the token before the close");
    fire(&mut core, &mut board, 1.4, Input::ConsumerLeft, &mut log);
    assert_eq!(
        log.sends.last().map(String::as_str),
        Some("STOP"),
        "P1846: the run drains to its DONE"
    );
    ctl_line(&mut core, &mut board, 1.5, "DONE 8 5 5.0 160.0 length", &mut log);
    assert!(matches!(&log.ends[..], [End::Done { .. }]), "{:?}", log.ends);
    assert_eq!(
        busy_count(&board),
        0,
        "P1855-1860: the close's finally frees the reserved slot too"
    );
}

/// H1 for the give-way reservation (P1536-1548: the BYIELD parks the read in a slot,
/// `reserved` set and `solo_slot` None): the ERR's finally (P1855-1860) still frees it,
/// without `_solo_kept` - P1856 demands `reserved == solo_slot`.
#[test]
fn an_err_after_byield_frees_the_reserved_slot() {
    let (mut core, mut board, mut log) = started(false);
    to_solo(&mut core, &mut board, &mut log);
    assert_eq!(
        log.sends.last().map(String::as_str),
        Some("GEN 8 #1"),
        "no slot claimed yet"
    );
    board.enter_waiting(Some("other".to_string()), 1); // a much shorter waiter (P1539)
    fire(&mut core, &mut board, 11.2, Input::Tick, &mut log); // the read's beat (P1094-1095)
    assert_eq!(
        log.sends.last().map(String::as_str),
        Some("BYIELD 0"),
        "the read parked in slot 0 (P1540-1547)"
    );
    assert_eq!(busy_count(&board), 1, "the parked read holds slot 0");
    ctl_line(&mut core, &mut board, 11.3, "ERR boom", &mut log);
    assert!(matches!(&log.ends[..], [End::Error(_)]), "{:?}", log.ends);
    assert_eq!(
        busy_count(&board),
        0,
        "P1858-1859: slot_busy[reserved] = False on the ERR end"
    );
}

/// H2, P1151-1153 + P1560-1562: the `YIELDED <slot> <read>` that follows the `BYIELD` must
/// reach the run - `_yielded` is what tells the after-DONE housekeeping the read gave way in
/// the reserved slot, so the run CONTINUES in it: `reserved` is handed to the continuation and
/// the reserved half of the finally (P1855-1860) must not free it.
#[test]
fn a_yielded_note_hands_the_slot_to_the_continuation() {
    let (mut core, mut board, mut log) = started(false);
    to_solo(&mut core, &mut board, &mut log);
    board.enter_waiting(Some("other".to_string()), 1);
    board.used[0] = 500.0; // slot 1 is the longest unused (P1540-1544: the pick prefers it)
    fire(&mut core, &mut board, 11.2, Input::Tick, &mut log);
    assert_eq!(
        log.sends.last().map(String::as_str),
        Some("BYIELD 1"),
        "parked in slot 1"
    );
    ctl_line(&mut core, &mut board, 11.3, "YIELDED 1 40", &mut log);
    ctl_line(&mut core, &mut board, 11.4, "DONE 8 5 5.0 160.0 length", &mut log);
    assert!(
        log.ends.is_empty(),
        "the read gave way: the run continues in the slot (P1560-1562) and re-asks for the \
         lines behind the waiting request (P1643-1652), it does not finish: {:?}",
        log.ends
    );
    assert_eq!(
        board.held[1], 40,
        "P1560-1562, P1644: the handoff gives the slot to the continuation and the give-way \
         `_hold`s the parked read back - the reserved half of the finally (P1855-1860) never \
         takes the slot back and never `_solo_kept`s it"
    );
    assert!(
        board.busy[1],
        "P1863-1866 frees the slot only at the end: the continuation holds it busy while it re-asks"
    );
    assert!(!board.busy[0], "the other slot was never taken");
}

/// L3, P1583: the continue Python reaches with `slot is None` sets `extra = list(out)` — the
/// next segment's prompt carries the tokens read so far, and `size()` (P1461) counts them.
#[test]
fn a_continued_run_carries_its_tokens_as_extra() {
    let (mut core, mut board, mut log) = started(false);
    to_solo(&mut core, &mut board, &mut log);
    for id in 1..=3 {
        ctl_line(&mut core, &mut board, 2.0 + f64::from(id), &format!("T {id}"), &mut log);
    }
    assert_eq!(
        core.size(),
        5,
        "n is the engine-reported size (P1470); tokens run into out, not n"
    );
    ctl_line(&mut core, &mut board, 6.0, "DONE 8 8 5.0 160.0 eos", &mut log);
    assert!(
        log.ends.is_empty(),
        "left = 8 - 3 > 0 and finish `eos` is none of stop/length/error: continue (P1571-1577): {:?}",
        log.ends
    );
    assert_eq!(
        log.sends.last().map(String::as_str),
        Some("BGEN 0 5 #1+1,2,3"),
        "P1667, P1672-1674: the admission sends `left = min(5, room)` with the extra ids in \
         the `ref()` (P1473-1474)"
    );
    assert_eq!(
        core.size(),
        8,
        "extra = list(out): the three read tokens join the size (P1583, P1470-1471)"
    );
}

/// L3, P1571/P1583: `extra` is set inside `if slot is None` - the continuation that takes the
/// slot it gave way into (P1560-1562) must NOT carry the tokens a second time.
#[test]
fn a_handed_off_run_carries_no_extra() {
    let (mut core, mut board, mut log) = started(false);
    to_solo(&mut core, &mut board, &mut log);
    board.enter_waiting(Some("other".to_string()), 1);
    board.used[0] = 500.0;
    fire(&mut core, &mut board, 11.2, Input::Tick, &mut log);
    assert_eq!(log.sends.last().map(String::as_str), Some("BYIELD 1"));
    ctl_line(&mut core, &mut board, 11.3, "YIELDED 1 40", &mut log);
    ctl_line(&mut core, &mut board, 11.4, "T 7", &mut log);
    ctl_line(&mut core, &mut board, 11.5, "DONE 8 41 5.0 160.0 eos", &mut log);
    assert!(
        log.ends.is_empty(),
        "the handoff continues in the slot, re-asking for the lines (P1643-1652): {:?}",
        log.ends
    );
    assert_eq!(
        core.size(),
        5,
        "slot is Some: no `extra = list(out)` on this path (P1571-1583)"
    );
    assert!(
        board.busy[1],
        "P1562 hands the slot to the continuation: it stays busy while the continuation holds it"
    );
}

/// H3, P1925-1938 with the finally (P1861, P1436): a consumer close during the `_meet` drain
/// lands at the generator's next suspension, not the close signal: the reply is still read and
/// applied, and only then does the request close - `Done` with the PFREE of the held prompt.
#[test]
fn a_consumer_left_during_matching_finishes_the_reply_then_closes() {
    let (mut core, mut board, mut log) = started(false);
    fire(
        &mut core,
        &mut board,
        1.1,
        Input::Prompt(EngineLine::parse("PROMPT 1 5")),
        &mut log,
    );
    assert_eq!(
        log.sends.last().map(String::as_str),
        Some("PMATCH 1"),
        "the _meet request (P1921)"
    );
    fire(&mut core, &mut board, 1.2, Input::ConsumerLeft, &mut log);
    assert!(
        log.ends.is_empty(),
        "the close waits for the drain's next suspension: {:?}",
        log.ends
    );
    ctl_line(&mut core, &mut board, 1.3, "PMATCH 1 0:0 0:0", &mut log);
    assert!(
        matches!(&log.ends[..], [End::Done { .. }]),
        "the reply completes _meet, the close ends there: {:?}",
        log.ends
    );
    assert_eq!(
        log.sends.last().map(String::as_str),
        Some("PFREE 1"),
        "the finally PFREEs the held prompt (P1436-1441)"
    );
    assert!(!log.sends.iter().any(|s| s.starts_with("GEN ")), "no run is ever sent");
}

/// `WaitCtl`, P1373-1374: the take loop checks `cancel.is_set()` only after a turn that did
/// not take the lines - a flag the reply wait only remembered must close the request at the
/// next turn of that loop while another holds the lines.  (The direct `Cancel`/`ConsumerLeft`
/// arms land on that same loop top.)
#[test]
fn a_remembered_cancel_closes_the_wait_at_its_loop_top() {
    let (mut core, mut board, mut log) = started(false);
    let other = board.enter_waiting(Some("other".to_string()), 8);
    assert_eq!(
        board.try_take(other, None, true),
        TakeResult::Taken,
        "the line is taken before the wait even starts"
    ); // the loop keeps turning: no take can come
    fire(&mut core, &mut board, 1.1, Input::Cancel, &mut log); // Holding remembers it, ends nothing
    assert!(log.ends.is_empty(), "the reply wait ends nothing: {:?}", log.ends);
    fire(
        &mut core,
        &mut board,
        1.2,
        Input::Prompt(EngineLine::parse("PROMPT 1 5")),
        &mut log,
    );
    fire(&mut core, &mut board, 1.3, Input::Tick, &mut log); // the loop top sees the flag
    assert!(
        matches!(&log.ends[..], [End::Done { .. }]),
        "cancel at the loop top: return False, close with the finally's PFREE: {:?}",
        log.ends
    );
    assert_eq!(
        log.sends.last().map(String::as_str),
        Some("PFREE 1"),
        "the held prompt is freed (P1436-1441)"
    );
    assert!(
        !log.sends.iter().any(|s| s.starts_with("PMATCH")),
        "no take comes (the other holds the lines), so no _meet"
    );
}

/// M3, P1913-1915 with `request_err` (P205-208): the `PROMPT ERR` text is classified by the
/// same `REQUEST_ERRS` prefixes as any other ERR - an engine-side text is the engine's fault.
#[test]
fn a_prompt_err_is_classified_like_request_err() {
    let (mut core, mut board, mut log) = started(false);
    ctl_line_prompt(&mut core, &mut board, 1.1, "PROMPT ERR out of memory", &mut log);
    assert!(
        matches!(
            &log.ends[..],
            [End::Error(SessionError::Engine { message, .. })] if message == "out of memory"
        ),
        "no request prefix: the engine's fault (P205-208): {:?}",
        log.ends
    );
    let (mut core, mut board, mut log) = started(false);
    ctl_line_prompt(&mut core, &mut board, 1.1, "PROMPT ERR bad request: no", &mut log);
    assert!(
        matches!(
            &log.ends[..],
            [End::Error(SessionError::Request { message, .. })] if message == "bad request: no"
        ),
        "a request prefix: the request's fault (P205-208): {:?}",
        log.ends
    );
}

fn ctl_line_prompt(core: &mut BatchCore, board: &mut SlotBoard, now: f64, text: &str, log: &mut Replay) {
    fire(core, board, now, Input::Prompt(EngineLine::parse(text)), log);
}

/// M3, the other half of `request_err` (P205-210) with `split_err` (errors.py:8-20): the code
/// prefix is stripped first, and BOTH the `REQUEST_ERRS` classification and the error's message
/// use the stripped message - only `raw` keeps the unsplit text (as `err_of` does, wire.rs).
#[test]
fn a_coded_prompt_err_is_split_like_request_err() {
    let (mut core, mut board, mut log) = started(false);
    let text = "context_overflow prompt=5 max_new=9 context=8: prompt (5 tokens) will not fit";
    ctl_line_prompt(&mut core, &mut board, 1.1, &format!("PROMPT ERR {text}"), &mut log);
    match &log.ends[..] {
        // v0.10.0 `request_err`: a coded `context_overflow` with its fields
        // is a `ContextOverflow` (process_lines.py 162-163), message the
        // stripped text.
        [End::Error(SessionError::ContextOverflow {
            prompt,
            context,
            max_new,
            message,
            raw,
        })] => {
            assert_eq!((*prompt, *context, *max_new), (5, 8, Some(9)));
            assert!(
                message.starts_with("prompt ("),
                "the code is stripped (P205-210): {message}"
            );
            assert_eq!(raw.as_str(), text, "raw keeps the unsplit text (errors.py:8-20)");
        }
        other => panic!("the stripped message is the request's fault: {other:?}"),
    }
}
