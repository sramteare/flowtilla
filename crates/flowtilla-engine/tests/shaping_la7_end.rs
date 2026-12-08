//! Tests for `Shaper::end_pass` (run 8c): the multi-pass replay of
//! `tests/data/shaping_la7/shaper_corpus.jsonl` - every session the corpus
//! can drive goes `new`/`begin_pass`/`on_token`/`end_pass`/`finish`, and all
//! the corpus's events and the done dict must match. The corpus reader and
//! the config mapping are shared (`data/shaping_la7/corpus.rs`,
//! `data/shaping_la7/dialect.rs`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::shaping::{Action, DoneInfo, Next, PassPlan, Shaper};
use flowtilla_models::byte_tok::ByteTokenizer;
use flowtilla_models::parse::OutputParser;
use serde_json::{Map, Value};

#[path = "data/shaping_la7/corpus.rs"]
mod shaping_corpus;
use shaping_corpus::{
    as_i64, as_ids, as_obj, as_str, corpus, expected_events, field, mapping, opt_str, rust_event_text, sampled, Mapping,
};

#[path = "data/shaping_la7/dialect.rs"]
mod dialect;
use dialect::{marks, qwen_dialect};

/// Sessions the replay cannot drive, pinned with the reason (followups:
/// `inputs` does not record the engine's `stop_soon` signature - the
/// soft-stop scenarios on the fixed scripts cannot be told hard from soft).
const SKIPS: &[(&str, &str)] = &[
    (
        "test_budget_wrap.py:137 test_a_cap_over_the_context_is_a_400_before_any_token [stream=false]",
        "the run raises the 400 before any pass; `first_pass_caps` drives it (no pass to replay)",
    ),
    (
        "test_budget_wrap.py:137 test_a_cap_over_the_context_is_a_400_before_any_token [stream=true]",
        "the run raises the 400 before any pass; `first_pass_caps` drives it (no pass to replay)",
    ),
    (
        "test_marker_in_a_quote.py:136 test_the_continuations_are_capped",
        "the Python ran under unittest.mock.patch; the patched constant is not a ShapeConfig field",
    ),
    (
        "test_budget_wrap.py:113 test_the_first_pass_stops_on_the_budget_token",
        "a soft-engine session: the corpus records no stop_soon signature (followups-la7.md:2)",
    ),
    (
        "test_budget_wrap.py:125 test_a_clipped_cap_stops_soon_and_keeps_the_window",
        "a soft-engine session: the corpus records no stop_soon signature (followups-la7.md:2)",
    ),
    (
        "test_budget_wrap.py:150 test_a_small_answer_room_is_not_spent_on_the_window",
        "a soft-engine session: the corpus records no stop_soon signature (followups-la7.md:2)",
    ),
    (
        "test_budget_wrap.py:163 test_a_soft_wrap_keeps_at_most_its_bound_past_the_budget",
        "a soft-engine session: the corpus records no stop_soon signature (followups-la7.md:2)",
    ),
    (
        "test_budget_wrap.py:174 test_soft_stops_need_no_live_tracker",
        "a soft-engine session: the corpus records no stop_soon signature (followups-la7.md:2)",
    ),
    (
        "test_answer_now.py:203 test_a_window_that_ends_inside_a_character_goes_on_to_a_clean_point",
        "the soft stop is set by the answer_now request (live.answer_now, the engine hook of the Python test) - no ShapeConfig field",
    ),
    (
        "test_thinking_budget_dialects.py:147 test_unset_max_tokens_with_text_prompt_does_not_overflow_on_wrapup [Qwen]",
        "the counted text prompt's room clamp (S1961-S1967, ids.clip) is not recorded (settled stays None)",
    ),
];

/// The pinned count of sessions the replay drives (the corpus's 67 minus the
/// pinned skips).
const REPLAYED: usize = 57;

/// One pass's plan against the corpus record: the cap (the settle's answer
/// for a settled pass, `begin_pass`'s otherwise) and the recorded `_reply` /
/// `_gprompt` against the planned `reply_at` / `grammar_at`.
fn check_plan(
    plan: &PassPlan,
    shaper: &mut Shaper<'_, ByteTokenizer, OutputParser>,
    pass: &Map<String, Value>,
    line: usize,
    name: &str,
    k: usize,
) {
    let sampled_s = as_obj(field(pass, "sampling", line, "a pass"), line, "the pass sampling");
    let asked = as_i64(field(pass, "cap_asked", line, "a pass"), line, "cap_asked");
    match pass.get("settled").filter(|v| !v.is_null()) {
        Some(v) => {
            let pair = v.as_array().expect("settled is a pair");
            let cap = shaper
                .on_settled_cap(as_i64(&pair[0], line, "settled"), as_i64(&pair[1], line, "settled"))
                .unwrap_or_else(|e| panic!("line {line} ({name}) pass {k}: the settle: {e}"));
            assert_eq!(cap, asked, "line {line} ({name}) pass {k}: the settled cap");
        }
        None => assert_eq!(plan.cap, asked, "line {line} ({name}) pass {k}: the cap"),
    }
    assert_eq!(
        plan.reply_at,
        sampled(sampled_s, "_reply"),
        "line {line} ({name}) pass {k}: reply_at vs _reply"
    );
    // The pass-0 grammar offset rides in from prompt assembly (S1868-S1880,
    // the driver's template tail), not from the ported pass end: the port's
    // pass-0 `grammar_at` is Python's initial `None` (0), and `gprompt0`
    // first moves at a continuation (S2263-S2272).
    if k == 0 {
        assert_eq!(
            plan.grammar_at, 0,
            "line {line} ({name}) pass 0: no offset before the first continuation"
        );
    } else {
        assert_eq!(
            plan.grammar_at,
            sampled(sampled_s, "_gprompt"),
            "line {line} ({name}) pass {k}: grammar_at vs _gprompt"
        );
    }
}

/// One pass driven: the yielded tokens through `on_token` - a break in the
/// middle of them would be a break Python did not make (its engine stream
/// would have ended there) - and `end_pass`; every event joins `got` and the
/// answer comes back. The corpus's `drained` is the engine's own DONE view
/// (the slow thinker's early window end is not drained while the Service's
/// `for` ended without a break), so it drives `end_pass` as Python's view of
/// the run.
fn drive_pass(
    shaper: &mut Shaper<'_, ByteTokenizer, OutputParser>,
    pass: &Map<String, Value>,
    line: usize,
    name: &str,
    k: usize,
    got: &mut Vec<String>,
) -> Next {
    let yielded = as_ids(field(pass, "yielded", line, "a pass"), line, "yielded");
    let drained = field(pass, "drained", line, "a pass").as_bool().expect("drained");
    for (i, t) in yielded.iter().enumerate() {
        let step = shaper
            .on_token(*t)
            .unwrap_or_else(|e| panic!("line {line} ({name}): on_token: {e}"));
        got.extend(step.events.iter().map(rust_event_text));
        if i + 1 < yielded.len() {
            assert_ne!(
                step.action,
                Action::EndPass,
                "line {line} ({name}) pass {k}: no break at token {i}"
            );
        }
    }
    let (evs, next) = shaper
        .end_pass(drained, false)
        .unwrap_or_else(|e| panic!("line {line} ({name}) pass {k}: end_pass: {e}"));
    got.extend(evs.iter().map(rust_event_text));
    next
}

/// The events and the done dict against the session record.
fn check_finish(session: &Map<String, Value>, line: usize, name: &str, got: &[String], done: &DoneInfo) {
    let events = field(session, "events", line, "a session").as_array().expect("events");
    assert_eq!(
        got,
        expected_events(events, line),
        "line {line} ({name}): every event (pass, extras, finish)"
    );
    let want = as_obj(field(session, "done", line, "a session"), line, "the done");
    assert_eq!(
        done.finish,
        as_str(field(want, "finish", line, "the done"), line, "f"),
        "line {line} ({name}): finish"
    );
    assert_eq!(
        (done.completion_tokens, done.reasoning_tokens),
        (
            as_i64(field(want, "completion_tokens", line, "the done"), line, "n"),
            as_i64(field(want, "reasoning_tokens", line, "the done"), line, "thinking_n")
        ),
        "line {line} ({name}): completion_tokens / reasoning_tokens"
    );
    if let Some(stop) = want.get("stop_sequence") {
        assert_eq!(done.stop_sequence, opt_str(stop), "line {line} ({name}): stop_sequence");
    }
}

/// Every corpus session the port can drive: `new`/`begin_pass` (and
/// `on_settled_cap` where the pass settled), `on_token` over `yielded`,
/// `end_pass(drained)` per pass, `finish`. One session: the planned
/// `prompt_extension`/`cap`/`reply_at`/`grammar_at` equal the corpus's prompt
/// diffs, `cap_asked`, `_reply` and `_gprompt`; every event and done match.
fn replay(line: usize, session: &Map<String, Value>, tok: ByteTokenizer) {
    let name = as_str(field(session, "name", line, "a session"), line, "a name");
    let inputs = as_obj(field(session, "inputs", line, "a session"), line, "inputs");
    assert!(
        !inputs.contains_key("patch"),
        "line {line} ({name}): a patched session the skip list does not name"
    );
    let passes = field(session, "passes", line, "a session")
        .as_array()
        .expect("passes")
        .clone();
    assert!(
        !passes.is_empty(),
        "line {line} ({name}): a session with no pass must be in SKIPS"
    );
    let Mapping { cfg, tools } = mapping(line, session);
    let parser = OutputParser::new(cfg.thinking, tools.as_ref(), true);
    let (mut shaper, opening) = Shaper::new(cfg, qwen_dialect(tok), &tok, marks(), parser);
    let mut got: Vec<String> = opening.iter().map(rust_event_text).collect();
    let mut prev_prompt = as_ids(field(inputs, "prompt", line, "the inputs"), line, "the prompt");
    let mut prev_extra: Option<Vec<u32>> = None;
    let mut done = None;
    for (k, pv) in passes.iter().enumerate() {
        let pass = as_obj(pv, line, "a pass");
        let plan = shaper.begin_pass();
        let prompt = as_ids(field(pass, "prompt", line, "a pass"), line, "the pass prompt");
        let ext = &prompt[prev_prompt.len()..];
        assert_eq!(
            plan.prompt_extension, ext,
            "line {line} ({name}) pass {k}: the extension"
        );
        assert_eq!(
            &prompt[..prev_prompt.len()],
            &prev_prompt[..],
            "line {line} ({name}) pass {k}: an append-only prompt"
        );
        if let Some(extra) = &prev_extra {
            assert!(
                plan.prompt_extension.ends_with(extra),
                "line {line} ({name}) pass {k}: the close ends the extension"
            );
        }
        check_plan(&plan, &mut shaper, pass, line, name, k);
        match drive_pass(&mut shaper, pass, line, name, k, &mut got) {
            Next::Continue { extra_ids } => prev_extra = Some(extra_ids),
            Next::Done => {
                assert_eq!(
                    k + 1,
                    passes.len(),
                    "line {line} ({name}): Done at pass {k} of {}",
                    passes.len()
                );
                let (evs, d) = shaper.finish();
                got.extend(evs.iter().map(rust_event_text));
                done = Some(d);
                break;
            }
        }
        prev_prompt = prompt;
    }
    check_finish(session, line, name, &got, &done.expect("the replay reached Done"));
}

/// The whole corpus through `end_pass`: every session not pinned in `SKIPS`
/// replays, and the replayed count is pinned.
#[test]
fn multi_pass_sessions_replay_through_end_pass() {
    let tok = ByteTokenizer::new();
    let mut replayed = 0;
    let mut skipped: Vec<String> = Vec::new();
    for (line, session) in corpus() {
        let name = as_str(field(&session, "name", line, "a session"), line, "a name");
        if let Some((_, reason)) = SKIPS.iter().find(|(skip, _)| *skip == name) {
            eprintln!("SKIP line {line} ({name}): {reason}");
            skipped.push(name.to_string());
        } else {
            replay(line, &session, tok);
            replayed += 1;
        }
    }
    assert_eq!(
        skipped.len(),
        SKIPS.len(),
        "every pinned skip is a session of this corpus"
    );
    assert_eq!(replayed, REPLAYED, "the replayed sessions, pinned");
}
