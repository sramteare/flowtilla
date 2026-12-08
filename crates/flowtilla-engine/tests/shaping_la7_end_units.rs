//! Unit traps for `Shaper::end_pass` (run 8c): the extras' `thinking_n`,
//! a stop hit in the extras, the sticky reasoning ban, the spent budget and
//! the cancelled reply. The corpus replay lives in `shaping_la7_end.rs`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::shaping::{
    Action, AnswerRoom, DialectTexts, Next, RequestBudget, ShapeCaps, ShapeConfig, ShapePrompt, Shaper,
};
use flowtilla_models::byte_tok::ByteTokenizer;
use flowtilla_models::parse::{EventKind, OutputParser};

#[path = "data/shaping_la7/dialect.rs"]
mod dialect;
use dialect::{marks, qwen_dialect};

/// A unit [`ShapeConfig`] as run 8a's: the trap units spell their own fields.
fn unit_cfg(thinking: bool) -> ShapeConfig {
    ShapeConfig {
        thinking,
        max_new: 64,
        answer_room: AnswerRoom::Fixed(0),
        req_budget: RequestBudget {
            value: None,
            explicit: false,
        },
        budget: None,
        thinking_loop_tokens: 256,
        stops: Vec::new(),
        force: None,
        caps: ShapeCaps {
            soft_stops: false,
            ban_allowed: true,
            has_grammar: false,
        },
        prompt: ShapePrompt {
            prompt_len: 4,
            max_context: 0,
            clip_text_prompt: false,
        },
    }
}

fn start_unit(cfg: ShapeConfig, tok: &ByteTokenizer) -> Shaper<'_, ByteTokenizer, OutputParser> {
    let (shaper, _) = Shaper::new(
        cfg,
        qwen_dialect(*tok),
        tok,
        marks(),
        OutputParser::new(true, None, true),
    );
    shaper
}

fn think_tok(k: i64) -> u32 {
    u32::from(b'a') + u32::try_from(k.rem_euclid(25)).unwrap()
}

/// The Traps' S2226: the extras' `thinking_n` reads the parser state BEFORE
/// their feed - every close id counts while the parser still sits in the
/// reasoning, the ones that leave it do not (the done's `reasoning_tokens`
/// is `thinking_n`, S2382).
#[test]
fn the_extras_count_thinking_n_before_their_feed() {
    let tok = ByteTokenizer::new();
    let cfg = ShapeConfig {
        budget: Some(3),
        max_new: 256,
        ..unit_cfg(true)
    };
    let mut shaper = start_unit(cfg, &tok);
    let _plan = shaper.begin_pass();
    for k in 0..3 {
        let step = shaper.on_token(think_tok(k)).expect("a thinking token");
        assert_eq!(step.action, Action::Continue, "a capped pass drains to its cap (S2064)");
    }
    let (events, next) = shaper.end_pass(true, false).expect("the drained capped pass");
    assert!(
        matches!(next, Next::Continue { .. }),
        "S2145-2147: wrap at the clean point"
    );
    assert!(!events.is_empty(), "the close streams its reasoning events");
    let (_evs, done) = shaper.finish();
    // The state before each feed is reasoning up to and with the end tag; the
    // blank lines the close writes AFTER the tag open the answer block and do
    // not count. The ids come from the dialect's own texts (one byte token
    // per character here).
    let texts = DialectTexts::qwen();
    let tag = texts.reasoning_close.trim_matches('\n');
    let upto = texts
        .reasoning_wrap_up
        .find(tag)
        .map_or(0, |at| at + tag.chars().count());
    assert_eq!(
        done.reasoning_tokens,
        3 + i64::try_from(upto).unwrap(),
        "S2226: the close ids up to and with the end tag count on the state BEFORE the feed, the answer lead after it does not"
    );
    assert_eq!(
        done.completion_tokens,
        3 + i64::try_from(texts.reasoning_wrap_up.chars().count()).unwrap(),
        "every extras id counts as n too (S2224)"
    );
}

/// The Traps' S2254-2256: a stop string hit inside the extras ends the reply,
/// and the extras' events still come back. The matcher only reads CONTENT (a
/// stop does not span the thinking), so the stop lives in this dialect's
/// answer lead, written right after the close tag into the open answer.
#[test]
fn a_stop_in_the_extras_ends_the_reply_with_their_events() {
    let tok = ByteTokenizer::new();
    let mut dialect = qwen_dialect(tok);
    dialect.texts.answer_lead = " ANSWER!".to_string();
    let cfg = ShapeConfig {
        budget: Some(3),
        max_new: 256,
        stops: vec!["ANSWER".to_string()],
        ..unit_cfg(true)
    };
    let (mut shaper, _) = Shaper::new(cfg, dialect, &tok, marks(), OutputParser::new(true, None, true));
    let _plan = shaper.begin_pass();
    for k in 0..3 {
        shaper.on_token(think_tok(k)).expect("a thinking token");
    }
    let (events, next) = shaper
        .end_pass(true, false)
        .expect("the wrap whose lead carries the stop");
    assert_eq!(next, Next::Done, "S2254-2256: the extras' stop ends the reply");
    assert!(
        events.iter().any(|e| e.kind == EventKind::Content),
        "the extras' content is returned with the Done"
    );
    let (_evs, done) = shaper.finish();
    assert_eq!(
        done.stop_sequence.as_deref(),
        Some("ANSWER"),
        "the hit string rides into the done"
    );
}

/// The Traps' S2241-2249: the thinking ban is set once and STICKY for the
/// rest of the reply (Python's `sampling` keeps the bias); `begin_pass` hands
/// it out on every later pass, and a plain continuation pass does not set it.
#[test]
fn ban_next_is_sticky_across_the_later_passes() {
    let tok = ByteTokenizer::new();
    let mut dialect = qwen_dialect(tok);
    dialect.reasoning_ban = "a".to_string();
    let cfg = ShapeConfig {
        thinking_loop_tokens: 2,
        ..unit_cfg(true)
    };
    let (mut shaper, _) = Shaper::new(cfg, dialect, &tok, marks(), OutputParser::new(true, None, true));
    let _plan = shaper.begin_pass();
    shaper.on_token(u32::from(b'a')).expect("run 1");
    let step = shaper.on_token(u32::from(b'a')).expect("run 2: the loop guard wraps");
    assert_eq!(step.action, Action::EndPass);
    let (_evs, next) = shaper.end_pass(false, false).expect("the looped close");
    assert!(matches!(next, Next::Continue { .. }));
    let plan = shaper.begin_pass();
    assert!(
        !plan.ban_ids.is_empty(),
        "the pass after the close carries the ban (S2241-2249)"
    );
    let (_evs, next) = shaper
        .end_pass(true, false)
        .expect("a drained pass with no flag ends the reply (S2156-2157)");
    assert_eq!(next, Next::Done, "the middle pass has no flag: the reply ends here");
    let plan = shaper.begin_pass();
    assert!(
        !plan.ban_ids.is_empty(),
        "the ban is sticky: the second later pass carries it too"
    );
}

/// S2177 sets `budget = None` after a wrap. With the ported dialects the
/// wrap's close also ends the thinking, and both readers of the budget need
/// the reasoning state (the cap's `may_think`, S1918-1920, and the budget
/// block, S2059), so the reset itself is not observable here. This test pins
/// what follows a wrap: the next pass runs uncapped and never wraps again.
#[test]
fn budget_none_after_a_wrap_stops_thought() {
    let tok = ByteTokenizer::new();
    let cfg = ShapeConfig {
        budget: Some(3),
        ..unit_cfg(true)
    };
    let mut shaper = start_unit(cfg, &tok);
    let _plan = shaper.begin_pass();
    for k in 0..3 {
        shaper.on_token(think_tok(k)).expect("a thinking token");
    }
    let (_evs, next) = shaper.end_pass(true, false).expect("the wrap");
    assert!(matches!(next, Next::Continue { .. }));
    let _plan = shaper.begin_pass();
    for k in 0..4 {
        let step = shaper
            .on_token(think_tok(k))
            .expect("a thinking token of the uncapped pass");
        assert_eq!(
            step.action,
            Action::Continue,
            "a kept budget of 3 would have wrapped the new pass at token {k} (S2059-S2067)"
        );
    }
    let end_pass1 = shaper.end_pass(true, false).expect("the uncapped drained pass");
    assert_eq!(end_pass1.1, Next::Done, "no flag: the reply ends (S2156)");
}

/// S2274-2275: a cancelled pass ends the reply as "cancel", wherever it was.
#[test]
fn a_cancelled_pass_finishes_as_cancel() {
    let tok = ByteTokenizer::new();
    let mut shaper = start_unit(unit_cfg(true), &tok);
    let _plan = shaper.begin_pass();
    shaper.on_token(u32::from(b'a')).expect("a token");
    let (_evs, next) = shaper.end_pass(true, true).expect("the cancelled pass");
    assert_eq!(next, Next::Done);
    let (_evs, done) = shaper.finish();
    assert_eq!(done.finish, "cancel", "S2274-2275");
}
