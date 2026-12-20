//! The Traps' soft stop and `answer_now`, split out of
//! `shaping_la7_shaper.rs` in run 8g by the concern of its test groups: the
//! budget's soft branch, returned once per pass (S2065-2071, S2072-2074,
//! S1911), and the sticky `answer_now` flag (S2079-2084).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::shaping::{Action, AnswerRoom, ShapeCaps, ShapeConfig, ShapeEncode, ShapePrompt, Shaper};
use flowtilla_models::byte_tok::ByteTokenizer;
use flowtilla_models::parse::OutputParser;

#[path = "data/shaping_la7/shaper_dialect.rs"]
mod shaper_dialect;
use shaper_dialect::{marks, qwen_shape_dialect};
#[path = "data/shaping_la7/shaper_units.rs"]
mod shaper_units;

#[path = "support/dialects.rs"]
mod dialects;
use shaper_units::unit_cfg;

/// A thinking token that differs from the one at `k - 1` (an endless run of
/// one id is the loop guard's, not the budget's).
fn think_tok(k: i64) -> u32 {
    u32::from(b'a') + u32::try_from(k.rem_euclid(25)).unwrap()
}

/// The Traps' `soft is per pass`: the budget's soft branch (S2065-2071) needs
/// a SETTLED pass - there the budget sits under the pass's cap yet `capped`
/// is recomputed with the `>=` of S1971, so the wrap waits for the engine's
/// own stop: `SoftStop` exactly once (S2070), `Continue` on every later token of
/// the pass, and a new pass asks again (`soft_seen` is per pass, S1911 -
/// here via the sticky `answer_now`, which fires on the new pass's first
/// reasoning token).
#[test]
fn a_soft_stop_is_returned_once_per_pass() {
    let tok = ByteTokenizer::new();
    let cfg = ShapeConfig {
        max_new: 1024,
        answer_room: AnswerRoom::Auto,
        caps: ShapeCaps {
            soft_stops: true,
            ban_allowed: true,
            has_grammar: false,
        },
        prompt: ShapePrompt {
            prompt_len: 4,
            max_context: 0,
            clip_text_prompt: true,
            grammar_at0: 0,
        },
        ..unit_cfg(true)
    };
    // The settle's budget, the way S400-423 computes it on the auto room of
    // a 1024 cap: the reserve `min(max(512, cap/4), cap/2)` = 512, the
    // wrap-up's cost out of the thinking's share.
    let texts = dialects::qwen_texts();
    let wrap = format!("{}{}", texts.reasoning_wrap_up, texts.answer_lead);
    let cost = i64::try_from(ShapeEncode::encode(&tok, &wrap, true).len()).unwrap();
    let budget = 1024 - 512 - cost;
    assert!(budget > 40, "the auto room leaves a real budget ({budget})");
    let (mut shaper, _) = Shaper::new(
        cfg,
        qwen_shape_dialect(tok),
        &tok,
        marks(),
        OutputParser::new(true, None, false),
    );
    let plan = shaper.begin_pass();
    assert_eq!(plan.cap, 1024, "no asked budget: the clip prompt asks the full cap");
    shaper.on_settled_cap(10, 1024).expect("the settle keeps the cap");
    for k in 0..(budget - 1) {
        let step = shaper.on_token(think_tok(k)).expect("a thinking token");
        assert_eq!(step.action, Action::Continue, "thought < budget goes on");
    }
    let step = shaper
        .on_token(think_tok(budget - 1))
        .expect("the budget's last thinking token");
    assert_eq!(
        step.action,
        Action::SoftStop,
        "thought == budget at a clean point of an uncapped soft pass: soft.set() once (S2070)"
    );
    for k in 1..32 {
        let step = shaper
            .on_token(think_tok(budget - 1 + k))
            .expect("the pass goes on past the budget");
        assert_eq!(
            step.action,
            Action::Continue,
            "SoftStop is returned ONCE per pass; the hard bound is budget + WRAP_SOFT_MAX, not before ({k})"
        );
    }
    let step = shaper
        .on_token(think_tok(budget + 31))
        .expect("the 32nd token past the budget");
    assert_eq!(
        step.action,
        Action::EndPass,
        "the engine did not stop: wrap hard at exactly budget + WRAP_SOFT_MAX (S2072-2074)"
    );
    shaper.answer_now();
    let _plan = shaper.begin_pass();
    let step = shaper.on_token(u32::from(b'w')).expect("the new pass's first token");
    assert_eq!(
        step.action,
        Action::SoftStop,
        "the `soft` event is per pass (S1911): the asked new pass raises it again"
    );
    let step = shaper.on_token(u32::from(b'x')).expect("the asked pass's second token");
    assert_eq!(
        step.action,
        Action::Continue,
        "S2080-2081 sets the event again on every token, a no-op: the driver hears SoftStop once per pass"
    );
}

/// The Traps' `answer_now is sticky`: the flag survives `begin_pass`, the
/// wrap it causes without a soft stop is the pass's, and the NEXT pass is
/// asked too - the asked pass ends at a clean point (S2079-2084) in both.
#[test]
fn answer_now_is_sticky() {
    let tok = ByteTokenizer::new();
    let (mut shaper, _) = Shaper::new(
        unit_cfg(true),
        qwen_shape_dialect(tok),
        &tok,
        marks(),
        OutputParser::new(true, None, false),
    );
    let _plan = shaper.begin_pass();
    shaper.answer_now();
    let step = shaper.on_token(u32::from(b'a')).expect("the first token");
    assert_eq!(
        step.action,
        Action::EndPass,
        "asked at a clean point: wrap = asked (S2084)"
    );
    let _plan = shaper.begin_pass();
    let step = shaper.on_token(u32::from(b'b')).expect("the next pass's token");
    assert_eq!(
        step.action,
        Action::EndPass,
        "answer_now survived begin_pass: the flag is sticky"
    );
}
