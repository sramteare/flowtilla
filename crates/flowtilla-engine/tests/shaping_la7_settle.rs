//! The Shaper's settle of a settled text prompt (run 8f): the room clip S1962-1965, the cap cut's
//! budget reset S1954-1957 and the overflow of S1951-1952. The corpus never drove these: every
//! mapped config had `max_context: 0` until run 8f recorded the engine's context, so with a ctx of 0
//! the overflow check (S1950-1951) and the room clip (S1962-1965) could not fire and the ready
//! budget could never be stale. Each expected value here is computed from the S-line's own terms.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::shaping::{
    Action, AnswerRoom, RequestBudget, ShapeCaps, ShapeConfig, ShapeDialect, ShapeEncode, ShapePrompt, Shaper,
    ShaperError, ANSWER_RESERVE_MIN, CTX_SLACK,
};
use flowtilla_models::byte_tok::{ByteTokenizer, SPECIALS};
use flowtilla_models::parse::OutputParser;
use std::cmp::{max, min};
use std::collections::HashMap;

#[path = "support/dialects.rs"]
mod dialects;

/// The corpus's Qwen dialect (`shaping_la7_shaper.rs`, `corpus.rs`: integration tests are separate
/// crates, so each settles for its own copy).
fn qwen_shape_dialect(tok: ByteTokenizer) -> ShapeDialect {
    let mut stop_ids = ShapeEncode::encode(&tok, "<|im_end|>", true);
    stop_ids.extend(ShapeEncode::encode(&tok, "<|endoftext|>", true));
    ShapeDialect {
        texts: dialects::qwen_texts(),
        stop_ids,
        reasoning_ban: String::new(),
        forced_call_ends_reply: false,
        no_think_lead: String::new(),
        none_effort: false,
    }
}

/// The reply parser's marks: the specials read as their own text.
fn marks() -> HashMap<u32, String> {
    SPECIALS
        .iter()
        .enumerate()
        .map(|(n, s)| (256 + u32::try_from(n).unwrap(), (*s).to_string()))
        .collect()
}

/// A settle config: the trap's exact fields, everything else a plain thinking reply's.
fn settle_cfg(
    thinking: bool,
    max_new: i64,
    answer_room: AnswerRoom,
    budget: Option<i64>,
    ctx: i64,
    clip: bool,
) -> ShapeConfig {
    ShapeConfig {
        thinking,
        max_new,
        answer_room,
        req_budget: RequestBudget {
            value: None,
            explicit: false,
        },
        budget,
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
            max_context: ctx,
            clip_text_prompt: clip,
            grammar_at0: 0,
        },
    }
}

/// The token whose feed closes nothing: a distinct thinking token each call (`shaping_la7_shaper.rs`).
fn think_tok(k: i64) -> u32 {
    u32::from(b'a') + u32::try_from(k.rem_euclid(25)).unwrap()
}

/// The cost of the wrap-up the auto room takes out of the thinking's share (`wrap_up_cost`, S390-393).
fn wrap_up_cost(tok: ByteTokenizer) -> i64 {
    let texts = dialects::qwen_texts();
    let wrap = format!("{}{}", texts.reasoning_wrap_up, texts.answer_lead);
    i64::try_from(ShapeEncode::encode(&tok, &wrap, true).len()).unwrap()
}

/// (a) The room clip of S1962-1965: a clipped text prompt that settles with `ids.max_new` equal to
/// its cap (the #595 case: the pass ran on the thinking budget, so the engine cut nothing) still
/// lowers `max_new` to `n_pass0 + room` - the room of S1963 is `ctx_now - CTX_SLACK - ids.n` (S1962,
/// with the ctx of S1949/1962 the engine now records). The tokens fed between `begin_pass` and the
/// settle pin WHICH n the clip adds: `n_pass0` is the pass's begin-time n (S1928), not the running
/// one - here the pass began at n = 0.
#[test]
fn the_room_clip_of_the_settle_adds_the_pass_start_n() {
    let tok = ByteTokenizer::new();
    let max_new = 8192; // the asked cap of S1916
    let ctx = 4096; // the engine's context of S1962 (`engine.max_context`)
    let counted = 257; // `ids.n` of the settle (S1963)
    let cfg = settle_cfg(true, max_new, AnswerRoom::Fixed(0), Some(100), ctx, true);
    let (mut shaper, _opening) = Shaper::new(
        cfg,
        qwen_shape_dialect(tok),
        &tok,
        marks(),
        OutputParser::new(true, None, false),
    );
    let plan = shaper.begin_pass();
    assert_eq!(plan.cap, 100, "the budget caps the pass (S1920-1922)");
    // the engine settles after the pass has run on: `n` is past 0, `n_pass0` (S1928) is not
    for k in 0..5 {
        let step = shaper.on_token(think_tok(k)).unwrap();
        assert_eq!(step.action, Action::Continue, "thought {k} stays under the budget");
    }
    let cap = shaper.on_settled_cap(counted, 100).unwrap();
    assert_eq!(
        cap, 100,
        "ids.max_new == cap: S1953 cuts nothing, the pass keeps its cap"
    );
    let n_pass0 = 0; // S1928: this pass began at n = 0
    let want_new = min(max_new, n_pass0 + (ctx - CTX_SLACK - counted)); // S1962-1965
    assert_eq!(
        shaper.max_new(),
        want_new,
        "the clip lowers max_new to n_pass0 + room (S1965), not to the running n + room"
    );
}

/// (b) A prompt the engine does not clip (`clip_text_prompt: false`): `begin_pass` made the budget
/// ready on the full cap (S1914-1916), so a settle with `ids.max_new` below the pass's cap must cut
/// `max_new` to `n_pass0 + ids.max_new` (S1954), take the cap from it (S1955) and rebuild the now
/// stale budget from `budget_asked` (S1956-1957) - which S1966-1968 then recomputes on the CUT cap.
/// The next `begin_pass` cap shows the rebuild: the auto room of the cut cap, not of the old one.
#[test]
fn the_cap_cut_of_the_settle_rebuilds_the_ready_budget() {
    let tok = ByteTokenizer::new();
    let max_new = 8192;
    let ctx = 1 << 15; // large enough that the counted prompt plus the cap fits (S1950-1951)
    let cost = wrap_up_cost(tok);
    let cfg = settle_cfg(true, max_new, AnswerRoom::Auto, None, ctx, false);
    let (mut shaper, _opening) = Shaper::new(
        cfg,
        qwen_shape_dialect(tok),
        &tok,
        marks(),
        OutputParser::new(true, None, false),
    );
    let plan = shaper.begin_pass();
    // the ready budget on the full cap: answer_budget of S400-423 (reserve S382-385, the cost of
    // S415-416 fits with room to spare) - and its `<` of S1920 caps the first pass to it
    let reserve0 = min(max(ANSWER_RESERVE_MIN, max_new.div_euclid(4)), max_new.div_euclid(2));
    let budget0 = max_new - reserve0 - cost;
    assert!(
        budget0 > 100,
        "the full cap leaves a budget far past the settled 100 ({budget0})"
    );
    assert_eq!(plan.cap, budget0, "the budget caps the first pass (S1920-1922)");
    let cap = shaper.on_settled_cap(257, 100).unwrap();
    assert_eq!(cap, 100, "the cut cap becomes the pass's cap (S1955)");
    let n_pass0 = 0; // S1928 at pass 0
    assert_eq!(
        shaper.max_new(),
        n_pass0 + 100,
        "max_new drops to n_pass0 + ids.max_new (S1954)"
    );
    // the reset of S1957 makes the budget unready, so S1966-1968 answers it again on the CUT cap:
    // budget_asked was None, the auto room of the 100 is what the next pass caps to (S1921-1922)
    let next = shaper.begin_pass();
    let reserve1 = min(max(ANSWER_RESERVE_MIN, 100 / 4), 100 / 2); // S382-385 on the cut cap
    let space = 100 - reserve1;
    let budget1 = if space - cost >= 1 { space - cost } else { space }; // S395-398, S415-416
    assert!(
        budget1 < 100,
        "the rebuilt budget is below the cap: the pass caps to it"
    );
    assert_eq!(
        next.cap,
        budget1.max(1),
        "the next pass caps to the budget recomputed from budget_asked on the cut cap (S1956-1957, S1966-1968)"
    );
}

/// (c) S1951-1952: an unclipped text prompt whose counted length plus slack plus the cap passes the
/// engine's context raises the overflow - with the three numbers of the inputs, not re-read from
/// any error text (that parsing is `overflow_case`'s, for the corpus's recorded 400).
#[test]
fn the_unclipped_settle_raises_the_overflow_of_the_inputs() {
    let tok = ByteTokenizer::new();
    let (counted, max_new, ctx) = (257, 8192, 4096); // ids.n, max_new, engine.max_context
    assert!(
        counted + CTX_SLACK + max_new > ctx,
        "the inputs must overflow: {counted} + {CTX_SLACK} + {max_new} <= {ctx}"
    );
    let cfg = settle_cfg(false, max_new, AnswerRoom::Fixed(0), None, ctx, false);
    let (mut shaper, _opening) = Shaper::new(
        cfg,
        qwen_shape_dialect(tok),
        &tok,
        marks(),
        OutputParser::new(false, None, false),
    );
    let _plan = shaper.begin_pass();
    match shaper.on_settled_cap(counted, 0) {
        Err(ShaperError::Overflow {
            counted: got_counted,
            max_new: got_new,
            ctx: got_ctx,
        }) => assert_eq!(
            (got_counted, got_new, got_ctx),
            (counted, max_new, ctx),
            "the overflow names the inputs' counted, max_new and ctx (S1951-1952)"
        ),
        other => panic!("the settle must raise the overflow, got {other:?}"),
    }
}
