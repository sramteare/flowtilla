//! Tests for `flowtilla_engine::shaping::shaper` (run 8a: the Shaper core),
//! the corpus-driven first-pass caps: `first_pass_caps_match_the_corpus`
//! builds a `ShapeConfig` from every corpus session of
//! `tests/data/shaping_la7/shaper_corpus.jsonl` (recorded from the real
//! `Service.run`, see that directory's README), calls `Shaper::new` +
//! `begin_pass` and asserts the first pass's cap equals the recorded
//! `cap_asked`. The text-prompt sessions (whose first pass carries a
//! `settled`) cannot ask their own cap - the engine clips it - so the test
//! drives `on_settled_cap(settled[0], settled[1])` instead and asserts the
//! clip outcome. The reader refuses unknown shapes: unknown session, header,
//! input, `svc`, `service`, engine, sampling and pass keys. Sessions the
//! config mapping cannot express yet are skipped with a reason and the skip
//! set is pinned by name and count. `the_seam_maps_both_parsers` runs
//! the `ShapeParser` seam over `OutputParser` and `Qwen4Parser`.
//!
//! Run 8g split this crate's other groups into siblings, one per concern:
//! the begin-pass caps (`shaping_la7_shaper_caps.rs`), the Traps' token
//! counting (`shaping_la7_shaper_token.rs`), the soft stop and `answer_now`
//! (`shaping_la7_shaper_soft.rs`), the forced opening
//! (`shaping_la7_shaper_opening.rs`) and the run-8b one-pass replay
//! (`shaping_la7_shaper_replay.rs`). The shared corpus reader, shape gate
//! and config mapping are `data/shaping_la7/shaper_read.rs`, the dialect
//! and the marks `data/shaping_la7/shaper_dialect.rs`, the Shaper
//! constructor `data/shaping_la7/shaper_start.rs`, the event texts
//! `data/shaping_la7/shaper_events.rs` and the unit config
//! `data/shaping_la7/shaper_units.rs`, all loaded with `#[path]`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::shaping::{PState, ShapeParser, Shaper, ShaperError};
use flowtilla_families::qwen4::dialect::Qwen4Parser;
use flowtilla_models::byte_tok::ByteTokenizer;
use flowtilla_models::parse::OutputParser;
use serde_json::{Map, Value};

#[path = "../../flowtilla-engine/tests/data/shaping_la7/shaper_read.rs"]
mod shaper_read;
use shaper_read::{
    as_i64, as_ids, as_obj, as_str, build_config, corpus, field, mapping, shape_gate, skip_reason, Mapping, SKIPS,
};
#[path = "../../flowtilla-engine/tests/data/shaping_la7/shaper_dialect.rs"]
mod shaper_dialect;
use shaper_dialect::{marks, qwen_shape_dialect};
#[path = "../../flowtilla-engine/tests/data/shaping_la7/shaper_start.rs"]
mod shaper_start;

#[path = "support/dialects.rs"]
mod dialects;
use shaper_start::start;

#[test]
fn first_pass_caps_match_the_corpus() {
    let (_header, sessions) = corpus();
    let tok = ByteTokenizer::new();
    let mut skipped: Vec<String> = Vec::new();
    let mut settled_seen = 0;
    for (line, session) in &sessions {
        let name = as_str(field(session, "name", *line, "a session"), *line, "a session name");
        let inputs = as_obj(field(session, "inputs", *line, "the inputs"), *line, "inputs");
        if let Some(reason) = skip_reason(name, inputs) {
            skipped.push(format!("{name}: {reason}"));
            continue;
        }
        if field(session, "passes", *line, "the passes")
            .as_array()
            .expect("the passes array")
            .is_empty()
        {
            overflow_case(name, *line, session, tok);
            continue;
        }
        let Mapping { cfg, tools } = mapping(name, *line, session);
        let passes = field(session, "passes", *line, "the passes")
            .as_array()
            .expect("the passes array");
        let p0 = as_obj(passes.first().expect("a skipped session has no pass"), *line, "pass 0");
        let settled = p0.get("settled").filter(|v| !v.is_null()).cloned();
        let asked = as_i64(field(p0, "cap_asked", *line, "pass 0"), *line, "the cap_asked");
        let (mut shaper, _opening) = start(cfg.clone(), &tok, tools.as_ref());
        let plan = shaper.begin_pass();
        match settled {
            Some(v) => {
                settled_seen += 1;
                // The text-prompt engine learns its own cap: the Shaper asks for the full one; the
                // settle must take the clipped one. Both expected values come from the corpus (run
                // 8f): the cap is the recorded `cap_asked` - the cap the engine ran with - and the
                // max_new the settle left is the NEXT pass's recorded cap plus its begin-time `n`,
                // the growth of its prompt (S1916: `cap = max_new - n`; the settle's clips of
                // S1954-1955 and S1962-1965 are the only changes between the two passes).
                let pair = v.as_array().expect("settled is a pair");
                let (counted, max_new_engine) = (
                    as_i64(&pair[0], *line, "the settled count"),
                    as_i64(&pair[1], *line, "the settled max_new"),
                );
                let got = shaper
                    .on_settled_cap(counted, max_new_engine)
                    .unwrap_or_else(|e| panic!("line {line} ({name}): the settle: {e}"));
                assert_eq!(got, asked, "line {line} ({name}): the settled cap");
                let p1 = passes
                    .get(1)
                    .unwrap_or_else(|| panic!("line {line} ({name}): a settled pass is followed by a recorded pass"));
                let p1 = as_obj(p1, *line, "pass 1");
                let cap1 = as_i64(field(p1, "cap_asked", *line, "pass 1"), *line, "pass 1's cap_asked");
                let prompt0 = as_ids(field(p0, "prompt", *line, "pass 0's prompt"), *line, "pass 0's prompt");
                let prompt1 = as_ids(field(p1, "prompt", *line, "pass 1's prompt"), *line, "pass 1's prompt");
                let want_new = cap1 + i64::try_from(prompt1.len() - prompt0.len()).expect("an append-only prompt");
                assert_eq!(
                    shaper.max_new(),
                    want_new,
                    "line {line} ({name}): the cap after the settle (the next pass's cap plus its begin-time n)"
                );
            }
            None => {
                assert_eq!(plan.cap, asked, "line {line} ({name}): the first pass's cap");
            }
        }
    }
    assert_eq!(
        skipped,
        SKIPS
            .iter()
            .map(|(name, reason)| format!("{name}: {reason}"))
            .collect::<Vec<String>>(),
        "the skip set is exactly the pinned sessions, in corpus order"
    );
    assert!(settled_seen > 0, "the corpus must carry a settled session");
}

/// The overflow 400 (S1872): a recorded run whose counted prompt plus cap
/// exceeds the engine context raises before the first pass, so the session
/// carries no `cap_asked`. Its `done.error` text holds the exact numbers;
/// `on_settled_cap` with the counted prompt must raise the same overflow.
fn overflow_case(name: &str, line: usize, session: &Map<String, Value>, tok: ByteTokenizer) {
    let done = as_obj(field(session, "done", line, "a done"), line, "done");
    let err = as_str(field(done, "error", line, "a done error"), line, "the error text");
    let head = "ValueError: request exceeds the context window: prompt (";
    let rest = err
        .strip_prefix(head)
        .unwrap_or_else(|| panic!("line {line} ({name}): unexpected error text {err:?}"));
    let (counted, rest) = cut_number(rest, " tokens) + max tokens (", line, name, "the counted prompt");
    let (asked, rest) = cut_number(rest, ") exceeds the context (", line, name, "the asked cap");
    let (ctx, _) = cut_number(rest, ");", line, name, "the engine context");
    let inputs = as_obj(field(session, "inputs", line, "the inputs"), line, "inputs");
    assert_eq!(
        as_i64(field(inputs, "max_new", line, "the inputs' max_new"), line, "max_new"),
        asked,
        "line {line} ({name}): the error's asked cap is the session's max_new"
    );
    assert_eq!(
        i64::try_from(as_ids(field(inputs, "prompt", line, "the inputs' prompt"), line, "the prompt").len()).unwrap(),
        counted,
        "line {line} ({name}): the error's counted prompt is the ids prompt's length"
    );
    let (inputs, sampling, svc, p0) = shape_gate(name, line, session);
    assert!(p0.is_none(), "line {line} ({name}): the overflow session has no pass");
    let mut m = build_config(name, line, &inputs, &sampling, &svc, p0.as_ref());
    // The error text names the engine's context: the overflow gate needs it.
    m.cfg.prompt.max_context = ctx;
    let parser = OutputParser::new(m.cfg.thinking, m.tools.as_ref(), false);
    let (mut shaper, _) = Shaper::new(m.cfg, qwen_shape_dialect(tok), &tok, marks(), parser);
    match shaper.on_settled_cap(counted, 0) {
        Err(ShaperError::Overflow {
            counted: got_counted,
            max_new: got_new,
            ctx: got_ctx,
        }) => assert_eq!(
            (got_counted, got_new, got_ctx),
            (counted, asked, ctx),
            "line {line} ({name}): the overflow numbers match the error text"
        ),
        other => panic!("line {line} ({name}): the settle must raise the overflow, got {other:?}"),
    }
}

/// Read the number that ends `text` before `marker`.
fn cut_number<'a>(text: &'a str, marker: &str, line: usize, name: &str, what: &str) -> (i64, &'a str) {
    let (num, rest) = text
        .split_once(marker)
        .unwrap_or_else(|| panic!("line {line} ({name}): {what}: {text:?} holds no {marker:?}"));
    let num = num
        .parse()
        .unwrap_or_else(|e| panic!("line {line} ({name}): {what} {num:?}: {e}"));
    (num, rest)
}

/// The seam maps both parsers' states; `"between"` is unreachable for them
/// (no ported thinking-in-blocks dialect) and is named here so the mapping
/// keeps its arm honest.
#[test]
fn the_seam_maps_both_parsers() {
    let mut qwen = OutputParser::new(true, None, false);
    assert_eq!(ShapeParser::state(&qwen), PState::Reasoning);
    assert_eq!(ShapeParser::buf(&mut qwen), "");
    assert!(!ShapeParser::ends_in_a_quote(&qwen));
    let q4 = Qwen4Parser::new(true, None, false);
    assert_eq!(ShapeParser::state(&q4), PState::Reasoning);
    assert!(!ShapeParser::ends_in_a_quote(&q4));
}
