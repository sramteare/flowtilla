//! LA8 run r3 item 1: the tool-call tally counts the events of the FORCED
//! OPENING (`shaper_pass.rs` 199-200 `tally.note(&opening)`) and of the
//! `end_pass` extras (`shaper_end.rs` 43 `tally.note(&events)`). Split out of
//! `shaping_la8_tool_calls.rs` in r3 - that crate sits at the rules' 400-line
//! cap - with the same helpers over the shared `data/shaping_la7/` units.
//!
//! The force text is the corpus's: `data/shaping_la7/shaper_corpus.jsonl` 45
//! (`thinking` false, the forced-opening session) and 43
//! (`test_tool_choice.py:154 test_forced_after_the_thinking`, `thinking` true)
//! both spell `inputs.force` as `<tool_call>\n<function=search>\n`, the
//! force that completes a call header and so streams `tool_start`/`tool_args`
//! (see `shaping_la7_shaper_opening.rs` 25-32 and the extras-tagged events of
//! session 43, which hold the forced call's `tool_start`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::shaping::{Action, Next, ShapeConfig, ShapeEncode, Shaper};
use flowtilla_models::byte_tok::ByteTokenizer;
use flowtilla_models::parse::{Event, EventKind, OutputParser};
use serde_json::{json, Value};

#[path = "data/shaping_la7/shaper_dialect.rs"]
mod shaper_dialect;
#[path = "data/shaping_la7/shaper_start.rs"]
mod shaper_start;
use shaper_start::start;
#[path = "data/shaping_la7/shaper_units.rs"]
mod shaper_units;

#[path = "support/dialects.rs"]
mod dialects;
use shaper_units::unit_cfg;

/// The forced call header of corpus sessions 43 and 45.
const FORCE: &str = "<tool_call>\n<function=search>\n";

/// The `tools` of those sessions (`shaping_la8_tool_calls.rs` 30-37).
fn tools() -> Value {
    json!([
        {"name": "search", "description": "search the web",
         "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}},
        {"name": "done", "parameters": {"type": "object", "properties": {}}}
    ])
}

/// A whole written call (`shaping_la8_tool_calls.rs` 39-44).
const CALL_TEXT: &str = concat!(
    "<tool_call>\n<function=search>\n<parameter=q>\n2+2\n</parameter",
    ">\n</function>\n</tool_call>"
);

/// The forced call's text after its header, ending MALFORMED: `2+2` before the
/// `<parameter=q` without its `>` makes `call_end` (parse.rs 454) close at the
/// `</tool_call>` while `parse_tool_call` (parse.rs 889-891) rejects the body, so
/// the opened call goes out as text and gets no `tool_call`.
const BROKEN_BODY: &str = "2+2\n<parameter=q</tool_call>";

/// `n`: the call's texts are longer than the unit config's plain cap.
fn call_cfg(thinking: bool) -> ShapeConfig {
    let mut cfg = unit_cfg(thinking);
    cfg.max_new = 256;
    cfg.force = Some(FORCE.to_string());
    cfg
}

/// The engine's stop token as one id (`shaping_la7_shaper_token.rs:30-31`).
fn end_id(tok: ByteTokenizer) -> u32 {
    let ids = ShapeEncode::encode(&tok, "<|im_end|>", true);
    assert_eq!(ids.len(), 1, "the end token is one id");
    ids[0]
}

/// What `feed` reports: the events of the fed tokens, how many tokens it fed,
/// and whether a Step said `Action::EndPass` (r4/F4: a real driver STOPS the
/// engine there - S2094-2095 - so `feed` stops too).
struct Fed {
    events: Vec<Event>,
    bytes: usize,
    ended: bool,
}

/// Feed `text` one byte token at a time through `on_token`, stopping at the
/// first `Action::EndPass`.
fn feed(shaper: &mut Shaper<'_, ByteTokenizer, OutputParser>, tok: ByteTokenizer, text: &str) -> Fed {
    let mut fed = Fed {
        events: Vec::new(),
        bytes: 0,
        ended: false,
    };
    for t in ShapeEncode::encode(&tok, text, true) {
        fed.bytes += 1;
        let step = shaper.on_token(t).expect("the token feeds");
        fed.events.extend(step.events);
        if step.action == Action::EndPass {
            fed.ended = true;
            break;
        }
    }
    fed
}

/// The event kinds in order, for a failure message that says what came out.
fn kinds(events: &[Event]) -> Vec<&'static str> {
    events
        .iter()
        .map(|ev| match ev.kind {
            EventKind::Reasoning => "reasoning",
            EventKind::Content => "content",
            EventKind::ToolCall => "tool_call",
            EventKind::ToolStart => "tool_start",
            EventKind::ToolArgs => "tool_args",
        })
        .collect()
}

fn count(events: &[Event], kind: EventKind) -> usize {
    events.iter().filter(|ev| ev.kind == kind).count()
}

/// r3 item 1a: the call the FORCED OPENING opened is counted. With `thinking`
/// false and the corpus's header-completing force, `Shaper::new`'s opening
/// events hold the forced call's `tool_start`; that call is then left unclosed
/// (`BROKEN_BODY`), while a second, whole call closes. openai.py L148 is
/// `calls and streamed <= finished`: with the opening note the opened call sits
/// in `streamed` with no `tool_call`, so the reply is NOT whole; without it
/// (plant P8) the tally sees only the second call and calls the reply whole.
#[test]
fn a_call_opened_by_the_forced_opening_is_counted() {
    let tok = ByteTokenizer::new();
    let (mut shaper, opening) = start(call_cfg(false), &tok, Some(&tools()));
    let _plan = shaper.begin_pass();
    assert_eq!(
        count(&opening, EventKind::ToolStart),
        1,
        "the forced opening opened a call: {:?}",
        kinds(&opening)
    );
    assert_eq!(count(&opening, EventKind::ToolCall), 0, "the opening holds no close");
    let mut events = opening;
    events.extend(feed(&mut shaper, tok, BROKEN_BODY).events);
    events.extend(feed(&mut shaper, tok, CALL_TEXT).events);
    let step = shaper.on_token(end_id(tok)).expect("the stop token feeds");
    events.extend(step.events);
    let (pass_evs, next) = shaper.end_pass(false, false).expect("end_pass is Ok");
    assert!(matches!(next, Next::Done), "the forced one call ends the reply");
    events.extend(pass_evs);
    let (fin_evs, done) = shaper.finish();
    events.extend(fin_evs);
    assert_eq!(
        (
            count(&events, EventKind::ToolStart),
            count(&events, EventKind::ToolCall)
        ),
        (2, 1),
        "the opened call and the second one announced themselves, only the second closed: {:?}",
        kinds(&events)
    );
    assert_eq!(done.finish, "stop", "S2057: no second call after a forced one");
    assert!(
        !done.tool_calls_whole,
        "openai.py L148: the call the opening opened never closed"
    );
    assert!(!done.ends_on_tool_calls(), "openai.py L150: not a tool_calls finish");
}

/// r3 item 1b: the call the `end_pass` EXTRAS opened is counted (S2160 "a
/// forced call rides on the close of the thinking"). The model closes its
/// thinking on the engine's stop token (S1981-1986 `EndedThinking`), so
/// `end_pass` writes the forced opening into the extras and feeds it
/// (`shaper_end.rs` 87-117); those extras hold the forced call's `tool_start`,
/// as session 43's extras-tagged events spell it. The extras' call is then
/// `BROKEN_BODY`-unclosed while a second, whole call closes, so openai.py L148
/// is false only when the extras were counted: without the `end_pass` note
/// (plant P9) the tally sees only the second call and calls the reply whole.
#[test]
fn a_call_in_the_end_pass_extras_is_counted() {
    let tok = ByteTokenizer::new();
    let (mut shaper, opening) = start(call_cfg(true), &tok, Some(&tools()));
    let _plan = shaper.begin_pass();
    assert_eq!(opening.len(), 0, "with thinking on the force is no opening");
    let mut events = opening;
    events.extend(feed(&mut shaper, tok, "hm").events);
    let step = shaper.on_token(end_id(tok)).expect("the stop token in the thinking");
    events.extend(step.events);
    let (extras, next) = shaper.end_pass(false, false).expect("end_pass is Ok");
    assert!(
        matches!(next, Next::Continue { .. }),
        "S2162-2175: the closed thinking goes on with the close's extras"
    );
    assert_eq!(
        count(&extras, EventKind::ToolStart),
        1,
        "S2160: the forced call rides on the close of the thinking: {:?}",
        kinds(&extras)
    );
    events.extend(extras);
    let _plan = shaper.begin_pass();
    events.extend(feed(&mut shaper, tok, BROKEN_BODY).events);
    events.extend(feed(&mut shaper, tok, CALL_TEXT).events);
    let step = shaper.on_token(end_id(tok)).expect("the stop token feeds");
    events.extend(step.events);
    let (pass_evs, next) = shaper.end_pass(false, false).expect("end_pass is Ok");
    assert!(matches!(next, Next::Done), "the forced one call ends the reply");
    events.extend(pass_evs);
    let (fin_evs, done) = shaper.finish();
    events.extend(fin_evs);
    assert_eq!(
        (
            count(&events, EventKind::ToolStart),
            count(&events, EventKind::ToolCall)
        ),
        (2, 1),
        "the extras opened a call the second one's close does not finish: {:?}",
        kinds(&events)
    );
    assert_eq!(done.finish, "stop", "S2057: no second call after a forced one");
    assert!(
        !done.tool_calls_whole,
        "openai.py L148: the call the extras opened never closed"
    );
    assert!(!done.ends_on_tool_calls(), "openai.py L150: not a tool_calls finish");
}
