//! LA8 run r1/r2: the tool-call closed signal on `DoneInfo` (`tool_calls_whole`)
//! and its `ends_on_tool_calls()` reading - the way `serve/api/openai.py`
//! 131-150 (basalt @ 0db0a4faa) decides `finish_reason: "tool_calls"`. The
//! Shaper is driven through its public API only: `start`, `begin_pass`,
//! `on_token` per byte token, `end_pass`, `finish`.
//!
//! The written call and the `tools` value are copied from the LA7 corpus data:
//! `tc_opening` (`data/shaping_la7/gen_shaper_corpus.py` 1287-1291) plus the
//! fake engine's ARGS (L1270-1271, serve `test_tool_choice.py` L22), and the
//! corpus session 44's `inputs.tools` - the `openai_to_messages` (L1284-1287)
//! of `test_tool_choice.py` FN (L53-55).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::shaping::{DoneInfo, Next, ShapeConfig, ShapeEncode, Shaper};
use flowtilla_models::byte_tok::ByteTokenizer;
use flowtilla_models::parse::{Event, EventKind, OutputParser};
use serde_json::{json, Value};

#[path = "data/shaping_la7/shaper_dialect.rs"]
mod shaper_dialect;
use shaper_dialect::{marks, qwen_dialect};
#[path = "data/shaping_la7/shaper_units.rs"]
mod shaper_units;
use shaper_units::unit_cfg;
#[path = "data/shaping_la7/shaper_start.rs"]
mod shaper_start;
use shaper_start::start;

/// The parser's `tools`: the corpus session's `openai_to_messages` pair.
fn tools() -> Value {
    json!([
        {"name": "search", "description": "search the web",
         "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}},
        {"name": "done", "parameters": {"type": "object", "properties": {}}}
    ])
}

/// A whole written call: the forced opening's text plus the fake engine's
/// ARGS, ending on the closing `</tool_call>`.
const CALL_TEXT: &str = concat!(
    "<tool_call>\n<function=search>\n<parameter=q>\n2+2\n</parameter",
    ">\n</function>\n</tool_call>"
);

/// The same call through `</function>`: the scan is `Done` and only the
/// close tag is missing, so the closing `tool_call` arrives at the parser's
/// finish (frontend.py 1958-1966, as ported in parse.rs `finish`).
const CALL_NO_CLOSE: &str = concat!(
    "<tool_call>\n<function=search>\n<parameter=q>\n2+2\n</parameter",
    ">\n</function>"
);

/// The call opened but not written: past `<function=search>` (the stream
/// announced it with a `tool_start`) up to `<parameter=q>`, nothing closing.
const CALL_OPEN: &str = "<tool_call>\n<function=search>\n<parameter=q>";

/// `n`: the call's texts are longer than the unit config's plain cap.
fn call_cfg(thinking: bool) -> ShapeConfig {
    let mut cfg = unit_cfg(thinking);
    cfg.max_new = 256;
    cfg
}

/// The engine's stop token as one id (`shaping_la7_shaper_token.rs:30-31`).
fn end_id(tok: ByteTokenizer) -> u32 {
    let ids = ShapeEncode::encode(&tok, "<|im_end|>", true);
    assert_eq!(ids.len(), 1, "the end token is one id");
    ids[0]
}

/// The closed call with the next call's open tag written past it: the open
/// tag resolves the held close tag, so the closing `tool_call` arrives in a
/// token Step (the way a reply that really goes on to a second call does).
fn call_released_by_next_open() -> String {
    format!("{CALL_TEXT}<tool_call>")
}

/// Feed `text` one byte token at a time through `on_token`, collecting the
/// events every Step yields.
fn feed(shaper: &mut Shaper<'_, ByteTokenizer, OutputParser>, tok: ByteTokenizer, text: &str) -> Vec<Event> {
    let mut events = Vec::new();
    for t in ShapeEncode::encode(&tok, text, true) {
        events.extend(shaper.on_token(t).expect("the token feeds").events);
    }
    events
}

/// The event kinds in order, for a failure message that says where they came
/// out (which run piece yielded the `tool_start`/`tool_call`).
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

/// Start through `start` (`stream_tools` on), write `text`, end the reply on the
/// engine's stop, run `end_pass` and `finish`; back come every event yielded
/// and the done.
fn run_to_stop(tok: ByteTokenizer, cfg: ShapeConfig, text: &str) -> (Vec<Event>, DoneInfo) {
    let (mut shaper, opening) = start(cfg, &tok, Some(&tools()));
    let _plan = shaper.begin_pass();
    let mut events = opening;
    events.extend(feed(&mut shaper, tok, text));
    let step = shaper.on_token(end_id(tok)).expect("the stop token feeds");
    events.extend(step.events);
    let (pass_evs, next) = shaper.end_pass(false, false).expect("end_pass is Ok");
    assert!(matches!(next, Next::Done), "the stop token ends the reply");
    events.extend(pass_evs);
    let (fin_evs, done) = shaper.finish();
    events.extend(fin_evs);
    (events, done)
}

/// A streamed call closed with the engine's stop: whole, and the reply ends
/// on tool calls.
#[test]
fn a_streamed_call_closed_with_stop_ends_on_tool_calls() {
    let tok = ByteTokenizer::new();
    let (mut shaper, opening) = start(call_cfg(false), &tok, Some(&tools()));
    let _plan = shaper.begin_pass();
    let mut events = opening;
    let fed = feed(&mut shaper, tok, &call_released_by_next_open());
    assert_eq!(
        count(&fed, EventKind::ToolStart),
        1,
        "the written call announced itself: {:?}",
        kinds(&fed)
    );
    assert_eq!(
        count(&fed, EventKind::ToolCall),
        1,
        "the next call's open tag released the close: {:?}",
        kinds(&fed)
    );
    events.extend(fed);
    let step = shaper.on_token(end_id(tok)).expect("the stop token feeds");
    events.extend(step.events);
    let (pass_evs, next) = shaper.end_pass(false, false).expect("end_pass is Ok");
    assert!(matches!(next, Next::Done), "the stop token ends the reply");
    events.extend(pass_evs);
    let (fin_evs, done) = shaper.finish();
    events.extend(fin_evs);
    assert_eq!(done.finish, "stop", "the stop token gives finish stop");
    assert!(
        done.tool_calls_whole,
        "openai.py L148: one call, the streamed one closed"
    );
    assert!(done.ends_on_tool_calls(), "openai.py L150: whole and stop");
}

/// A plain reply is not whole even though it ends on the stop.
#[test]
fn a_reply_without_calls_is_not_whole() {
    let tok = ByteTokenizer::new();
    let (events, done) = run_to_stop(tok, unit_cfg(false), "Hi there.");
    assert_eq!(
        count(&events, EventKind::ToolStart) + count(&events, EventKind::ToolCall),
        0,
        "no call events at all"
    );
    assert_eq!(done.finish, "stop", "the stop token still gives stop");
    assert!(!done.tool_calls_whole, "calls = 0: Python's `calls and ...` is falsy");
    assert!(
        !done.ends_on_tool_calls(),
        "a stop with no call is not a `tool_calls` finish"
    );
}

/// The call opened but the cap ran out inside it: not whole.
#[test]
fn a_streamed_call_cut_off_is_not_whole() {
    let tok = ByteTokenizer::new();
    let mut cfg = unit_cfg(false);
    cfg.max_new = 42; // the pass cap falls inside the written call
    let (events, done) = run_to_stop(tok, cfg, CALL_OPEN);
    assert_eq!(
        count(&events, EventKind::ToolStart),
        1,
        "the call opened before the cap ran out"
    );
    assert_eq!(
        count(&events, EventKind::ToolCall),
        0,
        "the closing markup never came, the finish holds no tool_call either"
    );
    assert!(!done.tool_calls_whole, "openai.py L148: the opened call is not closed");
    assert!(!done.ends_on_tool_calls());
}

/// A closed call with a length finish: whole, but not a `tool_calls` finish.
#[test]
fn whole_calls_with_a_length_finish_do_not_end_on_tool_calls() {
    let tok = ByteTokenizer::new();
    let (mut shaper, opening) = start(call_cfg(false), &tok, Some(&tools()));
    let _plan = shaper.begin_pass();
    let mut events = opening;
    events.extend(feed(&mut shaper, tok, CALL_TEXT));
    events.extend(feed(&mut shaper, tok, "The answer is 4.")); // the cap runs out here
    let (pass_evs, next) = shaper.end_pass(true, false).expect("end_pass is Ok");
    assert!(matches!(next, Next::Done), "the drained pass at the cap ends the reply");
    events.extend(pass_evs);
    let (fin_evs, done) = shaper.finish();
    events.extend(fin_evs);
    assert_eq!(
        (
            count(&events, EventKind::ToolStart),
            count(&events, EventKind::ToolCall)
        ),
        (1, 1),
        "the call streamed; its close came at the finish flush"
    );
    assert_eq!(done.finish, "length", "no stop came: S1741 left the finish at length");
    assert!(done.tool_calls_whole, "the call closed before the cap");
    assert!(
        !done.ends_on_tool_calls(),
        "openai.py L150: whole, but the finish is not stop"
    );
}

/// A cancelled reply whose call closes only at the finish: whole, but "cancel"
/// is not a `tool_calls` finish.
#[test]
fn a_cancelled_reply_with_whole_calls_does_not_end_on_tool_calls() {
    let tok = ByteTokenizer::new();
    let (mut shaper, opening) = start(call_cfg(false), &tok, Some(&tools()));
    let _plan = shaper.begin_pass();
    let mut events = opening;
    events.extend(feed(&mut shaper, tok, CALL_NO_CLOSE)); // only the close tag is missing
    assert_eq!(count(&events, EventKind::ToolStart), 1, "the call streamed");
    assert_eq!(
        count(&events, EventKind::ToolCall),
        0,
        "the closing tool_call arrives only at the finish"
    );
    let (pass_evs, next) = shaper.end_pass(false, true).expect("end_pass is Ok");
    assert!(matches!(next, Next::Done), "the cancel ends the reply");
    events.extend(pass_evs);
    let (fin_evs, done) = shaper.finish();
    events.extend(fin_evs);
    assert_eq!(
        count(&events, EventKind::ToolCall),
        1,
        "the close-tag-missing call closes at the finish (openai.py counts it)"
    );
    assert_eq!(done.finish, "cancel", "S2274: a cancelled reply says cancel");
    assert!(done.tool_calls_whole, "every streamed call got its closing tool_call");
    assert!(
        !done.ends_on_tool_calls(),
        "openai.py L150: whole, but the finish is not stop"
    );
}

/// Two streamed calls with the second left open: not whole.
#[test]
fn two_calls_one_left_open_is_not_whole() {
    let tok = ByteTokenizer::new();
    let (events, done) = run_to_stop(tok, call_cfg(false), &format!("{CALL_TEXT}{CALL_OPEN}"));
    assert_eq!(count(&events, EventKind::ToolStart), 2, "both calls opened");
    assert_eq!(count(&events, EventKind::ToolCall), 1, "only the first one closed");
    assert!(
        !done.tool_calls_whole,
        "openai.py L148: streamed is not a subset of finished"
    );
    assert!(!done.ends_on_tool_calls());
}

/// r2: a stop string matching the call's closing markup: the closing
/// `tool_call` is not yielded, the reply is not whole. (A well-formed call's
/// close is NOT reachable for the cut - `cut` matches only content text and
/// the tool events pass it by - so this pins the reachable shape: the
/// malformed call goes out as text carrying the close, and the stop cuts
/// that; the report states which events came out.)
#[test]
fn a_stop_string_cutting_the_close_is_not_whole() {
    let tok = ByteTokenizer::new();
    let mut cfg = call_cfg(false);
    cfg.stops = vec!["</tool_call>".to_string()];
    // `<function=search` with no `>`: the call never parses, so its close
    // comes out as text - and there the stop string hits.
    let (mut shaper, opening) = start(cfg, &tok, Some(&tools()));
    let _plan = shaper.begin_pass();
    let mut events = opening;
    events.extend(feed(&mut shaper, tok, "<tool_call>\n<function=search</tool_call>tail"));
    let (pass_evs, next) = shaper.end_pass(true, false).expect("end_pass is Ok");
    assert!(matches!(next, Next::Done), "the drained pass ends the reply");
    events.extend(pass_evs);
    let (fin_evs, done) = shaper.finish();
    events.extend(fin_evs);
    assert_eq!(
        (
            count(&events, EventKind::ToolStart),
            count(&events, EventKind::ToolCall)
        ),
        (1, 0),
        "the call announced itself; the cut close never became a tool_call"
    );
    assert!(!done.tool_calls_whole, "no closed call");
    assert!(!done.ends_on_tool_calls());
}

/// r2: `stream_tools` off: the whole call comes out as a single `tool_call`
/// with no `tool_start`, and openai.py L139-144 counts it: whole.
#[test]
fn a_whole_call_without_tool_start_counts() {
    let tok = ByteTokenizer::new();
    // The parser is built here with stream_tools OFF, the way
    // data/shaping_la7/shaper_start.rs:17-21 builds it with `true`.
    let parser = OutputParser::new(false, Some(&tools()), false);
    let (mut shaper, opening) = Shaper::new(call_cfg(false), qwen_dialect(tok), &tok, marks(), parser);
    let _plan = shaper.begin_pass();
    let mut events = opening;
    events.extend(feed(&mut shaper, tok, CALL_TEXT));
    let step = shaper.on_token(end_id(tok)).expect("the stop token feeds");
    events.extend(step.events);
    let (pass_evs, next) = shaper.end_pass(false, false).expect("end_pass is Ok");
    assert!(matches!(next, Next::Done), "the stop token ends the reply");
    events.extend(pass_evs);
    let (fin_evs, done) = shaper.finish();
    events.extend(fin_evs);
    assert_eq!(
        count(&events, EventKind::ToolStart),
        0,
        "stream_tools off announced nothing"
    );
    assert_eq!(count(&events, EventKind::ToolCall), 1, "the whole call came out closed");
    assert_eq!(done.finish, "stop", "the stop token gives finish stop");
    assert!(
        done.tool_calls_whole,
        "openai.py L139-144: a call that never streamed counts"
    );
    assert!(done.ends_on_tool_calls(), "openai.py L150: whole and stop");
}
