//! LA8 run r4: the stop-shaped cases of the tool-call closed signal, split
//! out of `shaping_la8_tool_calls.rs` - that file passed the rules' 400-line
//! cap once r4's F1 test joined it, the same way r3 split
//! `shaping_la8_tool_calls_counted.rs` out - with the same helpers over the
//! shared `data/shaping_la7/` units. It holds the r4/F1 case (a call closed
//! BY the stop), the stop-with-an-open-call case and the r4/F6 stop-string
//! case.
//!
//! The written call texts and the `tools` value are the LA8 r1 corpus data
//! (`shaping_la8_tool_calls.rs` 30-66, from `data/shaping_la7/`
//! `gen_shaper_corpus.py` 1287-1291 and `test_tool_choice.py`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::shaping::{Action, DoneInfo, Next, ShapeConfig, ShapeEncode, Shaper};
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

/// The call opened but not written: past `<function=search>` (the stream
/// announced it with a `tool_start`) up to `<parameter=q>`, nothing closing.
const CALL_OPEN: &str = "<tool_call>\n<function=search>\n<parameter=q>";

/// A call that announces itself and then goes out MALFORMED: `2+2` before a
/// `<parameter=q` without its `>` is a body `parse_tool_call` rejects
/// (parse.rs 889-891), so the whole call - its close tag included - comes out
/// as text (parse.rs 2750-2764).
const BROKEN_CLOSE_TEXT: &str = "<tool_call>\n<function=search>\n2+2\n<parameter=q</tool_call>tail";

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

/// What `feed` reports: the events of the fed tokens, how many tokens it fed,
/// and whether a Step said `Action::EndPass` (r4/F4: a real driver STOPS the
/// engine there - S2094-2095 - so `feed` stops too).
struct Fed {
    events: Vec<Event>,
    bytes: usize,
    ended: bool,
}

/// Feed `text` one byte token at a time through `on_token`, collecting the
/// events every Step yields, and stop at the first `Action::EndPass`.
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

/// The `(tool_start, tool_call)` counts of a batch, for what came out.
fn tool_counts(events: &[Event]) -> (usize, usize) {
    (count(events, EventKind::ToolStart), count(events, EventKind::ToolCall))
}

/// The `text` of every content event, concatenated: the content stream as it
/// reached the client (r4/F6: where the stop string cut it).
fn content_text(events: &[Event]) -> String {
    events
        .iter()
        .filter(|ev| ev.kind == EventKind::Content)
        .map(|ev| ev.text.as_str())
        .collect()
}

/// Start through `start` (`stream_tools` on), write `text`, end the reply on the
/// engine's stop, run `end_pass` and `finish`; back come every event yielded
/// and the done. A pass the `text` already ended (F4) skips the stop token:
/// the driver had `STOP`ped the engine.
fn run_to_stop(tok: ByteTokenizer, cfg: ShapeConfig, text: &str) -> (Vec<Event>, DoneInfo) {
    let (mut shaper, opening) = start(cfg, &tok, Some(&tools()));
    let _plan = shaper.begin_pass();
    let mut events = opening;
    let fed = feed(&mut shaper, tok, text);
    events.extend(fed.events);
    if !fed.ended {
        let step = shaper.on_token(end_id(tok)).expect("the stop token feeds");
        assert_eq!(step.action, Action::EndPass, "the stop token ends the pass");
        events.extend(step.events);
    }
    let (pass_evs, next) = shaper.end_pass(false, false).expect("end_pass is Ok");
    assert!(matches!(next, Next::Done), "the stop token ends the reply");
    events.extend(pass_evs);
    let (fin_evs, done) = shaper.finish();
    events.extend(fin_evs);
    (events, done)
}

/// The call opened and the reply ends on the engine's stop with it still open:
/// not whole.
#[test]
fn a_stop_with_a_call_still_open_is_not_whole() {
    let tok = ByteTokenizer::new();
    let (events, done) = run_to_stop(tok, unit_cfg(false), CALL_OPEN);
    assert_eq!(tool_counts(&events), (1, 0), "announced itself, never closed");
    assert_eq!(done.finish, "stop", "S2001: the engine's stop token ends the reply");
    assert!(!done.tool_calls_whole, "openai.py L148: the opened call is not closed");
    assert!(!done.ends_on_tool_calls());
}

/// r4/F1: a streamed call whose close tag is HELD at the last written byte
/// (the scan is `Done` and the parser holds `</tool_call>`, `closes_again`,
/// parse.rs 284-301) and the reply then ends on the engine's stop: the stop
/// itself closes the call - the `tool_call` arrives in the `end_pass` extras
/// or the `finish` flush, in no token Step. Whole, and the reply ends on
/// tool calls.
#[test]
fn a_streamed_call_closed_by_the_stop_ends_on_tool_calls() {
    let tok = ByteTokenizer::new();
    let (mut shaper, opening) = start(call_cfg(false), &tok, Some(&tools()));
    let _plan = shaper.begin_pass();
    let mut events = opening;
    let fed = feed(&mut shaper, tok, CALL_TEXT);
    assert!(!fed.ended, "the whole call holds no stop, no cap, no break");
    assert_eq!(
        tool_counts(&fed.events),
        (1, 0),
        "the call announced itself and no token Step closed it: {:?}",
        kinds(&fed.events)
    );
    events.extend(fed.events);
    let step = shaper.on_token(end_id(tok)).expect("the stop token feeds");
    assert_eq!(step.action, Action::EndPass, "the stop token ends the pass");
    assert_eq!(
        count(&step.events, EventKind::ToolCall),
        0,
        "the stop token's Step carries no close: {:?}",
        kinds(&step.events)
    );
    events.extend(step.events);
    let (pass_evs, next) = shaper.end_pass(false, false).expect("end_pass is Ok");
    assert!(matches!(next, Next::Done), "the stop token ends the reply");
    let (fin_evs, done) = shaper.finish();
    let in_pass = count(&pass_evs, EventKind::ToolCall);
    let in_finish = count(&fin_evs, EventKind::ToolCall);
    assert_eq!(
        (in_pass, in_finish),
        (0, 1),
        "the stop held no close of its own: the parser's finish flush delivers it: \
         pass {:?}, finish {:?}",
        kinds(&pass_evs),
        kinds(&fin_evs)
    );
    events.extend(pass_evs);
    events.extend(fin_evs);
    assert_eq!(done.finish, "stop", "S2001: the stop token says stop");
    assert!(
        done.tool_calls_whole,
        "openai.py L148: the close the stop held counts at the finish (openai.py counts every event)"
    );
    assert!(done.ends_on_tool_calls(), "openai.py L150: whole and stop");
}

/// r2/r3: a stop string matching the call's closing markup: the closing
/// `tool_call` is not yielded, the reply is not whole. A well-formed call's close
/// is NOT reachable for the cut (`cut` matches only content text), so this drives
/// the reachable shape: the call announces itself with a `tool_start`, its body
/// is malformed (`BROKEN_CLOSE_TEXT`), so the whole call comes out as TEXT
/// carrying the close (parse.rs 2750-2764) - and there the stop cuts it. The
/// shape r2 ran (`<function=search` with no `>`) never let the close reach a text
/// event (an announced call that is not `Done` is dropped at the finish, parse.rs
/// 2790-2818), so it pinned no stop at all; the second run below drives the same
/// text with no stop string, which is what makes the stop's assertions the
/// stop's. r4/F6 adds the cut itself: the content stream the events carry ends
/// right before the stop string, where the second run carries it.
#[test]
fn a_stop_string_cutting_the_close_is_not_whole() {
    let tok = ByteTokenizer::new();
    let mut cfg = call_cfg(false);
    cfg.stops = vec!["</tool_call>".to_string()];
    let (mut shaper, opening) = start(cfg, &tok, Some(&tools()));
    let _plan = shaper.begin_pass();
    let mut events = opening;
    let fed = feed(&mut shaper, tok, BROKEN_CLOSE_TEXT);
    assert!(
        fed.ended,
        "the stop string ended the pass inside the feed: F4 stops feeding there"
    );
    events.extend(fed.events);
    let (pass_evs, next) = shaper.end_pass(true, false).expect("end_pass is Ok");
    assert!(matches!(next, Next::Done), "the stop broke the pass");
    events.extend(pass_evs);
    let (fin_evs, done) = shaper.finish();
    events.extend(fin_evs);
    assert_eq!(
        tool_counts(&events),
        (1, 0),
        "announced itself, the cut close never became a tool_call: {:?}",
        kinds(&events)
    );
    assert!(done.stop_hit, "S2383: the stop string is what ended the reply");
    let hit = done.stop_sequence.as_deref();
    assert_eq!(hit, Some("</tool_call>"), "the stop that hit");
    assert_eq!(done.finish, "stop", "S2038: the stop string ends the reply on stop");
    assert!(!done.tool_calls_whole, "no closed call");
    assert!(!done.ends_on_tool_calls());
    assert_eq!(
        content_text(&events),
        "<tool_call>\n<function=search>\n2+2\n<parameter=q",
        "F6: the content stops RIGHT before the stop string - its text reaches no content event"
    );
    // The same text with NO stop string: the same call events, no stop hit,
    // and the content DOES carry the close tag the first run's stop cut.
    let (mut shaper2, opening2) = start(call_cfg(false), &tok, Some(&tools()));
    let _plan = shaper2.begin_pass();
    let mut events2 = opening2;
    events2.extend(feed(&mut shaper2, tok, BROKEN_CLOSE_TEXT).events);
    let (pass_evs2, _) = shaper2.end_pass(true, false).expect("end_pass is Ok");
    events2.extend(pass_evs2);
    let (fin_evs2, done2) = shaper2.finish();
    events2.extend(fin_evs2);
    assert_eq!(
        tool_counts(&events2),
        (1, 0),
        "without the stop string the same call events come out: {:?}",
        kinds(&events2)
    );
    assert!(!done2.stop_hit, "no stop string: nothing to hit");
    assert_ne!(done2.finish, done.finish, "the stop made it stop");
    assert!(
        content_text(&events2).contains("</tool_call>"),
        "F6: without the stop the same content carries the close: {:?}",
        content_text(&events2)
    );
}
