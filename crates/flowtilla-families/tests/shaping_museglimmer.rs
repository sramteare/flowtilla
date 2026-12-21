//! Tests for the Muse Glimmer dialect in the engine's Shaper: the dialect
//! values against the parser corpus's `constants`
//! (`flowtilla-models/tests/data/museglimmer/parser_corpus.json`), the
//! `ShapeParser` seam over `GlimmerParser` against the corpus's `parser`
//! cases - fed through the trait object the Shaper reads, every case's
//! deltas then `finish`, compared on kind, text, call name and arguments -
//! and one Shaper run whose reasoning budget's close writes
//! `REASONING_CLOSE` into the reply. The LA7 helpers (the marks of
//! `data/shaping_la7/shaper_dialect.rs`, the unit config of
//! `data/shaping_la7/shaper_units.rs`) load with `#[path]` the way the
//! run-8g crates load them; `Shaper::new` is generic over the parser, so the
//! run drives a `GlimmerParser` with no change outside `src/shaping/`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::shaping::{Action, Next, PState, ShapeParser, ShapeTok, Shaper};
use flowtilla_families::museglimmer::dialect::{GlimmerParser, REASONING_CLOSE};
use flowtilla_models::byte_tok::ByteTokenizer;
use flowtilla_models::parse::{Event, EventKind};
use serde_json::Value;

// The run needs only the marks; `qwen_shape_dialect` rides along in the shared
// helper (the run-8g crates load the module the same way) and is unused here.
#[allow(dead_code)]
#[path = "../../flowtilla-engine/tests/data/shaping_la7/shaper_dialect.rs"]
mod shaper_dialect;
use shaper_dialect::marks;
#[path = "../../flowtilla-engine/tests/data/shaping_la7/shaper_units.rs"]
mod shaper_units;

#[path = "support/dialects.rs"]
mod dialects;
use shaper_units::unit_cfg;

/// The parser corpus, read the way the brief names it.
fn corpus() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../flowtilla-models/tests/data/museglimmer/parser_corpus.json"
    );
    let text = std::fs::read_to_string(path).expect("the corpus file must exist");
    serde_json::from_str(&text).expect("the corpus is JSON")
}

/// The compared shape of one event: the kind, the text and the call's name
/// and arguments (the call id is a random uuid in Python, counted here, and
/// the corpus never records one).
type Shaped = (EventKind, String, Option<(String, Value)>);

fn shape(ev: &Event) -> Shaped {
    let call = ev.call.as_ref().map(|c| (c.name.clone(), c.arguments.clone()));
    (ev.kind, ev.text.clone(), call)
}

fn shapes(evs: &[Event]) -> Vec<Shaped> {
    evs.iter().map(shape).collect()
}

/// The corpus's dialect constants equal the engine's dialect values:
/// `reasoning_close`, `reasoning_wrap_up`, `answer_lead`, `call_newlines`,
/// `thinks_in_blocks` (`dialects::museglimmer_texts`) and `reasoning_ban`,
/// `forced_call_ends_reply`, `nothink_lead` (`dialects::museglimmer_dialect`).
#[test]
fn constants_match_the_corpus() {
    let corpus = corpus();
    let c = &corpus["constants"];
    let texts = dialects::museglimmer_texts();
    let dialect = dialects::museglimmer_dialect(Vec::new());

    let str_field = |key: &str, got: &str| {
        let want = c[key]
            .as_str()
            .unwrap_or_else(|| panic!("constants.{key} is not a string"));
        assert_eq!(got, want, "the dialect's {key}");
    };
    str_field("reasoning_close", &texts.reasoning_close);
    str_field("reasoning_wrap_up", &texts.reasoning_wrap_up);
    str_field("answer_lead", &texts.answer_lead);
    str_field("reasoning_ban", &dialect.reasoning_ban);
    str_field("nothink_lead", &dialect.no_think_lead);

    let want_newlines = c["call_newlines"]
        .as_i64()
        .expect("constants.call_newlines is a number");
    assert_eq!(
        texts.call_newlines,
        usize::try_from(want_newlines).expect("the corpus's call_newlines is not negative"),
        "the dialect's call_newlines"
    );
    assert_eq!(
        texts.thinks_in_blocks,
        c["thinks_in_blocks"]
            .as_bool()
            .expect("constants.thinks_in_blocks is a boolean"),
        "the dialect's thinks_in_blocks"
    );
    assert_eq!(
        dialect.forced_call_ends_reply,
        c["forced_call_ends_reply"]
            .as_bool()
            .expect("constants.forced_call_ends_reply is a boolean"),
        "the dialect's forced_call_ends_reply"
    );
}

/// Every `parser` corpus case through the `ShapeParser` seam: the deltas
/// then `finish` give the corpus's events, on kind, text, call name and
/// arguments.
#[test]
fn seam_matches_the_corpus() {
    let corpus = corpus();
    let cases = corpus["parser"].as_array().expect("the parser cases");
    assert!(!cases.is_empty(), "the corpus holds no parser cases");
    assert_eq!(cases.len(), 52, "the corpus holds 52 parser cases");
    let mut fails: Vec<String> = Vec::new();

    for case in cases {
        let name = case["name"].as_str().unwrap_or_default().to_string();
        let thinking = case["thinking"].as_bool().unwrap_or(false);
        let stream_tools = case["stream_tools"].as_bool().unwrap_or(true);
        let tools_val = case["tools"].clone();
        let tools = if tools_val.is_null() { None } else { Some(&tools_val) };
        // The seam the Shaper reads: the trait object, not the concrete type.
        let mut parser: Box<dyn ShapeParser> = Box::new(GlimmerParser::new(thinking, tools, stream_tools));

        let mut got: Vec<Event> = Vec::new();
        for delta in case["deltas"].as_array().map_or_else(Vec::new, Vec::clone) {
            let s = delta
                .as_str()
                .unwrap_or_else(|| panic!("{name}: a delta is not a string"));
            got.extend(ShapeParser::feed(parser.as_mut(), s, false));
        }
        let got_finish = ShapeParser::finish(parser.as_mut());

        let want = case["events"].as_array().map_or_else(Vec::new, Vec::clone);
        let want_finish = case["finish"].as_array().map_or_else(Vec::new, Vec::clone);
        let want: Vec<Shaped> = want.iter().map(|v| shape_of_value(v, &name)).collect();
        let want_finish: Vec<Shaped> = want_finish.iter().map(|v| shape_of_value(v, &name)).collect();

        if shapes(&got) != want {
            fails.push(format!(
                "{name}: feed events differ:\n got  {:?}\n want {want:?}",
                shapes(&got)
            ));
        }
        if shapes(&got_finish) != want_finish {
            fails.push(format!(
                "{name}: finish events differ:\n got  {:?}\n want {want_finish:?}",
                shapes(&got_finish)
            ));
        }
    }

    assert!(
        fails.is_empty(),
        "{} seam mismatch(es):\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// One wanted event from the corpus: kind, text, call name and arguments.
fn shape_of_value(v: &Value, name: &str) -> Shaped {
    let kind = match v["kind"]
        .as_str()
        .unwrap_or_else(|| panic!("{name}: an event has no kind"))
    {
        "reasoning" => EventKind::Reasoning,
        "content" => EventKind::Content,
        "tool_call" => EventKind::ToolCall,
        "tool_start" => EventKind::ToolStart,
        "tool_args" => EventKind::ToolArgs,
        other => panic!("{name}: unknown event kind {other}"),
    };
    let text = v["text"]
        .as_str()
        .unwrap_or_else(|| panic!("{name}: an event text is not a string"))
        .to_string();
    let call = if v["call"].is_null() {
        None
    } else {
        Some((
            v["call"]["name"]
                .as_str()
                .unwrap_or_else(|| panic!("{name}: a call has no name"))
                .to_string(),
            v["call"]["arguments"].clone(),
        ))
    };
    (kind, text, call)
}

/// The seam's state through the header: `" to=sel"` leaves the parser in
/// `"header"` (`PState::Header`), `" to=self<|message|>x"` in
/// `"reasoning"`, `" to=user<|message|>x"` in `"content"` - Python's
/// `parser.state` strings (museglimmer.py 74-79), Header equal to none of
/// the others as service.py 225-548's comparisons read it.
#[test]
fn seam_state_through_the_header() {
    let state_after = |feed: &str| {
        let mut parser: Box<dyn ShapeParser> = Box::new(GlimmerParser::new(true, None, true));
        ShapeParser::feed(parser.as_mut(), feed, false);
        ShapeParser::state(parser.as_mut())
    };
    assert_eq!(state_after(" to=sel"), PState::Header, "a header-only feed");
    assert_eq!(
        state_after(" to=self<|message|>x"),
        PState::Reasoning,
        "a message to self"
    );
    assert_eq!(
        state_after(" to=user<|message|>x"),
        PState::Content,
        "a message to the user"
    );
}

/// One Shaper run over a `GlimmerParser`: the reasoning budget closes the
/// thinking and the close the run feeds after it is `REASONING_CLOSE` -
/// `"<|eom|><|start|>assistant"` (museglimmer.py 241): reasoning that
/// reached its budget ends its message, the next message opens and the
/// model names its recipient.
#[test]
fn a_budget_close_writes_the_reasoning_close() {
    let tok = ByteTokenizer::new();
    let mut cfg = unit_cfg(true);
    // The budget the run closes on: `AnswerRoom::Fixed(0)` leaves
    // `answer_budget` answering the config's own budget.
    cfg.budget = Some(4);
    // The stop ids stay empty: the byte tokenizer has no single-id specials
    // for the dialect's stop texts (`STOP_TEXTS = (EOT, END_TEXT)`), and
    // every byte of them occurs in the run's text, so any id encoded from
    // them would break the run on an ordinary token; this run pins no
    // stop-id branch.
    let dialect = dialects::museglimmer_dialect(Vec::new());
    let (mut shaper, opening) = Shaper::new(cfg, dialect, &tok, marks(), GlimmerParser::new(true, None, true));
    assert!(opening.is_empty(), "no force: the opening is empty");
    let _plan = shaper.begin_pass();

    // The message header the model writes: `" to=self<|message|>"` opens the
    // reasoning (the recipient `self` is Python's thinking message).
    let mut ended = false;
    for b in " to=self<|message|>abc".bytes() {
        let step = shaper.on_token(u32::from(b)).expect("a token feeds");
        if step.action == Action::EndPass {
            ended = true;
            break;
        }
        assert_eq!(step.action, Action::Continue, "the budget has not run out yet");
    }
    assert!(ended, "the budget closed the thinking");

    let (_events, next) = shaper.end_pass(false, false).expect("the pass ends");
    let Next::Continue { extra_ids } = next else {
        panic!("the close continues the reply: {next:?}");
    };
    // The text the run feeds after the close (S2223-2237's extras): the
    // dialect's close, written into the reply.
    let fed = ShapeTok::decode(&tok, &extra_ids);
    assert!(
        fed.contains(REASONING_CLOSE),
        "the close the run feeds does not hold REASONING_CLOSE: {fed:?}"
    );
    assert!(
        fed.contains("<|eom|><|start|>assistant"),
        "the close the run feeds is not the message-opening one: {fed:?}"
    );
}
