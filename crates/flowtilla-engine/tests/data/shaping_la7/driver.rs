//! The session driver for the run-8c/8e replay crates (`shaping_la7_end.rs`,
//! `shaping_la7_ports.rs`, `shaping_la7_ports_2.rs`): `replay`,
//! `shape_session` and their plan, pass and finish checks, split out of
//! `corpus.rs` in run 8g (which keeps the reader). Loaded with `#[path]` from
//! those crates next to the shared reader, as the module `shaping_driver`;
//! the reader's accessors come from the crate's `shaping_corpus` module, the
//! config mapping is the module `mapping` below and the Qwen dialect and the
//! marks the sibling `dialect.rs`. The replay uses every item, so nothing
//! here reads as dead code.

use crate::shaping_corpus::{
    as_i64, as_ids, as_obj, as_str, corpus, expected_events, field, opt_str, rust_event_text, sampled,
};
use flowtilla_engine::shaping::{Action, DoneInfo, Next, PassPlan, Shaper};
use flowtilla_models::byte_tok::ByteTokenizer;
use flowtilla_models::parse::{Event, EventKind, OutputParser};
use serde_json::{Map, Value};

#[path = "dialect.rs"]
mod dialect;
#[path = "mapping.rs"]
mod mapping;
use dialect::{marks, qwen_shape_dialect};
use mapping::{mapping, Mapping};

/// What the Shaper produced on one session, moved into `replay` for run 8e:
/// the concatenated content and reasoning texts (the generator's `text_of`,
/// L468-471), the complete tool calls as `(name, arguments)` (its `calls_of`,
/// L1316-1320), the done dict's finish, token counts and stop string, the
/// number of passes, every event's text and the prompt length the Shaper was
/// given (the text-prompt engine's `counted`). `check_finish` pins each field
/// against the session's own record before `replay` hands it back.
pub struct Shaped {
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<(String, Value)>,
    pub finish: String,
    pub completion_tokens: i64,
    pub reasoning_tokens: i64,
    pub passes: usize,
    pub stop_sequence: Option<String>,
    pub events: Vec<String>,
    pub prompt_len: usize,
}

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
    // the driver's `len(ids) - tail_n` as `ShapePrompt.grammar_at0`, mapped
    // from the recorded pass-0 `_gprompt`); like every later pass it is the
    // sampling dict's `_gprompt` (0 = the key removed, S2263-S2272).
    assert_eq!(
        plan.grammar_at,
        sampled(sampled_s, "_gprompt"),
        "line {line} ({name}) grammar_at vs _gprompt"
    );
}

/// One pass driven: the yielded tokens through `on_token` - a break in the
/// middle of them would be a break Python did not make (its engine stream
/// would have ended there) - and `end_pass`; every event joins `all` and the
/// answer comes back. `end_pass` takes the pass's `exhausted` - `Service.run`'s
/// for-else `drained` (S2094-2095), true when the engine's generator ended by
/// returning - not the engine's own `drained` view, which stays false for a
/// soft-engine pass that winds down on `stop_soon` (its generator returns, so
/// the loop drained). When the session records `ask_before`, `answer_now()` is
/// raised before feeding that pass token, where the engine sets `live.answer_now`.
fn drive_pass(
    shaper: &mut Shaper<'_, ByteTokenizer, OutputParser>,
    pass: &Map<String, Value>,
    line: usize,
    name: &str,
    k: usize,
    ask_before: Option<usize>,
    all: &mut Vec<Event>,
) -> Next {
    let yielded = as_ids(field(pass, "yielded", line, "a pass"), line, "yielded");
    let exhausted = field(pass, "exhausted", line, "a pass").as_bool().expect("exhausted");
    for (i, t) in yielded.iter().enumerate() {
        if ask_before == Some(i) {
            shaper.answer_now();
        }
        let step = shaper
            .on_token(*t)
            .unwrap_or_else(|e| panic!("line {line} ({name}): on_token: {e}"));
        all.extend(step.events);
        if i + 1 < yielded.len() {
            assert_ne!(
                step.action,
                Action::EndPass,
                "line {line} ({name}) pass {k}: no break at token {i}"
            );
        }
    }
    let (evs, next) = shaper
        .end_pass(exhausted, false)
        .unwrap_or_else(|e| panic!("line {line} ({name}) pass {k}: end_pass: {e}"));
    all.extend(evs);
    next
}

/// The events and the done dict against the session record, and the `Shaped`
/// summary against them: the run-8e named-port tests assert on the summary,
/// so the replay pins it here, where every crate that drives a session reads
/// each field.
fn check_finish(session: &Map<String, Value>, line: usize, name: &str, done: &DoneInfo, shaped: &Shaped) {
    let events = field(session, "events", line, "a session").as_array().expect("events");
    assert_eq!(
        shaped.events,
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
    assert_eq!(
        shaped.content,
        recorded_text(events, "content", line),
        "line {line} ({name}): the content summary (the generator's text_of, L468-471)"
    );
    assert_eq!(
        shaped.reasoning,
        recorded_text(events, "reasoning", line),
        "line {line} ({name}): the reasoning summary"
    );
    assert_eq!(
        shaped.tool_calls,
        recorded_calls(events, line),
        "line {line} ({name}): the call summary (the generator's calls_of, L1316-1320)"
    );
    assert_eq!(
        shaped.finish,
        as_str(field(want, "finish", line, "the done"), line, "f"),
        "line {line} ({name}): the finish summary"
    );
    assert_eq!(
        (shaped.completion_tokens, shaped.reasoning_tokens),
        (
            as_i64(field(want, "completion_tokens", line, "the done"), line, "n"),
            as_i64(field(want, "reasoning_tokens", line, "the done"), line, "thinking_n")
        ),
        "line {line} ({name}): the token summary"
    );
    if want.get("stop_sequence").is_some() {
        assert_eq!(
            shaped.stop_sequence,
            opt_str(want.get("stop_sequence").expect("the stop_sequence read above")),
            "line {line} ({name}): the stop summary"
        );
    }
}

/// The recorded text of one event kind, concatenated - the generator's
/// `text_of` (L468-471): envelope events only, the done dict's line included
/// in no text because it carries no event kind.
fn recorded_text(events: &[Value], kind: &str, line: usize) -> String {
    events
        .iter()
        .map(|v| as_obj(v, line, "an event"))
        .filter(|ev| {
            field(ev, "kind", line, "an event") == "event" && ev.get("event").and_then(Value::as_str) == Some(kind)
        })
        .map(|ev| ev.get("text").map_or("", |t| t.as_str().expect("a text")))
        .collect()
}

/// The recorded complete calls as `(name, arguments)` - the generator's
/// `calls_of` (L1316-1320).
fn recorded_calls(events: &[Value], line: usize) -> Vec<(String, Value)> {
    events
        .iter()
        .map(|v| as_obj(v, line, "an event"))
        .filter(|ev| ev.get("event").and_then(Value::as_str) == Some("tool_call"))
        .map(|ev| {
            (
                as_str(field(ev, "name", line, "a call"), line, "the call name").to_string(),
                field(ev, "arguments", line, "a call").clone(),
            )
        })
        .collect()
}

/// The whole corpus through `end_pass`, moved here for run 8e: one session
/// driven `new`/`begin_pass` (and `on_settled_cap` where the pass settled),
/// `on_token` over `yielded`, `end_pass(exhausted)` per pass, `finish`. The
/// planned `prompt_extension`/`cap`/`reply_at`/`grammar_at` equal the corpus's
/// prompt diffs, `cap_asked`, `_reply` and `_gprompt`; every event and done
/// match (that is what the run-8c crate pins for the whole corpus); and the
/// returned `Shaped` - the Shaper's own output - is pinned against the record
/// before it comes back, so the named-port crates assert on it.
pub fn replay(line: usize, session: &Map<String, Value>, tok: ByteTokenizer) -> Shaped {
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
    let prompt_len = i64::try_from(as_ids(field(inputs, "prompt", line, "the inputs"), line, "the prompt").len())
        .expect("a prompt length");
    // The token index the engine sets `live.answer_now` before yielding (`ask_before`), 0-based within a pass;
    // `None` when the engine never asks.
    let ask_before = inputs
        .get("engine")
        .and_then(|e| as_obj(e, line, "the engine").get("ask_before"))
        .map(|v| usize::try_from(as_i64(v, line, "the ask_before")).expect("an ask_before token index"));
    let parser = OutputParser::new(cfg.thinking, tools.as_ref(), true);
    let (mut shaper, opening) = Shaper::new(cfg, qwen_shape_dialect(tok), &tok, marks(), parser);
    let mut all: Vec<Event> = opening;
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
        match drive_pass(&mut shaper, pass, line, name, k, ask_before, &mut all) {
            Next::Continue { extra_ids } => prev_extra = Some(extra_ids),
            Next::Done => {
                assert_eq!(
                    k + 1,
                    passes.len(),
                    "line {line} ({name}): Done at pass {k} of {}",
                    passes.len()
                );
                let (evs, d) = shaper.finish();
                all.extend(evs);
                done = Some(d);
                break;
            }
        }
        prev_prompt = prompt;
    }
    let done = done.expect("the replay reached Done");
    let out = summarize(line, name, &all, &done, passes.len(), prompt_len);
    check_finish(session, line, name, &done, &out);
    assert_eq!(out.passes, passes.len(), "line {line} ({name}): the pass-count summary");
    assert_eq!(
        out.prompt_len,
        as_ids(
            field(as_obj(&passes[0], line, "pass 0"), "prompt", line, "pass 0"),
            line,
            "pass 0's prompt"
        )
        .len(),
        "line {line} ({name}): the first pass got the session's prompt"
    );
    out
}

/// The `Shaped` summary of a finished session: the event texts concatenated
/// into the content and reasoning the client sees, the complete calls, the
/// done dict's fields and the pass count (run 8e; `check_finish` pins it).
fn summarize(line: usize, name: &str, all: &[Event], done: &DoneInfo, passes: usize, prompt_len: i64) -> Shaped {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls: Vec<(String, Value)> = Vec::new();
    for ev in all {
        match ev.kind {
            EventKind::Reasoning => reasoning.push_str(&ev.text),
            EventKind::Content => content.push_str(&ev.text),
            EventKind::ToolCall => {
                let call = ev
                    .call
                    .as_ref()
                    .unwrap_or_else(|| panic!("line {line} ({name}): a tool_call event carries its call"));
                tool_calls.push((call.name.clone(), call.arguments.clone()));
            }
            EventKind::ToolStart | EventKind::ToolArgs => {}
        }
    }
    Shaped {
        content,
        reasoning,
        tool_calls,
        finish: done.finish.clone(),
        completion_tokens: done.completion_tokens,
        reasoning_tokens: done.reasoning_tokens,
        passes,
        stop_sequence: done.stop_sequence.clone(),
        events: all.iter().map(rust_event_text).collect(),
        prompt_len: usize::try_from(prompt_len).expect("a prompt length"),
    }
}

/// Drive one corpus session by its exact recorded name through the Shaper and
/// return its output (run 8e's helper; every named-port test starts here).
/// Names are unique in the corpus; an unknown name is a test bug, not a run.
pub fn shape_session(name: &str) -> Shaped {
    let tok = ByteTokenizer::new();
    for (line, session) in corpus() {
        if as_str(field(&session, "name", line, "a session"), line, "a name") == name {
            return replay(line, &session, tok);
        }
    }
    panic!("no corpus session named {name:?}");
}
