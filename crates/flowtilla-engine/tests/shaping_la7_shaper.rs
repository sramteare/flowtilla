//! Tests for `flowtilla_engine::shaping::shaper` (run 8a: the Shaper core).
//!
//! `first_pass_caps_match_the_corpus` builds a [`ShapeConfig`] from every
//! corpus session of `tests/data/shaping_la7/shaper_corpus.jsonl` (recorded
//! from the real `Service.run`, see that directory's README), calls
//! `Shaper::new` + `begin_pass` and asserts the first pass's cap equals the
//! recorded `cap_asked`. The text-prompt sessions (whose first pass carries a
//! `settled`) cannot ask their own cap - the engine clips it - so the test
//! drives `on_settled_cap(settled[0], settled[1])` instead and asserts the
//! clip outcome. The reader refuses unknown shapes: unknown session, header,
//! input, `svc`, `service`, engine, sampling and pass keys. Sessions the
//! config mapping cannot express yet are skipped with a reason and the skip
//! set is pinned by name and count.
//! `opening_events_match_the_corpus` asserts the forced-without-thinking
//! opening equals the corpus's events before the first engine token.
//! `capped_uses_strict_less_at_begin_pass` pins the S1920 `<` on the exact
//! equality the corpus cannot reach, and `the_seam_maps_both_parsers` runs
//! the `ShapeParser` seam over `OutputParser` and `Qwen4Parser`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::shaping::{
    reasoning_budget, request_budget, Action, AnswerRoom, DialectTexts, PState, RequestBudget, ShapeCaps, ShapeConfig,
    ShapeDialect, ShapeEncode, ShapeParser, ShapePrompt, Shaper, ShaperError,
};
use flowtilla_models::byte_tok::{ByteTokenizer, SPECIALS};
use flowtilla_models::parse::{Event, EventKind, OutputParser};
use flowtilla_models::qwen4_dialect::Qwen4Parser;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

fn corpus_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join("shaping_la7")
        .join("shaper_corpus.jsonl")
}

/// The corpus text as its header map and its session lines.
type Sessions = Vec<(usize, Map<String, Value>)>;

fn corpus() -> (Map<String, Value>, Sessions) {
    let text = fs::read_to_string(corpus_path()).expect("the corpus file must exist");
    let mut lines = text.lines().enumerate();
    let header_line = lines.next().expect("line 1 is the header").1;
    let Value::Object(mut root) = serde_json::from_str(header_line).expect("the header is JSON") else {
        panic!("the header line must be a JSON object");
    };
    let Some(Value::Object(header)) = root.remove("header") else {
        panic!("the header line must hold a \"header\" object");
    };
    for key in header.keys() {
        assert!(
            [
                "basalt_commit",
                "command",
                "format",
                "generated_by",
                "sessions",
                "sources"
            ]
            .contains(&key.as_str()),
            "the header holds the unknown key {key:?}"
        );
    }
    let sessions = lines
        .map(|(idx, line)| {
            let line_no = idx + 1;
            let v: Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("line {line_no}: {e}"));
            (line_no, as_obj(&v, line_no, "a session").clone())
        })
        .collect();
    (header, sessions)
}

fn as_obj<'a>(v: &'a Value, line: usize, what: &str) -> &'a Map<String, Value> {
    let Value::Object(map) = v else {
        panic!("{what} at line {line} must be a JSON object");
    };
    map
}

fn field<'a>(map: &'a Map<String, Value>, key: &str, line: usize, what: &str) -> &'a Value {
    map.get(key)
        .unwrap_or_else(|| panic!("line {line}: the {what} must hold \"{key}\""))
}

fn as_str<'a>(v: &'a Value, line: usize, what: &str) -> &'a str {
    v.as_str()
        .unwrap_or_else(|| panic!("line {line}: the {what} must be a string"))
}

fn as_i64(v: &Value, line: usize, what: &str) -> i64 {
    v.as_i64()
        .unwrap_or_else(|| panic!("line {line}: the {what} must be an integer"))
}

fn as_ids(v: &Value, line: usize, what: &str) -> Vec<u32> {
    let items = v
        .as_array()
        .unwrap_or_else(|| panic!("line {line}: the {what} must be an array of ids"));
    items
        .iter()
        .map(|id| {
            u32::try_from(as_i64(id, line, &format!("{what} id")))
                .unwrap_or_else(|_| panic!("line {line}: a {what} id is out of range"))
        })
        .collect()
}

/// The sessions the config mapping cannot express, with their reasons. The
/// overflow sessions of `test_budget_wrap.py:137` are NOT skipped: the test
/// asserts their settle raises [`ShaperError::Overflow`] (see
/// `overflow_case`). The one skipped session is `test_marker_in_a_quote.py:136`
/// (run under `mock.patch`), and it has TWO passes - so the one-pass replay
/// skips nothing: `one_pass_sessions_replay_through_on_token` pins that.
const SKIPS: [(&str, &str); 1] = [(
    "test_marker_in_a_quote.py:136 test_the_continuations_are_capped",
    "the Python ran under unittest.mock.patch; the patched constant is not a ShapeConfig field",
)];

/// The one-pass sessions the replay feeds through `on_token` (run 8b): the
/// corpus minus its overflow (no pass), multi-pass and zero-pass sessions.
const ONE_PASS_REPLAYED: usize = 26;

fn skip_reason(name: &str, inputs: &Map<String, Value>) -> Option<&'static str> {
    if inputs.contains_key("patch") {
        return match SKIPS.iter().find(|(skip, _)| *skip == name) {
            Some((_, reason)) => Some(reason),
            None => panic!("the session {name:?} runs under a mock.patch the skip list does not name"),
        };
    }
    SKIPS.iter().find(|(skip, _)| *skip == name).map(|(_, reason)| *reason)
}

/// A session's inputs as the config and the parser's tools.
struct Mapping {
    cfg: ShapeConfig,
    tools: Option<Value>,
}

fn reject_unknown(map: &Map<String, Value>, known: &[&str], line: usize, what: &str) {
    for key in map.keys() {
        assert!(
            known.contains(&key.as_str()),
            "line {line}: the {what} holds the unknown key {key:?}"
        );
    }
}

/// The corpus's Qwen dialect: the mock Service's model without one
/// (`serve/models/__init__.py` `dialect_for(None)`), so all 67 sessions run
/// it. `stop_ids` is `dialect.stop_texts` (`serve/models/qwen.py` L12)
/// encoded `parse_special=True` (S156-161).
fn qwen_dialect(tok: ByteTokenizer) -> ShapeDialect {
    let mut stop_ids = ShapeEncode::encode(&tok, "<|im_end|>", true);
    stop_ids.extend(ShapeEncode::encode(&tok, "<|endoftext|>", true));
    ShapeDialect {
        texts: DialectTexts::qwen(),
        stop_ids,
        reasoning_ban: String::new(),
        forced_call_ends_reply: false,
        no_think_lead: String::new(),
    }
}

/// The verified parts of a session: inputs, sampling, `svc` and pass 0
/// (absent for a session whose run raised before the first pass).
type Parts = (
    Map<String, Value>,
    Map<String, Value>,
    Map<String, Value>,
    Option<Map<String, Value>>,
);

/// The shape gate: refuse unknown keys everywhere, return the parts the
/// config mapping reads (inputs, sampling, svc and pass 0).
fn shape_gate(name: &str, line: usize, session: &Map<String, Value>) -> Parts {
    reject_unknown(
        session,
        &["name", "inputs", "passes", "events", "done"],
        line,
        "session",
    );
    assert_eq!(
        as_str(field(session, "name", line, "a session"), line, "a session name"),
        name,
        "line {line}: the name field"
    );
    let inputs = as_obj(field(session, "inputs", line, "a session's inputs"), line, "inputs").clone();
    reject_unknown(
        &inputs,
        &[
            "prompt", "thinking", "max_new", "sampling", "tools", "force", "svc", "service", "engine", "patch",
        ],
        line,
        "inputs",
    );
    let sampling = as_obj(
        field(&inputs, "sampling", line, "the inputs' sampling"),
        line,
        "sampling",
    )
    .clone();
    reject_unknown(
        &sampling,
        &[
            "reasoning_budget_tokens",
            "thinking_budget_tokens",
            "reasoning_budget",
            "thinking",
            "reasoning_max_tokens",
            "stop",
            "_grammar",
        ],
        line,
        "sampling",
    );
    let svc = as_obj(field(&inputs, "svc", line, "the inputs' svc"), line, "svc").clone();
    reject_unknown(
        &svc,
        &[
            "answer_room",
            "reasoning_budget_tokens",
            "thinking_loop_tokens",
            "fit_max_tokens",
        ],
        line,
        "svc",
    );
    if let Some(service) = inputs.get("service") {
        let service = as_obj(service, line, "the inputs' service");
        reject_unknown(service, &["grammar"], line, "service");
    }
    if let Some(engine) = inputs.get("engine") {
        let engine = as_obj(engine, line, "the inputs' engine");
        reject_unknown(
            engine,
            &[
                "adapt",
                "call_adapt",
                "slow",
                "counted",
                "soft",
                "ask_before",
                "max_context",
            ],
            line,
            "engine",
        );
    }
    let passes = field(session, "passes", line, "a session's passes")
        .as_array()
        .unwrap_or_else(|| panic!("line {line}: the passes must be an array"))
        .clone();
    let p0 = passes.first().map(|p| as_obj(p, line, "pass 0").clone());
    if let Some(p0) = &p0 {
        reject_unknown(
            p0,
            &[
                "cap_asked",
                "prompt",
                "sampling",
                "yielded",
                "drained",
                "exhausted",
                "settled",
                "soft_seen_after",
                "heartbeats",
                "held",
            ],
            line,
            "pass 0",
        );
    }
    (inputs, sampling, svc, p0)
}

/// The session's inputs as the mapping; the session must have a pass.
fn mapping(name: &str, line: usize, session: &Map<String, Value>) -> Mapping {
    let (inputs, sampling, svc, p0) = shape_gate(name, line, session);
    let p0 = p0.expect("a session with no pass has no first pass");
    build_config(name, line, &inputs, &sampling, &svc, Some(&p0))
}

/// The mapping from the shape-gated parts.
fn build_config(
    name: &str,
    line: usize,
    inputs: &Map<String, Value>,
    sampling: &Map<String, Value>,
    svc: &Map<String, Value>,
    p0: Option<&Map<String, Value>>,
) -> Mapping {
    let thinking = field(inputs, "thinking", line, "the inputs' thinking")
        .as_bool()
        .unwrap_or_else(|| panic!("line {line}: thinking must be a bool"));
    let max_new = as_i64(field(inputs, "max_new", line, "the inputs' max_new"), line, "max_new");
    let answer_room = match svc.get("answer_room").unwrap_or(&Value::String("auto".into())) {
        Value::String(s) if s == "auto" => AnswerRoom::Auto,
        v @ (Value::Null
        | Value::Bool(_)
        | Value::Number(_)
        | Value::String(_)
        | Value::Array(_)
        | Value::Object(_)) => AnswerRoom::Fixed(as_i64(v, line, "the answer_room")),
    };
    let req_budget =
        request_budget(sampling).unwrap_or_else(|e| panic!("line {line} ({name}): the request budget: {e}"));
    let svc_default = svc
        .get("reasoning_budget_tokens")
        .map(|v| as_i64(v, line, "the svc reasoning_budget_tokens"));
    let budget = if thinking {
        reasoning_budget(sampling, svc_default).unwrap_or_else(|e| panic!("line {line} ({name}): {e}"))
    } else {
        None
    };
    let stops = sampling
        .get("stop")
        .map(|v| {
            v.as_array()
                .unwrap_or_else(|| panic!("line {line}: the stop must be an array"))
                .iter()
                .map(|s| as_str(s, line, "a stop string").to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let force = inputs
        .get("force")
        .filter(|v| !v.is_null())
        .map(|v| as_str(v, line, "the force").to_string());
    // The corpus records the engine's softness on every session (`engine.soft`): a soft engine's generate takes a
    // `stop_soon` flag, a hard one (the plain `Mock`/`Replies`, the `Hard` pair) does not. Absent -> hard.
    let soft_stops = inputs
        .get("engine")
        .and_then(|e| as_obj(e, line, "the inputs' engine").get("soft"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    // The engine's context, recorded on every session (run 8f): the settle's overflow gate (S1950-1951)
    // and room clip (S1962-1965) read it as `ShapePrompt.max_context`; an absent key keeps it 0.
    let max_context = inputs
        .get("engine")
        .and_then(|e| as_obj(e, line, "the inputs' engine").get("max_context"))
        .map_or(0, |v| as_i64(v, line, "the engine's max_context"));
    // a PromptText whose engine clips the cap: the corpus records it only by
    // the settle it hands the run loop.
    let clip_text_prompt = p0.is_some_and(|p| p.get("settled").is_some_and(|v| !v.is_null()));
    let has_grammar = inputs.get("service").is_some_and(|s| {
        as_obj(s, line, "the service")
            .get("grammar")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    });
    let prompt_len = as_ids(field(inputs, "prompt", line, "the inputs' prompt"), line, "the prompt").len();
    Mapping {
        cfg: ShapeConfig {
            thinking,
            max_new,
            answer_room,
            req_budget,
            budget,
            thinking_loop_tokens: svc
                .get("thinking_loop_tokens")
                .map_or(256, |v| as_i64(v, line, "the thinking_loop_tokens")),
            stops,
            force,
            caps: ShapeCaps {
                soft_stops,
                ban_allowed: true,
                has_grammar,
            },
            prompt: ShapePrompt {
                prompt_len: i64::try_from(prompt_len).unwrap(),
                max_context, // the engine's recorded context: S1950-1951 and S1962-1965 read it
                clip_text_prompt,
                grammar_at0: 0, // 8a drives no pass end: no offset to seed (S1868-1880)
            },
        },
        tools: inputs.get("tools").filter(|v| !v.is_null()).cloned(),
    }
}

/// The reply parser's marks: `Service.marks` for the mock tokenizer, the
/// specials read as their own text.
fn marks() -> HashMap<u32, String> {
    SPECIALS
        .iter()
        .enumerate()
        .map(|(n, s)| (256 + u32::try_from(n).unwrap(), (*s).to_string()))
        .collect()
}

fn start<'a>(
    cfg: ShapeConfig,
    tok: &'a ByteTokenizer,
    tools: Option<&Value>,
) -> (Shaper<'a, ByteTokenizer, OutputParser>, Vec<Event>) {
    // S1719/S1741: `Service.run` builds the parser with stream_tools=True
    // (its default), so a written call streams `tool_start`/`tool_args`.
    let thinking = cfg.thinking;
    let parser = OutputParser::new(thinking, tools, true);
    Shaper::new(cfg, qwen_dialect(*tok), tok, marks(), parser)
}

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
    let (mut shaper, _) = Shaper::new(m.cfg, qwen_dialect(tok), &tok, marks(), parser);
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

/// The opening events of the forced-without-thinking sessions equal the
/// corpus's extras-tagged events that precede its first `{"pass": 0, "k"}`
/// event: the generator tags everything the server writes before the first
/// engine token `extras`, and the opening is written before the engine
/// starts. A short force (`<tool_call>\n`) tags nothing and emits nothing;
/// a force that completes a call header streams `tool_start`/`tool_args`.
/// With no `{"pass": 0, "k"}` event there is no boundary to tell the opening
/// extras from a close extras, so the opening is only pinned empty there.
#[test]
fn opening_events_match_the_corpus() {
    let (_header, sessions) = corpus();
    let tok = ByteTokenizer::new();
    let mut forced = 0;
    for (line, session) in &sessions {
        let name = as_str(field(session, "name", *line, "a session"), *line, "a session name");
        let inputs = as_obj(field(session, "inputs", *line, "the inputs"), *line, "inputs");
        if skip_reason(name, inputs).is_some() {
            continue;
        }
        for ev in field(session, "events", *line, "a session's events")
            .as_array()
            .expect("the events array")
        {
            let ev = as_obj(ev, *line, "an event");
            let tag = as_obj(field(ev, "tag", *line, "an event tag"), *line, "an event tag");
            let kind = field(ev, "kind", *line, "an event kind");
            if kind == "event" {
                let is_engine = tag.contains_key("k") || tag.contains_key("extras") || tag.contains_key("finish");
                let pre_token = tag.get("k").and_then(Value::as_i64).is_some_and(|k| k < 0);
                assert!(is_engine, "line {line} ({name}): an event with no engine tag: {tag:?}");
                assert!(
                    !pre_token,
                    "line {line} ({name}): an event before the first engine token: the opening must carry it: {ev:?}"
                );
            }
        }
        if inputs.get("force").is_some_and(|v| !v.is_null()) && !inputs["thinking"].as_bool().expect("thinking") {
            forced += 1;
            let Mapping { cfg, tools } = mapping(name, *line, session);
            let (_shaper, opening) = start(cfg, &tok, tools.as_ref());
            let mut want: Vec<String> = Vec::new();
            let mut saw_token_tagged = false;
            for ev in field(session, "events", *line, "a session's events")
                .as_array()
                .expect("the events array")
            {
                let ev = as_obj(ev, *line, "an event");
                if field(ev, "kind", *line, "an event kind") != "event" {
                    continue;
                }
                let tag = as_obj(field(ev, "tag", *line, "an event tag"), *line, "an event tag");
                if tag.contains_key("k") {
                    saw_token_tagged = true;
                    break;
                }
                if tag.contains_key("extras") {
                    want.push(corpus_event_text(ev, *line));
                }
            }
            if !saw_token_tagged {
                want.clear();
            }
            assert_eq!(
                opening.iter().map(rust_event_text).collect::<Vec<_>>(),
                want,
                "line {line} ({name}): the forced opening must emit the corpus's pre-token events"
            );
        }
    }
    assert_eq!(forced, 4, "the corpus has four forced-without-thinking sessions");
}

/// S1920 tests `budget - thought < cap` with `<`: when the budget sits exactly
/// on the cap the pass is NOT capped, so the cap stays `max_new - n` and not
/// `max(1, budget - thought)`. The answer room of 0 with a budget equal to the
/// cap is the equality; the corpus never reaches it.
#[test]
fn capped_uses_strict_less_at_begin_pass() {
    let tok = ByteTokenizer::new();
    let cfg = ShapeConfig {
        thinking: true,
        max_new: 100,
        answer_room: AnswerRoom::Fixed(0), // no reserve: the budget survives `answer_budget`
        req_budget: RequestBudget {
            value: None,
            explicit: false,
        },
        budget: Some(100),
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
            grammar_at0: 0,
        },
    };
    let (mut shaper, opening) = Shaper::new(
        cfg,
        qwen_dialect(tok),
        &tok,
        marks(),
        OutputParser::new(true, None, false),
    );
    assert_eq!(opening, Vec::new());
    let plan = shaper.begin_pass();
    assert_eq!(plan.cap, 100, "budget == cap does not cap the pass (S1920 `<`)");
    assert!(
        !shaper.reply.budget.capped,
        "the capped flag stays false at the equality"
    );
}

/// Python's `bool(budget)` (S1920, S1971): a budget of 0 is falsy - no cap;
/// a negative budget is truthy and caps the pass (`-3 - thought < cap` is
/// True). A stored budget can hold either (`answer_budget` passes a request
/// budget of 0 through unchanged, S417/S422), so the port must not read
/// `Option` as truthiness. The corpus budgets are all positive, so the port
/// needs the zero and the sign here.
#[test]
fn budget_truthiness_follows_python_at_begin_pass() {
    let tok = ByteTokenizer::new();
    let cfg_with = |budget: Option<i64>| ShapeConfig {
        thinking: true,
        max_new: 100,
        answer_room: AnswerRoom::Fixed(0), // no reserve: the budget survives `answer_budget`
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
            max_context: 0,
            clip_text_prompt: false,
            grammar_at0: 0,
        },
    };
    let (mut shaper, _) = Shaper::new(
        cfg_with(Some(0)),
        qwen_dialect(tok),
        &tok,
        marks(),
        OutputParser::new(true, None, false),
    );
    let plan = shaper.begin_pass();
    assert_eq!(
        plan.cap, 100,
        "budget Some(0) is falsy to Python: the pass is NOT capped (S1920 bool(budget))"
    );
    assert!(!shaper.reply.budget.capped, "the falsy budget leaves capped false");
    let (mut shaper, _) = Shaper::new(
        cfg_with(Some(-3)),
        qwen_dialect(tok),
        &tok,
        marks(),
        OutputParser::new(true, None, false),
    );
    let plan = shaper.begin_pass();
    assert!(
        shaper.reply.budget.capped,
        "budget Some(-3) is truthy to Python: -3 - 0 < 100 caps the pass"
    );
    assert_eq!(plan.cap, 1, "the capped pass takes max(1, budget - thought)");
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

// ---------------------------------------------------------------- run 8b ----

/// The corpus's pass-0 events as comparable strings: the kind the Event
/// carries, its text debug-quoted, and for a call its name and arguments.
fn corpus_event_text(ev: &Map<String, Value>, line: usize) -> String {
    let kind = as_str(field(ev, "event", line, "an Event's kind"), line, "the Event kind");
    let text = as_str(field(ev, "text", line, "an event's text"), line, "the text");
    match kind {
        "content" | "reasoning" => format!("{kind} {text:?}"),
        "tool_args" => {
            let name = as_str(field(ev, "name", line, "a call's name"), line, "the call name");
            format!("{kind} {name} {text:?}")
        }
        "tool_call" | "tool_start" => {
            let name = as_str(field(ev, "name", line, "a call's name"), line, "the call name");
            let args = field(ev, "arguments", line, "a call's arguments").to_string();
            format!("{kind} {name} {args}")
        }
        other => panic!("line {line}: unknown Event kind {other:?}"),
    }
}

/// A Rust event as the same string.
fn rust_event_text(ev: &Event) -> String {
    let kind = match ev.kind {
        EventKind::Reasoning => "reasoning",
        EventKind::Content => "content",
        EventKind::ToolCall => "tool_call",
        EventKind::ToolStart => "tool_start",
        EventKind::ToolArgs => "tool_args",
    };
    if ev.kind == EventKind::ToolArgs {
        let name = ev.call.as_ref().map_or("", |c| c.name.as_str());
        return format!("{kind} {name} {:?}", ev.text);
    }
    match &ev.call {
        None => format!("{kind} {:?}", ev.text),
        Some(c) => format!("{kind} {} {}", c.name, c.arguments),
    }
}

/// The corpus events a one-pass `on_token` replay owes: the opening events
/// (the corpus tags them `extras`; they precede every `{"pass": 0}` event),
/// then the events tagged `{"pass": 0}`, in order. Extras events AFTER the
/// first pass-0 event are the close of run 8c and not compared; with NO
/// pass-0 event there is no boundary to tell opening extras from a close
/// extras, so the replay compares none (a held forced opening emits nothing
/// anyway).
fn corpus_opening_and_pass0(events: &[Value], line: usize) -> Vec<String> {
    let has_pass0 = events.iter().any(|v| {
        let ev = as_obj(v, line, "an event");
        field(ev, "kind", line, "an event's kind") == "event"
            && as_obj(field(ev, "tag", line, "an event's tag"), line, "an event tag")
                .get("pass")
                .and_then(Value::as_i64)
                == Some(0)
    });
    let mut out = Vec::new();
    let mut saw_pass0 = false;
    for v in events {
        let ev = as_obj(v, line, "an event");
        if field(ev, "kind", line, "an event's kind") != "event" {
            continue;
        }
        let tag = as_obj(field(ev, "tag", line, "an event's tag"), line, "an event tag");
        if tag.get("pass").and_then(Value::as_i64) == Some(0) {
            saw_pass0 = true;
        } else if !(has_pass0 && tag.contains_key("extras") && !saw_pass0) {
            continue;
        }
        out.push(corpus_event_text(ev, line));
    }
    out
}

/// `on_token` replays every one-pass session: after `new`/`begin_pass` (and
/// `on_settled_cap` where the pass settled), the pass's yielded tokens go
/// through `on_token`, and the opening events plus every Step's events, in
/// order, equal the corpus's opening (extras-tagged, pre-token) and pass-0
/// events. Forced openings stream their `tool_start`/`tool_args` straight
/// out of `new`.
/// When the pass did not drain
/// the Python broke somewhere: `EndPass` comes exactly at the last yielded
/// token, and never on a drained one. A `SoftStop` answers at most once per
/// pass (a session may answer none: the corpus's one-pass sessions never
/// reach the soft branch). The skip list cannot name a one-pass session
/// (the one patched session has nine passes), and the replayed count is
/// pinned.
#[test]
fn one_pass_sessions_replay_through_on_token() {
    let (_header, sessions) = corpus();
    let tok = ByteTokenizer::new();
    let mut skipped = 0;
    let mut replayed = 0;
    for (line, session) in &sessions {
        let name = as_str(field(session, "name", *line, "a session"), *line, "a session name");
        let inputs = as_obj(field(session, "inputs", *line, "the inputs"), *line, "inputs");
        let passes = field(session, "passes", *line, "a session's passes")
            .as_array()
            .expect("the passes array");
        if passes.len() != 1 {
            continue;
        }
        if skip_reason(name, inputs).is_some() {
            skipped += 1;
            continue;
        }
        let p0 = as_obj(&passes[0], *line, "pass 0");
        let Mapping { cfg, tools } = mapping(name, *line, session);
        let (mut shaper, opening) = start(cfg, &tok, tools.as_ref());
        let _plan = shaper.begin_pass();
        if let Some(v) = p0.get("settled").filter(|v| !v.is_null()) {
            let pair = v.as_array().expect("settled is a pair");
            let counted = as_i64(&pair[0], *line, "the settled count");
            let engine_cap = as_i64(&pair[1], *line, "the settled max_new");
            shaper
                .on_settled_cap(counted, engine_cap)
                .unwrap_or_else(|e| panic!("line {line} ({name}): the settle: {e}"));
        }
        let yielded = as_ids(
            field(p0, "yielded", *line, "a pass's yielded"),
            *line,
            "the yielded ids",
        );
        let mut got: Vec<String> = opening.iter().map(rust_event_text).collect();
        let mut end_at: Option<usize> = None;
        let mut soft = 0;
        for (k, t) in yielded.iter().enumerate() {
            let step = shaper
                .on_token(*t)
                .unwrap_or_else(|e| panic!("line {line} ({name}): on_token token {k}: {e}"));
            got.extend(step.events.iter().map(rust_event_text));
            match step.action {
                Action::Continue => {}
                Action::SoftStop => soft += 1,
                Action::EndPass => {
                    assert!(end_at.is_none(), "line {line} ({name}): a second EndPass at token {k}");
                    end_at = Some(k);
                }
            }
        }
        assert!(soft <= 1, "line {line} ({name}): SoftStop is returned once per pass");
        let drained = field(p0, "drained", *line, "a pass's drained")
            .as_bool()
            .expect("drained is a bool");
        if drained {
            assert_eq!(end_at, None, "line {line} ({name}): a drained pass never breaks");
        } else {
            assert_eq!(
                end_at,
                Some(yielded.len() - 1),
                "line {line} ({name}): EndPass at exactly the last yielded token"
            );
        }
        assert_eq!(
            got,
            corpus_opening_and_pass0(
                field(session, "events", *line, "a session's events")
                    .as_array()
                    .expect("the events array"),
                *line,
            ),
            "line {line} ({name}): the opening plus the returned events equal the corpus's opening and pass-0 events"
        );
        replayed += 1;
    }
    assert_eq!(
        skipped, 0,
        "no one-pass session is skipped: the pinned skip has nine passes"
    );
    assert_eq!(replayed, ONE_PASS_REPLAYED, "the replayed one-pass sessions, pinned");
}

/// A unit [`ShapeConfig`]: the trap units spell their own interesting
/// fields, everything else at a plain reply's values.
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
            grammar_at0: 0,
        },
    }
}

/// The Traps' `n` rule: `n += 1` runs BEFORE the stop-id test, so the end
/// token in the reasoning at a clean point takes itself back (S1984) - and
/// a plain stop in the answer keeps itself (S2002). `n` is the done's
/// `completion_tokens` (S2381).
#[test]
fn the_end_token_in_the_reasoning_is_not_counted_a_plain_stop_keeps_it() {
    let tok = ByteTokenizer::new();
    let end_ids = ShapeEncode::encode(&tok, "<|im_end|>", true);
    assert_eq!(end_ids.len(), 1, "the end token is one id");
    let (mut shaper, opening) = Shaper::new(
        unit_cfg(true),
        qwen_dialect(tok),
        &tok,
        marks(),
        OutputParser::new(true, None, false),
    );
    assert_eq!(opening.len(), 0, "no force: the opening is empty");
    let _plan = shaper.begin_pass();
    let step = shaper.on_token(end_ids[0]).expect("the end token feeds");
    assert_eq!(
        step.action,
        Action::EndPass,
        "the end token in the thinking breaks (S1986)"
    );
    assert!(step.events.is_empty(), "the stop-id branch yields no events");
    let (_evs, done) = shaper.finish();
    assert_eq!(
        done.completion_tokens, 0,
        "n back down: the end token is not part of the reply"
    );
    let (mut shaper, _) = Shaper::new(
        unit_cfg(false),
        qwen_dialect(tok),
        &tok,
        marks(),
        OutputParser::new(false, None, false),
    );
    let _plan = shaper.begin_pass();
    let step = shaper.on_token(end_ids[0]).expect("the end token feeds");
    assert_eq!(step.action, Action::EndPass, "a plain stop breaks too (S2003)");
    let (_evs, done) = shaper.finish();
    assert_eq!(done.completion_tokens, 1, "the plain stop KEEPS n (S2001-2002)");
    assert_eq!(done.finish, "stop", "the plain stop is finish \"stop\"");
}

/// The Traps' before-vs-after rule: `thinking_n` counts with the parser
/// state BEFORE the feed (S2011) - the token whose feed CLOSES the thinking
/// (reasoning before, content after) is still a thinking token. The nine
/// tokens `a</think>` end on the '>' whose feed leaves the reasoning: the
/// done's `reasoning_tokens` (S2382) counts all nine. Counting with the
/// state AFTER the feed counts eight.
#[test]
fn thinking_n_counts_the_state_before_the_feed() {
    let tok = ByteTokenizer::new();
    let (mut shaper, _) = Shaper::new(
        unit_cfg(true),
        qwen_dialect(tok),
        &tok,
        marks(),
        OutputParser::new(true, None, true),
    );
    let _plan = shaper.begin_pass();
    for c in b"a</think>" {
        let step = shaper.on_token(u32::from(*c)).expect("a thinking token");
        assert_eq!(step.action, Action::Continue);
    }
    let (_evs, done) = shaper.finish();
    assert_eq!(
        done.reasoning_tokens, 9,
        "the '>' closed the thinking and counted anyway (S2011)"
    );
}

/// The Traps' loop guard: `run_n` runs on the state BEFORE the feed
/// (S2006-2011), and the break needs the reasoning still open after it
/// (S2040-2043). Two identical reasoning tokens end the thinking with
/// `thinking_loop_tokens` 2; a third one in a new pass is the same id but
/// `run_n` is the guard's only memory of it, and a guard that counted the
/// state AFTER the feed would not see the first token of a pass at all
/// (the parser opens in the reasoning, so it does see it: what the before-
/// feed rule pins is that a transition token's reasoning status is its
/// BEFORE one, the very rule `thinking_n` shares).
#[test]
fn the_loop_guard_breaks_on_the_run_of_identical_thinking_tokens() {
    let tok = ByteTokenizer::new();
    let cfg = ShapeConfig {
        thinking_loop_tokens: 2,
        ..unit_cfg(true)
    };
    let (mut shaper, _) = Shaper::new(
        cfg,
        qwen_dialect(tok),
        &tok,
        marks(),
        OutputParser::new(true, None, false),
    );
    let _plan = shaper.begin_pass();
    let step = shaper.on_token(u32::from(b'a')).expect("the first run token");
    assert_eq!(step.action, Action::Continue, "run_n 1 < 2");
    let step = shaper.on_token(u32::from(b'a')).expect("the second run token");
    assert_eq!(
        step.action,
        Action::EndPass,
        "run_n 2 >= 2 at a clean point breaks (S2043)"
    );
    let (_evs, done) = shaper.finish();
    assert_eq!(done.reasoning_tokens, 2, "both run tokens counted as thinking (S2011)");
}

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
    let texts = DialectTexts::qwen();
    let wrap = format!("{}{}", texts.reasoning_wrap_up, texts.answer_lead);
    let cost = i64::try_from(ShapeEncode::encode(&tok, &wrap, true).len()).unwrap();
    let budget = 1024 - 512 - cost;
    assert!(budget > 40, "the auto room leaves a real budget ({budget})");
    let (mut shaper, _) = Shaper::new(
        cfg,
        qwen_dialect(tok),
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
        qwen_dialect(tok),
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
