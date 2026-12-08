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
    reasoning_budget, request_budget, AnswerRoom, DialectTexts, PState, RequestBudget, ShapeCaps, ShapeConfig,
    ShapeDialect, ShapeEncode, ShapeParser, ShapePrompt, Shaper, ShaperError,
};
use flowtilla_models::byte_tok::{ByteTokenizer, SPECIALS};
use flowtilla_models::parse::OutputParser;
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
/// `overflow_case`).
const SKIPS: [(&str, &str); 1] = [(
    "test_marker_in_a_quote.py:136 test_the_continuations_are_capped",
    "the Python ran under unittest.mock.patch; the patched constant is not a ShapeConfig field",
)];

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
        reject_unknown(engine, &["adapt", "call_adapt", "slow", "counted"], line, "engine");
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
    // The corpus cannot name the engine's `stop_soon` signature for the
    // non-adaptive fakes (the Soft/Hard pair differ only by signature): only
    // the prompt-adaptive ones record it, through their `engine` input. The
    // 8a assertions never read `PassPlan.soft_stop_capable`, so every
    // `service`-only grammar fake (Mock soft, Replies hard) maps soft here.
    let soft_stops = inputs.contains_key("engine") || inputs.contains_key("service");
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
                max_context: 0, // the corpus does not record the engine's context
                clip_text_prompt,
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
) -> (Shaper<'a, ByteTokenizer, OutputParser>, bool) {
    let thinking = cfg.thinking;
    let parser = OutputParser::new(thinking, tools, false);
    let (shaper, opening) = Shaper::new(cfg, qwen_dialect(*tok), tok, marks(), parser);
    (shaper, !opening.is_empty())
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
        let settled = field(session, "passes", *line, "the passes")
            .as_array()
            .expect("the passes array")
            .first()
            .and_then(|p| as_obj(p, *line, "pass 0").get("settled"))
            .filter(|v| !v.is_null())
            .cloned();
        let asked = field(
            as_obj(
                field(session, "passes", *line, "the passes")
                    .as_array()
                    .expect("the passes array")
                    .first()
                    .expect("a skipped session has no pass"),
                *line,
                "pass 0",
            ),
            "cap_asked",
            *line,
            "pass 0",
        );
        let asked = as_i64(asked, *line, "the cap_asked");
        let (mut shaper, _opening_nonempty) = start(cfg.clone(), &tok, tools.as_ref());
        let plan = shaper.begin_pass();
        match settled {
            Some(v) => {
                settled_seen += 1;
                // The text-prompt engine learns its own cap: the Shaper asks
                // for the full one; the settle must take the clipped one.
                let pair = v.as_array().expect("settled is a pair");
                let (counted, max_new_engine) = (
                    as_i64(&pair[0], *line, "the settled count"),
                    as_i64(&pair[1], *line, "the settled max_new"),
                );
                let clip_fires = max_new_engine != 0 && max_new_engine < plan.cap;
                let want = if clip_fires { max_new_engine } else { plan.cap };
                let got = shaper
                    .on_settled_cap(counted, max_new_engine)
                    .unwrap_or_else(|e| panic!("line {line} ({name}): the settle: {e}"));
                assert_eq!(got, want, "line {line} ({name}): the settled cap");
                let want_new = if clip_fires { max_new_engine } else { cfg.max_new };
                assert_eq!(
                    shaper.max_new(),
                    want_new,
                    "line {line} ({name}): the cap after the settle"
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
/// corpus's events before the first engine token. In this corpus that set is
/// empty: the forced opening is buffered by the parser, and the only
/// pre-token items are the counted engine's pings (S1995, the driver's). An
/// event of kind "event" before the first engine token would be an opening
/// event the corpus has to carry - and the corpus has none, so any such tag
/// fails as an unknown shape.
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
            let (_shaper, opening_nonempty) = start(cfg, &tok, tools.as_ref());
            assert!(
                !opening_nonempty,
                "line {line} ({name}): the forced opening must emit no events: the corpus has none before the first engine token"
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
