//! The `shaper_corpus.jsonl` reader for the run-8a shaper crates: the corpus
//! with its header, the shape gate that refuses unknown keys, the
//! `ShapeConfig` mapping and the skip list. Split out of
//! `shaping_la7_shaper.rs` in run 8g; the crates that use it load it with
//! `#[path]` (as `rv_c2b.rs:30` does), where every item is used.

use flowtilla_engine::shaping::{reasoning_budget, request_budget, AnswerRoom, ShapeCaps, ShapeConfig, ShapePrompt};
use serde_json::{Map, Value};
use std::fs;
use std::path::PathBuf;

pub fn corpus_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join("shaping_la7")
        .join("shaper_corpus.jsonl")
}

/// The corpus text as its header map and its session lines.
pub type Sessions = Vec<(usize, Map<String, Value>)>;

pub fn corpus() -> (Map<String, Value>, Sessions) {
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

pub fn as_obj<'a>(v: &'a Value, line: usize, what: &str) -> &'a Map<String, Value> {
    let Value::Object(map) = v else {
        panic!("{what} at line {line} must be a JSON object");
    };
    map
}

pub fn field<'a>(map: &'a Map<String, Value>, key: &str, line: usize, what: &str) -> &'a Value {
    map.get(key)
        .unwrap_or_else(|| panic!("line {line}: the {what} must hold \"{key}\""))
}

pub fn as_str<'a>(v: &'a Value, line: usize, what: &str) -> &'a str {
    v.as_str()
        .unwrap_or_else(|| panic!("line {line}: the {what} must be a string"))
}

pub fn as_i64(v: &Value, line: usize, what: &str) -> i64 {
    v.as_i64()
        .unwrap_or_else(|| panic!("line {line}: the {what} must be an integer"))
}

pub fn as_ids(v: &Value, line: usize, what: &str) -> Vec<u32> {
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
pub const SKIPS: [(&str, &str); 1] = [(
    "test_marker_in_a_quote.py:136 test_the_continuations_are_capped",
    "the Python ran under unittest.mock.patch; the patched constant is not a ShapeConfig field",
)];

pub fn skip_reason(name: &str, inputs: &Map<String, Value>) -> Option<&'static str> {
    if inputs.contains_key("patch") {
        return match SKIPS.iter().find(|(skip, _)| *skip == name) {
            Some((_, reason)) => Some(reason),
            None => panic!("the session {name:?} runs under a mock.patch the skip list does not name"),
        };
    }
    SKIPS.iter().find(|(skip, _)| *skip == name).map(|(_, reason)| *reason)
}

/// A session's inputs as the config and the parser's tools.
pub struct Mapping {
    pub cfg: ShapeConfig,
    pub tools: Option<Value>,
}

fn reject_unknown(map: &Map<String, Value>, known: &[&str], line: usize, what: &str) {
    for key in map.keys() {
        assert!(
            known.contains(&key.as_str()),
            "line {line}: the {what} holds the unknown key {key:?}"
        );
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
pub fn shape_gate(name: &str, line: usize, session: &Map<String, Value>) -> Parts {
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
pub fn mapping(name: &str, line: usize, session: &Map<String, Value>) -> Mapping {
    let (inputs, sampling, svc, p0) = shape_gate(name, line, session);
    let p0 = p0.expect("a session with no pass has no first pass");
    build_config(name, line, &inputs, &sampling, &svc, Some(&p0))
}

/// The mapping from the shape-gated parts.
pub fn build_config(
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
