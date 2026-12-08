//! The `shaper_corpus.jsonl` reader, the `ShapeConfig` mapping and the event
//! texts for the run-8c replay crate (`shaping_la7_end.rs`); mirrors the 8a
//! reader in `shaping_la7_shaper.rs` - integration tests are separate crates.
//! The replay uses every item, so nothing here reads as dead code. The Qwen
//! dialect and the marks are the sibling `dialect.rs`.

use flowtilla_engine::shaping::{reasoning_budget, request_budget, AnswerRoom, ShapeCaps, ShapeConfig, ShapePrompt};
use flowtilla_models::parse::{Event, EventKind};
use serde_json::{Map, Value};
use std::fs;
use std::path::PathBuf;

pub fn corpus() -> Vec<(usize, Map<String, Value>)> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join("shaping_la7")
        .join("shaper_corpus.jsonl");
    let text = fs::read_to_string(path).expect("the corpus file must exist");
    text.lines()
        .enumerate()
        .skip(1)
        .map(|(idx, line)| {
            let line_no = idx + 1;
            let v: Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("line {line_no}: {e}"));
            let Value::Object(map) = v else {
                panic!("line {line_no}: a session must be a JSON object");
            };
            (line_no, map)
        })
        .collect()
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
    v.as_array()
        .unwrap_or_else(|| panic!("line {line}: the {what} must be an array of ids"))
        .iter()
        .map(|id| u32::try_from(as_i64(id, line, &format!("{what} id"))).unwrap_or_else(|_| panic!("an id in range")))
        .collect()
}

pub fn opt_str(v: &Value) -> Option<String> {
    if v.is_null() {
        None
    } else {
        Some(v.as_str().expect("a string").to_string())
    }
}

pub struct Mapping {
    pub cfg: ShapeConfig,
    pub tools: Option<Value>,
}

pub fn mapping(line: usize, session: &Map<String, Value>) -> Mapping {
    let inputs = as_obj(field(session, "inputs", line, "a session"), line, "inputs");
    let thinking = field(inputs, "thinking", line, "the inputs")
        .as_bool()
        .expect("thinking");
    let sampling = as_obj(field(inputs, "sampling", line, "the inputs"), line, "sampling");
    let svc = as_obj(field(inputs, "svc", line, "the inputs"), line, "svc");
    let passes = field(session, "passes", line, "the passes").as_array().expect("passes");
    let p0 = as_obj(&passes[0], line, "pass 0");
    let answer_room = match svc.get("answer_room").unwrap_or(&Value::String("auto".into())) {
        Value::String(s) if s == "auto" => AnswerRoom::Auto,
        v @ (Value::Null
        | Value::Bool(_)
        | Value::Number(_)
        | Value::String(_)
        | Value::Array(_)
        | Value::Object(_)) => AnswerRoom::Fixed(as_i64(v, line, "the answer_room")),
    };
    let req_budget = request_budget(sampling).unwrap_or_else(|e| panic!("line {line}: the request budget: {e}"));
    let svc_default = svc
        .get("reasoning_budget_tokens")
        .map(|v| as_i64(v, line, "the svc budget"));
    let budget = if thinking {
        reasoning_budget(sampling, svc_default).unwrap_or_else(|e| panic!("line {line}: {e}"))
    } else {
        None
    };
    let stops = sampling
        .get("stop")
        .map(|v| {
            v.as_array()
                .expect("the stop array")
                .iter()
                .map(|s| as_str(s, line, "a stop string").to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let force = inputs.get("force").and_then(|v| v.as_str()).map(str::to_string);
    // The corpus records the `stop_soon` signature only for the prompt-adaptive
    // classes: the slow thinker has it (`_gen`'s `stop_soon` in the generator),
    // `ThinkingEngine`/`CallingEngine` and the grammar fakes do not. The fixed
    // scripts are the followups-la7.md:2 gap: the soft sessions are in the
    // replay crate's SKIPS, so mapping every unmapped engine as hard drives
    // exactly what the recorded passes show (a soft-dependent replay cannot
    // tell hard from soft without the field).
    let soft_stops = inputs
        .get("engine")
        .is_some_and(|e| as_obj(e, line, "the engine").contains_key("slow"));
    let clip_text_prompt = p0.get("settled").is_some_and(|v| !v.is_null());
    // Python's `has_grammar`: the request carries a grammar, recorded as the
    // `_grammar` of its sampling dict.
    let has_grammar = inputs
        .get("sampling")
        .is_some_and(|s| as_obj(s, line, "the sampling").contains_key("_grammar"));
    let prompt_len = i64::try_from(as_ids(field(inputs, "prompt", line, "the inputs"), line, "the prompt").len())
        .expect("a prompt length");
    // Python's initial `gprompt0` (S1869-1880) is prompt assembly: the driver's
    // `len(ids) - tail_n`, recorded as pass 0's `_gprompt` sampling key; an
    // absent key is Python's None (0, S1877-1880).
    let grammar_at0 = p0
        .get("sampling")
        .map_or(0, |s| sampled(as_obj(s, line, "the pass sampling"), "_gprompt"));
    Mapping {
        cfg: ShapeConfig {
            thinking,
            max_new: as_i64(field(inputs, "max_new", line, "the inputs"), line, "max_new"),
            answer_room,
            req_budget,
            budget,
            thinking_loop_tokens: svc
                .get("thinking_loop_tokens")
                .map_or(256, |v| as_i64(v, line, "the loop tokens")),
            stops,
            force,
            caps: ShapeCaps {
                soft_stops,
                ban_allowed: true,
                has_grammar,
            },
            prompt: ShapePrompt {
                prompt_len,
                max_context: 0,
                clip_text_prompt,
                grammar_at0,
            },
        },
        tools: inputs.get("tools").filter(|v| !v.is_null()).cloned(),
    }
}

pub fn corpus_event_text(ev: &Map<String, Value>, line: usize) -> String {
    let kind = as_str(field(ev, "event", line, "an Event's kind"), line, "the Event kind");
    let text = as_str(field(ev, "text", line, "an event"), line, "the text");
    match kind {
        "content" | "reasoning" => format!("{kind} {text:?}"),
        "tool_args" => {
            let name = as_str(field(ev, "name", line, "a call"), line, "the call name");
            format!("{kind} {name} {text:?}")
        }
        "tool_call" | "tool_start" => {
            let name = as_str(field(ev, "name", line, "a call"), line, "the call name");
            let args = field(ev, "arguments", line, "a call").to_string();
            format!("{kind} {name} {args}")
        }
        other => panic!("line {line}: unknown Event kind {other:?}"),
    }
}

pub fn rust_event_text(ev: &Event) -> String {
    let kind = match ev.kind {
        EventKind::Reasoning => "reasoning",
        EventKind::Content => "content",
        EventKind::ToolCall => "tool_call",
        EventKind::ToolStart => "tool_start",
        EventKind::ToolArgs => "tool_args",
    };
    if ev.kind == EventKind::ToolArgs {
        return format!("{kind} {} {:?}", ev.call.as_ref().map_or("", |c| &c.name), ev.text);
    }
    match &ev.call {
        None => format!("{kind} {:?}", ev.text),
        Some(c) => format!("{kind} {} {}", c.name, c.arguments),
    }
}

/// The corpus's non-ping events, in order, as text - without the
/// `{"finish": true}` line, which is the done dict itself (compared as one).
pub fn expected_events(events: &[Value], line: usize) -> Vec<String> {
    events
        .iter()
        .filter(|v| {
            let ev = as_obj(v, line, "an event");
            field(ev, "kind", line, "an event") == "event"
                && as_obj(field(ev, "tag", line, "an event's tag"), line, "an event tag").get("finish")
                    != Some(&Value::Bool(true))
        })
        .map(|v| corpus_event_text(as_obj(v, line, "an event"), line))
        .collect()
}

/// A pass's recorded sampling value, as the Shaper's 0-means-absent field.
pub fn sampled(map: &Map<String, Value>, key: &str) -> i64 {
    map.get(key).map_or(0, |v| v.as_i64().expect("a sampled integer"))
}
