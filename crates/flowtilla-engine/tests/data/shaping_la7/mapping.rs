//! The `ShapeConfig` mapping for the run-8c replay crates, split out of
//! `corpus.rs` in run 8g (which keeps the reader and the field accessors).
//! Loaded as a module of `driver.rs`, in the crates that load
//! `data/shaping_la7/corpus.rs` and `data/shaping_la7/driver.rs`; the reader's
//! accessors come from the crate's `shaping_corpus` module.

use crate::shaping_corpus::{as_i64, as_ids, as_obj, as_str, field, sampled};
use flowtilla_engine::shaping::{reasoning_budget, request_budget, AnswerRoom, ShapeCaps, ShapeConfig, ShapePrompt};
use serde_json::{Map, Value};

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
    // The engine's softness is recorded on every session (`inputs.engine.soft`): a soft engine's generate takes a
    // `stop_soon` flag and the server signals the close instead of breaking the loop. Absent -> hard (the plain
    // `MockEngine`/`Replies` sessions, whose generate has no `stop_soon`).
    let soft_stops = inputs
        .get("engine")
        .and_then(|e| as_obj(e, line, "the engine").get("soft"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    // The engine's context, recorded on every session (run 8f): the settle's overflow gate (S1950-1951)
    // and room clip (S1962-1965) read it as `ShapePrompt.max_context`; an absent key keeps it 0.
    let max_context = inputs
        .get("engine")
        .and_then(|e| as_obj(e, line, "the engine").get("max_context"))
        .map_or(0, |v| as_i64(v, line, "the engine's max_context"));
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
                max_context,
                clip_text_prompt,
                grammar_at0,
            },
        },
        tools: inputs.get("tools").filter(|v| !v.is_null()).cloned(),
    }
}
