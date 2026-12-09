//! Port of the request half of `serve/handler.py` 1381-1411 `_completions`
//! (basalt-live-main @ 0db0a4faa, `docs/plan.md` §1a): the `POST
//! /v1/completions` body as the engine's `GenRequest` - the raw prompt with
//! its infill suffix and the `raw` reasoning word - and every refusal in the
//! Python's own words (LC2).

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use flowtilla_api::openai::request::{chat_request, completions_request, ChatDefaults};
use flowtilla_engine::generate::{GenRequest, Prompt, ReasoningSpec};
use serde_json::{json, Map, Value};

// The fields map of a JSON object body; anything else is empty.
fn obj(body: Value) -> Map<String, Value> {
    if let Value::Object(map) = body {
        map
    } else {
        Map::new()
    }
}

// A body through `completions_request`, panicking on a refusal the test
// does not want.
fn completed(body: Value) -> GenRequest {
    match completions_request(&obj(body), None, &ChatDefaults::default(), false) {
        Ok(req) => req,
        Err(e) => panic!("the body must translate: {e}"),
    }
}

// The refusal `completions_request` answers a body with, panicking when it
// takes it.
fn refused(body: Value) -> String {
    match completions_request(&obj(body), None, &ChatDefaults::default(), false) {
        Ok(req) => panic!("the body must be refused, got {req:?}"),
        Err(e) => e,
    }
}

// A chat body through `chat_request`, its outcome as received.
fn chat(body: Value) -> Result<GenRequest, String> {
    chat_request(&obj(body), None, &ChatDefaults::default(), false)
}

// A body through `completions_request` with `--gbnf-grammar` on.
fn completed_gbnf(body: Value) -> GenRequest {
    match completions_request(&obj(body), None, &ChatDefaults::default(), true) {
        Ok(req) => req,
        Err(e) => panic!("the body must translate: {e}"),
    }
}

// A chat body through `chat_request` with `--gbnf-grammar` on.
fn chat_gbnf(body: Value) -> GenRequest {
    match chat_request(&obj(body), None, &ChatDefaults::default(), true) {
        Ok(req) => req,
        Err(e) => panic!("the body must translate: {e}"),
    }
}

// The `GenRequest::grammar` compact JSON as a value, and its raw text.
fn grammar_of(req: &GenRequest) -> (String, Value) {
    let text = req.grammar.clone().expect("the request carries a grammar");
    let value = serde_json::from_str(&text).expect("the grammar is compact JSON");
    (text, value)
}

#[test]
fn a_prompt_continues_as_one_raw_text() {
    // 1388-1396, 1402: the bare prompt, uncapped (0 is the rest of the
    // context), with no tools and no logprobs ask - and the reply whole
    // (ReasoningSpec::raw).
    let req = completed(json!({"prompt": "Once"}));
    assert_eq!(req.input, Prompt::Text("Once".to_string()));
    assert!(req.reasoning.raw, "a completion is one text, no thinking split");
    assert_eq!(req.max_new, 0);
    assert!(req.tools.is_empty(), "completions offer no tools");
    assert_eq!(req.logprobs, None);
}

#[test]
fn a_list_of_one_prompt_wears_its_suffix_behind_it() {
    // 1394: a list of one is taken; 1398-1400: the infill suffix the model
    // reads after the prompt, so the engine prompt is the two texts joined.
    let req = completed(json!({"prompt": ["A"], "suffix": "Z"}));
    assert_eq!(req.input, Prompt::Text("AZ".to_string()));
}

#[test]
fn a_prompt_list_with_a_non_string_is_refused() {
    // 1390-1391: not all(isinstance(x, str)).
    assert_eq!(
        refused(json!({"prompt": [1]})),
        "prompt: a string or a list of strings (one completion; a list of one is taken)"
    );
}

#[test]
fn a_prompt_list_of_more_than_one_is_refused() {
    // 1392-1393: len(prompt) != 1.
    assert_eq!(
        refused(json!({"prompt": ["a", "b"]})),
        "prompt: a list names exactly one prompt (n is not supported)"
    );
}

#[test]
fn a_prompt_that_is_neither_string_nor_list_is_refused() {
    // 1395-1396: not isinstance(prompt, str) - a number, and the absent case
    // (req.get names None) alike.
    assert_eq!(refused(json!({"prompt": 7})), "prompt: a string or a list of strings");
    assert_eq!(refused(json!({})), "prompt: a string or a list of strings");
}

#[test]
fn a_suffix_that_is_not_a_string_is_refused() {
    // 1399-1400: suffix is not None and not isinstance(suffix, str).
    assert_eq!(refused(json!({"prompt": "x", "suffix": 3})), "suffix: a string");
}

#[test]
fn an_n_other_than_one_is_refused_as_chat_refuses_it() {
    // 1397: checked_n(req) - "as in _openai", the same words from the same
    // checker.
    let got = refused(json!({"prompt": "x", "n": 2}));
    let from_chat = chat(json!({"messages": [{"role": "user", "content": "hi"}], "n": 2}))
        .expect_err("n 2 is a refusal in chat too");
    assert_eq!(got, from_chat);
    assert_eq!(got, "n: only 1 choice per request, not 2");
}

#[test]
fn completions_read_max_tokens_first_where_chat_reads_its_other_key() {
    // 1402: _checked_max_tokens(req, "max_tokens", "max_completion_tokens") -
    // the first key with a non-zero value names the cap, so 5 wins here; chat
    // (1046) keeps its own order, where 9 wins.
    let req = completed(json!({"prompt": "x", "max_tokens": 5, "max_completion_tokens": 9}));
    assert_eq!(req.max_new, 5);
    let req = chat(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 5,
        "max_completion_tokens": 9,
    }))
    .expect("a valid chat body must translate");
    assert_eq!(req.max_new, 9);
}

#[test]
fn raw_is_false_by_default_and_false_for_chat() {
    // ReasoningSpec::raw defaults to false, and the chat path never sets it:
    // only the completions route asks for a whole reply.
    assert!(!ReasoningSpec::default().raw);
    let req = chat(json!({"messages": [{"role": "user", "content": "hi"}]})).expect("a valid chat body must translate");
    assert!(!req.reasoning.raw);
}

/// F2: a completions grammar is held from the first generated token.
/// `serve/handler.py:1406-1408` writes `sampling[GRAMMAR_KEY] = dict(spec,
/// think=False)`, so the engine key is the compact spec with `"think": false`
/// appended as the LAST key - for a GBNF grammar and a grammar schema alike.
#[test]
fn a_completions_grammar_carries_think_false_as_the_last_key() {
    // The GBNF spec.
    let req = completed_gbnf(json!({"prompt": "x", "grammar": "root <- x"}));
    let (text, value) = grammar_of(&req);
    assert_eq!(value["think"], json!(false), "the GBNF grammar holds: {text}");
    let mut spec = value.clone();
    spec.as_object_mut().expect("an object").remove("think");
    assert_eq!(
        spec,
        json!({"kind": "gbnf", "bnf": "root <- x"}),
        "the other keys are unchanged"
    );
    assert!(text.ends_with(",\"think\":false}"), "`think` is the last key: {text}");

    // The grammar schema.
    let schema = json!({"type": "object"});
    let req = completed_gbnf(json!({"prompt": "x", "grammar_schema": schema}));
    let (text, value) = grammar_of(&req);
    assert_eq!(value["think"], json!(false), "the schema grammar holds: {text}");
    let mut spec = value.clone();
    spec.as_object_mut().expect("an object").remove("think");
    assert_eq!(
        spec,
        json!({"kind": "json_schema", "schema": schema}),
        "the other keys are unchanged"
    );
    assert!(text.ends_with(",\"think\":false}"), "`think` is the last key: {text}");
}

/// The `think: false` is the completions route's only: a chat request with the
/// same grammar does not carry it (`serve/handler.py` `_openai` builds the
/// grammar through `_explicit_grammar` with no `think` word).
#[test]
fn a_chat_grammar_does_not_carry_think() {
    let req = chat_gbnf(json!({"messages": [{"role": "user", "content": "hi"}], "grammar": "root <- x"}));
    let (_, value) = grammar_of(&req);
    assert_eq!(
        value,
        json!({"kind": "gbnf", "bnf": "root <- x"}),
        "the chat grammar carries no `think`"
    );
    assert!(value.get("think").is_none(), "no `think` key on a chat grammar");
}
