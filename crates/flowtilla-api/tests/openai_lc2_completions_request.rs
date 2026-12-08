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
