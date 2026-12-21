//! LD-R slice a (round 2): pin that the OpenAI translation stores
//! `reasoning_content` - a non-empty string as `Some(text)`, `""` and null as
//! `None` - exactly as Python's frontend drops them. These tests pin the
//! translation itself, not what the renderer makes of it.
//!
//! Python: `serve/frontend.py` 690-695 `openai_to_messages`:
//! `rc = msg.get("reasoning_content")` ... `if rc: out["reasoning_content"] = rc`.
//! A truthy value (a non-empty string) is kept on the message dict the template
//! reads, on ANY role, while `""`, null and a missing key are all dropped, so
//! the template sees the three identically.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use flowtilla_api::openai::request::{chat_request, ChatDefaults};
use flowtilla_engine::generate::{ChatMessage, ContentPart, GenRequest, Prompt, Role};
use serde_json::{json, Map, Value};

// The fields map of a JSON object body; anything else is empty.
fn obj(body: Value) -> Map<String, Value> {
    if let Value::Object(map) = body {
        map
    } else {
        Map::new()
    }
}

// The same body through `chat_request`, its outcome as received.
fn chat(body: Value) -> Result<GenRequest, String> {
    chat_request(&obj(body), None, &ChatDefaults::default(), false)
}

// The one message of a one-message body, panicking on a refusal or another
// prompt shape.
fn one_message(body: Value) -> ChatMessage {
    let req = chat(body).expect("a valid chat body must translate");
    match &req.input {
        Prompt::Messages(messages) => {
            assert_eq!(messages.len(), 1, "the body carries one message");
            messages[0].clone()
        }
        Prompt::Text(_) | Prompt::Tokens(_) => panic!("expected messages, got {:?}", req.input),
    }
}

#[test]
fn a_non_empty_reasoning_content_is_stored_on_its_turn() {
    // frontend.py 690-695: `if rc:` keeps a non-empty string on the message
    // dict, on any role - so the assistant's `hmm` is stored as `Some("hmm")`.
    let message = one_message(json!({
        "messages": [{"role": "assistant", "content": "a", "reasoning_content": "hmm"}]
    }));
    assert_eq!(message.reasoning_content.as_deref(), Some("hmm"));

    // The same on a USER turn: the key is carried on ANY role.
    let message = one_message(json!({
        "messages": [{"role": "user", "content": "hi", "reasoning_content": "mine"}]
    }));
    assert_eq!(message.reasoning_content.as_deref(), Some("mine"));
    assert_eq!(message.role, Role::User);
}

#[test]
fn an_empty_or_null_reasoning_content_is_stored_as_none() {
    // frontend.py 692: `if rc:` is false for `""` and for null, so neither is
    // stored and the key is dropped - exactly the missing key.
    let message = one_message(json!({
        "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}]
    }));
    assert_eq!(message.reasoning_content, None, "an empty string is nothing");

    let message = one_message(json!({
        "messages": [{"role": "user", "content": "hi", "reasoning_content": null}]
    }));
    assert_eq!(message.reasoning_content, None, "a null is nothing");

    let message = one_message(json!({"messages": [{"role": "user", "content": "hi"}]}));
    assert_eq!(message.reasoning_content, None, "a missing key is nothing");
}

#[test]
fn a_non_string_reasoning_content_is_refused() {
    // frontend.py 687-689: a non-string, non-null `reasoning_content` is a 400
    // with the Python's words, before anything is stored.
    let err = chat(json!({
        "messages": [{"role": "user", "content": "hi", "reasoning_content": 5}]
    }))
    .expect_err("a number is no reasoning_content");
    assert_eq!(err, "reasoning_content must be a string");
}

#[test]
fn the_chat_request_may_be_rendered() {
    // The route's `render_ok` gate: these bodies carry no document part, so
    // the gate leaves them renderable - the messages down to a non-empty
    // `reasoning_content` of ANY role translate, with or without the key.
    for body in [
        json!({"messages": [{"role": "user", "content": "hi"}]}),
        json!({"messages": [{"role": "assistant", "content": "a", "reasoning_content": "hmm"}]}),
        json!({"messages": [{"role": "user", "content": "hi", "reasoning_content": ""}]}),
        json!({"messages": [{"role": "user", "content": "hi", "reasoning_content": null}]}),
    ] {
        let req = chat(body.clone()).expect("a valid chat body must translate");
        assert!(req.render_ok, "the chat request may be rendered: {body}");
    }
    // A text `document` part is expanded by `parts_of` (serve/frontend.py
    // 220-226, `expand_documents`), so the request renders like any other.
    let req = chat(json!({
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "hi"},
            {"type": "document", "source": {"type": "text", "data": "DOC"}}]}]
    }))
    .expect("a chat body with a text document must translate");
    assert!(req.render_ok, "a text document part renders");
    match &req.input {
        Prompt::Messages(messages) => assert_eq!(
            messages[0].content,
            vec![
                ContentPart::Text("hi".to_string()),
                ContentPart::Text("\n\n<document name=\"document\">\nDOC\n</document>".to_string()),
            ]
        ),
        Prompt::Text(_) | Prompt::Tokens(_) => panic!("expected messages"),
    }
    // A `document` part claiming a PDF that is not one is the expansion's
    // refusal, not a 501.
    let err = chat(json!({
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "hi"},
            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "aGk="}}]}]
    }))
    .expect_err("bytes that are not a PDF are refused by the expansion");
    assert_eq!(err, "document 'document' is not a PDF (it does not start with %PDF-)");
}

#[test]
fn a_preserve_reasoning_is_carried_as_the_client_sent_it() {
    // frontend.py 155-161, 743 (`preserve_kwargs`): absent or null is None -
    // the template's default (serve/models/qwen4_encoding.py 147-151) - and a
    // bool is the bool the request named.
    for (kwargs, want) in [
        (json!({}), None),
        (json!({"preserve_reasoning": null}), None),
        (json!({"preserve_reasoning": true}), Some(true)),
        (json!({"preserve_reasoning": false}), Some(false)),
    ] {
        let body = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": kwargs
        });
        let req = chat(body).expect("a valid chat body must translate");
        assert_eq!(req.reasoning.preserve, want, "chat_template_kwargs {kwargs}");
    }
}

#[test]
fn a_non_bool_preserve_reasoning_is_refused_with_pythons_words() {
    // frontend.py 158: `preserve_reasoning: expected true or false, not
    // {value!r}` - the repr is the Python's own for the JSON value.
    let err = chat(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {"preserve_reasoning": "yes"}
    }))
    .expect_err("a string is no preserve_reasoning");
    assert_eq!(err, "preserve_reasoning: expected true or false, not 'yes'");

    // A number takes the Python's repr of it.
    let err = chat(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {"preserve_reasoning": 5}
    }))
    .expect_err("a number is no preserve_reasoning");
    assert_eq!(err, "preserve_reasoning: expected true or false, not 5");

    // M2 did not move the effort checks - the named follow-up keeps them in
    // `reasoning_of` - so an unknown effort still answers with the Python's own
    // words (frontend.py 720 `effort_kwargs`), even with a valid
    // `preserve_reasoning` in the body.
    let err = chat(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "huge",
        "chat_template_kwargs": {"preserve_reasoning": true}
    }))
    .expect_err("the unknown effort refuses");
    assert_eq!(
        err,
        "unknown reasoning effort 'huge': use none, low, medium, high or max"
    );
}

#[test]
fn documents_expand_through_the_decoded_messages() {
    // The expansion runs on the DECODED message list - `messages_to_chat`'s
    // `messages_of` decode - so every shape `_object_list` accepts is
    // expanded, including a double-encoded JSON-string `messages`
    // (`serve/frontend.py::_object_list`).
    // A `file` part beside a text part: set off by blank lines.
    let req = chat(json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "hi"},
        {"type": "file", "file": {"filename": "a.pdf", "file_data": "aGk="}}]}]}))
    .expect("a chat body with a text document must translate");
    assert!(req.render_ok, "a text document renders");
    match &req.input {
        Prompt::Messages(messages) => assert_eq!(
            messages[0].content,
            vec![
                ContentPart::Text("hi".to_string()),
                ContentPart::Text("\n\n<document name=\"a.pdf\">\nhi\n</document>".to_string()),
            ]
        ),
        Prompt::Text(_) | Prompt::Tokens(_) => panic!("expected messages"),
    }
    // An `input_file` part alone: the bare frame.
    let req = chat(json!({"messages": [{"role": "user", "content": [
        {"type": "input_file", "filename": "a.pdf", "file_data": "aGk="}]}]}))
    .expect("a chat body with a text document must translate");
    assert!(req.render_ok, "a text document renders");
    match &req.input {
        Prompt::Messages(messages) => assert_eq!(
            messages[0].content,
            vec![ContentPart::Text(
                "<document name=\"a.pdf\">\nhi\n</document>".to_string()
            )]
        ),
        Prompt::Text(_) | Prompt::Tokens(_) => panic!("expected messages"),
    }
    // An object-shaped content that IS the document part: a PDF claim over
    // non-PDF bytes is the expansion's refusal.
    let err = chat(json!({"messages": [{"role": "user", "content": {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": "aGk="}}}]}))
    .expect_err("a non-PDF claiming to be one is refused");
    assert_eq!(err, "document 'document' is not a PDF (it does not start with %PDF-)");
    // A double-encoded `messages`: a STRING holding the JSON list. The
    // expansion must see the `file` part inside it, not miss it behind the
    // string - and it has no `file` object, so it is refused.
    let err =
        chat(json!({"messages": "[{\"role\":\"user\",\"content\":[{\"type\":\"file\",\"filename\":\"a.pdf\"}]}]"}))
            .expect_err("a file part with no file object is refused");
    assert_eq!(err, "a file part needs a \"file\" object with file_data");
    // A plain text chat stays renderable.
    let req = chat(json!({"messages": [{"role": "user", "content": "hi"}]})).expect("a valid chat body must translate");
    assert!(req.render_ok, "a plain text chat may be rendered");
}

#[test]
fn the_preserve_refusal_answers_before_the_n() {
    // M2 (handler.py 1090-1095): Python reads `chat_template_kwargs` inside
    // `openai_to_messages` - the route's first call - so the preserve refusal
    // answers before `checked_n`. `n: 2` is one the route refuses (openai.py
    // 26-31: one choice per request), so with the preserve check late this body
    // answered the n error; it answers the preserve one.
    let err = chat(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "n": 2,
        "chat_template_kwargs": {"preserve_reasoning": "yes"}
    }))
    .expect_err("the preserve refuses before the n");
    assert_eq!(err, "preserve_reasoning: expected true or false, not 'yes'");
}

#[test]
fn a_preserve_reasoning_survives_thinking_off() {
    // frontend.py 741-742 reset the kwargs to `{"enable_thinking": False}` when
    // thinking is off, and 743 adds the preserve AFTER that reset - so
    // `enable_thinking: false` with `preserve_reasoning: false` still carries
    // `Some(false)`. In Rust the off branch clears the effort only; the
    // preserve is read independently of it.
    let req = chat(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "enable_thinking": false,
        "chat_template_kwargs": {"preserve_reasoning": false}
    }))
    .expect("a valid chat body must translate");
    assert_eq!(req.reasoning.preserve, Some(false), "the preserve survives the off");
    assert!(!req.reasoning.thinking, "the off switch still turns thinking off");
}
