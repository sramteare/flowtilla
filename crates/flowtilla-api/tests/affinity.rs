//! Port of the session-header half of `serve/tests/test_parallel.py` class
//! `ParallelService` (Basalt's `serve/`, tree basalt-card-choice): which
//! session a request belongs to, as the pure `session_key` (the header reading
//! of `serve/handler.py::_session_id`, L166-L182). The slot a session lands in
//! is the engine's choice, not the API's, so the tests ask only for the key.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use serde_json::json;

use flowtilla_api::affinity::{parse_session_headers, pin_session, pool_prefix, session_key, POOL_PREFIX_CHARS};

fn hs(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}

fn extra(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| (*n).to_string()).collect()
}

// ---- which header names the session ----------------------------------------------------------------------------

/// Python: adapted: `tests/test_parallel.py::ParallelService::test_the_session_headers_a_load_balancer_sends_all_count`
/// (the engine's slot owners become the returned key; every `SESSION_HEADERS`
/// name counts, in the handler's order).
#[test]
fn every_session_header_names_the_session() {
    for name in [
        "x-opencode-session-id",
        "x-opencode-session",
        "x-llm-flow-id",
        "x-claude-code-session-id",
        "x-session-id",
        "x-session-affinity",
        "x-grok-conv-id",
        "x-grok-session-id",
    ] {
        let headers = hs(&[(name, "s-")]);
        let got = session_key(&headers, &extra(&[]), None);
        assert_eq!(got.as_deref(), Some("s-"), "{name} must name the session");
    }
}

/// Python: adapted: `tests/test_parallel.py::ParallelService::test_a_per_request_id_is_not_a_session`
/// (`x-client-request-id` names one request, so it must give no session; the
/// Python test asserts no slot owner, here the key is simply None).
#[test]
fn a_per_request_id_is_not_a_session() {
    let headers = hs(&[("x-client-request-id", "req-1")]);
    assert_eq!(session_key(&headers, &extra(&[]), None), None);
    // a real session header still wins beside it (handler.py:201 keeps the two
    // ids apart: the client id only registers the request for answer-now).
    let both = hs(&[("x-client-request-id", "req-1"), ("x-session-id", "s1")]);
    assert_eq!(session_key(&both, &extra(&[]), None).as_deref(), Some("s1"));
}

/// Python: adapted: `tests/test_parallel.py::ParallelService::test_opencode_and_custom_session_headers_take_precedence`
/// (the first half: `x-opencode-session-id` beats the later `x-session-id`).
#[test]
fn opencode_session_id_beats_the_later_session_header() {
    let headers = hs(&[("x-session-id", "parent"), ("x-opencode-session-id", "child-1")]);
    assert_eq!(session_key(&headers, &extra(&[]), None).as_deref(), Some("child-1"));
    // and the order of the list is the precedence, not the order of the request:
    let flipped = hs(&[("x-opencode-session-id", "child-2"), ("x-session-id", "parent")]);
    assert_eq!(session_key(&flipped, &extra(&[]), None).as_deref(), Some("child-2"));
}

/// Python: adapted: `tests/test_parallel.py::ParallelService::test_opencode_and_custom_session_headers_take_precedence`
/// (the second half: `svc.session_headers = ("x-custom-conv",)` makes the
/// custom header beat `x-opencode-session-id`).
#[test]
fn an_extra_session_header_beats_the_built_in_ones() {
    let headers = hs(&[("x-opencode-session-id", "child-1"), ("x-custom-conv", "custom-9")]);
    assert_eq!(
        session_key(&headers, &extra(&["x-custom-conv"]), None).as_deref(),
        Some("custom-9")
    );
}

/// new: the extra list's own order is the precedence (`serve/handler.py:177`
/// builds `(*extra, *the rest)`, so the first `--session-headers` entry that
/// has a value wins).
#[test]
fn extra_headers_are_asked_in_their_own_order() {
    let headers = hs(&[("x-second", "b"), ("x-first", "a")]);
    assert_eq!(
        session_key(&headers, &extra(&["x-first", "x-second"]), None).as_deref(),
        Some("a")
    );
    assert_eq!(
        session_key(&headers, &extra(&["x-second", "x-first"]), None).as_deref(),
        Some("b")
    );
}

/// new: an extra header that is also a built-in one is asked once, first
/// (`handler.py:177` filters the built-ins with `if h not in extra`): here it
/// wins over the whole built-in list.
#[test]
fn an_extra_header_repeated_from_the_built_ins_is_asked_once_first() {
    let headers = hs(&[("x-opencode-session-id", "child"), ("x-session-id", "parent")]);
    assert_eq!(
        session_key(&headers, &extra(&["x-session-id"]), None).as_deref(),
        Some("parent")
    );
}

/// new: an empty extra value does not shadow the built-in list, and the rest
/// of the built-ins keeps its order (`handler.py:179` skips an empty value;
/// `handler.py:177` removed only the extra name from the built-ins).
#[test]
fn an_empty_extra_value_falls_through_to_the_built_ins() {
    let headers = hs(&[("x-session-id", "  "), ("x-llm-flow-id", "flow")]);
    assert_eq!(
        session_key(&headers, &extra(&["x-session-id"]), None).as_deref(),
        Some("flow")
    );
}

/// new: an empty (or blank) value is no session, so the next header answers;
/// when all are blank the request names no session (`handler.py:178-180`,
/// `if v`).
#[test]
fn blank_values_are_skipped() {
    let headers = hs(&[
        ("x-opencode-session-id", ""),
        ("x-session-id", "   "),
        ("x-grok-conv-id", "g1"),
    ]);
    assert_eq!(session_key(&headers, &extra(&[]), None).as_deref(), Some("g1"));
    let blanks = hs(&[("x-session-id", ""), ("x-grok-session-id", " \t ")]);
    assert_eq!(session_key(&blanks, &extra(&[]), None), None);
}

/// new: a header value is trimmed, its name is matched case-insensitively
/// (`handler.py:178`: `self.headers.get(h)` on an `http.client` message is
/// case-insensitive, and the value gets `.strip()`).
#[test]
fn header_names_are_case_insensitive_and_values_trimmed() {
    let headers = hs(&[("X-Session-Id", "  s1  ")]);
    assert_eq!(session_key(&headers, &extra(&[]), None).as_deref(), Some("s1"));
    let custom = hs(&[("X-Custom-Conv", "c1")]);
    assert_eq!(
        session_key(&custom, &extra(&["x-custom-conv"]), None).as_deref(),
        Some("c1")
    );
}

/// new: a repeated header line answers with its first value (`email.message`'s
/// `get` returns the first occurrence).
#[test]
fn a_repeated_header_line_answers_with_the_first() {
    let headers = hs(&[("x-session-id", "first"), ("x-session-id", "second")]);
    assert_eq!(session_key(&headers, &extra(&[]), None).as_deref(), Some("first"));
}

// ---- the body's own field --------------------------------------------------------------------------------------

/// new: with no session header the request body's `session_id` names the
/// session (`serve/handler.py:181-182`).
#[test]
fn the_body_session_id_names_the_session() {
    let headers = hs(&[("x-client-request-id", "req-1")]);
    let got = session_key(&headers, &extra(&[]), Some(&json!({"session_id": "b1"})));
    assert_eq!(got.as_deref(), Some("b1"));
}

/// new: a session header beats the body's own field (`handler.py:177-182`
/// returns the first header value before ever reading the body).
#[test]
fn a_header_beats_the_body_session_id() {
    let headers = hs(&[("x-session-id", "from-header")]);
    let got = session_key(&headers, &extra(&[]), Some(&json!({"session_id": "from-body"})));
    assert_eq!(got.as_deref(), Some("from-header"));
}

/// new: a body `session_id` that is not a string, or is empty, names no
/// session (`handler.py:182`: `v if isinstance(v, str) and v`).
#[test]
fn a_body_session_id_must_be_a_non_empty_string() {
    for value in [
        json!(7),
        json!(null),
        json!(true),
        json!({}),
        json!([]),
        json!(""),
        json!({"session_id": ""}),
        json!({"session_id": 7}),
        json!({"session_id": null}),
        json!({"session_id": []}),
        json!({"session_id": {"a": 1}}),
    ] {
        let got = session_key(&[], &extra(&[]), Some(&value));
        assert_eq!(got, None, "{value} names no session");
    }
}

/// new: the body's own field is used exactly as it stands: the Python trims a
/// header value but never the body's (`handler.py:178` strips, `182` does not).
#[test]
fn the_body_session_id_is_not_trimmed() {
    let got = session_key(&[], &extra(&[]), Some(&json!({"session_id": "  b  "})));
    assert_eq!(got.as_deref(), Some("  b  "));
}

/// new: no header, no body, or a body that is not an object: no session
/// (`handler.py:181`: `req.get(...) if isinstance(req, dict) else None`).
#[test]
fn a_request_naming_nothing_has_no_session() {
    assert_eq!(session_key(&[], &extra(&[]), None), None);
    assert_eq!(session_key(&[], &extra(&[]), Some(&json!({}))), None);
    assert_eq!(session_key(&[], &extra(&[]), Some(&json!("text"))), None);
    assert_eq!(session_key(&[], &extra(&[]), Some(&json!([{"session_id": "b"}]))), None);
}

// ---- the --session-headers parser ------------------------------------------------------------------------------

/// new: `serve/server.py:639` - a comma list, each entry trimmed and
/// lower-cased, blank entries dropped.
#[test]
fn the_session_headers_option_is_a_comma_list() {
    assert_eq!(
        parse_session_headers(" X-Custom-Conv , x-second ,, "),
        extra(&["x-custom-conv", "x-second"])
    );
    assert_eq!(parse_session_headers(""), Vec::<String>::new());
    assert_eq!(parse_session_headers("   "), Vec::<String>::new());
    assert_eq!(parse_session_headers("UPPER"), extra(&["upper"]));
}

/// new: the Python keeps a repeated name in the tuple (no de-duplication in
/// `server.py:639`), so the parsed list keeps it too.
#[test]
fn the_parser_keeps_a_repeated_name() {
    assert_eq!(parse_session_headers("a, b ,a"), extra(&["a", "b", "a"]));
}

/// new: a parsed list drives `session_key` exactly like a hand-written one.
#[test]
fn the_parsed_list_drives_the_lookup() {
    let names = parse_session_headers("X-Custom-Conv,,");
    let headers = hs(&[("x-opencode-session-id", "child"), ("x-custom-conv", "custom")]);
    assert_eq!(session_key(&headers, &names, None).as_deref(), Some("custom"));
}

// ---- the prompt prefix (the pool's affinity key when there is no session) ---------------------------------------

/// new: `serve/handler.py:339` - a raw prompt's prefix is `"text\n"` plus the
/// first `POOL_PREFIX_CHARS` characters.
#[test]
fn a_prompt_prefix_is_the_text_tag_plus_its_head() {
    assert_eq!(pool_prefix(None, "hello"), "text\nhello");
    assert_eq!(pool_prefix(None, ""), "text\n");
    let long = "x".repeat(POOL_PREFIX_CHARS + 900);
    let got = pool_prefix(None, &long);
    assert_eq!(got.chars().count(), 5 + POOL_PREFIX_CHARS);
    assert!(got.starts_with("text\n"));
    assert!(!got.contains(&"x".repeat(POOL_PREFIX_CHARS + 1)));
}

/// new: `serve/handler.py:341-348` - a chat request's prefix is `"chat\n"` plus
/// each message as JSON with its keys in sorted order, Python's `json.dumps`
/// spacing (`", "`, `": "`) and its own line break.
#[test]
fn a_messages_prefix_is_the_chat_tag_plus_each_message_as_json() {
    let messages = vec![json!({"role": "user", "content": "hi"})];
    assert_eq!(
        pool_prefix(Some(&messages), ""),
        "chat\n{\"content\": \"hi\", \"role\": \"user\"}\n"
    );
    let two = vec![
        json!({"role": "user", "content": "hi"}),
        json!({"role": "assistant", "content": "ok"}),
    ];
    assert_eq!(
        pool_prefix(Some(&two), ""),
        "chat\n{\"content\": \"hi\", \"role\": \"user\"}\n{\"content\": \"ok\", \"role\": \"assistant\"}\n"
    );
    // Python: `sort_keys=True` reaches into a nested content block, and a list
    // keeps its order (`json.dumps` at `handler.py:344`).
    let nested =
        vec![json!({"role": "user", "content": [{"type": "text", "text": "hi"}, {"b": [1, 2.5, null, true], "a": 1}]})];
    assert_eq!(
        pool_prefix(Some(&nested), ""),
        "chat\n{\"content\": [{\"text\": \"hi\", \"type\": \"text\"}, \
         {\"a\": 1, \"b\": [1, 2.5, null, true]}], \"role\": \"user\"}\n"
    );
}

/// new: the key of the same conversation does not depend on the JSON key order
/// (`json.dumps(..., sort_keys=True)` at `handler.py:344`), and adding a turn
/// preserves the earlier prefix (`handler.py:342`).
#[test]
fn the_messages_prefix_is_stable_and_grows_by_appending() {
    let ordered = json!({"role": "user", "content": "hi"});
    let shuffled = json!({"content": "hi", "role": "user"});
    assert_eq!(
        pool_prefix(Some(std::slice::from_ref(&ordered)), ""),
        pool_prefix(Some(&[shuffled]), "")
    );
    let first = pool_prefix(Some(std::slice::from_ref(&ordered)), "");
    let next = pool_prefix(Some(&[ordered, json!({"role": "assistant", "content": "ok"})]), "");
    assert!(next.starts_with(&first), "{next} must extend {first}");
}

/// new: `handler.py:343-347` - the budget is shared by the whole prefix and
/// each message gets its own cut of it; once it is used up the request's
/// remaining messages are dropped.
#[test]
fn the_messages_prefix_stops_at_the_budget() {
    let long = json!({"role": "user", "content": "y".repeat(POOL_PREFIX_CHARS * 2)});
    let got = pool_prefix(Some(&[long.clone(), long]), "");
    assert_eq!(got.chars().count(), 5 + (POOL_PREFIX_CHARS - 5) + 1);
    // the budget spent on `{"content": "` before the y's are y's themselves:
    assert_eq!(got.chars().filter(|c| *c == 'y').count(), POOL_PREFIX_CHARS - 5 - 13);
    assert!(got.ends_with('\n'));
    // a short first message leaves its budget to the next one.
    let short = json!({"role": "user", "content": "hi"});
    let both = pool_prefix(
        Some(&[
            short.clone(),
            json!({"role": "user", "content": "z".repeat(POOL_PREFIX_CHARS)}),
        ]),
        "",
    );
    assert_eq!(both.chars().count(), POOL_PREFIX_CHARS + 1);
    assert!(both.contains("hi"));
    assert!(both.contains("zzz"));
}

/// new: Python slices characters, not bytes, so a multi-byte prompt is cut at
/// a whole character (`handler.py:339`, `prompt[:POOL_PREFIX_CHARS]`).
#[test]
fn the_prefix_cuts_whole_characters() {
    let long = "é".repeat(POOL_PREFIX_CHARS + 50);
    let got = pool_prefix(None, &long);
    assert_eq!(got.chars().count(), 5 + POOL_PREFIX_CHARS);
    assert_eq!(got.chars().filter(|c| *c == 'é').count(), POOL_PREFIX_CHARS);
    let messages = vec![json!({"role": "user", "content": "é".repeat(POOL_PREFIX_CHARS)})];
    let text = pool_prefix(Some(&messages), "");
    assert_eq!(text.chars().count(), POOL_PREFIX_CHARS + 1);
}

// ---- the pin header: x-session-conversations ----------------------------------------------------------------------

/// Python: `serve/handler.py::_pin_session` (L185-L188): the first
/// `x-session-conversations` line, trimmed, equals exactly `"1"`.
#[test]
fn a_conversations_header_of_one_pins_the_session() {
    assert!(pin_session(&hs(&[("x-session-conversations", "1")])));
    // trimmed, as Python's `.strip()` does (handler.py:188).
    assert!(pin_session(&hs(&[("x-session-conversations", "  1  ")])));
    // names are case-insensitive, as `header_value` matches them (handler.py:178).
    assert!(pin_session(&hs(&[("X-Session-Conversations", "1")])));
    assert!(pin_session(&hs(&[("x-SESSION-conversations", "1")])));
}

#[test]
fn an_absent_blank_or_other_conversations_header_does_not_pin() {
    assert!(!pin_session(&hs(&[])));
    assert!(!pin_session(&hs(&[("x-session-id", "s1")])));
    // blank and whitespace-only: `(v or "").strip()` is not "1" (handler.py:188).
    assert!(!pin_session(&hs(&[("x-session-conversations", "")])));
    assert!(!pin_session(&hs(&[("x-session-conversations", "   ")])));
    // any other value: only exactly "1" pins.
    assert!(!pin_session(&hs(&[("x-session-conversations", "0")])));
    assert!(!pin_session(&hs(&[("x-session-conversations", "true")])));
    assert!(!pin_session(&hs(&[("x-session-conversations", "11")])));
    assert!(!pin_session(&hs(&[("x-session-conversations", "1x")])));
    assert!(!pin_session(&hs(&[("x-session-conversations", "-1")])));
}

/// Python: `headers.get` answers the FIRST line of a repeated header
/// (handler.py:188), so a repeated pin header answers with its first line.
#[test]
fn a_repeated_conversations_header_answers_with_the_first() {
    let pinned_first = hs(&[("x-session-conversations", "1"), ("x-session-conversations", "0")]);
    assert!(pin_session(&pinned_first));
    let not_first = hs(&[("x-session-conversations", "0"), ("x-session-conversations", "1")]);
    assert!(!pin_session(&not_first));
}

/// The pin header is not a session header: it carries no conversation id, so
/// it never names a session key on its own (`SESSION_HEADERS` never lists it,
/// handler.py:173-174).
#[test]
fn the_pin_header_alone_names_no_session() {
    let headers = hs(&[("x-session-conversations", "1")]);
    assert_eq!(session_key(&headers, &extra(&[]), None), None);
    // beside a real session header it pins that session (handler.py:1116).
    let both = hs(&[("x-session-id", "pi-1"), ("x-session-conversations", "1")]);
    assert_eq!(session_key(&both, &extra(&[]), None).as_deref(), Some("pi-1"));
    assert!(pin_session(&both));
}
