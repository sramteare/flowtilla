//! The six cargo-mutants survivors of the `?model=` decode (task mut-query),
//! killed at the only door a test has.
//!
//! `unquote_plus` and `hex_val` (`routes/mod.rs` 316 and 348) are private to
//! `routes`, and their caller `model_of_query` (291) and the `pub(crate)`
//! `query_model` (281) are crate-private too: **neither function is reachable
//! from `tests/`**, so nothing here calls them. What is reachable is the route
//! that reads the query - `GET /props?model=<raw>` (`routes/status.rs` 320,
//! with `/slots` and `/metrics` the same read) - driven in-process through
//! `TestServer`. Its answer is Python's own: `parse_qs(urlsplit(self.path).
//! query).get("model", [None])[0]` decoded by `unquote_plus`, looked up in the
//! config, and either the named model's alias or the 404 of a name nothing
//! answers to. So the alias a read returns *is* the decoded figure, and a 404
//! says the decode named no model.
//!
//! Every expectation below is what `python3 -c "from urllib.parse import
//! unquote_plus; print(repr(unquote_plus(...)))"` gives, written on the case,
//! not what this port happens to produce.
//!
//! Requests run in-process through axum's tower `oneshot` (reqwest is banned
//! here); `TestServer` binds 127.0.0.1:0 for its `url()`.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};

/// The three configured models. `"A"` is the shown one - the first registered -
/// so a query that names no model answers `"A"`, and a query that names one
/// answers that one: the alias is the observable form of the decode.
///
/// `"m"` is there for the mutants: it is the character `%6d` and `%6D` name, so
/// a lower-case hex digit in an escape is a figure the read can show. Without a
/// model under it, every mutation of the `b'a'..=b'f'` arm still 404s and
/// nothing can tell.
const MODELS: [&str; 3] = ["A", "B", "m"];

/// A server with [`MODELS`] configured, one resident replica each and a card
/// apiece (the default config counts two cards and a replica stands on the card
/// its index names).
async fn three_models() -> TestServer {
    let backends = MODELS.iter().map(|model| fake_backend(model)).collect::<Vec<_>>();
    TestServer::start_with(&MODELS, backends, |cfg| {
        cfg.card_count = u32::try_from(MODELS.len()).unwrap_or(1);
    })
    .await
    .expect("the test server")
}

/// `GET /props?model=<raw>`: the read whose `?model=` is the query
/// `model_of_query` splits, as `serve/handler.py` 870 reads it.
async fn props(server: &TestServer, raw: &str) -> (u16, Value) {
    server.get_json(&format!("/props?model={raw}")).await
}

/// The 404 of a name nothing answers to, the answer a decode that names no
/// configured model owes (`lookup_name`'s `Await::Unknown`, R5.1).
fn is_not_found(body: &Value) -> bool {
    *body == json!({"error": {"message": "model not found"}})
}

/// Four of the six survivors, all in the lower-case arm of `hex_val`
/// (`routes/mod.rs` 351: delete the `b'a'..=b'f'` arm, `+ 10` -> `- 10`,
/// `- b'a'` -> `+ b'a'`, `- b'a'` -> `/ b'a'`). They survive because no case of
/// the port's own table carries a lower-case hex digit: `%3A`, `%20`, `%2B`,
/// `%6D` and `%FF` are digits and upper-case letters, and `model=a%2` has one
/// digit after its `%`, so the guard sends it to the catch-all and `hex_val` is
/// never called on a lower-case byte.
///
/// Python: `unquote_plus("%6d") == unquote_plus("%6D") == "m"`,
/// `unquote_plus("%6c") == "l"`, `unquote_plus("%41") == "A"`,
/// `unquote_plus("%42") == "B"`.
#[tokio::test]
async fn a_lower_case_hex_digit_decodes_like_python() {
    let server = three_models().await;

    // The value. `%6d` and `%6D` are the same byte, so both name `m`; with the
    // arm deleted, or its `+ 10` turned into `- 10` (an underflow on a byte
    // below `b'k'`) or `- b'a'` into `+ b'a'` or `/ b'a'`, `%6d` is no longer
    // `m` and the read 404s or answers another model.
    for raw in ["%6d", "%6D"] {
        let (status, body) = props(&server, raw).await;
        assert_eq!(status, 200, "/props?model={raw}: {body}");
        assert_eq!(body["model_alias"], "m", "/props?model={raw}: {body}");
    }

    // The digits of an escape are hex like any other: `%41` is `A`, `%42` is
    // `B`, and neither is a model the lower-case arm could reach on its own.
    for (raw, want) in [("%41", "A"), ("%42", "B")] {
        let (status, body) = props(&server, raw).await;
        assert_eq!(status, 200, "/props?model={raw}: {body}");
        assert_eq!(body["model_alias"], want, "/props?model={raw}: {body}");
    }

    // The name is decoded by the same function, so a lower-case digit in the
    // name is what makes `model` out of `%6dodel` and out of `mode%6c`. A
    // mutant that loses the arm answers the shown `A` here rather than the
    // named `B` - a 200 either way, and only the alias says which model.
    for query in ["%6dodel=%42", "mode%6c=%42", "%6Dodel=%42", "x=%6d&%6dodel=%42"] {
        let (status, body) = server.get_json(&format!("/props?{query}")).await;
        assert_eq!(status, 200, "/props?{query}: {body}");
        assert_eq!(body["model_alias"], "B", "/props?{query}: {body}");
    }
}

/// The other two survivors, both in the bad-escape arm of `unquote_plus`
/// (`routes/mod.rs` 335, the `i += 1` after `out.push(b'%')`: `+=` -> `-=` and
/// `+=` -> `*=`). They survive for the same reason the lower-case arm does - no
/// test reaches the arm. The port's table holds only whole escapes and
/// `model=a%2`, whose `%` has a single character after it, so `i + 2 <
/// bytes.len()` fails and the catch-all takes it; the arm is for a `%` with two
/// or more characters after it that are not two hex digits.
///
/// Python leaves such an escape as its text: `unquote_plus("%zz") == "%zz"`,
/// `unquote_plus("a%zz") == "a%zz"`, `unquote_plus("%zz%41") == "%zzA"`,
/// `unquote_plus("%g%41") == "%gA"`, and the short ones `unquote_plus("%2") ==
/// "%2"`, `unquote_plus("%") == "%"` and `unquote_plus("%4") == "%4"`. None of
/// those is a model here, so each read is the 404 - and under `i -= 1` the
/// figure at the head of the component (`%zz`, whose `%` is byte 0) subtracts
/// from zero, while under `i *= 1` the index never moves and the decode never
/// ends; either way the read cannot answer.
#[tokio::test]
async fn an_escape_that_is_not_two_hex_digits_is_left_as_its_text() {
    let server = three_models().await;
    for (raw, python) in [
        ("%zz", "%zz"),
        ("a%zz", "a%zz"),
        ("%zz%41", "%zzA"),
        ("%g%41", "%gA"),
        ("%2", "%2"),
        ("%", "%"),
        ("%4", "%4"),
        ("%zzz", "%zzz"),
    ] {
        let (status, body) = props(&server, raw).await;
        assert_eq!(status, 404, "/props?model={raw} (Python {python:?}): {body}");
        assert!(is_not_found(&body), "/props?model={raw} (Python {python:?}): {body}");
    }

    // The same arm reached through the name, where a `%` is byte 0 of the
    // component `model_of_query` decodes first.
    let (status, body) = server.get_json("/props?%zz=model").await;
    assert_eq!(status, 200, "/props?%zz=model: {body}");
    assert_eq!(body["model_alias"], "A", "the name is no `model`: {body}");
}

/// The escapes Python decodes to a character no model here is named after, so
/// each is the 404 of a name nothing answers to: `%2b` and `%2B` are `+`,
/// `%7e` and `%7E` are `~`, `+` and `%20` are a space, `a+b` is `a b` and
/// `%C3%A9` is `é` - the last the two bytes of one UTF-8 figure, which
/// `String::from_utf8_lossy` has to reassemble rather than replace.
#[tokio::test]
async fn the_other_escapes_decode_to_what_python_decodes_them_to() {
    let server = three_models().await;
    for raw in ["%2b", "%2B", "%7e", "%7E", "+", "%20", "a+b", "%C3%A9", "%2541"] {
        let (status, body) = props(&server, raw).await;
        assert_eq!(status, 404, "/props?model={raw}: {body}");
        assert!(is_not_found(&body), "/props?model={raw}: {body}");
    }
}

/// The `parse_qs` rules around the decode, over HTTP: a pair with no `=` and a
/// pair whose value is empty are dropped (`keep_blank_values=False`), so the
/// shown model stands; the first pair whose *decoded* name is `model` wins; and
/// the name is matched case-sensitively, as decoded.
#[tokio::test]
async fn the_query_rules_around_the_decode() {
    let server = three_models().await;
    let (status, body) = server.get_json("/props").await;
    assert_eq!(status, 200, "/props: {body}");
    assert_eq!(body["model_alias"], "A", "the shown model: {body}");

    for query in ["model=", "MODEL=%42", "modelx=%42", "model", "x=1", "model=&model="] {
        let (status, body) = server.get_json(&format!("/props?{query}")).await;
        assert_eq!(status, 200, "/props?{query}: {body}");
        assert_eq!(body["model_alias"], "A", "/props?{query} names no model: {body}");
    }

    // A blank pair is dropped, so the pair after it stands; and of two that
    // name a model the first wins.
    for (query, want) in [("model=&model=%42", "B"), ("model=%42&model=%6d", "B")] {
        let (status, body) = server.get_json(&format!("/props?{query}")).await;
        assert_eq!(status, 200, "/props?{query}: {body}");
        assert_eq!(body["model_alias"], want, "/props?{query}: {body}");
    }
}
