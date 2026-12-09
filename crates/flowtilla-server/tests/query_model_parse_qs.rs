//! The route-level half of the `?model=` read (review finding A7-1): Python's
//! `parse_qs(urlsplit(self.path).query).get("model", [None])[0]` drops a blank
//! `model=` (`keep_blank_values=False`), so `GET /slots?model=` and
//! `GET /props?model=` answer like a request with no model at all - the shown
//! server's rows and the shown model - and not the 404 of a name nothing answers
//! to. The decode itself is table-tested against python3's own `parse_qs` in
//! `routes/mod.rs`'s unit tests; this file drives the two routes over HTTP.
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

/// Python: `serve/handler.py` 73 (`_slots` reads `parse_qs(...).get("model")`),
/// 870 (`_props`) and the `keep_blank_values=False` default of `parse_qs`. A
/// blank `model=` is no model, so each read answers exactly as the no-model read
/// does - the no-model reads below are the stable baselines the blank ones must
/// match, and they stand 200 before and after the fix.
#[tokio::test]
async fn blank_model_query_answers_like_no_model() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");

    // The no-model reads: the baselines a blank `model=` must answer like.
    let (slots_status, slots_body) = server.get_json("/slots").await;
    let (props_status, props_body) = server.get_json("/props").await;
    assert_eq!(slots_status, 200, "/slots: {slots_body}");
    assert_eq!(props_status, 200, "/props: {props_body}");

    // A blank `model=` is dropped by `parse_qs`, so each read answers like its
    // no-model twin - not the 404 of a name nothing answers to.
    let (blank_slots_status, blank_slots_body) = server.get_json("/slots?model=").await;
    assert_eq!(blank_slots_status, 200, "/slots?model=: {blank_slots_body}");
    assert_eq!(blank_slots_body, slots_body, "/slots?model= answers like /slots");

    let (blank_props_status, blank_props_body) = server.get_json("/props?model=").await;
    assert_eq!(blank_props_status, 200, "/props?model=: {blank_props_body}");
    assert_eq!(blank_props_body, props_body, "/props?model= answers like /props");
}
