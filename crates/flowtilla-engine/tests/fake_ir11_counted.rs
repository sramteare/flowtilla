//! The fake engine as a sender of `GenEvent::Counted`: the builder knob's
//! three paths through `Backend::generate` - `Sent` says the count before the
//! first token, `Skip` says nothing, `Refuse` ends the request at the count.
//!
//! Python: `primed` / `tokens_known` (`basalt @ 0db0a4faa`, `serve/prompt.py`
//! 136-162) - the stream's headers wait for the engine's prompt count, and a
//! count that finds the prompt over the context raises before the headers.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::time::Duration;

use flowtilla_engine::backend::Backend;
use flowtilla_engine::fake::{FakeBackend, FakeCount};
use flowtilla_engine::generate::{GenEvent, GenRequest, GenStream, Lease};
use flowtilla_engine::outcome::EngineError;

mod common;

use common::{gen, spec, swallow};

/// How long a read waits for the next event. The fake's own bound is 10 s.
const WAIT: Duration = Duration::from_secs(5);

/// A request asking for as many tokens as the reply holds.
fn request() -> GenRequest {
    GenRequest::text(String::new(), 0)
}

/// A lease on replica 0, under generation 5.
fn lease() -> Lease {
    Lease {
        replica: 0,
        generation: 5,
    }
}

/// An engine that is up, with the count knob set, under generation 5.
async fn up(count: FakeCount, reply: Vec<String>) -> FakeBackend {
    let be = FakeBackend::builder("A").count(count).reply(reply).build();
    tokio::time::timeout(WAIT, be.start(&spec("A", &[0]), gen(5), swallow()))
        .await
        .expect("start within the bound")
        .expect("start");
    be
}

/// Read the generation to its terminal event: every event in order, the
/// terminal one last.
async fn collect(stream: &mut GenStream) -> Vec<GenEvent> {
    let mut out = Vec::new();
    loop {
        let next = tokio::time::timeout(WAIT, stream.next())
            .await
            .expect("the engine answers within the bound");
        match next {
            Some(event) => {
                let terminal = matches!(event, GenEvent::Done { .. } | GenEvent::Error(_));
                out.push(event);
                if terminal {
                    break;
                }
            }
            None => break,
        }
    }
    out
}

/// `Sent(n)`: the first event is `Counted { prompt_tokens: n }`, then the
/// reply whole.
#[tokio::test]
async fn sent_says_the_count_before_the_first_token() {
    let be = up(FakeCount::Sent(7), vec!["one".into(), "two".into()]).await;
    let mut stream = tokio::time::timeout(WAIT, be.generate(lease(), request()))
        .await
        .expect("generate within the bound")
        .expect("the engine answers");
    let events = collect(&mut stream).await;
    assert!(
        matches!(events.first(), Some(GenEvent::Counted { prompt_tokens: 7, .. })),
        "the first event is the count: {events:?}"
    );
    let counted = events.iter().filter(|e| matches!(e, GenEvent::Counted { .. })).count();
    assert_eq!(counted, 1, "the count is said once: {events:?}");
    let text: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            GenEvent::Delta(delta) => Some(delta.content.as_str()),
            GenEvent::Done { .. } | GenEvent::Error(_) | GenEvent::Counted { .. } => None,
        })
        .collect();
    assert_eq!(text, vec!["one", "two"]);
    assert!(matches!(events.last(), Some(GenEvent::Done { .. })));
    assert!(stream.wait_ended(WAIT).await);
}

/// `Skip` (the default): no `Counted` ever rides the stream - today's
/// behaviour, an engine that cannot tell.
#[tokio::test]
async fn skip_says_no_counted() {
    let be = up(FakeCount::Skip, vec!["one".into()]).await;
    let mut stream = tokio::time::timeout(WAIT, be.generate(lease(), request()))
        .await
        .expect("generate within the bound")
        .expect("the engine answers");
    let events = collect(&mut stream).await;
    assert!(
        !events.iter().any(|e| matches!(e, GenEvent::Counted { .. })),
        "a skipping engine says nothing about the count: {events:?}"
    );
    assert!(matches!(events.first(), Some(GenEvent::Delta(_))));
    assert!(matches!(events.last(), Some(GenEvent::Done { .. })));
}

/// `Refuse`: the only event is the 400 the count finds - no `Counted`, no
/// `Delta` - and its message is Python's `overflow_error` wording with the
/// request's own prompt length and `max_new`.
#[tokio::test]
async fn refuse_ends_the_request_at_the_count() {
    let be = up(FakeCount::Refuse, vec!["never".into()]).await;
    // "abc" is 3 tokens to the fake (one token per UTF-8 byte) and the cap is
    // 3; the builder's default context is 4096 (`FakeBackend::builder`).
    let req = GenRequest::text("abc".into(), 3);
    let mut stream = tokio::time::timeout(WAIT, be.generate(lease(), req))
        .await
        .expect("generate within the bound")
        .expect("the engine answers");
    let events = collect(&mut stream).await;
    assert_eq!(events.len(), 1, "the refusal is the whole stream: {events:?}");
    match &events[0] {
        GenEvent::Error(EngineError::Failed { status, kind, message }) => {
            assert_eq!(*status, Some(400));
            assert_eq!(kind, "invalid_request_error");
            // F1: the refusal's words are Python's `overflow_error`
            // (`basalt @ 0db0a4faa, serve/prompt.py 22-29`), carrying the
            // request's prompt length (3), its max_new (3), the context
            // (4096) and the room Python computes:
            // `ctx - CTX_SLACK - n` = 4096 - 8 - 3 = 4085.
            assert_eq!(
                message,
                "request exceeds the context window: prompt (3 tokens) + max tokens (3) \
                 exceeds the context (4096); requests are never truncated. Send a smaller \
                 max_tokens (at most 4085 here), or start the server with --fit-max-tokens \
                 (or set \"fit-max-tokens\": true in the \"engine\" section or a model entry \
                 of the --config file) to shorten it to the room left"
            );
        }
        other @ (GenEvent::Delta(_) | GenEvent::Done { .. } | GenEvent::Error(_) | GenEvent::Counted { .. }) => {
            panic!("the refusal is an error, not {other:?}")
        }
    }
    assert!(stream.wait_ended(WAIT).await);
}
