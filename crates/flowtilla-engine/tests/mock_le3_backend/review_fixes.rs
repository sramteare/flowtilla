//! LE3 run r3 review-fix tests for `MockBackend` (sibling module of
//! `tests/mock_le3_backend.rs`, split out because the r1 file is at its
//! length bound): M3 (the loop leaves at the sink's stop, pushing nothing
//! after it), M2 (`completion_tokens` counts only the tokens the reply
//! consumed, the drain discards without counting) and M4 (`max_new` 0 with
//! the prompt filling the context generates nothing). The helpers are the
//! parent's.
//!
//! r4 (IR-12 at the mock's `Done`): the raw reply's count is the sink's own
//! n - the end token breaks before `n += 1` (`basalt @ 0db0a4faa,
//! serve/service.py` S2494-2497) - the chat reply counts the end token
//! (S1980/S2002), and a sink reporting no count keeps the loop's own.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::Backend;
use flowtilla_engine::basalt::backend::session_task::{SinkEnd, SinkFacts, TokenSink};
use flowtilla_engine::basalt::wire::Logprobs;
use flowtilla_engine::generate::{Delta, FinishReason, GenEvent, GenRequest, Prompt};
use flowtilla_engine::mock::backend::MockBackend;
use flowtilla_engine::mock::{MockEngine, MockOptions};
use flowtilla_engine::shaping::ShaperSink;

use super::{base_req, ids, leaked_tok, lease, model, read_end, T};

/// How long a SLOW push holds the loop (every push after the first, see
/// `slow_counting_backend`): the window in which the engine's send of the
/// token after the stop must land for that token to stand buffered in the
/// stream when the loop next looks. The engine's stream is a channel of
/// one (`src/mock.rs` 237) whose send parks when the slot is full, so the
/// only wake that can deliver that token mid-window is the engine's own
/// timer wake - and a wake firing while another task holds a worker
/// inside a long blocking poll is demonstrably NOT picked up on this
/// machine before that poll yields (a control timer set for 2100 ms ran
/// at 5900 ms with three idle workers beside it), with rebuild bursts of
/// the suite stranding such wakes for seconds. The window is therefore
/// twenty seconds deep against a stranding of a few: the wake only has to
/// be handled before the slow push ends. The FIRST push stays fast for
/// the same reason: its token is the one the loop itself reads.
const SLOW: Duration = Duration::from_secs(20);

/// The engine's per-token pause (`MockOptions.delay`, `src/mock.rs`
/// 317-322): token 2 goes out one pause after token 1 (the fast first
/// push reads it at once), token 3 one pause after that - by ~4000 ms,
/// while the slow second push holds the loop until ~22000 ms. That is the
/// brief's buffered token (M3) with ~18 s of stranding margin, and the
/// cooperative cancel (`src/mock.rs` 318-339) stops the engine only from
/// the token after it.
const ENGINE_DELAY: Duration = Duration::from_secs(2);

/// The cancel of the client-cancels test, measured from the first Delta:
/// inside the slow second push (~2000..22000 ms) and after the engine's
/// buffered third send (~4000 ms): the buggy drain counts what it leaves
/// in the stream behind the break, the fixed one discards it.
const CANCEL_AFTER: Duration = Duration::from_secs(12);

/// The two counters the sink reports: every push, and the pushes that came
/// after the sink had already asked to stop.
#[derive(Clone, Default)]
struct Pushes {
    seen: Arc<AtomicUsize>,
    after_stop: Arc<AtomicUsize>,
}

impl Pushes {
    fn seen(&self) -> u32 {
        u32::try_from(self.seen.load(Ordering::SeqCst)).unwrap_or(u32::MAX)
    }
    fn after_stop(&self) -> u32 {
        u32::try_from(self.after_stop.load(Ordering::SeqCst)).unwrap_or(u32::MAX)
    }
}

/// The `ShaperSink` with the push counters and the slow push above: every
/// push with index `slow_from` or later (the first is index 0) holds the
/// loop for `SLOW`.
struct Counting {
    inner: Box<dyn TokenSink>,
    pushes: Pushes,
    stop_seen: Cell<bool>,
    slow_from: usize,
}

impl TokenSink for Counting {
    fn push(&mut self, id: u32, logprobs: Option<Logprobs>) -> Delta {
        if self.stop_seen.get() {
            self.pushes.after_stop.fetch_add(1, Ordering::SeqCst);
        }
        let index = self.pushes.seen.fetch_add(1, Ordering::SeqCst);
        let delta = self.inner.push(id, logprobs);
        if index >= self.slow_from {
            // ONE sleep for the whole window, never a spin and never
            // stepped naps: the worker must leave its CPU to every other
            // task's wakeup for the full SLOW.
            std::thread::sleep(SLOW);
        }
        delta
    }

    fn wants_stop(&self) -> bool {
        let stop = self.inner.wants_stop();
        self.stop_seen.set(self.stop_seen.get() || stop);
        stop
    }

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        let mut end = self.inner.finish(engine);
        // r4: this sink reports no count of its own - `None` is the IR-12
        // signal for the backend to keep the loop's own count.
        end.completion_tokens = None;
        end
    }
}

/// A `MockBackend` on the LE1 Qwen sink wrapped in `Counting`, pushes from
/// index `slow_from` on holding the loop.
fn counting_backend(script: &str, opts: MockOptions, slow_from: usize) -> (MockBackend, Pushes) {
    let tok = leaked_tok();
    let engine = Arc::new(MockEngine::from_scripts(&tok, &[script.to_string()], opts).expect("the script tokenizes"));
    let pushes = Pushes::default();
    let counters = pushes.clone();
    let sinks = Arc::new(move |req: &GenRequest, facts: &SinkFacts| -> Box<dyn TokenSink> {
        let m = model(tok);
        Box::new(Counting {
            inner: Box::new(ShaperSink::for_request(&m, req, facts)),
            pushes: counters.clone(),
            stop_seen: Cell::new(false),
            slow_from,
        })
    });
    (MockBackend::new(engine, sinks), pushes)
}

/// The same on an engine that pauses `ENGINE_DELAY` before every token,
/// with the FIRST push fast and every later one slow: the token after the
/// stop is buffered in the stream when the stop is asked (the SLOW doc
/// tells why this shape, and only this shape, is deterministic).
fn slow_counting_backend(script: &str) -> (MockBackend, Pushes) {
    counting_backend(
        script,
        MockOptions {
            delay: ENGINE_DELAY,
            ..MockOptions::default()
        },
        1,
    )
}

/// M3: after the sink asks to stop the engine takes no further push - the
/// loop leaves at once and the remaining tokens are only drained. Plant P1.
///
/// The engine runs with `MockOptions::delay` ZERO (the default): its next
/// send is in flight or stands buffered in the channel of one
/// (`src/mock.rs` 237) when the sink stops after its second push.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_sink_stop_pushes_nothing_after_it() {
    let (b, pushes) = counting_backend("hello world", MockOptions::default(), usize::MAX);
    let mut req = base_req();
    // The stop hits on the second token; the engine has the third ready.
    req.stop = vec!["he".to_string()];
    let mut stream = tokio::time::timeout(T, b.generate(lease(0), req))
        .await
        .expect("generate returns at once")
        .expect("the mock takes the stop request");
    let ended = read_end(&mut stream).await;
    assert_eq!(
        pushes.after_stop(),
        0,
        "the sink saw {} pushes after its own stop: the loop must leave, not keep reading",
        pushes.after_stop()
    );
    assert_eq!(pushes.seen(), 2, "the sink saw exactly the two tokens before its stop");
    assert_eq!(ended.content, "", "after the stop no Delta carries text");
    assert_eq!(ended.finish, FinishReason::Stop, "the sink maps its stop to Stop");
    assert_eq!(
        ended.usage.completion_tokens,
        pushes.seen(),
        "the usage counts exactly the pushes, nothing the drain discarded"
    );
}

/// M2: a stop-string stop reports `completion_tokens` as the tokens pushed,
/// the stop token included (S2002), the drain counted for nothing. Plant P2.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stop_string_reports_the_pushed_tokens() {
    let tok = leaked_tok();
    let (b, pushes) = counting_backend("hello world", MockOptions::default(), usize::MAX);
    let mut req = base_req();
    req.stop = vec!["he".to_string()];
    let mut stream = tokio::time::timeout(T, b.generate(lease(0), req))
        .await
        .expect("generate returns at once")
        .expect("the mock takes the stop request");
    let ended = read_end(&mut stream).await;
    // The loop read the script up to and including the stop-hit token: the
    // two bytes of "he", S2002 "the plain stop KEEPS n".
    let consumed = u32::try_from(ids(tok, "he").len()).unwrap();
    assert_eq!(
        ended.usage.completion_tokens, consumed,
        "the usage is what the loop consumed, the tokens after the stop drained for free: {:?}",
        ended.usage
    );
    assert_eq!(pushes.seen(), consumed, "the sink saw exactly the tokens the loop read");
}

/// What the slow-reading test needs off the `Done`.
#[derive(Debug)]
struct Ended2 {
    finish: FinishReason,
    usage: flowtilla_engine::generate::Usage,
}

/// `read_end` over a bound that outlives one slow push: the events of a
/// slow-push run come `SLOW` apart, wider than the parent's `T`.
async fn read_end_slow(stream: &mut flowtilla_engine::generate::GenStream) -> Ended2 {
    let mut ended = Ended2 {
        finish: FinishReason::Error,
        usage: flowtilla_engine::generate::Usage::default(),
    };
    loop {
        let event = tokio::time::timeout(SLOW + T, stream.next())
            .await
            .expect("the stream ends inside the slow-push bound")
            .expect("the backend reports its end");
        match event {
            GenEvent::Counted { .. } | GenEvent::Delta(_) => {}
            GenEvent::Done {
                finish_reason, usage, ..
            } => {
                ended.finish = finish_reason;
                ended.usage = usage;
                return ended;
            }
            GenEvent::Error(err) => panic!("the mock failed the request: {err}"),
        }
    }
}

/// M2: a client cancel reports `completion_tokens` as the tokens pushed
/// before it; the drain discards the rest without counting. Plant P2.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_client_cancel_reports_the_pushed_tokens() {
    let (b, pushes) = slow_counting_backend("hello world");
    let req = base_req();
    let mut stream = tokio::time::timeout(T, b.generate(lease(0), req))
        .await
        .expect("generate returns at once")
        .expect("the mock takes the request");
    let first = tokio::time::timeout(T, stream.next())
        .await
        .expect("the slow sink still speaks")
        .expect("a delta comes first");
    match first {
        GenEvent::Delta(_) => {}
        other @ (GenEvent::Done { .. } | GenEvent::Error(_) | GenEvent::Counted { .. }) => {
            panic!("the first event is a delta, not {other:?}")
        }
    }
    // The cancel lands inside the slow second push (~2000..22000 ms) and
    // after the engine's buffered third send: the buggy drain counts it.
    tokio::time::sleep(CANCEL_AFTER).await;
    stream.cancel();
    let ended = read_end_slow(&mut stream).await;
    assert_eq!(ended.finish, FinishReason::Cancel, "the client's cancel stands");
    assert_eq!(
        ended.usage.completion_tokens,
        pushes.seen(),
        "the drain behind the cancel counted nothing: {:?} vs {} pushes",
        ended.usage,
        pushes.seen()
    );
}

/// M4: `max_new` 0 with a prompt that fills the context is Python's
/// `script[:0]`: nothing is generated, the finish is the sink's word on an
/// empty reply with the engine's Length. Plant P3.
#[tokio::test]
async fn max_new_zero_with_a_full_context_generates_nothing() {
    let tok = leaked_tok();
    let opts = MockOptions {
        max_context: 8,
        ..MockOptions::default()
    };
    let (b, pushes) = counting_backend("hello", opts, usize::MAX);
    let mut req = base_req();
    let prompt = ids(tok, "12345678");
    assert_eq!(prompt.len(), 8, "the byte tokenizer gives the prompt eight ids");
    req.input = Prompt::Tokens(prompt);
    req.max_new = 0;
    let mut stream = tokio::time::timeout(T, b.generate(lease(0), req))
        .await
        .expect("generate returns at once")
        .expect("the mock takes the context-full request");
    let ended = read_end(&mut stream).await;
    assert_eq!(ended.usage.prompt_tokens, 8, "the prompt fills the context");
    assert_eq!(pushes.seen(), 0, "script[:0] pushes nothing");
    assert_eq!(ended.usage.completion_tokens, 0, "a cap of 0 generates nothing");
    assert_eq!(ended.content, "", "an empty reply carries no text");
    assert_eq!(
        ended.finish,
        FinishReason::Length,
        "the sink's word on an empty reply with the engine's Length: length until a stop says else (S1741)"
    );
    assert_eq!(ended.stop_sequence, None, "no stop string ended it");
}

/// The engine's whole script: the text's byte ids plus the dialect's end
/// token `MockEngine::from_scripts` appends to every script
/// (`src/mock.rs` 132-141; `basalt @ 0db0a4faa, serve/engine/mock.py`
/// 64-82 replays it).
fn pushed_tokens(tok: flowtilla_models::byte_tok::ByteTokenizer, text: &str) -> u32 {
    u32::try_from(ids(tok, text).len()).expect("the script tokenizes") + 1
}

/// r4: the raw reply's `Done` reports the raw sink's own n: the end token
/// breaks BEFORE `n += 1` (`basalt @ 0db0a4faa, serve/service.py`
/// S2494-2497), so the count is the script's tokens minus one - through the
/// production `shaper_sinks` factory, so the count comes from the real
/// raw sink path (`src/shaping/sink/raw.rs`, S2494-2498).
#[tokio::test]
async fn a_raw_reply_does_not_count_the_end_token() {
    let tok = leaked_tok();
    let b = super::backend_for("hello", MockOptions::default());
    let mut req = base_req();
    req.reasoning.raw = true;
    let mut stream = tokio::time::timeout(T, b.generate(lease(0), req))
        .await
        .expect("generate returns at once")
        .expect("the mock takes the raw request");
    let ended = read_end(&mut stream).await;
    let pushed = pushed_tokens(tok, "hello");
    assert_eq!(
        ended.usage.completion_tokens,
        pushed - 1,
        "{pushed} tokens were pushed but the end token breaks before `n += 1` (S2494-2497): {:?}",
        ended.usage
    );
    assert_eq!(ended.finish, FinishReason::Stop, "the end token ends the raw reply");
}

/// r4: the same script as a chat reply counts the end token - S1980's
/// `n += 1` sits BEFORE the stop-id test and the plain stop keeps it
/// (S2002, `basalt @ 0db0a4faa, serve/service.py` 1980-2002): the pin.
#[tokio::test]
async fn a_chat_reply_counts_the_end_token() {
    let tok = leaked_tok();
    let b = super::backend_for("hello", MockOptions::default());
    let mut stream = tokio::time::timeout(T, b.generate(lease(0), base_req()))
        .await
        .expect("generate returns at once")
        .expect("the mock takes the chat request");
    let ended = read_end(&mut stream).await;
    let pushed = pushed_tokens(tok, "hello");
    assert_eq!(
        ended.usage.completion_tokens, pushed,
        "the chat loop counts the end token before its break and keeps it (S1980/S2002): {:?}",
        ended.usage
    );
}

/// r4: a sink that reports no count (`completion_tokens: None`, what
/// `Counting` now reports) keeps the loop's own count - here the whole raw
/// script, the end token included: the loop consumed what the sink's own n
/// would have been one less of.
#[tokio::test]
async fn a_sink_without_a_count_keeps_the_loops_count() {
    let tok = leaked_tok();
    let (b, pushes) = counting_backend("hello", MockOptions::default(), usize::MAX);
    let mut req = base_req();
    req.reasoning.raw = true;
    let mut stream = tokio::time::timeout(T, b.generate(lease(0), req))
        .await
        .expect("generate returns at once")
        .expect("the mock takes the raw request");
    let ended = read_end(&mut stream).await;
    let total = pushed_tokens(tok, "hello");
    assert_eq!(
        ended.usage.completion_tokens, total,
        "the None count falls back to the loop's own, end token included: {:?} vs {total}",
        ended.usage
    );
    assert_eq!(
        ended.usage.completion_tokens,
        pushes.seen(),
        "the loop consumed exactly what it pushed"
    );
}
