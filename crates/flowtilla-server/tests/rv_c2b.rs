//! The pre-PR re-review's C2 tests on the chat route's stream driver
//! (`routes/chat.rs`): the keep-alive timer's restart rule (S3) and what
//! `WRITE_STALL` bounds (S4). The fix round's R2 and R5 sit on the same bound:
//! S4 pinned the client that never reads and left the one that reads slowly but
//! steadily unobserved (R2), and the bound it introduced counted from the body's
//! birth rather than from the stream's opening, so a grant that landed past it
//! cut a client at its own opening (R5).
//!
//! All of them are about the same select loop, and all are read against the
//! Python: `serve/handler.py` 1068-1070 writes `: keep-alive` for the engine's
//! pings, and `serve/server.py` puts a 60 s timeout on the socket write.
//!
//! The engines these tests drive are scripted backends of their own (the
//! lifecycle riding [`FakeBackend`] behind them, as `tests/openai_lc1.rs`'s
//! `GoldenBackend` and `tests/chat.rs`'s `PromptSpy` do): the shapes below are
//! ones the fake engine cannot produce - a logprobs-only delta, a reply that never
//! comes, and an engine call that is still running long after the body was built
//! - and the route's behaviour on them is what is measured.
//!
//! Requests run in-process through axum's tower `oneshot` (reqwest is banned
//! here), and the clocks are paused (`start_paused`) so a minute of silence and
//! a minute of write stall run as virtual time, as
//! `tests/chat.rs`'s engine-silence tests do.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::generate::{
    channel, Delta, FinishReason, GenRequest, GenStream, Lease as EngineLease, Producer, Timings, TokenLogprob, Usage,
};
use flowtilla_engine::outcome::EngineResult;
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::routes::ServerConfig;
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

/// The messages every test sends: one user turn.
fn chat(model: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})
}

/// The body with extra fields: `stream`, and whatever a scenario needs.
fn chat_with(model: &str, extra: &[(&str, Value)]) -> Value {
    let mut body = chat(model);
    for (key, value) in extra {
        body[key] = value.clone();
    }
    body
}

/// A server whose engines are up: [`TestServer::start`] marks the replicas
/// resident in the core's books but never starts the engine behind them, and a
/// generation on an engine that is not up is refused.
async fn raised(models: &[&str], backends: Vec<Arc<dyn ReplicaBackend>>) -> TestServer {
    raised_with(models, backends, |_| {}).await
}

/// [`raised`] with the config the test arms: a beat or an engine call that has
/// to outlast a figure the test default fixes (`control_wait` is 250 ms here).
async fn raised_with(
    models: &[&str],
    backends: Vec<Arc<dyn ReplicaBackend>>,
    adjust: impl FnOnce(&mut ServerConfig),
) -> TestServer {
    let server = TestServer::start_with(models, backends, adjust)
        .await
        .expect("the server listens");
    server.raise().await.expect("the engines start");
    server
}

/// A streamed request's headers, read back **unread**: the body is what the
/// client's reading is measured against, and holding the response without
/// polling it is what a client that stopped reading looks like from here.
async fn stream(server: &TestServer, model: &str) -> axum::response::Response {
    stream_within(server, model, Duration::from_secs(30)).await
}

/// [`stream`] with the header wait the test arms: a grant that lands late needs
/// its headers later than the 30 s a request that is answered at once takes.
async fn stream_within(server: &TestServer, model: &str, headers: Duration) -> axum::response::Response {
    let req = server.build_post(
        "/v1/chat/completions",
        chat_with(model, &[("stream", json!(true))]).to_string().into_bytes(),
        &[],
    );
    let answer = tokio::time::timeout(headers, server.response(req))
        .await
        .expect("the headers come");
    assert_eq!(answer.status(), 200);
    answer
}

/// Whether the model is free again: `/v1/unload` answers 409 `model_busy` for as
/// long as a turn holds its replica, so a 200 is the witness that the request
/// ended and the turn was released. A few tries, because the router answers
/// from its own task.
async fn free(server: &TestServer, model: &str) -> bool {
    for _ in 0..6 {
        let (status, _) = server
            .post_json("/v1/unload", json!({"model": model}).to_string().into_bytes(), &[])
            .await;
        if status == 200 {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    false
}

// The scripted engine.

/// What a scripted generation does: the two shapes the route's stream driver has
/// to cope with and the fake engine cannot produce.
#[derive(Clone, Copy)]
enum Script {
    /// Logprobs-only deltas `gap` apart, then the end: events that write no
    /// frame, because the route does not write logprobs yet - the still
    /// -unwritten half of the S1 LC1 gap (the streamed tool-call half now rides
    /// its frames, `serve/api/openai.py` 136-137).
    Fragments { gap: Duration, steps: usize },
    /// Nothing at all until the route cancels it: a reply held open, as a long
    /// prefill or a wedged engine is from the route's side.
    Held,
    /// Nothing at all for `delay`, then nothing at all until the route cancels
    /// it: the engine *call* is still running when `delay` has passed, so the
    /// grant - and with it the stream's opening frame - lands `delay` after the
    /// body was built and after every bound the route arms off that birth.
    Late { delay: Duration },
}

/// The engine holds the request and reports nothing until it is asked to stop,
/// then ends the way an engine ends on a cancel: the route's `wait_ended` is
/// what waits for it.
async fn hold(producer: Producer) {
    while !producer.cancelled() {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    producer.done_simple(FinishReason::Cancel);
    producer.end();
}

/// A backend that answers every generation with a [`Script`]: the lifecycle
/// rides the fake engine behind it (as `tests/openai_lc1.rs`'s `GoldenBackend`
/// does), and only `generate` is its own.
struct ScriptedBackend {
    inner: Arc<FakeBackend>,
    script: Script,
}

impl ScriptedBackend {
    fn new(script: Script) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(FakeBackend::builder("A").build()),
            script,
        })
    }
}

impl Backend for ScriptedBackend {
    fn start(
        &self,
        spec: &LaunchSpec,
        generation: EngineGeneration,
        on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        self.inner.start(spec, generation, on_spawn)
    }

    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.unload()
    }

    fn park(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.inner.park(fits)
    }

    fn wake(&self, free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.wake(free_mib)
    }

    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.evict()
    }

    fn sleep(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.inner.sleep(fits)
    }

    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.wake_from_sleep()
    }

    fn vram(&self, reserve_mib: Option<u64>) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.vram(reserve_mib)
    }

    fn exited(&self) -> impl Future<Output = Exit> + Send {
        self.inner.exited()
    }

    fn generate(
        &self,
        _lease: EngineLease,
        _request: GenRequest,
    ) -> impl Future<Output = EngineResult<GenStream>> + Send {
        let script = self.script;
        async move {
            let (stream, producer) = channel();
            match script {
                Script::Fragments { gap, steps } => tokio::spawn(async move {
                    for _ in 0..steps {
                        tokio::time::sleep(gap).await;
                        // A logprobs-only delta: content, reasoning and tool
                        // calls all stay empty, and the route writes no frame
                        // for logprobs yet - the still-unwritten half of the
                        // LC1 gap - so this is the event that writes nothing.
                        let delta = Delta {
                            logprobs: vec![TokenLogprob { token: 1, logprob: 0.0 }],
                            ..Delta::default()
                        };
                        if producer.delta(&delta).is_err() {
                            break;
                        }
                    }
                    producer.done(FinishReason::ToolCalls, Usage::default(), Timings::default());
                    producer.end();
                }),
                Script::Held => tokio::spawn(hold(producer)),
                Script::Late { delay } => {
                    // The delay is in the engine *call*, not in the task behind
                    // it: the grant - and the stream's opening frame with it -
                    // is what is late.
                    tokio::time::sleep(delay).await;
                    tokio::spawn(hold(producer))
                }
            };
            Ok(stream)
        }
    }

    fn capabilities(&self) -> Capabilities {
        self.inner.capabilities()
    }

    fn death_note(&self) -> Option<String> {
        self.inner.death_note()
    }

    fn weights_bytes(&self) -> Option<u64> {
        self.inner.weights_bytes()
    }

    fn launch_fingerprint(&self) -> String {
        self.inner.launch_fingerprint()
    }
}

// S3: the keep-alive timer's restart rule.

/// The 10 s timer restarts on a frame the route **wrote**, not on an event the
/// engine sent. A stream of logprobs-only deltas writes nothing at all (the
/// route does not write logprobs yet - the still-unwritten half of the S1 LC1
/// gap; the streamed tool-call half now rides its frames, `openai.py` 136-137),
/// so under the old rule the driver restarted its timer with every one of them
/// and the client heard nothing for the whole reply: a proxy's idle timeout
/// would cut a stream that was perfectly alive.
///
/// 45 deltas a second apart are 45 s of an engine talking and a client hearing
/// nothing; the comment must go out every `KEEPALIVE_S` of it.
#[tokio::test(start_paused = true)]
async fn events_that_write_no_frame_still_get_the_keep_alive() {
    use futures_util::StreamExt;
    let backend = ScriptedBackend::new(Script::Fragments {
        gap: Duration::from_secs(1),
        steps: 45,
    });
    let server = raised(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>]).await;
    let answer = stream(&server, "A").await;
    let mut frames = answer.into_body().into_data_stream();
    let mut seen = String::new();
    let mut beats = 0;
    let mut ended = false;
    while !ended {
        match tokio::time::timeout(Duration::from_secs(60), frames.next()).await {
            Ok(Some(Ok(chunk))) => {
                let text = String::from_utf8_lossy(&chunk).to_string();
                seen.push_str(&text);
                if text.contains(": keep-alive") {
                    beats += 1;
                }
                ended = text.contains("[DONE]");
            }
            Ok(Some(Err(_)) | None) | Err(_) => break,
        }
    }
    assert!(
        beats >= 3,
        "the events that write no frame stopped the keep-alives after {beats}: {seen}"
    );
    assert!(ended, "the reply never ended: {seen}");
}

// S4: what WRITE_STALL bounds.

/// `WRITE_STALL` bounds the channel's enqueue, which is not the client reading.
/// A client that takes the headers and then stops reading leaves the driver's
/// frames in a channel of 64 that a quiet engine fills with one 15-byte comment
/// every 10 s - over ten minutes before the enqueue is ever bounded, and longer
/// still once the socket buffers are counted. Python's bound is 60 s on the
/// socket write, so the request ends when a frame has been waiting for the
/// client with no pull of it for `WRITE_STALL`: the engine is cancelled,
/// released, and the turn ends with it.
#[tokio::test(start_paused = true)]
async fn a_client_that_stops_reading_is_cut_at_the_write_bound() {
    let backend = ScriptedBackend::new(Script::Held);
    let server = raised(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>]).await;
    // The client reads the headers and then stops: `answer` is held - never
    // dropped, which would be the client leaving - and never polled.
    let answer = stream(&server, "A").await;
    tokio::time::sleep(Duration::from_secs(55)).await;
    assert!(
        !free(&server, "A").await,
        "the request ended before its write bound ran out"
    );
    tokio::time::sleep(Duration::from_secs(10)).await;
    assert!(
        free(&server, "A").await,
        "a client that stopped reading was never cut: the turn holds its replica"
    );
    drop(answer);
}

// R2 and R5: the write bound's reading client, and the clock it runs from.

/// The bound is on a client that stopped reading, not on one that reads slowly:
/// a pull is the one thing that tells the driver the client is taking what it is
/// given, and `Reading::stalled` reads the last one. A client that pulls a
/// frame every 20 s - four times `WRITE_STALL` of it, 240 s against a quiet
/// engine whose keep-alive comments come every 10 s - is never cut, while the
/// test above that never pulls is.
///
/// This is the test gap the pre-PR fix round's R2 names: S4 pinned the side that
/// is cut and left the side that reads slowly - the shape a real client on a
/// slow link has - unobserved.
#[tokio::test(start_paused = true)]
async fn a_client_that_reads_slowly_but_steadily_is_not_cut() {
    use futures_util::StreamExt;
    let backend = ScriptedBackend::new(Script::Held);
    let server = raised(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>]).await;
    let answer = stream(&server, "A").await;
    let mut frames = answer.into_body().into_data_stream();
    let mut seen = String::new();
    let mut ended = false;
    // Twelve pulls 20 s apart: every one of them a frame the client took, and
    // 240 s of virtual time - four times the bound.
    for _ in 0..12 {
        tokio::time::sleep(Duration::from_secs(20)).await;
        // A body that ended - the driver cut the request - or a read that did
        // not come inside its bound both end the test's reading.
        match tokio::time::timeout(Duration::from_secs(5), frames.next()).await {
            Ok(Some(Ok(chunk))) => {
                let text = String::from_utf8_lossy(&chunk).to_string();
                seen.push_str(&text);
                ended = text.contains("[DONE]");
            }
            Ok(Some(Err(_)) | None) | Err(_) => ended = true,
        }
        if ended {
            break;
        }
    }
    assert!(!ended, "a client that kept reading was cut by the write bound: {seen}");
    assert!(
        seen.contains(": keep-alive"),
        "the quiet engine's comments never reached the client: {seen}"
    );
    assert!(
        !free(&server, "A").await,
        "the request ended although the client was reading: the turn holds its replica"
    );
}

/// The write bound counts from the **opening**, not from the body's birth.
///
/// `Reading` is built when the response is built and its last pull is still
/// the birth until hyper takes the first frame - which cannot happen before the
/// headers are out. A grant that lands past `WRITE_STALL` of that birth (a
/// `queue_beat` at or above the bound, or an engine call that took that long)
/// therefore wrote its opening frame into a record that already read as stalled:
/// `sent > pulled` and no pull for the whole bound, so the driver cut a client
/// that had been given nothing to read and had not refused to read it.
///
/// 65 s of engine call against a 70 s beat and a 60 s bound: the opening frame
/// lands with no pull behind it, and a client that reads from there on is not
/// cut.
#[tokio::test(start_paused = true)]
async fn a_grant_that_lands_past_the_write_bound_is_not_cut_at_its_opening() {
    use futures_util::StreamExt;
    let backend = ScriptedBackend::new(Script::Late {
        delay: Duration::from_secs(65),
    });
    let server = raised_with(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>], |cfg| {
        // The beat at or above the bound, as the review's figure has it, and
        // a control wait long enough that the 65 s engine call is not
        // refused by the bound every router answer carries.
        cfg.queue_beat = Duration::from_secs(70);
        cfg.control_wait = Duration::from_secs(300);
    })
    .await;
    let answer = stream_within(&server, "A", Duration::from_secs(120)).await;
    let mut frames = answer.into_body().into_data_stream();
    let mut seen = String::new();
    let mut ended = false;
    // Eight reads of a comment that comes every 10 s: past the opening at 65 s
    // and past the bound measured from the birth, which is where the cut was.
    for _ in 0..8 {
        // A body that ended - the driver cut the request at its opening - or a
        // read that did not come inside its bound both end the test's reading.
        match tokio::time::timeout(Duration::from_secs(20), frames.next()).await {
            Ok(Some(Ok(chunk))) => {
                let text = String::from_utf8_lossy(&chunk).to_string();
                seen.push_str(&text);
                ended = text.contains("[DONE]");
            }
            Ok(Some(Err(_)) | None) | Err(_) => ended = true,
        }
        if ended {
            break;
        }
    }
    assert!(
        !ended,
        "the opening frame was cut by a bound that ran from the body's birth: {seen}"
    );
    assert!(
        seen.contains(": keep-alive"),
        "the stream never wrote past its opening: {seen}"
    );
    assert!(
        !free(&server, "A").await,
        "the request ended at its opening: the turn holds its replica"
    );
}
