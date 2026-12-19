//! `LE1b` r1d: the sink's stop against the request's own silence bound and a client cancel
//! (the stop table's cells B7/B8, B10/B19/B20, S7/S8, S10, S21).
//!
//! Python waits for a stopped run's end bounded only by the engine silence
//! (`basalt @ 0db0a4faa, serve/engine/process.py` L1218-1226 batched, L2141-2156 solo), a cancel
//! raised meanwhile turns the reply's finish into `"cancel"` whatever the stop string said
//! (`serve/service.py` L2274-2275), and an `EngineSilent` out of `gen.close()` is swallowed when
//! the cancel is set (`serve/service.py` L2108-2114).

use std::path::Path;
use std::time::{Duration, Instant};

use crate::helpers::{collect_all, Served};
use flowtilla_engine::basalt::backend::session_task::{
    ByteSink, SilenceBounds, SinkEnd, SinkFacts, SinkMaker, TokenSink,
};
use flowtilla_engine::generate::{FinishReason, GenEvent, GenRequest, GenStream};
use std::sync::Arc;

/// Two slots, slot streams, the first `BDONE` held 3 s (as `stop_release.rs`).
const LATE3: &[&str] = &["--max-running", "2", "--continuous", "--late-bdone", "3"];

/// The same, the first `BDONE` held until the TEST releases it, with every stdin line and the
/// release numbered in one event log (`fake_ext.py --hold-bdone`, r1e): no timer decides the order.
const HELD: &[&str] = &["--max-running", "2", "--continuous", "--hold-bdone"];

/// The H1 test's ONE budget (r1e), under nextest's terminate-after (`.config/nextest.toml`:
/// 4 x 30 s = 120 s): every wait of that test takes only what is left of it, so no sum of waits
/// can run into the kill, and a miss names its step and the time spent.
const H1_BUDGET: Duration = Duration::from_secs(100);

/// One deadline for a whole test: [`Deadline::step`] and [`Deadline::event`] wait only for what
/// is left of the budget and fail naming the step.
struct Deadline {
    start: Instant,
    budget: Duration,
}

impl Deadline {
    fn new(budget: Duration) -> Self {
        Self {
            start: Instant::now(),
            budget,
        }
    }

    /// What is left of the budget; a spent budget fails naming `step`.
    fn left(&self, step: &str) -> Duration {
        let spent = self.start.elapsed();
        self.budget
            .checked_sub(spent)
            .unwrap_or_else(|| panic!("{step}: not done when the {:?} budget ran out ({spent:?})", self.budget))
    }

    /// Await `wait` within what is left of the budget.
    async fn step<T>(&self, step: &str, wait: impl std::future::Future<Output = T>) -> T {
        let left = self.left(step);
        tokio::time::timeout(left, wait).await.unwrap_or_else(|_| {
            panic!(
                "{step}: not done after {:?} of the {:?} budget",
                self.start.elapsed(),
                self.budget
            )
        })
    }

    /// Poll `cond` every 50 ms within what is left of the budget.
    async fn event(&self, step: &str, cond: impl Fn() -> bool) {
        while !cond() {
            self.left(step);
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}

/// The same, the first `BDONE` held 30 s: only the engine-silence kill can end the slot first.
const LATE30: &[&str] = &["--max-running", "2", "--continuous", "--late-bdone", "30"];

/// A solo engine (no `--max-running`: no batch slots) whose first stopped `DONE` is held 3 s.
const SOLO_LATE3: &[&str] = &["--late-done", "3"];

/// The stop-string sink: byte text, the engine stopped from push `at` on, and the raw sink's
/// end on a hit (`shaping/sink.rs` 201-210: `finish: if hit { Stop }`, the hit string as the
/// `stop_sequence`) - Python's `if stops is not None and stops.hit is not None: finish = "stop"`
/// (`serve/service.py` L2254-2256) and `done["stop_sequence"] = stops.hit` (L2382-2383).
pub(super) struct StopHit {
    body: ByteSink,
    pushed: usize,
    at: Option<usize>,
}

impl StopHit {
    pub(super) fn new(at: Option<usize>) -> Self {
        Self {
            body: ByteSink::new(),
            pushed: 0,
            at,
        }
    }

    fn hit(&self) -> bool {
        self.at.is_some_and(|at| self.pushed >= at)
    }
}

impl TokenSink for StopHit {
    fn push(
        &mut self,
        id: u32,
        logprobs: Option<flowtilla_engine::basalt::wire::Logprobs>,
    ) -> flowtilla_engine::generate::Delta {
        if self.hit() {
            return flowtilla_engine::generate::Delta::default();
        }
        self.pushed += 1;
        self.body.push(id, logprobs)
    }

    fn wants_stop(&self) -> bool {
        self.hit()
    }

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        let mut end = self.body.finish(engine);
        if self.hit() {
            end.finish = FinishReason::Stop;
            end.stop_sequence = Some("STOP".to_string());
        }
        end
    }
}

fn stop_at(at: usize) -> SinkMaker {
    Arc::new(move |_request: &GenRequest, _facts: &SinkFacts| Box::new(StopHit::new(Some(at))))
}

/// The stall bound shorter than the held end, the engine silence longer.
fn short_stall() -> SilenceBounds {
    SilenceBounds {
        first_token: Duration::from_secs(10),
        stall: Duration::from_secs(1),
        engine_silence_s: 10.0,
    }
}

/// The stream's first delta under the helpers' bound.
async fn first_delta(stream: &mut GenStream) {
    let first = next_event(stream).await;
    assert!(matches!(first, Some(GenEvent::Delta(_))), "the first token streams");
}

/// Poll `cond` every 50 ms for at most 5 s.
async fn eventually(cond: impl Fn() -> bool) -> bool {
    for _ in 0..100 {
        if cond() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    cond()
}

/// F1 batched (cells B20, B10): after the sink's stop the release waits for the slot's held
/// `BDONE` - 3 s, past the 1 s stall bound - bounded only by the engine silence (P1218-1226):
/// the reply ends with the normal `Done` the stop string gives (finish `stop`, L2254-2256), not
/// a `TimedOut`, and the held prompt is freed.
#[tokio::test]
async fn a_batched_sink_stop_waits_past_the_stall_bound_for_its_bdone() {
    let engine = Served::tee_bounded("r1d-f1-batched", stop_at(2), LATE3, short_stall());
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 8, 1).await;
    let ended = collect_all(&mut stream).await;
    assert_eq!(
        ended.finish,
        FinishReason::Stop,
        "the stop string's finish (L2254-2256)"
    );
    assert!(engine.log_has("LATEBDONE"), "the Done came after the held BDONE");
    assert!(
        eventually(|| engine.stdin_count("PFREE ") == engine.stdin_count("PROMPTI ")).await,
        "the held prompt is freed: PROMPTI {} PFREE {}",
        engine.stdin_count("PROMPTI "),
        engine.stdin_count("PFREE ")
    );
    engine.unload().await;
}

/// F1 solo (cell S21): the solo `finally` drains to the stopped run's `DONE` under the engine
/// silence alone (P2133-2163); a `DONE` 3 s late, past the 1 s stall bound, still ends the reply
/// normally with the stop string's finish.
#[tokio::test]
async fn a_solo_sink_stop_waits_past_the_stall_bound_for_its_done() {
    let engine = Served::tee_bounded("r1d-f1-solo", stop_at(2), SOLO_LATE3, short_stall());
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 8, 1).await;
    let ended = collect_all(&mut stream).await;
    assert_eq!(
        ended.finish,
        FinishReason::Stop,
        "the stop string's finish (L2254-2256)"
    );
    assert!(engine.log_has("LATEDONE"), "the Done came after the held DONE");
    engine.unload().await;
}

/// F2 batched (cells B7, B8) and the H1 pin: a client `cancel()` while the sink stop's release
/// waits for the held `BDONE` IS delivered - the release ends at the "wait" (P1214-1215) and the
/// held prompt is freed before the late `BDONE` - and the reply's finish is `cancel`, not the
/// stop string's (`if cancel.is_set(): finish = "cancel"`, `serve/service.py` L2274-2275).
///
/// H1 reads the order from ONE event log only (`fake_ext.py --hold-bdone`, r1e): the fake
/// numbers every stdin line it receives and the held `BDONE`'s release under one lock, and
/// the test - not a timer - releases the `BDONE`. Steps: the sink's `BSTOP 0` reaches the
/// engine (the release now waits), the test cancels, the cancel's `PFREE 1` (prompt handle
/// 1, this request's) reaches the engine while the `BDONE` is still held, the test releases
/// it. The H1 proof is the wait for `PFREE 1` while the `BDONE` is held: a session that frees
/// only after the `BDONE` never sends it then, so the hold runs into `fake_ext`'s 20 s cap and
/// the test fails at `HOLDCAP`. Any other stall fails at the named step it stalls in, all within
/// one [`H1_BUDGET`] (the helpers' `start`/`generate`/`unload` also keep their own 30 s bound
/// inside their step). The closing `seq(PFREE 1) < seq(BDONE-RELEASED)` check is a sanity check
/// of the event log itself.
#[tokio::test]
async fn a_cancel_during_a_batched_stop_wait_ends_cancelled() {
    let deadline = Deadline::new(H1_BUDGET);
    let engine = Served::tee("r1d-f2-batched", stop_at(2), HELD);
    let _guard = deadline.step("the engine start", engine.start(1)).await;
    let mut stream = deadline
        .step("the request", engine.generate(vec![97, 98, 99], 8, 1))
        .await;
    let first = deadline.step("the first token", next_event(&mut stream)).await;
    assert!(matches!(first, Some(GenEvent::Delta(_))), "the first token streams");
    deadline
        .event("BSTOP 0 (the sink's stop) before the cancel", || {
            engine.event_seq("BSTOP 0").is_some()
        })
        .await;
    stream.state().cancel();
    let finish = loop {
        match deadline.step("the reply's end after the cancel", stream.next()).await {
            Some(GenEvent::Done { finish_reason, .. }) => break finish_reason,
            Some(GenEvent::Delta(_) | GenEvent::Counted { .. }) => {}
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            None => panic!("the stream ended without the engine's end"),
        }
    };
    // The wait also ends on the cap's `HOLDCAP`, so a session that frees late fails loudly there.
    deadline
        .event("PFREE 1 while the BDONE is held", || {
            engine.event_seq("PFREE 1").is_some() || engine.event_has("HOLDCAP ")
        })
        .await;
    assert!(
        !engine.event_has("HOLDCAP "),
        "the held BDONE hit fake_ext's 20 s HOLDCAP before the test released it"
    );
    engine.release_bdone();
    deadline
        .event("BDONE-RELEASED after the test's release", || {
            engine.event_has("BDONE-RELEASED ")
        })
        .await;
    let pfree = engine.event_seq("PFREE 1").expect("the PFREE 1 event is there");
    let released = engine
        .event_seq("BDONE-RELEASED 0")
        .expect("slot 0's BDONE was the held one");
    assert!(
        pfree < released,
        "H1: the engine received PFREE 1 (#{pfree}) before the held BDONE went out (#{released})"
    );
    assert_eq!(
        finish,
        FinishReason::Cancel,
        "L2274-2275: the cancel wins over the stop"
    );
    deadline.step("the engine's unload", engine.unload()).await;
}

/// F2 solo (cells S7, S8): the solo drain ignores the cancel and ends on the held `DONE`
/// (P2133-2163); the reply's finish is still `cancel` (L2274-2275).
#[tokio::test]
async fn a_cancel_during_a_solo_stop_drain_ends_cancelled() {
    let engine = Served::tee("r1d-f2-solo", stop_at(2), SOLO_LATE3);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 8, 1).await;
    first_delta(&mut stream).await;
    tokio::time::sleep(Duration::from_millis(300)).await; // the STOP is out, the DONE is held
    stream.state().cancel();
    let ended = collect_all(&mut stream).await;
    assert!(engine.log_has("LATEDONE"), "the solo drain waited for the held DONE");
    assert_eq!(
        ended.finish,
        FinishReason::Cancel,
        "L2274-2275: the cancel wins over the stop"
    );
    engine.unload().await;
}

/// The stub engine of `tests/basalt_la4` (its header lists the words).
fn stub_bin() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4/stub_engine.sh")
        .display()
        .to_string()
}

/// F3 (cell S10): a solo run stopped by the sink whose STOP is never acknowledged (the stub's
/// `--one-token`: one `T`, then nothing) - the drain's silence kill raises `EngineSilent` out of
/// `gen.close()`, and with the client's cancel set it is swallowed (`serve/service.py`
/// L2108-2114) and the reply ends as a cancelled one (L2274-2275), not as an error.
#[tokio::test]
async fn a_cancelled_solo_stop_drain_that_goes_silent_ends_cancelled() {
    let bounds = SilenceBounds {
        first_token: Duration::from_secs(10),
        stall: Duration::from_secs(5),
        engine_silence_s: 1.0,
    };
    let engine = Served::bin_bounded("r1d-f3-silent", &stub_bin(), stop_at(1), &["--one-token"], bounds);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 8, 1).await;
    first_delta(&mut stream).await;
    tokio::time::sleep(Duration::from_millis(200)).await; // the STOP is out, nothing answers it
    stream.state().cancel();
    let ended = collect_all(&mut stream).await;
    assert_eq!(ended.finish, FinishReason::Cancel, "L2108-2114 + L2274-2275");
    let exit = engine.exited().await;
    assert_eq!(exit.generation.0, 1, "the silent engine was killed (P2165-2173)");
}

/// H2 pin (cell B19): a cancel during the sink stop's release detaches it (the "wait",
/// P1214-1215, P1261-1265); the background drain keeps the engine-silence bound
/// (P1218-1226): the engine that never answers the `BSTOP` within 1 s is killed - well before
/// its `BDONE`, held 30 s.
#[tokio::test]
async fn a_detached_release_keeps_the_engine_silence_kill() {
    let bounds = SilenceBounds {
        first_token: Duration::from_secs(10),
        stall: Duration::from_secs(10),
        engine_silence_s: 1.0,
    };
    let engine = Served::tee_bounded("r1d-h2-detached", stop_at(2), LATE30, bounds);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 8, 1).await;
    first_delta(&mut stream).await;
    tokio::time::sleep(Duration::from_millis(300)).await; // the sink's stop is in, the release waits
    stream.state().cancel();
    let ended = collect_all(&mut stream).await;
    assert_eq!(ended.finish, FinishReason::Cancel, "the wait path's cancelled end");
    let exit = engine.exited().await;
    assert_eq!(
        exit.generation.0, 1,
        "the detached drain's silence kill ended the engine"
    );
    assert!(!engine.log_has("LATEBDONE"), "killed before the held BDONE");
}

/// The stream's next event past the request's one `Counted` (TG1b-2): the engine's prompt
/// count goes out ahead of the first Delta, and what a test below reads is a Delta.
async fn next_event(stream: &mut flowtilla_engine::generate::GenStream) -> Option<GenEvent> {
    loop {
        let event = tokio::time::timeout(std::time::Duration::from_secs(30), stream.next())
            .await
            .expect("the stream answers");
        if !matches!(event, Some(GenEvent::Counted { .. })) {
            return event;
        }
    }
}
