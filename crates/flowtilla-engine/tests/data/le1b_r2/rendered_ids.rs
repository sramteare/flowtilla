//! C1a round 3b run 2a: the rendered prompt's ids, encoded OFF the session loop.
//!
//! A `Prompt::Messages` request on a `text_prompt` engine is rendered and handed over as text, and
//! the session encodes its ids on a blocking task while the first pass runs. A pass that ends in a
//! continuation before the ids exist PARKS THAT REQUEST ONLY (`RequestSide::parked`, the sink's
//! `PassStep::Wait`); the encode's `Event::Encoded` resumes it through `TokenSink::resume_pass`,
//! and an encode that failed fails the request with its own text.
//!
//! Every test here runs the production `ShaperSink` (the fixture's `maker`) over the tee'd
//! conformance fake with TWO slots, so the fake advertises `text_prompt=1` - the switch the session's
//! render path reads - and the request reaches a continuation exactly as
//! `the_thinking_budget_wrap_up_runs_a_second_pass` does, only over a message list.
//!
//! C1a round 3b run 2b adds the last two: a rendered prompt's FIRST pass takes the plan's words -
//! the thinking budget's cap included - when the prompt does not clip, and keeps the request's own
//! cap when it does.
//!
//! C1a round 3b run 3b (the review of `6fbe008`) adds three: a cancel while the request is PARKED
//! sends no second GEN, over a finished core ((c1)) and over one still DRAINING - the batch
//! release's "wait", the exact scenario M1 is about ((c2)); and a prompt the tokenizer cannot
//! encode whose reply does NOT continue returns its reply, Python's `ids()` being a continuation
//! path call alone ((m2)).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use flowtilla_engine::basalt::backend::session_task::{PromptIdsCell, SinkFacts, SinkMaker};
use flowtilla_engine::basalt::render::{encode_rendered, render_text, RenderModel};
use flowtilla_engine::basalt::session::text_prompt;
use flowtilla_engine::generate::{
    ChatMessage, ContentPart, FinishReason, GenEvent, GenRequest, GenStream, Prompt, Role,
};
use flowtilla_engine::outcome::EngineError;
use flowtilla_models::bpe::Bpe;

use super::render_helpers::junction_bpe;
use super::render_models::{fake_bpe, qwen_forced_opening};
use crate::fixture::{collect, collect_within, ids, maker, sink_n, think_req, Served, BUDGET, MAX_NEW, WRAP_UP};
use crate::renderers;

/// The bound of every await: the fake decodes one token per 20 ms (`fake_batch.py` 20, 240).
const WAIT: Duration = Duration::from_secs(30);

/// How long the parked request is watched before the encode is released: pass 1 is the budget's
/// four tokens (`fake_batch.py` 20, 240: ~80 ms of decode), so this is already six times that -
/// and a park that never comes, or an encode that was never held, FAILS here instead of hanging.
const PARK_WAIT: Duration = Duration::from_millis(500);

/// The words of a BATCHED engine that really streams slots ((c2)): two slots - the render path's
/// `text_prompt=1` needs `--max-running` at 2 or more (`fake_batch.py`'s INFO line) - and
/// `continuous=1`, the word that makes the session admit a run with a `BGEN` on a slot and read
/// that slot's `BT`/`BDONE` lines. Without it the run is answered inline on the control lines and
/// no `BDONE` ever comes (`tests/basalt_le1b_passes/drain.rs` 27-30), so a core can never be seen
/// draining. `--ready` is the context the render's settle reads, as [`WORDS`]'s is.
const BATCHED_WORDS: [&str; 5] = ["--max-running", "2", "--ready", "512", "--continuous"];

/// `BDONE_WAIT_S` (`crates/flowtilla-engine/src/basalt/session/batch_release.rs` 26): a release
/// drain entered with the client's cancel set runs out after this and ends the request as the
/// "wait" - the END at which a parked request's pass end is decided, over a core that is NOT
/// finished (`batch_release.rs` 88-98: the `End` goes out and the state becomes the background
/// drain, which `finished()` waits for).
const BDONE_WAIT_S: Duration = Duration::from_secs(2);

/// The context the fake advertises (`--ready`) and the words every rendered test starts it with:
/// TWO slots, because the fake advertises `text_prompt=1` only with `--max-running` at 2 or more
/// (`fake_batch.py`'s INFO line) - and that word is the switch the session's render path reads.
/// 512 leaves a rendered prompt of ~73 of the fake's tokens and the answer's cap [`MAX_NEW`] both
/// inside the context.
pub const CTX: u32 = 512;
pub const WORDS: [&str; 4] = ["--max-running", "2", "--ready", "512"];

/// The fake engine's specials, in its own order (`fake_batch.py` 35): each is ONE id of the prompt's
/// count, whatever its length in bytes.
const FAKE_SPECIALS: [&str; 7] = [
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|vision_start|>",
    "<|image_pad|>",
    "<|vision_end|>",
    "<|video_pad|>",
];

/// A model on the Qwen4 template with the given tokenizer (`tests/basalt_le4_render.rs` 48-58).
pub fn rendered_model(tok: &'static Bpe) -> RenderModel {
    RenderModel {
        caps: serde_json::Map::new(),
        renderer: Arc::new(renderers::Qwen4Renderer::new()),
        tok,
        no_think_lead: String::new(),
        forced_opening: qwen_forced_opening,
        fit_max_tokens: false,
        effort_level: crate::dialects::qwen4_effort_hook,
        minimal_off: false,
        literal_tags: Vec::new(),
    }
}

/// A thinking request over one user turn: the shape the fixture's `think_req` has over tokens, as
/// a message list - the prompt C1a renders and the session encodes in the background.
pub fn messages_req() -> GenRequest {
    let message = ChatMessage::new(Role::User, vec![ContentPart::Text("Hello".to_string())]);
    let mut request = GenRequest::new(Prompt::Messages(vec![message]), MAX_NEW);
    request.reasoning.thinking = true;
    // The gate (C): this is the complete translation the session may render.
    request.render_ok = true;
    request
}

/// The text the background encode of `req` fails with on the junction tokenizer: the same render
/// and the same tokenizer the served model carries, so the failed-encode test compares the
/// request's error with the encode's own failure and not with a typed string. It PANICS when the
/// tokenizer does answer `req`'s render, which is what makes (m2)'s setup a proof and not a hope.
fn encode_failure_for(req: &GenRequest) -> String {
    let model = rendered_model(Box::leak(Box::new(junction_bpe())));
    let (text, _cap) =
        render_text(&model, req, CTX).expect("the text path's render does not encode, so it takes this request");
    encode_rendered(&model, &text)
        .expect_err("the junction tokenizer cannot encode a rendered prompt")
        .to_string()
}

fn encode_failure() -> String {
    encode_failure_for(&messages_req())
}

/// The stream's next event under [`WAIT`]: a test that outlives it fails instead of hanging.
async fn next_event(stream: &mut GenStream) -> Option<GenEvent> {
    tokio::time::timeout(WAIT, stream.next())
        .await
        .expect("the test stayed inside its bound")
}

/// Wait, bounded, for the stream's first `Delta` - past the `Counted` the session reports ahead of
/// the first token - and fail on anything that ends the stream first: a pass that never spoke
/// could not have parked anything.
async fn first_delta(stream: &mut GenStream) {
    loop {
        match next_event(stream).await {
            Some(GenEvent::Delta(_)) => return,
            Some(GenEvent::Counted { .. }) => {}
            Some(GenEvent::Done { .. } | GenEvent::Error(_)) | None => {
                panic!("the stream ended before pass 1 spoke")
            }
        }
    }
}

/// Read one stream to its `Error`, past the deltas of the pass that ran (as
/// `tests/basalt_c1a_render_text.rs` 447-457's `refusal_of` does).
pub async fn refusal(stream: &mut GenStream) -> EngineError {
    loop {
        match next_event(stream).await {
            Some(GenEvent::Error(error)) => return error,
            Some(GenEvent::Delta(_) | GenEvent::Counted { .. }) => {}
            Some(GenEvent::Done { .. }) => panic!("a failed encode ends the request, not a `Done`"),
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// The deadline of the recording polls below: a bound, never a pacing - the poll returns as
/// soon as the line appears, and only this deadline turns a missing line into a failure.
const LINE_WAIT: Duration = Duration::from_secs(30);

/// Wait, bounded, until the recording holds `count` run lines.
pub async fn wait_for_runs(engine: &Served, count: usize) {
    let deadline = tokio::time::Instant::now() + LINE_WAIT;
    loop {
        if engine.runs_so_far().len() >= count {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the engine never wrote {count} run line(s): {:?}",
            engine.runs_so_far()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// Wait, bounded, until the recording holds a line that starts with `head` - one of the session's
/// own writes to the engine (`BSTOP` is the slot release's, `GEN`/`BGEN` a run's).
async fn wait_for_line(engine: &Served, head: &str) {
    let deadline = tokio::time::Instant::now() + LINE_WAIT;
    loop {
        if String::from_utf8_lossy(&engine.recording_so_far())
            .lines()
            .any(|line| line.starts_with(head))
        {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the recording never held a line starting with {head:?}: {}",
            String::from_utf8_lossy(&engine.recording_so_far())
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// The encode gate of (s2), (c1) and (c2): the runtime's ONE blocking thread, taken by a task that
/// holds it until [`EncodeGate::release`], so the session's `spawn_blocking` encode waits behind it
/// and the test decides when the cell is filled. (s2)'s own gate is the same shape, inline.
struct EncodeGate {
    release: std::sync::mpsc::Sender<()>,
    task: tokio::task::JoinHandle<()>,
    running: Arc<AtomicBool>,
}

impl EncodeGate {
    /// Take the runtime's one blocking thread and hold it.
    fn take() -> Self {
        let (release, held) = std::sync::mpsc::channel::<()>();
        let running = Arc::new(AtomicBool::new(false));
        let seen = Arc::clone(&running);
        let task = tokio::task::spawn_blocking(move || {
            seen.store(true, Ordering::SeqCst);
            let _ = held.recv();
        });
        Self { release, task, running }
    }

    /// Wait, bounded, until the gate really holds the thread: before that the encode could take it
    /// and finish while pass 1 still runs, and nothing would park.
    async fn held(&self) {
        let mut waited = 0;
        while !self.running.load(Ordering::SeqCst) {
            tokio::time::sleep(Duration::from_millis(5)).await;
            waited += 1;
            assert!(waited < 600, "the gate never took the runtime's blocking thread");
        }
    }

    /// Let the encode run: the cell is filled and the loop's `Event::Encoded` goes out.
    async fn release(self) {
        self.release.send(()).expect("the gate takes the release");
        self.task.await.expect("the gate's blocking task answers");
    }
}

/// The runtime of a gate test: ONE blocking thread, so the session's encode waits for the gate.
fn gated_runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .expect("a runtime with one blocking thread builds")
}

/// (s2) A rendered prompt whose ids are still being encoded PARKS at its continuation: while the
/// encode is held no second-pass `GEN` reaches the engine and the stream has NOT ended - the park
/// is that one request's, and the loop went on. When the encode answers, the parked request is
/// resumed: the second pass runs on the encoded ids and the reply completes in ONE `Done`.
///
/// The encode is held by giving the runtime ONE blocking thread and taking it with a gate of this
/// test's own, so the session's `spawn_blocking` waits behind it and the release lets it run. That
/// is the simplest gate available: `RenderModel.tok` is a concrete `&'static Bpe` in lane A's file
/// (not this round's to widen), so there is no seam that makes the tokenizer itself block, and a
/// one-thread blocking pool needs no production hook at all.
#[test]
fn a_rendered_prompt_waits_for_its_ids_then_continues() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .expect("a runtime with one blocking thread builds");
    runtime.block_on(async {
        let engine = Served::tee_rendered(
            "rendered-park",
            maker(""),
            &WORDS,
            Arc::new(rendered_model(Box::leak(Box::new(fake_bpe())))),
        );
        let _guard = engine.start(1).await;
        // The gate: it takes the runtime's ONE blocking thread and holds it until released.
        let (release, held) = std::sync::mpsc::channel::<()>();
        let running = Arc::new(AtomicBool::new(false));
        let seen = Arc::clone(&running);
        let gate = tokio::task::spawn_blocking(move || {
            seen.store(true, Ordering::SeqCst);
            let _ = held.recv();
        });
        // The request goes out only once the gate really holds the thread: before that the
        // encode could take it and finish while pass 1 still runs, and nothing would park.
        let mut waited = 0;
        while !running.load(Ordering::SeqCst) {
            tokio::time::sleep(Duration::from_millis(5)).await;
            waited += 1;
            assert!(waited < 600, "the gate never took the runtime's blocking thread");
        }
        let mut stream = engine.generate(messages_req(), 1).await;
        wait_for_runs(&engine, 1).await;
        // Pass 1 speaks - its first Delta is waited for under the bound like every other await
        // here - and its DONE parks the request on the empty cell. While the encode is held the
        // reply has NOT ended: a `Done`, an `Error` or a closed stream here is the park answered as
        // an end - which is what treating `Wait` as `End` does.
        first_delta(&mut stream).await;
        let ended = tokio::time::timeout(PARK_WAIT, async {
            loop {
                match stream.next().await {
                    Some(GenEvent::Done { .. } | GenEvent::Error(_)) | None => break,
                    Some(_) => {}
                }
            }
        })
        .await;
        assert!(
            ended.is_err(),
            "the stream ended while the prompt's ids were still being encoded"
        );
        assert_eq!(
            engine.runs().len(),
            1,
            "no second-pass GEN reaches the engine while the request is parked: {:?}",
            engine.runs()
        );
        // The encode runs: the cell is filled and the loop resumes the parked request. The second
        // run is waited for under a bound of its own, so a resume that never comes fails here
        // instead of hanging in `collect`.
        release.send(()).expect("the gate takes the release");
        gate.await.expect("the gate's blocking task answers");
        wait_for_runs(&engine, 2).await;
        let ended = collect(&mut stream).await;
        let runs = engine.runs();
        engine.unload().await;
        assert_eq!(
            runs.len(),
            2,
            "the resumed request runs its second pass on the encoded ids: {runs:?}"
        );
        assert_eq!(ended.dones, 1, "ONE `done` dict for the whole reply (S2379-2384)");
        assert_eq!(ended.finish, FinishReason::Stop, "pass 2 ends on the fake's end id");
        assert!(
            ended.content.contains("done."),
            "the reply completes after the resume: {:?}",
            ended.content
        );
    });
}

/// (c1) C1a round 3b run 3b, M1: a cancel while the request is PARKED ON A FINISHED CORE ends
/// through the session's STEP path and sends NO second GEN. `deliver_stops` steps every live core,
/// the finished ones too (`session_run_watch.rs` 50-52), and `step` hands every core it steps to
/// `end_pass_or_drop` once the core reports `finished()` (`session_run_steps.rs` 337-346) - so the
/// cancel raised on the parked request is read THERE: `end_pass_or_drop`'s parked arm answers
/// `PassEnd::CancelledBetween` (`session_run_passes.rs` 58-64, 86) and ends the request as a
/// cancelled one does, the `Done{Cancel}` of `finish_between_passes` and not the tallied figures of
/// a reply that completed (`tests/basalt_le1b_passes/drain.rs` 143-166).
///
/// WHAT THIS TEST DOES NOT PROVE: M1 is `encoded`'s own cancel check, and this test never reaches
/// it - the step path ends the request before the encode answers, so `encoded` finds no parked
/// request and returns. (c2) is the test that catches M1: over a DRAINING core the `End` leaves the
/// core un-finished, the request stays parked, and the encode's answer is the first word this loop
/// hears of the cancel. With `encoded`'s cancel check planted always false THIS test stays green
/// and (c2) fails.
///
/// (s2)'s setup, over the FINISHED core of an inline run: pass 1's DONE parked the request, the
/// client cancelled, and the encode answered afterwards.
#[test]
fn a_cancel_while_parked_on_a_finished_core_ends_through_the_step_path() {
    let runtime = gated_runtime();
    runtime.block_on(async {
        let engine = served("rendered-cancel-parked");
        let _guard = engine.start(1).await;
        let gate = EncodeGate::take();
        gate.held().await;
        let mut stream = engine.generate(messages_req(), 1).await;
        wait_for_runs(&engine, 1).await;
        // Pass 1 speaks and its DONE parks the request on the empty cell; the reply has not ended
        // while the encode is held (as (s2) pins), so the cancel lands on a PARKED request.
        first_delta(&mut stream).await;
        let parked = tokio::time::timeout(PARK_WAIT, async {
            loop {
                match stream.next().await {
                    Some(GenEvent::Done { .. } | GenEvent::Error(_)) | None => break,
                    Some(_) => {}
                }
            }
        })
        .await;
        assert!(
            parked.is_err(),
            "the request is parked, not ended, while the encode is held"
        );
        // The client cancels, and THEN the encode answers.
        stream.cancel();
        gate.release().await;
        let ended = collect(&mut stream).await;
        let runs = engine.runs();
        engine.unload().await;
        assert_eq!(
            runs.len(),
            1,
            "a cancelled parked request starts no second pass: {runs:?}"
        );
        assert_eq!(ended.dones, 1, "ONE `done` dict ends the cancelled request");
        assert_eq!(
            ended.finish,
            FinishReason::Cancel,
            "S2274-2275: the request ends as a cancelled one, not as a completed reply"
        );
        assert_ne!(
            ended.usage.completion_tokens,
            sink_n(&ids(WRAP_UP)),
            "no `Done` carries the tallied figures of the reply that would have completed"
        );
    });
}

/// (c2) The M1 scenario itself, over a BATCHED engine whose slot still DRAINS. The request's pass
/// 1 is admitted (`BGEN`), its slot streams, and the `BDONE` that ends the run is HELD by the
/// gate, so the core waits in its slot stream. The client cancels THERE - `batch_slot.rs` 119-127,
/// the one `BSTOP` - and then leaves, which hands that slot to the release drain
/// (`batch_end.rs` 52-56 -> `batch_release.rs` 37-49) whose `until` is set because the cancel is
/// (`batch_release.rs` 44-48). The drain runs out at `BDONE_WAIT_S` with the `BDONE` still held and
/// answers "wait" (`batch_release.rs` 84-97): the `PFREE`, the request's `End` - and the core is in
/// `SlotReleaseBg`, not `Ended`, so `finished()` is false (`batch.rs` 272-274). That `End` is
/// `finish`'s (`session_run_steps.rs` 525), whose `draining = !live.core.finished()`
/// (`session_run_passes.rs` 270) is TRUE, so `pass_done` runs the sink's `pass_step` over a
/// draining core; the empty encode cell answers `PassStep::Wait` and the request PARKS on it
/// (`session_run_live.rs` 221, held by `session_run_passes.rs` 295-297). The encode is released
/// BEFORE the `BDONE`, so the loop's `Event::Encoded` lands on a cancelled request parked on a
/// draining core: it must END it (no second GEN, the `Done{Cancel}` of `finish_between_passes`, the
/// request side gone while the core keeps its claims to its own `BDONE`) instead of resuming it
/// into `start_next_pass`, which would write a GEN for a cancelled request AND release the old
/// core's claims while its slot still drains.
///
/// HOW THE TEST KNOWS THE CORE WAS DRAINING WHEN THE ENCODE WAS RELEASED - four things, none of
/// them a hook into `Core::finished()`, which has no public reader:
/// 1. the gate file exists from before the engine starts until after the release, so the `BDONE`
///    the child wrote at the end of the slot's run - long before - could not have reached it;
/// 2. the recording holds the cancel's `BSTOP 0`, the slot stream's own (`batch_slot.rs` 124),
///    which only a cancel delivered in the slot stream writes; the leave that follows therefore
///    hands THAT slot to the release drain;
/// 3. the `PFREE` is waited for as an event (`wait_for_line`), and it does not come before
///    `BDONE_WAIT_S` after the leave: a drain that had seen the `BDONE` answers "done" at once
///    and ends the core `Ended` (`batch_release.rs` 66-74). Only a drain that ran out with the
///    `BDONE` held answers "wait", and "wait" is the one ending that leaves the core draining
///    (`batch_release.rs` 84-97) - so a `PFREE` before `BDONE_WAIT_S` would mean the drain saw a
///    `BDONE` (answered "done"), and no core was left draining;
/// 4. the request then PARKS - no `Done`/`Error`/close within `PARK_WAIT`, one run line - which is
///    `pass_step`'s `Wait` over a core `finish` did not find finished.
#[test]
fn a_cancel_while_parked_on_a_draining_core_sends_no_second_gen() {
    let runtime = gated_runtime();
    runtime.block_on(async {
        let engine = Served::tee_rendered_gating_bdone(
            "rendered-cancel-drain",
            maker(""),
            &BATCHED_WORDS,
            Arc::new(rendered_model(Box::leak(Box::new(fake_bpe())))),
        );
        // The gate is closed BEFORE the engine starts, so every `BDONE ` is held from the first.
        engine.hold_bdone();
        let _guard = engine.start(1).await;
        let gate = EncodeGate::take();
        gate.held().await;
        let mut stream = engine.generate(messages_req(), 1).await;
        wait_for_runs(&engine, 1).await;
        // The slot stream speaks every token its run will give while its `BDONE` is held and then
        // goes quiet. The cancel has to land THERE: one raised before the admission's `BADM` was
        // read never reaches the slot stream at all - the control read answers it with the one
        // `STOP` and the request's own end (`STOP`, `PFREE`, no `BSTOP`, and the request over
        // ~100 ms later), so no drain is ever entered and nothing can park on one.
        let mut quiet = 0;
        while quiet < 6 {
            match tokio::time::timeout(Duration::from_millis(50), stream.next()).await {
                Ok(Some(GenEvent::Delta(_) | GenEvent::Counted { .. })) => quiet = 0,
                Ok(Some(GenEvent::Done { .. } | GenEvent::Error(_)) | None) => {
                    panic!("pass 1 ended before its slot streamed, so no core could drain")
                }
                Err(_) => quiet += 1,
            }
        }
        // The client's disconnect: the cancel, then the close at the yield (Python's
        // `cancel.set(); chunks.close()`, handler.py 1128-1130).
        stream.state().cancel();
        // The cancel landed in the slot stream: its one `BSTOP` (P1765) is the session's own.
        wait_for_line(&engine, "BSTOP").await;
        // The close hands that slot to the release drain, whose `until` is the cancel's
        // `BDONE_WAIT_S` (`batch_release.rs` 44-48).
        let left_at = tokio::time::Instant::now();
        stream.state().leave();
        // The drain runs out with the `BDONE` still held and answers "wait" - the `PFREE` and
        // the request's `End` over a core that is not finished, and then the park on the empty
        // cell. Waited for as an event, not paced by a sleep: the assert pins that the `PFREE`
        // came on the WAIT path, i.e. not before `BDONE_WAIT_S` (100 ms of scheduling slack).
        wait_for_line(&engine, "PFREE").await;
        assert!(
            left_at.elapsed() + Duration::from_millis(100) >= BDONE_WAIT_S,
            "the PFREE came before BDONE_WAIT_S, so the drain saw a BDONE and answered \"done\": \
             no core was left draining"
        );
        // The request is PARKED on that draining core: the encode is still held, so nothing ends
        // it - no `Done`, no `Error`, no close, and no second run.
        let parked = tokio::time::timeout(PARK_WAIT, async {
            loop {
                match stream.next().await {
                    Some(GenEvent::Done { .. } | GenEvent::Error(_)) | None => break,
                    Some(_) => {}
                }
            }
        })
        .await;
        assert!(
            parked.is_err(),
            "the request is parked on the draining core, not ended, while the encode is held"
        );
        // The encode is released while the `BDONE` is still held.
        gate.release().await;
        let ended = collect_within(&mut stream, Duration::from_secs(30), "the cancelled request").await;
        let runs = engine.runs();
        // The gate opens: the held `BDONE` travels, the background drain frees the slot and the
        // session goes on with the next request.
        engine.release_bdone();
        let mut second = engine.generate(messages_req(), 1).await;
        let after = collect_within(&mut second, Duration::from_secs(30), "the following request").await;
        let all = engine.runs();
        engine.unload().await;
        assert_eq!(
            runs.len(),
            1,
            "a cancel while parked on a draining core starts no second pass: {runs:?}"
        );
        assert_eq!(ended.dones, 1, "ONE `done` dict ends the cancelled request");
        assert_eq!(
            ended.finish,
            FinishReason::Cancel,
            "S2274-2275: the request ends as a cancelled one, not as a completed reply"
        );
        assert_ne!(
            ended.usage.completion_tokens,
            sink_n(&ids(WRAP_UP)),
            "no `Done` carries the tallied figures of the reply that would have completed"
        );
        assert_eq!(after.dones, 1, "the following request also ends in ONE `done`");
        assert_eq!(
            after.finish,
            FinishReason::Stop,
            "the session stayed usable: the draining core's slot was freed by its own `BDONE`"
        );
        assert_eq!(
            all.len(),
            3,
            "the cancelled request's ONE run and the following request's two passes: {all:?}"
        );
    });
}

/// Start request A, wait for its slot stream to go quiet, cancel it in that stream, leave,
/// and wait for the release drain's "wait" `PFREE` - the `BDONE_WAIT_S` assert pins that the
/// drain ran out with the `BDONE` held, so A's core is still draining on return.
async fn drain_a(engine: &Served) {
    let mut a = engine.generate(think_req(), 1).await;
    wait_for_runs(engine, 1).await;
    // As in (c2): cancel only once the slot stream has gone quiet, so the cancel lands in
    // the slot stream and writes `BSTOP`, not in the admission read and `STOP`.
    let mut quiet = 0;
    while quiet < 6 {
        match tokio::time::timeout(Duration::from_millis(50), a.next()).await {
            Ok(Some(GenEvent::Delta(_) | GenEvent::Counted { .. })) => quiet = 0,
            Ok(Some(GenEvent::Done { .. } | GenEvent::Error(_)) | None) => {
                panic!("request A ended before its slot streamed, so no core could drain")
            }
            Err(_) => quiet += 1,
        }
    }
    a.state().cancel();
    wait_for_line(engine, "BSTOP").await;
    let left_at = tokio::time::Instant::now();
    a.state().leave();
    wait_for_line(engine, "PFREE").await;
    assert!(
        left_at.elapsed() + Duration::from_millis(100) >= BDONE_WAIT_S,
        "the PFREE came before BDONE_WAIT_S, so the drain saw a BDONE and answered \"done\": \
         no core was left draining"
    );
}

/// A request queued behind a draining core reads only its own lines. Request A is a plain
/// token prompt (no rendered prompt, no encode gate, no [`gated_runtime`]): it streams on a
/// slot, is cancelled in the slot stream (`BSTOP`), left, and its release drain runs out at
/// `BDONE_WAIT_S` with the `BDONE` held and answers "wait" - the `PFREE` over a core that
/// still drains. Request B, started while that `BDONE` is still held, must get nothing - no
/// `Delta`, no end, no `BGEN`: its `PROMPTI` waits on the draining core's prompt claim, so
/// even the free second slot takes no run until A's `BDONE` travels and releases the claim.
/// When it does, B runs its own two passes and completes exactly as the same request on a
/// fresh engine would, its second pass on slot 0 - free only because A's own `BDONE`
/// finished A's core. A `BDONE` routed to the newest core instead of the slot's owner
/// leaves slot 0 busy and sends B's second pass to slot 1.
#[tokio::test]
async fn a_request_queued_behind_a_draining_core_reads_only_its_own_lines() {
    let engine = Served::tee_rendered_gating_bdone(
        "queued-draining",
        maker(""),
        &BATCHED_WORDS,
        Arc::new(rendered_model(Box::leak(Box::new(fake_bpe())))),
    );
    // The gate is closed BEFORE the engine starts, so every `BDONE ` is held from the first.
    engine.hold_bdone();
    let _guard = engine.start(1).await;
    drain_a(&engine).await;
    // B starts while A's `BDONE` is still held: it queues behind the draining core.
    let mut b = engine.generate(think_req(), 1).await;
    let spoke = tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            match b.next().await {
                Some(GenEvent::Delta(_) | GenEvent::Done { .. } | GenEvent::Error(_)) | None => break,
                Some(_) => {}
            }
        }
    })
    .await;
    assert!(spoke.is_err(), "B streamed or ended while A's BDONE was held");
    assert_eq!(
        engine.runs_so_far().len(),
        1,
        "no BGEN for B while the slot was held: {:?}",
        engine.runs_so_far()
    );
    engine.release_bdone();
    let ended = collect_within(&mut b, Duration::from_secs(30), "the queued request").await;
    let runs = engine.runs();
    engine.unload().await;
    assert_eq!(ended.dones, 1, "ONE `done` dict for B's reply");
    assert_eq!(
        ended.finish,
        FinishReason::Stop,
        "B completes on the fake's end id, as on a fresh engine"
    );
    assert!(
        ended.content.contains("done."),
        "B's content is its own reply: {:?}",
        ended.content
    );
    assert_eq!(
        ended.usage.completion_tokens,
        sink_n(&ids(WRAP_UP)),
        "B's completion count equals the fresh-engine request's: pass 1 + wrap-up + reply"
    );
    assert_eq!(
        runs.len(),
        3,
        "A's one run plus B's own two passes, nothing else: {runs:?}"
    );
    // B's second pass takes slot 0: both slots hold the same prefix (identical prompts,
    // four produced tokens each), so `pick_slot`'s first-max over the free slots in order
    // picks slot 0 - which is only in the free pool if A's own `BDONE` finished A's core.
    // A `BDONE` handed to B instead leaves slot 0 busy and B's pass 2 on slot 1.
    assert!(
        runs[2].starts_with("BGEN 0 "),
        "B's second pass takes the slot A's BDONE freed: {runs:?}"
    );
}

/// (s3) A rendered prompt its tokenizer cannot encode fails the CONTINUATION: the cell holds
/// `Err`, the sink's `pass_step` answers `Fail`, and the request ends on a 500 `server_error`
/// carrying the tokenizer's own text - with the first pass the only run the engine ever saw.
#[tokio::test]
async fn a_failed_encode_fails_the_rendered_request() {
    let engine = Served::tee_rendered(
        "rendered-fail",
        maker(""),
        &WORDS,
        Arc::new(rendered_model(Box::leak(Box::new(junction_bpe())))),
    );
    let _guard = engine.start(1).await;
    let why = encode_failure();
    let mut stream = engine.generate(messages_req(), 1).await;
    let error = refusal(&mut stream).await;
    let runs = engine.runs();
    engine.unload().await;
    let EngineError::Failed { status, kind, message } = error else {
        panic!("a rendered prompt its tokenizer cannot encode fails the request: {error:?}");
    };
    assert_eq!(status, Some(500), "the encode's failure is the engine's own 500");
    assert_eq!(kind, "server_error", "the failure is the server's, not the request's");
    assert_eq!(
        message, why,
        "the request carries the tokenizer's own text, not a message of our own"
    );
    assert_eq!(runs.len(), 1, "the continuation never reaches the engine: {runs:?}");
}

/// (m2) C1a round 3b run 3b, M2: a rendered prompt its tokenizer cannot encode whose reply does
/// NOT continue returns its reply. Python calls `PromptText.ids()` on the continuation path ALONE
/// (basalt @ 0db0a4faa, serve/service.py 2257, after the `stops.hit` break), so an encode nothing
/// asked for fails nobody: thinking OFF leaves pass 1 with nothing to wrap and nothing to extend,
/// `may_continue` is false, the cell is never consulted and the ONE `Done` carries the reply. The
/// test above (thinking ON, so the pass CONTINUES) still fails with the 500.
///
/// THE ORDER IS FORCED, NOT LEFT TO TIMING: M2 is proved only when the failed encode is ALREADY in
/// the cell when pass 1's end reaches `pass_step` - a pass end that got there first would park the
/// request on the empty cell, and the encode's `Event::Encoded` would then fail it instead. So this
/// runs over the BATCHED words with the `BDONE` gate closed (`Served::tee_rendered_gating_bdone`,
/// `hold_bdone` before the engine starts, as (c2) does): the core's drain - and with it the run's
/// `End::Done`, the one input `act` turns into `pass_done` -> `pass_step`
/// (`session_run_passes.rs` 263-273) - cannot reach the session while the gate is closed. The sink
/// maker is wrapped to hand the test the request's own cell (`facts.prompt_ids_later`), and the
/// test polls that cell, bounded by [`WAIT`] in 10 ms steps, until it answers `Err`; ONLY then does
/// `release_bdone` let pass 1's end through, so `pass_step` meets the failed cell with
/// `may_continue` false and answers `End`.
#[tokio::test]
async fn an_untokenizable_prompt_whose_reply_ends_returns_its_reply() {
    let mut request = messages_req();
    request.reasoning.thinking = false;
    // The setup's own proof that this request's encode really fails - `encode_failure_for` panics
    // the moment the junction tokenizer answers a render - so the reply below comes back WITHOUT a
    // failure that was available to be reported.
    encode_failure_for(&request);
    // The maker of [`maker`], wrapped to keep the cell this request's sink will read. No lock -
    // `clippy.toml` bans every one of them workspace-wide - so the capture is an `OnceLock` the
    // maker fills once and the test reads.
    let seen: Arc<OnceLock<PromptIdsCell>> = Arc::new(OnceLock::new());
    let inner = maker("");
    let sinks: SinkMaker = {
        let seen = Arc::clone(&seen);
        Arc::new(move |req: &GenRequest, facts: &SinkFacts| {
            if let Some(cell) = &facts.prompt_ids_later {
                let _ = seen.set(Arc::clone(cell));
            }
            inner(req, facts)
        })
    };
    let engine = Served::tee_rendered_gating_bdone(
        "rendered-no-continue",
        sinks,
        &BATCHED_WORDS,
        Arc::new(rendered_model(Box::leak(Box::new(junction_bpe())))),
    );
    // The gate is closed BEFORE the engine starts, so every `BDONE ` is held from the first.
    engine.hold_bdone();
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(request, 1).await;
    // Pass 1 speaks behind the gate and its end cannot arrive; wait for the background encode to
    // fill the cell with its failure.
    let mut waited = Duration::ZERO;
    let answered = loop {
        if seen.get().is_some_and(|cell| matches!(cell.get(), Some(Err(_)))) {
            break true;
        }
        if waited >= WAIT {
            break false;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
        waited += Duration::from_millis(10);
    };
    assert!(
        answered,
        "the failed encode reaches the cell within {WAIT:?}, while pass 1's end is still held"
    );
    // The cell holds the failure: now - and only now - pass 1's end may reach `pass_step`.
    engine.release_bdone();
    // `collect` fails the test on an `Error` event: the reply has to come back as a `Done`.
    let ended = collect(&mut stream).await;
    let runs = engine.runs();
    engine.unload().await;
    assert_eq!(ended.dones, 1, "ONE `done` dict for the whole reply (S2379-2384)");
    assert_eq!(ended.finish, FinishReason::Stop, "pass 1 ends on the fake's end id");
    assert!(
        ended.content.contains("done."),
        "the reply's own text comes back: {:?}",
        ended.content
    );
    assert_eq!(runs.len(), 1, "nothing continues a reply that ended: {runs:?}");
}

/// A rendered prompt that CLIPS: the request set no `max_tokens`, so `max_new` 0 is Python's unset
/// flag and the render settles the cap from the context with `clip` true
/// (`basalt/render.rs` 308-323, S1499-1502).
fn clipping_req() -> GenRequest {
    let mut request = messages_req();
    request.max_new = 0;
    request
}

/// The fake engine's tokenizer (`conformance/fake-engine/fake_batch.py` 35-45): one id per UTF-8
/// byte, every special as ONE id. `text` is what the session hands the engine - `body + tail`
/// (process.py 1889-1891) - so this is the `n` the engine's `PROMPT` reply carries and the settle
/// reads.
fn fake_count(text: &str) -> i64 {
    let mut n = 0;
    let mut rest = text;
    while !rest.is_empty() {
        // The specials are tried in the fake's own order, at the position it is at: one that matches
        // is ONE id however many bytes it holds, and any other position is one byte, one id
        // (`out.extend(text[i].encode("utf-8"))`).
        if let Some(special) = FAKE_SPECIALS.iter().find(|special| rest.starts_with(**special)) {
            rest = &rest[special.len()..];
        } else {
            rest = &rest[1..];
        }
        n += 1;
    }
    n
}

/// The cap a CLIPPING rendered prompt's pass 1 goes out with, derived the way the production path
/// derives it: the cap `prepare` settled for the request (`render_text`, S1499-1502 - the very call
/// `resolve_message_prompt` makes) cut to the room the engine's count of the prompt leaves
/// ([`text_prompt::settle`], prompt.py 100-111, which the batch core runs at the `PROMPT` reply).
fn clipped_cap(req: &GenRequest) -> u32 {
    let model = rendered_model(Box::leak(Box::new(fake_bpe())));
    let (text, cap) = render_text(&model, req, CTX).expect("a media-free message list on a context renders");
    let handed = format!("{}{}", text.body, text.tail);
    let settled = text_prompt::settle(fake_count(&handed), i64::from(cap), i64::from(CTX), text.clip)
        .expect("the room a clipping prompt leaves is at least one token");
    u32::try_from(settled).unwrap_or(u32::MAX)
}

/// The cap field of one run line (`GEN <cap> <prompt...>`, the recording's own shape), read the way
/// `basalt_le1b_r2_e2e.rs` 242-248 reads a text prompt's.
fn run_cap(line: &str) -> &str {
    line.split(' ')
        .nth(1)
        .unwrap_or_else(|| panic!("a run line carries a cap: {line}"))
}

/// The tee'd fake of one rendered test, with the Qwen4 render the session encodes with.
fn served(name: &str) -> Served {
    Served::tee_rendered(
        name,
        maker(""),
        &WORDS,
        Arc::new(rendered_model(Box::leak(Box::new(fake_bpe())))),
    )
}

/// (r1) C1a round 3b run 2b: a rendered prompt that carries its own cap takes the thinking budget's
/// cap on pass 1, exactly as an ids prompt does. Python's budget rule runs for it - the rule's third
/// arm is `not (isinstance(ids, PromptText) and ids.clip)`, and a prompt the request gave its own
/// `max_tokens` to does not clip (`basalt @ 0db0a4faa, serve/service.py` 1910-1916) - so `capped`
/// takes the cap to `max(1, budget - thought)` (1920-1922), `thought` 0 on a first pass.
///
/// The budget is the kit's own - the very one `the_thinking_budget_wrap_up_runs_a_second_pass` runs
/// its token prompt at (`BUDGET`, the service's `reasoning_budget_tokens` of S274 read at S358-359,
/// with `AnswerRoom::Fixed(0)` leaving the budget whole) - and the request is [`messages_req`]'s:
/// the same thinking message list over the same fake, with its explicit [`MAX_NEW`]. So pass 1's
/// `GEN` line carries the budget's cap and not the request's, and the reply still completes in ONE
/// `Done` (the pass parks on the encode and is resumed, as (s2) pins).
#[tokio::test]
async fn a_rendered_prompt_with_its_own_cap_takes_the_budget_cap_on_pass_one() {
    let engine = served("rendered-budget-cap");
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(messages_req(), 1).await;
    wait_for_runs(&engine, 1).await;
    let ended = collect(&mut stream).await;
    let runs = engine.runs();
    engine.unload().await;
    assert_eq!(
        run_cap(&runs[0]),
        BUDGET.to_string(),
        "pass 1 runs at the budget's cap, as the token prompt's does: {runs:?}"
    );
    assert_ne!(
        run_cap(&runs[0]),
        MAX_NEW.to_string(),
        "the request's own cap is not what goes out: {runs:?}"
    );
    assert_eq!(ended.dones, 1, "ONE `done` dict for the whole reply (S2379-2384)");
}

/// (r2) The same request with `max_new` 0 - the unset flag, so the render clips it - keeps the
/// REQUEST's cap on pass 1: Python's budget rule skips a prompt that clips
/// (`basalt @ 0db0a4faa, serve/service.py` 1914: `not (isinstance(ids, PromptText) and ids.clip)`),
/// and such a prompt learns its budget from the engine's count at the settle instead (1966-1971) -
/// a path this lane does not run, so nothing here caps the pass. The first `GEN` line therefore
/// carries the request's own cap - [`clipped_cap`]: what `prepare` settled, cut to the room the
/// engine's count of the prompt leaves - and not [`BUDGET`]'s.
#[tokio::test]
async fn a_rendered_prompt_that_clips_keeps_the_request_cap_on_pass_one() {
    let request = clipping_req();
    let want = clipped_cap(&request);
    let engine = served("rendered-clip-cap");
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(request, 1).await;
    wait_for_runs(&engine, 1).await;
    collect(&mut stream).await;
    let runs = engine.runs();
    engine.unload().await;
    assert_ne!(
        run_cap(&runs[0]),
        BUDGET.to_string(),
        "a clipping prompt keeps the request's cap, not the budget's (service.py 1914): {runs:?}"
    );
    assert_eq!(
        run_cap(&runs[0]),
        want.to_string(),
        "pass 1 goes out with the request's own cap, the render's settle the engine's count leaves \
         (prompt.py 100-111): {runs:?}"
    );
}
