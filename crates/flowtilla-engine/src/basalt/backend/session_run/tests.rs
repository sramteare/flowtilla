//! Unit tests for the requests the engine took but never sent (TM9 round 3, item 3, as
//! corrected): the not-sent figures belong ONLY where Python had already set `busy`
//! (`basalt @ 0db0a4faa serve/service.py` 1852) AND passed `ensure_loaded` (1868-1884). The
//! two task-exit windows here - a request refused over closed control lines
//! ([`Task::ctl_job`]'s `ctl_closed` arm) and one drained at the exit
//! ([`Task::drain_requests`]) - had NOT passed those points: a request over closed lines is
//! one Python would restart the engine for in `ensure_loaded` (or clear `busy` on a failed
//! restart, 1882-1884), and a drained request never reached the task at all. Neither adds
//! figures; both still end the request with the not-sent `Died`. The queued-solo site
//! ([`Task::end_queued`](super::session_run_teardown)) is covered end to end by
//! `basalt_tm9_queued_request_of_a_dead_engine_adds_no_figures` in `tests/basalt_tm9.rs`.
//!
//! TM9 round 6 (item 1) adds the two stale-generation tests of the task's OTHER guarded writes:
//! the live count (`request_started`, `session_run_steps.rs` 183) and the board mirror
//! (`note_queue`, `session_run_steps.rs` 250). They drive the production entry points -
//! [`Task::ctl_job`] (what the run loop calls for every request, `session_run.rs` 267) and
//! [`Task::step`] (what it calls for every routed line, `session_run_steps.rs` 30/36) - on a task
//! of generation G whose cell has already moved to `GEN_LIVE`, exactly the window a respawn opens.

use super::*;

use crate::basalt::backend::conv;
use crate::basalt::backend::session_task::{ByteSink, PassWords, SinkEnd, TokenSink};
use crate::basalt::metrics_agg::{new_cell, MetricsAgg};
use crate::basalt::session::{Core, End, Input, Output, SlotStamp};
use crate::basalt::wire::Last;
use crate::generate::{channel, Delta, FinishReason, GenEvent, GenRequest, Prompt};

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

/// The generation the cell and the task share - the guard `note_not_sent` runs
/// (Python's `if self.proc is proc`, process.py 525).
const GEN: u64 = 7;

/// The generation a respawn moved the cell to (`GEN + 1`): what
/// [`Tm9::reset_for_spawn`](crate::basalt::metrics_agg::Tm9::reset_for_spawn) leaves behind, and
/// the generation the stale tests write against.
const GEN_LIVE: u64 = GEN + 1;

/// A solo task of one generation over a fresh cell: no engine runs these paths - the
/// refusal and the drain are the task's own bookkeeping.
fn task_of(tm9: &Tm9Cell) -> Task {
    task_of_gen(tm9, GEN, 0)
}

/// [`task_of`] for a chosen generation and READY slot count. A nonzero count makes the task
/// BATCHED, so its [`Task::step`] mirror carries that slot count to `note_queue` - the figure a
/// stale task must not be able to land on the live process's counters (the read-time active count
/// caps at `max(1, total)`, so the slot count is what a stale mirror would change).
#[allow(clippy::expect_used)] // tools/lint-allows.toml: the helper claims a vision scratch dir; tests may expect
fn task_of_gen(tm9: &Tm9Cell, generation: u64, slots: u32) -> Task {
    let (door, _door_rx) = std::sync::mpsc::channel();
    let links = BackendLinks {
        door,
        figures: conv::new_cell(),
        tm9: tm9.clone(),
        suspend: watch::channel(SuspendState::Awake).1,
        render: None,
        // MV1b slice 6: the media book the unit tasks carry but never spend -
        // no media request reaches a task built here (no render, no job sender).
        vision: Arc::new(
            crate::basalt::vision::cache::VisionCache::new()
                .expect("the vision scratch directory claims under the temp directory"),
        ),
        video: watch::channel(None).1,
        vision_mode: crate::basalt::argv::Vision::Off,
        // Phase 4: no sidecar - these unit tasks never reach a media request.
        sidecar: None,
        // EU2 PR2: a :turn-permitting profile, as a V010 engine would pick.
        wire_profile: crate::basalt::wire_profile::WireProfile {
            protocol: crate::basalt::wire_profile::ProtocolId::V010,
            version: Some((0, 10, 0)),
            pmatch_turn: true,
            media_cache: false,
            fallback: false,
            unverified: false,
        },
    };
    let ready = Ready {
        slots,
        max_context: 4096,
        info: BTreeMap::new(),
        capabilities: None,
    };
    Task::new(
        links,
        &ready,
        false,
        Arc::new(|_, _| Box::new(ByteSink::new())),
        Arc::new(AtomicU64::new(0)),
        SilenceBounds::production(),
        generation,
    )
}

/// The cell of this generation: what `reset_for_spawn` does to it WITHOUT the BUILD.json disk
/// read - the generation store AND the aggregator swap. `metrics_for` reads the AGGREGATOR's
/// own generation, so the `metrics` cell must be live at GEN too, not just the counter: an
/// ending's or not-sent write under GEN looks its aggregator up by that number, and only a
/// matching live cell lets such a write land (P23 re-adds the not-sent figures and expects the
/// test to see them land).
fn cell_of_generation() -> Tm9Cell {
    cell_at(GEN)
}

/// [`cell_of_generation`] for any generation - the respawn's half of the window: the cell of
/// `GEN_LIVE` is what a task of `GEN` finds when its guarded write runs after the respawn, and
/// `metrics_for(GEN)` answers nothing for it.
fn cell_at(generation: u64) -> Tm9Cell {
    let tm9 = new_cell();
    tm9.generation.store(generation, Ordering::SeqCst);
    tm9.metrics.send_replace((generation, Arc::new(MetricsAgg::new())));
    tm9
}

/// A tokens-prompt request of `ids` and the stream its consumer holds: the caller keeps the stream
/// (a dropped consumer would raise the leaving bit the endings read).
fn request_of(ids: Vec<u32>) -> (crate::generate::GenStream, SessionRequest) {
    let (stream, producer) = channel();
    (
        stream,
        SessionRequest {
            request: GenRequest {
                input: Prompt::Tokens(ids),
                ..GenRequest::text(String::new(), 5)
            },
            producer,
            embeddings: None,
        },
    )
}

/// The refusal over closed control lines ([`Task::ctl_job`]'s `ctl_closed` arm) adds NO
/// figures: Python restarts the engine in `ensure_loaded` before the request is sent, or
/// clears `busy` on a failed restart (`basalt @ 0db0a4faa serve/service.py` 1882-1884), so
/// the `finally` (2282-2309) never runs for this ending here; the death-between race cannot
/// be told apart at this site, and a retry on the new session would count the prompt twice.
/// The request still ends with the not-sent `Died`, and no live count moved (no core ran).
#[tokio::test]
async fn the_not_sent_refusal_over_closed_lines_adds_no_figures() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    task.ctl_closed = true;
    let (mut stream, producer) = channel();
    let request = SessionRequest {
        request: GenRequest {
            input: Prompt::Tokens(vec![97, 98, 99]),
            ..GenRequest::text(String::new(), 5)
        },
        producer,
        embeddings: None,
    };
    task.ctl_job(SessionJob::Request(Box::new(request))).await;
    let end = stream.next().await;
    assert!(
        matches!(end, Some(GenEvent::Error(_))),
        "the refusal terminal is the not-sent death: {end:?}"
    );
    let metrics = tm9.metrics_snapshot();
    assert_eq!(
        metrics.prompt_tokens_total, 0,
        "the refusal adds no prompt figure: Python restarts the engine here (service.py 1882-1884) or clears busy, and a retry on the new session would count twice"
    );
    assert_eq!(metrics.generated_tokens_total, 0, "nothing was written");
    assert_eq!(
        metrics.requests_processing, 0,
        "the request never started: no live count moved"
    );
}

/// The request drained at the task's exit ([`Task::drain_requests`]) adds NO figures: it
/// never reached the task, so Python never set `busy` for it
/// (`basalt @ 0db0a4faa serve/service.py` 1852 comes after the 1826 fifo acquire), and its
/// `finally` (2282-2309) has nothing to add. It still ends with the not-sent `Died`.
#[tokio::test]
async fn the_drained_request_of_an_ended_task_adds_no_figures() {
    let tm9 = cell_of_generation();
    let (tx, mut rx) = mpsc::unbounded_channel();
    let (mut stream, producer) = channel();
    let request = SessionRequest {
        request: GenRequest {
            input: Prompt::Tokens(vec![113]),
            ..GenRequest::text(String::new(), 300)
        },
        producer,
        embeddings: None,
    };
    // The receiver `rx` is alive until `drain_requests` takes it, so the send
    // cannot fail; the assertions below catch a lost request.
    let _ = tx.send(SessionJob::Request(Box::new(request)));
    Task::drain_requests(&mut rx);
    let end = stream.next().await;
    assert!(
        matches!(end, Some(GenEvent::Error(_))),
        "the drained request's terminal is the not-sent death: {end:?}"
    );
    let metrics = tm9.metrics_snapshot();
    assert_eq!(
        metrics.prompt_tokens_total, 0,
        "the drained request was never taken: busy was never set (service.py 1852 after the 1826 acquire), so no figure lands"
    );
    assert_eq!(metrics.generated_tokens_total, 0, "nothing was written");
    assert_eq!(
        metrics.requests_processing, 0,
        "the request never started: no live count moved"
    );
}

/// TM9 round 6, item 1a - the guard on the LIVE COUNT write (`session_run_steps.rs` 183's
/// `if let Some(metrics) = self.tm9.metrics_for(self.generation)` before `request_started`): a task
/// of generation `GEN` that takes a request AFTER the respawn moved the cell to `GEN_LIVE` starts
/// no request on the new process - Python's `if self.proc is proc`
/// (`basalt @ 0db0a4faa serve/engine/process.py` 525) skips the write, and the swapped aggregator
/// (`Tm9::reset_for_spawn`) is what makes the skip atomic with the respawn: there is no window in
/// which the old task's `metrics_for(GEN)` still answers the aggregator the new process reads.
///
/// The last two asserts are the site's positive control: the task of the LIVE generation that
/// takes a request IS counted (its `requests_processing` is 1) and its ending lands its own prompt.
/// So the stale asserts fail only when the STALE write lands, never because the site went dead -
/// and every request the test starts ends before its task drops (the `RequestSide` drop backstop,
/// TM9 round 3 item 6).
#[tokio::test]
async fn a_task_of_a_stale_generation_starts_no_request_on_the_new_process() {
    let tm9 = cell_at(GEN_LIVE);
    // The old generation's task takes a request now that the cell belongs to the new one.
    let mut stale = task_of_gen(&tm9, GEN, 0);
    let (mut stale_stream, stale_request) = request_of(vec![97, 98, 99]);
    stale.ctl_job(SessionJob::Request(Box::new(stale_request))).await;
    let metrics = tm9.metrics_snapshot();
    assert_eq!(
        metrics.requests_processing, 0,
        "the old task's request_started lands on no aggregator: the new process does not run a request it never took"
    );
    assert_eq!(metrics.prompt_tokens_total, 0, "no figures either");
    assert_eq!(metrics.prefix_cache_hit_tokens_total, Some(0), "no hits either");
    assert_eq!(metrics.generated_tokens_total, 0, "nothing was written");
    // The request ends over the engine's EOF: its ending is guarded the same way, so it adds
    // nothing - and the request side is spent, which is what lets the task drop quietly.
    stale.step(0, Input::Eof).await;
    let end = after_counted(&mut stale_stream).await;
    assert!(
        matches!(end, Some(GenEvent::Error(_))),
        "the old task's request still ends with the not-sent death: {end:?}"
    );
    let metrics = tm9.metrics_snapshot();
    assert_eq!(
        metrics.requests_processing, 0,
        "the guarded ending adds nothing back and decrements nothing (the count cannot go below the new process's own)"
    );
    assert_eq!(metrics.prompt_tokens_total, 0, "the stale ending adds no prompt");
    // The control: the SAME site on the task of the live generation counts its request.
    let mut live = task_of_gen(&tm9, GEN_LIVE, 0);
    let (mut live_stream, live_request) = request_of(vec![97, 98, 99]);
    live.ctl_job(SessionJob::Request(Box::new(live_request))).await;
    assert_eq!(
        tm9.metrics_snapshot().requests_processing,
        1,
        "the live generation's own request_started lands: the site is alive"
    );
    live.step(0, Input::Eof).await;
    let end = after_counted(&mut live_stream).await;
    assert!(
        matches!(end, Some(GenEvent::Error(_))),
        "the live request ends with the not-sent death too: {end:?}"
    );
    let metrics = tm9.metrics_snapshot();
    assert_eq!(
        metrics.prompt_tokens_total, 3,
        "the live generation's own ending lands its whole prompt (no DONE, service.py 2286-2288)"
    );
    assert_eq!(metrics.requests_processing, 0, "and its live count goes back down");
}

/// TM9 round 6, item 1b - the guard on the BOARD MIRROR (`session_run_steps.rs` 250's
/// `if let Some(metrics) = self.tm9.metrics_for(self.generation)` before `note_queue`): the board of
/// a task whose generation the respawn superseded never lands on the new process's counters.
///
/// The observable is `requests_processing` alone - it is the only figure the mirrored depth and
/// slot count feed (`MetricsAgg::snapshot`, Python's `slots.active`,
/// `basalt @ 0db0a4faa serve/service.py` 1078-1087): the active count is the started requests
/// minus the waiting ones, CAPPED at `max(1, total)`. So a stale mirror is caught through the cap:
/// the live process runs two requests on a four-slot engine (active 2), while the old generation's
/// board has ONE slot - a mirror that landed would cap the new process's active count at 1.
///
/// The first two asserts are the mirror's positive control: without a mirror the count is capped at
/// `max(1, 0)` = 1, and the LIVE task's own `step` lifts it to 2. Every request ends before the
/// task drops, and the live endings' figures are asserted too.
#[tokio::test]
async fn a_task_of_a_stale_generation_mirrors_no_board_on_the_new_process() {
    let tm9 = cell_at(GEN_LIVE);
    // The live process's task: a four-slot engine, two requests taken (the live count follows
    // requests, so the aggregator holds two started requests).
    let mut live = task_of_gen(&tm9, GEN_LIVE, 4);
    let (_first_stream, first) = request_of(vec![97, 98, 99]);
    let (_second_stream, second) = request_of(vec![100, 101, 102]);
    live.ctl_job(SessionJob::Request(Box::new(first))).await;
    live.ctl_job(SessionJob::Request(Box::new(second))).await;
    assert_eq!(
        tm9.metrics_snapshot().requests_processing,
        1,
        "before any board mirror the count is capped at max(1, total) = 1 (service.py 1084-1087)"
    );
    // The live board mirrors: 2 started, 0 waiting, 4 slots -> active 2.
    live.step(0, Input::Tick).await;
    assert_eq!(
        tm9.metrics_snapshot().requests_processing,
        2,
        "the live task's own note_queue lands: two live requests on a four-slot engine"
    );
    // The old generation's task steps over its own board - ONE slot. Nothing may move.
    let mut stale = task_of_gen(&tm9, GEN, 1);
    stale.step(0, Input::Tick).await;
    let metrics = tm9.metrics_snapshot();
    assert_eq!(
        metrics.requests_processing, 2,
        "the stale board never caps the new process's active count: a mirror that landed would read 1"
    );
    assert_eq!(metrics.prompt_tokens_total, 0, "the stale step adds no figures");
    assert_eq!(metrics.prefix_cache_hit_tokens_total, Some(0), "no hits");
    assert_eq!(metrics.generated_tokens_total, 0, "no writes");
    // The live endings land - the mirror's control is not bought by a dead guard.
    live.step(0, Input::Eof).await;
    live.step(1, Input::Eof).await;
    let metrics = tm9.metrics_snapshot();
    assert_eq!(
        metrics.prompt_tokens_total, 6,
        "the live process's two endings land their own prompts (3 ids each, no DONE)"
    );
    assert_eq!(metrics.requests_processing, 0, "and its live count is back to none");
}

/// A stream's first event after the request's own `Counted` (TG1b-2: a solo token prompt is
/// counted when its task starts it, before any other event).
async fn after_counted(stream: &mut crate::generate::GenStream) -> Option<GenEvent> {
    match stream.next().await {
        Some(GenEvent::Counted { .. }) => stream.next().await,
        other => other,
    }
}

// ---------------------------------------------------------------------------------------------
// MV1b part 2 fix 1: the media book's admissions, the encode's alive semantics and the
// exit sweep - the unit side of `session_run_media`'s rework. Each pins a rule the
// end-to-end media tests (tests/basalt_mv1b_media.rs, tests/basalt_mv1b_enc.rs) drive
// through the fake engine: the resolved request re-enters the SAME admission a text
// request takes, a retired engine refuses encode jobs with the alive refusal, and
// every way out of a resolved request's queue unlinks its combined file.
// ---------------------------------------------------------------------------------------------

use crate::basalt::backend::lines::RoutedLine;
use crate::basalt::backend::reader::Dest;
use crate::basalt::backend::session_task::{EncodeOutcome, SideCommand, SideKind, SideOutcome};
use crate::basalt::session::Now;
use crate::outcome::EngineError;
use std::time::Duration;
use tokio::sync::oneshot;

/// A scratch `.sve` under the temp dir - the shape the media pipeline's combined
/// file has, so the unlink assertions read on the real path.
#[allow(clippy::expect_used)] // tools/lint-allows.toml: the scratch file is this test's own
fn scratch_sve(tag: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("basalt-mv1b-fix1-{tag}-{}.sve", std::process::id()));
    std::fs::write(&path, b"sve").expect("the scratch file writes under the temp dir");
    path
}

/// One encode command of one owed reply with a bound far off: what the queue
/// and the retire paths below hold.
fn enc_command(line: &str, reply: oneshot::Sender<EncodeOutcome>) -> EncodeCommand {
    EncodeCommand {
        line: line.to_string(),
        what: "image".to_string(),
        replies: 1,
        timeout: Duration::from_secs(30),
        reply,
    }
}

/// A resolved media request over a command in flight is the retryable `Busy` -
/// no `GENI` ever starts over a `VRAM`/`SLEEP`/`WAKE` answer - and its combined
/// file goes with the refusal (service.py 1481-1485's unlink). Python holds this
/// request on the FIFO before `busy=True` (service.py 1826, 1852): the `Busy` is
/// the client's to retry, and the cache makes the retry pipe-free.
#[tokio::test]
async fn a_resolved_request_over_a_command_in_flight_is_busy_and_loses_its_file() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    // A command in flight: the lines are its reply, its bound far off.
    let (reply_tx, mut reply_rx) = oneshot::channel();
    task.ctl_pending = Some(PendingCtl {
        what: "VRAM".to_string(),
        deadline: Now(task.now().0 + Duration::from_secs(60)),
        reply: reply_tx,
    });
    let path = scratch_sve("busy");
    let (mut stream, producer) = channel();
    task.ctl_job(SessionJob::Request(Box::new(SessionRequest {
        request: GenRequest {
            input: Prompt::Tokens(vec![1, 2, 3]),
            ..GenRequest::text(String::new(), 5)
        },
        producer,
        embeddings: Some(path.clone()),
    })))
    .await;
    match stream.next().await {
        Some(GenEvent::Error(EngineError::Busy)) => {}
        other => panic!("a resolved request over a command in flight is the Busy, got {other:?}"),
    }
    assert!(
        !path.exists(),
        "the refusal unlinked the combined file: {}",
        path.display()
    );
    assert!(
        reply_rx.try_recv().is_err(),
        "the command's own answer is untouched by the refusal"
    );
    let _ = std::fs::remove_file(&path);
}

/// Fix 1: a RETIRED engine (an encode or command timeout - Python's `_retire`
/// sets `ended`, P921, before the kill) refuses a new encode job at the door
/// with the alive refusal and drains the jobs still waiting with it - never a
/// write to the dead pipe ("the {what} command failed"), never the not-sent
/// text (`_encode`'s first line is the `alive()` check, P931-932).
#[tokio::test]
async fn the_retired_engine_refuses_and_drains_the_encode_jobs() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    task.retired = true;
    // A job at the door: refused at once, nothing queued.
    let (reply, mut answered) = oneshot::channel();
    task.enc_job(enc_command("ENC /img /out", reply)).await;
    match answered.try_recv() {
        Ok(EncodeOutcome::Dead(note)) => assert_eq!(note, "the engine is not running"),
        other => panic!("the retired engine's alive refusal, got {other:?}"),
    }
    // Jobs already waiting: the drain answers each with it.
    let (reply1, answered1) = oneshot::channel();
    let (reply2, answered2) = oneshot::channel();
    task.enc_q.push_back(enc_command("ENC /a /b", reply1));
    task.enc_q.push_back(EncodeCommand {
        what: "video".to_string(),
        ..enc_command("ENCV /v /o", reply2)
    });
    task.pump_enc().await;
    for mut answered in [answered1, answered2] {
        match answered.try_recv() {
            Ok(EncodeOutcome::Dead(note)) => assert_eq!(note, "the engine is not running"),
            other => panic!("the drain answers the alive refusal, got {other:?}"),
        }
    }
    assert!(task.enc_q.is_empty(), "the drain took every waiting job");
    assert!(task.enc_pending.is_none(), "no job was written to the dead pipe");
}

/// Fix 1: the encode replies' EOF - the in-flight job answers the engine's
/// death ("the engine ended", P952-953) and the jobs still waiting answer the
/// alive refusal, not the not-sent text; the EOF also retires the engine, so a
/// job submitted between the EOF and the task's end owes the refusal at once.
#[test]
fn the_encode_eof_answers_the_pending_and_drains_the_queued() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    let (reply, mut answered) = oneshot::channel();
    task.enc_pending = Some(PendingEnc {
        what: "image".to_string(),
        replies: 1,
        got: Vec::new(),
        deadline: Now(Duration::from_secs(60)),
        reply,
    });
    let (reply2, mut answered2) = oneshot::channel();
    task.enc_q.push_back(enc_command("ENC /a /b", reply2));
    task.enc_eof();
    match answered.try_recv() {
        Ok(EncodeOutcome::Dead(note)) => assert_eq!(note, "the engine ended"),
        other => panic!("the in-flight job answers the engine's end, got {other:?}"),
    }
    match answered2.try_recv() {
        Ok(EncodeOutcome::Dead(note)) => assert_eq!(note, "the engine is not running"),
        other => panic!("the queued job answers the alive refusal, got {other:?}"),
    }
    assert!(task.retired, "the EOF retires the engine for the jobs that follow");
}

/// Fix 1: a late reply of a retired engine finds no job in flight and is
/// dropped - the pipe stays clean for the next command (the FIFO kept Python's
/// out, P919-929: "a late reply leaves the command stream unsafe to reuse"); a
/// job in flight is answered as ever.
#[test]
fn a_late_reply_finds_no_job_and_is_dropped() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    let late = RoutedLine {
        text: "ENC OK 7 2 2 5".to_string(),
        dest: Dest::Enc,
    };
    // No job in flight: the retired engine's reply is dropped, never a panic.
    task.enc_event(&late);
    // A job in flight: the same line answers it as ever.
    let (reply, mut answered) = oneshot::channel();
    task.enc_pending = Some(PendingEnc {
        what: "image".to_string(),
        replies: 1,
        got: Vec::new(),
        deadline: Now(Duration::from_secs(60)),
        reply,
    });
    task.enc_event(&late);
    match answered.try_recv() {
        Ok(EncodeOutcome::Lines(lines)) => assert_eq!(lines, vec!["OK 7 2 2 5".to_string()]),
        other => panic!("the job in flight is answered as ever, got {other:?}"),
    }
}

/// Fix 1: the loop's exit sweep - a resolved media answer queued in the event
/// channel when the loop ends owes its combined file the unlink, as every
/// other way out does (service.py 1481-1485's `prepare` unlink covers every
/// failure path). An `Err` answer owes nothing: it never made a file.
#[test]
#[allow(clippy::expect_used)] // tools/lint-allows.toml: the test's own sends; tests may expect
fn the_exit_sweep_unlinks_a_queued_media_answer() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let path = scratch_sve("sweep");
    let other = scratch_sve("sweep-err");
    tx.send(Event::Media(
        1,
        MediaOutcome::Resolved(Box::new(crate::basalt::backend::session_run::ResolvedMedia {
            request: GenRequest::text(String::new(), 1),
            path: path.clone(),
        })),
    ))
    .expect("the send lands");
    tx.send(Event::Media(2, MediaOutcome::Err(EngineError::Busy)))
        .expect("the send lands");
    drop(tx);
    drain_queued_media(&mut rx);
    assert!(
        !path.exists(),
        "the sweep unlinked the queued answer's file: {}",
        path.display()
    );
    assert!(
        other.exists(),
        "the sweep only ever unlinks; an `Err` answer owes nothing"
    );
    let _ = std::fs::remove_file(&other);
}

/// Fix 2 (item 4, the send-vs-close leak): the sweep CLOSES the receiver
/// first, so a pipeline's send that would have landed after the last
/// `try_recv` now FAILS - and the sender's orphan arm (`park_media`) unlinks
/// its own file. Every send either lands in the channel (the sweep takes it)
/// or fails (the sender unlinks): the two never both miss.
#[test]
#[allow(clippy::expect_used)] // tools/lint-allows.toml: the test's own sends; tests may expect
fn the_exit_sweep_closes_the_receiver_so_late_sends_fail() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let path = scratch_sve("sweep-close");
    let late = scratch_sve("sweep-close-late");
    tx.send(Event::Media(
        1,
        MediaOutcome::Resolved(Box::new(crate::basalt::backend::session_run::ResolvedMedia {
            request: GenRequest::text(String::new(), 1),
            path: path.clone(),
        })),
    ))
    .expect("the send lands");
    drain_queued_media(&mut rx);
    assert!(!path.exists(), "the sweep unlinked the queued answer");
    // The receiver is closed by the sweep: the next send fails.
    match tx.send(Event::Media(
        2,
        MediaOutcome::Resolved(Box::new(crate::basalt::backend::session_run::ResolvedMedia {
            request: GenRequest::text(String::new(), 1),
            path: late.clone(),
        })),
    )) {
        Ok(()) => panic!("the sweep closed the receiver; the send must fail"),
        Err(_) => {
            // The sender owns the unlink from here (park_media's orphan arm).
            assert!(late.exists(), "the sender holds the file until it unlinks");
        }
    }
    let _ = std::fs::remove_file(&late);
}

/// Fix 2 (item 2): a failed write to the door retires the engine and drains
/// the encode queue AT ONCE - the job whose write failed owes its own death
/// (`the {what} command failed`), and every job still waiting owes the ALIVE
/// refusal, not another write to the dead pipe (Python's `_vram_command`
/// `except EngineDied: self._retire(...)` P841-843, and the next `_encode`'s
/// `alive()` refusal P931-932). The task's door has no receiver (`task_of`
/// drops it), so every write fails - exactly the dead-pipe shape.
#[tokio::test]
async fn a_failed_write_retires_the_engine_and_drains_the_queue() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    let (reply1, mut got1) = oneshot::channel();
    let (reply2, mut got2) = oneshot::channel();
    task.enc_q.push_back(EncodeCommand {
        line: "ENC a.img a.out".to_string(),
        what: "image".to_string(),
        replies: 1,
        timeout: Duration::from_secs(60),
        reply: reply1,
    });
    task.enc_q.push_back(EncodeCommand {
        line: "ENC b.img b.out".to_string(),
        what: "image".to_string(),
        replies: 1,
        timeout: Duration::from_secs(60),
        reply: reply2,
    });
    task.pump_enc().await;
    match got1.try_recv() {
        Ok(EncodeOutcome::Dead(note)) => {
            assert_eq!(
                note, "the image command failed",
                "the failed write's own job owes its death"
            );
        }
        other => panic!("the job whose write failed owes its own death, got {other:?}"),
    }
    match got2.try_recv() {
        Ok(EncodeOutcome::Dead(note)) => {
            assert_eq!(
                note, "the engine is not running",
                "the queued jobs owe the alive refusal at once"
            );
        }
        other => panic!("the queued job owes the alive refusal, got {other:?}"),
    }
    assert!(task.retired, "the failed write retires the engine");
    assert!(task.enc_q.is_empty(), "the queue is drained");
}

/// Fix 2 (items 1 and 3): a retired engine refuses admission everywhere at
/// once - a request arriving over it is `NOT_SENT` with its combined file
/// unlinked, a control command owes the alive refusal, and a request already
/// waiting in the solo queue is not started over the dead door.
#[tokio::test]
async fn a_retired_engine_refuses_admission_everywhere() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    // 1. A request arriving over a retired engine: NOT_SENT, file unlinked.
    task.retired = true;
    let path = scratch_sve("retired-ctl");
    let (mut stream, mut request) = request_of(vec![1, 2, 3]);
    request.embeddings = Some(path.clone());
    task.ctl_job(SessionJob::Request(Box::new(request))).await;
    match stream.next().await {
        Some(GenEvent::Error(EngineError::Died { note })) => {
            assert_eq!(note, crate::basalt::backend::session_task::NOT_SENT);
        }
        other => panic!("a request over a retired engine is the not-sent death, got {other:?}"),
    }
    assert!(!path.exists(), "the refusal unlinked the combined file");
    // 2. A control command over a retired engine: the alive refusal.
    assert_retired_alive_refusal(&mut task, "a retired engine is not alive").await;
    // 3. A request arriving over a retired engine through `add` (fix 2 item
    // 1's own guard): the not-sent death, the combined file unlinked.
    let mut task = task_of(&tm9);
    task.retired = true;
    let path = scratch_sve("retired-add");
    let (mut stream, mut request) = request_of(vec![4, 5, 6]);
    request.embeddings = Some(path.clone());
    task.add(request).await;
    match stream.next().await {
        Some(GenEvent::Error(EngineError::Died { note })) => {
            assert_eq!(note, crate::basalt::backend::session_task::NOT_SENT);
        }
        other => panic!("a request arriving over a retired engine is the not-sent death, got {other:?}"),
    }
    assert!(!path.exists(), "the refusal unlinked the combined file");
    // 4. A request already waiting in the solo queue (queued before the
    // retire): not started over the dead door.
    let (_stream, queued) = request_of(vec![7, 8, 9]);
    task.solo_q.push_back(queued);
    task.pump_solo().await;
    assert!(
        task.cores.iter().all(Option::is_none),
        "no core starts over a retired engine"
    );
    assert_eq!(task.solo_q.len(), 1, "the queued request waits");
}

/// A core that never wakes and never finishes - the Busy state's "live work"
/// without a running request (fix 3: the retired-vs-Busy ordering test needs a
/// slot the core table reports as taken).
struct IdleCore;

impl crate::basalt::session::Core for IdleCore {
    fn step(
        &mut self,
        _now: Now,
        _input: Input,
        _board: &mut crate::basalt::session::SlotBoard,
        _out: &mut Vec<crate::basalt::session::Output>,
    ) {
    }
    fn deadline(&self) -> Option<Now> {
        None
    }
    fn finished(&self) -> bool {
        false
    }
}

/// One `VRAM` command to a retired `task`, answered with the alive refusal:
/// `Dead("the engine is not running")`, never the retryable `Busy`. Shared by the
/// two busy states the fix-3 ordering test puts a retired engine in (a queued solo
/// request, a live core) - the shape is identical, only the state differs.
async fn assert_retired_alive_refusal(task: &mut Task, scenario: &str) {
    let (reply, mut got) = oneshot::channel();
    task.ctl_take(crate::basalt::backend::session_task::CtlCommand {
        line: "VRAM 512".to_string(),
        timeout: Duration::from_secs(1),
        reply,
    })
    .await;
    match got.try_recv() {
        Ok(crate::basalt::backend::session_task::CtlOutcome::Dead(note)) => {
            assert_eq!(note, "the engine is not running", "{scenario} owes the alive refusal");
        }
        other => panic!("a retired engine owes the alive refusal, got {other:?}"),
    }
}

/// Fix 3 (DS): a retired engine answers the alive refusal AHEAD of the Busy one.
/// A `VRAM`/`SLEEP`/`WAKE` over a retired engine that still holds a queued solo
/// request or a live core must get `Dead("the engine is not running")` - not the
/// retryable `Busy` the router would spin on until the EOF drains the dead queue.
/// `alive` is the engine's own state, answered first, whatever the queue holds.
#[tokio::test]
async fn a_retired_engine_answers_the_alive_refusal_ahead_of_busy() {
    let tm9 = cell_of_generation();
    // 1. Retired + a request queued in the solo queue: the alive refusal, not Busy.
    let mut task = task_of(&tm9);
    task.retired = true;
    let (_stream, queued) = request_of(vec![1, 2, 3]);
    task.solo_q.push_back(queued);
    assert_retired_alive_refusal(&mut task, "retired + a queued solo request").await;
    // 2. Retired + a live core: the alive refusal, not Busy.
    let mut task = task_of(&tm9);
    task.retired = true;
    task.cores.push(Some(Live {
        core: Box::new(IdleCore),
        req: None,
    }));
    assert_retired_alive_refusal(&mut task, "retired + a live core").await;
}

/// Fix 3 (LOW): `add`'s admission guard checks `ctl_closed` beside `retired`, so
/// a DIRECT `add` over closed control lines (the engine not yet retired) owes
/// the not-sent death and the combined file's unlink - not a start. `ctl_job`
/// refuses on `ctl_closed || retired` before it ever reaches `add`; this keeps
/// `add` honest for every other caller.
#[tokio::test]
async fn a_direct_add_over_closed_lines_owes_the_not_sent_death() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    // Closed control lines, NOT retired: the guard must still refuse.
    task.ctl_closed = true;
    let path = scratch_sve("closed-add");
    let (mut stream, mut request) = request_of(vec![1, 2, 3]);
    request.embeddings = Some(path.clone());
    task.add(request).await;
    match stream.next().await {
        Some(GenEvent::Error(EngineError::Died { note })) => {
            assert_eq!(note, crate::basalt::backend::session_task::NOT_SENT);
        }
        other => panic!("a direct add over closed lines is the not-sent death, got {other:?}"),
    }
    assert!(!path.exists(), "the refusal unlinked the combined file");
    assert!(
        task.cores.iter().all(Option::is_none),
        "no core started over closed lines"
    );
}

/// Fix 2 (item 1): a request arriving while an encode is IN FLIGHT is queued,
/// never started beside it - Python's FIFO gives the encode its turn (its
/// caller holds the FIFO across `_encode`, process.py 934-940). When the
/// encode ends, the queued request is the next to run.
#[tokio::test]
async fn a_request_arriving_over_an_in_flight_encode_is_queued() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    // An encode in flight: the door is dead, but the guard is what's tested.
    let (reply, _rx) = oneshot::channel();
    task.enc_pending = Some(PendingEnc {
        what: "image".to_string(),
        replies: 1,
        got: Vec::new(),
        deadline: Now(Duration::from_secs(60)),
        reply,
    });
    let (_stream, queued) = request_of(vec![7, 8, 9]);
    task.add(queued).await;
    assert!(
        task.cores.iter().all(Option::is_none),
        "no core starts beside an in-flight encode"
    );
    assert_eq!(task.solo_q.len(), 1, "the request waits in the solo queue");
    // That the queued request RUNS once the encode is done is the e2e's proof
    // (`a_request_arriving_over_an_in_flight_encode_waits_for_it`); starting it
    // here would leave a live request without its ending recorded for the
    // backstop to fail on.
}

// ---------------------------------------------------------------------------------------------
// EU6 item C carry through the backend glue: a pass that ends in a slot stamps
// `req.last_slot` (session_run_passes.rs `finish`), and the next pass's spec
// takes it in `start_next_pass` (finished core) and in `move_next_pass`
// (draining core). The new core is a real BatchCore, so `Core::last_slot` on it
// is exactly the stamp its pick will be resolved from.
// ---------------------------------------------------------------------------------------------

struct StampCore {
    stamp: Option<SlotStamp>,
    finished_after_first: bool,
    steps: usize,
    finished: bool,
}

impl Core for StampCore {
    fn step(
        &mut self,
        _now: Now,
        _input: Input,
        _board: &mut crate::basalt::session::SlotBoard,
        out: &mut Vec<Output>,
    ) {
        self.steps += 1;
        if self.steps == 1 {
            if self.finished_after_first {
                self.finished = true;
            }
            out.push(Output::End(End::Done {
                last: Last {
                    finish: Some("length".to_string()),
                    ..Default::default()
                },
            }));
        } else {
            self.finished = true;
        }
    }

    fn deadline(&self) -> Option<Now> {
        None
    }

    fn finished(&self) -> bool {
        self.finished
    }

    fn last_slot(&self) -> Option<SlotStamp> {
        self.stamp
    }
}

struct NextOnceSink {
    body: ByteSink,
    asked: usize,
}

impl TokenSink for NextOnceSink {
    fn push(&mut self, id: u32, logprobs: Option<crate::basalt::wire::Logprobs>) -> Delta {
        self.body.push(id, logprobs)
    }

    fn next_pass(&mut self, _engine: FinishReason) -> Option<PassWords> {
        self.asked += 1;
        if self.asked > 1 {
            return None;
        }
        Some(PassWords {
            prompt: Some(vec![1, 2, 3]),
            cap: 3,
            ban_ids: Vec::new(),
            reply_at: None,
            grammar_at: None,
        })
    }

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        self.body.finish(engine)
    }
}

/// One batched task (4 slots) holding one live fake core whose first step ends
/// the pass with `stamp`; the sink asks for exactly one next pass. The stream
/// must stay alive: a dropped consumer reads as `consumer_left` and the pass
/// end takes the cancelled-between arm instead of starting the next pass.
fn stamped_live(task: &mut Task, stamp: SlotStamp, finished_after_first: bool) -> (usize, crate::generate::GenStream) {
    let (stream, producer) = channel();
    let req = RequestSide {
        sink: Box::new(NextOnceSink {
            body: ByteSink::new(),
            asked: 0,
        }),
        producer,
        stop_delivered: 0,
        bound: Bound::Over,
        stalled: false,
        stops: SinkStops::default(),
        request: GenRequest {
            input: Prompt::Tokens(vec![97]),
            ..GenRequest::text(String::new(), 5)
        },
        own: None,
        embeddings: None,
        passes: crate::basalt::backend::session_run_live::PassTally::default(),
        tm9: task.tm9.clone(),
        generation: task.generation,
        delivered: 0,
        last_done: None,
        ending: false,
        next: None,
        last_slot: None,
        parked: None,
        sent: crate::basalt::backend::session_run_live::RequestOnce::default(),
        counted_n: None,
        read_ms: None,
        reused_raw: None,
        prefill_done: None,
        pass_tokens: 0,
        win_done: (0, 0),
        win_run: (0, 0),
    };
    task.cores.push(Some(Live {
        core: Box::new(StampCore {
            stamp: Some(stamp),
            finished_after_first,
            steps: 0,
            finished: false,
        }),
        req: Some(req),
    }));
    (task.cores.len() - 1, stream)
}

#[tokio::test]
async fn second_pass_via_start_next_pass_receives_first_pass_stamp() {
    let tm9 = cell_of_generation();
    let mut task = task_of_gen(&tm9, GEN, 4);
    let stamp = SlotStamp {
        slot: 2,
        gen: i64::try_from(GEN).unwrap_or(i64::MAX),
        epoch: 3,
    };
    let (id, _stream) = stamped_live(&mut task, stamp, true);
    task.step(id, Input::Tick).await;
    let Some(live) = task.cores[id].as_ref() else {
        panic!("the next pass replaced the core");
    };
    assert_eq!(
        live.core.last_slot(),
        Some(stamp),
        "start_next_pass carried the first pass's stamp into the new core"
    );
    assert!(live.req.is_some(), "the request side stays with the new core");
    // End the second pass cleanly so the RequestSide drop backstop sees its ending.
    task.step(id, Input::Eof).await;
}

#[tokio::test]
async fn second_pass_via_move_next_pass_receives_first_pass_stamp() {
    let tm9 = cell_of_generation();
    let mut task = task_of_gen(&tm9, GEN, 4);
    let stamp = SlotStamp {
        slot: 1,
        gen: i64::try_from(GEN).unwrap_or(i64::MAX),
        epoch: 2,
    };
    let (old, _stream) = stamped_live(&mut task, stamp, false);
    task.step(old, Input::Tick).await;
    // The old core still drains: its request side moved to a new place.
    assert!(task.cores[old].is_some(), "the draining core is kept");
    assert!(
        task.cores[old].as_ref().is_some_and(|live| live.req.is_none()),
        "the request side left the draining core"
    );
    let Some(new_id) = task
        .cores
        .iter()
        .position(|live| live.as_ref().is_some_and(|l| l.req.is_some()))
    else {
        panic!("a new core took the request side");
    };
    assert_ne!(new_id, old, "move_next_pass takes a new place");
    assert_eq!(
        task.cores[new_id].as_ref().map(|live| live.core.last_slot()),
        Some(Some(stamp)),
        "move_next_pass carried the first pass's stamp into the new core"
    );
    task.step(new_id, Input::Eof).await;
    task.step(old, Input::Tick).await;
    assert!(task.cores.iter().all(Option::is_none), "both cores dropped");
}

fn fake_side_door(task: &mut Task) -> (std::sync::mpsc::Receiver<Vec<u8>>, std::thread::JoinHandle<()>) {
    let (door, commands) = std::sync::mpsc::channel();
    let (written, bytes) = std::sync::mpsc::channel();
    task.door = door;
    let pipe = std::thread::spawn(move || {
        while let Ok(command) = commands.recv() {
            if let crate::basalt::backend::owner::Command::WriteLine { bytes, reply } = command {
                let _ = written.send(bytes);
                let _ = reply.send(true);
            }
        }
    });
    (bytes, pipe)
}

fn side_command(line: &str, reply: oneshot::Sender<SideOutcome>) -> SideCommand {
    SideCommand {
        kind: SideKind::Cache,
        line: line.to_string(),
        reply,
    }
}

fn cache_line(text: &str) -> RoutedLine {
    RoutedLine {
        text: text.to_string(),
        dest: Dest::Cache,
    }
}

fn trace_command(line: &str, reply: oneshot::Sender<SideOutcome>) -> SideCommand {
    SideCommand {
        kind: SideKind::Trace,
        line: line.to_string(),
        reply,
    }
}

fn trace_line(text: &str) -> RoutedLine {
    RoutedLine {
        text: text.to_string(),
        dest: Dest::Trace,
    }
}

fn expect_written(received: &std::sync::mpsc::Receiver<Vec<u8>>, expected: &[u8]) {
    match received.try_recv() {
        Ok(bytes) => assert_eq!(bytes.as_slice(), expected),
        Err(error) => panic!("the side command was not written at once: {error:?}"),
    }
}

struct SideCore {
    replies: std::sync::mpsc::Sender<String>,
    is_finished: bool,
}

impl Core for SideCore {
    fn step(&mut self, _now: Now, input: Input, _board: &mut crate::basalt::session::SlotBoard, out: &mut Vec<Output>) {
        let Input::Slot(crate::basalt::wire::EngineLine::Other(text)) = input else {
            return;
        };
        let _ = self.replies.send(text.clone());
        if text == "finish" {
            out.push(Output::End(End::Done {
                last: Last {
                    finish: Some("length".to_string()),
                    ..Default::default()
                },
            }));
            self.is_finished = true;
        }
    }

    fn deadline(&self) -> Option<Now> {
        None
    }

    fn finished(&self) -> bool {
        self.is_finished
    }
}

fn side_live(task: &mut Task, replies: std::sync::mpsc::Sender<String>) -> (usize, crate::generate::GenStream) {
    let (id, stream) = stamped_live(
        task,
        SlotStamp {
            slot: 0,
            gen: i64::try_from(GEN).unwrap_or(i64::MAX),
            epoch: 0,
        },
        false,
    );
    let Some(live) = task.cores[id].as_mut() else {
        panic!("the scripted request core disappeared");
    };
    live.core = Box::new(SideCore {
        replies,
        is_finished: false,
    });
    if let Some(request) = live.req.as_mut() {
        request.sink = Box::new(ByteSink::new());
    }
    (id, stream)
}

async fn run_side_request(with_side: bool) -> (Vec<String>, String) {
    let tm9 = cell_of_generation();
    let mut task = task_of_gen(&tm9, GEN, 4);
    let (written, _pipe) = fake_side_door(&mut task);
    let (replies_tx, replies_rx) = std::sync::mpsc::channel();
    let (id, mut stream) = side_live(&mut task, replies_tx);
    if with_side {
        let (reply, _answered) = oneshot::channel();
        task.ctl_job(SessionJob::Side(side_command("CACHE CLEAR", reply))).await;
        expect_written(&written, b"CACHE CLEAR\n");
    }
    for text in ["reply one", "reply two", "finish"] {
        task.step(
            id,
            Input::Slot(crate::basalt::wire::EngineLine::Other(text.to_string())),
        )
        .await;
    }
    let mut observed = Vec::new();
    while let Ok(text) = replies_rx.try_recv() {
        observed.push(text);
    }
    let finish = after_counted(&mut stream).await.map(|event| format!("{event:?}"));
    (observed, finish.unwrap_or_else(|| "no event".to_string()))
}

#[tokio::test]
async fn a_side_cache_job_writes_at_once_and_answers_with_the_whole_line() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    let (written, _pipe) = fake_side_door(&mut task);
    let (reply, mut answered) = oneshot::channel();
    task.ctl_job(SessionJob::Side(side_command("CACHE CLEAR", reply))).await;
    expect_written(&written, b"CACHE CLEAR\n");
    task.on_event(Event::Cache(cache_line("CACHE conversations=3 hits=7")))
        .await;
    match answered.try_recv() {
        Ok(SideOutcome::Cache(line)) => assert_eq!(line, "CACHE conversations=3 hits=7"),
        other => panic!("the cache answer did not reach the side caller: {other:?}"),
    }
    assert!(task.side_pending.is_none());
}

#[tokio::test]
async fn a_side_write_while_a_request_flows_leaves_its_lines_and_finish_untouched() {
    let without = run_side_request(false).await;
    let with = run_side_request(true).await;
    assert_eq!(with, without, "the side write changed the request's replies or finish");
}

#[tokio::test]
async fn a_cache_line_without_a_pending_side_is_dropped() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    let (written, _pipe) = fake_side_door(&mut task);
    task.on_event(Event::Cache(cache_line("CACHE stale=1"))).await;
    let (reply, mut answered) = oneshot::channel();
    task.ctl_job(SessionJob::Side(side_command("CACHE CLEAR", reply))).await;
    expect_written(&written, b"CACHE CLEAR\n");
    task.on_event(Event::Cache(cache_line("CACHE conversations=4"))).await;
    match answered.try_recv() {
        Ok(SideOutcome::Cache(line)) => assert_eq!(line, "CACHE conversations=4"),
        other => panic!("the dropped line reached the next side caller: {other:?}"),
    }
}

#[tokio::test]
async fn closing_the_cache_channel_answers_a_pending_side_dead() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    let (_written, _pipe) = fake_side_door(&mut task);
    let (reply, mut answered) = oneshot::channel();
    task.side_job(side_command("CACHE CLEAR", reply)).await;
    task.on_event(Event::Closed(Channel::Cache)).await;
    match answered.try_recv() {
        Ok(SideOutcome::Dead(note)) => assert_eq!(note, "the engine ended"),
        other => panic!("the cache EOF did not answer the pending side: {other:?}"),
    }
}

#[tokio::test]
async fn a_second_side_replaces_the_pending_sender() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    let (written, _pipe) = fake_side_door(&mut task);
    let (first_reply, mut first_answered) = oneshot::channel();
    task.side_job(side_command("CACHE CLEAR", first_reply)).await;
    let (second_reply, mut second_answered) = oneshot::channel();
    task.side_job(side_command("CACHE CLEAR", second_reply)).await;
    expect_written(&written, b"CACHE CLEAR\n");
    expect_written(&written, b"CACHE CLEAR\n");
    assert!(matches!(
        first_answered.try_recv(),
        Err(oneshot::error::TryRecvError::Closed)
    ));
    task.cache_event(cache_line("CACHE conversations=5"));
    match second_answered.try_recv() {
        Ok(SideOutcome::Cache(line)) => assert_eq!(line, "CACHE conversations=5"),
        other => panic!("the replacement side did not get the next answer: {other:?}"),
    }
}

#[tokio::test]
async fn a_retired_engine_refuses_a_side_job_without_writing() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    let (written, _pipe) = fake_side_door(&mut task);
    task.retired = true;
    let (reply, mut answered) = oneshot::channel();
    task.side_job(side_command("CACHE CLEAR", reply)).await;
    assert!(
        matches!(written.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)),
        "a retired engine must not write a side command"
    );
    match answered.try_recv() {
        Ok(SideOutcome::Dead(note)) => assert_eq!(note, "the engine is not running"),
        other => panic!("the retired engine's side refusal, got {other:?}"),
    }
}

#[tokio::test]
async fn a_dropped_side_receiver_does_not_leak_its_answer_to_the_next_job() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    let (written, _pipe) = fake_side_door(&mut task);
    let (first_reply, first_answered) = oneshot::channel();
    task.side_job(side_command("CACHE CLEAR", first_reply)).await;
    expect_written(&written, b"CACHE CLEAR\n");
    drop(first_answered);
    task.on_event(Event::Cache(cache_line("CACHE conversations=9 hits=7")))
        .await;
    assert!(
        task.side_pending.is_none(),
        "the timed-out caller's pending sender was not consumed"
    );
    let (second_reply, mut second_answered) = oneshot::channel();
    task.side_job(side_command("CACHE CLEAR", second_reply)).await;
    expect_written(&written, b"CACHE CLEAR\n");
    task.on_event(Event::Cache(cache_line("CACHE conversations=0 hits=0")))
        .await;
    match second_answered.try_recv() {
        Ok(SideOutcome::Cache(line)) => assert_eq!(line, "CACHE conversations=0 hits=0"),
        other => panic!("the second side received a stale or missing answer: {other:?}"),
    }
    assert!(task.side_pending.is_none());
}

#[tokio::test]
async fn teardown_answers_pending_and_queued_sides_dead() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    let (written, _pipe) = fake_side_door(&mut task);
    let (pending_reply, mut pending_answered) = oneshot::channel();
    task.side_job(side_command("CACHE CLEAR", pending_reply)).await;
    expect_written(&written, b"CACHE CLEAR\n");
    let (tx, mut jobs) = mpsc::unbounded_channel();
    let (queued_reply, mut queued_answered) = oneshot::channel();
    assert!(tx
        .send(SessionJob::Side(side_command("CACHE CLEAR", queued_reply)))
        .is_ok());
    task.abandon(&mut jobs);
    match pending_answered.try_recv() {
        Ok(SideOutcome::Dead(note)) => assert_eq!(note, "the engine ended"),
        other => panic!("the pending side did not answer the teardown: {other:?}"),
    }
    match queued_answered.try_recv() {
        Ok(SideOutcome::Dead(note)) => assert_eq!(note, "the engine ended"),
        other => panic!("the queued side did not answer the teardown: {other:?}"),
    }
    assert!(task.side_pending.is_none());
    assert!(matches!(written.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)));
}

#[tokio::test]
async fn a_trace_side_writes_trace_at_once() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    let (written, _pipe) = fake_side_door(&mut task);
    let (reply, _answered) = oneshot::channel();
    task.side_job(trace_command("TRACE", reply)).await;
    expect_written(&written, b"TRACE\n");
    assert!(task.trace_pending.is_some());
}

#[tokio::test]
async fn a_trace_path_answers_its_pending_side() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    let (_written, _pipe) = fake_side_door(&mut task);
    let (reply, mut answered) = oneshot::channel();
    task.side_job(trace_command("TRACE", reply)).await;
    task.on_event(Event::Trace(trace_line("TRACE path=/x"))).await;
    match answered.try_recv() {
        Ok(SideOutcome::Trace(line)) => assert_eq!(line, "TRACE path=/x"),
        other => panic!("the trace answer did not reach the side caller: {other:?}"),
    }
    assert!(task.trace_pending.is_none());
}

#[tokio::test]
async fn a_non_answer_trace_line_is_skipped_without_consuming_the_pending_side() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    let (_written, _pipe) = fake_side_door(&mut task);
    let (reply, mut answered) = oneshot::channel();
    task.side_job(trace_command("TRACE", reply)).await;
    task.on_event(Event::Trace(trace_line("TRACE online"))).await;
    assert!(matches!(answered.try_recv(), Err(oneshot::error::TryRecvError::Empty)));
    assert!(task.trace_pending.is_some());
    task.on_event(Event::Trace(trace_line("TRACE path=/x"))).await;
    match answered.try_recv() {
        Ok(SideOutcome::Trace(line)) => assert_eq!(line, "TRACE path=/x"),
        other => panic!("the later trace answer did not reach the side caller: {other:?}"),
    }
    assert!(task.trace_pending.is_none());
}

#[tokio::test]
async fn a_trace_error_answers_its_pending_side_with_the_whole_line() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    let (_written, _pipe) = fake_side_door(&mut task);
    let (reply, mut answered) = oneshot::channel();
    task.side_job(trace_command("TRACE", reply)).await;
    task.on_event(Event::Trace(trace_line("TRACE ERR busy"))).await;
    match answered.try_recv() {
        Ok(SideOutcome::Trace(line)) => assert_eq!(line, "TRACE ERR busy"),
        other => panic!("the trace refusal did not reach the side caller: {other:?}"),
    }
    assert!(task.trace_pending.is_none());
}

#[tokio::test]
async fn pending_cache_and_trace_sides_get_their_own_answers() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    let (written, _pipe) = fake_side_door(&mut task);
    let (cache_reply, mut cache_answered) = oneshot::channel();
    task.side_job(side_command("CACHE CLEAR", cache_reply)).await;
    let (trace_reply, mut trace_answered) = oneshot::channel();
    task.side_job(trace_command("TRACE", trace_reply)).await;
    expect_written(&written, b"CACHE CLEAR\n");
    expect_written(&written, b"TRACE\n");
    task.on_event(Event::Trace(trace_line("TRACE path=/x"))).await;
    task.on_event(Event::Cache(cache_line("CACHE conversations=3"))).await;
    match trace_answered.try_recv() {
        Ok(SideOutcome::Trace(line)) => assert_eq!(line, "TRACE path=/x"),
        other => panic!("the trace side received the cache answer: {other:?}"),
    }
    match cache_answered.try_recv() {
        Ok(SideOutcome::Cache(line)) => assert_eq!(line, "CACHE conversations=3"),
        other => panic!("the cache side received the trace answer: {other:?}"),
    }
    assert!(task.trace_pending.is_none());
    assert!(task.side_pending.is_none());
}

#[tokio::test]
async fn closing_the_trace_channel_answers_its_pending_side_dead() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    let (_written, _pipe) = fake_side_door(&mut task);
    let (reply, mut answered) = oneshot::channel();
    task.side_job(trace_command("TRACE", reply)).await;
    task.on_event(Event::Closed(Channel::Trace)).await;
    match answered.try_recv() {
        Ok(SideOutcome::Dead(note)) => assert_eq!(note, "the engine ended"),
        other => panic!("the trace EOF did not answer the pending side: {other:?}"),
    }
    assert!(task.trace_pending.is_none());
}
