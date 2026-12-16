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
use crate::basalt::backend::session_task::ByteSink;
use crate::basalt::metrics_agg::{new_cell, MetricsAgg};
use crate::basalt::session::Input;
use crate::generate::{channel, GenEvent, GenRequest, Prompt};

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
        vision_on: false,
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
