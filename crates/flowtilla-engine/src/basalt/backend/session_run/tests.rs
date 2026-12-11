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

use super::*;

use crate::basalt::backend::conv;
use crate::basalt::backend::session_task::ByteSink;
use crate::basalt::metrics_agg::{new_cell, MetricsAgg};
use crate::generate::{channel, GenEvent, GenRequest, Prompt};

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

/// The generation the cell and the task share - the guard `note_not_sent` runs
/// (Python's `if self.proc is proc`, process.py 525).
const GEN: u64 = 7;

/// A solo task of one generation over a fresh cell: no engine runs these paths - the
/// refusal and the drain are the task's own bookkeeping.
fn task_of(tm9: &Tm9Cell) -> Task {
    let (door, _door_rx) = std::sync::mpsc::channel();
    let links = BackendLinks {
        door,
        figures: conv::new_cell(),
        tm9: tm9.clone(),
        suspend: watch::channel(SuspendState::Awake).1,
    };
    let ready = Ready {
        slots: 0,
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
        GEN,
    )
}

/// The cell of this generation: what `reset_for_spawn` does to it WITHOUT the BUILD.json disk
/// read - the generation store AND the aggregator swap. `metrics_for` reads the AGGREGATOR's
/// own generation, so the `metrics` cell must be live at GEN too, not just the counter: an
/// ending's or not-sent write under GEN looks its aggregator up by that number, and only a
/// matching live cell lets such a write land (P23 re-adds the not-sent figures and expects the
/// test to see them land).
fn cell_of_generation() -> Tm9Cell {
    let tm9 = new_cell();
    tm9.generation.store(GEN, Ordering::SeqCst);
    tm9.metrics.send_replace((GEN, Arc::new(MetricsAgg::new())));
    tm9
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
