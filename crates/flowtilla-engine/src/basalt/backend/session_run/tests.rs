//! Unit tests for the [`Task`]'s NOT-SENT figures (TM9 round 3, item 3): the requests the
//! engine took but never sent - refused over closed control lines ([`Task::ctl_job`]) or
//! drained at the task's exit ([`Task::drain_requests`]) - add their figures exactly once
//! (Python's `finally`, `basalt @ 0db0a4faa serve/service.py` 2282-2309: `busy=True` was
//! set before `engine.generate`, 1852, so `prompt += prompt_tokens_seen(len(ids), {})` over
//! an empty `last` and `written += 0`). The queued-solo-request site
//! ([`Task::end_queued`](super::session_run_teardown)) is covered end to end by
//! `basalt_tm9_not_sent_request_adds_its_figures` in `tests/basalt_tm9.rs`; these two sites
//! are the task's exit windows, which a stub engine cannot reach deterministically.

use super::*;

use crate::basalt::backend::conv;
use crate::basalt::backend::session_task::ByteSink;
use crate::basalt::metrics_agg::new_cell;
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

/// The cell of this generation: `reset_for_spawn`'s store, without the disk read.
fn cell_of_generation() -> Tm9Cell {
    let tm9 = new_cell();
    tm9.generation.store(GEN, Ordering::SeqCst);
    tm9
}

/// The refusal over closed control lines ([`Task::ctl_job`]'s `ctl_closed` arm) adds the
/// not-sent figures: the whole prompt (`last = {}`, no DONE - service.py 2286-2288,
/// 2304-2305), nothing written, and no live count moved (no core ran).
#[tokio::test]
async fn the_not_sent_refusal_over_closed_lines_adds_its_figures() {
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
    let metrics = tm9.metrics.snapshot();
    assert_eq!(
        metrics.prompt_tokens_total, 3,
        "the whole prompt of a request never sent (service.py 2304-2305 over an empty last)"
    );
    assert_eq!(metrics.generated_tokens_total, 0, "nothing was written");
    assert_eq!(
        metrics.requests_processing, 0,
        "the request never started: no live count moved"
    );
}

/// The request drained at the task's exit ([`Task::drain_requests`]) adds the not-sent
/// figures: submitted but never reached a core - the same `finally` figures (service.py
/// 2282-2309).
#[tokio::test]
async fn the_drained_request_of_an_ended_task_adds_its_figures() {
    let tm9 = cell_of_generation();
    let mut task = task_of(&tm9);
    let (tx, mut rx) = mpsc::unbounded_channel();
    let (mut stream, producer) = channel();
    let request = SessionRequest {
        request: GenRequest {
            input: Prompt::Tokens(vec![113]),
            ..GenRequest::text(String::new(), 300)
        },
        producer,
    };
    tx.send(SessionJob::Request(Box::new(request)))
        .expect("the receiver is live until the drain");
    task.drain_requests(&mut rx);
    let end = stream.next().await;
    assert!(
        matches!(end, Some(GenEvent::Error(_))),
        "the drained request's terminal is the not-sent death: {end:?}"
    );
    let metrics = tm9.metrics.snapshot();
    assert_eq!(
        metrics.prompt_tokens_total, 1,
        "the whole prompt of a request never sent"
    );
    assert_eq!(metrics.generated_tokens_total, 0, "nothing was written");
    assert_eq!(
        metrics.requests_processing, 0,
        "the request never started: no live count moved"
    );
}