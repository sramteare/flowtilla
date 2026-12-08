//! Starting the session task and its world: the queue forwarders, the [`SlotBoard`], every live
//! core and the stdin door, in one task (`logs/briefs/la4-r3a-session-task.md` item 2). The public
//! seam - `TokenSink`, `SessionHandle`, the request - is [`session_task`](super::session_task), the
//! READY/INFO-and-back-of-it readings are [`session_map`](super::session_map), what one event does
//! to the cores is [`session_run_steps`](super::session_run_steps) - the 400-line rule split.

use std::collections::VecDeque;
use std::future::{poll_fn, Future};
use std::sync::atomic::AtomicU64;
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::task::Poll;
use std::time::{Duration, Instant};

use tokio::sync::mpsc;

use crate::backend::Ready;
use crate::basalt::session::{Core, EngineFacts, Now, SlotBoard};
use crate::generate::{GenState, Producer};
use crate::outcome::EngineError;

use super::conv::ConvFiguresCell;
use super::lines::{Lines, RoutedLine};
use super::owner;
use super::session_map::facts_of;
use super::session_run_side;
use super::session_task::{PendingCtl, SessionHandle, SessionJob, SessionRequest, SilenceBounds, SinkMaker, TokenSink};

/// How often one event may settle the world before the task goes back to its queue: every round
/// only runs while the board or the control lines still moved, and each core's own wake
/// ([`Task::wake`]) bounds what stopping early costs.
pub(super) const SETTLE_ROUNDS: usize = 64;

/// The session task of one READY engine process.
pub struct SessionTask;

/// The two handles of the backend the task borrows: the stdin door and the
/// [`ConvFigures`](super::conv::ConvFigures) cell of the side drain (R5a),
/// grouped because [`SessionTask::spawn`] takes seven parameters.
pub(crate) struct BackendLinks {
    /// The command channel to the owner thread of the live process.
    pub(crate) door: Sender<owner::Command>,
    /// The backend's shared CONV figures.
    pub(crate) figures: ConvFiguresCell,
}

impl SessionTask {
    /// Take the [`Lines`] of one READY process, forward its channels into the task's own event
    /// queue, and start the task. It must run inside a tokio runtime: the forwarders are tasks.
    ///
    /// The side channels have no core to read them: the `INFO ` after READY is the backend's own
    /// (R6), the `CONV ` figures are fed into the backend's [`ConvFigures`](super::conv::ConvFigures)
    /// (R5a, P532-541), a `TRACE ` answer belongs to R6's `trace` command and the `FATAL ` line
    /// already ended the engine through the reader - so those four queues are read out, which is
    /// all the task owes them while they keep nothing waiting.
    ///
    /// The wiring's way in is [`BasaltBackend::spawn_session`](super::session_wiring::BasaltBackend::spawn_session),
    /// which knows the stdin door and the live generation.
    /// The per-request silence bounds (R3b concern 3) travel with the task: production takes
    /// [`SilenceBounds::production`], a test shrinks them.
    #[must_use]
    pub(crate) fn spawn(
        lines: Lines,
        ready: &Ready,
        handles: BackendLinks,
        replica: u64,
        generation: u64,
        sinks: SinkMaker,
        bounds: SilenceBounds,
    ) -> SessionHandle {
        let BackendLinks { door, figures } = handles;
        let Lines {
            control,
            slots,
            prompt,
            info,
            conv,
            trace,
            fatal,
            can_stop,
            // The `batch_progress` mirror for the batch silence (P1757) is not wired: the
            // reader's stamp is wall-clock microseconds and the cores watch the task's
            // monotonic `Now`; the follow-up needs a shared clock, not a cast.
            progress_at: _,
            slot_ends,
        } = lines;
        let (tx, events) = mpsc::unbounded_channel();
        for (which, rx) in [(Channel::Ctl, control), (Channel::Prompt, prompt)] {
            let tx = tx.clone();
            tokio::spawn(pump(rx, which, tx));
        }
        for (index, rx) in slots.into_iter().enumerate() {
            let tx = tx.clone();
            tokio::spawn(pump(rx, Channel::Slot(index), tx));
        }
        tokio::spawn(session_run_side::side(info, conv, trace, fatal, figures));
        let (requests_tx, requests) = mpsc::unbounded_channel();
        tokio::spawn(Task::new(door, ready, can_stop, sinks, slot_ends, bounds).run(events, requests));
        SessionHandle::new(requests_tx, replica, generation)
    }
}

/// One engine queue into the task's event queue, its EOF last: the reader's `finally`
/// (process.py:574-583) is the `None` Python puts into every queue.
async fn pump(rx: mpsc::UnboundedReceiver<RoutedLine>, which: Channel, tx: mpsc::UnboundedSender<Event>) {
    let mut rx = rx;
    while let Some(line) = rx.recv().await {
        let event = match which {
            Channel::Ctl => Event::Ctl(line),
            Channel::Prompt => Event::Prompt(line),
            Channel::Slot(index) => Event::Slot(index, line),
        };
        if tx.send(event).is_err() {
            return;
        }
    }
    let _ = tx.send(Event::Closed(which));
}

/// The board figures a waiter wakes on: any move of them is one of Python's `slot_cv.notify_all()`
/// calls (P1368, P1739, P1250, P1858) - here an `Input::BoardChanged` to every core.
#[derive(Clone, PartialEq, Eq)]
pub(super) struct Mark {
    busy: Vec<bool>,
    held: Vec<i64>,
    epoch: Vec<i64>,
    waiting: i64,
    admitting: i64,
    ctl_free: bool,
    ctl_epoch: i64,
    ends: u64,
    waiters: usize,
    queue: usize,
    room: bool,
}

impl Mark {
    pub(super) fn of(board: &SlotBoard) -> Self {
        Self {
            busy: board.busy.clone(),
            held: board.held.clone(),
            epoch: board.epoch.clone(),
            waiting: board.waiting,
            admitting: board.admitting,
            ctl_free: board.ctl_free,
            ctl_epoch: board.ctl_epoch,
            ends: board.slot_ends,
            waiters: board.wait_lens.len(),
            queue: board.admission.len(),
            room: board.admission.room_empty(),
        }
    }
}

/// One live request: its core, the sink its tokens travel through, and its producer.
pub(super) struct Live {
    pub(super) core: Box<dyn Core + Send>,
    pub(super) sink: Box<dyn TokenSink>,
    pub(super) producer: Producer,
    /// The stops already handed to this core (the bits of
    /// [`session_run_watch`](super::session_run_watch)): its `Input::Cancel` and its
    /// `Input::ConsumerLeft` are each delivered once, the cancel first when both come.
    pub(super) stop_delivered: u8,
    /// The request's place in the silence bounds (R3b concern 3).
    pub(super) bound: Bound,
    /// The bound ran out and ended the stream: the core's own `End` is then swallowed, the
    /// stream has spoken its last word already.
    pub(super) stalled: bool,
}

/// The silence bound a live request runs under ([`SilenceBounds`], R3b concern 3): the
/// deadline lives in the variant, and [`Task::wake`](Task::wake) sleeps to it like to a
/// core's own deadline.
pub(super) enum Bound {
    /// The run was written and nothing of it has come back: the first token is due at `at`.
    First { at: Now },
    /// The run speaks: no gap between two of its outputs may pass `stall`, so the next one
    /// is due at `at` - and every output pushes `at` forward again.
    Stall { at: Now },
    /// The run ended, or its bound ran out.
    Over,
}

impl Bound {
    /// The deadline this bound watches, if it watches one.
    pub(super) fn deadline(&self) -> Option<Now> {
        match self {
            Self::First { at } | Self::Stall { at } => Some(*at),
            Self::Over => None,
        }
    }
}

/// One engine line as the task's forwarders hand it over.
pub(super) enum Event {
    Ctl(RoutedLine),
    Slot(usize, RoutedLine),
    Prompt(RoutedLine),
    Closed(Channel),
}

/// Which engine channel ended.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Channel {
    Ctl,
    Slot(usize),
    Prompt,
}

/// The session task: every live core, the board they share, and the routing that gives each core
/// exactly the lines its own Python thread would have read.
pub(super) struct Task {
    pub(super) door: Sender<owner::Command>,
    pub(super) board: SlotBoard,
    pub(super) facts: EngineFacts,
    /// An engine that takes no slots (`INFO` without `batch_slots`, P2017-2033): the requests
    /// run as [`SoloCore`](crate::basalt::session::solo::SoloCore)s, one at a time on the
    /// control lines - the Python's inline solo path reads the single `self.lines` queue, so a
    /// second request waits for the first to end exactly as its thread would.
    pub(super) solo: bool,
    /// The solo requests waiting for the control lines to be free; empty on a batched engine.
    pub(super) solo_q: VecDeque<SessionRequest>,
    /// `None` between a core's end and the next request taking its place.
    pub(super) cores: Vec<Option<Live>>,
    /// The core holding the control lines: Python's `self.ctl` held (P1359).
    pub(super) ctl_owner: Option<usize>,
    /// Control lines that arrived while no core held the lines - they wait in `self.lines`.
    pub(super) pending_ctl: VecDeque<String>,
    /// The one `VRAM`/`SLEEP`/`WAKE` command in flight (R4, answered by `ctl_event`).
    pub(super) ctl_pending: Option<PendingCtl>,
    /// The cores whose held prompt is unanswered, in the order the holds were written (P1885).
    pub(super) prompt_q: VecDeque<usize>,
    /// `slot_thread`: whose lines each slot's queue carries (P2003, P1749).
    pub(super) slot_owner: Vec<Option<usize>>,
    pub(super) sinks: SinkMaker,
    /// The silence bounds every core's run is watched under (R3b concern 3).
    pub(super) bounds: SilenceBounds,
    /// `slot_ends` as the reader stamped it (P563-567).
    pub(super) ends: Arc<AtomicU64>,
    pub(super) origin: Instant,
    pub(super) marker: Mark,
    pub(super) ctl_closed: bool,
}

impl Task {
    pub(super) fn new(
        door: Sender<owner::Command>,
        ready: &Ready,
        can_stop: bool,
        sinks: SinkMaker,
        ends: Arc<AtomicU64>,
        bounds: SilenceBounds,
    ) -> Self {
        let batch = usize::try_from(ready.slots).unwrap_or(0);
        let board = SlotBoard::new(batch);
        let marker = Mark::of(&board);
        Self {
            door,
            board,
            facts: facts_of(ready, can_stop, bounds.engine_silence_s),
            bounds,
            solo: batch == 0,
            solo_q: VecDeque::new(),
            cores: Vec::new(),
            ctl_owner: None,
            pending_ctl: VecDeque::new(),
            ctl_pending: None,
            prompt_q: VecDeque::new(),
            slot_owner: vec![None; batch],
            sinks,
            ends,
            origin: Instant::now(),
            marker,
            ctl_closed: false,
        }
    }

    /// The task's one loop: a line, a request, or a deadline; ends when the lines are over
    /// and every core with it, or when nobody can submit any more.
    pub(super) async fn run(
        mut self,
        mut events: mpsc::UnboundedReceiver<Event>,
        mut requests: mpsc::UnboundedReceiver<SessionJob>,
    ) {
        loop {
            let stopped = self.stopped_states();
            let watch_stops = !stopped.is_empty();
            tokio::select! {
                biased;
                event = events.recv() => match event {
                    Some(event) => self.ctl_event(event).await,
                    None => break,
                },
                job = requests.recv() => match job {
                    Some(job) => self.ctl_job(job).await,
                    None => if self.ctl_closed { break },
                },
                // A consumer's cancel or its leaving, seen the moment it happens
                // (`session_run_watch`): its `Event` and the `close()` at the yield are one wake here.
                () = stop_wake(stopped), if watch_stops => self.deliver_stops().await,
                () = sleep_to(self.ctl_wake(self.wake())) => { self.tick().await; self.ctl_timeout(); },
            }
            self.settle().await;
            if self.ctl_closed && self.cores.iter().all(Option::is_none) {
                break;
            }
        }
        // A queued solo request never reached the engine: the lines are over, so it was not
        // sent (the `Died` of `_take_control`'s `alive()` raise, P1355-1357).
        while let Some(request) = self.solo_q.pop_front() {
            request.producer.error(EngineError::Died {
                note: super::session_task::NOT_SENT.to_string(),
            });
            request.producer.end();
        }
    }

    pub(super) fn now(&self) -> Now {
        Now(self.origin.elapsed())
    }

    /// The live cores, lowest place first.
    pub(super) fn live(&self) -> Vec<usize> {
        (0..self.cores.len()).filter(|&id| self.cores[id].is_some()).collect()
    }

    /// Every request [`stop_wake`] should hold an ear for: its shared [`GenState`] and the
    /// stop bits already delivered to its core (a queued solo request has received none).
    /// A request whose every raised stop is delivered leaves the set - else the delivered
    /// flag would re-arm the watch until the core ends, and the loop would spin.
    fn stopped_states(&self) -> Vec<(Arc<GenState>, u8)> {
        let mut states: Vec<_> = self
            .cores
            .iter()
            .flatten()
            .map(|live| (Arc::clone(live.producer.state()), live.stop_delivered))
            .collect();
        states.extend(
            self.solo_q
                .iter()
                .map(|request| (Arc::clone(request.producer.state()), 0)),
        );
        states
    }
}

/// Sleep to the next core deadline, or wait for nothing when no core watches a clock.
async fn sleep_to(wake: Option<Duration>) {
    match wake {
        Some(wake) => tokio::time::sleep(wake).await,
        None => std::future::pending::<()>().await,
    }
}

/// Resolve as soon as any watched request raises a stop its core has not yet been given -
/// the run loop's ear for the consumer's cancel and leaving, never a poll. Each entry of
/// `watched` pairs a request's [`GenState`] with the stop bits already delivered to its
/// core; a request whose every raised stop is delivered does not resolve the wait (and its
/// core ends without it, taking the entry along).
///
/// Register, then check: [`enable`](tokio::sync::futures::Notified::enable) makes the wait
/// see every notification sent after it, so a stop that lands between the scan and the wait
/// still wakes it, and one that landed before the scan is in the flag. A wake on the `end()`
/// notification alone just re-checks and waits again.
pub(super) async fn stop_wake(watched: Vec<(Arc<GenState>, u8)>) {
    loop {
        let mut waiting: Vec<_> = watched
            .iter()
            .map(|(state, _)| Box::pin(state.stopped_notify()))
            .collect();
        for wake in &mut waiting {
            let _ = wake.as_mut().enable();
        }
        if watched.iter().any(|(state, delivered)| undelivered(state, *delivered)) {
            return;
        }
        poll_fn(|cx| {
            for wake in &mut waiting {
                if wake.as_mut().poll(cx).is_ready() {
                    return Poll::Ready(());
                }
            }
            Poll::Pending
        })
        .await;
    }
}

/// The stop `state` carries that `delivered` does not cover yet. A delivered leaving covers
/// a pending cancel too - its `Input::ConsumerLeft` is the stronger input, and delivering a
/// `Cancel` after it would re-arm this watch forever.
fn undelivered(state: &GenState, delivered: u8) -> bool {
    if state.consumer_left() {
        delivered & crate::generate::STOP_LEFT == 0
    } else {
        state.cancelled() && delivered & crate::generate::STOP_CANCEL == 0
    }
}
