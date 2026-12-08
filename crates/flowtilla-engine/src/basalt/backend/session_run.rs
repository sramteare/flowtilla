//! Starting the session task and its world: the queue forwarders, the [`SlotBoard`], every live
//! core and the stdin door, in one task (`logs/briefs/la4-r3a-session-task.md` item 2). The public
//! seam - `TokenSink`, `SessionHandle`, the request - is [`session_task`](super::session_task), the
//! READY/INFO-and-back-of-it readings are [`session_map`](super::session_map), what one event does
//! to the cores is [`session_run_steps`](super::session_run_steps) - the 400-line rule split.

use std::collections::VecDeque;
use std::sync::atomic::AtomicU64;
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::mpsc;

use crate::backend::Ready;
use crate::basalt::session::{Core, EngineFacts, Now, SlotBoard};
use crate::generate::Producer;

use super::lines::{Lines, RoutedLine};
use super::owner;
use super::session_map::facts_of;
use super::session_task::{SessionHandle, SessionRequest, SinkMaker, TokenSink};

/// How often one event may settle the world before the task goes back to its queue: every round
/// only runs while the board or the control lines still moved, and each core's own wake
/// ([`Task::wake`]) bounds what stopping early costs.
pub(super) const SETTLE_ROUNDS: usize = 64;

/// The session task of one READY engine process.
pub struct SessionTask;

impl SessionTask {
    /// Take the [`Lines`] of one READY process, forward its channels into the task's own event
    /// queue, and start the task. It must run inside a tokio runtime: the forwarders are tasks.
    ///
    /// The side channels have no core to read them: the `INFO ` after READY and the `CONV `
    /// figures are the backend's own (R6), a `TRACE ` answer belongs to R6's `trace` command and
    /// the `FATAL ` line already ended the engine through the reader - so those four queues are
    /// drained, which is all the task owes them while they keep nothing waiting.
    ///
    /// The wiring's way in is [`BasaltBackend::spawn_session`](super::session_wiring::BasaltBackend::spawn_session),
    /// which knows the stdin door and the live generation.
    #[must_use]
    pub(crate) fn spawn(
        lines: Lines,
        ready: &Ready,
        door: Sender<owner::Command>,
        replica: u64,
        generation: u64,
        sinks: SinkMaker,
    ) -> SessionHandle {
        let Lines {
            control,
            slots,
            prompt,
            info,
            conv,
            trace,
            fatal,
            can_stop,
            progress_at: _, // R3b: the batch silence reads it, with the injectable bounds.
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
        tokio::spawn(side(info, conv, trace, fatal));
        let (requests_tx, requests) = mpsc::unbounded_channel();
        tokio::spawn(Task::new(door, ready, can_stop, sinks, slot_ends).run(events, requests));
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

/// The queues no core reads, drained together so none of them can grow.
async fn side(
    info: mpsc::UnboundedReceiver<RoutedLine>,
    conv: mpsc::UnboundedReceiver<RoutedLine>,
    trace: mpsc::UnboundedReceiver<RoutedLine>,
    fatal: mpsc::UnboundedReceiver<RoutedLine>,
) {
    tokio::join!(drain(info), drain(conv), drain(trace), drain(fatal));
}

/// One queue, read to its EOF and thrown away.
async fn drain(mut rx: mpsc::UnboundedReceiver<RoutedLine>) {
    while rx.recv().await.is_some() {}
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
    /// `None` between a core's end and the next request taking its place.
    pub(super) cores: Vec<Option<Live>>,
    /// The core holding the control lines: Python's `self.ctl` held (P1359).
    pub(super) ctl_owner: Option<usize>,
    /// Control lines that arrived while no core held the lines - they wait in `self.lines`.
    pub(super) pending_ctl: VecDeque<String>,
    /// The cores whose held prompt is unanswered, in the order the holds were written (P1885).
    pub(super) prompt_q: VecDeque<usize>,
    /// `slot_thread`: whose lines each slot's queue carries (P2003, P1749).
    pub(super) slot_owner: Vec<Option<usize>>,
    pub(super) sinks: SinkMaker,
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
    ) -> Self {
        let batch = usize::try_from(ready.slots).unwrap_or(0);
        let board = SlotBoard::new(batch);
        let marker = Mark::of(&board);
        Self {
            door,
            board,
            facts: facts_of(ready, can_stop),
            cores: Vec::new(),
            ctl_owner: None,
            pending_ctl: VecDeque::new(),
            prompt_q: VecDeque::new(),
            slot_owner: vec![None; batch],
            sinks,
            ends,
            origin: Instant::now(),
            marker,
            ctl_closed: false,
        }
    }

    /// The task's one loop: an engine line, a new request, or a core's own deadline. It ends when
    /// the engine's lines are over and every core with it, or when nobody can submit a request
    /// any more.
    pub(super) async fn run(
        mut self,
        mut events: mpsc::UnboundedReceiver<Event>,
        mut requests: mpsc::UnboundedReceiver<SessionRequest>,
    ) {
        loop {
            tokio::select! {
                biased;
                event = events.recv() => match event {
                    Some(event) => self.on_event(event).await,
                    None => break,
                },
                request = requests.recv() => match request {
                    Some(request) => self.add(request).await,
                    None => if self.ctl_closed { break },
                },
                () = sleep_to(self.wake()) => self.tick().await,
            }
            self.settle().await;
            if self.ctl_closed && self.cores.iter().all(Option::is_none) {
                break;
            }
        }
    }

    pub(super) fn now(&self) -> Now {
        Now(self.origin.elapsed())
    }

    /// The live cores, lowest place first.
    pub(super) fn live(&self) -> Vec<usize> {
        (0..self.cores.len()).filter(|&id| self.cores[id].is_some()).collect()
    }
}

/// Sleep to the next core deadline, or wait for nothing when no core watches a clock.
async fn sleep_to(wake: Option<Duration>) {
    match wake {
        Some(wake) => tokio::time::sleep(wake).await,
        None => std::future::pending::<()>().await,
    }
}
