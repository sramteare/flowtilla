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

use tokio::sync::{mpsc, watch};

use crate::backend::Ready;
use crate::basalt::metrics_agg::Tm9Cell;
use crate::basalt::render::RenderModel;
use crate::basalt::session::{EngineFacts, Now, SlotBoard};
use crate::generate::GenState;

use super::conv::ConvFiguresCell;
use super::lines::{Lines, RoutedLine};
use super::owner;
use super::session_map::facts_of;
// The live request and its silence bound live in [`session_run_live`](super::session_run_live)
// (the 400-line rule) and are re-exported here, where every sibling already reads them.
pub(super) use super::session_run_live::{Bound, Live, RequestSide};
use super::session_run_mark::Mark;
use super::session_run_side;
use super::session_task::{
    EncodeCommand, PendingCtl, PendingEnc, SessionHandle, SessionJob, SessionRequest, SilenceBounds, SinkMaker,
};
use super::sleep_book::SuspendState;

/// How often one event may settle the world before the task goes back to its queue: every round
/// only runs while the board or the control lines still moved, and each core's own wake
/// ([`Task::wake`]) bounds what stopping early costs.
pub(super) const SETTLE_ROUNDS: usize = 64;

/// The session task of one READY engine process.
pub struct SessionTask;

/// The handles of the backend the task borrows: the stdin door, the
/// [`ConvFigures`](super::conv::ConvFigures) cell of the side drain (R5a) and the sleep book's
/// state, grouped because [`SessionTask::spawn`] takes seven parameters.
pub(crate) struct BackendLinks {
    /// The command channel to the owner thread of the live process.
    pub(crate) door: Sender<owner::Command>,
    /// The backend's shared CONV figures.
    pub(crate) figures: ConvFiguresCell,
    /// The backend's telemetry cell (TM9): the INFO words the side drain feeds after
    /// READY, and the counters the task's requests add and end with.
    pub(crate) tm9: Tm9Cell,
    /// The state of the sleep family, read at the moment a core would start: a request the task
    /// takes while this is not [`SuspendState::Awake`] never opens one (the fix run fe3 DS
    /// re-check b NEW-1; Python's FIFO and `sleep_lock` hold requests back across the whole
    /// sleep, `basalt @ 0db0a4faa, serve/engine/process.py` P788-805, P793).
    pub(crate) suspend: watch::Receiver<SuspendState>,
    /// The model's chat render (C1a): not the backend's own but the served wrapper's
    /// ([`ServedBasalt::with_render`](crate::basalt::served::ServedBasalt::with_render)), carried
    /// here with the other hand-overs. `None` leaves a message list refused.
    pub(crate) render: Option<Arc<RenderModel>>,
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
    /// The model's chat render (C1a) travels in `handles` ([`BackendLinks::render`]).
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
        let figures = handles.figures.clone();
        let render = handles.render.clone();
        let tm9 = handles.tm9.clone();
        let Lines {
            control,
            slots,
            prompt,
            enc,
            info,
            conv,
            trace,
            fatal,
            // The wiring (fix run fb2 M7) has dropped any set of another generation before the
            // task is built; the task's own generation is the `generation` parameter - the one
            // its counters and words are guarded with (TM9, Python's `if self.proc is proc`).
            generation: _,
            can_stop,
            // The `batch_progress` mirror for the batch silence (P1757) is not wired: the
            // reader's stamp is wall-clock microseconds and the cores watch the task's
            // monotonic `Now`; the follow-up needs a shared clock, not a cast.
            progress_at: _,
            slot_ends,
        } = lines;
        let (tx, events) = mpsc::unbounded_channel();
        for (which, rx) in [(Channel::Ctl, control), (Channel::Prompt, prompt), (Channel::Enc, enc)] {
            let tx = tx.clone();
            tokio::spawn(pump(rx, which, tx));
        }
        for (index, rx) in slots.into_iter().enumerate() {
            let tx = tx.clone();
            tokio::spawn(pump(rx, Channel::Slot(index), tx));
        }
        tokio::spawn(session_run_side::side(
            info, conv, trace, fatal, figures, tm9, generation,
        ));
        let (requests_tx, requests) = mpsc::unbounded_channel();
        let mut task = Task::new(handles, ready, can_stop, sinks, slot_ends, bounds, generation);
        // C1a: the render comes in `handles`. It is set here and not read by `Task::new`, so the
        // task's own unit tests keep building one without it.
        task.render = render;
        // C1a round 3b: the loop's own sender, the way back in for the background encode of a
        // rendered prompt's ids (`Event::Encoded`). Set here beside the render, for the same
        // reason: `Task::new` leaves it `None` and the unit tests keep building one without it.
        task.wake = Some(tx);
        tokio::spawn(task.run(events, requests));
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
            Channel::Enc => Event::Enc(line),
            Channel::Slot(index) => Event::Slot(index, line),
        };
        if tx.send(event).is_err() {
            return;
        }
    }
    let _ = tx.send(Event::Closed(which));
}

/// One engine line as the task's forwarders hand it over - or, for [`Event::Encoded`], the
/// session's own background encode (C1a round 3b) answering for the core at that place.
pub(super) enum Event {
    Ctl(RoutedLine),
    Slot(usize, RoutedLine),
    Prompt(RoutedLine),
    /// An `ENC OK `/`ENC ERR ` reply (`MV1b` slice 5): the encode waiter's line,
    /// off the `Dest::Enc` queue Python's FIFO kept to itself (process.py:571,
    /// 930-965).
    Enc(RoutedLine),
    Closed(Channel),
    /// The background encode of a rendered prompt's ids finished (C1a round 3b): the ids (or the
    /// encode's error text) are in the cell the request's sink reads, and the request that PARKED
    /// at its pass end waiting for them is resumed here (`session_run_passes.rs`).
    Encoded(usize),
}

/// Which engine channel ended.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Channel {
    Ctl,
    Slot(usize),
    Prompt,
    /// The encode replies' queue (`MV1b` slice 5).
    Enc,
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
    /// The one `ENC`/`ENCV` job in flight (`MV1b` slice 5, answered by
    /// [`enc_event`](super::session_run_enc)): Python's caller holding the FIFO
    /// and the control lines across `_encode` (process.py:930-965).
    pub(super) enc_pending: Option<PendingEnc>,
    /// The encode jobs waiting for the lines to be free (`MV1b` slice 5):
    /// Python's service FIFO holds them until the encode's turn (process.py:934-940).
    pub(super) enc_q: VecDeque<EncodeCommand>,
    /// The cores whose held prompt is unanswered, in the order the holds were written (P1885).
    pub(super) prompt_q: VecDeque<usize>,
    /// `slot_thread`: whose lines each slot's queue carries (P2003, P1749).
    pub(super) slot_owner: Vec<Option<usize>>,
    pub(super) sinks: SinkMaker,
    /// The model's chat render (C1a), on the path `sinks` takes from
    /// [`ServedBasalt::with_render`](crate::basalt::served::ServedBasalt::with_render): a
    /// `Prompt::Messages` request is rendered in [`Task::start`]
    /// (`session_run_steps.rs`) before it goes out. `None` keeps a message list refused
    /// (`session_map.rs`'s `spec_of`).
    pub(super) render: Option<Arc<RenderModel>>,
    /// The silence bounds every core's run is watched under (R3b concern 3).
    pub(super) bounds: SilenceBounds,
    /// `slot_ends` as the reader stamped it (P563-567).
    pub(super) ends: Arc<AtomicU64>,
    pub(super) origin: Instant,
    pub(super) marker: Mark,
    pub(super) ctl_closed: bool,
    /// The sleep book's state, the one `claim_sleep` sets: a request taken while this is not
    /// [`SuspendState::Awake`] ends `Asleep` instead of opening a core (the fix run fe3 DS
    /// re-check b NEW-1, `session_run_ctl`, P788-805 and P793).
    pub(super) suspend: watch::Receiver<SuspendState>,
    /// The counters a finished request adds and the live count (TM9), with the generation
    /// of the process this task's engine is: every counter write is guarded with the
    /// cell's current generation, Python's `if self.proc is proc` (process.py 525), so a
    /// task whose engine has been respawned adds nothing to the new process's figures.
    pub(super) tm9: Tm9Cell,
    /// This task's engine's generation - the number its counter writes are guarded with.
    pub(super) generation: u64,
    /// The loop's own sender (C1a round 3b): [`SessionTask::spawn`] sets it from the `tx` it
    /// already makes for the pumps, and the background encode of a rendered prompt's ids sends
    /// its [`Event::Encoded`] through it once the cell is filled (`session_run_steps.rs`).
    /// `None` on a task built without one - the unit tests - and then no encode is spawned and
    /// the prompt's cell stays empty. Not [`Task::wake`], which is the clock's next wake.
    pub(super) wake: Option<mpsc::UnboundedSender<Event>>,
}

impl Task {
    pub(super) fn new(
        links: BackendLinks,
        ready: &Ready,
        can_stop: bool,
        sinks: SinkMaker,
        ends: Arc<AtomicU64>,
        bounds: SilenceBounds,
        generation: u64,
    ) -> Self {
        let BackendLinks { door, suspend, tm9, .. } = links;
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
            enc_pending: None,
            enc_q: VecDeque::new(),
            prompt_q: VecDeque::new(),
            slot_owner: vec![None; batch],
            sinks,
            // `SessionTask::spawn` sets it from its own `render` parameter (C1a); a task built
            // here without one (the unit tests) has no render, so a message list is refused.
            render: None,
            ends,
            origin: Instant::now(),
            marker,
            ctl_closed: false,
            suspend,
            tm9,
            generation,
            // `SessionTask::spawn` sets it from the `tx` it makes for the pumps (C1a round 3b);
            // a task built here has no way back into the loop, so no encode is spawned.
            wake: None,
        }
    }

    /// The task's one loop: a line, a request, or a deadline; ends when the lines are over
    /// and every core with it, or when nobody can submit any more.
    pub(super) async fn run(
        mut self,
        mut events: mpsc::UnboundedReceiver<Event>,
        mut requests: mpsc::UnboundedReceiver<SessionJob>,
    ) {
        // F7: once the request channel is closed it answers `None` at once on every turn,
        // so the `biased` select would pick it over `events` forever and spin (the reader
        // threads block on `self.lines.get`, P505-510, and never re-poll an empty source).
        // After the first `None` the request arm is disabled and the loop keeps serving the
        // live cores' events until the control stream ends.
        let mut requests_open = true;
        loop {
            let stopped = self.stopped_states();
            let watch_stops = !stopped.is_empty();
            tokio::select! {
                biased;
                event = events.recv() => if let Some(event) = event {
                    self.ctl_event(event).await;
                } else {
                    // Every reader's `finally` (P574-583) put its `None` and ended: a
                    // still-live core and any buffered request were not sent - end them
                    // before the task stops (F2).
                    self.abandon(&mut requests);
                    break;
                },
                job = requests.recv(), if requests_open => if let Some(job) = job {
                    self.ctl_job(job).await;
                } else {
                    requests_open = false;
                    if self.ctl_closed {
                        break;
                    }
                },
                // A consumer's cancel or its leaving, seen the moment it happens
                // (`session_run_watch`): its `Event` and the `close()` at the yield are one wake here.
                () = stop_wake(stopped), if watch_stops => self.deliver_stops().await,
                () = sleep_to(self.ctl_wake(self.wake())) => { self.tick().await; self.ctl_timeout(); self.enc_timeout(); },
            }
            self.settle().await;
            // `MV1b` slice 5: the encode jobs waiting for the lines take the next
            // free moment - after every settle, so a command's answer, a core's
            // end or the previous encode's reply all let the next one start.
            self.pump_enc().await;
            // A sink stop raised in this iteration's `act` carries no shared bit to wake
            // `stop_wake`: the task delivers it right after the batch that raised it.
            if self.sink_stop_due() {
                self.deliver_stops().await;
            }
            if self.ctl_closed && self.cores.iter().all(Option::is_none) {
                break;
            }
        }
        // A queued solo request or a request still buffered on the channel never reached a
        // live engine: the lines are over, so it was not sent (the `Died` of `generate`'s
        // `alive()` raise, P2020,2024 / `_take_control`'s raise, P1355-1357).
        self.abandon(&mut requests);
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
    /// flag would re-arm the watch until the core ends. A core whose request side is gone
    /// (`LE1b` r1c F1) has no ear owed: its consumer has already heard the last word.
    fn stopped_states(&self) -> Vec<(Arc<GenState>, u8)> {
        let mut states: Vec<_> = self
            .cores
            .iter()
            .flatten()
            .filter_map(|live| {
                live.req
                    .as_ref()
                    .map(|req| (Arc::clone(req.producer.state()), req.stop_delivered))
            })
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

/// The stop `state` carries that `delivered` does not cover yet. A hang-up owes BOTH bits
/// (`LE1b` r1c4, M1): Python's disconnect is `cancel.set()` THEN `close()` (handler.py
/// 376-385, 1128-1130), so the core needs the `Input::Cancel` before its `Input::ConsumerLeft`.
/// Even when a sink stop's earlier `ConsumerLeft` already set the leaving bit, the missing
/// `Cancel` still owes a wake. The two wake conditions must stay in step with
/// `deliver_stops`' inputs: a state the watch calls undelivered but `deliver_stops` delivers
/// nothing for would resolve `stop_wake` forever and the biased `select!` spin on it.
fn undelivered(state: &GenState, delivered: u8) -> bool {
    if state.consumer_left() {
        delivered & (crate::generate::STOP_CANCEL | crate::generate::STOP_LEFT)
            != crate::generate::STOP_CANCEL | crate::generate::STOP_LEFT
    } else {
        state.cancelled() && delivered & crate::generate::STOP_CANCEL == 0
    }
}

#[cfg(test)]
mod tests;
