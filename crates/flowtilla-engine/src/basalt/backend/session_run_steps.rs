//! What one event does to the cores (the [`Task`] of [`session_run`](super::session_run), split by
//! the 400-line rule): where each routed line goes, what a core's [`Output`]s cost, and what an
//! event settles - the control lines their holder had not read, and the board every waiter looks
//! at again.
//!
//! The routing is the Python's, line for line: `_control` under the `self.ctl` lock (P1070-1164),
//! `prompt_lock` for the held-prompt answers (P1885) and `slot_thread` for a slot's queue
//! (P2000-2007, P1749).

use std::sync::atomic::Ordering;
use std::time::Duration;

use crate::basalt::session::batch::BatchCore;
use crate::basalt::session::{End, Input, Output};
use crate::basalt::wire::{Command, EngineLine};

use super::owner;
use super::session_map::{claimed, cost_of, engine_error, spec_of};
use super::session_run::{Channel, Event, Live, Mark, Task, SETTLE_ROUNDS};
use super::session_task::SessionRequest;

impl Task {
    pub(super) async fn on_event(&mut self, event: Event) {
        match event {
            Event::Ctl(line) => self.pending_ctl.push_back(line.text),
            // `_hold_prompt`'s reply wait (P1902): the next hold in the order they were written.
            Event::Prompt(line) => {
                if let Some(id) = self.next_prompt() {
                    self.step(id, Input::Prompt(EngineLine::parse(&line.text))).await;
                }
            }
            Event::Slot(slot, line) => {
                self.board.slot_ends = self.ends.load(Ordering::Relaxed);
                if let Some(id) = self.slot_owner.get(slot).copied().flatten() {
                    self.step(id, Input::Slot(EngineLine::parse(&line.text))).await;
                }
            }
            // EOF is the `None` the reader's `finally` puts in every queue (P574-583): the request
            // that was not sent, the run cut short, the drain that ends "gone".
            Event::Closed(Channel::Ctl) => {
                self.ctl_closed = true;
                for id in self.live() {
                    self.step(id, Input::Eof).await;
                }
            }
            Event::Closed(Channel::Prompt) => {
                if let Some(id) = self.next_prompt() {
                    self.step(id, Input::Eof).await;
                }
            }
            Event::Closed(Channel::Slot(slot)) => {
                if let Some(id) = self.slot_owner.get(slot).copied().flatten() {
                    self.step(id, Input::Eof).await;
                }
            }
        }
    }

    /// A new request: its `SessionSpec`, its `BatchCore`, and the held prompt the core sends first
    /// (P1883-1898).
    pub(super) async fn add(&mut self, request: SessionRequest) {
        let SessionRequest { request, producer } = request;
        let spec = match spec_of(&request) {
            Ok(spec) => spec,
            Err(error) => {
                producer.error(error);
                producer.end();
                return;
            }
        };
        let (core, start) = BatchCore::start(&spec, &self.facts, self.now());
        // A core's place is its id for its whole life: a free place is taken, else the table grows.
        let free = self.cores.iter().position(Option::is_none);
        let id = free.unwrap_or_else(|| {
            self.cores.push(None);
            self.cores.len() - 1
        });
        if let Some(empty) = self.cores.get_mut(id) {
            *empty = Some(Live {
                core: Box::new(core),
                sink: (self.sinks)(),
                producer,
            });
        }
        self.act(id, start).await;
    }

    /// Feed one input to one core and act on everything it asks for. The core goes when it is
    /// `finished()` - after its drain, not at its `End` (design "keep stepping a core after its
    /// End until `finished()`").
    pub(super) async fn step(&mut self, id: usize, input: Input) {
        let held_lines = self.board.ctl_free;
        let now = self.now();
        let mut out = Vec::new();
        if let Some(live) = self.cores.get_mut(id).and_then(Option::as_mut) {
            live.core.step(now, input, &mut self.board, &mut out);
        }
        self.act(id, out).await;
        // The `self.ctl` lock moved inside this core's step: it is the new holder, or the holder
        // that just gave the lines back (P1359 acquire, P1393 release).
        match (held_lines, self.board.ctl_free) {
            (true, false) => self.ctl_owner = Some(id),
            (false, true) if self.ctl_owner == Some(id) => self.ctl_owner = None,
            _ => {}
        }
        if self
            .cores
            .get(id)
            .and_then(Option::as_ref)
            .is_some_and(|live| live.core.finished())
        {
            self.drop_core(id);
        }
    }

    /// Everything the world owes the cores for one batch of [`Output`]s.
    pub(super) async fn act(&mut self, id: usize, outputs: Vec<Output>) {
        for output in outputs {
            match output {
                Output::Send(cmd) => self.send(id, cmd).await,
                Output::Token { id: token, logprobs } => {
                    if let Some(live) = self.cores.get_mut(id).and_then(Option::as_mut) {
                        let delta = live.sink.push(u32::try_from(token).unwrap_or(u32::MAX), logprobs);
                        // A cancel and a full channel are R3b: the cancel reaches the core as
                        // `Input::Cancel`, and the too-slow request is ended as one.
                        live.producer.delta(&delta).ok();
                    }
                }
                // The heartbeat and the read-progress note are the stream's keepalive and the
                // request's own display: R3b and R6.
                Output::Heartbeat | Output::Progress(_) => {}
                // `_kill_silent` (P2170-2180): the engine that lost step goes, through its owner;
                // marking it silent so the next request restarts it is R3b.
                Output::KillEngine { .. } => owner::stop_now(&self.door),
                Output::End(end) => self.finish(id, end),
            }
        }
    }

    /// One stdin write, in the order the cores asked for it (`Send` is a core's only way out and
    /// the owner thread is the sole writer). A failed write is passed over like the Python's
    /// `except OSError: pass` (P490-491): the engine's own end arrives as EOF.
    async fn send(&mut self, id: usize, cmd: Command) {
        if let Some(slot) = claimed(&cmd) {
            if let Some(slot_owner) = self.slot_owner.get_mut(slot) {
                *slot_owner = Some(id);
            }
        }
        // `prompt_lock`: the next reply belongs to this hold (P1885).
        if matches!(cmd, Command::Prompt { .. } | Command::PromptI { .. }) {
            self.prompt_q.push_back(id);
        }
        let (head, body) = cmd.to_parts();
        let mut bytes = head.into_bytes();
        bytes.push(b'\n');
        if let Some(raw) = body {
            bytes.extend_from_slice(&raw);
        }
        owner::request_write_bytes(&self.door, &bytes).await;
    }

    /// The `End`: the sink's last text, then the request's end on its own stream - and the engine
    /// has released the request, so [`Producer::end`](crate::generate::Producer::end) goes
    /// whatever ended it. The core STAYS: its `finally` still reads lines, and [`Task::step`] drops
    /// it when it reports `finished()` (design "keep stepping a core after its End until
    /// `finished()`").
    fn finish(&mut self, id: usize, end: End) {
        let Some(live) = self.cores.get_mut(id).and_then(Option::as_mut) else {
            return;
        };
        match end {
            End::Done { last } => {
                let (finish, usage, timings) = cost_of(&last);
                let tail = live.sink.finish();
                live.producer.delta(&tail).ok();
                live.producer.done(finish, usage, timings);
            }
            End::Error(session_error) => live.producer.error(engine_error(&session_error)),
        }
        live.producer.end();
    }

    /// The core is gone, and with it its slot's ownership, its place in the prompt line and the
    /// control lines. The lines go back in the core's own `finally` before its end; clearing here
    /// is the guard, not the release.
    fn drop_core(&mut self, id: usize) {
        if self.cores.get(id).and_then(Option::as_ref).is_none() {
            return;
        }
        self.cores[id] = None;
        self.prompt_q.retain(|&waiter| waiter != id);
        for slot_owner in &mut self.slot_owner {
            if *slot_owner == Some(id) {
                *slot_owner = None;
            }
        }
        if self.ctl_owner == Some(id) {
            self.ctl_owner = None;
        }
    }

    /// The control lines go to their holder and nowhere else (`_control` reads `self.lines` under
    /// the `self.ctl` lock, P1070-1164); a line that came while nobody held them waits for the
    /// next holder, exactly as it waits in `self.lines`.
    async fn drain_ctl(&mut self) {
        while let Some(id) = self.ctl_owner {
            let Some(text) = self.pending_ctl.pop_front() else {
                break;
            };
            self.step(id, Input::Ctl(EngineLine::parse(&text))).await;
        }
    }

    /// The next core waiting for a held-prompt reply, forgetting the ones that went away.
    fn next_prompt(&mut self) -> Option<usize> {
        while let Some(id) = self.prompt_q.pop_front() {
            if self.cores.get(id).and_then(Option::as_ref).is_some() {
                return Some(id);
            }
        }
        None
    }

    /// The cores whose wake came: a silence window, a heartbeat, a slot or room wait
    /// (`Core::deadline()`, invariant 5).
    pub(super) async fn tick(&mut self) {
        for id in 0..self.cores.len() {
            let due = self
                .cores
                .get(id)
                .and_then(Option::as_ref)
                .and_then(|live| live.core.deadline())
                .is_some_and(|deadline| self.now() >= deadline);
            if due {
                self.step(id, Input::Tick).await;
            }
        }
    }

    /// When the soonest core must see its `Tick`; `None` when no core watches a clock.
    pub(super) fn wake(&self) -> Option<Duration> {
        let now = self.now();
        let earliest = self
            .cores
            .iter()
            .flatten()
            .filter_map(|live| live.core.deadline())
            .min()?;
        Some(earliest.0.saturating_sub(now.0))
    }

    /// What one event may have unlocked: the control lines their holder has not read yet, and the
    /// board's `notify_all()` - every move of the shared board is looked at by every core (the
    /// free-slot wait P1622, the room wait P1711 and the line-taking loop P1355). Both can move
    /// the other, so they run until the world stands still.
    pub(super) async fn settle(&mut self) {
        for _ in 0..SETTLE_ROUNDS {
            self.drain_ctl().await;
            if Mark::of(&self.board) == self.marker {
                break;
            }
            self.marker = Mark::of(&self.board);
            for id in self.live() {
                self.step(id, Input::BoardChanged).await;
            }
        }
    }
}
