//! The generation surface: what a handler submits to one replica's engine and
//! what comes back (`docs/design.md` §3.2, §5.4).
//!
//! One request owns one **bounded** token channel. The engine side never awaits
//! it: a request whose channel is full is cancelled as too slow, so one stalled
//! client can never stall the session, the stdout reader or the engine's pipe
//! (`docs/design.md` §3.2). Dropping the [`GenStream`] cancels the request —
//! the Python's `chunks.close()` ahead of `router.leave` (`serve/handler.py`
//! L1108) — and the engine side reports the end once, through [`GenEvent`].
//!
//! This module depends on nothing but [`crate::outcome`], so
//! [`crate::backend`] can build on it without the two modules forming a cycle
//! (`crates/flowtilla-workspace-checks/tests/cycles.rs`). For the same reason
//! [`Lease`] carries the replica and the generation as plain `u64`: the
//! router's `ReplicaId` and `Generation` are newtypes over `u64`, and the lease
//! crosses the crate boundary as the numbers the grant named.
//!
//! Python: `Service.run`'s chunk generator and its `finally` (`serve/service.py`),
//! and the `SwapEngine.generate` reply hold of `serve/tests/test_router.py`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{mpsc, Notify};

use crate::outcome::EngineError;

/// The fixed capacity of one request's token channel.
///
/// Flowtilla choice: `docs/design.md` §3.2 names the bound's kind but not its
/// number. 64 tokens is one SSE frame per token with a whole paragraph of
/// slack: a client that reads every frame never fills it, and one that stops
/// reading fills it inside a paragraph and is cancelled as too slow rather
/// than allowed to grow the session's memory.
pub const TOKEN_CHANNEL_CAPACITY: usize = 64;

/// How often the bounded waits look again.
///
/// The same 10 ms step the fake's gates poll with
/// ([`GATE_WAIT_S`][crate::fake_api::GATE_WAIT_S]): a `Notify` registration can
/// be missed between the check and the wait, so every bounded wait here polls.
const POLL: Duration = Duration::from_millis(10);

/// One request's right to run on one replica, with the generation its engine
/// was started under (`docs/design.md` §3.2: "a session refuses a lease of an
/// older generation").
///
/// Python: adapted: the Python's `Turn` names its `Service` and a bool
/// `generation` (`serve/router.py` L129-136), so it cannot go stale; design.md
/// §4.1 asks for "no turn on a stale generation", and the lease is where the
/// engine checks it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Lease {
    /// The replica the request was granted to (the router's `ReplicaId.0`).
    pub replica: u64,
    /// The generation that replica's engine was started under
    /// (the router's `Generation.0`).
    pub generation: u64,
}

/// What one request asks the engine to generate.
///
/// Python: the arguments of `Service.run`'s `generate` call
/// (`serve/service.py`): the rendered prompt and the token cap. The sampling
/// words, the session and the grammar belong to the Basalt adapter (phase 2);
/// the router path needs these two.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenRequest {
    /// The rendered prompt text.
    pub prompt: String,
    /// The most new tokens to generate; 0 means the rest of the context.
    pub max_new: u32,
}

/// Why a generation stopped, in the engine's own words.
///
/// Python: the `finish` field of the engine's `DONE` line, which is
/// `stop|length|cancel|error|room` (`docs/design.md` §5.3,
/// `serve/engine/process.py` L739-756). The `OpenAI` mapping (`"length"` for
/// the cap and the room, `"stop"` for everything else) is
/// `serve/api/openai.py` L52-55 and belongs to the API layer, not here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// The engine reached the end of the reply.
    Stop,
    /// The token cap or the context room ran out.
    Length,
    /// The request was cancelled: the client went away or the channel filled.
    Cancel,
    /// The engine failed the request.
    Error,
}

impl FinishReason {
    /// The word the engine's `DONE` line carries.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Cancel => "cancel",
            Self::Error => "error",
        }
    }
}

/// One thing a generation reports.
///
/// Python: what `Service.run` yields — a token, the end, or the error — and the
/// `("gen", name)` / `("done", name)` pair the Python's fake engines record
/// around it (`serve/tests/test_router.py` L74-88).
#[derive(Debug, Clone)]
pub enum GenEvent {
    /// One decoded token's text.
    Token(String),
    /// The request ended and the engine released it: the word the router's
    /// `RequestEnded` is sent on (`docs/design.md` §3.2).
    Done {
        /// Why.
        finish_reason: FinishReason,
    },
    /// The engine failed the request.
    Error(EngineError),
}

/// The shared half of one request: the cancel the consumer raises, the end
/// the engine side reports, and the **terminal event carried outside the
/// bounded token channel**.
///
/// The terminal event rides beside the channel and not only through it
/// (review item 2): a producer whose channel is full drops its tokens as too
/// slow, as the bound is there to do, but "ended, and why" must never be the
/// event that gets dropped - Python's per-request queue is unbounded and its
/// stream always ends (`serve/handler.py` 1070-1083 always writes `[DONE]`).
/// The [`GenStream`] reads this slot at its tail, after the channel is spent.
#[derive(Debug, Default)]
pub struct GenState {
    cancel: AtomicBool,
    ended: AtomicBool,
    notify: Notify,
    terminal: std::sync::OnceLock<GenEvent>,
}

impl GenState {
    /// A fresh, un-cancelled, un-ended state.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Ask the request to stop: the client went away, the handler let go, or
    /// the token channel filled.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    /// Whether a cancel was asked for.
    #[must_use]
    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }

    /// Report that the engine has released the request, whatever ended it.
    pub fn end(&self) {
        self.ended.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    /// Whether the engine has released the request.
    #[must_use]
    pub fn ended(&self) -> bool {
        self.ended.load(Ordering::SeqCst)
    }

    /// Wait, bounded by `limit`, for the engine to release the request.
    ///
    /// `docs/design.md` §3.2: the turn ends when the engine says the request
    /// ended, so a handler that let go must still learn *that* before it tells
    /// the router. Past the bound the answer is `false` and the caller decides
    /// (the router's own bound then applies).
    pub async fn wait_ended(&self, limit: Duration) -> bool {
        let deadline = std::time::Instant::now() + limit;
        loop {
            if self.ended() {
                return true;
            }
            if std::time::Instant::now() >= deadline {
                return false;
            }
            let _ = tokio::time::timeout(POLL, self.notify.notified()).await;
        }
    }
}

/// A generation in flight: the tokens as they come, and the cancel that ends
/// them.
///
/// Dropping it cancels the request (`docs/design.md` §3.2: dropping the
/// handler's guard only sends the cancel; the engine side still reports the
/// end). The engine side owns the request from then on.
#[derive(Debug)]
pub struct GenStream {
    events: mpsc::Receiver<GenEvent>,
    state: Arc<GenState>,
    /// Whether a terminal event has been handed out - through the channel or
    /// from [`GenState`]'s slot. The slot is read once, after the channel is
    /// spent, and never twice.
    terminal_delivered: bool,
}

impl GenStream {
    /// The shared half, so a caller can wait for the engine's end after it
    /// stopped reading.
    #[must_use]
    pub fn state(&self) -> &Arc<GenState> {
        &self.state
    }

    /// The next event, or `None` once the engine side is gone without reporting
    /// an end (which [`GenState::wait_ended`] then answers).
    ///
    /// A terminal event the full channel could not carry is read from
    /// [`GenState`]'s slot at the tail, so the stream's last event is the
    /// engine's own end whenever the engine reported one.
    pub async fn next(&mut self) -> Option<GenEvent> {
        if let Some(event) = self.events.recv().await {
            if matches!(event, GenEvent::Done { .. } | GenEvent::Error(_)) {
                self.terminal_delivered = true;
            }
            return Some(event);
        }
        if self.terminal_delivered {
            return None;
        }
        let late = self.state.terminal.get().cloned();
        if late.is_some() {
            self.terminal_delivered = true;
        }
        late
    }

    /// Ask the engine to stop decoding this request.
    pub fn cancel(&self) {
        self.state.cancel();
    }

    /// Wait, bounded by `limit`, for the engine to release the request.
    pub async fn wait_ended(&self, limit: Duration) -> bool {
        self.state.wait_ended(limit).await
    }
}

impl Drop for GenStream {
    fn drop(&mut self) {
        self.state.cancel();
    }
}

/// Why the engine side stopped producing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stopped {
    /// The consumer went away, or the request was cancelled.
    Cancelled,
    /// The request's token channel is full: cancelled as too slow
    /// (`docs/design.md` §3.2: "a request whose channel is full is cancelled as
    /// too slow, so one stalled client can never stall the session").
    TooSlow,
}

/// The engine side of one request: the tokens out and the cancel and the end.
///
/// Every send is a `try_send`: the engine side never awaits a per-request
/// channel (`docs/design.md` §3.2).
#[derive(Debug)]
pub struct Producer {
    tx: mpsc::Sender<GenEvent>,
    state: Arc<GenState>,
}

impl Producer {
    /// One decoded token.
    ///
    /// # Errors
    ///
    /// [`Stopped::Cancelled`] when the consumer went away or a cancel was
    /// asked for, [`Stopped::TooSlow`] when the channel is full — in which case
    /// the cancel is raised here, so the request really is over.
    pub fn token(&self, text: &str) -> Result<(), Stopped> {
        if self.state.cancelled() {
            return Err(Stopped::Cancelled);
        }
        match self.tx.try_send(GenEvent::Token(text.to_string())) {
            Ok(()) => Ok(()),
            Err(mpsc::error::TrySendError::Full(_)) => {
                self.state.cancel();
                Err(Stopped::TooSlow)
            }
            Err(mpsc::error::TrySendError::Closed(_)) => Err(Stopped::Cancelled),
        }
    }

    /// Report the end of the request, with why.
    ///
    /// The event goes into [`GenState`]'s terminal slot first and into the
    /// channel as far as it fits: a full channel may drop it there, never
    /// from the request's end.
    pub fn done(&self, finish_reason: FinishReason) {
        let event = GenEvent::Done { finish_reason };
        let _ = self.state.terminal.set(event.clone());
        let _ = self.tx.try_send(event);
    }

    /// Report that the engine failed the request.
    ///
    /// Carried like [`Producer::done`]: the slot first, the channel after.
    pub fn error(&self, error: EngineError) {
        let event = GenEvent::Error(error);
        let _ = self.state.terminal.set(event.clone());
        let _ = self.tx.try_send(event);
    }

    /// Whether a cancel was asked for: check between tokens and stop.
    #[must_use]
    pub fn cancelled(&self) -> bool {
        self.state.cancelled()
    }

    /// The shared half, so the engine side can report its own end.
    #[must_use]
    pub fn state(&self) -> &Arc<GenState> {
        &self.state
    }

    /// Report that the engine has released the request. Call this whatever
    /// ended the production: a `DONE`, an error, a cancel or a too-slow channel.
    pub fn end(&self) {
        self.state.end();
    }
}

/// One request's bounded token channel: the consumer's [`GenStream`] and the
/// engine side's [`Producer`].
///
/// Python: the per-request queue the Python's `ProcessEngine` answers each
/// `generate` into (`serve/engine/process.py`), which the handler reads and
/// closes.
#[must_use]
pub fn channel() -> (GenStream, Producer) {
    let (tx, rx) = mpsc::channel(TOKEN_CHANNEL_CAPACITY);
    let state = GenState::new();
    (
        GenStream {
            events: rx,
            state: Arc::clone(&state),
            terminal_delivered: false,
        },
        Producer { tx, state },
    )
}
