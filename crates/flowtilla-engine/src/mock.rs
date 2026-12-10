//! Mock engine: a token-level stand-in for a real LLM engine.
//!
//! Port of BASALT `serve/engine/mock.py:1-82`. A `MockEngine` holds one or more
//! pre-tokenized scripts and replays them as generated token streams, with an
//! optional per-token delay, batch admission (`serve/engine/slots.py:21-45`)
//! and cooperative cancellation through `GenState`.

#![allow(clippy::disallowed_types)]

use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use flowtilla_models::byte_tok::ByteTokenizer;
use tokio::sync::{mpsc, Semaphore, SemaphorePermit};

use crate::generate::{GenState, Sampling};

/// `serve/util/text.py` `IM_END`: the end-of-turn marker appended to every script.
pub const IM_END: &str = "<|im_end|>";

/// Knobs for [`MockEngine`], mirroring the `__init__` keyword arguments of mock.py:22-34.
#[derive(Clone, Copy, Debug)]
pub struct MockOptions {
    /// Context window advertised by the engine (default 32768).
    pub max_context: u32,
    /// Pause before each emitted token (default 0: no delay).
    pub delay: Duration,
    /// Max concurrent generating requests; `< 2` means 0: no admission control.
    pub batch: usize,
}

impl Default for MockOptions {
    fn default() -> Self {
        Self {
            max_context: 32768,
            delay: Duration::ZERO,
            batch: 0,
        }
    }
}

/// Why building a [`MockEngine`] failed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MockError {
    /// No scripts were given.
    NoScripts,
    /// A script failed to tokenize.
    Tokenize(String),
}

impl fmt::Display for MockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoScripts => write!(f, "mock engine needs at least one script"),
            Self::Tokenize(msg) => write!(f, "cannot tokenize script: {msg}"),
        }
    }
}

impl Error for MockError {}

/// Route: picks the script index used for a prompt.
pub type Route = Box<dyn Fn(&[u32]) -> usize + Send + Sync>;

/// The re-check period while waiting for admission (mock.py:46 `cv.wait(0.05)`).
const POLL: Duration = Duration::from_millis(50);

#[derive(Debug)]
struct Log {
    requests: Vec<(Vec<u32>, Sampling)>,
    last_prompt: Vec<u32>,
    script: Vec<u32>,
    turns: usize,
    busy: usize,
    peak: usize,
}

/// Admission ended in mock.py:47-48: the request was cancelled while waiting
/// and returns without generating.
struct Cancelled;

/// Counts one admitted generation for `busy`/`peak` while alive (batch mode only).
struct Busy<'a> {
    log: &'a Mutex<Log>,
    counting: bool,
}

impl<'a> Busy<'a> {
    fn enter(log: &'a Mutex<Log>, counting: bool) -> Self {
        if counting {
            let mut guard = log.lock().unwrap_or_else(PoisonError::into_inner);
            guard.busy += 1;
            if guard.busy > guard.peak {
                guard.peak = guard.busy;
            }
        }
        Self { log, counting }
    }
}

impl Drop for Busy<'_> {
    fn drop(&mut self) {
        if self.counting {
            let mut guard = self.log.lock().unwrap_or_else(PoisonError::into_inner);
            guard.busy -= 1;
        }
    }
}

/// Engine replaying pre-tokenized scripts; see the module docs.
pub struct MockEngine {
    scripts: Vec<Vec<u32>>,
    max_context: u32,
    delay: Duration,
    route: Option<Route>,
    permits: Option<Arc<Semaphore>>,
    waiting: AtomicUsize,
    log: Mutex<Log>,
}

impl MockEngine {
    /// mock.py:22-34: each script is tokenized with `parse_special` and `IM_END`'s
    /// ids appended.
    ///
    /// # Errors
    ///
    /// [`MockError::Tokenize`] when a script or `IM_END` fails to tokenize,
    /// [`MockError::NoScripts`] when `scripts` is empty.
    pub fn from_scripts(tok: &ByteTokenizer, scripts: &[String], opts: MockOptions) -> Result<Self, MockError> {
        let im_end = tok
            .encode(IM_END, true, &[], &[])
            .map_err(|e| MockError::Tokenize(e.to_string()))?;
        let mut all = Vec::with_capacity(scripts.len());
        for script in scripts {
            let mut ids = tok
                .encode(script, true, &[], &[])
                .map_err(|e| MockError::Tokenize(e.to_string()))?;
            ids.extend_from_slice(&im_end);
            all.push(ids);
        }
        Self::from_ids(all, opts)
    }

    /// The same from already-tokenized scripts (`IM_END` already appended): the
    /// caller's tokenizer.
    ///
    /// # Errors
    ///
    /// [`MockError::NoScripts`] when `scripts` is empty.
    pub fn from_ids(scripts: Vec<Vec<u32>>, opts: MockOptions) -> Result<Self, MockError> {
        if scripts.is_empty() {
            return Err(MockError::NoScripts);
        }
        let batch = if opts.batch < 2 { 0 } else { opts.batch };
        // mock.py:33: `self.script` starts as the first script.
        let first_script = scripts[0].clone();
        Ok(Self {
            scripts,
            max_context: opts.max_context,
            delay: opts.delay,
            route: None,
            permits: (batch > 0).then(|| Arc::new(Semaphore::new(batch))),
            waiting: AtomicUsize::new(0),
            log: Mutex::new(Log {
                requests: Vec::new(),
                last_prompt: Vec::new(),
                script: first_script,
                turns: 0,
                busy: 0,
                peak: 0,
            }),
        })
    }

    /// Set the route used to pick a script per prompt (mock.py `_route`).
    #[must_use]
    pub fn with_route(mut self, route: Route) -> Self {
        self.route = Some(route);
        self
    }

    #[must_use]
    pub fn max_context(&self) -> u32 {
        self.max_context
    }

    /// Whether requests generate in a batch (mock.py 25-26: `batch >= 2`, else 0) - the
    /// `getattr(self.engine, "batch", 0)` the reasoning ban reads (basalt @ 0db0a4faa,
    /// serve/service.py 2241).
    #[must_use]
    pub fn batched(&self) -> bool {
        self.permits.is_some()
    }

    /// Requests waiting for admission, not yet admitted (slots.py queue depth).
    #[must_use]
    pub fn queue_depth(&self) -> usize {
        self.waiting.load(Ordering::SeqCst)
    }

    /// Max simultaneous admitted generations (counted in batch mode only).
    #[must_use]
    pub fn peak(&self) -> usize {
        self.log().peak
    }

    /// Every prompt and sampling seen, in arrival order (recorded at the start
    /// of `_run`, after admission, as in Python).
    #[must_use]
    pub fn requests(&self) -> Vec<(Vec<u32>, Sampling)> {
        self.log().requests.clone()
    }

    /// The prompt of the last request admitted into `_run`.
    #[must_use]
    pub fn last_prompt(&self) -> Vec<u32> {
        self.log().last_prompt.clone()
    }

    /// The last script chosen (`self.script` in Python).
    #[must_use]
    pub fn script(&self) -> Vec<u32> {
        self.log().script.clone()
    }

    /// mock.py:39-82. Returns the token ids in order through a tokio mpsc
    /// receiver, from a task this spawns; must be called inside a tokio
    /// runtime. Each token is sent after the delay (when non-zero), and the
    /// stream stops early when `state.is_cancelled()`. With `batch >= 2`, at
    /// most `batch` requests generate at once, the rest wait in arrival order
    /// (tokio's `Semaphore` is FIFO-fair); a request cancelled while waiting
    /// returns without generating, as mock.py:47-48 does. A route index out of
    /// range is Python's `IndexError`: the request is recorded and nothing is
    /// sent.
    pub fn generate(
        self: &Arc<Self>,
        ids: Vec<u32>,
        max_new: usize,
        sampling: Sampling,
        state: Arc<GenState>,
    ) -> mpsc::Receiver<u32> {
        let (tx, rx) = mpsc::channel(1);
        let engine = Arc::clone(self);
        tokio::spawn(async move {
            engine.run(ids, max_new, sampling, state, tx).await;
        });
        rx
    }

    fn log(&self) -> MutexGuard<'_, Log> {
        self.log.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Admission through the batch semaphore (slots.py:21-45: `join`, then
    /// `may_go` FIFO; the Semaphore's wait queue is FIFO-fair). `Ok(None)` is
    /// no admission control (mock.py:40-42: straight to `_run`);
    /// `Err(Cancelled)` is mock.py:47-48: cancelled while waiting, so the
    /// request returns without generating.
    async fn admit(&self, state: &GenState) -> Result<Option<SemaphorePermit<'_>>, Cancelled> {
        let Some(sem) = self.permits.as_ref() else {
            return Ok(None); // mock.py:40-42: no batch, straight to `_run`
        };
        self.waiting.fetch_add(1, Ordering::SeqCst);
        // `biased`: a free slot wins over the cancel poll, as mock.py:45 checks
        // the slot condition before looking at the cancel event.
        let got = tokio::select! {
            biased;
            permit = sem.acquire() => Some(permit),
            () = wait_cancelled(state) => None,
        };
        self.waiting.fetch_sub(1, Ordering::SeqCst);
        match got {
            Some(Ok(permit)) => Ok(Some(permit)),
            // The Semaphore is never closed, so `Err` cannot come; `None` is
            // the cancel branch, mock.py:47-48.
            Some(Err(_)) | None => Err(Cancelled),
        }
    }

    /// mock.py:51-59: record the request, then choose the script
    /// (mock.py:61-76). `None` on a route index out of range (`IndexError`).
    fn begin_run(&self, prompt: &[u32], sampling: Sampling) -> Option<Vec<u32>> {
        let mut log = self.log();
        log.requests.push((prompt.to_vec(), sampling));
        log.last_prompt = prompt.to_vec();
        let idx = if let Some(route) = &self.route {
            route(prompt)
        } else if self.scripts.len() > 1 {
            let idx = log.turns.min(self.scripts.len() - 1);
            log.turns += 1;
            idx
        } else {
            0
        };
        let script = self.scripts.get(idx).cloned();
        if let Some(script) = &script {
            log.script.clone_from(script);
        }
        script
    }

    /// The whole request: admission (mock.py:41-48), then `_run`
    /// (mock.py:51-82) with busy/peak counted around it in batch mode
    /// (mock.py:49-50, 58-61).
    async fn run(
        self: Arc<Self>,
        prompt: Vec<u32>,
        max_new: usize,
        sampling: Sampling,
        state: Arc<GenState>,
        tx: mpsc::Sender<u32>,
    ) {
        // The slot permit rides along until the stream ends (mock.py:58-61).
        let _slot = match self.admit(&state).await {
            Ok(permit) => permit,
            Err(Cancelled) => return,
        };
        let _busy = Busy::enter(&self.log, self.permits.is_some());
        let Some(script) = self.begin_run(&prompt, sampling) else {
            return;
        };
        for &token in script.iter().take(max_new) {
            if state.cancelled() {
                return;
            }
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            // The send stands where Python's `yield` does: Python's generator
            // hands a token only when the consumer pulls, so a cancel that
            // lands after the previous token (mock.py:78-81) is seen by the
            // next `next()`, which returns without one. Reserve the slot
            // first, look at the cancel flag once the reserve comes back, and
            // only then hand the token over: a cancel during a blocked send
            // stops the stream before the token goes out, never after it.
            if state.cancelled() {
                return;
            }
            let Ok(permit) = tx.reserve().await else {
                return;
            };
            if state.cancelled() {
                return;
            }
            permit.send(token);
        }
    }
}

/// Resolves once `state` reports a cancel, re-checking every `POLL` like the
/// `cv.wait(timeout=0.05)` of mock.py:46-48.
async fn wait_cancelled(state: &GenState) {
    loop {
        if state.cancelled() {
            return;
        }
        tokio::time::sleep(POLL).await;
    }
}

// `pub mod`, not `mod` + `pub use`: the child takes `MockEngine` from this
// module, and a `pub use` here would close the `mock <-> mock::backend`
// module cycle the workspace's `cycles` gate forbids.
pub mod backend;
