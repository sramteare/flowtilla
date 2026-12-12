//! `MockBackend`: the scripted [`MockEngine`] as a [`Backend`] over the LE1 sink.
//!
//! The engine replays scripts as token ids (`basalt @ 0db0a4faa,
//! serve/engine/mock.py` 1-82); here every token goes through the request's
//! [`TokenSink`](crate::basalt::backend::session_task::TokenSink) exactly as the Basalt session does: the push loop
//! (`crate::basalt::backend::session_run_steps` 192-212 - push, hand the Delta
//! to the producer, read `wants_stop`) and the end (269-296 - `sink.finish`,
//! the last Delta, the sink's reasoning count into the usage, the stop string
//! on the `Done`), which mirrors `Service.run`'s token loop
//! (`basalt @ 0db0a4faa, serve/service.py` 1718-1750, 2060-2100).
//! The process-less shape follows `FakeBackend` (`crate::fake` 345-906).

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use std::sync::Arc;

use flowtilla_models::byte_tok::ByteTokenizer;
use tokio::sync::Notify;

use crate::backend::{Backend, Exit, Generation, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport};
use crate::basalt::backend::session_task::{SinkFacts, SinkMaker};
use crate::capabilities::{Capabilities, MemoryModel};
use crate::generate::{channel, FinishReason, GenRequest, GenState, GenStream, Lease, Prompt, Timings, Usage};
use crate::mock::MockEngine;
use crate::outcome::{EngineError, EngineResult};

/// The death note of an unloaded mock: there is no process and no log, only
/// the unload (`Backend::exited` waits for it).
const UNLOADED: &str = "the mock engine was unloaded";

/// The one thing a mock backend tracks: whether the engine stands, and under
/// which generation the last `start` put it (the `Exit` echo, `backend.rs`
/// 599-612); `death` wakes an `exited` waiter at the unload, as `FakeBackend`'s
/// `Shared::death` does (`crate::fake` 752-774).
#[derive(Debug, Default)]
struct Shared {
    dead: AtomicBool,
    generation: AtomicU64,
    death: Notify,
}

/// A [`Backend`] over a scripted [`MockEngine`]: no process, Ready at once,
/// and every request shaped through the [`SinkMaker`] exactly as the Basalt
/// session shapes it.
pub struct MockBackend {
    engine: Arc<MockEngine>,
    sinks: SinkMaker,
    /// The slot count `start` reports (see [`MockBackend::with_slots`]).
    slots: u32,
    shared: Arc<Shared>,
}

impl MockBackend {
    /// `engine` is the scripted engine; `sinks` makes each request's sink
    /// (production: `shaper_sinks(model)`). Without [`with_slots`]
    /// [`MockBackend::with_slots`], the Ready reports one slot.
    ///
    /// [`with_slots`]: MockBackend::with_slots
    #[must_use]
    pub fn new(engine: Arc<MockEngine>, sinks: SinkMaker) -> Self {
        Self {
            engine,
            sinks,
            slots: 1,
            shared: Arc::new(Shared::default()),
        }
    }

    /// Report the engine's batch as its slot count: `Ready::slots` is "the
    /// slots the engine opened" (`backend.rs` 291), and Python's slot line is
    /// read off the engine's own batch (`basalt @ 0db0a4faa, serve/server.py`
    /// 714: `slots_text(engine.batch, ...)`). `engine_batch` is the
    /// `MockOptions.batch` the engine was built with: a batch below 2 is no
    /// batch (`basalt @ 0db0a4faa, serve/engine/mock.py` 26), and an engine
    /// without one reports the readiness minimum of 1, never 0
    /// (`crate::openai_child::backend` 577-583).
    #[must_use]
    pub fn with_slots(mut self, engine_batch: usize) -> Self {
        self.slots = u32::try_from(engine_batch).unwrap_or(u32::MAX).max(1);
        self
    }

    /// The ids the mock engine generates on: `Tokens` as they are, `Text` as
    /// the byte ids of its own tokenizer (mock.py:18 `PromptText.ids()` - the
    /// engine tokenizes); `Messages` has no rendering here and is the
    /// request's fault, the 400 shape of `basalt/backend/session_map.rs`
    /// 126-130.
    fn ids_of(request: &GenRequest) -> EngineResult<Vec<u32>> {
        match &request.input {
            Prompt::Tokens(ids) => Ok(ids.clone()),
            Prompt::Text(text) => ByteTokenizer::new()
                .encode(text, true, &[], &[])
                .map_err(|e| request_fault(format!("the mock cannot tokenize the prompt: {e}"))),
            Prompt::Messages(_) => Err(request_fault(
                "the mock engine takes token ids or text prompts, not messages".to_string(),
            )),
        }
    }
}

/// A prompt the mock cannot take: the Python's 400 for a request the service
/// itself would have rendered (`serve/frontend.py` renders messages before
/// the engine; mock.py:51-53 only takes ids).
fn request_fault(message: String) -> EngineError {
    EngineError::Failed {
        status: Some(400),
        kind: "invalid_request_error".to_string(),
        message,
    }
}

impl Backend for MockBackend {
    /// No process to spawn, so NO spawn is reported: `on_spawn` stays
    /// uncalled. The router books whatever the report names
    /// (`flowtilla-router/src/registry.rs` ~107: `core.pids.insert`), and
    /// `engine_lives` (`flowtilla-router/src/schedule/grant.rs` 200-202:
    /// `core.pids.get(&replica).is_none_or(|tree| !tree.is_empty())`) reads a
    /// booked EMPTY tree as a dead engine - reporting `pids: []` would leave
    /// the replica ungrantable forever. A synthetic pid is worse: the router
    /// kills reported pid trees for real (`Effect::Kill`). No entry, and
    /// `is_none_or` says lives. Ready answers at once with the engine's own
    /// context (`engine.max_context`, mock.py:13).
    fn start(
        &self,
        _spec: &LaunchSpec,
        generation: Generation,
        _on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        let shared = Arc::clone(&self.shared);
        let max_context = self.engine.max_context();
        let slots = self.slots;
        async move {
            shared.generation.store(generation.0, Ordering::SeqCst);
            shared.dead.store(false, Ordering::SeqCst);
            Ok(Ready {
                // The engine's batch as slots; 1 without a batch mode.
                slots,
                max_context,
                info: BTreeMap::new(),
                capabilities: None,
            })
        }
    }

    /// The engine stands down but the backend keeps the scripts: a later
    /// `start` finds it usable again (`unload` is Ok, brief LE3; the `Exit`
    /// wakes).
    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        let shared = Arc::clone(&self.shared);
        async move {
            shared.dead.store(true, Ordering::SeqCst);
            shared.death.notify_waiters();
            Ok(())
        }
    }

    /// No GPU memory: the park/sleep family is the `Unsupported` a backend
    /// without the capability answers (`crate::fake` 486-488, 542-544,
    /// 618-620), and the discard it never parked is the same.
    fn park(&self, _fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        std::future::ready(Err(EngineError::Unsupported("park")))
    }

    /// See [`Backend::park`].
    fn wake(&self, _free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        std::future::ready(Err(EngineError::Unsupported("wake")))
    }

    /// See [`Backend::park`].
    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        std::future::ready(Err(EngineError::Unsupported("evict")))
    }

    /// See [`Backend::park`].
    fn sleep(&self, _fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        std::future::ready(Err(EngineError::Unsupported("sleep")))
    }

    /// See [`Backend::park`].
    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        std::future::ready(Err(EngineError::Unsupported("wake")))
    }

    /// Pending until the unload (brief LE3): the wait stands on `death`,
    /// re-armed on a bounded `notified` like `FakeBackend::exited`
    /// (`crate::fake` 755-774) - no busy loop; the pid is 0 (no process).
    fn exited(&self) -> impl Future<Output = Exit> + Send {
        let shared = Arc::clone(&self.shared);
        async move {
            loop {
                let gone = shared.dead.load(Ordering::SeqCst).then(|| Exit {
                    pid: 0,
                    generation: Generation(shared.generation.load(Ordering::SeqCst)),
                    note: UNLOADED.to_string(),
                });
                if let Some(exit) = gone {
                    return exit;
                }
                let _ = tokio::time::timeout(Duration::from_millis(10), shared.death.notified()).await;
            }
        }
    }

    /// One request through the engine and the sink, the session's loop
    /// (`Task::act` in `session_run_steps.rs`) on a mock engine: the sink shapes
    /// every token, a client cancel only cancels the engine, and a sink stop
    /// stops the engine without touching the producer's cancel (LE1 H1: the
    /// sink's final Delta must survive it).
    ///
    /// The lease is checked here, not by the caller (`Backend::generate`,
    /// `backend.rs` 614-620), with the two `Died` refusals of
    /// `FakeBackend::generate` (`crate::fake` 792-803) mirrored: an engine
    /// that stood down at the `unload` serves nothing, and a lease naming an
    /// older generation than the one the last `start` put this engine under
    /// belongs to a run this engine has left.
    fn generate(&self, lease: Lease, request: GenRequest) -> impl Future<Output = EngineResult<GenStream>> + Send {
        if self.shared.dead.load(Ordering::SeqCst) {
            return std::future::ready(Err(EngineError::Died {
                note: UNLOADED.to_string(),
            }));
        }
        let running = self.shared.generation.load(Ordering::SeqCst);
        if lease.generation < running {
            return std::future::ready(Err(EngineError::Died {
                note: format!(
                    "the request's lease names generation {}, which this engine has left: it runs {running}",
                    lease.generation
                ),
            }));
        }
        let ids = match Self::ids_of(&request) {
            Ok(ids) => ids,
            Err(err) => return std::future::ready(Err(err)),
        };
        let facts = SinkFacts {
            max_context: self.engine.max_context(),
            prompt_len: u32::try_from(ids.len()).unwrap_or(u32::MAX),
            // As the session fills them (`session_run_steps.rs`, the SinkFacts of a new
            // request): the request's own `Prompt::Tokens`, None for a text prompt.
            prompt_ids: match &request.input {
                Prompt::Tokens(own) => Some(std::sync::Arc::from(own.as_slice())),
                Prompt::Text(_) | Prompt::Messages(_) => None,
            },
            // C1a round 3b: the mock engine holds the ids or nothing; no background encode.
            prompt_ids_later: None,
            // The mock engine is handed ids or a text prompt of its own making; nothing clips.
            prompt_clips: false,
            batched: self.engine.batched(),
        };
        let mut sink = (self.sinks)(&request, &facts);
        let (stream, producer) = channel();
        let engine = Arc::clone(&self.engine);
        // The ENGINE's own state, never the producer's (brief LE3): the
        // producer's cancel bit is the client's alone.
        let engine_state = GenState::new();
        // mock.py takes `script[:max_new]`; 0 is "the rest of the context"
        // (`GenRequest::max_new`, generate.rs 400-401), so the cap is what
        // the window leaves after the prompt - saturating, and 0 when the
        // prompt fills it: Python's `script[:0]` yields nothing.
        let cap = if request.max_new == 0 {
            usize::try_from(self.engine.max_context().saturating_sub(facts.prompt_len)).unwrap_or(usize::MAX)
        } else {
            usize::try_from(request.max_new).unwrap_or(usize::MAX)
        };
        let mut rx = engine.generate(ids, cap, request.sampling.clone(), Arc::clone(&engine_state));
        tokio::spawn(async move {
            let mut tokens = 0_u32;
            let mut sink_stop = false;
            let mut client_cancelled = false;
            loop {
                // The client's stop, watched between tokens with the
                // `stopped_notify` enable-then-check pattern (generate.rs 667-693).
                let mut stopped = std::pin::pin!(producer.state().stopped_notify());
                stopped.as_mut().enable();
                if producer.state().cancelled() || producer.state().consumer_left() {
                    client_cancelled = true;
                    break;
                }
                tokio::select! {
                    biased;
                    () = stopped.as_mut() => {
                        client_cancelled = true;
                        break;
                    }
                    token = rx.recv() => {
                        let Some(id) = token else { break };
                        tokens = tokens.saturating_add(1);
                        let delta = sink.push(id, None);
                        // A full channel is the too-slow request: the cancel
                        // it raises is the client's, the session ignores the
                        // error the same way (`Task::act`, session_run_steps.rs).
                        producer.delta(&delta).ok();
                        // The sink's stop is NOT the client's cancel: it
                        // cancels only the engine (LE1 H1, 203-210 above),
                        // and the loop leaves at once: Python breaks out of
                        // its token loop at the stop (`serve/service.py`
                        // 2001-2011), pushing nothing after it.
                        if !sink_stop && sink.wants_stop() {
                            sink_stop = true;
                            engine_state.cancel();
                            break;
                        }
                    }
                }
            }
            if client_cancelled {
                engine_state.cancel();
            }
            // The engine's release: like the session's drain after the STOP
            // (`Task::step` in session_run_steps.rs, "keep stepping after the End"),
            // ride the stream out - these tokens are discarded, counted for
            // nothing: Python's `completion_tokens` is `n`, the tokens its
            // loop CONSUMED before the break, the stop token included
            // (`serve/service.py` 2001-2011, S2002).
            while rx.recv().await.is_some() {}
            let engine_finish = if client_cancelled || sink_stop {
                FinishReason::Cancel
            } else if usize::try_from(tokens).unwrap_or(usize::MAX) == cap {
                FinishReason::Length
            } else {
                FinishReason::Stop
            };
            let end = sink.finish(engine_finish);
            producer.delta(&end.delta).ok();
            // IR-2 / IR-1 as the session fills them (`RequestSide::pass_done`
            // in session_run_live.rs): the sink's reasoning count and stop string. Every
            // Usage field named (no ..Default on a production literal).
            let mut usage = Usage {
                prompt_tokens: facts.prompt_len,
                completion_tokens: tokens,
                cached_tokens: 0,
                reasoning_tokens: end.reasoning_tokens,
            };
            // IR-12 as the session fills it (`counted` in session_run_live.rs):
            // the sink's own n stands when the sink counts - the raw loop's
            // end token breaks BEFORE `n += 1`
            // (`basalt @ 0db0a4faa, serve/service.py` S2494-2497), the chat
            // loop's counts it (S1980/S2002) - and the loop's own count
            // stands when it does not.
            if let Some(n) = end.completion_tokens {
                usage.completion_tokens = n;
            }
            producer.done_stopped(end.finish, usage, Timings::default(), end.stop_sequence);
            // The engine has released the request, whatever ended it.
            producer.end();
        });
        std::future::ready(Ok(stream))
    }

    /// The mock shapes with the shaper (tools, token prompts) and holds no
    /// GPU memory: [`MemoryModel::MappedWeights`] - "they can be dropped and
    /// re-read", nothing of it is held in RAM (`capabilities.rs` 20-21);
    /// single card, no logprobs, no grammar, no vision, no prompt cache.
    fn capabilities(&self) -> Capabilities {
        Capabilities::new()
            .with_can_unload(true)
            .with_tools(true)
            .with_token_prompts(true)
            .with_memory_model(MemoryModel::MappedWeights)
    }

    /// The mock never died on its own.
    fn death_note(&self) -> Option<String> {
        None
    }

    /// There are no weights.
    fn weights_bytes(&self) -> Option<u64> {
        None
    }

    /// One identity for every mock launch: any resident mock serves any
    /// mock request.
    fn launch_fingerprint(&self) -> String {
        "mock".to_string()
    }
}
