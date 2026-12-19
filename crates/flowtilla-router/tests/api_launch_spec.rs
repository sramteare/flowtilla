//! `Setup::launch_spec` on the router's one public API (task LC5, the 12c
//! start-up wiring): the spec the wiring built from the config
//! (`LaunchSpec::from_model_spec`'s shape) reaches the replica's engine
//! `start` with the replica's own cards applied on top, and a model with no
//! stored spec keeps today's name-only spec. The door is
//! `flowtilla_router::api` and nothing else (the gate
//! `flowtilla-workspace-checks/tests/router_api.rs`); the engine's words ride
//! a recording `flowtilla_engine::backend::Backend` of the test file, since
//! `FakeBackend` records only the start's cards, not the whole spec.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport, Spawned,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::outcome::{EngineError, EngineResult};

use flowtilla_router::api::*;

/// A test backend that records the [`LaunchSpec`] of its `start` whole: the
/// copy the tests read back to check what the actor handed the engine.
#[derive(Default)]
struct SpecRecorder {
    /// The spec of the first start, once it happened.
    seen: OnceLock<LaunchSpec>,
    /// How many starts the backend took.
    starts: AtomicUsize,
}

impl SpecRecorder {
    /// The recorded spec, `None` before the first start.
    fn seen(&self) -> Option<LaunchSpec> {
        self.seen.get().cloned()
    }

    /// How many starts completed.
    fn starts(&self) -> usize {
        self.starts.load(Ordering::SeqCst)
    }
}

impl Backend for SpecRecorder {
    /// Records the spec, reports one pid and comes up: the start's whole
    /// answer, so the load ends and the actor needs no clock to drive it.
    fn start(
        &self,
        spec: &LaunchSpec,
        generation: EngineGeneration,
        mut on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        self.starts.fetch_add(1, Ordering::SeqCst);
        let _ = self.seen.set(spec.clone());
        on_spawn(Spawned {
            pids: vec![4242],
            generation,
        });
        std::future::ready(Ok(Ready {
            slots: 1,
            max_context: 4096,
            info: BTreeMap::new(),
            capabilities: None,
        }))
    }

    /// Ends quietly.
    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        std::future::ready(Ok(()))
    }

    /// Cannot park: the test never asks a park of it.
    fn park(&self, _fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        std::future::ready(Err(EngineError::Unsupported("park")))
    }

    /// Nothing to wake.
    fn wake(&self, _free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        std::future::ready(Ok(()))
    }

    /// Ends quietly.
    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        std::future::ready(Ok(()))
    }

    /// Cannot sleep: the test never asks a sleep of it.
    fn sleep(&self, _fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        std::future::ready(Err(EngineError::Unsupported("sleep")))
    }

    /// Nothing to wake.
    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        std::future::ready(Ok(()))
    }

    /// The process never goes: the recorder has no process.
    fn exited(&self) -> impl Future<Output = Exit> + Send {
        std::future::pending()
    }

    /// The plain `ProcessEngine` capabilities, like the fakes'.
    fn capabilities(&self) -> Capabilities {
        Capabilities::new().with_can_unload(true)
    }

    /// It never died.
    fn death_note(&self) -> Option<String> {
        None
    }

    /// The weights size is unknown.
    fn weights_bytes(&self) -> Option<u64> {
        None
    }

    /// The one fingerprint of this recorder.
    fn launch_fingerprint(&self) -> String {
        "spec-recorder".to_string()
    }
}

/// A cold model `"m"` on one card, spawned behind a [`SpecRecorder`], with
/// the model's stored launch spec as given (`Setup::launch_spec` before
/// [`Setup::spawn`]). Returns the handle, the recorder and the model.
fn spawn_cold(card: u32, stored: Option<LaunchSpec>) -> (RouterHandle, Arc<SpecRecorder>, ModelId) {
    let mut setup = Setup::new(Config::default());
    let (model, replica) = setup.model("m", card, Vec::new());
    if let Some(spec) = stored {
        setup.launch_spec(model, spec);
    }
    let recorder = Arc::new(SpecRecorder::default());
    let backends: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> =
        BTreeMap::from([(replica, Arc::clone(&recorder) as Arc<dyn ReplicaBackend>)]);
    let handle = setup.spawn(backends, None, Hooks::logging());
    (handle, recorder, model)
}

/// Queues a preload of the cold model (F8): the cold path's load, so the
/// actor opens its engine and builds the launch spec under test.
fn preload(handle: &RouterHandle, model: ModelId) -> ReplyWaiter {
    handle
        .preload(handle.ids().next_turn(), model)
        .expect("the preload is queued")
}

/// Waits, bounded, until the recorder saw its start, and returns the spec
/// that reached the engine.
async fn await_start(recorder: &SpecRecorder) -> LaunchSpec {
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            if let Some(spec) = recorder.seen() {
                return spec;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the backend saw its start")
}

/// A stored spec reaches the engine whole - the pack path and the engine
/// words are the stored ones - with the replica's own card applied on top.
#[tokio::test]
async fn the_stored_spec_reaches_the_engine_with_the_replicas_card() {
    let words = vec!["--ctx-size".to_string(), "8192".to_string()];
    let (handle, recorder, model) = spawn_cold(
        3,
        Some(LaunchSpec::new("m", "/models/m.gguf").with_engine_words(words.clone())),
    );
    let waiter = preload(&handle, model);
    let spec = await_start(&recorder).await;
    assert_eq!(
        spec.model_path, "/models/m.gguf",
        "the stored pack path reaches the engine"
    );
    assert_eq!(spec.engine_words, words, "the stored engine words reach the engine");
    assert_eq!(spec.cards, vec![3], "the actor applies the replica's own card");
    assert_eq!(recorder.starts(), 1, "one start");
    drop(waiter);
    handle.stop().await.expect("the actor stopped");
}

/// Without a stored spec the launch is today's name-only spec: the model's
/// name stands in for the path, no engine words, the replica's own card.
#[tokio::test]
async fn without_a_stored_spec_the_name_only_spec_launches() {
    let (handle, recorder, model) = spawn_cold(1, None);
    let waiter = preload(&handle, model);
    let spec = await_start(&recorder).await;
    assert_eq!(spec.model, "m");
    assert_eq!(
        spec.model_path, "m",
        "the name-only fallback: the model's name is the path"
    );
    assert!(spec.engine_words.is_empty(), "no words without a stored spec");
    assert_eq!(spec.cards, vec![1], "the replica's own card");
    assert_eq!(recorder.starts(), 1, "one start");
    drop(waiter);
    handle.stop().await.expect("the actor stopped");
}
