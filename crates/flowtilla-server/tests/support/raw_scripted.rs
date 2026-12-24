#![allow(clippy::expect_used, clippy::unwrap_used, clippy::too_many_lines)]

use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::generate::{
    channel, Delta, FinishReason, GenRequest, GenStream, Lease as EngineLease, Timings, Usage,
};
use flowtilla_engine::outcome::EngineResult;
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::routes::ServerConfig;
use flowtilla_server::testing::TestServer;

/// One scripted raw answer, including the stop string reported at its end.
#[derive(Clone)]
pub(super) struct Script {
    pub(super) content: &'static str,
    pub(super) usage: Usage,
    pub(super) finish: FinishReason,
    pub(super) stop_sequence: Option<&'static str>,
}

/// Counts used by the scripted answers; KoboldCpp's answer does not expose them.
pub(super) const GOLDEN_USAGE: Usage = Usage {
    prompt_tokens: 4,
    completion_tokens: 55,
    cached_tokens: 0,
    reasoning_tokens: 0,
};

/// A backend that replays one script per generation and remembers its request.
pub(super) struct Scripted {
    inner: Arc<FakeBackend>,
    scripts: Vec<Script>,
    seen: OnceLock<GenRequest>,
    turn: AtomicUsize,
}

impl Scripted {
    pub(super) fn new(model: &str, scripts: Vec<Script>) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(FakeBackend::builder(model).build()),
            scripts,
            seen: OnceLock::new(),
            turn: AtomicUsize::new(0),
        })
    }

    /// The first translation the engine received.
    pub(super) fn seen(&self) -> Option<GenRequest> {
        self.seen.get().cloned()
    }
}

impl Backend for Scripted {
    fn start(
        &self,
        spec: &LaunchSpec,
        generation: EngineGeneration,
        on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        self.inner.start(spec, generation, on_spawn)
    }

    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.unload()
    }

    fn park(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.inner.park(fits)
    }

    fn wake(&self, free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.wake(free_mib)
    }

    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.evict()
    }

    fn sleep(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.inner.sleep(fits)
    }

    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.wake_from_sleep()
    }

    fn vram(&self, reserve_mib: Option<u64>) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.vram(reserve_mib)
    }

    fn exited(&self) -> impl Future<Output = Exit> + Send {
        self.inner.exited()
    }

    fn generate(
        &self,
        _lease: EngineLease,
        request: GenRequest,
    ) -> impl Future<Output = EngineResult<GenStream>> + Send {
        let _ = self.seen.set(request);
        let picked = self.turn.fetch_add(1, Ordering::Relaxed);
        let script = self
            .scripts
            .get(picked.min(self.scripts.len() - 1))
            .expect("a script")
            .clone();
        async move {
            let (stream, producer) = channel();
            tokio::spawn(async move {
                for ch in script.content.chars() {
                    let delta = Delta {
                        content: ch.to_string(),
                        ..Delta::default()
                    };
                    if producer.delta(&delta).is_err() {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
                producer.done_stopped(
                    script.finish,
                    script.usage,
                    Timings::default(),
                    script.stop_sequence.map(str::to_string),
                );
                producer.end();
            });
            Ok(stream)
        }
    }

    fn capabilities(&self) -> Capabilities {
        self.inner.capabilities()
    }

    fn death_note(&self) -> Option<String> {
        self.inner.death_note()
    }

    fn weights_bytes(&self) -> Option<u64> {
        self.inner.weights_bytes()
    }

    fn launch_fingerprint(&self) -> String {
        self.inner.launch_fingerprint()
    }
}

/// Start a server with these engines and apply its configuration adjustment.
pub(super) async fn raised_with(
    models: &[&str],
    engines: Vec<Arc<Scripted>>,
    adjust: impl FnOnce(&mut ServerConfig),
) -> TestServer {
    let backends: Vec<Arc<dyn ReplicaBackend>> = engines
        .into_iter()
        .map(|engine| engine as Arc<dyn ReplicaBackend>)
        .collect();
    let server = TestServer::start_with(models, backends, adjust).await.expect("server");
    server.raise().await.expect("the engines start");
    server
}
