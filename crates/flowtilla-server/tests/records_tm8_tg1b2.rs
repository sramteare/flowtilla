//! TG1b-2 run (ii-c) R-a: the TM8 record of a TEXT prompt that fails after
//! the engine's `Counted { prompt_tokens: 300 }` and before any `Done` stores
//! `prompt_tokens` 300 - the count the engine reported is the row's prompt
//! count (`basalt @ 0db0a4faa serve/service.py` 2302, 2650-2655: the row's
//! `prompt_tokens` is `prompt_tokens_seen(len(ids), last)`, and the route
//! learns a text prompt's count from the engine's `Counted` - Python tokenized
//! the prompt itself, the route is told).
//!
//! The scripted engine replays the events the case names (the
//! `turn_ld0b_primed.rs` pattern), over the `Setup` rig of
//! `tests/slots_live_tg1b2.rs`'s owner rig, so the record the request leaves
//! is the test's to read.

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport, Spawned,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::generate::{channel, GenEvent, GenRequest, GenStream, Lease as EngineLease};
use flowtilla_engine::outcome::{EngineError, EngineResult};
use flowtilla_hw::hardware::{CardReading, Snapshot};
use flowtilla_router::api::{Config, Hooks, ModelId, ReplicaBackend, Reply, RouterHandle, Setup, Views};
use flowtilla_server::routes::{app, ServerConfig};
use serde_json::json;

/// The model the rig serves: the one a single-model server serves.
const MODEL: &str = "A";
/// The pid the rig's resident replica carries: the fake engine's, never a real
/// process.
const TEST_PID: u32 = 10_000;

/// The engine of the case: the lifecycle rides a fake, `generate` replays the
/// events the case names (the `turn_ld0b_primed.rs` pattern).
struct Scripted {
    inner: Arc<FakeBackend>,
    events: Vec<GenEvent>,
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
        _request: GenRequest,
    ) -> impl Future<Output = EngineResult<GenStream>> + Send {
        let events = self.events.clone();
        async move {
            let (stream, producer) = channel();
            tokio::spawn(async move {
                for event in &events {
                    match event {
                        GenEvent::Counted { prompt_tokens } => {
                            let _ = producer.counted(*prompt_tokens);
                        }
                        GenEvent::Error(error) => producer.error(error.clone()),
                        GenEvent::Delta(_) | GenEvent::Done { .. } => {}
                    }
                    tokio::task::yield_now().await;
                }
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

/// One card of the machine the router's books read: the `owner_rig` pattern's
/// own reading.
fn snapshot() -> Snapshot {
    Snapshot {
        taken_at: std::time::Instant::now(),
        cards: vec![CardReading {
            nvml_index: 0,
            cuda_index: Some(0),
            total_mib: Some(24_576),
            free_mib: Some(20_000),
            processes: Some(Vec::new()),
        }],
        available_ram_mib: Some(65_536),
    }
}

/// The rig: a one-model server over the scripted engine, built with the
/// router's `Setup` so the test holds the handle and the record the request
/// leaves is the test's to read (the `owner_rig` pattern of
/// `tests/slots_live_tg1b2.rs`).
async fn rigged(events: Vec<GenEvent>) -> (RouterHandle, ModelId, axum::Router) {
    let backend = Arc::new(Scripted {
        inner: Arc::new(FakeBackend::builder(MODEL).build()),
        events,
    });
    let mut setup = Setup::new(Config::default());
    let (model, replica, generation) = setup.resident(MODEL, 0, TEST_PID);
    let handle = setup.spawn(
        BTreeMap::from([(replica, Arc::clone(&backend) as Arc<dyn ReplicaBackend>)]),
        None,
        Hooks::logging(),
    );
    match handle.hw(snapshot()) {
        Ok(()) => {}
        Err(err) => panic!("the reading reaches the actor: {err}"),
    }
    let report: SpawnReport = Box::new(|_spawned: Spawned| {});
    match Arc::clone(&backend)
        .start_op(
            LaunchSpec::new(MODEL, "/packs/A.basalt"),
            EngineGeneration(generation.0),
            report,
        )
        .await
    {
        Ok(_) => {}
        Err(err) => panic!("the engine stands up: {err}"),
    }
    let cfg = ServerConfig {
        models: vec![(model, MODEL.to_string())],
        control_wait: Duration::from_secs(5),
        ..ServerConfig::default()
    };
    let app = app(handle.clone(), cfg);
    (handle, model, app)
}

/// TG1b-2 run (ii-c) R-a: a TEXT prompt that fails after
/// `Counted { prompt_tokens: 300 }` and before any `Done` stores
/// `prompt_tokens` 300 in its record. Python's row carries `len(ids)` for a
/// request with no `DONE` line (`basalt @ 0db0a4faa serve/service.py` 2302,
/// 2650-2655); the route learns a text prompt's count from the engine's
/// `Counted`, and the no-`Done` row stores what the engine reported before it
/// went away - here, 300, not the 0 an engine that cannot tell leaves.
#[tokio::test]
async fn a_text_prompt_that_fails_after_the_count_stores_the_count() {
    let events = vec![
        GenEvent::Counted { prompt_tokens: 300 },
        GenEvent::Error(EngineError::Failed {
            status: Some(500),
            kind: "internal_error".to_string(),
            message: "the engine failed the request".to_string(),
        }),
    ];
    let (handle, model, app) = rigged(events).await;
    let body = json!({"model": "A", "messages": [{"role": "user", "content": "hi"}]});
    let req = match axum::http::Request::builder()
        .method(axum::http::Method::POST)
        .uri("http://127.0.0.1/v1/chat/completions")
        .header(axum::http::header::HOST, "127.0.0.1")
        .header(axum::http::header::CONTENT_TYPE, "application/json")
        .body(axum::body::Body::from(body.to_string()))
    {
        Ok(req) => req,
        Err(err) => panic!("the request builds: {err}"),
    };
    let answer = match tower::ServiceExt::oneshot(app, req).await {
        Ok(answer) => answer,
        Err(err) => panic!("the app answers: {err}"),
    };
    let status = answer.status().as_u16();
    let bytes = match axum::body::to_bytes(answer.into_body(), 1 << 20).await {
        Ok(bytes) => bytes,
        Err(err) => panic!("the body reads: {err}"),
    };
    let text = String::from_utf8_lossy(&bytes).to_string();
    assert_eq!(
        status, 500,
        "the engine's failure is answered as the failure it is: {text}"
    );
    // The record: the count the engine reported before it failed. The turn's
    // end lands from the actor's own task after the answer is out, so the read
    // polls (the `owner_summary` bound).
    let mut summary = None;
    for _ in 0..600 {
        let waiter = match handle.views(Views::History(model)) {
            Ok(waiter) => waiter,
            Err(err) => panic!("the view command: {err}"),
        };
        let reply = match waiter.await {
            Ok(reply) => reply,
            Err(err) => panic!("the actor answers: {err}"),
        };
        if let Reply::History(records) = reply {
            if let Some(found) = records.into_iter().find_map(|record| record.summary) {
                summary = Some(found);
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let Some(summary) = summary else {
        panic!("the request's record arrives");
    };
    assert_eq!(
        summary.prompt_tokens, 300,
        "the count the engine reported before it failed: {summary:?}"
    );
    assert_eq!(summary.finish, "error", "the row's word for the engine's failure");
}
