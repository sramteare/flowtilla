//! The HTTP `TestServer`: an in-process server for the live tests on non-8000
//! ports (`docs/plan.md` §6, task 6).
//!
//! It binds `127.0.0.1:0` - never the Python's 8000/8013 - and runs the real
//! router actor and the real axum app. The helpers drive the app with
//! **axum's tower `oneshot`** (not reqwest, which is banned here): the exact
//! request bytes a socket client sends, less hyper's own framing; the bound
//! listener still serves real connections for a live client.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::Request;
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::Response;
use axum::Router;
use flowtilla_engine::backend::{Generation as EngineGeneration, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::fake::FakeBackend;
use flowtilla_hw::hardware::{CardReading, Snapshot};
use flowtilla_router::actor::{Hooks, RegistryCtl, ReplicaBackend, Router as RouterActor, RouterHandle};
use flowtilla_router::core::state::{Config, Core, Model, Replica};
use flowtilla_router::core::types::{Generation, ModelId, Need, ReplicaId, ReplicaState};
use flowtilla_router::registry::{Registry, SlotEntry};
use serde_json::{json, Value};
use tower::ServiceExt;

use crate::routes::{app, ServerConfig};

/// A fake engine for [`TestServer`]: the `flowtilla_engine::fake::FakeBackend`
/// behind the actor's object seam.
#[must_use]
pub fn fake_backend(model: &str) -> Arc<dyn ReplicaBackend> {
    Arc::new(FakeBackend::builder(model).build())
}

/// A running test server: the actor, the app and the port it holds on
/// loopback. Dropping it drops the app's handles, and the last handle ends
/// the actor (`handles.rs`'s `AliveGuard`).
pub struct TestServer {
    port: u16,
    app: Router,
    /// The app's handle, held so the actor lives as long as the server does
    /// and read by [`TestServer::registry`] and [`TestServer::model`].
    handle: RouterHandle,
    /// Each engine and the generation the `Core` started it under, for
    /// [`TestServer::raise`]: `(model name, engine, generation)`.
    engines: Vec<(String, Arc<dyn ReplicaBackend>, Generation)>,
}

impl TestServer {
    /// Start with the defaults (no key, co-resident off, two cards, a short
    /// control wait so a not-yet-landed core answer fails fast): one primary
    /// replica per model, each on its own card, each marked loaded - the
    /// state a finished load leaves behind (T13 step 9), which the read
    /// routes serve.
    ///
    /// `models` are the configured aliases; `backends` are the same length,
    /// one engine per model, and may be empty where the test reads.
    ///
    /// # Errors
    ///
    /// A short `String` when the loopback listener cannot be bound or the
    /// machine snapshot cannot reach the actor (a gone actor).
    pub async fn start(models: &[&str], backends: Vec<Arc<dyn ReplicaBackend>>) -> Result<Self, String> {
        Self::start_with(models, backends, |_| {}).await
    }

    /// The test defaults every server starts from: a short control wait so an
    /// unanswered command fails fast, two cards, the server's start as the
    /// `/v1/models` row's `created`.
    fn base_config() -> ServerConfig {
        ServerConfig {
            control_wait: Duration::from_millis(250),
            card_count: 2,
            created: UNIX_EPOCH.elapsed().map_or(0, |since| since.as_secs()),
            ..ServerConfig::default()
        }
    }

    /// [`TestServer::start`] with the config in hand before the `Core` is
    /// built (the key, co-residency, origins, control wait).
    ///
    /// # Errors
    ///
    /// A short `String` when the loopback listener cannot be bound or the
    /// machine snapshot cannot reach the actor (a gone actor).
    pub async fn start_with(
        models: &[&str],
        backends: Vec<Arc<dyn ReplicaBackend>>,
        adjust: impl FnOnce(&mut ServerConfig),
    ) -> Result<Self, String> {
        let (mut cfg, mut core) = configured(adjust);
        let mut entries: Vec<(ModelId, String)> = Vec::new();
        let mut map: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> = BTreeMap::new();
        let mut raised: Vec<(String, Arc<dyn ReplicaBackend>, Generation)> = Vec::new();
        for (index, name) in models.iter().enumerate() {
            let model = core.next_model();
            let generation = core.next_generation();
            let replica = resident(&mut core, model, index, generation);
            core.models
                .insert(model, Model::new((*name).to_string(), vec![replica], Vec::new()));
            core.residents.push(model);
            core.current = Some(model);
            entries.push((model, (*name).to_string()));
            if let Some(backend) = backends.get(index).map(Arc::clone) {
                raised.push(((*name).to_string(), Arc::clone(&backend), generation));
                map.insert(replica, backend);
            }
        }
        cfg.models = entries;
        let handle = RouterActor::spawn(core, map, None, Hooks::logging());
        handle
            .hw(machine_snapshot(cfg.card_count))
            .map_err(|err| err.to_string())?;
        Self::serve(handle, cfg, raised).await
    }

    /// A server whose models all start **cold**: none is resident, none is the
    /// current one, and every engine is wired but never started. The first
    /// request for a model loads it and the request after that opens a swap
    /// (S1) - which is what a two-model HTTP test needs, because
    /// [`TestServer::start`] marks every model resident and so nothing there
    /// ever swaps.
    ///
    /// The engines are started by the loads themselves, so [`TestServer::raise`]
    /// has nothing to raise here.
    ///
    /// # Errors
    ///
    /// A short `String` when the loopback listener cannot be bound or the
    /// machine snapshot cannot reach the actor (a gone actor).
    pub async fn start_cold(models: &[&str], backends: Vec<Arc<dyn ReplicaBackend>>) -> Result<Self, String> {
        Self::start_cold_with(models, backends, |_| {}).await
    }

    /// [`TestServer::start_cold`] with the config in hand before the `Core` is
    /// built.
    ///
    /// # Errors
    ///
    /// A short `String` when the loopback listener cannot be bound or the
    /// machine snapshot cannot reach the actor (a gone actor).
    pub async fn start_cold_with(
        models: &[&str],
        backends: Vec<Arc<dyn ReplicaBackend>>,
        adjust: impl FnOnce(&mut ServerConfig),
    ) -> Result<Self, String> {
        let (mut cfg, mut core) = configured(adjust);
        let mut entries: Vec<(ModelId, String)> = Vec::new();
        let mut map: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> = BTreeMap::new();
        for (index, name) in models.iter().enumerate() {
            let model = core.next_model();
            let replica = core.next_replica();
            core.replicas.insert(
                replica,
                Replica {
                    model,
                    state: ReplicaState::Cold,
                    ram_need: Need::Unmeasured,
                    size_bytes: None,
                    cards: Some(BTreeSet::from([u32::try_from(index).unwrap_or_default()])),
                },
            );
            core.models
                .insert(model, Model::new((*name).to_string(), vec![replica], Vec::new()));
            entries.push((model, (*name).to_string()));
            if let Some(backend) = backends.get(index).map(Arc::clone) {
                map.insert(replica, backend);
            }
        }
        cfg.models = entries;
        let handle = RouterActor::spawn(core, map, None, Hooks::logging());
        handle
            .hw(machine_snapshot(cfg.card_count))
            .map_err(|err| err.to_string())?;
        Self::serve(handle, cfg, Vec::new()).await
    }

    /// A server whose one model is a **pool** of `backends.len()` engines
    /// (P1): one `ModelId`, every replica resident on its own card, each with
    /// the engine handed for it.
    ///
    /// [`TestServer::start`] gives a model one replica, and a pool of one has
    /// nothing to choose between - so a session test that has to watch *which*
    /// replica a flow lands on needs this. `backends` are in pool order.
    ///
    /// # Errors
    ///
    /// A short `String` when the loopback listener cannot be bound or the
    /// machine snapshot cannot reach the actor (a gone actor).
    pub async fn start_pool(name: &str, backends: Vec<Arc<dyn ReplicaBackend>>) -> Result<Self, String> {
        Self::start_pool_with(name, backends, |_| {}).await
    }

    /// [`TestServer::start_pool`] with the config in hand before the `Core` is
    /// built.
    ///
    /// # Errors
    ///
    /// A short `String` when the loopback listener cannot be bound or the
    /// machine snapshot cannot reach the actor (a gone actor).
    pub async fn start_pool_with(
        name: &str,
        backends: Vec<Arc<dyn ReplicaBackend>>,
        adjust: impl FnOnce(&mut ServerConfig),
    ) -> Result<Self, String> {
        let (mut cfg, mut core) = configured(adjust);
        let model = core.next_model();
        let mut replicas = Vec::new();
        let mut map: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> = BTreeMap::new();
        let mut raised: Vec<(String, Arc<dyn ReplicaBackend>, Generation)> = Vec::new();
        for (index, backend) in backends.iter().enumerate() {
            let generation = core.next_generation();
            let replica = resident(&mut core, model, index, generation);
            replicas.push(replica);
            raised.push((name.to_string(), Arc::clone(backend), generation));
            map.insert(replica, Arc::clone(backend));
        }
        let mut entry = Model::new(name.to_string(), replicas, Vec::new());
        // P1: a model with more than one replica is a pool, and `pool::is_pool`
        // reads this flag - without it the session books are never consulted.
        entry.pool = true;
        core.models.insert(model, entry);
        core.residents.push(model);
        core.current = Some(model);
        cfg.models = vec![(model, name.to_string())];
        let handle = RouterActor::spawn(core, map, None, Hooks::logging());
        handle
            .hw(machine_snapshot(cfg.card_count))
            .map_err(|err| err.to_string())?;
        Self::serve(handle, cfg, raised).await
    }

    /// Hand the app its cloned handle and bind the loopback listener: what a
    /// test server is once its core and config are built, however the core
    /// was built.
    async fn serve(
        handle: RouterHandle,
        cfg: ServerConfig,
        engines: Vec<(String, Arc<dyn ReplicaBackend>, Generation)>,
    ) -> Result<Self, String> {
        let router = app(handle.clone(), cfg);
        let app = router.clone();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|err| err.to_string())?;
        let port = listener.local_addr().map_err(|err| err.to_string())?.port();
        tokio::spawn(async move {
            let _ = axum::serve::serve(listener, router).await;
        });
        Ok(Self {
            port,
            app,
            handle,
            engines,
        })
    }

    /// Bring every engine up, under the generation the `Core` gave it.
    ///
    /// [`TestServer::start`] marks each replica *resident* in the core's books,
    /// which is what the read routes serve, but the engine behind it was never
    /// started - and a generation on an engine that is not up is refused
    /// (`docs/design.md` §3.2: a session runs on the replica it was granted).
    /// This is the start a load would have done, with the generation the lease
    /// will name, so a request reaches the engine.
    ///
    /// # Errors
    ///
    /// A short `String` when an engine refused its start.
    pub async fn raise(&self) -> Result<(), String> {
        for (name, backend, generation) in &self.engines {
            let spec = LaunchSpec {
                model: name.clone(),
                model_path: format!("/packs/{name}.basalt"),
                cards: Vec::new(),
                flags: Vec::new(),
            };
            let report: SpawnReport = Box::new(|_spawned: Spawned| {});
            let started = Arc::clone(backend)
                .start_op(spec, EngineGeneration(generation.0), report)
                .await;
            started.map_err(|err| format!("{name}: {err}"))?;
        }
        Ok(())
    }

    /// A server that listens before any model exists (rule 12c, "the server
    /// listens first"): the start-up registry's slots all stand `starting`
    /// and the `Core` holds no models yet. `slots` are the configured
    /// `(alias, model file)` pairs in the config's order; the test drives the
    /// registration through [`TestServer::registry`], and the routes that
    /// need a model answer the start-up 503 with `Retry-After` until the
    /// first slot is registered (rule R5.1). The registered model's id is
    /// [`TestServer::model`] - the id the registry reserved for its slot.
    ///
    /// # Errors
    ///
    /// A short `String` when the loopback listener cannot be bound or the
    /// machine snapshot cannot reach the actor (a gone actor).
    pub async fn start_startup(slots: &[(&str, &str)], adjust: impl FnOnce(&mut ServerConfig)) -> Result<Self, String> {
        let mut cfg = Self::base_config();
        adjust(&mut cfg);
        let core = Core::new(Config {
            co_resident: cfg.co_resident,
            ..Config::default()
        });
        let registry = Registry::new(
            core.ids(),
            slots.iter().map(|(alias, file)| SlotEntry::new(*alias, *file, 4096)),
        );
        // `/v1/models` lists the slots by their configured names while they
        // still start; the id behind each name is the registry's reserved one,
        // which is also the id the model gets in the `Core` when it registers.
        cfg.models = registry
            .slots()
            .iter()
            .map(|slot| (slot.model, slot.name.clone()))
            .collect();
        let handle = RouterActor::spawn_with_registry(core, Some(registry), BTreeMap::new(), None, Hooks::logging());
        handle
            .hw(machine_snapshot(cfg.card_count))
            .map_err(|err| err.to_string())?;
        Self::serve(handle, cfg, Vec::new()).await
    }

    /// The model id the start-up registry reserved for slot `index` (rule 12c:
    /// the id is reserved at the registry's construction and is what the
    /// registered model stands under in the `Core`).
    #[must_use]
    pub fn model(&self, index: usize) -> ModelId {
        self.handle
            .startup()
            .map_or(ModelId(0), |startup| startup.borrow().slots[index].model)
    }

    /// The bound loopback address (never 8000/8013).
    #[must_use]
    pub fn url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    /// A second driver over the same server: the app and the handle are both
    /// cloneable, so a test that has to send one request while another stands
    /// can hand a clone to a spawned task. The engines stay with the original -
    /// they are [`TestServer::raise`]'s, and raising twice would start an
    /// engine twice.
    #[must_use]
    pub fn driver(&self) -> Self {
        Self {
            port: self.port,
            app: self.app.clone(),
            handle: self.handle.clone(),
            engines: Vec::new(),
        }
    }

    /// The start-up registry's report seam: the test stands in for the
    /// registration pass (the production server's engine probe, task 12c's
    /// wiring), saying which slot came up under which Service names, which
    /// failed, and when the start is over (rule 12c).
    #[must_use]
    pub fn registry(&self) -> RegistryCtl {
        self.handle.registry()
    }

    /// Drive one request through the app in-process (axum's tower `oneshot`).
    pub async fn request(&self, req: Request) -> (u16, Value) {
        let response = self.app.clone().oneshot(req).await;
        match response {
            Ok(response) => read_response(response).await,
            Err(_) => (
                StatusCode::INTERNAL_SERVER_ERROR.as_u16(),
                json!({"error": {"message": "the app refused the request"}}),
            ),
        }
    }

    /// Drive one request and hand the response back **unread**.
    ///
    /// [`TestServer::request`] reads the whole body, which is right for an
    /// answer that ends and wrong for one that streams: dropping a streaming
    /// response mid-body is exactly what a client that disconnects does, and
    /// only the response's own lifetime can say when. The returned
    /// [`Response`] owns the body, so letting it go ends the stream.
    pub async fn response(&self, req: Request) -> Response {
        match self.app.clone().oneshot(req).await {
            Ok(response) => response,
            Err(_) => Response::new(Body::from("the app refused the request")),
        }
    }

    /// `GET` with the server's own `Host`, parsed JSON answer.
    pub async fn get_json(&self, path: &str) -> (u16, Value) {
        let req = self.build(&Method::GET, path, Vec::new(), &[]);
        self.request(req).await
    }

    /// A `GET` whose answer carries the response headers too: the start-up
    /// 503's `Retry-After` is part of the rule (R4.10), and only the header
    /// map can say it stands.
    pub async fn get_headers(&self, path: &str) -> (u16, Value, HeaderMap) {
        let req = self.build(&Method::GET, path, Vec::new(), &[]);
        let response = self.app.clone().oneshot(req).await;
        match response {
            Ok(response) => {
                let headers = response.headers().clone();
                let (status, body) = read_response(response).await;
                (status, body, headers)
            }
            Err(_) => (
                StatusCode::INTERNAL_SERVER_ERROR.as_u16(),
                json!({"error": {"message": "the app refused the request"}}),
                HeaderMap::new(),
            ),
        }
    }

    /// `POST` with the server's own `Host`; `headers` default to
    /// `content-type: application/json` unless one of them says otherwise.
    pub async fn post_json(&self, path: &str, body: Vec<u8>, headers: &[(&str, &str)]) -> (u16, Value) {
        let req = self.build(&Method::POST, path, body, headers);
        self.request(req).await
    }

    /// A `POST` of a JSON body, no extra headers.
    pub async fn post(&self, path: &str, body: Value) -> (u16, Value) {
        self.post_json(path, body.to_string().into_bytes(), &[]).await
    }

    /// A `POST` built but not sent: a test that drives the answer itself - one
    /// that drops a streaming body mid-flight, which is what a client that
    /// disconnects does - needs the request, not the reply.
    #[must_use]
    pub fn build_post(&self, path: &str, body: Vec<u8>, headers: &[(&str, &str)]) -> Request {
        self.build(&Method::POST, path, body, headers)
    }

    fn build(&self, method: &Method, path: &str, body: Vec<u8>, headers: &[(&str, &str)]) -> Request {
        let mut builder = Request::builder()
            .method(method.clone())
            .uri(format!("{}{}", self.url(), path))
            .header(header::HOST, format!("127.0.0.1:{}", self.port));
        let typed = headers
            .iter()
            .any(|(name, _)| name.eq_ignore_ascii_case("content-type"));
        if !typed && method == Method::POST {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
        }
        if !body.is_empty() {
            // What a real client sends: hyper's client sets it, a `oneshot`
            // request does not, and the control routes read it like Python.
            builder = builder.header(header::CONTENT_LENGTH, body.len().to_string());
        }
        for (name, value) in headers {
            let Ok(name) = HeaderName::from_bytes(name.as_bytes()) else {
                continue;
            };
            let Ok(value) = HeaderValue::from_str(value) else {
                continue;
            };
            builder = builder.header(name, value);
        }
        builder
            .body(Body::from(body))
            .unwrap_or_else(|_| Request::new(Body::empty()))
    }
}

/// The config every test server starts from with `adjust`'s changes, and the
/// `Core` built from it: the fixed `/slots` row the read routes serve, and the
/// co-residency the config asks for.
fn configured(adjust: impl FnOnce(&mut ServerConfig)) -> (ServerConfig, Core) {
    let fake_rows: crate::routes::SlotRows = Arc::new(|_replica| {
        vec![json!({
            "id": 0, "n_ctx": 4096, "state": "idle", "model": Value::Null, "is_processing": false,
        })]
    });
    let mut cfg = ServerConfig {
        slot_rows: fake_rows,
        ..TestServer::base_config()
    };
    adjust(&mut cfg);
    let core = Core::new(Config {
        co_resident: cfg.co_resident,
        ..Config::default()
    });
    (cfg, core)
}

/// One resident replica of `model`: on card `index`, under `generation`, with a
/// pid of its own. The state a finished load leaves behind (T13 step 9).
fn resident(core: &mut Core, model: ModelId, index: usize, generation: Generation) -> ReplicaId {
    let replica = core.next_replica();
    core.replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Resident {
                placement: None,
                generation,
                pid: Some(10_000 + u32::try_from(index).unwrap_or_default()),
                draining: None,
                drain_deadline: None,
            },
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: Some(BTreeSet::from([u32::try_from(index).unwrap_or_default()])),
        },
    );
    replica
}

/// A reading of a `card_count`-card machine: the `/v1/cards` rows and the
/// card numbers `card_numbers` accepts are the reading's (R2.9, R2.2 step 4).
fn machine_snapshot(card_count: u32) -> Snapshot {
    Snapshot {
        taken_at: Instant::now(),
        cards: (0..card_count)
            .map(|card| CardReading {
                nvml_index: card,
                cuda_index: Some(card),
                total_mib: Some(24_576),
                free_mib: Some(20_000),
                processes: Some(Vec::new()),
            })
            .collect(),
        available_ram_mib: Some(65_536),
    }
}

/// The answer as `(status, parsed body)`; a body that is not JSON arrives as
/// `Value::String` of its text.
async fn read_response(response: Response) -> (u16, Value) {
    let status = response.status().as_u16();
    let bytes = axum::body::to_bytes(response.into_body(), 8 << 20).await;
    let Ok(bytes) = bytes else {
        return (status, Value::Null);
    };
    let text = String::from_utf8_lossy(&bytes).to_string();
    match serde_json::from_str::<Value>(&text) {
        Ok(value) => (status, value),
        Err(_) => (status, Value::String(text)),
    }
}
