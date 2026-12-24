//! The HTTP routes: mounting the API onto the router's outcomes with axum
//! (`docs/plan.md` §6, task 6b).
//!
//! Every route answers through one of two doors, never a third:
//!
//! * what the router's `Core` decides is mapped by
//!   [`flowtilla_api::errors::status_and_body`] (every `Outcome`) or
//!   [`flowtilla_api::errors::engine_status_and_body`] (every `EngineError`);
//! * what the `Core` deferred to HTTP (rule R2.2 steps 1-4, the request body
//!   checks) is checked here with the Python's own messages.
//!
//! The gates are the Python's `_authorized`, `_foreign_page`, `_own_page` and
//! `_control_body` (`serve/handler.py` 453-462, 301-320, 996-1015, 963-991) in
//! the Python's order: key, then the `/v1/` page check, then the same-origin
//! JSON check, then the body. Every await of a router answer is bounded
//! (`docs/design.md` §3.1): the wait is `ServerConfig::control_wait` and an
//! answer that never comes, a full work channel or a gone actor is a 503.

use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Request, State};
use axum::http::{header, HeaderValue, Method, StatusCode};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use flowtilla_router::api::{Await, ModelId, RouterHandle, StartupView, QUEUE_BEAT_S, REGISTER_WAIT_S, RETRY_AFTER_S};
use tokio::sync::watch;
use tower::Layer as _;

mod body;
mod cache;
mod cards;
mod chat;
mod control;
pub(crate) mod control_peer;
pub mod drain;
mod embeddings;
mod error_map;
pub mod events;
mod gates;
mod kobold;
mod live;
pub mod logs;
mod media;
mod messages;
pub mod monitor;
mod ops;
pub mod pricing;
mod pyjson;
mod responses;
mod service;
mod status;
mod transcriptions;
mod turn;
pub mod ui_state;
mod util;
pub mod web;

/// What the routes need beyond the router handle: the configured models and
/// their never-reused ids (assigned with the `Core` by the start-up wiring),
/// the key, the origin policy and the body bound of every router answer.
#[allow(clippy::struct_excessive_bools)] // tools/lint-allows.toml: separate switches (card_share, co_resident, gbnf_grammar, monitor, placed_holds)
#[derive(Clone)]
pub struct ServerConfig {
    /// The names of the models booked with `"kind": "embeddings"` (P6.10 slice 2a, beyond parity);
    /// empty without --services.
    pub service_names: Vec<String>,
    /// The names of the models booked with `"kind": "asr"` (P6.10 slice 2b, beyond parity); empty without --services.
    pub asr_names: Vec<String>,
    /// Each service model's profile `service_path`, by model name, when its profile sets one (P6.10 slice 2b).
    pub service_paths: std::collections::BTreeMap<String, String>,
    /// The configured models: each alias with the `ModelId` the `Core` gave it.
    /// `GET /v1/models` lists these, and `/v1/load`, `/v1/unload` and
    /// `GET /slots?model=` resolve names through them.
    pub models: Vec<(ModelId, String)>,
    /// The API key; empty means no auth (Python `shared.api_key`).
    pub api_key: String,
    /// The swap-events directory (`FLOWTILLA_EVENTS_DIR`) `GET /api/events` reads; `None`: the route answers enabled false.
    pub events_dir: Option<std::path::PathBuf>,
    /// The `--card-share` option (docs/card-share-design.md).
    pub card_share: bool,
    /// The `--placed-holds` option (P6.10 slice 1)
    pub placed_holds: bool,
    /// The `--co-resident` option (rule R5.2, R2.2 step 5).
    pub co_resident: bool,
    /// How many cards the server has, as nvidia-smi numbers them (rule R2.2
    /// step 4: `card_numbers` refuses a card this server has not).
    pub card_count: u32,
    /// Origins a page of may control the server from (Python
    /// `shared.trusted_origins`).
    pub trusted_origins: Vec<String>,
    /// The `--allowed-host` names, already normalised by
    /// `security::allowed_hosts_of` (Python `serve/security.py:109-127`);
    /// `"*"` turns the `Host` check off
    /// (`serve/handler.py` 199-213 reads the list and the `"*"`).
    pub allowed_hosts: Vec<String>,
    /// The `--cors-origin` list, already normalised by
    /// `security::origins_of` (Python `serve/security.py:224-243`; the flag
    /// feeds it at `serve/server.py:646-652`).
    pub cors_origins: Vec<String>,
    /// Every non-IP name this server answers to, what
    /// `security::host_names_for` gives at start-up (Python
    /// `serve/security.py:130-146`, called from
    /// `serve/server.py:653-656`).
    pub host_names: std::collections::BTreeSet<String>,
    /// The `/v1/audio/transcriptions` upload cap in bytes (`--audio-max-mib`, default 100; P6.10 slice 2b)
    pub audio_max: usize,
    /// The request body cap in bytes (`--max-payload-mib`; Python
    /// `serve/config.py:809` defaults to 256 and `serve/server.py:643-645`
    /// takes at least 1 and shifts by 20).
    pub max_payload: usize,
    /// The headers a load balancer names its flows by, past the built-in ones
    /// (`--session-headers`, Python `serve/server.py:639`). A chat request's
    /// session key reads these first (`flowtilla_api::affinity::session_key`);
    /// empty leaves the built-in list.
    pub session_headers: Vec<String>,
    /// The bound of every await of a router answer. The start-up wiring arms a
    /// wait long enough for an engine start (task 12b tunes it against the
    /// op deadlines); a test arms a short one so an unanswered command on a
    /// not-yet-landed core fails fast instead of hanging.
    pub control_wait: Duration,
    /// How long a route's wait for its model to register stands before it
    /// answers the start-up 503 with `Retry-After` (rule 12c,
    /// `Registry.wait`'s bound, turned into the awaited watch in
    /// [`await_name`]). The default is [`REGISTER_WAIT_S`]; a test arms a short
    /// one so the bound is proven without standing for the real 60 s.
    pub register_wait: Duration,
    /// How often a streamed answer writes its queue keep-alive while the grant
    /// it waits for has not arrived (Python `QUEUE_BEAT_S`,
    /// `serve/handler.py` 353-357). The default is
    /// [`QUEUE_BEAT_S`]; a test arms a short one so the beat is proven without
    /// standing for the real 10 s.
    pub queue_beat: Duration,
    /// The `/v1/models` row's `created`: the server's start, in unix seconds
    /// (Python `int(svc.started_at)`).
    pub created: u64,
    /// The `--gbnf-grammar` option: whether a request may carry its own GBNF
    /// `grammar`. Off by default, as in the Python (`serve/config.py:792`); a
    /// request's grammar is then the 400 "start the server with
    /// --gbnf-grammar on" (`serve/handler.py:1261-1262`).
    pub gbnf_grammar: bool,
    /// Each model's tokenizer and chat template
    /// ([`crate::model_text::ModelText`]): what `/tokenize`, `/detokenize` and
    /// `/apply-template` read. Empty by default - LC5 fills it from
    /// flowtilla-models; a model with none answers those routes 503.
    pub model_text: std::collections::BTreeMap<ModelId, Arc<dyn crate::model_text::ModelText>>,
    /// Each model's engine facts ([`crate::facts::Facts`]): what `/props` and
    /// `/v1/status` add beyond the core's books, and what `/slots` reads its
    /// rows' `n_ctx` from (`serve/service.py` 1148: the engine's
    /// `max_context`). `None` for a model is "no facts" and every route answers
    /// as without them; the default answers `None` for every model - the
    /// production table fills the static part per booked model through
    /// [`crate::facts::EngineFacts::with_static`] (ENGINE-FACTS P3).
    pub engine_facts: crate::facts::EngineFacts,
    /// The routes whose state only the start-up can build (TM10b-2b): each is
    /// mounted when set. `main.rs` sets every field, except that with telemetry
    /// OFF (TM12's `FLOWTILLA_TELEMETRY` switch) it leaves it at the `None`
    /// default; `None` is for tests and for that OFF boot.
    pub live: LiveRoutes,
    /// The per-model chat defaults the start-up wiring booked: what every chat
    /// request of that model starts from. The service's fields are their source
    /// (basalt @ 0db0a4faa, `serve/server.py:509-512`).
    pub chat_defaults: std::collections::BTreeMap<ModelId, flowtilla_api::openai::request::ChatDefaults>,
    /// The per-model ordered merged sampling map: the one source `/props` reads.
    /// The service's fields merged over the sampling defaults are its source
    /// (basalt @ 0db0a4faa, `serve/server.py:509-512`, the merge at
    /// `serve/server.py:440`); the key order is that merged dict's insertion
    /// order, which `serde_json::Map` keeps in this crate.
    pub sampling_defaults: std::collections::BTreeMap<ModelId, serde_json::Map<String, serde_json::Value>>,
    /// The operator's image-source policy (`MV1b` slice 1): the checked
    /// `--image-url-host`/`--image-dir`/`--image-remote-only` settings as an
    /// [`ImageSources`](flowtilla_engine::media::ImageSources), the request's own
    /// fields at their defaults. Every generating route folds the connection's
    /// classification in ([`crate::media::request_access`], the port of
    /// `handler.py` 320-323 `_image_access`) before the request goes down. The
    /// Python's counterpart is `shared.image_sources` (`serve/server.py:636-637`,
    /// built and checked at 632-635).
    pub image_sources: flowtilla_engine::media::ImageSources,
    /// The per-model `--video-max-tokens` budget (`MV1b` slice 1): the most image
    /// tokens one video may take over all its frames, for the models the server
    /// named one for. The generating routes pass it on the request's
    /// `video_max_tokens`. Python resolves its chain per model at the Service's
    /// build (`serve/server.py:503`: the server option, else the dialect's, else
    /// the 8192 default); the resolution after this option belongs to the media
    /// path, which is where the dialect and the default live.
    pub video_max_tokens: std::collections::BTreeMap<ModelId, u32>,
    /// The in-server request recorder (`RC1b`, `docs/plan.md` row RC1): `None` -
    /// the default - records nothing and [`app`] mounts no recorder layer, so
    /// every existing test and the default server pay nothing. `Some` records
    /// every request to the store; the binary builds it from the
    /// `FLOWTILLA_RECORD_*` environment at start-up (`crate::recorder`).
    pub recorder: Option<Arc<crate::recorder::Recorder>>,
    /// How long `POST /v1/trace` waits for the engine's flight-recorder
    /// dump before answering 504. The default is
    /// [`TRACE_S`](flowtilla_engine::bounds::TRACE_S); a test arms a short
    /// one so a hung engine fails fast instead of standing for the real 15 s.
    pub trace_timeout: Duration,
    pub cache_timeout: Duration,
    /// The bound of the graceful-stop drain (`--stop-drain-s`, default 300 s):
    /// how long the first signal's `Settling` phase waits for admitted turn
    /// requests to finish before the router stop cuts them. Python has no
    /// such option: `serve/server.py::main` runs `serve/router.py::Router.stop`
    /// at once on the first signal.
    pub stop_drain: Duration,
    /// The drain gate (`drain::DrainState`): start it on shutdown to stop
    /// admitting new turn requests and wait for the active ones. One per
    /// server; `main` keeps a clone and part 2 drives it. Default is a
    /// fresh, admitting state. Held in an `Arc` like `live_requests`
    /// below: a bare `DrainState` field type would make the module graph
    /// `routes -> routes::drain -> routes::error_map -> routes::turn ->
    /// routes::body -> routes` a cycle, and the wrapped type is the one
    /// shape the graph does not count.
    pub drain: Arc<drain::DrainState>,
    /// The live-request registry (`POST /v1/answer_now`): the requests
    /// being answered, by id and by session, so a call can set a running
    /// request's [`flowtilla_engine::generate::AnswerNow`] flag. One per
    /// server, shared by every route through the `Arc`.
    pub live_requests: Arc<live::LiveRegistry>,
    /// The request monitor switch (`--no-monitor`, config file `monitor`,
    /// default true): the monitor rings are created with
    /// `MonitorConfig { enabled }`. Off, the rings record nothing and stay
    /// empty. Python has no such switch (USER, 2026-12-10: on by default).
    pub monitor: bool,
}

/// The state of the routes the start-up wires (TM10b-2b-1). 2b-2 added `totals`;
/// TM10's `/metrics` wiring added `telemetry`.
#[derive(Clone, Default)]
pub struct LiveRoutes {
    /// `/api/logs`, `/api/logs/stream` (`serve/handler.py` 543-548).
    pub logs: Option<logs::LogsState>,
    /// `/api/monitor` (handler.py 505) and `/api/monitor/clear` (629-632).
    pub monitor: Option<Arc<dyn monitor::MonitorHub>>,
    /// `/api/pricing`, `/api/totals-reset` (basalt @ 0db0a4faa serve/handler.py 705-744); the start-up fills it.
    pub totals: Option<crate::telemetry::live_input::TotalsRegistry>,
    /// The telemetry hub's handle (TM10): the `/metrics` read's source of the
    /// hardware attribute - the hub's latest snapshot, whose hardware the
    /// sampler reads once per scrape. `None` with telemetry OFF (TM12's
    /// `FLOWTILLA_TELEMETRY` switch) and in tests: the `/metrics` input then
    /// carries the corpus's no-telemetry-attribute value.
    pub telemetry: Option<crate::telemetry::TelemetryHandle>,
    /// The HTTP drain signal: flips to `true` once the router stop has ended
    /// and the server is shutting down. When `Some`, the UI state publisher
    /// closes its streams on it, as `UIState.close` ends every stream on
    /// server shutdown (`serve/util/ui_state.py::UIState.close` via
    /// `serve/handler.py::Server.shutdown`); the log streams wait on the
    /// same signal. `None` in the `Default` and in tests that mount the
    /// routes directly: no watcher is spawned and streams end only by
    /// disconnect or by an explicit `UiState::close`.
    pub drain: Option<watch::Receiver<bool>>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        let no_facts = crate::facts::EngineFacts::none();
        Self {
            service_names: Vec::new(),
            asr_names: Vec::new(),
            service_paths: std::collections::BTreeMap::new(),
            models: Vec::new(),
            api_key: String::new(),
            events_dir: None,
            card_share: false,
            placed_holds: false,
            co_resident: false,
            card_count: 1,
            trusted_origins: Vec::new(),
            allowed_hosts: Vec::new(),
            cors_origins: Vec::new(),
            host_names: crate::security::host_names_for("127.0.0.1", &[], &[], None, &[]),
            audio_max: 100 << 20,
            max_payload: 256 << 20,
            session_headers: Vec::new(),
            control_wait: Duration::from_secs(3600),
            register_wait: REGISTER_WAIT_S,
            queue_beat: QUEUE_BEAT_S,
            created: 0,
            gbnf_grammar: false,
            model_text: std::collections::BTreeMap::new(),
            engine_facts: no_facts,
            live: LiveRoutes::default(),
            chat_defaults: std::collections::BTreeMap::default(),
            sampling_defaults: std::collections::BTreeMap::default(),
            image_sources: flowtilla_engine::media::ImageSources::default(),
            video_max_tokens: std::collections::BTreeMap::default(),
            recorder: None,
            trace_timeout: Duration::from_secs(flowtilla_engine::bounds::TRACE_S),
            cache_timeout: Duration::from_secs(flowtilla_engine::bounds::CACHE_CLEAR_S),
            stop_drain: Duration::from_secs(300),
            drain: Arc::new(drain::DrainState::default()),
            live_requests: Arc::new(live::LiveRegistry::new()),
            monitor: true,
        }
    }
}

impl ServerConfig {
    /// A model's chat defaults: what every request of that model starts from. A
    /// model the start-up wiring booked no defaults for gets the neutral ones
    /// (`ChatDefaults::default()`).
    #[must_use]
    pub fn chat_defaults_of(&self, model: ModelId) -> flowtilla_api::openai::request::ChatDefaults {
        self.chat_defaults.get(&model).cloned().unwrap_or_default()
    }

    /// A model's ordered sampling defaults, `None` for a model nothing booked
    /// them for.
    #[must_use]
    pub fn sampling_defaults_of(&self, model: ModelId) -> Option<&serde_json::Map<String, serde_json::Value>> {
        self.sampling_defaults.get(&model)
    }
}

#[derive(Clone)]
pub(crate) struct Shared {
    handle: RouterHandle,
    /// Carries the drain gate as `cfg.drain` (`ServerConfig::drain`): the
    /// gated turn routes and `/health` read it through here. Kept on the
    /// config so the `Shared` literals the start-up routes build from a
    /// bare handle and config need no drain of their own.
    cfg: Arc<ServerConfig>,
    /// The start-up registry's last published state, taken from the handle
    /// (`RouterHandle::startup`): the name resolution, the shown model and
    /// the start-up 503 read it, and a request for a model not registered
    /// yet waits on its wake-up ([`await_name`]). `None` for a router started
    /// without the start-up wiring (`Router::spawn`): its routes resolve
    /// names through their own config and answer as before the wiring.
    startup: Option<watch::Receiver<StartupView>>,
}

/// The `OWN_PAGE_ROUTES` sentence of the load routes
/// (`serve/handler.py::OWN_PAGE_ROUTES`), as `control::LOAD_WHAT`: the
/// `what` `gates::post_gates` names in the own-page 403.
const LOAD_WHAT: &str = "the model can be loaded or unloaded";

/// The drain-gated form of a `post` mount: `gated_post!(handler, kind, drain)`
/// layers [`drain::gate`] with this mount's kind, one line per gated route.
/// The gate's pre-check is built here, where `gates` and `Shared` are in
/// reach: the load routes run `gates::post_gates`, every other gated
/// mount runs `gates::api_gates`, each on the path and headers the
/// handler would use.
macro_rules! gated_post {
    ($handler:expr, $kind:expr, $drain:expr, $shared:expr) => {{
        let precheck = {
            let shared = $shared.clone();
            if $kind.is_load() {
                Arc::new(move |path: &str, headers: &axum::http::HeaderMap| {
                    gates::post_gates(&shared, path, LOAD_WHAT, headers)
                }) as drain::Precheck
            } else {
                Arc::new(move |path: &str, headers: &axum::http::HeaderMap| gates::api_gates(&shared, path, headers))
                    as drain::Precheck
            }
        };
        $handler.layer(axum::middleware::from_fn_with_state(
            ($drain.clone(), $kind, precheck),
            drain::gate,
        ))
    }};
}

/// The start-up live routers, built before `Shared` takes the handle.
struct LiveBuilt {
    logs: Option<logs::LogsRoutes>,
    monitor: Option<monitor::MonitorState>,
    totals: Option<pricing::PricingRoutes>,
}

fn build_live(handle: &RouterHandle, cfg: &ServerConfig) -> LiveBuilt {
    let live = &cfg.live;
    LiveBuilt {
        logs: live
            .logs
            .clone()
            .map(|s| logs::LogsRoutes::new(handle.clone(), cfg.clone(), s)),
        monitor: live
            .monitor
            .clone()
            .map(|hub| monitor::MonitorState::new(handle.clone(), cfg.clone(), hub)),
        totals: live
            .totals
            .clone()
            .map(|registry| pricing::PricingRoutes::new(handle.clone(), cfg.clone(), registry)),
    }
}

fn mount_responses(router: Router<Shared>, shared: &Shared) -> Router<Shared> {
    // The drain comes from the config the `Shared` carries, so this
    // signature names no `drain::` type: a `drain::DrainState` parameter
    // would be a `routes -> routes::drain` uses edge, closing a module
    // cycle through `drain -> body -> routes`.
    let drain = (*shared.cfg.drain).clone();
    let shared = Shared::clone(shared);
    router
        .route(
            "/v1/responses",
            gated_post!(post(responses::responses), drain::DrainKind::Responses, drain, shared),
        )
        .route(
            "/v1/responses/",
            gated_post!(post(responses::responses), drain::DrainKind::Responses, drain, shared),
        )
        .route(
            "/v1/responses/{*rest}",
            gated_post!(
                post(responses::responses_nested),
                drain::DrainKind::Responses,
                drain,
                shared
            ),
        )
}

fn mount_embeddings(router: Router<Shared>, shared: &Shared) -> Router<Shared> {
    if shared.cfg.service_names.is_empty() {
        return router;
    }
    let drain = (*shared.cfg.drain).clone();
    let shared = Shared::clone(shared);
    // Embeddings uses the shared drain table like completions.
    router.route(
        "/v1/embeddings",
        gated_post!(
            post(embeddings::embeddings),
            drain::DrainKind::Completions,
            drain,
            shared
        ),
    )
}

fn mount_transcriptions(router: Router<Shared>, shared: &Shared) -> Router<Shared> {
    if shared.cfg.asr_names.is_empty() {
        return router;
    }
    let drain = (*shared.cfg.drain).clone();
    let shared = Shared::clone(shared);
    router.route(
        "/v1/audio/transcriptions",
        gated_post!(
            post(transcriptions::transcriptions),
            drain::DrainKind::Completions,
            drain,
            shared
        ),
    )
}

/// `KoboldCpp`'s routes (`serve/handler.py::Handler.do_POST`, `serve/handler.py::Handler._kobold_generate`): the token count,
/// ungated like `/tokenize`, and the two generate routes, drain-gated with the
/// shared table as `/v1/completions` is (the same error shapes).
fn mount_kobold(router: Router<Shared>, shared: &Shared) -> Router<Shared> {
    let drain = (*shared.cfg.drain).clone();
    let shared = Shared::clone(shared);
    router
        .route("/api/extra/version", get(kobold::version))
        .route("/api/extra/tokencount", post(kobold::tokencount))
        .route(
            "/api/v1/generate",
            gated_post!(post(kobold::generate), drain::DrainKind::Completions, drain, shared),
        )
        .route(
            "/api/extra/generate/stream",
            gated_post!(post(kobold::generate), drain::DrainKind::Completions, drain, shared),
        )
}

/// The app: every route task 6b-1 owns (`docs/plan.md` §6). A GET on a POST
/// route is answered by [`fallback`], which gives the Python's `POST_ONLY_PATHS`
/// 405 with `Allow: POST` - both the unmounted paths (through `.fallback`) and
/// the mounted `.route(p, post(h))` ones (through `.method_not_allowed_fallback`);
/// unknown paths answer 404 `{"error": {"message": "not found"}}` like the
/// Python's default.
pub fn app(handle: RouterHandle, cfg: ServerConfig) -> Router {
    let built = build_live(&handle, &cfg);
    let (live_logs, live_monitor, live_totals) = (built.logs, built.monitor, built.totals);
    let recorder = cfg.recorder.clone(); // RC1b: `None` mounts no recorder layer.
    let live_drain = cfg.live.drain.clone(); // UI-state drain signal, taken before `cfg` moves.
    let drain = (*cfg.drain).clone();
    let startup = handle.startup();
    let shared = Shared {
        handle,
        cfg: Arc::new(cfg),
        startup,
    };
    let app = mount_responses(
        Router::new()
            .route("/health", get(status::health))
            .route("/api/health", get(status::health))
            .route("/v1/models", get(status::models))
            .route("/models", get(status::models))
            .route("/slots", get(status::slots))
            .route("/v1/rollback_signals", get(status::rollback_signals_route))
            .route("/metrics", get(status::metrics))
            .route("/v1/status", get(status::v1_status))
            .route("/props", get(status::props))
            .route("/v1/cards", get(cards::cards_get).post(cards::cards_post))
            .route("/sleep", post(control::sleep_route))
            .route("/wake", post(control::wake_route))
            .route(
                "/load",
                gated_post!(post(control::load_route), drain::DrainKind::Load, drain, shared),
            )
            .route("/unload", post(control::unload_route))
            .route("/v1/vram", post(ops::vram_route))
            .route("/v1/trace", post(ops::trace_route))
            .route("/v1/cache/clear", post(cache::cache_clear_route))
            .route("/v1/answer_now", post(ops::answer_now_route))
            .route(
                "/v1/load",
                gated_post!(post(control::v1_load), drain::DrainKind::Load, drain, shared),
            )
            .route("/v1/unload", post(control::v1_unload))
            .route(
                "/models/load",
                gated_post!(post(control::v1_load), drain::DrainKind::Load, drain, shared),
            )
            .route("/models/unload", post(control::v1_unload))
            .route(
                "/v1/chat/completions",
                gated_post!(post(chat::chat_completions), drain::DrainKind::Chat, drain, shared),
            )
            .route(
                "/v1/messages",
                gated_post!(post(messages::messages), drain::DrainKind::Messages, drain, shared),
            )
            .route("/v1/messages/count_tokens", post(messages::count_tokens))
            .route(
                "/v1/v1/messages",
                gated_post!(post(messages::messages), drain::DrainKind::Messages, drain, shared),
            )
            .route("/v1/v1/messages/count_tokens", post(messages::count_tokens))
            .route(
                "/v1/completions",
                gated_post!(post(util::completions), drain::DrainKind::Completions, drain, shared),
            ),
        &shared,
    )
    .route("/tokenize", post(util::tokenize))
    .route("/detokenize", post(util::detokenize))
    .route("/apply-template", post(util::apply_template))
    // TM5b: the web router, merged before the edge layer (Python's
    // `parse_request` fronts the page); CSP from `trusted_origins`.
    .merge(web::router_with(&shared.cfg.trusted_origins).with_state(()));
    let app = mount_embeddings(app, &shared);
    let app = mount_transcriptions(app, &shared);
    let app = mount_kobold(app, &shared);

    let ui_state_routes = ui_state::UiStateRoutes::from_shared(shared.clone(), live_drain);
    let mut app = app.merge(ui_state::router(ui_state_routes).with_state(()));
    app = app.merge(events::router(shared.clone()).with_state(()));
    // TM10b-2b-1: merged before the fallback and under the edge layer.
    if let Some(state) = live_logs {
        app = app.merge(logs::router(state).with_state(()));
    }
    if let Some(state) = live_monitor {
        app = app.merge(monitor::router(state).with_state(()));
    }
    if let Some(routes) = live_totals {
        app = app.merge(pricing::gated_router(routes).with_state(()));
    }
    let app = app
        .fallback(fallback)
        .method_not_allowed_fallback(fallback)
        .layer(axum::middleware::from_fn_with_state(shared.clone(), control_peer::gate))
        .layer(axum::middleware::from_fn_with_state(shared.clone(), gates::edge))
        .with_state(shared);
    // RC1b: the recorder wraps the whole app when configured; `None` is the
    // app exactly as before.
    match recorder {
        Some(recorder) => {
            let wrapped =
                axum::middleware::from_fn_with_state(recorder, crate::recorder::capture::middleware).layer(app);
            Router::new().fallback_service(wrapped)
        }
        None => app,
    }
}

/// Python: `serve/handler.py` 50-54 `POST_ONLY_PATHS` - a GET on one of these is
/// a client probing the address, so it is told the method with an `Allow: POST`
/// header, not "not found". The `/v1/v1` aliases are not entries of their own:
/// `do_GET` folds the path before the method table (465, [`request_path`]), so
/// a GET on an alias reaches the canonical entry and the 405 names it.
const POST_ONLY_PATHS: [&str; 10] = [
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/responses",
    "/tokenize",
    "/detokenize",
    "/api/v1/generate",
    "/api/extra/generate/stream",
    "/api/extra/tokencount",
];

/// Python: `serve/handler.py` 110-113 `request_path`: the route of a request
/// target - no query (a URI's path carries none), no trailing slash, and the
/// doubled `/v1` of the two Anthropic paths undone (99-113 `V1_V1_ALIASES`).
fn request_path(path: &str) -> &str {
    let stripped = path.trim_end_matches('/');
    match stripped {
        "/v1/v1/messages" => "/v1/messages",
        "/v1/v1/messages/count_tokens" => "/v1/messages/count_tokens",
        other => other,
    }
}

/// Python: `serve/handler.py` 610-618 (the `do_GET` tail) and 619-665, 795-812,
/// 838-850 (the `do_POST` tail): a GET on a `POST_ONLY_PATHS` route answers 405
/// with `Allow: POST`, a GET on an unimplemented family path answers the 501
/// (`routes::util`), an unknown `/v1/` POST the `OpenAI` 404 and anything else
/// the bare `{"error": {"message": "not found"}}`.
///
/// A POST is gated before it is answered, as `do_POST` gates it (621-626):
/// `_authorized` first, then the `/v1` and tokenizer page check. Without that
/// an unmounted POST reached the 404 with nothing but the edge `Host` check in
/// front of it, so on a keyed server `POST /v1/nope` with no key answered the
/// 404 instead of the 401 - the key was never asked for on a path that does not
/// exist. The own-page check does not run here: `do_POST` reads
/// `OWN_PAGE_ROUTES.get(path)` (628) and an unmounted path is in no such route,
/// so Python skips it too. After the gates the POST is `routes::util`'s: the
/// body (the 400 "send a JSON object"), the model resolution and only then the
/// family 501 / `unknown_url` 404 / not-found answers (`do_POST` 795-850). A
/// GET is gated only for the key on a family path, as `do_GET` gates it (613).
async fn fallback(State(shared): State<Shared>, req: Request) -> Response {
    let path = req.uri().path().to_string();
    if req.method() == Method::POST {
        if let Err(deny) = gates::api_gates(&shared, &path, req.headers()) {
            return deny;
        }
        return util::post_unmounted(&shared, req).await;
    }
    if req.method() == Method::GET {
        // Python folds the path before the method table (`serve/handler.py`
        // 465 over 110-113): a GET on a `/v1/v1` alias is a GET on the
        // canonical path, the 405 names the folded path (608-610), and the
        // family check reads the same figure.
        let folded = request_path(&path);
        if POST_ONLY_PATHS.contains(&folded) {
            let mut response = body::json_response(
                StatusCode::METHOD_NOT_ALLOWED,
                &body::err_body("invalid_request_error", &format!("{folded} answers a POST, not a GET")),
            );
            if let Ok(value) = HeaderValue::from_str("POST") {
                response.headers_mut().insert(header::ALLOW, value);
            }
            return response;
        }
        if let Some(answer) = util::get_family(&shared, folded, req.headers()) {
            return answer;
        }
    }
    body::json_response(StatusCode::NOT_FOUND, &body::msg_body("not found"))
}

/// The model a route with no `model` names: `Router.shown()` runs current.
/// With the start-up registry wired this is the registry's front (the first
/// registered model); while the registration runs and nothing is registered
/// yet it is `None`, and the route that needs a model answers the start-up 503
/// with `Retry-After` (rule R5.1, `shown()` first). Without the registry the
/// first configured model stands, as before the wiring.
pub(crate) fn shown_model(shared: &Shared) -> Option<ModelId> {
    match &shared.startup {
        Some(startup) => startup.borrow().shown(),
        None => shared.cfg.models.first().map(|(id, _name)| *id),
    }
}

/// The shown model's alias, or `None` where the server shows none yet: the
/// `model` figure `/health` and `/v1/status` name (`serve/handler.py` 566 and
/// `serve/service.py` 1271 read `shown.model` / `self.model`).
pub(crate) fn shown_alias(shared: &Shared) -> Option<String> {
    shown_model(shared).map(|model| alias_of(shared, model))
}

/// One model's alias as the config names it, or the placeholder the `/slots`
/// rows use for a model the config does not list.
pub(crate) fn alias_of(shared: &Shared, model: ModelId) -> String {
    shared
        .cfg
        .models
        .iter()
        .find(|(known, _)| *known == model)
        .map_or_else(|| format!("model-{}", model.0), |(_, name)| name.clone())
}

/// `parse_qs(urlsplit(self.path).query).get("model", [None])[0]`: the first
/// `model=` pair of the query, as `/slots`, `/metrics` and `/props` read it
/// (`serve/handler.py` 73, 515, 870). The pair is read the way Python's
/// `parse_qs` reads it - [`model_of_query`] - so a blank `model=` names no model
/// and the shown model stands, and a percent- or plus-encoded name is decoded
/// before it is matched.
pub(crate) fn query_model(req: &Request) -> Option<String> {
    model_of_query(req.uri().query())
}

/// The `model` figure of a query string, as Python's
/// `parse_qs(query).get("model", [None])[0]` reads it (python3 3.10+ defaults):
/// the query splits on `&` only; a pair with no `=` is ignored; name and value
/// are both decoded by [`unquote_plus`]; a pair whose value is empty is dropped
/// (`keep_blank_values=False`); and the first pair whose decoded name is `model`
/// wins. `None` is the shown model.
fn model_of_query(query: Option<&str>) -> Option<String> {
    let query = query?;
    for pair in query.split('&') {
        // `split_once` takes the first `=`; a pair with no `=` is Python's
        // `partition` with an empty value, which `keep_blank_values=False`
        // drops, so the two skips below are that one rule.
        let Some((name, value)) = pair.split_once('=') else {
            continue;
        };
        if value.is_empty() {
            continue;
        }
        if unquote_plus(name) == "model" {
            return Some(unquote_plus(value));
        }
    }
    None
}

/// Decode one query component the way Python's `unquote_plus` does - what
/// `parse_qs` runs on both the name and the value: every literal `+` becomes a
/// space first, then each `%XX` becomes the byte `XX`, an escape that is not two
/// hex digits left as its text `%XX`, and the bytes become UTF-8 with
/// undecodable bytes replaced by U+FFFD, as `bytes.decode("utf-8", "replace")`
/// does. Written by hand: the crate adds no dependency and no `unsafe`.
fn unquote_plus(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            // A `%` with two hex digits after it is the escape; the guard keeps
            // `bytes[i + 1]` and `bytes[i + 2]` in bounds. A `%` without them
            // falls to the catch-all below and is left as its text.
            b'%' if i + 2 < bytes.len() => {
                if let (Some(high), Some(low)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                    out.push(high * 16 + low);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            other => {
                out.push(other);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// One hex digit's value, or `None` where the byte is not a hex digit.
fn hex_val(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// The model a route with no `model` names, or the answer that route must
/// send instead: with the registry and nothing registered yet the start-up
/// 503 (rule R5.1 - a control route holds for the model that is not up yet,
/// it does not 404 it); without the registry, the plain 404 of a server that
/// has no models at all, as before the wiring.
pub(crate) fn shown_or_answer(shared: &Shared) -> Result<ModelId, Response> {
    shown_model(shared).ok_or_else(|| match &shared.startup {
        Some(startup) => starting_response(&startup.borrow().starting_text()),
        None => body::json_response(StatusCode::NOT_FOUND, &body::err_body_plain_not_found()),
    })
}

/// The start-up 503: the Python's `ServerStarting` body shape (`server_error`)
/// with the start-up text and the `Retry-After` of rule R4.10 (`RETRY_AFTER_S`).
/// Only this answer carries the header; a refused model asks for no retry. The
/// header goes on through `body::refusal_answer`, the server's one writer of it.
pub(crate) fn starting_response(message: &str) -> Response {
    body::refusal_answer(
        StatusCode::SERVICE_UNAVAILABLE,
        &body::err_body("server_error", message),
        Some(RETRY_AFTER_S),
    )
}

/// The start-up gate of the routes that need a shown model (rule R5.1:
/// `shown()` runs first): `Some` of the start-up 503 while the registry is
/// wired and has shown no model yet, `None` for a read that stands - and for
/// a server without the start-up wiring, which never gates.
pub(crate) fn starting_gate(shared: &Shared) -> Option<Response> {
    let view = shared.startup.as_ref()?.borrow();
    if view.shown().is_some() {
        return None;
    }
    Some(starting_response(&view.starting_text()))
}

/// The result of looking a name up while the registration runs: either the
/// model, or an answer to send back (the start-up 503, the refused model's
/// reason, or the caller's 404 once every slot is checked).
pub(crate) enum Lookup {
    /// The name is registered: the request goes on to the router.
    Model(ModelId),
    /// The request must wait for its slot (the Python blocks in
    /// `Registry.wait`); the handler awaits `StartupView` changes and retries.
    Wait,
    /// The answer to send now: the start-up 503 (`starting_response`), the
    /// refused model's 503, or the 404.
    Answer(Response),
}

/// Look `name` up through the start-up registry (`Router.await_model` and
/// `Registry.slot_for`, rule 12c). A registered name gives its model and a
/// still-starting one says `Wait`; a refused one answers the 503 reason, and a
/// name nothing answers to after the finish is the caller's 404. Without the
/// registry the name resolves through the config exactly as before the wiring.
pub(crate) fn lookup_name(shared: &Shared, name: &str) -> Lookup {
    let Some(startup) = &shared.startup else {
        return match shared.cfg.models.iter().find(|(_id, model)| model == name) {
            Some((id, _)) => Lookup::Model(*id),
            None => Lookup::Answer(body::json_response(
                StatusCode::NOT_FOUND,
                &body::msg_body("model not found"),
            )),
        };
    };
    match startup.borrow().outcome_of(name) {
        Await::Proceed { model } => Lookup::Model(model),
        Await::Held => Lookup::Wait,
        Await::Starting { message } => Lookup::Answer(starting_response(&message)),
        Await::Failed { message } => Lookup::Answer(body::json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &body::err_body("server_error", &message),
        )),
        Await::Unknown => Lookup::Answer(body::json_response(
            StatusCode::NOT_FOUND,
            &body::msg_body("model not found"),
        )),
    }
}

/// Wait for `name` to resolve, at most [`ServerConfig::register_wait`] (the
/// default `REGISTER_WAIT_S`): the Python's handler thread blocked in
/// `Registry.wait`'s `cv.wait_for`, turned into an awaited watch - every
/// start-up change republishes `StartupView` and the lookup runs again, and the
/// bound answers a still-starting name the 503 with `Retry-After`. Without the
/// registry the lookup is the config's and instant, exactly as before the
/// wiring.
pub(crate) async fn await_name(shared: &Shared, name: &str) -> Result<ModelId, Response> {
    let Some(mut startup) = shared.startup.clone() else {
        return match lookup_name(shared, name) {
            Lookup::Model(model) => Ok(model),
            // The lookup without the registry never waits.
            Lookup::Wait => name_still_starting(),
            Lookup::Answer(answer) => Err(answer),
        };
    };
    let deadline = tokio::time::Instant::now() + shared.cfg.register_wait;
    loop {
        match lookup_name(shared, name) {
            Lookup::Model(model) => return Ok(model),
            Lookup::Answer(answer) => return Err(answer),
            Lookup::Wait => {}
        }
        // Bounded twice over: the wait is the registry's republish or the one
        // `register_wait` bound, whichever comes first (design.md §3.1: every
        // await is bounded), and a gone sender is the ended server.
        match tokio::time::timeout_at(deadline, startup.changed()).await {
            Err(_) | Ok(Err(_)) => {
                return Err(starting_response(&startup.borrow_and_update().starting_text()));
            }
            Ok(Ok(())) => {}
        }
    }
}

/// The `Lookup::Wait` of a server without the registry: its lookup answers
/// from the config and cannot stand; the 503 keeps the `match` over `Lookup`
/// a match over `Lookup` without a wildcard arm.
fn name_still_starting() -> Result<ModelId, Response> {
    Err(starting_response("the server is starting"))
}

/// The name resolution of the generation routes: [`await_name`] plus the
/// Python's single-model fallback (`serve/handler.py` 806-810, rule
/// `docs/inventory.md`'s "single-model fallback", conformance golden
/// `015-chat-unknown-model`): with one model configured and a non-blank name
/// nothing answers to, the name cannot route anywhere else, so the shown
/// model serves the request and the reply names the served model, never the
/// requested one (`serve/handler.py` 815). The fallback is the generation
/// surface's alone - the control routes and the reads keep the plain 404
/// (`serve/handler.py` 676-679, 538-540, 896-898) - and a blank name stays
/// the 404: a conversation must name its model.
pub(crate) async fn await_generation_name(shared: &Shared, name: &str) -> Result<ModelId, Response> {
    let refuse_service = |model: ModelId| {
        let name = shared
            .cfg
            .models
            .iter()
            .find(|(id, _)| *id == model)
            .map(|(_, name)| name)?;
        let (serves, route) = if shared.cfg.service_names.contains(name) {
            ("embeddings", "/v1/embeddings")
        } else if shared.cfg.asr_names.contains(name) {
            ("speech-to-text", "/v1/audio/transcriptions")
        } else {
            return None;
        };
        let body = serde_json::json!({
            "error": {
                "message": format!("{name} serves {serves}: POST {route}"),
                "type": "invalid_request_error",
                "param": "model",
                "code": "model_is_a_service",
            }
        })
        .to_string();
        Some(body::json_response(StatusCode::BAD_REQUEST, &body))
    };
    match await_name(shared, name).await {
        Ok(model) => match refuse_service(model) {
            Some(answer) => Err(answer),
            None => Ok(model),
        },
        Err(answer)
            if answer.status() == StatusCode::NOT_FOUND && !name.trim().is_empty() && shared.cfg.models.len() <= 1 =>
        {
            // The one model serves the unknown name; with nothing shown the
            // 404 stands as the shared lookup answered it.
            let model = shown_model(shared).ok_or(answer)?;
            match refuse_service(model) {
                Some(answer) => Err(answer),
                None => Ok(model),
            }
        }
        Err(answer) => Err(answer),
    }
}

#[cfg(test)]
mod tests {
    use super::model_of_query;

    /// [`query_model`] is Python's `parse_qs(urlsplit(self.path).query).get("model",
    /// [None])[0]` (`serve/handler.py` 73, 515, 870); it reads the query off the
    /// request and hands it to [`model_of_query`], the parse this table pins (the
    /// route that reads it is driven over HTTP in `tests/query_model_parse_qs.rs`).
    /// Every expected value below is that expression read off python3 (3.10+
    /// defaults), run as:
    ///
    /// ```text
    /// $ python3 -c "
    /// from urllib.parse import parse_qs, urlsplit
    /// cases = ['model=a','model=','model=&model=b','model=a%3Ab','model=a+b','model=a%2',
    ///          'x=1&model=c','modelx=1','model','%6Dodel=d','model=%FF']
    /// for q in cases:
    ///     d = parse_qs(urlsplit('http://h/p?'+q).query)
    ///     print(repr(q), '->', repr(d.get('model', [None])[0]))
    /// "
    /// 'model=a'      -> 'a'
    /// 'model='       -> None
    /// 'model=&model=b' -> 'b'
    /// 'model=a%3Ab'  -> 'a:b'
    /// 'model=a+b'    -> 'a b'
    /// 'model=a%2'    -> 'a%2'
    /// 'x=1&model=c'  -> 'c'
    /// 'modelx=1'     -> None
    /// 'model'        -> None
    /// '%6Dodel=d'    -> 'd'
    /// 'model=%FF'    -> '\ufffd'
    /// ```
    ///
    /// The rules that fixes them: the query splits on `&` only; a pair with no `=`
    /// is ignored; name and value are both decoded (`+` to a space, then `%XX`,
    /// with an escape that is not two hex digits left as its text, then UTF-8 with
    /// undecodable bytes replaced by U+FFFD); a pair whose value is empty is
    /// dropped (`keep_blank_values=False`); and the FIRST remaining pair whose
    /// decoded name is `model` wins. `None` is the shown model.
    #[test]
    fn model_of_query_reads_the_model_like_parse_qs() {
        let cases: Vec<(&str, Option<&str>)> = vec![
            ("model=a", Some("a")),
            ("model=", None),
            ("model=&model=b", Some("b")),
            ("model=a%3Ab", Some("a:b")),
            ("model=a+b", Some("a b")),
            ("model=a%2", Some("a%2")),
            ("x=1&model=c", Some("c")),
            ("modelx=1", None),
            ("model", None),
            ("%6Dodel=d", Some("d")),
            ("model=%FF", Some("\u{FFFD}")),
            // The first non-blank `model` wins; a blank one is dropped, so the
            // later pair stands and an all-blank query names nothing.
            ("model=a&model=b", Some("a")),
            ("model=&model=", None),
            // A raw value that is non-empty but decodes to a space is kept.
            ("model=%20", Some(" ")),
            // An encoded `+` stays a `+`; only a literal `+` is a space.
            ("model=%2B", Some("+")),
            // The name is matched as decoded, case-sensitively.
            ("MODEL=a", None),
        ];
        for (query, want) in cases {
            assert_eq!(model_of_query(Some(query)).as_deref(), want, "query {query:?}");
        }
        // No query at all is the shown model, as `parse_qs("")` names nothing.
        assert_eq!(model_of_query(None), None);
    }
}
