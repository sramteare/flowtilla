//! One model's engine facts as the server's `/props` and `/v1/status` read them
//! (Python `serve/handler.py` 945-980 `_props` and `serve/service.py`
//! 1297-1340 `v1_status`, basalt-live-main @ 0db0a4faa).
//!
//! It is the port LC5 fills from the engine adapter; the tests here use plain
//! data. Flowtilla is engine-agnostic, so unlike the Python, which only ever
//! talks about Basalt, this struct names the engine it describes.

/// What one model's engine reports about itself: the numbers and flags the two
/// status routes answer with, and nothing else. Plain data, no logic.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Facts {
    /// The engine's name, e.g. `"basalt"` (`build_info` is `"<engine> <version>"`).
    pub engine: String,

    /// The engine's version, if it reports one (Python `engine.info["version"]`).
    pub version: Option<String>,

    /// The context the engine serves (`engine.max_context`): `n_ctx`,
    /// `cache_max_tokens`, `context.native` / `max_positions`.
    pub n_ctx: u64,

    /// The slots (`slot_stats()["total"]`).
    pub total_slots: u32,

    /// The chat template source (`template.source`).
    pub chat_template: String,

    /// The sampling defaults as Python names them (`sampling_defaults`):
    /// `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `repetition_penalty`,
    /// `presence_penalty`, `frequency_penalty`, `penalty_last_n`, ... - the
    /// route picks and renames.
    pub sampling_defaults: serde_json::Map<String, serde_json::Value>,

    /// The model file, if the engine names one (`engine.model_path`).
    pub model_path: Option<String>,

    /// Image input on (`svc.vision is not None`).
    pub vision: bool,

    /// Video input on (`svc.video_on()`).
    pub video: bool,

    /// The engine restarts a model itself (`hasattr(engine, "restart")`):
    /// `models_autoload`, `auto_load`.
    pub autoload: bool,

    /// The chat template's capabilities (`dict(dialect.caps)`).
    pub dialect_caps: serde_json::Map<String, serde_json::Value>,

    /// The engine's batch (`engine.batch`): `concurrency.serving` / `requested`
    /// are `max(1, batch)`.
    pub batch: u32,

    /// The K/V ceiling of all sessions together, if the engine has elastic KV
    /// (`info["elastic_kv_ceiling"]`).
    pub elastic_kv_ceiling: Option<u64>,

    /// Python's per-model `fit_max_tokens` (`--fit-max-tokens`,
    /// `serve/server.py` 501 -> `serve/service.py` 210): `true` makes an
    /// over-long cap clip to the room the counted prompt leaves instead of the
    /// engine's overflow 400 (`clip = unset or fit_max_tokens`,
    /// `serve/service.py` 1502; `serve/handler.py` 1422, 1515; the clip runs in
    /// `PromptText.settle`, `serve/prompt.py` 100-111); `false` - Python's
    /// default - until Flowtilla can configure it (a filed followup).
    pub fit_max_tokens: bool,
}

pub use flowtilla_engine::backend::LiveFacts;

/// How the routes get a model's engine facts and a replica's live facts
/// (ENGINE-FACTS, integrator decision (b)): [`EngineFacts::of_model`] is the
/// static part `/props` and `/v1/status` read - `None` is "no facts", the answer
/// the Python gives for a model the engine has not answered for, and the
/// production table answers `None` until the static fields have real sources
/// (ENGINE-FACTS P3); [`EngineFacts::live`] is one replica's [`LiveFacts`], a
/// borrow of the watch its backend publishes on, keyed per replica so a pool's
/// replicas each keep their own; [`EngineFacts::fit_max_tokens`] is the
/// model's configured `--fit-max-tokens`. Cheap to clone: every part is shared.
#[derive(Clone)]
pub struct EngineFacts {
    /// The static facts per model.
    of_model: std::sync::Arc<dyn Fn(flowtilla_router::api::ModelId) -> Option<Facts> + Send + Sync>,
    /// Each replica's live-facts watch, as its backend handed it out.
    live: std::sync::Arc<
        std::collections::BTreeMap<flowtilla_router::api::ReplicaId, tokio::sync::watch::Receiver<LiveFacts>>,
    >,
    /// The models whose `--fit-max-tokens` is on.
    fit_max_tokens: std::sync::Arc<std::collections::BTreeSet<flowtilla_router::api::ModelId>>,
}

impl EngineFacts {
    /// No facts at all: every model answers `None`, every replica `None`, and
    /// no model fits its cap - the server before anything is wired.
    #[must_use]
    pub fn none() -> Self {
        Self::from_fn(|_model| None)
    }

    /// Static facts from `of_model` and nothing live: the tests' constructor.
    #[must_use]
    pub fn from_fn(of_model: impl Fn(flowtilla_router::api::ModelId) -> Option<Facts> + Send + Sync + 'static) -> Self {
        Self {
            of_model: std::sync::Arc::new(of_model),
            live: std::sync::Arc::new(std::collections::BTreeMap::new()),
            fit_max_tokens: std::sync::Arc::new(std::collections::BTreeSet::new()),
        }
    }

    /// Test hook, not API: `self` with `live` as its replicas' live-facts watches, so a test keeps
    /// [`EngineFacts::from_fn`]'s static facts and adds live ones (production builds with [`EngineFacts::from_table`]).
    #[doc(hidden)]
    #[must_use]
    pub fn with_live(
        self,
        live: std::collections::BTreeMap<flowtilla_router::api::ReplicaId, tokio::sync::watch::Receiver<LiveFacts>>,
    ) -> Self {
        Self {
            live: std::sync::Arc::new(live),
            ..self
        }
    }

    /// The production table: each replica's live-facts watch and the models
    /// whose `--fit-max-tokens` is on. The static part answers `None` until
    /// ENGINE-FACTS P3 gives its fields real sources.
    #[must_use]
    pub fn from_table(
        live: std::collections::BTreeMap<flowtilla_router::api::ReplicaId, tokio::sync::watch::Receiver<LiveFacts>>,
        fit_max_tokens: std::collections::BTreeSet<flowtilla_router::api::ModelId>,
    ) -> Self {
        Self {
            of_model: std::sync::Arc::new(|_model| None),
            live: std::sync::Arc::new(live),
            fit_max_tokens: std::sync::Arc::new(fit_max_tokens),
        }
    }

    /// The model's static engine facts, `None` where it has none.
    #[must_use]
    pub fn of_model(&self, model: flowtilla_router::api::ModelId) -> Option<Facts> {
        (self.of_model)(model)
    }

    /// The replica's live facts as its backend last published them, `None` for
    /// a replica whose backend publishes none.
    #[must_use]
    pub fn live(&self, replica: flowtilla_router::api::ReplicaId) -> Option<LiveFacts> {
        self.live.get(&replica).map(|watch| *watch.borrow())
    }

    /// Whether the model's `--fit-max-tokens` is on (Python's per-model
    /// `fit_max_tokens`, basalt @ 0db0a4faa serve/server.py 501).
    #[must_use]
    pub fn fit_max_tokens(&self, model: flowtilla_router::api::ModelId) -> bool {
        self.fit_max_tokens.contains(&model)
    }
}
