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

/// How the status routes get one model's engine facts: `None` is "no facts",
/// the answer the Python gives for a model the engine has not answered for.
pub type EngineFacts = std::sync::Arc<dyn Fn(flowtilla_router::api::ModelId) -> Option<Facts> + Send + Sync>;
