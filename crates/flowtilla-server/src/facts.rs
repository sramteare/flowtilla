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

    /// The engine binary this model was launched with: the per-model `engine-bin`
    /// (the model's own entry, the `engine` section's, or the command line's
    /// `--engine-bin` - the merged per-model value the server's Basalt backend
    /// reads), `None` for engines that have no binary (e.g. an OpenAI-compatible
    /// child).
    pub engine_bin: Option<String>,

    /// Whether the engine binary's flags were read at start-up (EU8): `Some(true)`
    /// when `--list-flags` answered and the model's engine words were checked
    /// against it, `Some(false)` when the binary could not be run or timed out
    /// and the model started unchecked, `None` for engines with no binary
    /// (the generic adapter). Only `Some(false)` is rendered on `/metrics`.
    pub flags_checked: Option<bool>,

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

    /// Image input on (`svc.vision is not None`), `None` where these facts hold
    /// no vision record for the model: the generic adapter's static facts carry
    /// none - Flowtilla wires no vision of its own for a generic engine, and the
    /// engine answers on its own (the route's media check skips such a model, as
    /// it always has for one the facts do not cover).
    pub vision: Option<bool>,

    /// Video input on (`svc.video_on()`), `None` where these facts hold no
    /// video record: Python's `video_on` is `false` whenever the vision is none
    /// (a start-up fact, `Some(false)`), and the vision-on case reads the
    /// encoder's `VIDEO` line and the `FFmpeg` check - no start-up source for
    /// either - so a vision-on model and the generic adapter hold no record
    /// (`None`) rather than an invented `false` (a filed LOW followup).
    pub video: Option<bool>,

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

/// One model's consolidated per-model facts: the fields the routes read per
/// model, held together instead of as separate maps.
#[derive(Clone, Debug, Default)]
pub struct ModelFacts {
    /// Per-model replica (`MV1b` slice 7): which replica a model stands on, so
    /// the status routes - which hold no request's grant - can read the model's
    /// engine `VIDEO ` line for [`EngineFacts::video_on`] (Python's
    /// `svc.video_on()` reads `self.vision.video_state()`,
    /// `serve/service.py` 1443-1445). The start-up wiring fills it per booked
    /// model; `None` until filled.
    pub replica: Option<flowtilla_router::api::ReplicaId>,

    /// Per-model image input: each Basalt model's `vision is not None`
    /// (the `vision` the production builder fills per model, see
    /// [`EngineFacts::vision`]), `None` until filled.
    pub vision: Option<bool>,

    /// Per-model chat-template capabilities from each served model's
    /// `RenderModel` caps (lane E's DeepSeek hook): the `/props`
    /// `chat_template_caps` the static facts answer for a model until
    /// ENGINE-FACTS P3 gives the rest of `Facts` real sources. Empty for a
    /// model whose caps are the empty map or that has no render.
    pub render_caps: serde_json::Map<String, serde_json::Value>,

    /// Per-model "reads video" (`MV1b` slice 1): each Basalt model's dialect
    /// `video_pad` non-empty - Python's `self.dialect.video_pad` the route's
    /// media check reads (`serve/service.py` 1451-1452: `if not
    /// self.dialect.video_pad` refuses "this model reads no video"). `None`
    /// for a model with no dialect record (the generic adapter: its video
    /// reading stays "not wired", `None`, and the check skips, as the vision
    /// fact does).
    pub reads_video: Option<bool>,

    /// Whether the model's `--fit-max-tokens` is on (Python's per-model
    /// `fit_max_tokens`, basalt @ 0db0a4faa `serve/server.py::build_model`).
    pub fit_max_tokens: bool,
}

/// How the routes get a model's engine facts and a replica's live facts
/// (ENGINE-FACTS, integrator decision (b)): [`EngineFacts::of_model`] is the
/// static part `/props` and `/v1/status` read - `None` is "no facts", the answer
/// the Python gives for a model the engine has not answered for; the production
/// builder fills it per booked model with [`EngineFacts::with_static`]
/// (ENGINE-FACTS P3); [`EngineFacts::live`] is one replica's [`LiveFacts`], a
/// borrow of the watch its backend publishes on, keyed per replica so a pool's
/// replicas each keep their own; the per-model facts in [`ModelFacts`] - the
/// model's configured `--fit-max-tokens` ([`EngineFacts::fit_max_tokens`])
/// and image-input flag ([`EngineFacts::vision`]) among them - are held in
/// one `models` map the production builder fills.
/// Cheap to clone: every part is shared.
#[derive(Clone)]
pub struct EngineFacts {
    /// The static facts per model.
    of_model: std::sync::Arc<dyn Fn(flowtilla_router::api::ModelId) -> Option<Facts> + Send + Sync>,
    /// Each replica's live-facts watch, as its backend handed it out.
    live: std::sync::Arc<
        std::collections::BTreeMap<flowtilla_router::api::ReplicaId, tokio::sync::watch::Receiver<LiveFacts>>,
    >,
    /// The consolidated per-model facts, keyed by model.
    models: std::sync::Arc<std::collections::BTreeMap<flowtilla_router::api::ModelId, ModelFacts>>,
    /// Per-replica engine `VIDEO ` line watches (`MV1b` slice 1): the engine's
    /// video encoder state - Python's `vision.video_state()` the media check
    /// reads (`serve/service.py` 1466-1470 `_video_state_check`, 1443
    /// `video_on`). Empty for a replica whose engine reports no `VIDEO ` line
    /// (the generic adapter): its video state stays "not wired", `None`, and
    /// the check skips. The watch starts empty and the engine's READY fills it
    /// (`flowtilla-engine`'s `BasaltBackend::video_watch`).
    video: std::sync::Arc<
        std::collections::BTreeMap<flowtilla_router::api::ReplicaId, tokio::sync::watch::Receiver<Option<String>>>,
    >,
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
            models: std::sync::Arc::new(std::collections::BTreeMap::new()),
            video: std::sync::Arc::new(std::collections::BTreeMap::new()),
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
    /// whose `--fit-max-tokens` is on. The static part answers `None` until the
    /// production builder fills it with [`EngineFacts::with_static`]
    /// (ENGINE-FACTS P3); on its own the table is live facts alone.
    #[must_use]
    pub fn from_table(
        live: std::collections::BTreeMap<flowtilla_router::api::ReplicaId, tokio::sync::watch::Receiver<LiveFacts>>,
        fit_max_tokens: std::collections::BTreeSet<flowtilla_router::api::ModelId>,
    ) -> Self {
        let models = fit_max_tokens
            .into_iter()
            .map(|model| {
                (
                    model,
                    ModelFacts {
                        fit_max_tokens: true,
                        ..ModelFacts::default()
                    },
                )
            })
            .collect();
        Self {
            of_model: std::sync::Arc::new(|_model| None),
            live: std::sync::Arc::new(live),
            models: std::sync::Arc::new(models),
            video: std::sync::Arc::new(std::collections::BTreeMap::new()),
        }
    }

    /// The model's static engine facts, `None` where it has none. The served
    /// model's render caps (lane E's hook) overlay the facts' `dialect_caps`
    /// where the production table carries them; caps WITHOUT static facts are
    /// not engine facts - the model still answers `None` here, and the
    /// `/props` route reads the caps through [`EngineFacts::chat_template_caps`].
    #[must_use]
    pub fn of_model(&self, model: flowtilla_router::api::ModelId) -> Option<Facts> {
        let mut facts = (self.of_model)(model)?;
        if let Some(caps) = self
            .models
            .get(&model)
            .map(|model_facts| &model_facts.render_caps)
            .filter(|caps| !caps.is_empty())
            .cloned()
        {
            facts.dialect_caps = caps;
        }
        Some(facts)
    }

    /// The model's chat-template capabilities as its served render carries
    /// them (lane E's DeepSeek hook): the `/props` `chat_template_caps` of a
    /// model whose static engine facts are not wired yet (ENGINE-FACTS P3),
    /// `None` where the table carries no caps for the model.
    #[must_use]
    pub fn chat_template_caps(
        &self,
        model: flowtilla_router::api::ModelId,
    ) -> Option<serde_json::Map<String, serde_json::Value>> {
        self.models
            .get(&model)
            .map(|model_facts| &model_facts.render_caps)
            .filter(|caps| !caps.is_empty())
            .cloned()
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
        self.models
            .get(&model)
            .is_some_and(|model_facts| model_facts.fit_max_tokens)
    }

    /// The production builder's per-model static facts (ENGINE-FACTS P3), which
    /// main.rs fills with each booked model's [`Facts`]: the `/props` and
    /// `/v1/status` readers take them through [`EngineFacts::of_model`], and the
    /// served render's caps still overlay `dialect_caps` on top. A closure and
    /// not a map, because the production facts overlay the replica's live chain
    /// over the static figures at read time (the shown context's
    /// `max_context or known_ctx or configured` chain, basalt @ 0db0a4faa
    /// `serve/service.py` 120-121, and `total_slots`/`batch` off the replica's
    /// [`LiveFacts`], 1080, 1086); keeps the live table and the per-model
    /// facts as they are.
    #[must_use]
    pub fn with_static(
        self,
        of_model: impl Fn(flowtilla_router::api::ModelId) -> Option<Facts> + Send + Sync + 'static,
    ) -> Self {
        Self {
            of_model: std::sync::Arc::new(of_model),
            ..self
        }
    }

    /// Replaces the vision of every model in `models` (production fills
    /// `models` through `with_models` in `launch.rs`; this setter replaces
    /// one field per model). Absent models get `None`, so the static-facts
    /// fallback resumes, and an entry is added for each model only the new
    /// map has, keeping every other per-model field, the live table and the
    /// static facts as they are.
    #[must_use]
    pub fn with_vision(self, vision: std::collections::BTreeMap<flowtilla_router::api::ModelId, bool>) -> Self {
        let mut models = (*self.models).clone();
        for (model, model_facts) in &mut models {
            model_facts.vision = vision.get(model).copied();
        }
        for (model, value) in vision {
            models.entry(model).or_default().vision = Some(value);
        }
        Self {
            models: std::sync::Arc::new(models),
            ..self
        }
    }

    /// Replaces the render caps of every model in `models` (production fills
    /// `models` through `with_models` in `launch.rs`; this setter replaces
    /// one field per model). Absent models get the empty map, and an entry
    /// is added for each model only the new map has (non-empty only where
    /// the dialect's caps are ported), keeping every other per-model field,
    /// the live table and the static facts as they are.
    #[must_use]
    pub fn with_render_caps(
        self,
        render_caps: std::collections::BTreeMap<
            flowtilla_router::api::ModelId,
            serde_json::Map<String, serde_json::Value>,
        >,
    ) -> Self {
        let mut models = (*self.models).clone();
        for (model, model_facts) in &mut models {
            model_facts.render_caps = render_caps.get(model).cloned().unwrap_or_default();
        }
        for (model, caps) in render_caps {
            models.entry(model).or_default().render_caps = caps;
        }
        Self {
            models: std::sync::Arc::new(models),
            ..self
        }
    }

    /// Replaces the reads-video of every model in `models` (`MV1b` slice 1;
    /// production fills `models` through `with_models` in `launch.rs`; this
    /// setter replaces one field per model). Absent models get `None`, and
    /// an entry is added for each model only the new map has, keeping every
    /// other table as it is.
    #[must_use]
    pub fn with_reads_video(
        self,
        reads_video: std::collections::BTreeMap<flowtilla_router::api::ModelId, bool>,
    ) -> Self {
        let mut models = (*self.models).clone();
        for (model, model_facts) in &mut models {
            model_facts.reads_video = reads_video.get(model).copied();
        }
        for (model, value) in reads_video {
            models.entry(model).or_default().reads_video = Some(value);
        }
        Self {
            models: std::sync::Arc::new(models),
            ..self
        }
    }

    /// The production builder's consolidated per-model facts, which
    /// `checked_books_with_probe` fills with each booked model's
    /// [`ModelFacts`]; replaces `models` whole, keeping every other table
    /// as it is.
    #[must_use]
    pub fn with_models(self, models: std::collections::BTreeMap<flowtilla_router::api::ModelId, ModelFacts>) -> Self {
        Self {
            models: std::sync::Arc::new(models),
            ..self
        }
    }

    /// The production builder's per-replica `VIDEO ` line watches (`MV1b` slice
    /// 1), which main.rs fills from each Basalt backend's
    /// `BasaltBackend::video_watch`; keeps every other table as it is.
    #[must_use]
    pub fn with_video(
        self,
        video: std::collections::BTreeMap<
            flowtilla_router::api::ReplicaId,
            tokio::sync::watch::Receiver<Option<String>>,
        >,
    ) -> Self {
        Self {
            video: std::sync::Arc::new(video),
            ..self
        }
    }

    /// Replaces the replica of every model in `models` (`MV1b` slice 7;
    /// production fills `models` through `with_models` in `launch.rs`; this
    /// setter replaces one field per model). Absent models get `None`, and
    /// an entry is added for each model only the new map has, keeping every
    /// other table as it is. The replica has one reader -
    /// [`EngineFacts::model_video_state`] - and no public accessor: the
    /// routes read the replica through it, never the id itself.
    #[must_use]
    pub fn with_replicas(
        self,
        replica_of: std::collections::BTreeMap<flowtilla_router::api::ModelId, flowtilla_router::api::ReplicaId>,
    ) -> Self {
        let mut models = (*self.models).clone();
        for (model, model_facts) in &mut models {
            model_facts.replica = replica_of.get(model).copied();
        }
        for (model, replica) in replica_of {
            models.entry(model).or_default().replica = Some(replica);
        }
        Self {
            models: std::sync::Arc::new(models),
            ..self
        }
    }

    /// Whether the model takes image input, as the route's media check reads it:
    /// the per-model map's entry when the production builder filled one, else the
    /// static facts' `vision` WHERE they hold a vision record for the model
    /// (`self.of_model(model).and_then(|facts| facts.vision)`) - the generic
    /// adapter's static facts hold none, so they answer nothing here.
    ///
    /// - `None`: vision is not wired here - the map holds no entry and the static
    ///   facts hold no vision record for this model (the generic adapter:
    ///   Flowtilla wires no vision of its own, and the engine answers on its own),
    ///   so the route's media check skips, as it always has for a model the
    ///   facts do not cover.
    /// - `Some(false)`: Python's `self.vision is None` (basalt @ 0db0a4faa
    ///   serve/service.py 1507): the model's image input is off, so the exact
    ///   no-vision 400 answers. That includes a sidecar dropped under lazy
    ///   loading of a single model (serve/server.py 369-375, 441-442).
    /// - `Some(true)`: Python's `self.vision is not None` - a `Vision` sidecar, or
    ///   `EngineVision` for "dynamic" (serve/server.py 438-453) - so the check
    ///   passes.
    #[must_use]
    pub fn vision(&self, model: flowtilla_router::api::ModelId) -> Option<bool> {
        self.models
            .get(&model)
            .and_then(|model_facts| model_facts.vision)
            .or_else(|| self.of_model(model).and_then(|facts| facts.vision))
    }

    /// Whether the model reads video, as the route's media check reads it
    /// (`MV1b` slice 1): the per-model map's entry - each Basalt model's dialect
    /// `video_pad` non-empty, the fill of [`EngineFacts::with_reads_video`] -
    /// and `None` where the map holds none (the generic adapter: its video
    /// reading stays "not wired" and the check skips, as the vision fact does
    /// for the same model). Python's `self.dialect.video_pad`
    /// (basalt @ 0db0a4faa `serve/service.py` 1451-1452).
    #[must_use]
    pub fn reads_video(&self, model: flowtilla_router::api::ModelId) -> Option<bool> {
        self.models.get(&model).and_then(|model_facts| model_facts.reads_video)
    }

    /// The replica's engine `VIDEO ` line state (`MV1b` slice 1): the outer
    /// `None` where the replica's engine reports no `VIDEO ` line at all (the
    /// watch table holds none - the generic adapter, or a replica whose checks
    /// failed), and the inner `Option` the engine's line left: `None` until the
    /// engine says, `Some(text)` as its `VIDEO on|off ...` line read at READY
    /// (basalt @ 0db0a4faa `serve/engine/process.py` 380-394). The route's
    /// media check reads it through `routes::media::video_encoder_of`
    /// (`serve/service.py` 1466-1470 `_video_state_check`).
    // The double Option is the record's own shape: the table's `None` (no watch
    // for the replica) over the watch's `Option<String>` (the engine has not
    // said yet).
    #[allow(clippy::option_option, reason = "the table's None over the watch's Option")]
    #[must_use]
    pub fn video_state(&self, replica: flowtilla_router::api::ReplicaId) -> Option<Option<String>> {
        self.video.get(&replica).map(|watch| watch.borrow().clone())
    }

    /// The state [`EngineFacts::video_state`] answers, for the model's
    /// replica, for routes that pick no replica (`count_tokens`): the model's
    /// `ModelFacts.replica` to that replica's `VIDEO ` line watch, `None` when
    /// the model has no `replica` or its replica has no watch.
    // The double Option is the record's own shape: the table's `None` (no watch
    // for the replica) over the watch's `Option<String>` (the engine has not
    // said yet).
    #[allow(clippy::option_option, reason = "the table's None over the watch's Option")]
    #[must_use]
    pub fn model_video_state(&self, model: flowtilla_router::api::ModelId) -> Option<Option<String>> {
        self.models
            .get(&model)
            .and_then(|model_facts| model_facts.replica)
            .and_then(|replica| self.video_state(replica))
    }

    /// Whether the model reads video RIGHT NOW, as the three status routes read
    /// it (`MV1b` slice 7): the port of Python's `Service.video_on()`
    /// (basalt @ 0db0a4faa `serve/service.py` 1439-1445), which answers what
    /// `/v1/models`' `architecture.input_modalities`, `/props`'
    /// `modalities.video` and the `basalt` capabilities block read:
    ///
    /// * `None` - these facts hold no vision record for the model (the generic
    ///   adapter): no record, never an invented figure - the routes keep the
    ///   static fact's own `None` there.
    /// * `Some(false)` - Python's first two rules: the vision is none
    ///   (`self.vision is None`, which is this table's `Some(false)`), or the
    ///   model reads no video (`not self.dialect.video_pad` - this table's
    ///   `reads_video` not `Some(true)`, `None` included: a model with no
    ///   dialect record reads no video, as Python's empty `video_pad` does).
    /// * `Some(true)` / `Some(false)` - the vision is on and the model reads
    ///   video: the engine's `VIDEO ` line decides - `on...` reads the video,
    ///   anything else (the line not yet arrived, `off <reason>`, no watch for
    ///   the model's replica) does not, exactly as Python's
    ///   `bool(state) and state.startswith("on")` reads the silence.
    #[must_use]
    pub fn video_on(&self, model: flowtilla_router::api::ModelId) -> Option<bool> {
        if !self.vision(model)? {
            // Python: `self.vision is None` -> False. The `?` above already
            // answered `None` for a model with no vision record.
            return Some(false);
        }
        if self.reads_video(model) != Some(true) {
            // Python: `not self.dialect.video_pad` -> False.
            return Some(false);
        }
        let state = self.model_video_state(model).flatten();
        // Python: `bool(state) and state.startswith("on")` - the silence, a
        // missing watch and an `off ...` line all read false.
        Some(state.is_some_and(|state| state.starts_with("on")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_entry_and_no_static_facts_answers_none() {
        let m = flowtilla_router::api::ModelId(1);
        assert_eq!(EngineFacts::none().vision(m), None);
    }

    #[test]
    fn an_entry_true_answers_some_true_over_static_false() {
        let m = flowtilla_router::api::ModelId(1);
        let static_facts = Facts {
            vision: Some(false),
            ..Facts::default()
        };
        let engine = EngineFacts::from_fn(move |_model| Some(static_facts.clone()));
        let vision = std::collections::BTreeMap::from([(m, true)]);
        let facts = engine.with_vision(vision);
        assert_eq!(facts.vision(m), Some(true));
    }

    #[test]
    fn an_entry_false_answers_some_false_over_static_true() {
        let m = flowtilla_router::api::ModelId(1);
        let static_facts = Facts {
            vision: Some(true),
            ..Facts::default()
        };
        let engine = EngineFacts::from_fn(move |_model| Some(static_facts.clone()));
        let vision = std::collections::BTreeMap::from([(m, false)]);
        let facts = engine.with_vision(vision);
        assert_eq!(facts.vision(m), Some(false));
    }

    #[test]
    fn no_entry_falls_back_to_the_static_fact() {
        let m = flowtilla_router::api::ModelId(1);
        let bare = flowtilla_router::api::ModelId(2);
        let other = flowtilla_router::api::ModelId(3);
        let static_facts = Facts {
            vision: Some(true),
            ..Facts::default()
        };
        let engine = EngineFacts::from_fn(move |model| if model == m { Some(static_facts.clone()) } else { None });
        let vision = std::collections::BTreeMap::from([(other, true)]);
        let facts = engine.with_vision(vision);
        assert_eq!(facts.vision(m), Some(true));
        assert_eq!(facts.vision(bare), None);
    }

    #[test]
    fn with_vision_keeps_the_live_table_and_the_fit_set() {
        let (tx, rx) = tokio::sync::watch::channel(LiveFacts {
            max_context: 8192,
            known_ctx: 8192,
            batch: 2,
        });
        let replica = flowtilla_router::api::ReplicaId(1);
        let model = flowtilla_router::api::ModelId(1);
        let live = std::collections::BTreeMap::from([(replica, rx)]);
        let mut fit = std::collections::BTreeSet::new();
        fit.insert(model);
        let vision = std::collections::BTreeMap::from([(model, true)]);
        let facts = EngineFacts::from_table(live, fit).with_vision(vision);
        let published = facts.live(replica);
        assert!(published.is_some(), "the replica's live facts");
        assert_eq!(published.map(|l| l.max_context), Some(8192));
        assert_eq!(published.map(|l| l.known_ctx), Some(8192));
        assert_eq!(published.map(|l| l.batch), Some(2));
        assert!(facts.fit_max_tokens(model));
        assert_eq!(facts.vision(model), Some(true));
        drop(tx);
    }

    #[test]
    fn the_production_table_has_no_vision_until_it_is_filled() {
        let m = flowtilla_router::api::ModelId(1);
        let facts = EngineFacts::from_table(std::collections::BTreeMap::new(), std::collections::BTreeSet::new());
        assert_eq!(facts.vision(m), None);
        assert_eq!(facts.of_model(m), None);
    }

    /// ENGINE-FACTS P3's regression guard: the generic adapter's static facts
    /// carry NO vision record (`Facts::vision` stays `None` - Flowtilla wires no
    /// vision of its own for a generic engine), and a model whose facts hold no
    /// record answers `None` here too: the route's media check skips and the
    /// engine answers on its own, exactly as it did before the static facts.
    /// The fill must not turn "no record" into a known-off `Some(false)`, which
    /// would newly refuse an image request the engine could have taken.
    #[test]
    fn static_facts_without_a_vision_record_answer_none() {
        let m = flowtilla_router::api::ModelId(1);
        let static_facts = Facts {
            engine: String::new(),
            model_path: Some("/packs/m.gguf".to_string()),
            ..Facts::default()
        };
        let engine = EngineFacts::from_fn(move |_| Some(static_facts.clone()));
        assert_eq!(engine.vision(m), None, "facts without a vision record answer none");
        assert!(engine.of_model(m).is_some(), "the facts themselves still answer");
    }

    /// `MV1b` slice 1: the "reads video" map answers its entries and `None`
    /// for a model nothing filled (the generic adapter's shape).
    #[test]
    fn reads_video_answers_the_map_and_nothing_else() {
        let m = flowtilla_router::api::ModelId(1);
        let bare = flowtilla_router::api::ModelId(2);
        assert_eq!(EngineFacts::none().reads_video(m), None);
        let reads = std::collections::BTreeMap::from([(m, true), (bare, false)]);
        let facts = EngineFacts::from_fn(|_| None).with_reads_video(reads);
        assert_eq!(facts.reads_video(m), Some(true));
        assert_eq!(facts.reads_video(bare), Some(false));
        let unknown = flowtilla_router::api::ModelId(3);
        assert_eq!(facts.reads_video(unknown), None);
    }

    /// `MV1b` slice 1: the `VIDEO ` watch answers the replica's state - the
    /// watch's value once the engine said, `None` before - and `None` for a
    /// replica whose engine reports no line.
    #[test]
    fn video_state_answers_the_watch_per_replica() {
        let replica = flowtilla_router::api::ReplicaId(1);
        let other = flowtilla_router::api::ReplicaId(2);
        let (tx, rx) = tokio::sync::watch::channel(None);
        let video = std::collections::BTreeMap::from([(replica, rx)]);
        let facts = EngineFacts::from_table(std::collections::BTreeMap::new(), std::collections::BTreeSet::new())
            .with_video(video);
        assert_eq!(facts.video_state(replica), Some(None), "the engine has not said yet");
        assert_eq!(facts.video_state(other), None, "no watch for this replica");
        tx.send(Some("on FFmpeg 8".to_string())).ok();
        assert_eq!(facts.video_state(replica), Some(Some("on FFmpeg 8".to_string())));
        drop(tx);
    }

    /// `MV1b` slice 7: `video_on` is Python's `Service.video_on()`
    /// (`serve/service.py` 1439-1445) over the tables - the vision record's
    /// absence answers `None`, the vision off and the model that reads no video
    /// answer `Some(false)` by rule, and the `VIDEO ` line decides the rest:
    /// `on...` true, the silence, an `off ...` line and a missing watch all
    /// false.
    #[test]
    fn video_on_ports_the_python_rule() {
        let model = flowtilla_router::api::ModelId(1);
        let replica = flowtilla_router::api::ReplicaId(7);

        // No vision record at all: the generic adapter's shape - no answer.
        assert_eq!(EngineFacts::none().video_on(model), None);

        // The vision off: Python's first rule, false by rule whatever else.
        let vision_off = EngineFacts::from_fn(|_| None).with_vision(std::collections::BTreeMap::from([(model, false)]));
        assert_eq!(vision_off.video_on(model), Some(false));

        // The vision on, the model reads no video (DeepSeek41's shape): false.
        let no_video_pad = EngineFacts::from_fn(|_| None)
            .with_vision(std::collections::BTreeMap::from([(model, true)]))
            .with_reads_video(std::collections::BTreeMap::from([(model, false)]));
        assert_eq!(no_video_pad.video_on(model), Some(false));

        // The vision on, no dialect record: Python's empty `video_pad` reads
        // false too - never an invented true.
        let no_dialect = EngineFacts::from_fn(|_| None).with_vision(std::collections::BTreeMap::from([(model, true)]));
        assert_eq!(no_dialect.video_on(model), Some(false));

        // The vision on and the model reads video: the watch decides.
        let (tx, rx) = tokio::sync::watch::channel(None);
        let wired = EngineFacts::from_fn(|_| None)
            .with_vision(std::collections::BTreeMap::from([(model, true)]))
            .with_reads_video(std::collections::BTreeMap::from([(model, true)]))
            .with_video(std::collections::BTreeMap::from([(replica, rx)]))
            .with_replicas(std::collections::BTreeMap::from([(model, replica)]));
        assert_eq!(wired.video_on(model), Some(false), "the engine has not said");
        tx.send(Some("off FFmpeg not found".to_string())).ok();
        assert_eq!(wired.video_on(model), Some(false), "an off line reads false");
        tx.send(Some("on FFmpeg 8".to_string())).ok();
        assert_eq!(wired.video_on(model), Some(true), "an on line reads true");
        drop(tx);

        // No replica for the model (the wiring's shape never holds one, but the
        // rule is Python's: the silence reads false).
        let unwired = EngineFacts::from_fn(|_| None)
            .with_vision(std::collections::BTreeMap::from([(model, true)]))
            .with_reads_video(std::collections::BTreeMap::from([(model, true)]));
        assert_eq!(unwired.video_on(model), Some(false));
    }

    #[test]
    fn with_static_answers_the_models_facts_and_keeps_the_table() {
        let m = flowtilla_router::api::ModelId(1);
        let bare = flowtilla_router::api::ModelId(2);
        let replica = flowtilla_router::api::ReplicaId(1);
        let (tx, rx) = tokio::sync::watch::channel(LiveFacts {
            max_context: 8192,
            known_ctx: 8192,
            batch: 2,
        });
        let live = std::collections::BTreeMap::from([(replica, rx)]);
        let mut fit = std::collections::BTreeSet::new();
        fit.insert(m);
        let facts = Facts {
            engine: "basalt".to_string(),
            model_path: Some("/packs/m.basalt".to_string()),
            ..Facts::default()
        };
        let statics = std::collections::BTreeMap::from([(m, facts.clone())]);
        let engine = EngineFacts::from_table(live, fit).with_static(move |model| statics.get(&model).cloned());
        assert_eq!(engine.of_model(m), Some(facts), "the booked model answers its facts");
        assert_eq!(engine.of_model(bare), None, "a model nothing booked answers no facts");
        assert!(engine.fit_max_tokens(m), "the fit set survives the fill");
        assert_eq!(
            engine.live(replica).map(|l| l.batch),
            Some(2),
            "the live table survives the fill"
        );
        drop(tx);
    }
}
