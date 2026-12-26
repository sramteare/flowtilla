//! The per-model checks and the Basalt launch: the backend builds, the
//! flag probe, the booked facts and the vision/cache helpers, kept apart
//! from the stop wiring in `main.rs`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use crate::{book_settings, config_multi, vision_word_of, Booked};

use flowtilla_config::cli::{AnswerRoom, ModelSettings};
use flowtilla_config::profile::BackendKind;
use flowtilla_config::schema::{LoadedConfig, ModelSpec};
use flowtilla_engine::backend::LaunchSpec;
use flowtilla_engine::basalt::argv::{self, flag_value, vision_of_mode, BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::folders::{check_conversation_folders, ModelLaunches};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::pack::{cache_dir as pack_cache_dir, pack_info, Pack, PackInfo};
use flowtilla_engine::basalt::probe;
use flowtilla_engine::basalt::served::ServedBasalt;
use flowtilla_engine::basalt::suspend_cuda::Driver as CudaDriver;
use flowtilla_engine::openai_child::backend::{LifeBounds, OpenAiChildBackend};
use flowtilla_engine::shaping::AnswerRoom as ShapedAnswerRoom;
use flowtilla_hw::hardware::Hardware;
use flowtilla_router::api::{ReplicaBackend, ReplicaId, Setup};
use flowtilla_server::basalt_kit::{select_and_build, KitSettings};
use flowtilla_server::facts::ModelFacts;
use flowtilla_server::model_text::{BasaltText, ModelText};
use flowtilla_server::routes::ServerConfig;

/// The start-up result of one model's checks: its backend, the per-model
/// facts its render and dialect carry, and the start-up pieces the wiring
/// takes apart - taken apart by [`checked_books_with_probe`] and not kept
/// after start-up. `facts` carries the `/props` caps its render carries
/// (lane E's DeepSeek hook; empty where the dialect's caps are not ported)
/// and, since `MV1b` slice 1, whether the model's dialect reads video
/// (Python `self.dialect.video_pad` non-empty, `serve/service_prompt.py::ServicePrompt._check_videos`).
/// Each is `None`/empty for an engine that carries no such fact (the generic
/// adapter), with `replica`, `vision` and `fit_max_tokens` left at their
/// defaults for `checked_books_with_probe` to fill; the engine's `VIDEO `
/// line watch (Python `vision.video_state()`,
/// `serve/service_prompt.py::ServicePrompt.video_on`, `serve/service_prompt.py::ServicePrompt._video_state_check`)
/// rides separately below, `None` for an engine that reports no such line
/// (the generic adapter). `template_source` is the `/props` `chat_template`
/// its render answers (ENGINE-FACTS P3: Python's `svc.template.source`,
/// [`flowtilla_engine::family::Renderer::source`] - the named encoder's
/// source, a Jinja render's own template text, or empty where the render is
/// none or the engine is the generic adapter).
pub(crate) struct Launched {
    pub(crate) backend: Arc<dyn ReplicaBackend>,
    pub(crate) facts: ModelFacts,
    pub(crate) template_source: String,
    pub(crate) video: Option<tokio::sync::watch::Receiver<Option<String>>>,
    /// The model's [`ModelText`] port (B2): what `/tokenize`, `/detokenize`,
    /// `/apply-template` and `/v1/messages/count_tokens` read. `Some` for a
    /// Basalt model - the pack's leaked tokenizer and its render, the SAME two
    /// pieces the backend above carries - and `None` for the generic adapter,
    /// which has no Basalt pack and no tokenizer of its own (its models keep
    /// answering the port-less 503).
    pub(crate) text: Option<Arc<dyn ModelText>>,
    /// EU8: whether the model's engine flags were read at start-up -
    /// `Some(true)` checked against `--list-flags`, `Some(false)` started
    /// unchecked, `None` for engines with no binary.
    pub(crate) flags_checked: Option<bool>,
    /// EU8: the `--list-flags` set the built backend was handed (read back
    /// from it, so a `None` passed to `BasaltBackend::new` shows here).
    pub(crate) known: Option<std::collections::BTreeSet<String>>,
    /// The final launch argv of every replica, for the start-up folder clash
    /// check (`serve/server.py::check_models`).
    pub(crate) launches: ModelLaunches,
}

/// The parked-footprint reader every Basalt engine gets (CC1 sleep slice A):
/// the hw crate's process-by-GPU footprint - Python's `vram.process_by_gpu`,
/// `serve/util/vram.py:55-67`, measured at sleep (`serve/engine/process.py:798`).
/// The engine crate may not read the hardware (integrator decision 3 of
/// `logs/briefs/DESIGN-la4.md`), so the server hands the reader in as a closure
/// over the machine's reader. The checkpoint driver beside it - `basalt_backend`
/// installs `suspend_cuda`'s `Driver` with `with_driver` - is the real one.
pub(crate) fn parked_footprint_reader(
    hardware: &Arc<dyn Hardware>,
) -> Arc<dyn Fn(u32) -> Vec<(u32, u64)> + Send + Sync> {
    let hardware = Arc::clone(hardware);
    Arc::new(move |pid: u32| footprint_of(&hardware, pid))
}

/// Python's `vram.process_by_gpu` (`serve/util/vram.py:55-67`) as the park's
/// footprint: the MiB `pid` holds per card, keyed by the card's NVML index (as
/// Python's `_Nvml(index)` loop keys it). Where NVML does not list the process
/// anywhere, or one of its amounts is unreadable, Python answers `None` and the
/// caller must not take that for zero (`serve/engine/process.py:798`; the wake
/// check passes on unknown, `serve/service.py:847`) - the engine's seam is a
/// `Vec`, so unknown answers empty: the same pass.
fn footprint_of(hardware: &Arc<dyn Hardware>, pid: u32) -> Vec<(u32, u64)> {
    let Ok(cards) = hardware.cards() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for card in cards {
        let Some(processes) = card.processes else {
            continue;
        };
        // Python's `mine = [b for p, b in processes(g) if p == pid]`
        // (`serve/util/vram.py:63`): a card the pid is not on is skipped.
        let held: Vec<Option<u64>> = processes
            .iter()
            .filter(|held| held.pid == pid)
            .map(|held| held.used_mib)
            .collect();
        if held.is_empty() {
            continue;
        }
        // Python (`serve/util/vram.py:64-65`): one unreadable amount makes the
        // WHOLE answer `None`, never a partial sum.
        if held.iter().any(Option::is_none) {
            return Vec::new();
        }
        // DIVERGENCE, documented (CC1 review LOW): Python sums the same-pid
        // entries' raw bytes and shifts once (`sum(mine) >> 20`,
        // `serve/util/vram.py:66`); the hw reader shifts each entry to MiB
        // first (`nvml.rs:153-154`), so this sums per-entry MiB - at most a
        // sub-MiB undercount per extra same-pid entry on one card, never an
        // overcount, and the checks compare whole MiB. A bytes-level hw reading
        // is a later change if the divergence ever matters.
        let mib: u64 = held.iter().filter_map(|mib| *mib).sum();
        out.push((card.nvml_index, mib));
    }
    out
}

/// Step g, second half: ONE model's check - the build of its backend, and the
/// errors that build can carry. The Python's own per-model step inside
/// `register`'s loop (`serve/server.py:765-790 @ basalt 0db0a4faa`): a
/// `ModelError` there is one `refuse(i, str(e))` and the loop goes on, so this
/// answers `Err` with the reason and the CALLER decides alone whether the start
/// survives it.
///
/// # Errors
///
/// The reason this model's checks failed, in the Python's own words.
pub(crate) fn check_model(
    spec: &ModelSpec,
    model: Option<&ModelSettings>,
    log_dir: &Path,
    replica: ReplicaId,
    multi: bool,
    hardware: &Arc<dyn Hardware>,
    probe: &mut ProbeCtx,
) -> Result<Launched, String> {
    let checked = match spec.backend {
        BackendKind::Basalt => basalt_backend(spec, model, log_dir, replica.0, multi, hardware, probe)?,
        BackendKind::OpenAiChild => {
            // `load_config_file_with_profiles` refuses an `openai_child`
            // entry without a profile, so this is the one case the loader
            // never leaves.
            let Some(profile) = spec.profile.clone() else {
                return Err(format!(
                    "--config: model {}: an \"openai_child\" entry carries no profile",
                    spec.name
                ));
            };
            let backend = OpenAiChildBackend::new(profile, log_dir.to_path_buf(), spec.name.clone())
                .with_bounds(LifeBounds::production());
            // The generic adapter has no chat template of its own (Python's
            // Basalt-only `/props` has no counterpart here): the facts'
            // `chat_template` stays empty (ENGINE-FACTS P3). MV1b slice 1: it
            // carries no dialect and no `VIDEO ` line either, so its video
            // facts stay `None` and the route's video checks skip it, as the
            // vision fact does.
            Launched {
                backend: Arc::new(backend) as Arc<dyn ReplicaBackend>,
                // The generic adapter carries no render caps and no dialect,
                // so `facts` is all defaults: an empty render-caps map and
                // `reads_video: None`.
                facts: ModelFacts::default(),
                template_source: String::new(),
                video: None,
                // B2: the generic adapter has no Basalt pack and no tokenizer
                // of its own, so its models keep the port-less 503.
                text: None,
                flags_checked: None,
                known: None,
                launches: ModelLaunches {
                    alias: spec.name.clone(),
                    // Python's check reads `getattr(replica.engine, "spawn", (None, []))[1]`
                    // (`serve/server.py::check_models`): without a Basalt spawn this is `[]`,
                    // so a generic adapter never holds a conversation folder.
                    replicas: Vec::new(),
                },
            }
        }
    };
    Ok(checked)
}

/// EU8: one distinct engine binary's `--list-flags` outcome, cached for the
/// whole start-up so two models on one binary probe once.
#[derive(Clone)]
enum FlagProbe {
    /// The binary listed its flags; engine words are checked against them.
    Checked(std::collections::BTreeSet<String>),
    /// The binary could not be run or timed out: start unchecked.
    Unchecked,
    /// The binary ran but lists no flags (the `NoFlagList` text).
    NoFlagList(String),
}

/// EU8: the start-up's flag-probe state - the per-binary cache, the probe
/// timeout ([`probe::LIST_FLAGS_TIMEOUT`] in production; tests pass a short
/// one so a hanging stub answers unchecked promptly) and the config path
/// the `--config <file>` check place names.
pub(crate) struct ProbeCtx {
    cache: BTreeMap<String, FlagProbe>,
    timeout: Duration,
    config_path: PathBuf,
}

impl ProbeCtx {
    pub(crate) fn new(config_path: PathBuf, timeout: Duration) -> Self {
        Self {
            cache: BTreeMap::new(),
            timeout,
            config_path,
        }
    }

    pub(crate) fn production(config_path: &Path) -> Self {
        Self::new(config_path.to_path_buf(), probe::LIST_FLAGS_TIMEOUT)
    }

    /// Probe `engine_bin` once, caching every outcome by the exact binary
    /// string.
    fn probe(&mut self, engine_bin: &str) -> FlagProbe {
        if let Some(hit) = self.cache.get(engine_bin) {
            return hit.clone();
        }
        let outcome = match probe::engine_flags_of(Path::new(engine_bin), self.timeout) {
            Ok(Some(flags)) => FlagProbe::Checked(flags),
            Ok(None) => FlagProbe::Unchecked,
            Err(err) => FlagProbe::NoFlagList(err.to_string()),
        };
        self.cache.insert(engine_bin.to_string(), outcome.clone());
        outcome
    }
}

/// EU8: probe `engine_bin` and check the model's file then command-line
/// engine words against the flags it lists (or, unchecked, still refuse the
/// `--gpu*` server words); answers the known set for [`BasaltBackend::new`]
/// and whether the model was checked.
///
/// # Errors
/// The refusal for a binary that lists no flags or an engine word it does
/// not list, naming the model.
fn probe_model_flags(
    probe: &mut ProbeCtx,
    engine_bin: &str,
    spec: &ModelSpec,
    model: Option<&ModelSettings>,
) -> Result<(Option<std::collections::BTreeSet<String>>, Option<bool>), String> {
    match probe.probe(engine_bin) {
        FlagProbe::Checked(flags) => {
            let place = format!("--config {}", probe.config_path.display());
            if let Some(m) = model {
                probe::check_engine_flags(&m.file_words, Some(&flags), &place)
                    .map_err(|why| format!("--config: model {}: {why}", spec.name))?;
                probe::check_engine_flags(&m.cli_words, Some(&flags), "command line")
                    .map_err(|why| format!("--config: model {}: {why}", spec.name))?;
            }
            Ok((Some(flags), Some(true)))
        }
        FlagProbe::NoFlagList(why) => Err(format!("--config: model {}: {why}", spec.name)),
        FlagProbe::Unchecked => {
            tracing::warn!(model = %spec.name, engine_bin, "the engine's flags could not be read; starting without the flag check");
            if let Some(m) = model {
                let place = format!("--config {}", probe.config_path.display());
                probe::check_engine_flags(&m.file_words, None, &place)
                    .map_err(|why| format!("--config: model {}: {why}", spec.name))?;
                probe::check_engine_flags(&m.cli_words, None, "command line")
                    .map_err(|why| format!("--config: model {}: {why}", spec.name))?;
            }
            Ok((None, Some(false)))
        }
    }
}

/// What [`checked_books`] answers with: every booked model in the config's
/// order, the backends of the ones whose checks passed keyed by their replica,
/// and one `Option` per booked model - the reason its check failed, or `None`
/// when it passed - for [`registration_pass`] to report.
pub(crate) type CheckedBooks = (
    Vec<Booked>,
    BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>>,
    Vec<Option<String>>,
);

/// Step g in full: the settings-only books, then every model's own check - the
/// Python's `build_model` half of `register`'s loop (`serve/server.py:765-790 @
/// basalt 0db0a4faa`), split the way this build splits it. The books read
/// SETTINGS alone and refuse the config as a whole; the check builds one
/// model's backend and its failure is that model's ALONE - the registration
/// pass reports it on the slot and the others serve, where this build used to
/// refuse the whole start before the listener was bound. A refused model's
/// replica simply has no engine, and its slot never leaves `starting` for
/// `ready`, so no request is ever granted on it.
///
/// The backends of the models that passed go to the actor with the spawn; the
/// `failures` carry one `Option` per booked model, in the config's order, for
/// [`registration_pass`] to report.
///
/// `rust_differs`: the per-model checks run BEFORE the bind because
/// `Setup::spawn_with_registry` takes the backends at the spawn, where Python
/// binds first and checks in a thread (`serve/server.py:688, 729-819 @ basalt
/// 0db0a4faa`). The only observable difference is that the listener is not up
/// during those checks; no engine starts in them.
///
/// # Errors
///
/// The refusal line of a config the books refuse, which ends the start.
pub(crate) fn checked_books(
    setup: &mut Setup,
    cfg: &mut ServerConfig,
    loaded: &LoadedConfig,
    settings: &[ModelSettings],
    log_dir: &Path,
    hardware: &Arc<dyn Hardware>,
    config_path: &Path,
) -> Result<CheckedBooks, String> {
    checked_books_with_probe(
        setup,
        cfg,
        loaded,
        settings,
        log_dir,
        hardware,
        &mut ProbeCtx::production(config_path),
    )
}

/// Merge one replica's launched facts into the model's entry, as the
/// pre-consolidation per-model maps did: the replica is last-wins, but
/// `render_caps` is only taken when non-empty, `reads_video` and `vision`
/// only when `Some`, so a replica carrying none of a fact does not reset
/// what another replica of the model already set. `fit_max_tokens` is
/// left for the final-set pass after the booking loop.
fn merge_launched(entry: &mut ModelFacts, launched: ModelFacts, replica: ReplicaId) {
    entry.replica = Some(replica);
    if !launched.render_caps.is_empty() {
        entry.render_caps = launched.render_caps;
    }
    if let Some(reads_video) = launched.reads_video {
        entry.reads_video = Some(reads_video);
    }
    if let Some(vision) = launched.vision {
        entry.vision = Some(vision);
    }
}

#[allow(clippy::too_many_lines)] // EU8's probe hand-off to check_model
pub(crate) fn checked_books_with_probe(
    setup: &mut Setup,
    cfg: &mut ServerConfig,
    loaded: &LoadedConfig,
    settings: &[ModelSettings],
    log_dir: &Path,
    hardware: &Arc<dyn Hardware>,
    probe: &mut ProbeCtx,
) -> Result<CheckedBooks, String> {
    // EU8: `probe` caches one probe per distinct engine binary, shared by
    // every model in this start-up (replicas and models sharing a binary).
    let booked = book_settings(setup, cfg, loaded, settings)?;
    let multi = config_multi(settings);
    let mut backends: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> = BTreeMap::new();
    let mut failures: Vec<Option<String>> = Vec::with_capacity(booked.len());
    let mut folder_models: Vec<ModelLaunches> = Vec::new();
    // ENGINE-FACTS: each replica's live-facts watch, taken where its backend is
    // built - keyed per replica, so a pool's replicas keep their own. A model
    // whose checks fail has no backend and so no watch.
    let mut live = BTreeMap::new();
    // ENGINE-FACTS P2: the models whose `--fit-max-tokens` is on - a per-model
    // switch (`basalt @ 0db0a4faa serve/config.py:785-786`) the Python carries to
    // `Service.fit_max_tokens` at `serve/server.py:501`.
    let mut fit = std::collections::BTreeSet::new();
    // The consolidated per-model facts. ENGINE-FACTS P3a-2a: each Basalt
    // model's vision fact - "vision is not None" AFTER the lazy single-model
    // sidecar drop (`serve/server.py::drop_sidecar_vision`;
    // `serve/service_prompt.py::ServicePrompt._check_images`: `drop_sidecar_vision` drops a
    // sidecar's vision for a lazy SINGLE model, `dynamic` staying on, and
    // `_check_images` refuses images when `self.vision is None`). A model
    // whose checks failed has no backend and so gets at most a fit-only
    // entry; other engines
    // (OpenAiChild) get `vision: None`, and their static facts carry NO
    // vision record either (booked_facts answers `vision: None` for them),
    // so `EngineFacts::vision` stays `None` for a generic model: the route's
    // media check skips and the engine answers on its own, exactly as it did
    // before the static facts (ENGINE-FACTS P3's regression guard - the fill
    // must not turn "no record" into a known-off `Some(false)`). "Not wired"
    // (None) stands for every model Flowtilla wires no vision of its own.
    // MV1b slice 1: each Basalt model's "reads video" fact - the dialect's
    // `video_pad` non-empty (`serve/service_prompt.py::ServicePrompt._check_videos`) - rides in the
    // same entry, alongside the render caps and the replica it stands on.
    // Other engines (OpenAiChild) get no reads-video record, and their video
    // reading stays "not wired" (None), as the vision fact's.
    let mut models: BTreeMap<flowtilla_router::api::ModelId, ModelFacts> = BTreeMap::new();
    // Each replica's engine `VIDEO ` line watch
    // (`serve/service_prompt.py::ServicePrompt._video_state_check`), the per-replica fact
    // the route's media check reads.
    let mut video = BTreeMap::new();
    // ENGINE-FACTS P3: each checked model's static facts, so the `of_model`
    // closure below can overlay the replica's live chain over them at read
    // time (the replica from `models`).
    let mut statics: BTreeMap<flowtilla_router::api::ModelId, flowtilla_server::facts::Facts> = BTreeMap::new();
    for entry in &booked {
        if settings
            .get(entry.index)
            .is_some_and(|model| model.has("--fit-max-tokens"))
        {
            fit.insert(entry.model);
        }
        // EU5 step A fix (H1): record the model's identity BEFORE the check,
        // so a refused model still carries its backend kind and its
        // configured engine_bin to /metrics. The `Ok` arm below overwrites
        // this provisional record with the full facts (template source,
        // vision, `flags_checked`); an `Err` keeps it, and the failed
        // registry slot (reported from `failures`) then gives
        // `rollback_signals` a `boot_failed` entry for it. Without this, a
        // refused Basalt model had no facts at all and no engine word for
        // the live writer to mark it Basalt.
        statics.insert(
            entry.model,
            booked_facts(
                &loaded.models[entry.index],
                settings.get(entry.index),
                "",
                cfg.sampling_defaults.get(&entry.model),
                None,
                fit.contains(&entry.model),
                None,
            ),
        );
        match check_model(
            &loaded.models[entry.index],
            settings.get(entry.index),
            log_dir,
            entry.replica,
            multi,
            hardware,
            probe,
        ) {
            Ok(Launched {
                backend,
                facts: mut model_facts,
                template_source,
                video: model_video,
                text: model_text,
                flags_checked,
                known: _known,
                launches,
            }) => {
                let mut candidates = folder_models.clone();
                candidates.push(launches.clone());
                if let Some(why) = check_conversation_folders(&candidates).err() {
                    failures.push(Some(why));
                    continue;
                }
                folder_models.push(launches);
                // B2: the model's text port, keyed by the booked model - the four
                // text routes (`/tokenize`, `/detokenize`, `/apply-template`,
                // `/v1/messages/count_tokens`) read it from `cfg.model_text`, and a
                // model whose checks failed has no backend and so no port either.
                model_text.map(|port| cfg.model_text.insert(entry.model, port));
                if let Some(watch) = backend.live_facts() {
                    live.insert(entry.replica, watch);
                }
                if let Some(model_video) = model_video {
                    video.insert(entry.replica, model_video);
                }
                // ENGINE-FACTS P3a-2a: the Basalt model's vision fact, the
                // value [`basalt_launch_vision`] answers AFTER the lazy drop
                // (`basalt @ 0db0a4faa serve/server.py 369-375, 438-453,
                // 441-442; serve/service.py 1507-1508`); an OpenAiChild model
                // gets `vision: None`, its vision staying "not wired" (None).
                // The PURE helper, not [`basalt_vision`]: `check_model` above
                // already built this model's backend, and `basalt_vision`
                // inside `basalt_backend` is the ONE place that warns -
                // Python prints the drop's line once per model
                // (`serve/server.py:374`, called at 441-442) - so asking the
                // warning path again here would print it twice.
                let vision = if loaded.models[entry.index].backend == BackendKind::Basalt {
                    Some(
                        basalt_launch_vision(&loaded.models[entry.index], settings.get(entry.index), multi).0
                            != Vision::Off,
                    )
                } else {
                    None
                };
                // The launched facts carry the render caps and the
                // reads-video record (empty/`None` where the engine has
                // none); the readers filter empty caps, as the old guard
                // that only inserted non-empty caps did. Fill the rest
                // from this booking.
                model_facts.vision = vision;
                merge_launched(models.entry(entry.model).or_default(), model_facts, entry.replica);
                // ENGINE-FACTS P3: the model's static facts, its vision the
                // launch vision above - `None` where the model is not Basalt
                // (the generic adapter: its facts carry no vision record, so
                // `EngineFacts::vision` stays `None` and the media check
                // skips, as before the static facts), its sampling defaults
                // the booking's own ordered map.
                statics.insert(
                    entry.model,
                    booked_facts(
                        &loaded.models[entry.index],
                        settings.get(entry.index),
                        &template_source,
                        cfg.sampling_defaults.get(&entry.model),
                        vision,
                        fit.contains(&entry.model),
                        flags_checked,
                    ),
                );
                backends.insert(entry.replica, backend);
                failures.push(None);
            }
            Err(why) => failures.push(Some(why)),
        }
    }
    // The table is filled here, before the spawn and before `cfg` is shared.
    // ENGINE-FACTS P3: the static facts, and over them the replica's live chain
    // at read time - the shown context's `max_context or known_ctx` (the
    // configured figure the last), and `total_slots`/`batch` off the replica's
    // live watch (basalt @ 0db0a4faa serve/service.py 120-121, 1237, 1080,
    // 1086). A model whose backend publishes no facts (the generic adapter)
    // keeps its static figures.
    // Fit is answered from the FINAL `fit` set, not the set as it stood
    // while the loop was still booking replicas of the model: set
    // `fit_max_tokens` on every entry already in `models`, then seed a
    // fit-only entry (every other field default, exactly as an absent
    // entry answers) for each fit model that has none - a model whose
    // checks failed keeps its `--fit-max-tokens` answer, as `from_table`
    // used to carry the fit set independently of check success, and
    // `with_models` replaces `models` whole.
    for (model, model_facts) in &mut models {
        model_facts.fit_max_tokens = fit.contains(model);
    }
    for model in &fit {
        models.entry(*model).or_insert_with(|| ModelFacts {
            fit_max_tokens: true,
            ..ModelFacts::default()
        });
    }
    let live_reads = live.clone();
    // MV1b slice 7: the per-model facts carry each model's replica, so the
    // status routes - which hold no request's grant - can read the model's
    // engine `VIDEO ` line for `video_on` (Python's `svc.video_on()`,
    // `serve/service_prompt.py::ServicePrompt.video_on`). Cloned before the `with_static`
    // closure takes the map.
    let models_for_static = models.clone();
    cfg.engine_facts = flowtilla_server::facts::EngineFacts::from_table(live, std::collections::BTreeSet::new())
        .with_models(models)
        .with_video(video)
        .with_static(move |model| {
            let mut facts = statics.get(&model)?.clone();
            if let Some(live) = models_for_static
                .get(&model)
                .and_then(|model_facts| model_facts.replica)
                .and_then(|replica| live_reads.get(&replica))
                .map(|watch| *watch.borrow())
            {
                facts.n_ctx = if live.max_context != 0 {
                    live.max_context
                } else if live.known_ctx != 0 {
                    live.known_ctx
                } else {
                    facts.n_ctx
                };
                facts.batch = live.batch;
                facts.total_slots = live.batch.max(1);
            }
            Some(facts)
        });
    Ok((booked, backends, failures))
}

/// The thinking-loop guard's default: `--thinking-loop-tokens` defaults to
/// 256 (`basalt @ 0db0a4faa, serve/config.py:864`).
const DEFAULT_THINKING_LOOP_TOKENS: i64 = 256;

/// The final argv of every replica, rendered by the same [`argv::launch`] path
/// the engine uses (`serve/server.py::replica_configs`). Placement variants
/// carry their own cards and words; a pool's base launch gets one argv per
/// card, including its per-card conversation-folder suffix.
fn conversation_launches(
    spec: &ModelSpec,
    model: Option<&ModelSettings>,
    engine_bin: &str,
    known: Option<&std::collections::BTreeSet<String>>,
    opts: &BasaltOptions,
    multi: bool,
) -> ModelLaunches {
    let mut replicas = Vec::new();
    if let Some(model) = model.filter(|model| !model.placements.is_empty() && !model.variants.is_empty()) {
        for (placement, variant) in model.placements.iter().zip(&model.variants) {
            let launch_spec = crate::placement_launch(spec, placement, variant, multi);
            replicas.extend(
                argv::launch(&launch_spec, engine_bin, known, opts)
                    .into_iter()
                    .map(|launch| launch.argv),
            );
        }
    } else {
        let mut launch_spec = LaunchSpec::from_model_spec(spec);
        if launch_spec.gpu_mode.as_deref() == Some("pool") {
            let cards = model
                .and_then(|model| flag_value(&model.argv, "--gpu"))
                .map(|cards| {
                    cards
                        .split(',')
                        .filter_map(|card| card.parse::<u32>().ok())
                        .collect::<Vec<u32>>()
                })
                .unwrap_or_default();
            launch_spec = launch_spec.with_cards(if cards.is_empty() { vec![0] } else { cards });
        }
        replicas.extend(
            argv::launch(&launch_spec, engine_bin, known, opts)
                .into_iter()
                .map(|launch| launch.argv),
        );
    }
    ModelLaunches {
        alias: spec.name.clone(),
        replicas,
    }
}

/// One Basalt model's backend (task `LC5b` step 2, `PK2`): the pieces `build_model`
/// assembles for it (`basalt @ 0db0a4faa, serve/server.py:419-500`) - the
/// engine binary the command line names, the pack's tokenizer, dialect and
/// cache dir (`PK2`: [`PackInfo`] carries them, replacing `LC5b`'s interim
/// `--tokenizer` option and Flowtilla-only cache dir), the launch options,
/// and the [`ServedBasalt`] that attaches every started process to the
/// model's replica through the kit's sinks. `multi` is the Python's own
/// (`serve/server.py:607`, `:773`), both shares computed in [`config_multi`]
/// (more than one model, or more than one EXPANDED placement of one), read off
/// the whole config by `run`: it decides whether lazy loading drops this
/// model's sidecar vision ([`basalt_vision`], task `LC5c`).
///
/// # Errors
///
/// The refusal line: a missing `--engine-bin`, a pack that cannot be opened
/// or read, a dialect the pack's architecture does not have, a kit the
/// pack's tokenizer cannot build, or a cache dir that cannot be made.
#[allow(clippy::too_many_lines)] // EU8's probe step before the pack opens
pub(crate) fn basalt_backend(
    spec: &ModelSpec,
    model: Option<&ModelSettings>,
    log_dir: &Path,
    replica: u64,
    multi: bool,
    hardware: &Arc<dyn Hardware>,
    probe: &mut ProbeCtx,
) -> Result<Launched, String> {
    // 1. The engine binary (EU3): the model's OWN merged words - its entry's
    // `engine-bin`, then the `engine` section's, the command line's
    // `--engine-bin` falling back for the models that set none (the merge's
    // one exception to "the command line wins", `flowtilla-config/src/cli.rs`
    // `merge_once`). The config file still refuses `server.engine-bin`
    // (`serve/config.py:737` hides `--engine-bin` for the same reason).
    let Some(engine_bin) = model.and_then(|m| m.get("--engine-bin")) else {
        return Err(format!(
            "--config: model {}: a Basalt model needs an engine binary: \"engine-bin\" in \
             its config entry or the \"engine\" section, or --engine-bin BIN on the command \
             line (the config file refuses server.engine-bin)",
            spec.name
        ));
    };
    // EU8: probe the binary once per distinct path (cached in `probe`),
    // before the pack is opened; a listed set checks the file then
    // command-line engine words and is handed to the backend so `--grammar`
    // follows it.
    let (known, flags_checked) = probe_model_flags(probe, engine_bin, spec, model)?;
    // 2. The pack, opened ONCE per model (PK2): the tokenizer, the dialect
    // and the cache dir all come off it - `build_model` reads the pack's
    // sections (`basalt @ 0db0a4faa, serve/server.py:419-434`) and
    // `model_config` names the cache dir (`serve/engine/modelfile.py:95-118`).
    // A pack error refuses that model, naming the model and the error.
    let pack =
        Pack::open(Path::new(&spec.entry.path)).map_err(|err| format!("--config: model {}: {err}", spec.name))?;
    let info = pack_info(&pack, flag_value(&spec.entry.argv, "--alias"))
        .map_err(|err| format!("--config: model {}: {err}", spec.name))?;
    // 3. The cache dir: Python's rule (`serve/engine/modelfile.py:26-32`):
    // `$HOME/.cache/basalt` joined with the pack's `cache_dir_name`, created
    // and NEVER removed. `XDG_CACHE_HOME` is NOT read.
    let cache_dir = basalt_cache_dir(&|key| std::env::var(key).ok(), &info)
        .map_err(|err| format!("--config: model {}: {err}", spec.name))?;
    let selection = select_and_build(
        &info,
        kit_settings(model, known.as_ref()),
        basalt_vision_word(spec, model),
    )
    .map_err(|err| format!("--config: model {}: {err}", spec.name))?;
    let dialect_name = selection.dialect_name;
    let sinks = selection.sinks;
    let kit_tok = selection.tok;
    let render = selection.render;
    let reads_video = Some(selection.reads_video);
    // 6. The launch options. `grammar`, `more_samplers` and `gbnf_grammar`
    // are the server's switches off the merged words (`server.py:457`,
    // `:463`, `:469-471`; Python: `a.grammar` is on by default
    // (`GRAMMAR_DEFAULT`, `serve/config.py:33`), and the merged words carry
    // `--grammar`/`--no-grammar` as one `BooleanOptionalAction` pair whose
    // last word wins - [`grammar_on`] reads that pair), `a.more_samplers ==
    // "on"` and `a.gbnf_grammar == "on"` are off unless said so). `debug` is
    // the server's `--debug` switch (`server.py:403`, `:411`), which the
    // merged words carry as the one word. `vision` is the model's `--vision`
    // mode after lazy loading's drop - [`basalt_vision`] decides it. `known`
    // is the EU8 probe's `--list-flags` set (or `None` when unchecked).
    // `cache_dir` is the pack's
    // own (step 3), the folder the engine's conversation cache lands in
    // (`argv.rs:55-64, 313`).
    tracing::info!(
        "model {}: dialect {}, cache dir {}",
        spec.name,
        dialect_name,
        cache_dir.display()
    );
    let opts = BasaltOptions {
        grammar: grammar_on(model),
        more_samplers: model.is_some_and(|m| m.get("--more-samplers") == Some("on")),
        gbnf_grammar: model.is_some_and(|m| m.get("--gbnf-grammar") == Some("on")),
        debug: model.is_some_and(|m| m.has("--debug")),
        vision: basalt_vision(spec, model, multi),
        cache_dir,
    };
    let launches = conversation_launches(spec, model, engine_bin, known.as_ref(), &opts, multi);
    // 7. The backend and its served wrapper: the log name is the model's, the
    // inbox is the one `BasaltBackend::new` answered beside the backend, and
    // the sink maker is the kit for every request of this model.
    let (backend, inbox) = BasaltBackend::new(engine_bin, log_dir.to_path_buf(), spec.name.clone(), known, opts);
    // MV1b slice 1: the engine's `VIDEO ` line watch, taken before the backend
    // moves into its served wrapper (Python's `vision.video_state()` hold,
    // `serve/service.py` 1443, 1467); the start-up wiring hands it to the
    // facts table, whose media check answers the encoder's state per request.
    let video = backend.video_watch();
    // The sleep wiring (CC1 sleep slice A): the real CUDA checkpoint driver -
    // `available()` false off Linux or without `libcuda.so.1`, so installing it
    // unconditionally is safe - and the parked-footprint reader (Python measures
    // `vram.process_by_gpu(pid)` at sleep, `serve/engine/process.py:798`). The
    // engine's sleep family is as capable as the driver: `life.rs`'s
    // `capabilities()` answers `can_sleep`/`can_park` off `suspend.available()`,
    // and the admin `/sleep` `/wake` path reaches the driver here.
    let backend = backend
        .with_driver(Arc::new(CudaDriver::new()))
        .with_parked_reader(parked_footprint_reader(hardware));
    // P317's seed: the model's own `--max-context`, read off the merged words
    // before any start (a start zeroes it at the claim, P351).
    let backend = backend.with_configured_context(configured_context(model));
    // EU2 step A: the model's `allow-unverified-engine` switch, the one word
    // the merged words carry when the entry or the "engine" section set it:
    // the version gate at the engine's READY goes on with a newer engine only
    // when it is on.
    let backend = backend.with_allow_unverified_engine(model.is_some_and(|m| m.has("--allow-unverified-engine")));
    let backend = backend.with_wire_tap(model.and_then(|m| m.get("--wire-tap")).map(PathBuf::from));
    let served = ServedBasalt::new(backend, inbox, replica, sinks);
    // lane E's caps: the served model's RenderModel caps - /props'
    // chat_template_caps, and the overlay of the booked model's static
    // facts' `dialect_caps` (ENGINE-FACTS P3 fills the rest of the facts).
    let caps = render
        .as_ref()
        .map_or_else(serde_json::Map::new, |render| render.caps.clone());
    // The `/props` `chat_template` the model's render answers (ENGINE-FACTS P3:
    // Python's `svc.template.source`, `serve/handler.py` 968).
    let template_source = render
        .as_ref()
        .map(|render| render.renderer.source().to_string())
        .unwrap_or_default();
    let served = match render.clone() {
        Some(render) => served.with_render(render),
        None => served,
    };
    // B2: the model's text port from the SAME leaked tokenizer (`kit_tok`, the
    // kit's one leak) and the SAME render the served backend above carries -
    // `/tokenize`, `/detokenize`, `/apply-template` and
    // `/v1/messages/count_tokens` read it through `cfg.model_text`.
    let text = Arc::new(BasaltText::new(kit_tok, render)) as Arc<dyn ModelText>;
    let known = served.known_flags().cloned();
    Ok(Launched {
        backend: Arc::new(served) as Arc<dyn ReplicaBackend>,
        facts: ModelFacts {
            render_caps: caps,
            reads_video,
            ..ModelFacts::default()
        },
        template_source,
        video: Some(video),
        text: Some(text),
        flags_checked,
        known,
        launches,
    })
}

/// The engine release's BUILD.json version seed (ENGINE-FACTS P3), read the way
/// `ProcessEngine.__init__` reads it (basalt @ 0db0a4faa
/// `serve/engine/process.py` 330-333: the `BUILD.json` beside the engine binary,
/// its `version` word, `None` where the release has none or cannot be read).
///
/// This is a START-UP fallback only, and a `/props` `build_info` built on it can
/// differ from Python's: at READY the engine's own INFO `engine=` word OVERWRITES
/// `info.version` (`serve/engine/process.py` 437-439 - Flowtilla's backend applies
/// the same overwrite to its INFO words, `basalt/metrics_agg.rs`'
/// `InfoWords::engine_override`), and the static table cannot see that overwrite
/// at query time: the INFO words live behind the backend's async
/// `engine_info`/`engine_view`, and a synchronous seam for them is a
/// frozen-interface change (the review's MEDIUM (2c): stopped and reported
/// rather than half-wired). A model whose release carries no BUILD.json answers
/// no version, and `/props` omits `build_info` entirely - truly no source.
/// FOLLOWUP (LOW): source the INFO `engine=` overwrite for `/props`'s
/// `build_info` once the engine's INFO words have a start-up-reachable seam.
fn build_version(engine_bin: &str) -> Option<String> {
    let path = Path::new(engine_bin).parent()?.join("BUILD.json");
    let value: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
    value.get("version")?.as_str().map(str::to_string)
}

/// One checked model's static engine facts (ENGINE-FACTS P3): the figures the
/// start-up wiring knows before any engine starts, every one with the source
/// Python reads it from - `None`/empty where Python's answer has no start-up
/// source either, never an invented figure:
/// - `engine`: `"basalt"` for a Basalt model, empty for the generic adapter
///   (Python is Basalt-only; the task's own words: the generic adapter has no
///   Basalt facts);
/// - `version`: the BUILD.json start-up seed ([`build_version`], Basalt only) -
///   Python overwrites it with the INFO `engine=` word at READY, which has no
///   start-up source here (a filed LOW followup in [`build_version`]'s docs);
/// - `engine_bin`: the model's OWN merged `--engine-bin` word - the very value
///   [`basalt_backend`] launches the engine with (EU3 step A's per-model
///   option), Basalt only; `None` for the generic adapter, whose engine is an
///   OpenAI-compatible child with no binary of its own to report;
/// - `n_ctx`: the configured `--max-context` ([`configured_context`], the
///   process.py 317-318 seed); the shown-context chain's live figures
///   (`max_context or known_ctx`, `serve/service.py` 120-121 and 1237) overlay
///   it at read time, in [`checked_books`]' `of_model` closure;
/// - `total_slots`/`batch`: the replica's live [`flowtilla_engine::backend::LiveFacts`] at read time
///   (`serve/service.py` 1080, 1086), 0 here - a replica whose backend publishes
///   no facts (the generic adapter) keeps the 0;
/// - `chat_template`: [`flowtilla_engine::family::Renderer::source`]'s answer - the named encoder's
///   source, a Jinja render's own template text (Python's `Template.source`), or
///   empty where the render is none;
/// - `sampling_defaults`: the already-ordered merged map the booking wrote
///   (`ServerConfig::sampling_defaults`, lane E prep 1's one source - never
///   re-parsed here in a different order);
/// - `model_path`: the engine's `--model` argument byte for byte - Basalt: the
///   ONE helper the launch renders it with,
///   [`flowtilla_engine::basalt::argv::absolute_model_path`] (`std::path::absolute`
///   of `spec.entry.path`, the Python's `os.path.abspath`, `modelfile.py:101`;
///   `argv.rs`' `model_args` builds `["--model", model_path]` from
///   `LaunchSpec::model_path`, which is `spec.entry.path`), so a relative or
///   dotted config path answers the same absolute string the engine's argv
///   carries; the generic adapter renders `{model_path}` into the profile's argv
///   RAW from the same field, and the fact records it raw;
/// - `vision`: `Some` the launch vision after the lazy drop for a Basalt model -
///   the same value the vision map carries (`serve/service.py` 1507-1508 `self.vision
///   is None`); `None` for the generic adapter, which has no vision wiring of its own
///   to report: the fact holds no record, [`flowtilla_server::facts::EngineFacts::vision`]
///   stays `None`, the media check skips and the engine answers on its own, as it
///   always has (ENGINE-FACTS P3's regression guard - the fill must not turn "no
///   record" into a known-off `Some(false)`);
/// - `video`: `Some(false)` where the launch vision is off - Python's `video_on`
///   is `false` whenever the vision is none (`serve/service.py` 1441-1442), a
///   start-up fact; `None` (no record, never an invented `false`) where the
///   vision is on and the encoder's `VIDEO` line and the `FFmpeg` check have no
///   start-up source (a filed LOW followup), and for the generic adapter, which
///   has no video record at all;
/// - `autoload`: `true` for Basalt - Python's `hasattr(engine, "restart")`
///   (`serve/handler.py` 969), and `ProcessEngine.restart`
///   (`serve/engine/process.py` 717) is the engine Flowtilla restarts on demand;
///   `false` for the generic adapter, which has no Python counterpart;
/// - `elastic_kv_ceiling`: `None` - Python reads the INFO word live
///   (`serve/service.py` 1324); the engine has not sent it at start-up;
/// - `fit_max_tokens`: the fit set's own answer (`serve/server.py` 501).
pub(crate) fn booked_facts(
    spec: &ModelSpec,
    model: Option<&ModelSettings>,
    template_source: &str,
    sampling: Option<&serde_json::Map<String, serde_json::Value>>,
    vision: Option<bool>,
    fit: bool,
    flags_checked: Option<bool>,
) -> flowtilla_server::facts::Facts {
    use flowtilla_server::facts::Facts;
    let basalt = spec.backend == BackendKind::Basalt;
    let version = if basalt {
        model.and_then(|m| m.get("--engine-bin")).and_then(build_version)
    } else {
        None
    };
    // EU3 step B: the engine binary this model was launched with - the same
    // per-model merged word [`basalt_backend`] reads to render the launch;
    // `None` for the generic adapter, whose engine is an OpenAI-compatible
    // child with no binary of its own.
    let engine_bin = if basalt {
        model.and_then(|m| m.get("--engine-bin"))
    } else {
        None
    };
    Facts {
        engine: if basalt { "basalt".to_string() } else { String::new() },
        version,
        engine_bin: engine_bin.map(str::to_string),
        flags_checked: if basalt { flags_checked } else { None },
        n_ctx: configured_context(model),
        total_slots: 0,
        chat_template: template_source.to_string(),
        sampling_defaults: sampling.cloned().unwrap_or_default(),
        model_path: Some(if basalt {
            flowtilla_engine::basalt::argv::absolute_model_path(&spec.entry.path)
        } else {
            spec.entry.path.clone()
        }),
        vision,
        video: if vision == Some(false) { Some(false) } else { None },
        autoload: basalt,
        dialect_caps: serde_json::Map::new(),
        batch: 0,
        elastic_kv_ceiling: None,
        fit_max_tokens: fit,
    }
}

/// The context the model's engine is configured with, 0 when it names none:
/// the LAST `--max-context` word of the merged argv, the rule
/// `flag_value` states (basalt @ 0db0a4faa serve/engine/flags.py:10-13, read at
/// `serve/engine/process.py:317` for `self.max_context`). A word that is not a
/// number reads 0 where Python's `int(... or 0)` would raise at construction
/// (`rust_differs`, LOW: the engine refuses such a flag at launch), and a model
/// with no settings at all reads 0 too.
pub(crate) fn configured_context(model: Option<&ModelSettings>) -> u64 {
    model
        .and_then(|m| m.get("--max-context"))
        .and_then(|word| word.parse::<u64>().ok())
        .unwrap_or(0)
}

/// The PURE half of [`basalt_vision`]: the vision a Basalt model launches -
/// the model's `--vision` mode (`build_model` 444-449) after lazy loading's
/// drop ([`lazy_vision`], `serve/server.py:441-442`) - and whether the drop
/// took place. A placed model reads its FRONT placement's merged words (the
/// entry's `--vision` standing where that placement writes none): Python
/// launches one Service per placement and the model's own figures follow the
/// front one (`s = replicas[0]`, `serve/server.py:775 @ basalt 0db0a4faa`), so
/// the drop's warning and the vision fact cannot disagree with what the
/// placements launch. NO side effect at all (no logging, no I/O);
/// [`basalt_vision`] is the ONE place that warns, so a model asked about by
/// both [`basalt_backend`] and the engine-facts fill in [`checked_books`]
/// still prints Python's ONE warning line per model (`serve/server.py:374`,
/// called once per model at 441-442).
pub(crate) fn basalt_launch_vision(spec: &ModelSpec, model: Option<&ModelSettings>, multi: bool) -> (Vision, bool) {
    if let Some(model) = model.filter(|model| !model.placements.is_empty()) {
        let front = model.variants.first();
        let mode = front.and_then(|one| one.get("--vision"));
        let lazy = front.is_some_and(ModelSettings::lazy);
        return lazy_vision(launch_vision(mode), lazy, multi);
    }
    lazy_vision(
        vision_of(model, spec.launch.vision.as_deref()),
        model.is_some_and(ModelSettings::lazy),
        multi,
    )
}

/// The vision a Basalt model launches: the model's `--vision` mode
/// (`build_model` 444-449) after lazy loading's drop ([`lazy_vision`],
/// `serve/server.py:441-442`). The drop is the ONE warning line the Python
/// prints (`serve/server.py:374`, its words verbatim), naming the model the
/// way [`basalt_backend`]'s refusals do; the warning is the only side effect.
/// `--lazy` is read off THIS model's merged words, the way the Python reads
/// `a.lazy` off the merged settings: it is a server option, not one of a model
/// entry's (`MODEL_OPTIONS`, `flowtilla-config/src/schema.rs`), and the merge
/// puts the file's server words and the command line's into every model's
/// words (`flowtilla-config/src/cli.rs` `model_settings`/`merge_once`), so
/// every model's `lazy()` answers the same.
pub(crate) fn basalt_vision(spec: &ModelSpec, model: Option<&ModelSettings>, multi: bool) -> Vision {
    let (vision, sidecar_dropped) = basalt_launch_vision(spec, model, multi);
    if sidecar_dropped {
        tracing::warn!(
            "model {}: lazy loading drops a sidecar image encoder, vision off; --vision dynamic stays on",
            spec.name
        );
    }
    vision
}

/// Whether the server's grammar switch is on for a model's merged words: the
/// last `--grammar` against the last `--no-grammar`, whichever stands later
/// winning, and on when neither word is there. `argparse`'s
/// `BooleanOptionalAction` keeps the last of the pair (`basalt @ 0db0a4faa,
/// serve/config.py:33` `GRAMMAR_DEFAULT`: grammar on by default), and the
/// merged words are the config file's first and the command line's last
/// (`flowtilla_config::cli::ModelSettings::argv`), so a config `"grammar":
/// false` with `--grammar` on the command line ends with grammar ON.
pub(crate) fn grammar_on(model: Option<&ModelSettings>) -> bool {
    let Some(model) = model else {
        return true;
    };
    let yes = model.argv.iter().rposition(|w| w == "--grammar");
    let no = model.argv.iter().rposition(|w| w == "--no-grammar");
    match (yes, no) {
        (Some(yes), Some(no)) => yes > no,
        (Some(_) | None, None) => true,
        (None, Some(_)) => false,
    }
}

/// The service settings the kit copies into every request's shaping
/// (`basalt @ 0db0a4faa, serve/service.py:274-277`), off the model's merged
/// words: the thinking-loop guard (`--thinking-loop-tokens`, default 256,
/// `serve/config.py:864`), the default reasoning budget
/// (`--reasoning-budget-tokens`, `serve/config.py:851`) and the answer room
/// (`--answer-room`, `serve/config.py:867`).
/// `known` is the engine's `--list-flags` set (EU8's probe), which decides `grammar_engine`.
fn kit_settings(model: Option<&ModelSettings>, known: Option<&BTreeSet<String>>) -> KitSettings {
    // The merge has already checked both budgets and the answer room as whole
    // numbers >= 0 (`flowtilla_config::sampling::check_launch_values`), so a
    // value past `i64` clamps to the largest `i64` - a real reserve either
    // way - and the kit reads a 0 budget as none (`serve/service.py:274`).
    let thinking_loop_tokens = model
        .and_then(|m| m.get("--thinking-loop-tokens"))
        .and_then(|value| value.parse::<i64>().ok())
        .unwrap_or(DEFAULT_THINKING_LOOP_TOKENS);
    KitSettings {
        thinking_loop_tokens,
        reasoning_budget_tokens: model
            .and_then(ModelSettings::reasoning_budget_tokens)
            .map(|n| i64::try_from(n).unwrap_or(i64::MAX)),
        answer_room: kit_answer_room(model.map_or(AnswerRoom::Auto, ModelSettings::answer_room)),
        // `serve/server.py::build_model`: the engine takes a grammar when its
        // `--list-flags` set names `--grammar`; an unprobed engine does not.
        grammar_engine: known.is_some_and(|flags| flags.contains("--grammar")),
    }
}

/// The answer room the kit shapes with, from the model's `--answer-room`
/// setting (`basalt @ 0db0a4faa, serve/service.py:275`): `auto` leaves the
/// reserve to the cap, a whole number fixes it (0: none); a number past
/// `i64` clamps to the largest `i64` (the merge checked it as a whole
/// number >= 0).
fn kit_answer_room(room: AnswerRoom) -> ShapedAnswerRoom {
    match room {
        AnswerRoom::Auto => ShapedAnswerRoom::Auto,
        AnswerRoom::Tokens(n) => ShapedAnswerRoom::Fixed(i64::try_from(n).unwrap_or(i64::MAX)),
    }
}

/// The engine's vision kind from the model's `--vision` mode
/// (`basalt @ 0db0a4faa, serve/server.py:444-449` `build_model`: `dynamic`
/// encodes in the engine, any other named mode is a sidecar, and no vision
/// at all is none); the modes the config writes are `off`, `dynamic`, `cpu`
/// or a card number (`serve/engine/vision.py:819`, the config's placements).
/// The model's vision mode off its MERGED words, the way the Python reads it:
/// `mode = a.vision` (`basalt @ 0db0a4faa, serve/server.py:274`), `a` being the
/// merged settings - the config entry's `"vision"` (rendered as `--vision MODE`
/// into the entry's words, `flowtilla-config/src/schema.rs`) first and the
/// command line's `--vision` last, the last one winning (`ModelSettings::get`).
/// Only without merged settings does the entry's own value stand; neither
/// gives `off`.
pub(crate) fn vision_of(model: Option<&ModelSettings>, entry: Option<&str>) -> Vision {
    match model {
        Some(settings) => launch_vision(settings.get("--vision")),
        None => launch_vision(entry),
    }
}

pub(crate) fn launch_vision(vision: Option<&str>) -> Vision {
    match vision {
        None | Some("off") => Vision::Off,
        Some(text) => vision_of_mode(text),
    }
}

/// The raw `--vision` WORD a Basalt model launches with: the same source
/// [`basalt_launch_vision`] reads, BEFORE lazy loading's drop
/// (`serve/server.py:441-442`). A placed model reads its FRONT placement's
/// merged words; otherwise [`vision_word_of`] answers - the merged words' last
/// `--vision`, the entry's own where no merged settings stand. `None` when no
/// word carries the flag, and `"off"` is the word Python's `vision` is False
/// for (`serve/server.py:295-297`).
fn basalt_vision_word<'a>(spec: &'a ModelSpec, model: Option<&'a ModelSettings>) -> Option<&'a str> {
    if let Some(model) = model.filter(|model| !model.placements.is_empty()) {
        return model.variants.first().and_then(|one| one.get("--vision"));
    }
    vision_word_of(spec, model)
}

/// The vision a model launches and whether its sidecar was dropped for it
/// (task `LC5c`; `basalt @ 0db0a4faa, serve/server.py:369-375`
/// `drop_sidecar_vision`: "Only a sidecar encoder holds VRAM before the first
/// request; `dynamic` encodes inside the engine, which the request loads first
/// anyway", called from `:441-442` `if a.lazy and not multi:
/// drop_sidecar_vision(cfg)`). A [`Vision::Sidecar`] under lazy loading of a
/// SINGLE model becomes [`Vision::Off`] and the drop is reported; everything
/// else stands unchanged, `--vision dynamic` ([`Vision::InEngine`]) included.
/// `multi` is the Python's own - more than one configured model (`:607`
/// `multi = len(settings) > 1`) or more than one placement of this model
/// (`:773` `multi or len(configs) > 1`) - where a sidecar stays because another
/// model or placement may hold the card the encoder wants.
pub(crate) fn lazy_vision(vision: Vision, lazy: bool, multi: bool) -> (Vision, bool) {
    if vision == Vision::Sidecar && lazy && !multi {
        return (Vision::Off, true);
    }
    (vision, false)
}

/// The platform cache dir, read through `var` the way
/// [`flowtilla_server::startup::ledger_path`] reads the environment: `HOME`
/// joined with `.cache/basalt`, `None` when `HOME` is unset, blank or
/// relative. `XDG_CACHE_HOME` is NOT read (PK2): Python's `cache_root()` is
/// `Path.home() / ".cache" / "basalt"` (`basalt @ 0db0a4faa,
/// serve/engine/modelfile.py:26-27`) - HOME, not XDG - and the conversation
/// cache carries over at cutover only when both servers name the same folder.
fn cache_root(var: &impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    let value = |name: &str| {
        var(name)
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
    };
    // A relative HOME gives no usable root: the cache dir would land under
    // whatever the working directory happens to be.
    value("HOME")
        .map(PathBuf::from)
        .filter(|home| home.is_absolute())
        .map(|home| home.join(".cache").join("basalt"))
}

/// One model's cache dir (PK2): Python's rule - `cache_root()` (`$HOME/.cache/basalt`)
/// joined with the pack's `cache_dir_name` (the first 16 hex of the meta
/// section's STORED sha256, `basalt @ 0db0a4faa,
/// serve/engine/modelfile.py:26-32` `cache_dir`), created with
/// `create_dir_all` and NEVER removed or cleaned, so a parallel Python
/// server keeps its own `$HOME/.cache/basalt` and the conversation cache carries
/// over at cutover. The folder name is [`pack_cache_dir`]'s; the loader
/// resolves an entry's "model" against the config file's dir
/// (`flowtilla-config/src/schema.rs`: `here.join(expanduser(&model))`), so
/// the pack path is the absolute one.
fn basalt_cache_dir(var: &impl Fn(&str) -> Option<String>, info: &PackInfo) -> Result<PathBuf, String> {
    let root = cache_root(var).ok_or_else(|| {
        "no usable cache home: HOME is unset, blank or relative \
         (the Basalt models keep their cache under an absolute one)"
            .to_owned()
    })?;
    let dir = pack_cache_dir(&root, info);
    std::fs::create_dir_all(&dir)
        .map_err(|err| format!("the Basalt cache dir {} cannot be created: {err}", dir.display()))?;
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::{basalt_cache_dir, cache_root, kit_settings, lazy_vision, merge_launched};
    use flowtilla_engine::basalt::argv::Vision;
    use flowtilla_engine::basalt::pack::PackInfo;
    use flowtilla_router::api::ReplicaId;
    use flowtilla_server::facts::ModelFacts;
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    /// A second replica of one model merges into the first's entry
    /// without resetting facts it lacks: empty caps keep the first
    /// replica's caps, `None` `reads_video`/`vision` keep the earlier
    /// `Some`, and the replica is the last one booked.
    #[test]
    fn a_second_replica_keeps_earlier_facts_it_lacks_and_is_the_last_replica() {
        let mut caps = serde_json::Map::new();
        caps.insert("deepseek".to_string(), serde_json::Value::Bool(true));
        let first = ModelFacts {
            vision: Some(true),
            render_caps: caps.clone(),
            reads_video: Some(true),
            ..ModelFacts::default()
        };
        let mut entry = ModelFacts::default();
        merge_launched(&mut entry, first, ReplicaId(1));
        // A replica carrying no caps, no dialect record and no vision
        // (the generic adapter's shape).
        merge_launched(&mut entry, ModelFacts::default(), ReplicaId(2));
        assert_eq!(entry.replica, Some(ReplicaId(2)), "the replica is the last one");
        assert_eq!(entry.render_caps, caps, "empty caps keep the first replica's caps");
        assert_eq!(
            entry.reads_video,
            Some(true),
            "a `None` reads_video keeps the earlier `Some`"
        );
        assert_eq!(entry.vision, Some(true), "a `None` vision keeps the earlier `Some`");
    }

    /// The helper's table, task `LC5c`: a sidecar under lazy loading of a
    /// SINGLE model is dropped (`basalt @ 0db0a4faa, serve/server.py:441-442`
    /// `if a.lazy and not multi: drop_sidecar_vision(cfg)`, whose words are at
    /// `:369-375`: "Only a sidecar encoder holds VRAM before the first
    /// request").
    #[test]
    fn a_lazy_single_model_drops_its_sidecar_vision() {
        assert_eq!(
            lazy_vision(Vision::Sidecar, true, false),
            (Vision::Off, true),
            "the sidecar is dropped and the drop reported"
        );
    }

    /// `multi` keeps the sidecar: more than one configured model
    /// (`serve/server.py:607` `multi = len(settings) > 1`) or more than one
    /// placement of this model (`:773` `multi or len(configs) > 1`), where
    /// another model or placement may hold the card the encoder wants.
    #[test]
    fn a_lazy_model_among_several_keeps_its_sidecar_vision() {
        assert_eq!(
            lazy_vision(Vision::Sidecar, true, true),
            (Vision::Sidecar, false),
            "multi keeps the sidecar"
        );
    }

    /// Eager loading keeps the sidecar: the first request is not the load, so
    /// the encoder holds its VRAM from the start either way.
    #[test]
    fn an_eager_model_keeps_its_sidecar_vision() {
        assert_eq!(
            lazy_vision(Vision::Sidecar, false, false),
            (Vision::Sidecar, false),
            "one eager model keeps its sidecar"
        );
        assert_eq!(
            lazy_vision(Vision::Sidecar, false, true),
            (Vision::Sidecar, false),
            "several eager models keep theirs"
        );
    }

    /// `--vision dynamic` stays on under lazy loading: the engine encodes
    /// inside itself, "which the request loads first anyway"
    /// (`serve/server.py:370-371`).
    #[test]
    fn lazy_keeps_dynamic_vision() {
        assert_eq!(
            lazy_vision(Vision::InEngine, true, false),
            (Vision::InEngine, false),
            "dynamic is not a sidecar"
        );
        assert_eq!(
            lazy_vision(Vision::InEngine, true, true),
            (Vision::InEngine, false),
            "and stays on among several models"
        );
    }

    /// No vision stays no vision, and never counts as a drop:
    /// `drop_sidecar_vision` returns before its line when the mode is off or
    /// dynamic (`serve/server.py:372-373`).
    #[test]
    fn lazy_leaves_vision_off_alone() {
        assert_eq!(
            lazy_vision(Vision::Off, true, false),
            (Vision::Off, false),
            "lazy, single"
        );
        assert_eq!(lazy_vision(Vision::Off, false, false), (Vision::Off, false), "eager");
        assert_eq!(lazy_vision(Vision::Off, true, true), (Vision::Off, false), "multi");
    }

    /// Python's rule (PK2): the cache root is `$HOME/.cache/basalt` and
    /// `XDG_CACHE_HOME` is NOT read (`basalt @ 0db0a4faa,
    /// serve/engine/modelfile.py:26-27` `cache_root()` = `Path.home() /
    /// ".cache" / "basalt"`): an absolute XDG no longer wins over HOME, and
    /// an unset XDG changes nothing.
    #[test]
    fn the_cache_root_is_home_cache_basalt_and_never_reads_xdg() {
        let env = |key: &str| -> Option<String> {
            match key {
                "XDG_CACHE_HOME" => Some("/var/cache/x".to_owned()),
                "HOME" => Some("/u".to_owned()),
                _ => None,
            }
        };
        assert_eq!(
            cache_root(&env),
            Some(PathBuf::from("/u/.cache/basalt")),
            "XDG is not read"
        );
        let env = |key: &str| -> Option<String> { (key == "HOME").then(|| "/u".to_owned()) };
        assert_eq!(
            cache_root(&env),
            Some(PathBuf::from("/u/.cache/basalt")),
            "XDG unset: the same root"
        );
    }

    /// A relative `HOME`, with `XDG_CACHE_HOME` unset or relative, gives no
    /// root: [`basalt_cache_dir`] refuses instead of creating a relative folder.
    #[test]
    fn a_relative_home_gives_no_cache_root() -> Result<(), String> {
        let env = |key: &str| -> Option<String> {
            match key {
                "XDG_CACHE_HOME" => Some("rel/cache".to_owned()),
                "HOME" => Some("rel/home".to_owned()),
                _ => None,
            }
        };
        assert_eq!(cache_root(&env), None, "XDG is not read; the HOME is relative");
        let err = match basalt_cache_dir(&env, &info("0123456789abcdef")) {
            Ok(dir) => return Err(format!("a relative HOME must give no cache dir, got {}", dir.display())),
            Err(err) => err,
        };
        assert!(err.contains("no usable cache home"), "the refusal says why: {err}");
        let env = |key: &str| -> Option<String> { (key == "HOME").then(|| "rel/home".to_owned()) };
        assert_eq!(cache_root(&env), None, "XDG unset, HOME relative");
        Ok(())
    }

    /// PK2 fix 1: the refusal of an unusable cache home names HOME only -
    /// `cache_root` reads HOME and never `XDG_CACHE_HOME` (`basalt
    /// @ 0db0a4faa, serve/engine/modelfile.py:26-27`), so the message must
    /// not name XDG as one of the reasons.
    #[test]
    fn the_cache_home_refusal_names_only_home() -> Result<(), String> {
        let env = |_key: &str| -> Option<String> { None };
        let err = match basalt_cache_dir(&env, &info("0123456789abcdef")) {
            Ok(dir) => {
                return Err(format!("an unset HOME must give no cache dir, got {}", dir.display()));
            }
            Err(err) => err,
        };
        assert!(err.contains("no usable cache home"), "the refusal says why: {err}");
        assert!(err.contains("HOME"), "the refusal names HOME: {err}");
        assert!(
            !err.contains("XDG_CACHE_HOME"),
            "XDG is never read, so the refusal must not name it: {err}"
        );
        Ok(())
    }

    /// A `PackInfo` the cache-dir tests carry: only `cache_dir_name` matters
    /// to them (the rest of the struct is what [`pack_info`] reads off a pack).
    fn info(cache_dir_name: &str) -> PackInfo {
        PackInfo {
            meta: serde_json::json!({}),
            arch: None,
            chat_protocol: None,
            model_name: "basalt".to_owned(),
            sampling: serde_json::Map::new(),
            tokenizer: BTreeMap::new(),
            cache_dir_name: cache_dir_name.to_owned(),
        }
    }

    /// The per-model cache dir (PK2): Python's rule - `$HOME/.cache/basalt`
    /// joined with the pack's `cache_dir_name` (the first 16 hex of the meta
    /// section's stored sha256, `basalt @ 0db0a4faa,
    /// serve/engine/modelfile.py:26-32`): the same pack keeps the same dir,
    /// another pack gets another, the dir is created, and it is a DIRECT
    /// child of the `basalt` root - the flowtilla-only nesting is gone, so a
    /// parallel Python server shares the folder and the conversation cache
    /// carries over at cutover.
    #[test]
    fn the_basalt_cache_dir_is_the_packs_name_under_home_cache_basalt() -> Result<(), String> {
        let home = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/lc5b2_cache_home");
        let lookup = |key: &str| -> Option<String> { (key == "HOME").then(|| home.display().to_string()) };
        let dir_a = basalt_cache_dir(&lookup, &info("0123456789abcdef"))?;
        let dir_a_again = basalt_cache_dir(&lookup, &info("0123456789abcdef"))?;
        let dir_b = basalt_cache_dir(&lookup, &info("fedcba9876543210"))?;
        assert_eq!(dir_a, dir_a_again, "the same pack keeps the same cache dir");
        assert_ne!(dir_a, dir_b, "another pack gets another cache dir");
        assert!(dir_a.is_dir(), "the dir is created: {}", dir_a.display());
        assert_eq!(
            dir_a,
            home.join(".cache").join("basalt").join("0123456789abcdef"),
            "the dir is <HOME>/.cache/basalt/<cache_dir_name>: {}",
            dir_a.display()
        );
        assert!(
            !dir_a.starts_with(home.join(".cache").join("basalt").join("flowtilla")),
            "the flowtilla-only nesting is gone: {}",
            dir_a.display()
        );
        Ok(())
    }

    /// The cache dir's name is the pack's `cache_dir_name` verbatim - an
    /// independent check of [`basalt_cache_dir`]: the constant below was
    /// computed OUTSIDE the code (a synthetic pack's meta sha256 prefix, the
    /// red run of `tests/pk2_pack_boot.rs` printed it), so the test pins the
    /// folder's spelling, never the implementation's own hashing.
    #[test]
    fn the_basalt_cache_dir_name_is_the_packs_cache_dir_name_verbatim() -> Result<(), String> {
        let home = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/lc5b2_cache_home");
        let lookup = |key: &str| -> Option<String> { (key == "HOME").then(|| home.display().to_string()) };
        let dir = basalt_cache_dir(&lookup, &info("668ed3cd6e1e88e2"))?;
        let name = dir
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .ok_or_else(|| format!("the dir has no name: {}", dir.display()))?;
        assert_eq!(
            name, "668ed3cd6e1e88e2",
            "the dir carries the pack's name verbatim: {name}"
        );
        Ok(())
    }

    /// `grammar_engine` follows the engine's `--list-flags` set
    /// (`serve/server.py::build_model`): on only when the set names `--grammar`.
    #[test]
    fn kit_settings_grammar_engine_follows_the_listed_flags() {
        let with: std::collections::BTreeSet<String> = ["--grammar".to_string()].into_iter().collect();
        let without: std::collections::BTreeSet<String> = ["--more-samplers".to_string()].into_iter().collect();
        assert!(kit_settings(None, Some(&with)).grammar_engine);
        assert!(!kit_settings(None, Some(&without)).grammar_engine);
        assert!(!kit_settings(None, None).grammar_engine);
    }
}
