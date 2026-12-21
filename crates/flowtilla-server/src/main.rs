//! The `flowtilla` binary entry point: parse config, build the router and serve
//! HTTP (`docs/plan.md` §3).
//!
//! Task LC5 (run 4b) + `LC5b` step 2 + `PK2`: the generic OpenAI-child
//! adapter and the Basalt arm (`check_model` builds both). The mock engine
//! lands with LA7, so `--mock-engine` still refuses at start-up (step `c`),
//! and a run without `--config` refuses too - the Basalt arm's engine binary
//! and options are read off the file's models and the command line, and its
//! tokenizer, dialect and cache dir come off the model's pack (`PK2`). The
//! Python's
//! order is kept: telemetry before the runtime, the command line, the machine
//! reading the config load needs, the config, the router books, the bind (`serve/server.py:660-663
//! @ basalt 0db0a4faa`: a taken port fails before anything starts), the actor,
//! serving, the eager first load and its failed-load exit 1
//! (`serve/server.py:824-834, 876-879 @ basalt 0db0a4faa`), and the stop
//! (`serve/server.py:847-909
//! @ basalt 0db0a4faa`: the first signal stops the router beside the HTTP
//! drain, a second TERM is ignored (857-860), any further INT - and a TERM
//! while the TERM handler is still armed - SIGKILLs the engine children and
//! the closers carry on (888-899),
//! and a 10 s timer takes whatever a late task still holds (905-909)).
//! Basalt's `[server]` console lines are not kept (`docs/design.md` line 87):
//! every line here is a `tracing` event.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::future::{Future, IntoFuture};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant, UNIX_EPOCH};

use flowtilla_config::cli::{model_settings, parse_server_cli, AnswerRoom, Cli, ModelSettings};
use flowtilla_config::placements::{GpuMode, Placement};
use flowtilla_config::profile::BackendKind;
use flowtilla_config::schema::{load_config_file_with_profiles, LoadedConfig, ModelSpec};
use flowtilla_engine::backend::LaunchSpec;
use flowtilla_engine::basalt::argv::{flag_value, vision_of_mode, BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::pack::{
    cache_dir as pack_cache_dir, dialect_for, pack_info, DialectKind, Pack, PackInfo,
};
use flowtilla_engine::basalt::probe;
use flowtilla_engine::basalt::served::ServedBasalt;
use flowtilla_engine::basalt::suspend_cuda::Driver as CudaDriver;
use flowtilla_engine::openai_child::backend::{LifeBounds, OpenAiChildBackend};
use flowtilla_engine::shaping::{shaper_sinks, AnswerRoom as ShapedAnswerRoom};
use flowtilla_hw::hardware::{Hardware, MachineReader, Snapshot};
use flowtilla_hw::nvml::Nvml;
use flowtilla_hw::procfs::ProcFs;
use flowtilla_router::api::{
    Checked, ModelId, ModelStatus, ModelValue, PlacementId, Registry, RegistryCtl, ReplicaBackend, ReplicaId, Reply,
    RouterError, RouterHandle, Setup, StartupView, Views,
};
use flowtilla_server::basalt_kit::{
    deepseek41_shape_model, gemma4_shape_model, museglimmer_shape_model, qwen4_shape_model, qwen_shape_model,
    render_of, KitSettings,
};
use flowtilla_server::media;
use flowtilla_server::model_text::{BasaltText, ModelText};
use flowtilla_server::routes::{self, ServerConfig};
use flowtilla_server::startup;
use flowtilla_server::telemetry;
use flowtilla_server::telemetry::live_input::{TotalsRegistry, TotalsSetup};
use flowtilla_server::telemetry::logs::{self, LogRing, RingTask, TracingLogLayer};
use flowtilla_server::telemetry::monitor::{MonitorConfig, MonitorRing};
use flowtilla_server::telemetry::totals::CliPrices;
use tokio::signal::unix::{signal, Signal, SignalKind};

/// The refused-start-up exit code (the Python's `SystemExit` texts).
const REFUSED: u8 = 2;

/// The bound of the HTTP drain once the router stop has ended: the Python's
/// `__main__` gives a stopped server ten seconds at most before `os._exit`
/// takes it (`serve/server.py:905-909 @ basalt 0db0a4faa`) - "a thread still
/// busy with a late request must not keep a server that has stopped alive",
/// here: a late connection must not keep the drain from ending.
const DRAIN_GRACE: Duration = Duration::from_secs(10);

/// The hard backstop of `fn main` once it has decided its exit code: the
/// same ten seconds as the Python's exit timer (`serve/server.py:905-909
/// @ basalt 0db0a4faa`), a detached thread that ends the process with the
/// decided code in case a runtime task still holds the process.
const EXIT_BACKSTOP: Duration = Duration::from_secs(10);

/// The engine-tree exit sweep's bound at `Done`: the sweep ends the orphans an
/// engine's end left reparented to this server, pass after pass until a whole
/// scan finds the tree clear. The bound is a safety cap - a wedged orphan is
/// remembered for a later pass, not waited on forever - and stands well under
/// the exit backstop.
const EXIT_SWEEP_BOUND: Duration = Duration::from_secs(5);

/// The engine-tree periodic sweep's beat: while the server serves, a gone
/// engine's orphan - a worker that outlived its engine's end sweep and
/// reparented to this server - is ended here, one slow tick at a time. The
/// exit sweep at `Done` is the last word; this is the backstop between.
const REAPER_TICK: Duration = Duration::from_secs(2);

/// The two seconds a failed eager first load lets the server serve before
/// the stop begins, so the requests already waiting on the load receive the
/// error (`serve/server.py:876-878 @ basalt 0db0a4faa`: `time.sleep(2)`,
/// then `rc = 1`, then the ordinary stop).
const BOOT_ERROR_WAIT: Duration = Duration::from_secs(2);

/// The exit code of a failed eager first load (`serve/server.py:878
/// @ basalt 0db0a4faa`: `rc = 1`, decided before the stop).
const BOOT_ERROR_RC: u8 = 1;

/// The beat a Stop the router refused is re-filed on: `RouterError::Busy`
/// means the bounded control queue was full and the Stop was not taken
/// (`flowtilla-router/src/actor/channel.rs:64`); the Python's `router.stop()`
/// blocks until the Stop is done (`serve/server.py:885 @ basalt 0db0a4faa`),
/// and a beat is what empties a momentarily full queue - the stop re-files
/// the Stop on it until the router takes it.
const STOP_FILING_RETRY: Duration = Duration::from_millis(100);

/// The beat the eager load's status row is read on: the Python's main loop
/// looks at `first.boot_error` once a second (`serve/server.py:870-876
/// @ basalt 0db0a4faa`).
const EAGER_ROW_POLL: Duration = Duration::from_secs(1);

/// The bound [`kill_engine_children`] gives the engine registry to answer
/// (LC5-F1, rule 6): the registry's owner thread signals and answers in
/// microseconds; the bound stands in for one that never answers - an owner
/// thread that is gone or wedged - after which the registry falls back to
/// the direct-children walk (rule 5).
const FORCE_KILL_BOUND: Duration = Duration::from_secs(2);

/// The telemetry hub's inbox bound (TM10b-1): how many messages the inbox takes
/// before a send drops and is counted. No TM2 test or doc names a production
/// bound - TM2's cap 1 and cap 4 are its own drop scenarios - so this is the
/// room one server keeps between two hub ticks.
const TELEMETRY_CAP: usize = 1024;

/// The steps of `fn main`, in the Python's order (`serve/server.py
/// @ basalt 0db0a4faa`): telemetry, the command line, the start-up refusals
/// this build still holds, then everything below inside one multi-thread
/// runtime (task LC5).
///
/// `fn main` is plain, not `#[tokio::main]`: [`startup::init_telemetry`]'s doc
/// requires the subscriber before any runtime exists (its OTLP exporter builds
/// a blocking reqwest client, which panics inside a runtime), and the
/// [`startup::Telemetry`] it returns must stay alive until the end so its drop
/// flushes the batch exporter.
fn main() -> ExitCode {
    // The log ring (`serve/server.py` 608-611): made before the subscriber so
    // the "srv" tee feeds it from the first line; its task starts in `run`.
    let (log_ring, ring_task) = LogRing::new();
    // a. telemetry first (plan §12 item 3, docs/design.md line 9).
    let _telemetry = match startup::init_telemetry_with(
        |key| std::env::var(key).ok(),
        Some(TracingLogLayer::new(log_ring.sink())),
    ) {
        Ok(telemetry) => telemetry,
        Err(err) => {
            eprintln!("flowtilla: {err}");
            return ExitCode::from(REFUSED);
        }
    };
    // a2. the engine-tree orphan reaper's subreaper mark, before any engine
    // is spawned (`flowtilla_engine::process::reaper`; spec, not port).
    if let Err(err) = flowtilla_engine::process::reaper::adopt_orphans() {
        tracing::warn!("cannot become the child subreaper ({err}): an orphaned engine-tree process would go to init");
    }
    // a3. the engine-tree periodic sweep, started with the mark and before
    // any engine is spawned: it ends only ended engines' orphans.
    spawn_reaper_tick();
    // b. the command line (`serve/config.py`'s parse; a refusal is its text).
    let words: Vec<String> = std::env::args().skip(1).collect();
    let cli = match parse_server_cli(&words) {
        Ok(cli) => cli,
        Err(err) => {
            tracing::error!("{err}");
            return ExitCode::from(REFUSED);
        }
    };
    // c. what this build does not run yet (task LC5: the mock backend lands
    // with LA7; the Basalt arm books from task LC5b step 2 on).
    if cli.args.mock_engine {
        tracing::error!("--mock-engine is not wired yet: the mock backend lands with LA7");
        return ExitCode::from(REFUSED);
    }
    let Some(config_path) = cli.args.config.clone() else {
        tracing::error!("only --config model entries run in this build; start the server with --config CONFIG");
        return ExitCode::from(REFUSED);
    };
    // d. the runtime everything below runs in.
    let runtime = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(runtime) => runtime,
        Err(err) => {
            tracing::error!("cannot start the runtime: {err}");
            return ExitCode::from(REFUSED);
        }
    };
    let code = runtime.block_on(run(&cli, Path::new(&config_path), log_ring, ring_task));
    // The hard backstop, armed once the exit code is decided: the Python's
    // `__main__` timer (`serve/server.py:905-909 @ basalt 0db0a4faa`) calls
    // `os._exit(code)` ten seconds after `main` returns, because "a thread
    // still busy with a late request must not keep a server that has stopped
    // alive". Here the same ten seconds guard the runtime's drop, which a
    // task that outlived the stop could stall: the detached thread ends the
    // process with the decided code if `main` cannot get back itself.
    if std::thread::Builder::new()
        .name("exit-backstop".to_owned())
        .spawn(move || {
            std::thread::sleep(EXIT_BACKSTOP);
            std::process::exit(i32::from(code));
        })
        .is_err()
    {
        tracing::warn!("no exit backstop timer: a task that outlives the stop could hold the process");
    }
    ExitCode::from(code)
}

/// The engine-tree periodic sweep, on a thread of its own: a detached loop
/// ends a gone engine's reparented orphans one slow tick at a time and runs
/// until the process ends. It needs no runtime, and `Scope::Gone` matches only
/// the markers of engines that have ended, so it may start before any engine
/// exists. The exit sweep at `Done` is the last word, and a sweep never reaps a
/// registered leader or a live engine's worker, so this backstop and the stop
/// never conflict.
fn spawn_reaper_tick() {
    std::thread::spawn(|| loop {
        std::thread::sleep(REAPER_TICK);
        let _ = flowtilla_engine::process::reaper::sweep(&flowtilla_engine::process::reaper::Scope::Gone);
    });
}

/// e. the machine: NVML for the cards, `/proc` for the RAM (docs/plan.md
/// §12a); without NVML there are no cards to assume, `/proc` alone.
fn machine_hardware() -> Arc<dyn Hardware> {
    match Nvml::new() {
        Ok(nvml) => Arc::new(MachineReader::new(nvml, ProcFs::new())),
        Err(err) => {
            tracing::warn!("no NVML ({err}); running without card readings");
            Arc::new(ProcFs::new())
        }
    }
}

/// `RC1b`: the in-server recorder's start-up, read once from the environment in
/// the `FLOWTILLA_TELEMETRY` style. Chained onto [`startup::server_config`] with
/// `and_then` so the config and the recorder are built in one step, and a refusal
/// (an invalid setting, or a refused store) travels the same error path as every
/// other start-up refusal. With `FLOWTILLA_RECORD_STORE` unset, empty or
/// whitespace-only the recorder is OFF and `cfg.recorder` stays `None` (the
/// default, and the app then carries no recorder layer at all). Otherwise the
/// four `FLOWTILLA_RECORD_*` settings are read, the store validated and prepared
/// (a store in a git checkout, or a symlink at the store path, is refused), the
/// first retention pass run, the hourly retention thread started, and the
/// recorder set on `cfg` for [`routes::app`] to mount.
///
/// # Errors
///
/// A clear sentence, naming the variable or the store, when a setting is not a
/// whole number >= 1 or the store is refused; the caller turns it into the
/// start-up refusal (rc 2). Never panics on a bad setting.
fn recorder_start_up(mut cfg: ServerConfig) -> Result<ServerConfig, String> {
    let Some(config) = flowtilla_server::recorder::RecorderConfig::from_env(|key| std::env::var(key).ok())? else {
        return Ok(cfg);
    };
    let recorder = Arc::new(flowtilla_server::recorder::Recorder::new(config)?);
    let deleted = recorder.expire();
    if !deleted.is_empty() {
        tracing::info!("recorder: start-up retention deleted {} day file(s)", deleted.len());
    }
    flowtilla_server::recorder::Recorder::spawn_expiry_hourly(&recorder);
    tracing::info!("recording requests to {}", recorder.store_path().display());
    cfg.recorder = Some(recorder);
    Ok(cfg)
}

/// `RC1b`: drain the bounded recorder queue at graceful stop and pass `rc` through.
fn recorder_shut_down(recorder: Option<&flowtilla_server::recorder::Recorder>, rc: u8) -> u8 {
    if let Some(recorder) = recorder {
        if !recorder.shutdown() {
            tracing::warn!("the recorder writer did not drain its queued records");
        }
    }
    rc
}

/// The runtime-side steps (task LC5 e-l): the machine, the config, the router
/// books, the bind, the actor, serving, the eager first load and the stop.
/// The answer is the exit code: the Python's `rc` - 2 for a refused start-up,
/// 1 for a failed eager first load, 0 once the server ran and stopped
/// (`serve/server.py:868-901 @ basalt 0db0a4faa`).
///
/// The Python's `registry.fatal` (`serve/server.py:873-875 @ basalt 0db0a4faa`:
/// the checks of the whole start failed, `rc = 2`) is wired here (rule 12c,
/// prep 2 / HOOK R1). The start-up registry is built off the BOOKS after them
/// ([`Setup::startup_for`], the slots carrying the booked ids) and rides with
/// the actor's spawn ([`Setup::spawn_with_registry`]); every check has run
/// BEFORE the listener is bound (`rust_differs` in [`checked_books`]), and
/// the registration pass then reports each model into it -
/// `ready` for the one whose checks passed, the refuse line and `failed` for
/// the one that did not, so one bad model leaves the others serving instead of
/// refusing the whole start. `run` reads the fatal off the state the actor
/// publishes ([`RouterHandle::startup`], through [`fatal_watch`]) and the stop
/// machine's `Fatal` step decides the rc 2; the router's registry seam reports
/// INTO the actor only, so the published [`StartupView`] is the one door back
/// out and it is watched here.
#[allow(clippy::too_many_lines)] // EU8's config_path hand-off to checked_books
async fn run(cli: &Cli, config_path: &Path, log_ring: Arc<LogRing>, ring_task: RingTask) -> u8 {
    // e. the machine (`machine_hardware` above).
    let hardware: Arc<dyn Hardware> = machine_hardware();
    let card_count = hardware.card_count().unwrap_or(0);
    // f. the config and the merged settings (`--config` refusals carry the
    // Python's `--config` word: `serve/server.py:603-605 @ basalt 0db0a4faa`).
    let (loaded, settings) = match read_models(cli, config_path, card_count) {
        Ok(models) => models,
        Err(line) => {
            tracing::error!("{line}");
            return REFUSED;
        }
    };
    let Some(first) = settings.first() else {
        tracing::error!("--config: {} gives no models", config_path.display());
        return REFUSED;
    };
    // MV1b slice 1: the image-source start-up checks ([`image_source_setup`]),
    // before anything else is read and before the listener is bound, as the
    // Python's `fail()` does before its api-key checks.
    let image_sources = match image_source_setup(&settings) {
        Ok(sources) => sources,
        Err(why) => {
            tracing::error!("{why}");
            return REFUSED;
        }
    };
    let mut cfg = match startup::server_config(cli, first).and_then(recorder_start_up) {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::error!("{err}");
            return REFUSED;
        }
    };
    // The one-time CUDA checkpoint driver init (CC1 review MEDIUM 2), the
    // start-up announce's `can_sleep` (CC1 sleep slice B).
    let driver_available = warm_checkpoint_driver().await;
    // The operator's image-source policy the routes fold each request's
    // connection into (`ServerConfig::image_sources`).
    cfg.image_sources = image_sources;
    // g. the router's books. Only the two `Config` fields a settings option
    // names 1:1 are wired, off the first model's merged settings: the Python
    // reads both off `a = settings[0][0]` (`serve/server.py:606
    // @ basalt 0db0a4faa`) - the config file's `"server"` section included -
    // and wires them into the router's books beside `outside_mib`
    // (`serve/server.py:686-687 @ basalt 0db0a4faa`; `co-resident` is the same
    // option under the same name); the rest keep the `Config` defaults this
    // far.
    let mut setup = Setup::new(startup::router_config(first));
    let (ledger, log_dir) = ledger_setup(&mut setup);
    let (booked, backends, failures) = match guarded_books(|| {
        checked_books(
            &mut setup,
            &mut cfg,
            &loaded,
            &settings,
            &log_dir,
            &hardware,
            config_path,
        )
    }) {
        Ok(checked) => checked,
        Err(given_up) => return given_up,
    };
    // CC1 sleep slice B: the start-up idle-sleep lines (the Python's
    // shared-sleep line + per-model announce/warn, see the helper's doc).
    announce_idle_sleep(&booked, &failures, &settings, driver_available);
    // The start-up registry (rule 12c, prep 2 / HOOK R2): AFTER the books, one
    // slot per booked model in the config's order, the slots carrying the BOOKED
    // ids (`Setup::startup_for`). A fresh `setup.startup` here would reserve a
    // second ModelId per name - the books' and the slots' - and the
    // registration's `ready` would install under an id no backend is keyed by.
    // [`startup_registry`] pairs the books with the slot entries under a
    // CHECKED pairing (H8, lane E): the reports carry the SLOT's names, and a
    // length mismatch is the whole start's give-up (the line, then the abort
    // with rc 2) - never a silent drop.
    let Some((registry, slots)) = startup_registry(&mut setup, &booked, &settings) else {
        return REFUSED;
    };
    // The eager load stands on SLOT 0 alone, and its poll matches the status
    // row by the SLOT's name (L4): at READY the router installs the model
    // under the slot's own name - an all-whitespace alias kept as written -
    // where the config file's reading trims it, so a poll of the config's
    // name may never match and a failed first load goes unseen. The Python
    // polls `registry.slots[0].svc`, the slot's own Service (`serve/server.py
    // :820, 824 @ basalt 0db0a4faa`); the row type carries the name only, no
    // model id, so [`eager_poll_name`] answers slot 0's slot name off the
    // registry's own slots.
    let (first_model, first_name): (Option<ModelId>, Option<String>) =
        (cfg.models.first().map(|(model, _)| *model), eager_poll_name(&slots));
    cfg.card_count = card_count;
    cfg.created = UNIX_EPOCH.elapsed().map_or(0, |since| since.as_secs());
    let (host, port) = (first.host().to_owned(), first.port());
    // h. bind first: a taken port fails before anything starts.
    let Some(listener) = bind_listener(host.as_str(), port).await else {
        return REFUSED;
    };
    // The cards the sampler watches: every configured model's - a placed
    // model's every placement's cards with the encoder card folded in, a
    // plain model's `gpus_in_play` of its `--gpu` (`serve/server.py:514 @
    // basalt 0db0a4faa`), unioned first seen first (`serve/router.py:119-129,
    // 1382 @ basalt 0db0a4faa`). Read from the model SETTINGS, not the books:
    // at this point the books hold every model STAGED (the registration
    // installs them at READY, after the sampler has its list), and a plain
    // model's replica is booked on its first `--gpu` card only.
    let watched = startup::watched_cards(&settings);
    let totals = totals_start_up(&cfg, config_path);
    // i. the actor, and one machine reading pushed before the first request
    // (the second `Arc` of the same reader stands behind `hardware`). The
    // start-up registry rides with it (rule 12c): the routes read the state the
    // actor publishes from it, and the registration pass below reports into it.
    let handle = setup.spawn_with_registry(
        registry,
        backends,
        Some(Arc::clone(&hardware)),
        startup::production_hooks(ledger, Arc::new(totals.clone())),
    );
    if let Err(err) = handle.hw(first_snapshot(&hardware, Instant::now())) {
        tracing::warn!("the first machine reading did not reach the actor ({err})");
    }
    // j. serve (`serve/server.py:690-692 @ basalt 0db0a4faa`; the `[ready]`
    // console line is a `tracing` event instead: docs/design.md line 87).
    // The signal pair is made once here and lives to the end of the stop:
    // the Python arms its handlers once (`serve/server.py:858-865
    // @ basalt 0db0a4faa`), and the second of each signal is answered by
    // this same pair, never by a fresh listener that a dropped first one
    // left behind.
    let (mut sigint, mut sigterm) = match signal_pair() {
        Ok(signals) => signals,
        Err(err) => {
            tracing::error!("cannot install the stop signal handlers: {err}");
            return REFUSED;
        }
    };
    // The card sampler (B3, `docs/design.md` §3.4): the periodic reading
    // that keeps `/v1/cards`'s free MiB current while the server serves -
    // the boot reading above is the one the view shows until the first tick
    // lands. After every start-up refusal above, as the telemetry sampler at
    // step m is: no `return REFUSED` leaves it running. It is the server's
    // own, beside the telemetry hub and not through it: `FLOWTILLA_TELEMETRY=off`
    // changes telemetry only, so the card view refreshes with it off alike.
    // Stopped at the end of the stop below.
    let cards_sampler = spawn_cards_sampler(&handle, &hardware);
    // m. the telemetry hub and the hardware sampler (TM10b-1): Python starts one
    // sampler at server start (`serve/server.py:816 @ basalt 0db0a4faa` ->
    // `serve/router.py:1377-1385`), every 1.0 s (`serve/util/telemetry.py:371 @
    // basalt 0db0a4faa`). After every start-up refusal above, so no `return
    // REFUSED` leaves a thread running, and every card reported is sampled.
    // [`boot_step_m`] boots it and, ON, wires the hub's handle into `cfg.live`
    // (`wire_live_routes`), where TM10's `/metrics` read takes it; the TM12
    // measurement switch lives there too, which reads [`telemetry_switch_off`]
    // once here, at boot: OFF changes nothing except telemetry.
    let (telemetry, drain_tx, drain_rx) = boot_step_m(&mut cfg, hardware, watched, &log_ring, ring_task, &log_dir);
    // The totals registry is the books, not telemetry (TM12's switch leaves the
    // telemetry paths out): every boot carries it - the ON boot's wiring above
    // and the OFF boot alike - so /api/pricing, /api/totals-reset and the
    // /metrics read of the books are exactly the ON server's.
    cfg.live.totals = Some(totals);
    let api_key = cfg.api_key.clone();
    let (recorder, app) = (cfg.recorder.clone(), routes::app(handle.clone(), cfg));
    ready_line(&host, listener.local_addr().map_or(port, |addr| addr.port()), &api_key);
    // j. the registration pass (rule 12c, prep 2 / HOOK R1): the Python's
    // `register` thread (`serve/server.py:729-819 @ basalt 0db0a4faa`), AFTER
    // the listener is bound and AFTER the `[ready]` line (H8: the Python
    // prints `[ready]` at `:691-692` and only THEN starts the thread at
    // `:853`). The reports carry the SLOTS' names (H8); the handle stands for
    // the eager first load's wait below (step k).
    let registration = registration_pass(&handle, &slots, &failures);
    // The gate of the HTTP drain: the first signal starts the router stop
    // and this gate opens only once that stop has ENDED - the Python's
    // closers run in order, `router.stop()` returns before `httpd.shutdown()`
    // (`serve/server.py:884-890 @ basalt 0db0a4faa`): HTTP keeps serving
    // through the stop.
    let served = drain_gate(listener, app, drain_rx);
    tokio::pin!(served);
    // k. the eager first load unless the first model's settings say `--lazy`
    // (`serve/server.py:824-834 @ basalt 0db0a4faa`). Its outcome is the
    // Python's `first.boot_error` (`serve/server.py:876-879 @ basalt
    // 0db0a4faa`): a failure reaches `run` on this oneshot and the server
    // stops with exit code 1; a success drops the sender.
    //
    // The load stands on SLOT 0 alone: the Python reads `registry.slots[0].svc`
    // (`serve/server.py:820, 824 @ basalt 0db0a4faa`), which is `None` when
    // slot 0 was refused - its Service was never made - so no load starts at
    // all and the other models keep serving. The gate ([`eager_load_gate`])
    // starts the load only when the registration FINISHED and slot 0 passed -
    // never after a give-up or a crash in `register`, never a later model's.
    let eager_rx = eager_load_gate(first.lazy(), registration, &failures, first_model, first_name, &handle).await;
    // The outcome as a serve-loop arm, sleeping on for a success or `--lazy`.
    let eager_failed = eager_failure(eager_rx);
    // The registration's fatal as a serve-loop arm too (rule 12c, prep 2): the
    // Python's main loop reads `registry.fatal` once a second and `rc = 2` when
    // it stands (`serve/server.py:869-875 @ basalt 0db0a4faa`).
    let fatal_watched = fatal_watch(handle.startup());
    // l. the stop: the one signal pair and the served future go to
    // `stop_after_first` whole - the listeners live as long as the stop. The
    // failed eager load and the registration's fatal join the wait like the
    // Python's main loop (`serve/server.py:870-879 @ basalt 0db0a4faa`).
    let first = first_of(
        sigint.recv(),
        sigterm.recv(),
        eager_failed,
        fatal_watched,
        served.as_mut(),
    )
    .await;
    // The router stop as a FACTORY of futures: `RouterHandle::stop` answers
    // with the final `Core`, of which the stop keeps no use here - only its
    // error speaks, and a stop the router refused is re-filed from a fresh
    // future (`stop_after_first`).
    let (stop, force) = (stop_factory(handle), kill_engine_children);
    let rc = stop_after_first(stop, sigint, sigterm, drain_tx, first, served.as_mut(), force).await;
    // The card sampler ends with the router it reads for (B3): the stop has
    // ended, so no reading is filed after it - the signal ends the task at
    // its next wait, and the join proves it is gone.
    cards_sampler.stop().await;
    // The hub joins after the drain and the router stop, as Python's sampler
    // stops with the server (`serve/server.py:816 @ basalt 0db0a4faa`): the
    // sampler first, so no send races the hub's end. Its answer says whether the
    // hub joined inside its bound, and a stop that ran the bound out is said:
    // the server is stopping either way, so the rc stands. In OFF mode there
    // is no hub to join: step m's switch left the boot a `None`.
    if let Some(telemetry) = telemetry {
        if !telemetry.shutdown() {
            tracing::warn!("the telemetry hub did not stop within its bound");
        }
    }
    recorder_shut_down(recorder.as_deref(), rc)
}

/// The wait for the first stop event, in the order a tie is decided:
/// - a signal first. It matches the Python, whose loop sleeps one second
///   and only THEN reads `first.boot_error` (`serve/server.py:869-879 @
///   basalt 0db0a4faa`): a Ctrl+C or TERM during that sleep raises before
///   the check, with `rc` still 0, so a signal racing a pending eager
///   failure is a normal stop;
/// - then the registration's fatal, ahead of the failed eager load: the
///   Python reads `registry.fatal` BEFORE `first.boot_error`
///   (`serve/server.py:873` before `:876`), so a give-up in the same poll
///   as a failed load decides the rc 2, not the rc 1;
/// - then the failed eager load, ahead of the HTTP server's end: a failed
///   load already in must not be lost to an HTTP end in the same poll, or
///   its rc 1 would be masked to 0 (the boot failure is watched only here).
async fn first_of<I, T, E, F, S>(int: I, term: T, eager_failed: E, fatal: F, served: S) -> First
where
    I: Future,
    T: Future,
    E: Future<Output = String>,
    F: Future<Output = String>,
    S: Future<Output = Result<(), std::io::Error>>,
{
    tokio::select! {
        biased;
        _ = int => First::Interrupt,
        _ = term => First::Terminate,
        why = fatal => {
            // `serve/server.py:873-875 @ basalt 0db0a4faa`: the checks of the
            // whole start failed. The reason was already said on the give-up
            // line by the registration pass itself (`give_up`, `:843-846`);
            // this arm only carries it to the stop machine, which decides the
            // rc 2 and files the ordinary stop in the same pass. Ahead of the
            // eager arm below: the Python reads `registry.fatal` BEFORE
            // `first.boot_error` (`:873` before `:876`).
            tracing::error!("the start-up registration gave up ({why}); stopping with exit code {REFUSED}");
            First::Fatal
        }
        why = eager_failed => {
            // `serve/server.py:876-879 @ basalt 0db0a4faa`: the two seconds
            // let the requests already waiting on the load receive the error
            // before the stop begins.
            tracing::error!("the eager start-up load failed ({why}); stopping with exit code {BOOT_ERROR_RC} in {} s", BOOT_ERROR_WAIT.as_secs());
            First::BootFailed
        }
        ended = served => First::Ended(ended),
    }
}

/// h. bind first: a taken port fails before anything starts
/// (`serve/server.py:660-663 @ basalt 0db0a4faa`). `None` stands for the port
/// being in use, which is said here; [`run`] refuses the start on it.
async fn bind_listener(host: &str, port: u16) -> Option<tokio::net::TcpListener> {
    if let Ok(listener) = tokio::net::TcpListener::bind((host, port)).await {
        return Some(listener);
    }
    tracing::error!("port {port} is in use (--port {port})");
    None
}

/// The ledger the router reads its measured needs from, and the dir the
/// children log under: the logs live beside the ledger (`logs` under the
/// ledger's directory), or under the working directory without one. Every line
/// the ledger read has to say is logged here, before anything else starts.
fn ledger_setup(setup: &mut Setup) -> (Option<PathBuf>, PathBuf) {
    let ledger = startup::ledger_path(|key| std::env::var(key).ok());
    if let Some(path) = &ledger {
        for line in startup::read_ledger(setup, path) {
            tracing::warn!("{line}");
        }
    }
    let log_dir = ledger
        .as_deref()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("logs"), |dir| dir.join("logs"));
    (ledger, log_dir)
}

/// j. serve (`serve/server.py:690-692 @ basalt 0db0a4faa`; the `[ready]`
/// console line is a `tracing` event instead: docs/design.md line 87), and the
/// open-server warning beyond loopback (`:693-701`), whose LAN address lines
/// stand skipped: `security::lan_addresses` lives behind the crate's private
/// `mod security` (`lib.rs`), and the binary has no public door to it. `port`
/// is the port the listener bound: unchanged for a nonzero `--port`, and the
/// OS-picked one for `--port 0`.
fn ready_line(host: &str, port: u16, api_key: &str) {
    tracing::info!("ready http://{host}:{port}/v1");
    if flowtilla_config::cli::exposed_without_key(host, api_key) {
        tracing::warn!("no api key, open to the network (--api-key KEY)");
    }
}

/// The published start-up registry's fatal as a serve-loop arm: it completes
/// with the reason the moment the actor publishes a state whose `fatal` stands,
/// and sleeps on for ever otherwise - a start that registers every model never
/// completes it, exactly as `--lazy` never completes the eager arm, and a
/// router started without the registry ([`Router::spawn`]) has nothing to watch.
async fn fatal_watch(startup: Option<tokio::sync::watch::Receiver<StartupView>>) -> String {
    let Some(mut startup) = startup else {
        return std::future::pending().await;
    };
    loop {
        if let Some(why) = startup.borrow_and_update().fatal() {
            return why.to_owned();
        }
        if startup.changed().await.is_err() {
            return std::future::pending().await;
        }
    }
}

/// The registration pass's report into the router's registry (rule 12c, prep 2
/// / HOOK R1): the outcome half of Python's `register` thread
/// (`serve/server.py:729-819 @ basalt 0db0a4faa`), on a task of its own so the
/// listener is already up while it reports - the Python binds and listens at
/// `:688` and only THEN runs the checks, in a thread.
///
/// Per model in the config's order: `ready` for the one whose checks passed and
/// the refuse line plus `failed` for the one that did not
/// (`serve/server.py:838-841`). `slots` carries one `(index, name)` pair per
/// booked model - the name the SLOT carries, the `startup::slot_entries` entry
/// of the merged settings (H8), never the booked entry's own name. When none
/// passed, `give_up` on the whole start (`:802`: `NO_MODEL_PASSED`); otherwise
/// `finish`. A panic inside the pass is
/// the Python's own `:848-851`: `give_up("the model checks crashed")`, which is
/// also a fatal start - the server ends with the rc 2 of `:873-875` either way.
///
/// The handle answers once every report is FILED - the sends stand on the
/// actor's unbounded channel, which never blocks and never answers busy - and
/// the task's answer says whether the registration FINISHED: `true` only once
/// [`report_slots`] reached `finish` (some model passed), `false` on the
/// give-up, and `false` on a crash too, which is a give-up of its own. That
/// answer is what the eager first load waits for, the Python's order
/// (`serve/server.py:819-833 @ basalt 0db0a4faa`): every slot filed, then
/// `registry.finish()`, then `first.start_load()`.
fn registration_pass(
    handle: &RouterHandle,
    slots: &[(usize, String)],
    failures: &[Option<String>],
) -> tokio::task::JoinHandle<bool> {
    let ctl = handle.registry();
    let slots = slots.to_vec();
    let failures = failures.to_vec();
    tokio::spawn(async move {
        // `serve/server.py:848-851 @ basalt 0db0a4faa`: a crash in `register`
        // is a give-up, not a lost report - the server ends with the reason
        // named instead of hanging on a start that never finishes.
        match guarded(|| report_slots(&ctl, &slots, &failures)) {
            None => {
                tracing::error!("{}", startup::give_up_line(startup::CHECKS_CRASHED));
                let _ = ctl.abort(startup::CHECKS_CRASHED);
                false
            }
            Some(finished) => finished,
        }
    })
}

/// The work with the panic guard wound around it: `None` when the work
/// PANICKED - the Python's own `:848-851` give-up, never a lost answer - and
/// `Some` of its answer otherwise. The report ([`registration_pass`]) and the
/// checks ([`guarded_books`]) both ride it, so the guard has one small body a
/// test can hand a panicking closure.
fn guarded<T>(work: impl FnOnce() -> T) -> Option<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).ok()
}

/// Step g's checks under the same guard - the seam [`run`] calls, so a test
/// can hand it a panicking check and get the answer `run` answers with on a
/// panic: the books when every check ran, or [`REFUSED`], run's give-up
/// answer, when a check PANICKED - the give-up line logged here and the start
/// ending before the bind, no engine started and no load
/// (`serve/server.py:848-854 @ basalt 0db0a4faa`: the crash of `register` is
/// a give-up, never an unwound start). The checks' own `Err` keeps its
/// answer exactly as the books' caller had it: the refusal line logged and
/// the start refused on the same code.
fn guarded_books<F>(checks: F) -> Result<CheckedBooks, u8>
where
    F: FnOnce() -> Result<CheckedBooks, String>,
{
    match guarded(checks) {
        Some(Ok(books)) => Ok(books),
        Some(Err(line)) => {
            tracing::error!("{line}");
            Err(REFUSED)
        }
        None => {
            tracing::error!("{}", startup::give_up_line(startup::CHECKS_CRASHED));
            Err(REFUSED)
        }
    }
}

/// The eager gate: the load starts only when the registration FINISHED and
/// SLOT 0 passed. `finished` false covers the give-up (`NO_MODEL_PASSED`) and
/// the crash - the Python never reaches `finish()` nor the eager load after
/// either (`serve/server.py:848-851 @ basalt 0db0a4faa`) - and a slot 0 that
/// was refused never starts a load either, never a later model's.
fn eager_may_start(finished: bool, failures: &[Option<String>]) -> bool {
    finished && matches!(failures.first(), Some(None))
}

/// Step k's gate, split out of `run`'s body: the eager first load starts only
/// when the registration FINISHED ([`registration_pass`]'s answer) and SLOT 0
/// passed ([`eager_may_start`]) - never after a give-up or a crash in
/// `register`, where the Python never reaches `finish()` nor the eager load
/// either (`serve/server.py:848-851 @ basalt 0db0a4faa`), and never a later
/// model's. Under `--lazy` nothing changes: the registration's task stands on
/// its own, unwaited, and the returned receiver stays asleep.
///
/// Python's order (`serve/server.py:819-833 @ basalt 0db0a4faa`): every slot
/// filed and the registration finished BEFORE the eager first load starts -
/// the handle answers once the reports stand on the actor's channel, which is
/// the Python's `registry.finish()` having returned in the `register` thread.
/// A `JoinError` - the task itself gone - counts as not finished.
async fn eager_load_gate(
    lazy: bool,
    registration: tokio::task::JoinHandle<bool>,
    failures: &[Option<String>],
    first_model: Option<ModelId>,
    first_name: Option<String>,
    handle: &RouterHandle,
) -> tokio::sync::oneshot::Receiver<Result<(), String>> {
    let (eager_tx, eager_rx) = tokio::sync::oneshot::channel::<Result<(), String>>();
    if lazy {
        return eager_rx;
    }
    let finished = registration.await.unwrap_or_default();
    if eager_may_start(finished, failures) {
        if let (Some(model), Some(name)) = (first_model, first_name.as_deref()) {
            spawn_eager_load(handle, model, name, eager_tx);
        }
    }
    eager_rx
}

/// One slot's report, in the config's order: `ready` or the refuse line plus
/// `failed`, and then `finish` or the give-up abort. The answer is `true` when
/// a model passed and `finish` ran, `false` on the give-up. Split out of
/// [`registration_pass`] so the panic guard has one small body to wind around.
fn report_slots(ctl: &RegistryCtl, slots: &[(usize, String)], failures: &[Option<String>]) -> bool {
    let mut any = false;
    for ((index, name), failure) in slots.iter().zip(failures) {
        match failure {
            None => {
                if let Err(err) = ctl.ready(*index, Checked::served(name.clone())) {
                    tracing::warn!("the registration of model '{name}' did not reach the actor ({err})");
                }
                any = true;
            }
            Some(why) => {
                // `refuse` names the SLOT and carries the reason
                // (`serve/server.py:838-841 @ basalt 0db0a4faa`), then the
                // model is refused alone and the pass goes on.
                tracing::error!("{}", startup::refuse_line(name, why));
                if let Err(err) = ctl.failed(*index, why.clone()) {
                    tracing::warn!("the refusal of model '{name}' did not reach the actor ({err})");
                }
            }
        }
    }
    if any {
        if let Err(err) = ctl.finish() {
            tracing::warn!("the end of the registration did not reach the actor ({err})");
        }
        return true;
    }
    // `give_up` (`serve/server.py:843-846 @ basalt 0db0a4faa`): the reason on
    // its own line, then the abort that makes the start fatal.
    tracing::error!("{}", startup::give_up_line(startup::NO_MODEL_PASSED));
    if let Err(err) = ctl.abort(startup::NO_MODEL_PASSED) {
        tracing::warn!("the give-up did not reach the actor ({err})");
    }
    false
}

/// The eager load's oneshot as a serve-loop arm: only a failed load ever
/// completes it. The success answer and the sender of a run that queued no
/// load (`--lazy`) both sleep the arm on - under `--lazy` nothing changes.
async fn eager_failure(rx: tokio::sync::oneshot::Receiver<Result<(), String>>) -> String {
    match rx.await {
        Ok(Ok(())) | Err(_) => std::future::pending::<String>().await,
        Ok(Err(why)) => why,
    }
}

/// How the wait for the first stop ended: one of the two signals, a
/// `served` that ended on its own, or the failed eager first load - the
/// first event the stop machine ([`stop_step`]) is handed.
enum First {
    Interrupt,
    Terminate,
    Ended(Result<(), std::io::Error>),
    /// The eager first load failed - the Python's `first.boot_error`
    /// (`serve/server.py:876-879 @ basalt 0db0a4faa`). `run` logged the
    /// reason; the two-second wait is the machine's `BootWait` phase.
    BootFailed,
    /// The start-up registration gave up on the whole start - the Python's
    /// `registry.fatal` (`serve/server.py:873-875 @ basalt 0db0a4faa`: the
    /// checks of the whole start failed, `rc = 2`). No wait stands before the
    /// stop: the Python sets its `rc` and falls into the ordinary stop in the
    /// same loop pass.
    Fatal,
}

/// The served future with its drain gate: axum's graceful shutdown waits on
/// the watch's `true`, which the stop sends once the router stop has ENDED -
/// the Python's closers run in order, `router.stop()` returns before
/// `httpd.shutdown()` runs (`serve/server.py:884-890 @ basalt 0db0a4faa`).
fn drain_gate(
    listener: tokio::net::TcpListener,
    app: axum::Router,
    drain_rx: tokio::sync::watch::Receiver<bool>,
) -> impl Future<Output = Result<(), std::io::Error>> {
    // MV1b slice 1: the served listener asks for the connection's peer
    // address, which axum carries as `ConnectInfo` and the generating routes
    // read for the per-request image access (`handler.py` 320-323
    // `_image_access` reads the handler's own `client_address`).
    let served = axum::serve(
        listener,
        app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .with_graceful_shutdown(async move {
        let mut gate = drain_rx;
        loop {
            if *gate.borrow_and_update() {
                return;
            }
            if gate.changed().await.is_err() {
                return;
            }
        }
    })
    .into_future();
    served
}

/// One monitor ring per configured model, in the config's order: a replica
/// shares its primary's ring (`serve/service.py` 264, 287), and `cfg.models` is
/// one row per model. The hub owns them, so `GET /api/monitor` and
/// `POST /api/monitor/clear` read and clear them on the hub's own thread.
fn monitor_rings(cfg: &ServerConfig) -> Vec<MonitorRing> {
    cfg.models
        .iter()
        .map(|(_, name)| MonitorRing::new(serde_json::json!(name), MonitorConfig::default()))
        .collect()
}

/// TM12's measurement switch: `FLOWTILLA_TELEMETRY` is read ONCE at boot (step
/// `m`) and decides whether telemetry runs. Default ON; telemetry is OFF only
/// when the value is exactly `off` - unset, "", "OFF", "0", "false" and every
/// other value mean ON, so only the exact word turns it off.
///
/// `rust_differs`: Python has no off switch; a measurement switch used only by
/// TM12's overhead record (docs/cutover/telemetry-overhead.md).
fn telemetry_switch_off() -> bool {
    std::env::var("FLOWTILLA_TELEMETRY").is_ok_and(|value| value == "off")
}

/// The totals registry of the start-up (TM10b-2a, `serve/server.py:781-801 @
/// basalt 0db0a4faa`): the router's accounting hook (the actor's `Hooks`) and
/// the routes' source of the per-model books (`cfg.live.totals`). The command
/// line gives no `--totals-file` and no `--totals-reset` yet (no flag in
/// `ServerArgs`), so the start reads the config file's derived totals path with
/// the default prices and no reset. A refusal - a model whose totals file
/// cannot be read or would share one - is said here and the model serves
/// without books; refusing the model at start-up as Python's `refuse(i, why)`
/// does is the plan item that lands those flags.
fn totals_start_up(cfg: &ServerConfig, config_path: &Path) -> TotalsRegistry {
    let model_names: Vec<String> = cfg.models.iter().map(|(_, name)| name.clone()).collect();
    let totals_start = TotalsRegistry::spawn(&TotalsSetup {
        given: None,
        config: config_path.to_str(),
        models: &model_names,
        multi: cfg.models.len() > 1,
        reset: false,
        prices: CliPrices::default(),
        now: i64::try_from(cfg.created).unwrap_or(i64::MAX),
    });
    for (index, why) in &totals_start.refusals {
        tracing::warn!("totals: the model at index {index} is refused ({why}); it serves without books");
    }
    for note in &totals_start.notes {
        tracing::info!("totals: {note}");
    }
    totals_start.registry
}

/// Step `m` under TM12's measurement switch: [`telemetry_switch_off`] is read
/// once, at boot. With telemetry OFF nothing telemetry boots - no sampler, no
/// hub, no monitor rings, no engine-log tails - `cfg.live` keeps its Default
/// of `None`s, so the four live paths answer the fallback's 404, and the ring
/// task is dropped unspawned: dropping the `RingTask` drops the channel's
/// receiver, so every `LogRing::add` AFTER the drop gets `TrySendError::Closed`
/// and returns at once (`telemetry/logs.rs`'s `fn add`; the one warning below
/// is sent BEFORE the drop, reaches stderr and is discarded with the receiver),
/// and the ring's one blocking sender
/// `add_blocking` - whose only caller is the tail `tail_file`, never spawned in
/// OFF - never runs. Everything else - the books, the registry, the load,
/// the routes, the drain gate - is exactly the ON server's. The boot the stop
/// must join comes back an `Option`: `None` in OFF mode, the hub exactly as
/// today in ON.
fn boot_step_m(
    cfg: &mut ServerConfig,
    hardware: Arc<dyn Hardware>,
    watched: Vec<u32>,
    log_ring: &Arc<LogRing>,
    ring_task: RingTask,
    log_dir: &Path,
) -> (
    Option<telemetry::TelemetryBoot>,
    tokio::sync::watch::Sender<bool>,
    tokio::sync::watch::Receiver<bool>,
) {
    if telemetry_switch_off() {
        tracing::warn!(
            "telemetry OFF (FLOWTILLA_TELEMETRY=off): the hardware sampler, the telemetry hub, \
             the monitor rings and the engine-log tails do not run, and /api/logs, \
             /api/logs/stream, /api/monitor and /api/monitor/clear are not served"
        );
        drop(ring_task);
        let (drain_tx, drain_rx) = tokio::sync::watch::channel(false);
        (None, drain_tx, drain_rx)
    } else {
        let telemetry = boot_telemetry(cfg, hardware, watched);
        let (drain_tx, drain_rx) = wire_live_routes(cfg, log_ring, ring_task, &telemetry, log_dir);
        (Some(telemetry), drain_tx, drain_rx)
    }
}

/// The telemetry hub and the hardware sampler of step `m` (TM10b-1), booted
/// with the monitor rings of TM10b-2b-1.
fn boot_telemetry(cfg: &ServerConfig, hardware: Arc<dyn Hardware>, watched: Vec<u32>) -> telemetry::TelemetryBoot {
    telemetry::TelemetryBoot::start_with_monitors(
        TELEMETRY_CAP,
        hardware,
        watched,
        PathBuf::from("/"),
        telemetry::SAMPLE_PERIOD,
        telemetry::SAMPLE_DEADLINE,
        monitor_rings(cfg),
    )
}

/// The start-up wiring of the four live routes (TM10b-2b-1), in the Python's
/// order: the ring's task, the state the app mounts - the ring's logs state and
/// the hub that owns the monitor rings - one engine-log tail per model, and the
/// drain signal the log streams wait on. Python's
/// `log_stop` is set by `httpd.shutdown()` (`serve/handler.py` 1663-1664), the
/// drain: the log streams end when the drain gate opens, or the drain would wait
/// on them until its grace ran out.
///
/// "eng": each tail follows its model's engine log from its end, dropping the
/// load-bar lines (`serve/server.py` 481-485; logbuf.py 141 poll 0.25 s). The
/// Rust engines always log to `<log_dir>/<name>.log` (`life.rs` 197,
/// `openai_child/backend.rs` 327), so Python's no-log `stderr_sink` branch (488)
/// has no counterpart. Rust-only: Python has no OpenAI-child backend, so that
/// half of the loop follows no Python line; a Basalt model's lines come out
/// exactly as `serve/server.py` 481-485 makes them - the same `eng` source and
/// the same load-bar skip.
fn wire_live_routes(
    cfg: &mut ServerConfig,
    log_ring: &Arc<LogRing>,
    ring_task: RingTask,
    telemetry: &telemetry::TelemetryBoot,
    log_dir: &Path,
) -> (tokio::sync::watch::Sender<bool>, tokio::sync::watch::Receiver<bool>) {
    tokio::spawn(ring_task.run());
    let (drain_tx, drain_rx) = tokio::sync::watch::channel(false);
    cfg.live = routes::LiveRoutes {
        logs: Some(routes::logs::LogsState::new(Arc::clone(log_ring), drain_rx.clone())),
        monitor: Some(telemetry.handle.monitor_hub()),
        // The totals registry is the books, not telemetry (TM12's switch leaves
        // the telemetry paths out): `run` sets it for every boot, this wiring
        // and the OFF one alike.
        totals: None,
        // The hub's handle (TM10): the `/metrics` read's source of the hardware
        // attribute. The OFF boot leaves it at the `None` default.
        telemetry: Some(telemetry.handle.clone()),
    };
    for (_, name) in &cfg.models {
        let skip: logs::Skip = Arc::new(|line: &str| logs::load_progress(line).is_some());
        tokio::spawn(logs::tail_file(
            Arc::clone(log_ring),
            log_dir.join(format!("{name}.log")),
            "eng".to_owned(),
            logs::ENGINE_TAIL_POLL,
            Some(skip),
        ));
    }
    (drain_tx, drain_rx)
}

/// Where the stop stands. The phases are the Python's main loop and its
/// closers in order (`serve/server.py:868-901 @ basalt 0db0a4faa`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Serving, no stop yet: `while True: time.sleep(1)` (870-875).
    Running,
    /// The two seconds after a failed eager load, the rc not set yet
    /// (876-878: `time.sleep(2)` comes BEFORE `rc = 1`).
    BootWait,
    /// The first closer, `router.stop()` (884-885).
    Stopping,
    /// The second closer, `httpd.shutdown()` (884-890): here the drain of the
    /// open connections, bounded by `DRAIN_GRACE`, the figure of the Python's
    /// exit timer (905-909).
    Draining,
    /// The closers are over: the reap pass and `return rc` (897-901).
    Done,
}

/// What the stop machine is told. The `Stop*` events are the router stop
/// future's ends; `ServedEnded` is the HTTP server's own end - the listener
/// dying before the drain, or the drain finishing once its gate is open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StopEvent {
    Int,
    Term,
    ServedEnded,
    /// The HTTP server ended with an error (not a clean end).
    ServedFailed,
    BootFailed,
    BootWaitOver,
    /// The registration gave up on the whole start (`Registry.fatal`).
    Fatal,
    StopOk,
    StopBusy,
    StopClosed,
    StopErr,
    StopPanicked,
    DrainTimedOut,
}

/// The stop machine's state: the phase, the rc decided so far, whether the
/// TERM handler is still armed (`on_sigterm`, 858-860: the first TERM sets
/// `SIG_IGN`), and whether the HTTP server has already ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StopState {
    phase: Phase,
    rc: u8,
    term_armed: bool,
    served_ended: bool,
}

impl StopState {
    /// Serving, rc 0, both handlers armed (858-868).
    const fn start() -> Self {
        Self {
            phase: Phase::Running,
            rc: 0,
            term_armed: true,
            served_ended: false,
        }
    }
}

/// What the executor does for one step: the side effects of the Python's
/// lines, as a set of flags so the table test can pin them.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct Act(u8);

impl Act {
    /// Log "stopping (Ctrl+C again to force)" (882-883: only `if not rc`).
    const STOPPING_LINE: Self = Self(1);
    /// Start the two-second wait (877).
    const BOOT_WAIT: Self = Self(1 << 1);
    /// File the router stop (885).
    const START_STOP: Self = Self(1 << 2);
    /// Re-file a Stop the router refused, after `STOP_FILING_RETRY`.
    const REFILE: Self = Self(1 << 3);
    /// Kill the engine processes (891-894: `proc.kill()`).
    const FORCE: Self = Self(1 << 4);
    /// Open the drain gate and start its bound (`httpd.shutdown()`).
    const OPEN_DRAIN: Self = Self(1 << 5);
    /// A TERM the first TERM's `SIG_IGN` swallowed (859).
    const IGNORED: Self = Self(1 << 6);

    const fn has(self, flag: Self) -> bool {
        self.0 & flag.0 == flag.0 && flag.0 != 0
    }

    fn set(&mut self, flag: Self) {
        self.0 |= flag.0;
    }
}

impl std::ops::BitOr for Act {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl std::fmt::Debug for Act {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names = [
            (Self::STOPPING_LINE, "stopping_line"),
            (Self::BOOT_WAIT, "boot_wait"),
            (Self::START_STOP, "start_stop"),
            (Self::REFILE, "refile"),
            (Self::FORCE, "force"),
            (Self::OPEN_DRAIN, "open_drain"),
            (Self::IGNORED, "ignored"),
        ];
        let set: Vec<&str> = names
            .iter()
            .filter(|(flag, _)| self.has(*flag))
            .map(|(_, name)| *name)
            .collect();
        write!(f, "Act[{}]", set.join(", "))
    }
}

/// One step of the stop: `(state, event) -> (next state, what to do)`. This
/// pure function IS the stop's behaviour; [`stop_after_first`] only maps the
/// select arms to events and carries out the [`Act`]. Every cell of it is
/// pinned against the Python by `the_stop_table_matches_the_python`.
///
/// The Python it follows (`serve/server.py @ basalt 0db0a4faa`):
/// - SIGINT is `default_int_handler` (865): every INT raises
///   `KeyboardInterrupt`. SIGTERM is `on_sigterm` (858-860): the first TERM
///   sets `SIG_IGN` and raises, so a later TERM is ignored, while a TERM
///   after a first INT still raises.
/// - A raise in the main loop (870-879) - the two-second wait after a failed
///   load included, which comes BEFORE `rc = 1` - lands in the except block
///   with the rc as it stands: the "stopping" line (882-883, `if not rc`),
///   then the closers in order (884-896).
/// - A raise INSIDE a closer (888-894) kills the engine processes and
///   abandons THAT closer; the loop moves on to the next one. So a force
///   during `router.stop()` goes on to `httpd.shutdown()` (the drain), and a
///   force during the drain goes on to the end.
/// - Any other exception of a closer (895-896) is a warning and the loop
///   moves on with the rc unchanged.
/// - After the closers, `lifeline.reap()` (897-899) - the executor's
///   [`final_reap`], on every stop - and `return rc` (901).
///
/// Deliberate deviations, each pinned in the table:
/// - a stop that ends `Closed` (its filing cannot be proven,
///   `actor/handles.rs:523, 528-529`) or whose task panicked ends with rc 1,
///   never 0 (the integrator's decision, round 3);
/// - a `Busy` Stop is filed again: the Python's `router.stop()` blocks until it
///   is done (the unbounded report channel means `Busy` cannot occur today,
///   so this is defence);
/// - an HTTP server that ends on its own while serving starts the stop: the
///   Python's serve thread dying would leave the engines up. One that ends
///   with an error (`ServedFailed`) also raises the rc to 1 in any phase
///   before `Done`: an error end never reports success;
/// - at `Done` (the reap pass) a signal is dropped: in the Python a
///   `KeyboardInterrupt` during `lifeline.reap()` (897-899) would raise out
///   of `main()` with a traceback instead of `return rc`.
fn stop_step(state: StopState, event: StopEvent) -> (StopState, Act) {
    let mut next = state;
    let mut act = Act::default();
    // A signal: INT always raises; TERM raises only while armed, and its
    // first raise disarms it.
    let raises = match event {
        StopEvent::Int => true,
        StopEvent::Term => state.term_armed,
        StopEvent::ServedEnded
        | StopEvent::ServedFailed
        | StopEvent::BootFailed
        | StopEvent::Fatal
        | StopEvent::BootWaitOver
        | StopEvent::StopOk
        | StopEvent::StopBusy
        | StopEvent::StopClosed
        | StopEvent::StopErr
        | StopEvent::StopPanicked
        | StopEvent::DrainTimedOut => false,
    };
    if event == StopEvent::Term {
        if state.term_armed {
            next.term_armed = false;
        } else if state.phase != Phase::Done {
            act.set(Act::IGNORED);
        }
    }
    match (state.phase, event) {
        (Phase::Done, _) => {}
        (_, StopEvent::ServedEnded | StopEvent::ServedFailed) => {
            next.served_ended = true;
            if event == StopEvent::ServedFailed {
                // An HTTP server that died with an error is a failure, never a
                // clean exit, whatever phase it ends in.
                next.rc = next.rc.max(1);
            }
            match state.phase {
                Phase::Running => {
                    next.phase = Phase::Stopping;
                    act.set(Act::START_STOP);
                }
                Phase::Draining => next.phase = Phase::Done,
                Phase::BootWait | Phase::Stopping | Phase::Done => {}
            }
        }
        (Phase::Running | Phase::BootWait, StopEvent::Int | StopEvent::Term) if raises => {
            // 880-883: the except block with the rc as it stands - 0 also
            // in the two-second wait, whose raise comes before `rc = 1`.
            next.phase = Phase::Stopping;
            if state.rc == 0 {
                act.set(Act::STOPPING_LINE);
            }
            act.set(Act::START_STOP);
        }
        (Phase::Running, StopEvent::BootFailed) => {
            next.phase = Phase::BootWait;
            act.set(Act::BOOT_WAIT);
        }
        (Phase::Running | Phase::BootWait, StopEvent::Fatal) => {
            // `serve/server.py:873-875 @ basalt 0db0a4faa`: the checks of the
            // whole start failed, `rc = 2`, and the loop falls into the
            // ordinary stop in the same pass - no `BootWait` of its own, the
            // two seconds being the failed eager load's alone (876-878). The
            // rc is set BEFORE the stop (881-883), so the stopping line stays
            // unsaid exactly as it does after `rc = 1`.
            next.rc = REFUSED;
            next.phase = Phase::Stopping;
            act.set(Act::START_STOP);
        }
        (Phase::BootWait, StopEvent::BootWaitOver) => {
            // 878-879: `rc = 1`, then its own KeyboardInterrupt; 882 keeps
            // the stopping line unsaid.
            next.rc = BOOT_ERROR_RC;
            next.phase = Phase::Stopping;
            act.set(Act::START_STOP);
        }
        (Phase::Stopping, StopEvent::Int | StopEvent::Term) if raises => {
            // 888-894: kill the engines, abandon `router.stop()`, go on to
            // `httpd.shutdown()`.
            act.set(Act::FORCE);
            act.set(Act::OPEN_DRAIN);
            next.phase = Phase::Draining;
        }
        (Phase::Stopping, StopEvent::StopOk | StopEvent::StopErr) => {
            act.set(Act::OPEN_DRAIN);
            next.phase = Phase::Draining;
        }
        (Phase::Stopping, StopEvent::StopClosed | StopEvent::StopPanicked) => {
            next.rc = next.rc.max(1);
            act.set(Act::OPEN_DRAIN);
            next.phase = Phase::Draining;
        }
        (Phase::Stopping, StopEvent::StopBusy) => act.set(Act::REFILE),
        (Phase::Draining, StopEvent::Int | StopEvent::Term) if raises => {
            // 888-894: kill the engines, abandon the drain, go on to the end.
            act.set(Act::FORCE);
            next.phase = Phase::Done;
        }
        (Phase::Draining, StopEvent::DrainTimedOut) => next.phase = Phase::Done,
        // An ignored TERM, an abandoned stop's late end, a timer of a phase
        // already left: nothing happens.
        _ => {}
    }
    // The drain waits on the HTTP server; one that already ended has
    // nothing left to drain.
    if next.phase == Phase::Draining && next.served_ended {
        next.phase = Phase::Done;
    }
    (next, act)
}

/// Step l: the stop (`serve/server.py:847-909 @ basalt 0db0a4faa`), the
/// executor of [`stop_step`]. It turns `first` and then every select arm into
/// a [`StopEvent`], steps the machine and carries out the [`Act`]:
///
/// - the router stop runs as a spawned task from the `stop` FACTORY (a refused
///   Stop is filed again from a fresh future); HTTP keeps serving through it;
/// - the drain gate opens only when the machine says so (the stop ended, or
///   a force abandoned it), and its bound starts then;
/// - `force` is the Python's `proc.kill()` of every engine (891-894), in
///   production [`kill_engine_children`], injectable so tests count calls
///   without signalling anything; it answers whether a kill took effect;
/// - at `Done`, the reap pass ([`final_reap`], 897-899) runs on every stop,
///   and the machine's rc is returned.
async fn stop_after_first<S, F, St, Fr>(
    mut stop: F,
    mut sigint: Signal,
    mut sigterm: Signal,
    drain_tx: tokio::sync::watch::Sender<bool>,
    first: First,
    mut served: std::pin::Pin<&mut S>,
    force: Fr,
) -> u8
where
    S: Future<Output = Result<(), std::io::Error>>,
    F: FnMut() -> St,
    St: Future<Output = Result<(), RouterError>> + Send + 'static,
    Fr: Fn() -> bool,
{
    let mut event = Some(first_event(first));
    let mut state = StopState::start();
    let mut stop_task: Option<tokio::task::JoinHandle<Result<(), RouterError>>> = None;
    let boot_timer = tokio::time::sleep(BOOT_ERROR_WAIT);
    tokio::pin!(boot_timer);
    let refile_timer = tokio::time::sleep(STOP_FILING_RETRY);
    tokio::pin!(refile_timer);
    let mut refile_armed = false;
    let mut refile_fired = false;
    let drain_timer = tokio::time::sleep(DRAIN_GRACE);
    tokio::pin!(drain_timer);
    loop {
        if let Some(happened) = event.take() {
            let (next, act) = stop_step(state, happened);
            let now = tokio::time::Instant::now();
            log_act(act);
            if act.has(Act::BOOT_WAIT) {
                boot_timer.as_mut().reset(now + BOOT_ERROR_WAIT);
            }
            if act.has(Act::START_STOP) {
                stop_task = Some(tokio::spawn(stop()));
            }
            if act.has(Act::REFILE) {
                refile_armed = true;
                refile_timer.as_mut().reset(now + STOP_FILING_RETRY);
            }
            if act.has(Act::FORCE) {
                force();
            }
            if act.has(Act::OPEN_DRAIN) {
                // The router stop is over or abandoned: an abandoned task runs
                // on detached and ends with the runtime.
                stop_task = None;
                refile_armed = false;
                drain_tx.send_replace(true);
                drain_timer.as_mut().reset(drain_deadline(now));
            }
            state = next;
            if state.phase == Phase::Done {
                final_reap(&force);
                let _ = flowtilla_engine::process::reaper::sweep_until_clear(
                    &flowtilla_engine::process::reaper::Scope::All,
                    EXIT_SWEEP_BOUND,
                );
                return state.rc;
            }
        }
        let stopping = state.phase == Phase::Stopping;
        let draining = state.phase == Phase::Draining;
        let boot_waiting = state.phase == Phase::BootWait;
        let served_open = !state.served_ended;
        tokio::select! {
            biased;
            _ = sigint.recv() => event = Some(StopEvent::Int),
            _ = sigterm.recv() => event = Some(StopEvent::Term),
            () = boot_timer.as_mut(), if boot_waiting => {
                tracing::info!("the failed start-up wait is over: the stop runs with exit code {BOOT_ERROR_RC}");
                event = Some(StopEvent::BootWaitOver);
            }
            outcome = async {
                match stop_task.as_mut() {
                    Some(task) => task.await,
                    None => std::future::pending().await,
                }
            }, if stopping && stop_task.is_some() => {
                event = Some(stop_event_of(outcome));
            }
            () = refile_timer.as_mut(), if stopping && refile_armed => refile_fired = true,
            ended = served.as_mut(), if served_open => event = Some(served_event(ended)),
            () = drain_timer.as_mut(), if draining => {
                tracing::warn!(
                    "the HTTP drain overran the {} s bound: leaving with the connections it holds",
                    DRAIN_GRACE.as_secs()
                );
                event = Some(StopEvent::DrainTimedOut);
            }
        }
        if refile_fired {
            refile_fired = false;
            refile_armed = false;
            stop_task = Some(tokio::spawn(stop()));
        }
        if matches!(
            event,
            Some(
                StopEvent::StopOk
                    | StopEvent::StopBusy
                    | StopEvent::StopClosed
                    | StopEvent::StopErr
                    | StopEvent::StopPanicked
            )
        ) {
            stop_task = None;
        }
    }
}

/// The first event of the stop machine: how the wait for the first stop
/// ended.
fn first_event(first: First) -> StopEvent {
    match first {
        First::Interrupt => StopEvent::Int,
        First::Terminate => StopEvent::Term,
        First::Ended(ended) => served_event(ended),
        First::BootFailed => StopEvent::BootFailed,
        First::Fatal => StopEvent::Fatal,
    }
}

/// The HTTP server's end as a stop event, with its log line: an error end
/// is `ServedFailed` (rc 1), a clean one `ServedEnded`.
fn served_event(ended: Result<(), std::io::Error>) -> StopEvent {
    match ended {
        Ok(()) => StopEvent::ServedEnded,
        Err(err) => {
            tracing::error!("the HTTP server ended ({err}): exit code 1");
            StopEvent::ServedFailed
        }
    }
}

/// The router stop task's end as a stop event, with its log line.
fn stop_event_of(outcome: Result<Result<(), RouterError>, tokio::task::JoinError>) -> StopEvent {
    match outcome {
        Ok(Ok(())) => StopEvent::StopOk,
        Ok(Err(RouterError::Busy)) => StopEvent::StopBusy,
        Ok(Err(RouterError::Closed)) => {
            tracing::warn!("the router stop ended Closed: its filing cannot be proven, exit code 1");
            StopEvent::StopClosed
        }
        Ok(Err(err)) => {
            tracing::warn!("the router did not stop cleanly ({err})");
            StopEvent::StopErr
        }
        Err(err) => {
            tracing::warn!("the router stop task ended ({err}): exit code 1");
            StopEvent::StopPanicked
        }
    }
}

/// The log lines of one step's [`Act`].
fn log_act(act: Act) {
    if act.has(Act::STOPPING_LINE) {
        tracing::info!("stopping (Ctrl+C again to force)");
    }
    if act.has(Act::IGNORED) {
        tracing::info!("SIGTERM ignored: the stop runs on (`serve/server.py:859 @ basalt 0db0a4faa`)");
    }
    if act.has(Act::REFILE) {
        tracing::warn!(
            "the router refused the Stop: re-filing it in {} ms",
            STOP_FILING_RETRY.as_millis()
        );
    }
    if act.has(Act::FORCE) {
        tracing::warn!(
            "a signal during the stop: the engine processes are SIGKILLed and the current closer is abandoned"
        );
    }
}

/// The Python's `lifeline.reap()` after the closers (`serve/server.py:897-899
/// @ basalt 0db0a4faa`), on EVERY stop, forced or not: the kill pass once
/// more, logging the Python's line only when a kill took effect.
fn final_reap(force: &impl Fn() -> bool) {
    if force() {
        tracing::warn!("an engine was still running and was ended (`serve/server.py:898-899 @ basalt 0db0a4faa`)");
    }
}

/// The factory of the router stop futures `stop_after_first` files: every
/// future is one `RouterHandle::stop` call - it answers with the final
/// `Core`, of which the stop keeps no use, only the error speaks - so a
/// refused one (the queue full, the Stop unfiled) is replaced by a fresh
/// filing over the handle the factory holds.
fn stop_factory(
    handle: RouterHandle,
) -> impl FnMut() -> std::pin::Pin<Box<dyn Future<Output = Result<(), RouterError>> + Send + 'static>> {
    move || {
        let handle = handle.clone();
        Box::pin(async move { handle.stop().await.map(|_core| ()) })
    }
}

/// The production `force` of the stop (the `force` hook of
/// [`stop_after_first`]): the Python's close loop killing every engine it
/// holds (`serve/server.py:891-894 @ basalt 0db0a4faa`: `proc.kill()`) and
/// its `lifeline.reap()` (897-899). The Python kills through the `Popen`
/// handles it holds; those handles sit inside the backends here, out of
/// reach of `main`, so LC5-F1 (integrator decision 2026-12-10) gives the
/// pass the engines through the registry instead of the `/proc` guess:
/// [`flowtilla_engine::process::registry::kill_all`] ends exactly the
/// engines the supervisor spawned - a reparented or daemonized worker is
/// never missed (its leader's registry entry carries the tree), and a
/// non-engine child in its own group is never killed (it registered
/// nothing). The report's counts are logged; the answer is whether a kill
/// TOOK EFFECT - an engine already gone or refused counts for nothing. When
/// the registry's owner thread is unreachable the registry falls back to
/// this server's direct children that lead their own process group (rule 5)
/// and says so in the report. This does NOT rely on the spawn's
/// `setpriv --pdeathsig` prefix: pdeathsig fires when the SPAWNING THREAD
/// exits, so it is a backstop alone.
fn kill_engine_children() -> bool {
    let report = flowtilla_engine::process::registry::kill_all(FORCE_KILL_BOUND);
    tracing::warn!(
        "the forced stop ended {} of the {} registered engine(s), {} pid(s) refused: {:?} \
         (`serve/server.py:891-899 @ basalt 0db0a4faa`)",
        report.killed,
        report.engines,
        report.refused.len(),
        report.refused
    );
    report.killed > 0
}

/// The drain bound's deadline once the router stop has ended at
/// `stop_ended_at`: the full `DRAIN_GRACE` from that moment - never from
/// the first signal, where the bound's `Sleep` was created.
fn drain_deadline(stop_ended_at: tokio::time::Instant) -> tokio::time::Instant {
    stop_ended_at + DRAIN_GRACE
}

/// Step f: the `--config` file and the merged per-model settings, the two
/// refusals carrying the Python's `--config` word
/// (`serve/server.py:603-605 @ basalt 0db0a4faa`) as the line to print.
///
/// # Errors
///
/// The refusal line.
fn read_models(cli: &Cli, config_path: &Path, card_count: u32) -> Result<(LoadedConfig, Vec<ModelSettings>), String> {
    let loaded = load_config_file_with_profiles(config_path, card_count).map_err(|err| format!("--config: {err}"))?;
    let settings = model_settings(&loaded.file, cli).map_err(|err| format!("--config: {err}"))?;
    // Once per top-level model (not per placement variant): `merge_once`
    // has no tracing and no model name, so it records the fact on the
    // settings and this caller, which has both, logs it.
    for (i, setting) in settings.iter().enumerate() {
        if let Some((kept, ignored)) = &setting.engine_bin_cli_ignored {
            let name = loaded.models.get(i).map_or("model", |model| model.name.as_str());
            tracing::info!(model = %name, kept = %kept, ignored = %ignored, "engine-bin from the config file wins over the command line");
        }
    }
    Ok((loaded, settings))
}

/// The model's main card: `--gpu` is a number or a list whose first entry is
/// the main card (`serve/config.py:776 @ basalt 0db0a4faa`), so `1,2` is card
/// 1. 0 when the settings give no `--gpu` or its first item is not a number.
#[must_use]
fn first_card(settings: Option<&ModelSettings>) -> u32 {
    settings
        .and_then(|model| model.values("--gpu").into_iter().next())
        .and_then(|word| word.split(',').next())
        .and_then(|item| item.trim().parse::<u32>().ok())
        .unwrap_or(0)
}

/// `multi`, the Python's own (`basalt @ 0db0a4faa, serve/server.py:607`
/// `multi = len(settings) > 1`): more than one configured model, or - `PL1b`,
/// the `:773` `multi or len(configs) > 1` share - more than one EXPANDED
/// placement of one model (an `any`/`all` shape expands to several, so the
/// count is the placements' own, not the config's written list).
fn config_multi(settings: &[ModelSettings]) -> bool {
    settings.len() > 1 || settings.iter().any(|model| model.placements.len() > 1)
}

/// The one-time CUDA checkpoint driver init (dlopen + `cuInit(0)`) on a
/// blocking thread at boot (CC1 review MEDIUM 2): `capabilities()` is
/// synchronous and the routes ask it, so no capability query, sleep or wake
/// ever pays the init on the async executor afterwards. The answer is the
/// start-up announce's `can_sleep` (CC1 sleep slice B): the Python's
/// `start_idle_sleep` warns instead of announcing when `engine.can_sleep()` is
/// false (`serve/service.py:968-972 @ basalt 0db0a4faa`), and a failed init
/// answers as unavailable, the driver's own `available()` false.
async fn warm_checkpoint_driver() -> bool {
    match tokio::task::spawn_blocking(flowtilla_engine::basalt::suspend_cuda::warm).await {
        Ok(true) => {
            tracing::debug!("the CUDA checkpoint driver initialized at boot");
            true
        }
        Ok(false) => {
            tracing::debug!("no CUDA checkpoint driver here: engines unload instead of sleeping");
            false
        }
        Err(err) => {
            tracing::warn!("the CUDA checkpoint driver init could not run: {err}");
            false
        }
    }
}

/// The start-up idle-sleep lines (CC1 sleep slice B): the Python's
/// shared-sleep line (`serve/server.py:751-755 @ basalt 0db0a4faa` +
/// `serve/config.py:498-503`) and the per-model announce or the
/// driver-unavailable warning (`serve/service.py:965-974`'s `start_idle_sleep`,
/// reached at `serve/server.py:804`) - one per booked model that passed its
/// checks, as `tracing` events without the `[server]` prefix (docs/design.md
/// line 87). The lines' own shape is [`flowtilla_server::startup::idle_announce`]'s.
fn announce_idle_sleep(
    booked: &[Booked],
    failures: &[Option<String>],
    settings: &[ModelSettings],
    driver_available: bool,
) {
    let multi = settings.len() > 1;
    let idle_models: Vec<startup::IdleModel> = booked
        .iter()
        .zip(failures)
        .map(|(entry, failure)| {
            let model = settings.get(entry.index);
            startup::IdleModel {
                name: multi.then(|| model.map_or_else(|| "basalt".to_string(), idle_announce_name)),
                idle_sleep: model.and_then(ModelSettings::idle_sleep),
                idle_unload: model.and_then(ModelSettings::idle_unload),
                passed: failure.is_none(),
            }
        })
        .collect();
    for line in startup::idle_announce(&idle_models, driver_available) {
        match line {
            startup::IdleLine::Info(text) => tracing::info!("{text}"),
            startup::IdleLine::Warn(text) => tracing::warn!("{text}"),
        }
    }
}

/// The name the idle-sleep announce names a model by (Python's `s.model`,
/// `serve/server.py:311-313, 500 @ basalt 0db0a4faa`): the alias when the
/// merged words carry a non-blank one, else the model file's name, else
/// `basalt` - the `model_name` default `serve/server.py:500` gives a Service
/// with neither. The blank-alias check trims, as `flowtilla-config`'s
/// `model_name` (the `/v1/models` name) does: a whitespace alias names nothing.
fn idle_announce_name(model: &ModelSettings) -> String {
    if let Some(alias) = model.alias() {
        if !alias.trim().is_empty() {
            return alias.to_string();
        }
    }
    model
        .path
        .as_deref()
        .map(std::path::Path::new)
        .and_then(std::path::Path::file_name)
        .map_or_else(|| "basalt".to_string(), |name| name.to_string_lossy().into_owned())
}

/// Step g, first half: the router's books that read SETTINGS alone, in the
/// file's order - the cold model on its first `--gpu` card, its full launch
/// spec, and the `/v1/models` row. The books are STAGED
/// ([`Setup::stage_model`]): the model stands in `core.staged`, outside the
/// core's books, until the registry's `ready` installs it at READY
/// (`serve/router.py` 699-713 @ basalt 0db0a4faa). Nothing here can fail per
/// model: a refusal of the config as a whole is the Python's own whole-start
/// `give_up` (`PL1b` books every entry's placements here).
///
/// Python: the `check_placements` + `build_model` half of
/// `serve/server.py:765-776 @ basalt 0db0a4faa` that reads the settings and
/// nothing of the engine.
/// The image-source start-up checks (`MV1b` slice 1), in the Python's order
/// (`serve/server.py:628-635`): the vision gate first - image options with every
/// model's vision off are a refused start - then the operator policy, checked
/// entry by entry (`image_sources_of`: the directories real and existing, the
/// hosts parsed, the duplicates out). `Err` is the refusal line the Python's
/// `fail()` prints.
fn image_source_setup(settings: &[ModelSettings]) -> Result<flowtilla_engine::media::ImageSources, String> {
    media::reject_image_options_without_vision(settings)?;
    let Some(first) = settings.first() else {
        return Ok(flowtilla_engine::media::ImageSources::default());
    };
    media::image_sources_of(&first.image_url_host(), &first.image_dir(), first.image_remote_only())
}

fn book_settings(
    setup: &mut Setup,
    cfg: &mut ServerConfig,
    loaded: &LoadedConfig,
    settings: &[ModelSettings],
) -> Result<Vec<Booked>, String> {
    let multi = config_multi(settings);
    let mut booked = Vec::with_capacity(loaded.models.len());
    for (index, spec) in loaded.models.iter().enumerate() {
        // `PL1b`: one router placement per variant of the entry - the config's
        // own expansion (an `any`/`all` shape one placement per card it stands
        // for, a gpu-mode split one placement over several; the booked state
        // does not carry `from_shape` - a followup) - and the model booked with
        // those placement ids, each with the variant's own launch spec (Python
        // books one Service per placement, `basalt @ 0db0a4faa,
        // serve/server.py:765-776`).
        let model_settings = settings.get(index);
        let placement_ids = book_placements(setup, model_settings);
        let card = booked_card(model_settings);
        let (model, replica) = setup.stage_model(&spec.name, card, placement_ids.clone());
        if let Some(mib) = model_settings.and_then(ModelSettings::vram_budget_mib) {
            setup.vram_budget(model, mib);
        }
        // The model-wide spec carries the vision the launch ends with: the
        // merged words' mode, an explicit `"off"` where the lazy drop took it
        // (`PL1b` - the engine reads the spec's mode first, `basalt/argv.rs`'s
        // `launch`, so a dropped sidecar never reaches a command line).
        let mut wide = LaunchSpec::from_model_spec(spec);
        append_kv_pool(&mut wide, model_settings);
        wide.vision = launched_vision(
            vision_word_of(spec, model_settings),
            model_settings.is_some_and(ModelSettings::lazy),
            multi,
        );
        setup.launch_spec(model, wide);
        book_placement_specs(setup, model, spec, model_settings, &placement_ids, multi);
        cfg.models.push((model, spec.name.clone()));
        let pack_sampling = pack_sampling_of(spec);
        if let Some(model_settings) = model_settings {
            let defaults = startup::chat_defaults(model_settings, pack_sampling.as_ref())
                .map_err(|err| format!("--config: model {}: {err}", spec.name))?;
            let merged = startup::sampling_defaults_map(model_settings, pack_sampling.as_ref())
                .map_err(|err| format!("--config: model {}: {err}", spec.name))?;
            cfg.chat_defaults.insert(model, defaults);
            cfg.sampling_defaults.insert(model, merged);
            // MV1b slice 1: the model's `--video-max-tokens` budget, for the
            // routes to pass on its requests (`ServerConfig::video_max_tokens`).
            // The Python reads the option per model at the Service's build
            // (`serve/server.py:503`); the resolution after it (the dialect's
            // budget, then the 8192 default) belongs to the media path. A bad
            // value refuses the start, as the Python's argparse type refuses
            // it at parse (`MV1b` slice 2).
            if let Some(video_max_tokens) = model_settings.video_max_tokens()? {
                cfg.video_max_tokens.insert(model, video_max_tokens);
            }
        }
        booked.push(Booked {
            index,
            model,
            replica,
            placements: placement_ids,
        });
    }
    Ok(booked)
}

/// `PL1b`: register one router placement per variant of the entry, as the
/// config's own expansion left them, and answer their ids in the entry's
/// order of preference. A placement is BOOKED on
/// [`startup::placement_folded_cards`]'s cards - its own with the encoder card
/// its variant's merged `--vision` names folded in (the entry's or the command
/// line's standing where the placement writes none); one that names no card
/// gives `None` - unknown, so conflicting with everything, encoder card or
/// not, the way the books read a cardless placement.
fn book_placements(setup: &mut Setup, model: Option<&ModelSettings>) -> Vec<PlacementId> {
    let Some(model) = model else {
        return Vec::new();
    };
    model
        .placements
        .iter()
        .zip(&model.variants)
        .map(|(one, variant)| {
            let cards = startup::placement_folded_cards(one, variant);
            let cards = if cards.is_empty() {
                None
            } else {
                Some(cards.iter().copied().collect())
            };
            setup.placement(one.group, cards, one.gpu_mode)
        })
        .collect()
}

/// The staged model's main card: the first placement's main card where the
/// entry carries placements - Python books the model off its FIRST placement's
/// checked cfg (`basalt @ 0db0a4faa, serve/server.py:743`:
/// `cfgs[i] = (made.get(i) or [None])[0]`) - and the entry's first `--gpu`
/// card otherwise.
fn booked_card(model: Option<&ModelSettings>) -> u32 {
    model
        .and_then(|m| m.placements.first())
        .and_then(|one| one.cards.first())
        .copied()
        .unwrap_or_else(|| first_card(model))
}

/// `PL1b`: hand the router every placement's own launch spec
/// ([`Setup::placement_launch_spec`]), the variants aligning with the
/// placements one per one (`flowtilla_config::cli::model_settings` books one
/// argument set per placement).
fn book_placement_specs(
    setup: &mut Setup,
    model: ModelId,
    spec: &ModelSpec,
    model_settings: Option<&ModelSettings>,
    placement_ids: &[PlacementId],
    multi: bool,
) {
    let Some(model_settings) = model_settings else {
        return;
    };
    for ((id, one), variant) in placement_ids
        .iter()
        .zip(&model_settings.placements)
        .zip(&model_settings.variants)
    {
        setup.placement_launch_spec(model, *id, placement_launch(spec, one, variant, multi));
    }
}

/// One placement's launch spec (`PL1b`): the variant's cards, gpu-mode and
/// shares off its own checked settings, and the vision its merged words end
/// with - the entry's own `--vision` standing where the placement writes
/// none, the last word winning as the engine reads them (`basalt @ 0db0a4faa,
/// serve/server.py:444-449`) - as an EXPLICIT mode, `"off"` where the lazy
/// single-model drop took it or no mode was written at all (Python builds the
/// variant with the default off, `serve/server.py:443`, so a placement never
/// inherits the model-wide or front placement's vision through the engine's
/// fallback) - plus the rest of the entry's spec: the pack, the engine words,
/// the router's flags.
fn placement_launch(spec: &ModelSpec, one: &Placement, variant: &ModelSettings, multi: bool) -> LaunchSpec {
    let mut launch = LaunchSpec::from_model_spec(spec).with_cards(one.cards.clone());
    append_kv_pool(&mut launch, Some(variant));
    launch.gpu_mode = one.gpu_mode.map(gpu_mode_word);
    launch.shares = one.gpu_share.clone().unwrap_or_default();
    launch.vision =
        Some(launched_vision(variant.get("--vision"), variant.lazy(), multi).unwrap_or_else(|| "off".to_string()));
    launch
}

/// Append the kv-pool floor the config validated to `launch`'s engine
/// words. It is a model option, so the entry's engine words do not carry
/// it. The command line's `--kv-pool` wins
/// over the entry's (`cli_words` over `file_words`); a spec that already
/// carries `--kv-pool` keeps its own. `--vram-budget-mib` is a server
/// setting, never an engine word, and is not read here.
fn append_kv_pool(launch: &mut LaunchSpec, settings: Option<&ModelSettings>) {
    let Some(settings) = settings else {
        return;
    };
    let Some(value) = flowtilla_config::schema::flag_value(&settings.cli_words, "--kv-pool")
        .or_else(|| flowtilla_config::schema::flag_value(&settings.file_words, "--kv-pool"))
    else {
        return;
    };
    if launch.engine_words.iter().any(|word| word == "--kv-pool") {
        return;
    }
    launch.engine_words.push("--kv-pool".to_string());
    launch.engine_words.push(value.to_string());
}

/// The gpu-mode as the engine's word, the text [`LaunchSpec::gpu_mode`]
/// carries and the engine's own card check reads.
fn gpu_mode_word(mode: GpuMode) -> String {
    match mode {
        GpuMode::Peer => "peer".to_string(),
        GpuMode::Split => "split".to_string(),
        GpuMode::Tensor => "tensor".to_string(),
        GpuMode::Pool => "pool".to_string(),
    }
}

/// The `--vision` mode text the model-wide spec carries: the merged words'
/// last `--vision` (the command line's over the entry's), the entry's own
/// where no merged settings stand - [`vision_of`]'s own rule, as text.
fn vision_word_of<'a>(spec: &'a ModelSpec, model: Option<&'a ModelSettings>) -> Option<&'a str> {
    match model {
        Some(model) => model.get("--vision"),
        None => spec.launch.vision.as_deref(),
    }
}

/// The vision a launch spec carries (`PL1b`): the mode text where the engine
/// launches with vision, an explicit `"off"` where the lazy single-model drop
/// took it, and `None` only where no mode was written at all. Python's
/// `drop_sidecar_vision` (serve/server.py:369-375 @ basalt 0db0a4faa) mutates
/// the cfg before `build_model` reads it at :441-442, so a spec the router
/// launches with never carries a dropped sidecar - and it must SAY so: the
/// engine reads the spec's mode first, and its `None` means "no mode, fall
/// back to the model-wide options", which would relaunch the dropped
/// sidecar's mode from the entry's top-level words. Pure: the ONE warning
/// stays in [`basalt_vision`].
fn launched_vision(mode: Option<&str>, lazy: bool, multi: bool) -> Option<String> {
    let (_, dropped) = lazy_vision(launch_vision(mode), lazy, multi);
    if dropped {
        Some("off".to_string())
    } else {
        mode.map(str::to_string)
    }
}

/// The pack's `general.sampling.*` metadata - the FIRST side of the per-model
/// sampling merge (`basalt @ 0db0a4faa, serve/server.py:440`, which merges the
/// pack's own sampling metadata with the launch words), read off the pack
/// itself (`serve/engine/modelfile.py:56-59` and `:109`). Only a Basalt pack
/// carries it. This reads the pack's meta and tokenizer sections a SECOND time
/// (`basalt_backend` opens the pack for the dialect and the kit); sharing that
/// one read is a followup (lane A's PK2). An unreadable pack gives `None` HERE
/// on purpose: the per-model check that builds the backend refuses that model
/// by name, and a start survives one refused model, which a whole-start error
/// from the booking would not. No silent wrong default survives that `None`: a
/// pack that does not open here does not open in `basalt_backend`'s own
/// `pack_info` call either, and that refuses the model by name.
fn pack_sampling_of(spec: &ModelSpec) -> Option<serde_json::Map<String, serde_json::Value>> {
    if !matches!(spec.backend, BackendKind::Basalt) {
        return None;
    }
    let pack = Pack::open(Path::new(&spec.entry.path)).ok()?;
    Some(pack_info(&pack, None).ok()?.sampling)
}

/// The start-up registry and its slot reports, H8 (lane E): one
/// `(index, name)` pair per booked model, in the config's order, the name the
/// SLOT carries - the `startup::slot_entries` entry of the MERGED settings,
/// which the config file's own reading can differ from (a whitespace alias
/// counts as empty there and stands as written here). The pairing is CHECKED:
/// the two lists are the same config's readings, and an unchecked `zip` would
/// silently drop slots, so a length mismatch is the whole start's give-up -
/// the give-up line, then `None`, which the caller turns into the rc 2
/// abort, the same whole-start give-up the books' refusal takes.
fn startup_registry(
    setup: &mut Setup,
    booked: &[Booked],
    settings: &[ModelSettings],
) -> Option<(Registry, Vec<(usize, String)>)> {
    let entries = startup::slot_entries(settings);
    if booked.len() != entries.len() {
        let why = format!(
            "the booked models ({}) and the start-up slots ({}) differ in count",
            booked.len(),
            entries.len()
        );
        tracing::error!("{}", startup::give_up_line(&why));
        return None;
    }
    let slots: Vec<(usize, String)> = booked
        .iter()
        .zip(entries.iter())
        .map(|(entry, slot)| (entry.index, slot.name.clone()))
        .collect();
    let registry = setup.startup_for(booked.iter().zip(entries).map(|(entry, slot)| (entry.model, slot)));
    Some((registry, slots))
}

/// One configured model as [`book_settings`] left it: its place in the config's
/// order and the ids the router's books hold it under. The registration pass
/// reports by [`Booked::index`] - the slot's position, which is the config's
/// order (`serve/server.py:681-684 @ basalt 0db0a4faa`) - and names the model
/// with the SLOT's own name (H8: the `startup::slot_entries` entry for that
/// index, never the config file's reading of it); the start-up registry's
/// slots carry [`Booked::model`].
struct Booked {
    /// The model's place in the config's order, which is its slot's index.
    index: usize,
    /// The staged model's own id, which the start-up registry's slot carries.
    model: ModelId,
    /// The id of its one resident replica, which the backend is keyed by.
    replica: ReplicaId,
    /// The ids of the entry's placements, in the config's order of preference
    /// (`PL1b`), empty for an entry without "placements". The start-up wiring
    /// books them and no reader stands yet, so the allow stands until a report
    /// reads them.
    #[allow(dead_code)]
    placements: Vec<PlacementId>,
}

/// One checked model's backend, the `/props` caps its render carries (lane E's
/// DeepSeek hook; empty where the dialect's caps are not ported) and the
/// `/props` `chat_template` its render answers (ENGINE-FACTS P3: Python's
/// `svc.template.source`, [`flowtilla_engine::family::Renderer::source`] - the named encoder's source,
/// a Jinja render's own template text, or empty where the render is none or the
/// engine is the generic adapter) - and, since `MV1b` slice 1, the two start-up
/// facts the route's media check reads: whether the model's dialect reads video
/// (Python `self.dialect.video_pad` non-empty, `serve/service.py` 1451-1452)
/// and the engine's `VIDEO ` line watch (Python `vision.video_state()`,
/// `serve/service.py` 1443, 1467), each `None` for an engine that carries no
/// such fact (the generic adapter).
struct CheckedBackend {
    backend: Arc<dyn ReplicaBackend>,
    caps: serde_json::Map<String, serde_json::Value>,
    template_source: String,
    reads_video: Option<bool>,
    video: Option<tokio::sync::watch::Receiver<Option<String>>>,
    /// The model's [`ModelText`] port (B2): what `/tokenize`, `/detokenize`,
    /// `/apply-template` and `/v1/messages/count_tokens` read. `Some` for a
    /// Basalt model - the pack's leaked tokenizer and its render, the SAME two
    /// pieces the backend above carries - and `None` for the generic adapter,
    /// which has no Basalt pack and no tokenizer of its own (its models keep
    /// answering the port-less 503).
    text: Option<Arc<dyn ModelText>>,
    /// EU8: whether the model's engine flags were read at start-up -
    /// `Some(true)` checked against `--list-flags`, `Some(false)` started
    /// unchecked, `None` for engines with no binary.
    flags_checked: Option<bool>,
    /// EU8: the `--list-flags` set the built backend was handed (read back
    /// from it, so a `None` passed to `BasaltBackend::new` shows here).
    known: Option<std::collections::BTreeSet<String>>,
}

/// The parked-footprint reader every Basalt engine gets (CC1 sleep slice A):
/// the hw crate's process-by-GPU footprint - Python's `vram.process_by_gpu`,
/// `serve/util/vram.py:55-67`, measured at sleep (`serve/engine/process.py:798`).
/// The engine crate may not read the hardware (integrator decision 3 of
/// `logs/briefs/DESIGN-la4.md`), so the server hands the reader in as a closure
/// over the machine's reader. The checkpoint driver beside it - `basalt_backend`
/// installs `suspend_cuda`'s `Driver` with `with_driver` - is the real one.
fn parked_footprint_reader(hardware: &Arc<dyn Hardware>) -> Arc<dyn Fn(u32) -> Vec<(u32, u64)> + Send + Sync> {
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
fn check_model(
    spec: &ModelSpec,
    model: Option<&ModelSettings>,
    log_dir: &Path,
    replica: ReplicaId,
    multi: bool,
    hardware: &Arc<dyn Hardware>,
    probe: &mut ProbeCtx,
) -> Result<CheckedBackend, String> {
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
            CheckedBackend {
                backend: Arc::new(backend) as Arc<dyn ReplicaBackend>,
                caps: serde_json::Map::new(),
                template_source: String::new(),
                reads_video: None,
                video: None,
                // B2: the generic adapter has no Basalt pack and no tokenizer
                // of its own, so its models keep the port-less 503.
                text: None,
                flags_checked: None,
                known: None,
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
struct ProbeCtx {
    cache: BTreeMap<String, FlagProbe>,
    timeout: Duration,
    config_path: PathBuf,
}

impl ProbeCtx {
    fn new(config_path: PathBuf, timeout: Duration) -> Self {
        Self {
            cache: BTreeMap::new(),
            timeout,
            config_path,
        }
    }

    fn production(config_path: &Path) -> Self {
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
type CheckedBooks = (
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
fn checked_books(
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

#[allow(clippy::too_many_lines)] // EU8's probe hand-off to check_model
fn checked_books_with_probe(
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
    // ENGINE-FACTS: each replica's live-facts watch, taken where its backend is
    // built - keyed per replica, so a pool's replicas keep their own. A model
    // whose checks fail has no backend and so no watch.
    let mut live = BTreeMap::new();
    // ENGINE-FACTS P2: the models whose `--fit-max-tokens` is on - a per-model
    // switch (`basalt @ 0db0a4faa serve/config.py:785-786`) the Python carries to
    // `Service.fit_max_tokens` at `serve/server.py:501`.
    let mut fit = std::collections::BTreeSet::new();
    // ENGINE-FACTS P3a-2a: each Basalt model's vision fact - "vision is not
    // None" AFTER the lazy single-model sidecar drop (`basalt @ 0db0a4faa
    // serve/server.py 369-375, 438-453, 441-442; serve/service.py 1507-1508`:
    // `drop_sidecar_vision` drops a sidecar's vision for a lazy SINGLE model,
    // `dynamic` staying on, and `_check_images` refuses images when
    // `self.vision is None`). A model whose checks failed has no backend and
    // so no entry; other engines (OpenAiChild) get NO entry in this map, and
    // their static facts carry NO vision record either (booked_facts answers
    // `vision: None` for them), so `EngineFacts::vision` stays `None` for a
    // generic model: the route's media check skips and the engine answers on
    // its own, exactly as it did before the static facts (ENGINE-FACTS P3's
    // regression guard - the fill must not turn "no record" into a known-off
    // `Some(false)`). "Not wired" (None) stands for every model Flowtilla wires
    // no vision of its own.
    let mut vision = BTreeMap::new();
    let mut render_caps = BTreeMap::new();
    // MV1b slice 1: each Basalt model's "reads video" fact - the dialect's
    // `video_pad` non-empty (`serve/service.py` 1451-1452) - and each replica's
    // engine `VIDEO ` line watch (`serve/service.py` 1443, 1467), the two facts
    // the route's media check reads. A model whose checks failed has no backend
    // and so no entry; other engines (OpenAiChild) get NO entry in either map,
    // and their video reading stays "not wired" (None), as the vision fact's.
    let mut reads_video = BTreeMap::new();
    let mut video = BTreeMap::new();
    // ENGINE-FACTS P3: each checked model's static facts and the replica it
    // stands on, so the `of_model` closure below can overlay the replica's live
    // chain over them at read time.
    let mut statics: BTreeMap<flowtilla_router::api::ModelId, flowtilla_server::facts::Facts> = BTreeMap::new();
    let mut model_replica: BTreeMap<flowtilla_router::api::ModelId, ReplicaId> = BTreeMap::new();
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
            Ok(CheckedBackend {
                backend,
                caps,
                template_source,
                reads_video: model_reads_video,
                video: model_video,
                text: model_text,
                flags_checked,
                known: _known,
            }) => {
                if !caps.is_empty() {
                    render_caps.insert(entry.model, caps);
                }
                // B2: the model's text port, keyed by the booked model - the four
                // text routes (`/tokenize`, `/detokenize`, `/apply-template`,
                // `/v1/messages/count_tokens`) read it from `cfg.model_text`, and a
                // model whose checks failed has no backend and so no port either.
                model_text.map(|port| cfg.model_text.insert(entry.model, port));
                if let Some(watch) = backend.live_facts() {
                    live.insert(entry.replica, watch);
                }
                if let Some(model_reads_video) = model_reads_video {
                    reads_video.insert(entry.model, model_reads_video);
                }
                if let Some(model_video) = model_video {
                    video.insert(entry.replica, model_video);
                }
                // ENGINE-FACTS P3a-2a: the Basalt model's vision fact, the
                // value [`basalt_launch_vision`] answers AFTER the lazy drop
                // (`basalt @ 0db0a4faa serve/server.py 369-375, 438-453,
                // 441-442; serve/service.py 1507-1508`); an OpenAiChild model
                // gets no entry, its vision staying "not wired" (None). The
                // PURE helper, not [`basalt_vision`]: `check_model` above
                // already built this model's backend, and `basalt_vision`
                // inside `basalt_backend` is the ONE place that warns -
                // Python prints the drop's line once per model
                // (`serve/server.py:374`, called at 441-442) - so asking the
                // warning path again here would print it twice.
                if loaded.models[entry.index].backend == BackendKind::Basalt {
                    vision.insert(
                        entry.model,
                        basalt_launch_vision(&loaded.models[entry.index], settings.get(entry.index), multi).0
                            != Vision::Off,
                    );
                }
                // ENGINE-FACTS P3: the model's static facts, its vision the
                // vision map's own entry - a Basalt model's launch vision - and
                // `None` where the map holds none (the generic adapter: its
                // facts carry no vision record, so `EngineFacts::vision` stays
                // `None` and the media check skips, as before the static facts),
                // its sampling defaults the booking's own ordered map.
                statics.insert(
                    entry.model,
                    booked_facts(
                        &loaded.models[entry.index],
                        settings.get(entry.index),
                        &template_source,
                        cfg.sampling_defaults.get(&entry.model),
                        vision.get(&entry.model).copied(),
                        fit.contains(&entry.model),
                        flags_checked,
                    ),
                );
                model_replica.insert(entry.model, entry.replica);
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
    let live_reads = live.clone();
    cfg.engine_facts = flowtilla_server::facts::EngineFacts::from_table(live, fit)
        .with_vision(vision)
        .with_render_caps(render_caps)
        .with_reads_video(reads_video)
        .with_video(video)
        // MV1b slice 7: the model's replica, so the status routes - which hold
        // no request's grant - can read the model's engine `VIDEO ` line for
        // `video_on` (Python's `svc.video_on()`, `serve/service.py`
        // 1443-1445). Cloned before the `with_static` closure takes the map.
        .with_replicas(model_replica.clone())
        .with_static(move |model| {
            let mut facts = statics.get(&model)?.clone();
            if let Some(live) = model_replica
                .get(&model)
                .and_then(|replica| live_reads.get(replica))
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
fn basalt_backend(
    spec: &ModelSpec,
    model: Option<&ModelSettings>,
    log_dir: &Path,
    replica: u64,
    multi: bool,
    hardware: &Arc<dyn Hardware>,
    probe: &mut ProbeCtx,
) -> Result<CheckedBackend, String> {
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
    // 4. The dialect (`serve/server.py:495-498`): the pack's
    // `chat_template.jinja` when it has one (UTF-8), else `None` - the
    // Python falls back to its bundled template there (`serve/server.py:496-497`),
    // and `dialect_for` reads only the template's ending - with the pack's
    // architecture and chat protocol.
    let template = info
        .tokenizer
        .get("chat_template.jinja")
        .and_then(|bytes| std::str::from_utf8(bytes).ok());
    let dialect = dialect_for(info.arch.as_deref(), template, info.chat_protocol.as_deref())
        .map_err(|err| format!("--config: model {}: {err}", spec.name))?;
    // 4b. The Muse Glimmer in-engine vision check (basalt @ v0.10.0
    // `serve/engine/modelfile.py:125-131`, refused at `serve/server.py:303`),
    // called right here where the dialect is known. ONLY this dialect gets the
    // check: Python's `DeepSeek41` is in-engine too, but its check is not
    // ported, so its behaviour is unchanged.
    if dialect == DialectKind::MuseGlimmer {
        if let Err(msg) = museglimmer_vision_check(basalt_vision_word(spec, model), &info.meta) {
            return Err(format!("--config: model {}: {msg}", spec.name));
        }
    }
    // 5. The shaping kit, built ONCE per model here (PK2): the tokenizer is
    // the pack's `tokenizer/*` sections by file name
    // (`serve/server.py:419-434`), and the kit leaks the tokenizer once by
    // design (`basalt_kit::qwen4_shape_model`, `basalt_kit::qwen_shape_model`).
    // `--tokenizer` is no longer read for a Basalt model.
    let settings = kit_settings(model);
    // The kit's tokenizer rides out of the match too: LC5c's chat render
    // (`render_of`) reads the pack's messages with it.
    let (sinks, kit_tok) = match dialect {
        DialectKind::Qwen4 => {
            let kit = qwen4_shape_model(&info.tokenizer, settings)
                .map_err(|err| format!("--config: model {}: the pack's tokenizer: {err}", spec.name))?;
            let tok = kit.tok;
            (shaper_sinks(Arc::new(kit)), tok)
        }
        DialectKind::Qwen => {
            let kit = qwen_shape_model(&info.tokenizer, settings)
                .map_err(|err| format!("--config: model {}: the pack's tokenizer: {err}", spec.name))?;
            let tok = kit.tok;
            (shaper_sinks(Arc::new(kit)), tok)
        }
        // PK3b: the DeepSeek41 kit over MF2's `DeepseekParser` (the one
        // `basalt_kit::deepseek41_shape_model` builds); the chat render is
        // lane E's now: `render_of` answers the `DeepseekTemplate` render
        // for this dialect.
        DialectKind::DeepSeek41 => {
            let kit = deepseek41_shape_model(&info.tokenizer, settings)
                .map_err(|err| format!("--config: model {}: the pack's tokenizer: {err}", spec.name))?;
            let tok = kit.tok;
            (shaper_sinks(Arc::new(kit)), tok)
        }
        // P4: the Gemma4 kit over `Gemma4Parser` (the one
        // `basalt_kit::gemma4_shape_model` builds); the chat render is
        // `render_of`'s: the pack's own Jinja template behind the dialect's
        // `_Renderer`.
        DialectKind::Gemma4 => {
            let kit = gemma4_shape_model(&info.tokenizer, settings)
                .map_err(|err| format!("--config: model {}: the pack's tokenizer: {err}", spec.name))?;
            let tok = kit.tok;
            (shaper_sinks(Arc::new(kit)), tok)
        }
        // The MuseGlimmer kit over `GlimmerParser` (the one
        // `basalt_kit::museglimmer_shape_model` builds), built like the
        // DeepSeek41 arm above; the chat render is `render_of`'s now: it
        // answers the MuseGlimmer render over the pack's own template for this
        // dialect.
        DialectKind::MuseGlimmer => {
            let kit = museglimmer_shape_model(&info.tokenizer, settings)
                .map_err(|err| format!("--config: model {}: the pack's tokenizer: {err}", spec.name))?;
            let tok = kit.tok;
            (shaper_sinks(Arc::new(kit)), tok)
        }
    };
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
        "model {}: dialect {:?}, cache dir {}",
        spec.name,
        dialect,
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
    // 7. The backend and its served wrapper: the log name is the model's, the
    // inbox is the one `BasaltBackend::new` answered beside the backend, and
    // the sink maker is the kit for every request of this model.
    let (backend, inbox) = BasaltBackend::new(engine_bin, log_dir.to_path_buf(), spec.name.clone(), known, opts);
    // MV1b slice 1: the engine's `VIDEO ` line watch, taken before the backend
    // moves into its served wrapper (Python's `vision.video_state()` hold,
    // `serve/service.py` 1443, 1467); the start-up wiring hands it to the
    // facts table, whose media check answers the encoder's state per request.
    let video = backend.video_watch();
    // MV1b slice 1: whether the model's dialect reads video - the dialect's
    // `video_pad` non-empty (Python `self.dialect.video_pad`,
    // `serve/service.py` 1451-1452; `DialectKind::video_pad`'s port of the
    // family's attribute).
    let reads_video = Some(!dialect.video_pad().is_empty());
    // The chat render, by the pack's dialect. Python picks the dialect per model from the pack
    // (basalt @ 0db0a4faa serve/server.py 495-498: `dialect_for(arch, template, chat_protocol)`);
    // any other dialect, or a pack this cannot read, gets no render, so its message lists stay
    // refused until that dialect is ported.
    // B2: the render is leaked ONCE behind an `Arc` and SHARED - the served
    // backend renders with it (`ServedBasalt::with_render`) and the model's
    // [`ModelText`] port below reads the same one, so the tokenizer and the
    // template are never built twice for one model.
    let render = render_of(Path::new(&spec.entry.path), kit_tok).map(Arc::new);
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
    Ok(CheckedBackend {
        backend: Arc::new(served) as Arc<dyn ReplicaBackend>,
        caps,
        template_source,
        reads_video,
        video: Some(video),
        text: Some(text),
        flags_checked,
        known,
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
fn booked_facts(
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
fn configured_context(model: Option<&ModelSettings>) -> u64 {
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
fn basalt_launch_vision(spec: &ModelSpec, model: Option<&ModelSettings>, multi: bool) -> (Vision, bool) {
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
fn basalt_vision(spec: &ModelSpec, model: Option<&ModelSettings>, multi: bool) -> Vision {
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
fn grammar_on(model: Option<&ModelSettings>) -> bool {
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
fn kit_settings(model: Option<&ModelSettings>) -> KitSettings {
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
fn vision_of(model: Option<&ModelSettings>, entry: Option<&str>) -> Vision {
    match model {
        Some(settings) => launch_vision(settings.get("--vision")),
        None => launch_vision(entry),
    }
}

fn launch_vision(vision: Option<&str>) -> Vision {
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

/// Python's truth of a decoded JSON value, for
/// `(meta.get("gguf_kv") or {}).get(key)` - the same rule the pack reader's own
/// helper applies (`flowtilla-engine/src/basalt/pack/file.rs:186-196`, private
/// there, so repeated here): null, false, 0, "" , [] and {} are all falsy.
fn python_truthy(value: Option<&serde_json::Value>) -> bool {
    match value {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Bool(b)) => *b,
        Some(serde_json::Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(serde_json::Value::String(s)) => !s.is_empty(),
        Some(serde_json::Value::Array(a)) => !a.is_empty(),
        Some(serde_json::Value::Object(o)) => !o.is_empty(),
    }
}

/// The Muse Glimmer in-engine vision check (basalt @ v0.10.0
/// `serve/engine/modelfile.py:125-131`, refused at `serve/server.py:303`): the
/// dialect encodes images in the engine (`IN_ENGINE_VISION`), so a model that
/// asks for vision must ask for `dynamic`, and the pack must carry the encoder's
/// block count under `museglimmer_dialect::VISION_LAYERS_KEY` in its `gguf_kv`.
///
/// `mode` is the raw `--vision` word ([`basalt_vision_word`]); `None` or `"off"`
/// is Python's falsy `vision` (`serve/server.py:295-297`) and skips the check.
/// `meta` is the pack's whole `meta` section, read the way Python reads it:
/// `(meta.get("gguf_kv") or {}).get(key)` - a missing key, null, 0, false and ""
/// are all "no encoder". A `gguf_kv` that is truthy but not an object would be an
/// `AttributeError` in Python; [`pack_info`] refuses that pack first
/// (`flowtilla-engine/src/basalt/pack/file.rs:224-229`), so this answers the
/// "no encoder" msg for it.
///
/// Called ONLY for [`DialectKind::MuseGlimmer`]: Python's `DeepSeek41` is
/// in-engine too (`deepseek41_dialect::IN_ENGINE_VISION`), but its check is NOT
/// ported here and `DeepSeek41`'s behaviour stays exactly as it was.
///
/// # Errors
///
/// Python's `ValueError` text verbatim and bare - the caller names the model
/// (`--config: model {name}: {msg}`).
fn museglimmer_vision_check(mode: Option<&str>, meta: &serde_json::Value) -> Result<(), String> {
    // `if vision and ...`: no word at all and `"off"` are both falsy.
    let Some(vision) = mode.filter(|word| !word.is_empty() && *word != "off") else {
        return Ok(());
    };
    // `if vision != "dynamic": raise ValueError(...)`.
    if vision != "dynamic" {
        return Err(format!(
            "this model's images are encoded in the engine: --vision dynamic, not {vision}"
        ));
    }
    // `if dialect.vision_layers_key:` - the Muse Glimmer dialect's key, and
    // `if not (meta.get("gguf_kv") or {}).get(key)`.
    if !python_truthy(
        meta.get("gguf_kv")
            .and_then(|kv| kv.get(flowtilla_families::museglimmer::dialect::VISION_LAYERS_KEY)),
    ) {
        return Err("this model file has no image encoder; drop --vision".to_string());
    }
    Ok(())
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
fn lazy_vision(vision: Vision, lazy: bool, multi: bool) -> (Vision, bool) {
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

/// What one beat of the eager load's row poll decides for the start-up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EagerRow {
    /// Keep polling.
    Keep,
    /// The start-up load got the model up: serve on.
    Served,
    /// The start-up load ended with the model down - its row reads `failed`,
    /// or it fell back to `unloaded` without ever getting the model up:
    /// report it.
    Failed,
}

/// The outcome of the eager start-up load as one reading of the model's
/// status row, given whether a `loading` row and whether a row that says the
/// model stands up - `loaded`, `parked`, `asleep` - has been seen before. A
/// finished load is read from the row's `loads_done` count as well
/// ([`eager_beat`]'s reading of the standing row): a re-place can unload the
/// model between two polls, so the `loaded` the poll missed is read from the
/// count of finished loads too.
///
/// The `boot_error` the Python's main loop reads
/// (`serve/server.py:866-869 @ basalt 0db0a4faa`) belongs to the start-up
/// load alone, so only what the row says before the preload has ended counts:
/// - `failed` is the start-up load's own failure;
/// - `loaded`, `parked` and `asleep` say the model stands up: served - and
///   `parked` and `asleep` imply the `loaded` a poll may have missed between
///   its beats: the core reads a replica `parked` or `asleep` only from the
///   resident state, the held RAM behind those rows being the weights a
///   finished load put up (`views.rs` model row: `Parked`/`Asleep` only of a
///   `Parked`/`Asleep`/`Sleeping` replica);
/// - `loading` keeps the poll going and records that the load has begun;
/// - `unloaded` before any `loading` is the queued preload that has not
///   started, so it keeps the poll going;
/// - `unloaded` after a `loading` without a standing row seen is a start-up
///   load that fell back without ever getting the model up: the boot
///   failure the Python's main loop answers with its `boot_error`;
/// - `unloaded` after a standing row seen is a model that stood up and has
///   since been unloaded: the start-up is served, and a `failed` row behind
///   a client-triggered load hours later is no boot error.
fn eager_outcome(saw_loading: bool, saw_loaded: bool, value: ModelValue) -> EagerRow {
    match value {
        ModelValue::Failed => EagerRow::Failed,
        ModelValue::Loaded | ModelValue::Parked | ModelValue::Asleep => EagerRow::Served,
        ModelValue::Loading => EagerRow::Keep,
        ModelValue::Unloaded => match (saw_loading, saw_loaded) {
            (false, _) => EagerRow::Keep,
            (true, true) => EagerRow::Served,
            (true, false) => EagerRow::Failed,
        },
    }
}

/// One beat of the eager load's row poll: the row folded into the poll's
/// memory - whether a `loading` row has been seen, and whether a row that
/// says the model stands up has been seen - and the decision
/// [`eager_outcome`] makes over that memory and the row.
///
/// A row whose `loads_done` is above 0 stands as the `loaded` the poll may
/// have missed between its beats: a re-place can unload the model the moment
/// a load ends (2026-12-19: the shrink ended the model 0.1 ms after the load,
/// and the 1 s poll never saw the `loaded`), so the count of finished loads
/// is read as a standing row beside the state word. The poll is the only
/// reader of [`eager_outcome`]'s memory, and this is its one beat.
fn eager_beat(saw_loading: &mut bool, saw_loaded: &mut bool, row: &ModelStatus) -> EagerRow {
    match row.value {
        ModelValue::Loading => *saw_loading = true,
        ModelValue::Loaded | ModelValue::Parked | ModelValue::Asleep => *saw_loaded = true,
        ModelValue::Failed | ModelValue::Unloaded => {}
    }
    if row.loads_done > 0 {
        *saw_loaded = true;
    }
    eager_outcome(*saw_loading, *saw_loaded, row.value)
}

/// The name the eager load's status-row poll matches by (L4): SLOT 0's own
/// name, the [`startup_registry`] slot entry for index 0 - the name the router
/// installs the model under at READY, an all-whitespace alias kept as written,
/// and never the config file's reading of it, which trims such an alias and so
/// may never match the row. The row type carries the name only, no model id,
/// so the poll matches on this name. `None` when the slots carry no slot 0; no
/// start reaches that, since the registry stands with one slot per booked
/// model and `run` refuses a start with no models before the registry.
fn eager_poll_name(slots: &[(usize, String)]) -> Option<String> {
    slots
        .iter()
        .find(|(index, _)| *index == 0)
        .map(|(_, name)| name.clone())
}

/// Step k: the eager first load (`serve/server.py:824-834
/// @ basalt 0db0a4faa`): `Preload` on a turn from the core's own ids, sent off
/// the serving path. Its outcome is what the Python's main loop reads as
/// `first.boot_error` (`serve/server.py:876-879 @ basalt 0db0a4faa`), and it
/// is reported on `failed`: a refused queueing, a waiter answering an error
/// or any reply but `Preloaded`, and - because F8 answers a queued preload
/// with `Preloaded` on the spot while the failed load's own reply is dropped
/// in the actor (no waiting command) - the first model's status row reading
/// `failed`, the F3 row that is this build's `boot_error`. The row is read
/// on [`EAGER_ROW_POLL`], the Python loop's beat, and one reading is decided
/// by [`eager_outcome`] over the row sequence: the poll stops on the first row
/// that ends the start-up load, so a row that says the model stands up -
/// `loaded`, `parked`, `asleep`, or an `unloaded` behind a standing row
/// already seen - is the success that drops the sender and lets the server
/// serve on, while an `unloaded` after a `loading` that never saw the model
/// stand up joins the `failed` row as the boot error. A finished load is read
/// from the row's `loads_done` as well ([`eager_beat`]): a re-place can unload
/// the model between two polls, so an `unloaded` behind a finished load is the
/// standing row the poll missed, not a boot error. A read that cannot reach
/// the actor ends the task in silence - by then the stop is running its own
/// course anyway.
fn spawn_eager_load(
    handle: &RouterHandle,
    model: ModelId,
    name: &str,
    failed: tokio::sync::oneshot::Sender<Result<(), String>>,
) {
    let handle = handle.clone();
    let name = name.to_owned();
    tokio::spawn(async move {
        let report = |why: String| {
            tracing::warn!("{why}");
            let _ = failed.send(Err(why));
        };
        match handle.preload(handle.ids().next_turn(), model) {
            Ok(waiter) => match waiter.await {
                Ok(Reply::Preloaded { .. }) => tracing::debug!("the eager start-up load was queued"),
                Ok(reply) => return report(format!("the eager start-up load answered {reply}")),
                Err(err) => return report(format!("the eager start-up load failed ({err})")),
            },
            Err(err) => return report(format!("the eager start-up load was not queued ({err})")),
        }
        // The queued load's outcome, read off the core's own status row:
        // the Python's poll of `first.boot_error`
        // (`serve/server.py:870-876 @ basalt 0db0a4faa`). A `loading` row is
        // remembered, because it is what tells an `unloaded` row after the
        // load from the `unloaded` row of a preload that has not started,
        // and a standing row is remembered as the `loaded` the poll may
        // have missed between its beats: the core reads `parked` and
        // `asleep` only of a replica that stood up, so any of those three
        // rows says the load got the model up - and so does a row whose
        // `loads_done` is above 0 ([`eager_beat`]), because a re-place can
        // unload the model between two polls.
        let mut saw_loading = false;
        let mut saw_loaded = false;
        loop {
            tokio::time::sleep(EAGER_ROW_POLL).await;
            let rows = match handle.views(Views::Metrics) {
                Ok(waiter) => match waiter.await {
                    Ok(Reply::Metrics(rows)) => rows,
                    Ok(reply) => return report(format!("the eager load's row answered {reply}")),
                    // The actor is gone, or would not take the read: the
                    // next beat, or the stop that is running its own course.
                    Err(RouterError::Busy) => continue,
                    Err(_gone) => return,
                },
                Err(RouterError::Busy) => continue,
                Err(_gone) => return,
            };
            let Some(row) = rows.iter().find(|row| row.name == name) else {
                continue;
            };
            match eager_beat(&mut saw_loading, &mut saw_loaded, row) {
                EagerRow::Keep => {}
                EagerRow::Served => return,
                EagerRow::Failed => {
                    return report(match &row.error {
                        Some(error) => format!("the eager start-up load failed for model {name}: {error}"),
                        None => format!("the eager start-up load failed for model {name}"),
                    });
                }
            }
        }
    });
}

/// The one SIGINT and SIGTERM listener pair (`tokio::signal::unix`), made
/// before serving and kept for the whole run - the Python arms its handlers
/// once (`serve/server.py:858-865 @ basalt 0db0a4faa`) and answers the
/// second signal from the same arm, so no listener is created anew and none
/// is dropped after the first signal.
///
/// # Errors
///
/// The listener's text when a handler cannot be installed.
fn signal_pair() -> Result<(Signal, Signal), String> {
    let interrupt = signal(SignalKind::interrupt()).map_err(|err| format!("SIGINT: {err}"))?;
    let term = signal(SignalKind::terminate()).map_err(|err| format!("SIGTERM: {err}"))?;
    Ok((interrupt, term))
}

/// One reading of `reader` at `now`, the way [`MachineReader::snapshot`]
/// composes it: cards that cannot be read contribute none, RAM that cannot be
/// read contributes `None`, never an error of its own. The card sampler
/// ([`flowtilla_server::cards_sampler`]) reads with the same function, so the
/// boot reading and every tick after it are composed alike.
fn first_snapshot(reader: &Arc<dyn Hardware>, now: Instant) -> Snapshot {
    flowtilla_server::cards_sampler::read_machine(reader, now)
}

/// The card sampler's start-up wiring (B3, `docs/design.md` §3.4): the task
/// that reads the machine on [`CARDS_SAMPLE_PERIOD`](flowtilla_server::cards_sampler::CARDS_SAMPLE_PERIOD)
/// and files each reading as `Event::Hw`, so `/v1/cards` reflects the
/// current card memory while the server serves. `run` calls this after
/// every start-up refusal and stops the sampler at the end of the stop; the
/// start-up test calls this same function, so the wiring the server runs is
/// the wiring the test proves.
fn spawn_cards_sampler(
    handle: &RouterHandle,
    hardware: &Arc<dyn Hardware>,
) -> flowtilla_server::cards_sampler::CardsSampler {
    flowtilla_server::cards_sampler::CardsSampler::spawn(
        handle.clone(),
        Arc::clone(hardware),
        flowtilla_server::cards_sampler::CARDS_SAMPLE_PERIOD,
    )
}

#[cfg(test)]
mod tests {
    use super::{
        basalt_backend, basalt_cache_dir, basalt_launch_vision, basalt_vision, book_settings, booked_facts, cache_root,
        check_model, checked_books, checked_books_with_probe, config_multi, configured_context, drain_deadline,
        eager_beat, eager_may_start, eager_outcome, eager_poll_name, first_card, first_event, first_of, first_snapshot,
        grammar_on, guarded, guarded_books, idle_announce_name, kill_engine_children, lazy_vision,
        museglimmer_vision_check, parked_footprint_reader, placement_launch, report_slots, spawn_cards_sampler,
        startup_registry, stop_after_first, stop_step, vision_of, Act, BasaltOptions, CheckedBackend, CudaDriver,
        Duration, EagerRow, First, Future, Instant, PackInfo, Phase, ProbeCtx, Snapshot, StopEvent, StopState, Vision,
        BOOT_ERROR_RC, BOOT_ERROR_WAIT, DRAIN_GRACE, REFUSED,
    };
    use flowtilla_config::cli::{model_settings, parse_server_cli, ModelSettings};
    use flowtilla_config::schema::{load_config_file_with_profiles, ConfigFile, LoadedConfig};
    use flowtilla_engine::backend::{
        Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport, Spawned,
    };
    use flowtilla_engine::basalt::suspend::CheckpointDriver;
    use flowtilla_engine::capabilities::Capabilities;
    use flowtilla_engine::outcome::{EngineError, EngineResult};
    use flowtilla_hw::fake::FakeHardware;
    use flowtilla_hw::hardware::{CardReading, GpuProcess, Hardware};
    use flowtilla_router::api::{
        Config, Hooks, ModelStatus, ModelValue, ReplicaBackend, ReplicaId, Reply, ReplyWaiter, RouterError,
        RouterHandle, Setup, Views,
    };
    use flowtilla_server::routes::ServerConfig;
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
    use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
    use std::sync::Arc;
    use tokio::signal::unix::{signal, Signal, SignalKind};
    use tokio::sync::mpsc;

    /// The settings the way `startup.rs`'s tests build them:
    /// [`parse_server_cli`] over the words, [`model_settings`] over the empty
    /// config file behind them. A refusal is the test's own `Err`, so this
    /// file needs no `unwrap`/`expect` suppression entry
    /// (`tools/lint-allows.toml` is the integrator's).
    fn settings(words: &[&str]) -> Result<ModelSettings, String> {
        let given: Vec<String> = words.iter().map(|w| (*w).to_owned()).collect();
        let cli = parse_server_cli(&given)?;
        let mut settings = model_settings(&ConfigFile::default(), &cli)?;
        settings
            .pop()
            .ok_or_else(|| format!("{} leaves no model settings", words.join(" ")))
    }

    /// The announce names a model by the Python's `s.model` precedence
    /// (`serve/server.py:311-313, 500 @ basalt 0db0a4faa`): the alias when the
    /// merged words carry a non-blank one, else the model file's name, else
    /// "basalt" (the `model_name` default).
    #[test]
    fn idle_announce_name_precedence() -> Result<(), String> {
        assert_eq!(idle_announce_name(&settings(&["--alias", "Qwen 3.8"])?), "Qwen 3.8");
        assert_eq!(
            idle_announce_name(&settings(&["--model", "/packs/qwen.basalt"])?),
            "qwen.basalt"
        );
        assert_eq!(idle_announce_name(&settings(&[])?), "basalt");
        assert_eq!(
            idle_announce_name(&settings(&["--alias", "   "])?),
            "basalt",
            "a whitespace alias names nothing (the blank check trims)"
        );
        // The alias wins over the model file's name, as Python's does.
        assert_eq!(
            idle_announce_name(&settings(&["--alias", "DeepSeek", "--model", "/packs/qwen.basalt"])?),
            "DeepSeek"
        );
        Ok(())
    }

    fn card(words: &[&str]) -> Result<u32, String> {
        Ok(first_card(Some(&settings(words)?)))
    }

    /// The grammar switch step 3 of `basalt_backend` reads off a model's
    /// merged words, the words built the way [`settings`] builds them.
    fn grammar_of(words: &[&str]) -> Result<bool, String> {
        Ok(grammar_on(Some(&settings(words)?)))
    }

    /// `argparse`'s `BooleanOptionalAction` keeps the last of the pair
    /// (`basalt @ 0db0a4faa, serve/config.py:33`), and the merged words are
    /// the file's first and the command line's last: a config `"grammar":
    /// false` with `--grammar` on the command line ends with grammar on.
    #[test]
    fn a_no_grammar_then_a_grammar_is_on() -> Result<(), String> {
        assert!(grammar_of(&["--no-grammar", "--grammar"])?, "the later --grammar wins");
        Ok(())
    }

    #[test]
    fn a_grammar_then_a_no_grammar_is_off() -> Result<(), String> {
        assert!(
            !grammar_of(&["--grammar", "--no-grammar"])?,
            "the later --no-grammar wins"
        );
        Ok(())
    }

    #[test]
    fn no_grammar_word_is_on() -> Result<(), String> {
        assert!(grammar_of(&[])?, "GRAMMAR_DEFAULT is on");
        Ok(())
    }

    #[test]
    fn a_no_grammar_word_is_off() -> Result<(), String> {
        assert!(!grammar_of(&["--no-grammar"])?, "--no-grammar turns it off");
        Ok(())
    }

    /// `mode = a.vision` (`basalt @ 0db0a4faa, serve/server.py:274`) off the
    /// merged words: the command line's `--vision` (last) wins over the config
    /// entry's (first), and the entry's own value is not read once merged
    /// settings exist.
    #[test]
    fn the_command_line_vision_wins_over_the_entry_vision() -> Result<(), String> {
        let merged = settings(&["--vision", "dynamic", "--vision", "off"])?;
        assert!(
            matches!(vision_of(Some(&merged), Some("dynamic")), Vision::Off),
            "the later --vision off wins"
        );
        let merged = settings(&["--vision", "1"])?;
        assert!(
            matches!(vision_of(Some(&merged), None), Vision::Sidecar),
            "a command-line card number is a sidecar even when the entry gave none"
        );
        let merged = settings(&["--vision", "dynamic"])?;
        assert!(
            matches!(vision_of(Some(&merged), Some("off")), Vision::InEngine),
            "the merged words, not the entry's own value"
        );
        Ok(())
    }

    #[test]
    fn no_vision_word_is_off() -> Result<(), String> {
        let merged = settings(&[])?;
        assert!(matches!(vision_of(Some(&merged), None), Vision::Off), "default off");
        Ok(())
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

    /// The meta of one Muse Glimmer pack with the encoder's block count under
    /// `museglimmer_dialect::VISION_LAYERS_KEY` (`museglimmer.vision.block_count`).
    fn glimmer_meta(blocks: &serde_json::Value) -> serde_json::Value {
        serde_json::json!({"gguf_kv": {flowtilla_families::museglimmer::dialect::VISION_LAYERS_KEY: blocks}})
    }

    /// Python's `if vision and ...` (`serve/engine/modelfile.py:125`): no
    /// `--vision` word at all and `"off"` are the falsy `vision`
    /// (`serve/server.py:295-297`), so the in-engine check never runs for them -
    /// whatever the pack carries.
    #[test]
    fn the_museglimmer_vision_check_skips_an_off_or_absent_mode() {
        assert!(
            museglimmer_vision_check(None, &glimmer_meta(&serde_json::json!(0))).is_ok(),
            "no --vision word is Python's falsy vision: the check is skipped"
        );
        assert!(
            museglimmer_vision_check(Some("off"), &glimmer_meta(&serde_json::json!(0))).is_ok(),
            "off is Python's falsy vision: the check is skipped"
        );
    }

    /// `--vision dynamic` with the encoder's block count in `gguf_kv`
    /// (`serve/engine/modelfile.py:128-130`): the pack carries the tower, so
    /// the engine's own encoder launches and nothing is refused.
    #[test]
    fn the_museglimmer_vision_check_passes_dynamic_with_the_encoder_key() {
        assert!(
            museglimmer_vision_check(Some("dynamic"), &glimmer_meta(&serde_json::json!(50))).is_ok(),
            "dynamic with a block count of 50 launches"
        );
    }

    /// `--vision dynamic` on a pack whose `gguf_kv` holds no truthy block count:
    /// a missing key, `0`, `null`, `false`, `""` are all Python's falsy
    /// `(meta.get("gguf_kv") or {}).get(key)` (`serve/engine/modelfile.py:129`),
    /// and the start is refused with the "no image encoder" text.
    #[test]
    fn the_museglimmer_vision_check_refuses_dynamic_without_a_truthy_encoder_key() {
        let want = "this model file has no image encoder; drop --vision";
        let missing = serde_json::json!({"gguf_kv": {"general.architecture": "museglimmer"}});
        assert_eq!(
            museglimmer_vision_check(Some("dynamic"), &missing).err().as_deref(),
            Some(want),
            "a gguf_kv without the key is no encoder"
        );
        for falsy in [
            serde_json::json!(0),
            serde_json::json!(null),
            serde_json::json!(false),
            serde_json::json!(""),
        ] {
            let meta = glimmer_meta(&falsy);
            assert_eq!(
                museglimmer_vision_check(Some("dynamic"), &meta).err().as_deref(),
                Some(want),
                "a {falsy} block count is no encoder"
            );
        }
    }

    /// Any mode that is not `dynamic` on an in-engine dialect
    /// (`serve/engine/modelfile.py:126-127`): the sidecar modes cannot encode
    /// in the engine, so the refusal names the mode - and the pack's key does
    /// not save it.
    #[test]
    fn the_museglimmer_vision_check_refuses_every_mode_that_is_not_dynamic() {
        for mode in ["cpu", "0", "1"] {
            assert_eq!(
                museglimmer_vision_check(Some(mode), &glimmer_meta(&serde_json::json!(50)))
                    .err()
                    .as_deref(),
                Some(format!("this model's images are encoded in the engine: --vision dynamic, not {mode}").as_str()),
                "the {mode} mode is refused by name even with the encoder key"
            );
        }
    }

    /// The integrator's case (`serve/server.py:441` `if a.lazy and not
    /// multi`): a lazy model with TWO placements keeps its sidecar, because the
    /// placements count is `multi` too (`:773` `multi or len(configs) > 1`,
    /// `PL1b` - [`config_multi`] reads the expanded placements' own count).
    /// The model count's share runs through
    /// `two_lazy_models_keep_their_sidecar_vision` below.
    #[test]
    fn a_lazy_model_with_two_placements_keeps_its_sidecar_vision() -> Result<(), String> {
        let text = r#"{"server": {"co-resident": true},
                       "models": [{"model": "packs/lazy2p.basalt", "backend": "basalt", "vision": "1",
                       "placements": [{"gpu": 0}, {"gpu": 1}]}]}"#;
        let (loaded, settings) = merged_with(text, "pl1b_lazy_2p.json", 4, &["--lazy"])?;
        let multi = config_multi(&settings);
        assert!(multi, "two placements of one model are multi");
        let model = settings.first().ok_or("the entry merges into settings")?;
        let (vision, dropped) = basalt_launch_vision(&loaded.models[0], Some(model), multi);
        assert!(
            matches!(vision, Vision::Sidecar) && !dropped,
            "two placements of one lazy model are multi, so its sidecar stays: {vision:?}, dropped {dropped}"
        );
        Ok(())
    }

    /// The OTHER share of `multi`, through [`config_multi`] - the function
    /// `run` uses: two lazy models in one config each keep their
    /// sidecar.
    ///
    /// `basalt_backend` itself is not called here: it builds the kit and
    /// creates the model's cache dir. So this calls the two functions
    /// `basalt_backend` and `run` use - [`config_multi`] and
    /// [`basalt_vision`] - over the same words: the config file, the merge,
    /// and the models' own `--lazy` and `--vision`.
    #[test]
    fn two_lazy_models_keep_their_sidecar_vision() -> Result<(), String> {
        let text = r#"{"models": [{"model": "packs/one.basalt", "backend": "basalt", "vision": "1"},
                                  {"model": "packs/two.basalt", "backend": "basalt", "vision": "1"}]}"#;
        let (loaded, path) = write_config(text, "lc5c_two_lazy.json")?;
        let words = ["--config".to_string(), path.display().to_string(), "--lazy".to_string()];
        let cli = parse_server_cli(&words)?;
        let settings = model_settings(&loaded.file, &cli)?;
        assert_eq!(settings.len(), 2, "the config's two entries merge into two settings");
        let multi = config_multi(&settings);
        for (index, model) in settings.iter().enumerate() {
            let name = &loaded.models[index].name;
            let vision = basalt_vision(&loaded.models[index], Some(model), multi);
            assert_eq!(
                vision,
                Vision::Sidecar,
                "model {name} keeps its sidecar under --lazy with two models: {vision:?}"
            );
        }
        Ok(())
    }

    /// ONE lazy sidecar model's vision decision, through [`basalt_vision`]
    /// over the model's merged words: `--lazy` with `"vision": "1"` is a
    /// sidecar under lazy loading of a single model, so it launches
    /// [`Vision::Off`].
    ///
    /// `basalt_backend` itself is not called here: it builds the kit and
    /// creates the model's cache dir. So this calls the two functions
    /// `basalt_backend` and `run` use - [`config_multi`] and
    /// [`basalt_vision`] - over the config file, the merge and the command
    /// line's words.
    #[test]
    fn a_lazy_sidecar_model_launches_without_vision() -> Result<(), String> {
        let text = r#"{"models": [{"model": "packs/one.basalt", "backend": "basalt", "vision": "1"}]}"#;
        let (loaded, path) = write_config(text, "lc5c_one_lazy.json")?;
        let words = ["--config".to_string(), path.display().to_string(), "--lazy".to_string()];
        let cli = parse_server_cli(&words)?;
        let settings = model_settings(&loaded.file, &cli)?;
        let vision = basalt_vision(&loaded.models[0], settings.first(), config_multi(&settings));
        assert_eq!(vision, Vision::Off, "the sidecar is dropped: {vision:?}");
        Ok(())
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

    #[test]
    fn a_plain_gpu_number_is_the_card() -> Result<(), String> {
        assert_eq!(card(&["--gpu", "0"])?, 0);
        assert_eq!(card(&["--gpu", "2"])?, 2);
        Ok(())
    }

    #[test]
    fn the_first_entry_of_a_gpu_list_is_the_main_card() -> Result<(), String> {
        // `serve/config.py:776 @ basalt 0db0a4faa`: the list's first entry.
        assert_eq!(card(&["--gpu", "1,2"])?, 1);
        Ok(())
    }

    #[test]
    fn the_list_entries_are_trimmed() -> Result<(), String> {
        assert_eq!(card(&["--gpu", " 3 , 4"])?, 3);
        Ok(())
    }

    #[test]
    fn no_gpu_word_is_card_zero() -> Result<(), String> {
        assert_eq!(card(&[])?, 0);
        assert_eq!(first_card(None), 0);
        Ok(())
    }

    #[test]
    fn a_gpu_word_that_is_not_a_number_is_card_zero() -> Result<(), String> {
        assert_eq!(card(&["--gpu", "x"])?, 0);
        Ok(())
    }

    /// A `--config` file under `logs/tmp/lc5b2` holding `text`, loaded the
    /// way [`read_models`] loads it; the answer is the config and its path,
    /// which the command line's `--config` word names.
    fn write_config(text: &str, name: &str) -> Result<(LoadedConfig, PathBuf), String> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/lc5b2_book");
        std::fs::create_dir_all(&dir).map_err(|err| format!("the scratch dir {}: {err}", dir.display()))?;
        let path = dir.join(name);
        std::fs::write(&path, text).map_err(|err| format!("writing {}: {err}", path.display()))?;
        let loaded = load_config_file_with_profiles(&path, 0)?;
        Ok((loaded, path))
    }

    /// The refusal a start gives up with for a config like [`write_config`]'s:
    /// the settings-only books first, then every model's own check, the first
    /// refusal standing - the two halves [`run`] does in that order.
    fn book_and_check(
        setup: &mut Setup,
        cfg: &mut ServerConfig,
        loaded: &LoadedConfig,
        settings: &[ModelSettings],
        log_dir: &Path,
        hardware: &Arc<dyn Hardware>,
        config_path: &Path,
    ) -> Result<(), String> {
        let booked = book_settings(setup, cfg, loaded, settings)?;
        let multi = config_multi(settings);
        let mut probe = ProbeCtx::production(config_path);
        for entry in booked {
            check_model(
                &loaded.models[entry.index],
                settings.get(entry.index),
                log_dir,
                entry.replica,
                multi,
                hardware,
                &mut probe,
            )?;
        }
        Ok(())
    }

    /// A Basalt entry without `--engine-bin` anywhere refuses the start
    /// naming the model (EU3: the binary may come from the entry's
    /// `engine-bin`, the `engine` section's, or the command line; the config
    /// file still refuses `server.engine-bin`,
    /// `flowtilla-config/src/schema.rs` "engine-bin is set by basalt serve";
    /// `serve/config.py:737` hides `--engine-bin` because `basalt serve` sets
    /// it), so a missing one is refused with the words that name all three
    /// sources.
    #[test]
    fn a_basalt_entry_without_engine_bin_is_refused_naming_the_model() -> Result<(), String> {
        let (loaded, path) = write_config(
            r#"{"models": [{"model": "packs/ghost.basalt", "backend": "basalt"}]}"#,
            "lc5b2_no_engine_bin.json",
        )?;
        let words = ["--config".to_string(), path.display().to_string()];
        let cli = parse_server_cli(&words)?;
        let settings = model_settings(&loaded.file, &cli)?;
        let mut setup = Setup::new(Config::default());
        let mut cfg = ServerConfig::default();
        let log_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/lc5b2_logs");
        let hardware: Arc<dyn Hardware> = Arc::new(FakeHardware::new());
        let err = book_and_check(&mut setup, &mut cfg, &loaded, &settings, &log_dir, &hardware, &path)
            .err()
            .ok_or("a Basalt entry without --engine-bin must refuse the start")?;
        assert!(err.contains("ghost"), "the refusal names the model: {err}");
        assert!(
            err.contains("--engine-bin"),
            "the refusal names the missing setting: {err}"
        );
        assert!(!err.contains("LA4"), "the refusal no longer names LA4: {err}");
        Ok(())
    }

    /// EU3: a Basalt model whose only `engine-bin` comes from its config
    /// entry (no command line flag) is accepted, and the binary the backend
    /// is built with - the merge's per-model value, the one [`basalt_backend`]
    /// reads - is the entry's. The launch the backend's start renders
    /// (`basalt/backend/start.rs` -> `argv::launch(spec, &self.engine_bin,
    /// ...)`) puts the model's binary at `argv[0]`, and the entry's
    /// `--engine-bin` word never reaches the engine's argv: it is a router
    /// flag (`LaunchSpec::flags`), not an engine word.
    #[test]
    fn a_basalt_model_takes_its_engine_bin_from_its_config_entry() -> Result<(), String> {
        let pack = efp3a_pack("eu3a_entry")?;
        let text = format!(
            r#"{{"models": [{{"model": "{pack}", "backend": "basalt", "engine-bin": "/opt/engine-a/basalt"}}]}}"#
        );
        let (loaded, path) = write_config(&text, "eu3a_entry.json")?;
        let words = ["--config".to_string(), path.display().to_string()];
        let cli = parse_server_cli(&words)?;
        let settings = model_settings(&loaded.file, &cli)?;
        assert_eq!(
            settings[0].get("--engine-bin"),
            Some("/opt/engine-a/basalt"),
            "the merge gives the model its entry's binary, no command line flag standing"
        );
        let mut setup = Setup::new(Config::default());
        let mut cfg = ServerConfig::default();
        let log_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/eu3a_logs");
        let hardware: Arc<dyn Hardware> = Arc::new(FakeHardware::new());
        book_and_check(&mut setup, &mut cfg, &loaded, &settings, &log_dir, &hardware, &path)
            .map_err(|err| format!("the entry's engine-bin must be accepted: {err}"))?;
        let spec = LaunchSpec::from_model_spec(&loaded.models[0]);
        let opts = BasaltOptions {
            grammar: false,
            more_samplers: false,
            gbnf_grammar: false,
            debug: false,
            vision: basalt_vision(&loaded.models[0], settings.first(), false),
            cache_dir: PathBuf::from("/cache/eu3a"),
        };
        let engine_bin = settings
            .first()
            .and_then(|m| m.get("--engine-bin"))
            .ok_or("the merge must give the model its entry's engine-bin")?;
        let launches = flowtilla_engine::basalt::argv::launch(&spec, engine_bin, None, &opts);
        let launch = launches.first().ok_or("the launch rendered no engine")?;
        assert_eq!(
            launch.argv.first(),
            Some(&"/opt/engine-a/basalt".to_string()),
            "argv[0] is the model's binary: {:?}",
            launch.argv
        );
        assert!(
            !launch.argv.iter().any(|word| word == "--engine-bin"),
            "the model's --engine-bin word never reaches the engine: {:?}",
            launch.argv
        );
        Ok(())
    }

    /// EU3: two Basalt models in one file, each with its own `engine-bin`,
    /// and a command line `--engine-bin` behind them: each model's merge
    /// carries its OWN binary - the values differ, so a collapse to one
    /// value (or the command line over the file) fails - and both start.
    #[test]
    fn two_basalt_models_each_take_their_own_engine_bin() -> Result<(), String> {
        let pack_a = efp3a_pack("eu3a_a")?;
        let pack_b = efp3a_pack("eu3a_b")?;
        let text = format!(
            r#"{{"models": [
                {{"model": "{pack_a}", "backend": "basalt", "engine-bin": "/opt/engine-a/basalt"}},
                {{"model": "{pack_b}", "backend": "basalt", "engine-bin": "/opt/engine-b/basalt"}}]}}"#
        );
        let (loaded, path) = write_config(&text, "eu3a_two.json")?;
        let words = [
            "--config".to_string(),
            path.display().to_string(),
            "--engine-bin".to_string(),
            "/opt/cli/basalt".to_string(),
        ];
        let cli = parse_server_cli(&words)?;
        let settings = model_settings(&loaded.file, &cli)?;
        assert_eq!(
            settings[0].get("--engine-bin"),
            Some("/opt/engine-a/basalt"),
            "the first model keeps its own, not the command line's"
        );
        assert_eq!(
            settings[1].get("--engine-bin"),
            Some("/opt/engine-b/basalt"),
            "the second model keeps its own, not the first's or the command line's"
        );
        let mut setup = Setup::new(Config::default());
        let mut cfg = ServerConfig::default();
        let log_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/eu3a_logs");
        let hardware: Arc<dyn Hardware> = Arc::new(FakeHardware::new());
        book_and_check(&mut setup, &mut cfg, &loaded, &settings, &log_dir, &hardware, &path)
            .map_err(|err| format!("both entries' engine-bins must be accepted: {err}"))?;
        Ok(())
    }

    /// EU3 step B: `booked_facts` fills each Basalt model's `engine_bin` from
    /// that model's OWN merged `--engine-bin` word - the very value
    /// [`basalt_backend`] launches the engine with - so two models with
    /// different binaries each carry their own, and a collapse to one value
    /// (or the command line over the file) fails.
    #[test]
    fn booked_facts_of_two_basalt_models_carry_their_own_engine_bin() -> Result<(), String> {
        let pack_a = efp3a_pack("eu3b_a")?;
        let pack_b = efp3a_pack("eu3b_b")?;
        let text = format!(
            r#"{{"models": [
                {{"model": "{pack_a}", "backend": "basalt", "engine-bin": "/opt/engine-a/basalt"}},
                {{"model": "{pack_b}", "backend": "basalt", "engine-bin": "/opt/engine-b/basalt"}}]}}"#
        );
        let (loaded, path) = write_config(&text, "eu3b_two.json")?;
        let words = [
            "--config".to_string(),
            path.display().to_string(),
            "--engine-bin".to_string(),
            "/opt/cli/basalt".to_string(),
        ];
        let cli = parse_server_cli(&words)?;
        let settings = model_settings(&loaded.file, &cli)?;
        let facts_a = booked_facts(&loaded.models[0], settings.first(), "", None, None, false, None);
        let facts_b = booked_facts(&loaded.models[1], settings.get(1), "", None, None, false, None);
        assert_eq!(
            facts_a.engine_bin.as_deref(),
            Some("/opt/engine-a/basalt"),
            "the first model's own binary, not the command line's"
        );
        assert_eq!(
            facts_b.engine_bin.as_deref(),
            Some("/opt/engine-b/basalt"),
            "the second model's own, not the first's or the command line's"
        );
        Ok(())
    }

    /// EU3 step B: the generic adapter's model has no engine binary of its own
    /// to report - `booked_facts` answers `None` for an `openai_child` model
    /// even when the `engine` section carries an `engine-bin` (an entry's own
    /// is refused for non-Basalt models; the section's applies to Basalt
    /// models only, and the binary belongs to the child's server, not to
    /// this model's launch).
    #[test]
    fn booked_facts_of_an_openai_child_model_holds_no_engine_bin() -> Result<(), String> {
        let text = r#"{
            "version": 2,
            "engine": {"engine-bin": "/opt/unused/basalt"},
            "profiles": [{
                "name": "child", "argv": ["fake-child"], "env": [],
                "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
                "stop": "signals",
                "caps": {"tools": false, "grammar": false, "logprobs": false,
                         "vision": false, "prompt_cache": false, "multi_card": "one"}
            }],
            "models": [{"model": "m.gguf", "backend": "openai_child", "profile": "child"}]
        }"#;
        let (loaded, path) = write_config(text, "eu3b_child.json")?;
        let words = ["--config".to_string(), path.display().to_string()];
        let cli = parse_server_cli(&words)?;
        let settings = model_settings(&loaded.file, &cli)?;
        let facts = booked_facts(&loaded.models[0], settings.first(), "", None, None, false, None);
        assert_eq!(
            facts.engine_bin, None,
            "the generic adapter's model has no binary to report: {facts:?}"
        );
        assert_eq!(facts.engine, "", "the generic adapter names no engine");
        Ok(())
    }

    // EU8: a fake engine stub under logs/tmp, executable.
    fn eu8_stub(name: &str, script: &str) -> Result<PathBuf, String> {
        use std::os::unix::fs::PermissionsExt;
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/eu8_flags");
        std::fs::create_dir_all(&dir).map_err(|e| format!("eu8 stub dir: {e}"))?;
        let path = dir.join(name);
        std::fs::write(&path, script).map_err(|e| format!("eu8 stub {name}: {e}"))?;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .map_err(|e| format!("eu8 stub {name} mode: {e}"))?;
        Ok(path)
    }

    fn eu8_list_flags_stub(name: &str, flags: &str) -> Result<PathBuf, String> {
        eu8_stub(
            name,
            &format!("#!/usr/bin/env bash\nif [ \"$1\" = \"--list-flags\" ]; then printf '%s\\n' {flags}; exit 0; fi\nexit 2\n"),
        )
    }

    // EU8: run the production checked_books path with a probe timeout.
    fn eu8_books(
        text: &str,
        name: &str,
        cli_extra: &[&str],
        timeout: Duration,
    ) -> Result<(ServerConfig, Vec<Option<String>>), String> {
        let (loaded, path) = write_config(text, name)?;
        let mut words: Vec<String> = vec!["--config".to_string(), path.display().to_string()];
        words.extend(cli_extra.iter().map(ToString::to_string));
        let cli = parse_server_cli(&words)?;
        let settings = model_settings(&loaded.file, &cli)?;
        let mut setup = Setup::new(Config::default());
        let mut cfg = ServerConfig::default();
        let log_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/eu8_flags_logs");
        let hardware: Arc<dyn Hardware> = Arc::new(FakeHardware::new());
        let (_books, _backends, failures) = checked_books_with_probe(
            &mut setup,
            &mut cfg,
            &loaded,
            &settings,
            &log_dir,
            &hardware,
            &mut ProbeCtx::new(path.clone(), timeout),
        )?;
        Ok((cfg, failures))
    }

    #[test]
    fn flags_probe_runs_once_for_two_models_on_one_binary() -> Result<(), String> {
        let pack_a = efp3a_pack("eu8_once_a")?;
        let pack_b = efp3a_pack("eu8_once_b")?;
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/eu8_flags");
        std::fs::create_dir_all(&dir).map_err(|e| format!("eu8 dir: {e}"))?;
        let counter = dir.join("eu8_once.count");
        let _ = std::fs::remove_file(&counter);
        let bin = eu8_stub(
            "eu8_counting.sh",
            &format!(
                "#!/usr/bin/env bash\nif [ \"$1\" = \"--list-flags\" ]; then echo probe >> \"{}\"; printf '%s\\n' --list-flags --grammar --kv; exit 0; fi\nexit 2\n",
                counter.display()
            ),
        )?;
        let text = format!(
            r#"{{"models": [{{"model": "{pack_a}", "backend": "basalt", "engine-bin": "{bin}"}}, {{"model": "{pack_b}", "backend": "basalt", "engine-bin": "{bin}"}}]}}"#,
            bin = bin.display()
        );
        let (cfg, failures) = eu8_books(&text, "eu8_once.json", &[], Duration::from_secs(30))?;
        assert!(failures.iter().all(Option::is_none), "both models check: {failures:?}");
        let probes = std::fs::read_to_string(&counter).map_err(|e| format!("counter: {e}"))?;
        assert_eq!(
            probes.lines().count(),
            1,
            "one probe for one distinct binary: {probes:?}"
        );
        for model in [&cfg.models[0].0, &cfg.models[1].0] {
            assert_eq!(
                cfg.engine_facts.of_model(*model).and_then(|f| f.flags_checked),
                Some(true),
                "checked against the probed set"
            );
        }
        Ok(())
    }

    #[test]
    fn flags_distinct_binaries_probe_each_once() -> Result<(), String> {
        let pack_a = efp3a_pack("eu8_distinct_a")?;
        let pack_b = efp3a_pack("eu8_distinct_b")?;
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/eu8_flags");
        std::fs::create_dir_all(&dir).map_err(|e| format!("eu8 dir: {e}"))?;
        let mut bins = Vec::new();
        for (name, counter_name, flags) in [
            (
                "eu8_distinct_a.sh",
                "eu8_distinct_a.count",
                "--list-flags --grammar --kv",
            ),
            ("eu8_distinct_b.sh", "eu8_distinct_b.count", "--list-flags --kv"),
        ] {
            let counter = dir.join(counter_name);
            let _ = std::fs::remove_file(&counter);
            bins.push(eu8_stub(
                name,
                &format!(
                    "#!/usr/bin/env bash\nif [ \"$1\" = \"--list-flags\" ]; then echo probe >> \"{}\"; printf '%s\\n' {flags}; exit 0; fi\nexit 2\n",
                    counter.display()
                ),
            )?);
        }
        let text = format!(
            r#"{{"models": [{{"model": "{pack_a}", "backend": "basalt", "engine-bin": "{a}"}}, {{"model": "{pack_b}", "backend": "basalt", "engine-bin": "{b}"}}]}}"#,
            a = bins[0].display(),
            b = bins[1].display()
        );
        let (cfg, failures) = eu8_books(&text, "eu8_distinct.json", &[], Duration::from_secs(30))?;
        assert!(failures.iter().all(Option::is_none), "both models check: {failures:?}");
        for counter_name in ["eu8_distinct_a.count", "eu8_distinct_b.count"] {
            let probes = std::fs::read_to_string(dir.join(counter_name)).map_err(|e| format!("{counter_name}: {e}"))?;
            assert_eq!(
                probes.lines().count(),
                1,
                "{counter_name}: one probe per distinct binary"
            );
        }
        for model in [&cfg.models[0].0, &cfg.models[1].0] {
            assert_eq!(
                cfg.engine_facts.of_model(*model).and_then(|f| f.flags_checked),
                Some(true),
                "each checked against its own binary's set"
            );
        }
        Ok(())
    }

    #[test]
    fn flags_noflaglist_refuses_that_model_only() -> Result<(), String> {
        let pack_a = efp3a_pack("eu8_noflags_a")?;
        let pack_b = efp3a_pack("eu8_noflags_b")?;
        let bad = eu8_stub(
            "eu8_noflags.sh",
            "#!/usr/bin/env bash\nif [ \"$1\" = \"--list-flags\" ]; then exit 0; fi\nexit 2\n",
        )?;
        let good = eu8_list_flags_stub("eu8_good.sh", "--list-flags --grammar --kv")?;
        let text = format!(
            r#"{{"models": [{{"model": "{pack_a}", "backend": "basalt", "engine-bin": "{bad}"}}, {{"model": "{pack_b}", "backend": "basalt", "engine-bin": "{good}"}}]}}"#,
            bad = bad.display(),
            good = good.display()
        );
        let (_cfg, failures) = eu8_books(&text, "eu8_noflags.json", &[], Duration::from_secs(30))?;
        let why = failures[0].as_deref().ok_or("the noflags model must be refused")?;
        assert!(why.contains(&bad.display().to_string()), "named: {why}");
        assert!(
            why.contains("does not list its flags (--list-flags): rebuild the engine"),
            "{why}"
        );
        assert!(failures[1].is_none(), "the good model serves: {:?}", failures[1]);
        Ok(())
    }

    #[test]
    fn flags_missing_binary_starts_unchecked() -> Result<(), String> {
        let pack = efp3a_pack("eu8_missing")?;
        let text = format!(
            r#"{{"models": [{{"model": "{pack}", "backend": "basalt", "engine-bin": "/nonexistent/eu8-basalt"}}]}}"#
        );
        let (cfg, failures) = eu8_books(&text, "eu8_missing.json", &[], Duration::from_secs(30))?;
        assert!(failures[0].is_none(), "unchecked starts: {:?}", failures[0]);
        assert_eq!(
            cfg.engine_facts.of_model(cfg.models[0].0).and_then(|f| f.flags_checked),
            Some(false),
            "marked unchecked for /metrics"
        );
        Ok(())
    }

    #[test]
    fn flags_hanging_probe_times_out_unchecked() -> Result<(), String> {
        let pack = efp3a_pack("eu8_hang")?;
        let bin = eu8_stub(
            "eu8_hang.sh",
            "#!/usr/bin/env bash\nif [ \"$1\" = \"--list-flags\" ]; then sleep 5; printf '%s\\n' --grammar; exit 0; fi\nexit 2\n",
        )?;
        let text = format!(
            r#"{{"models": [{{"model": "{pack}", "backend": "basalt", "engine-bin": "{bin}"}}]}}"#,
            bin = bin.display()
        );
        let start = Instant::now();
        let (cfg, failures) = eu8_books(&text, "eu8_hang.json", &[], Duration::from_secs(1))?;
        assert!(
            start.elapsed() < Duration::from_secs(4),
            "the probe times out, not hangs: {:?}",
            start.elapsed()
        );
        assert!(failures[0].is_none(), "unchecked starts: {:?}", failures[0]);
        assert_eq!(
            cfg.engine_facts.of_model(cfg.models[0].0).and_then(|f| f.flags_checked),
            Some(false)
        );
        Ok(())
    }

    #[test]
    fn flags_unknown_file_word_refuses_with_config_place() -> Result<(), String> {
        let pack = efp3a_pack("eu8_frobnicate")?;
        let bin = eu8_list_flags_stub("eu8_known.sh", "--list-flags --grammar --kv")?;
        let text = format!(
            r#"{{"models": [{{"model": "{pack}", "backend": "basalt", "engine-bin": "{bin}", "frobnicate": true}}]}}"#,
            bin = bin.display()
        );
        let (_cfg, failures) = eu8_books(&text, "eu8_frobnicate.json", &[], Duration::from_secs(30))?;
        let why = failures[0].as_deref().ok_or("unknown file word must refuse")?;
        assert!(why.contains("--config "), "the file place: {why}");
        assert!(why.contains(": --frobnicate is not an engine flag"), "{why}");
        Ok(())
    }

    #[test]
    fn flags_unknown_cli_word_refuses_with_command_line_place() -> Result<(), String> {
        let pack = efp3a_pack("eu8_cliword")?;
        let bin = eu8_list_flags_stub("eu8_known_cli.sh", "--list-flags --grammar --kv")?;
        let text = format!(
            r#"{{"models": [{{"model": "{pack}", "backend": "basalt", "engine-bin": "{bin}"}}]}}"#,
            bin = bin.display()
        );
        let (_cfg, failures) = eu8_books(&text, "eu8_cliword.json", &["--frobnicate"], Duration::from_secs(30))?;
        let why = failures[0].as_deref().ok_or("unknown cli word must refuse")?;
        assert!(
            why.contains("command line: --frobnicate is not an engine flag"),
            "{why}"
        );
        Ok(())
    }

    #[test]
    fn flags_grammar_follows_the_probed_set() -> Result<(), String> {
        use flowtilla_engine::basalt::argv::{self, BasaltOptions};
        let spec_pack = efp3a_pack("eu8_grammar")?;
        let hardware = fake_machine(FakeHardware::new());
        let log_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/eu8_flags_logs");
        for (name, flags, want) in [
            ("eu8_grammar_yes.sh", "--list-flags --grammar --kv", true),
            ("eu8_grammar_no.sh", "--list-flags --kv", false),
        ] {
            let bin = eu8_list_flags_stub(name, flags)?;
            let text = format!(
                r#"{{"models": [{{"model": "{spec_pack}", "backend": "basalt", "engine-bin": "{bin}"}}]}}"#,
                bin = bin.display()
            );
            let (loaded, path) = write_config(&text, &format!("eu8_grammar_{name}.json"))?;
            let words = ["--config".to_string(), path.display().to_string()];
            let cli = parse_server_cli(&words)?;
            let settings = model_settings(&loaded.file, &cli)?;
            // Through `basalt_backend` (the production path), not a direct
            // probe: the backend must be handed the probed set, and the
            // launch rendered from that set carries `--grammar on` iff the
            // binary lists `--grammar`.
            let CheckedBackend {
                known, flags_checked, ..
            } = basalt_backend(
                &loaded.models[0],
                settings.first(),
                &log_dir,
                0,
                false,
                &hardware,
                &mut ProbeCtx::production(&path),
            )?;
            assert_eq!(flags_checked, Some(true), "{name}: probed");
            assert_eq!(
                known.as_ref().is_some_and(|flags| flags.contains("--grammar")),
                want,
                "{name}: the backend's known set follows the probe"
            );
            let spec = flowtilla_engine::backend::LaunchSpec::from_model_spec(&loaded.models[0]);
            let opts = BasaltOptions {
                grammar: true,
                more_samplers: false,
                gbnf_grammar: false,
                debug: false,
                vision: basalt_vision(&loaded.models[0], settings.first(), false),
                cache_dir: PathBuf::from("/cache/eu8"),
            };
            let launches = argv::launch(&spec, &bin.display().to_string(), known.as_ref(), &opts);
            let has = launches
                .iter()
                .any(|l| l.argv.windows(2).any(|w| w == ["--grammar", "on"]));
            assert_eq!(has, want, "{name}: --grammar on iff the binary lists --grammar");
        }
        Ok(())
    }

    /// A `--config` file under `logs/tmp/pl1b` holding `text`, loaded with the
    /// server's card count so a shape ("any"/"all") expands over real cards
    /// (the books' own `read_models` passes the machine's card count), merged
    /// the way `read_models` merges them.
    fn merged(text: &str, file: &str, card_count: u32) -> Result<(LoadedConfig, Vec<ModelSettings>), String> {
        merged_with(text, file, card_count, &[])
    }

    /// [`merged`] with extra command-line words behind the `--config` (the
    /// `--lazy` of the drop tests).
    fn merged_with(
        text: &str,
        file: &str,
        card_count: u32,
        extra: &[&str],
    ) -> Result<(LoadedConfig, Vec<ModelSettings>), String> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/pl1b_book");
        std::fs::create_dir_all(&dir).map_err(|err| format!("the scratch dir {}: {err}", dir.display()))?;
        let path = dir.join(file);
        std::fs::write(&path, text).map_err(|err| format!("writing {}: {err}", path.display()))?;
        let loaded = load_config_file_with_profiles(&path, card_count)?;
        let mut words = vec!["--config".to_string(), path.display().to_string()];
        words.extend(extra.iter().map(|word| (*word).to_string()));
        let cli = parse_server_cli(&words)?;
        let settings = model_settings(&loaded.file, &cli)?;
        Ok((loaded, settings))
    }

    /// `PL1b`: a two-placement config books two placements - `LC5b`'s refusal
    /// is gone, the model is booked with both placement ids, and `multi`
    /// stands on through the placements share (one model, two placements).
    #[test]
    fn a_two_placement_config_books_two_placements() -> Result<(), String> {
        let text = r#"{"server": {"co-resident": true},
                       "models": [{"model": "packs/placed.basalt", "backend": "basalt",
                       "placements": [{"gpu": 0, "vision": "1"}, {"gpu": 1}]}]}"#;
        let (loaded, settings) = merged(text, "pl1b_two.json", 2)?;
        let mut setup = Setup::new(Config::default());
        let mut cfg = ServerConfig::default();
        let booked = book_settings(&mut setup, &mut cfg, &loaded, &settings)?;
        assert_eq!(booked.len(), 1, "one entry books one model");
        assert_eq!(booked[0].placements.len(), 2, "both placements are booked");
        assert_ne!(
            booked[0].placements[0].0, booked[0].placements[1].0,
            "each placement its own id"
        );
        assert!(config_multi(&settings), "two placements of one model are multi");
        Ok(())
    }

    /// `PL1b`: each placement's launch spec carries that variant's cards,
    /// gpu-mode and vision - the entry's own `--vision` standing where the
    /// placement writes none (the merged words' last `--vision` wins, as the
    /// engine reads them), one card standing alone with no gpu-mode, and the
    /// entry's pack and engine words the rest of the spec.
    #[test]
    fn each_placement_spec_carries_its_cards_gpu_mode_and_vision() -> Result<(), String> {
        let text = r#"{"server": {"co-resident": true},
                       "models": [{"model": "packs/placed.basalt", "backend": "basalt", "vision": "off",
                       "placements": [{"gpu": "0,1", "gpu-mode": "split", "gpu-share": "3,1"},
                                      {"gpu": 2, "vision": "dynamic"}]}]}"#;
        let (loaded, settings) = merged(text, "pl1b_specs.json", 4)?;
        let model = settings.first().ok_or("the entry merges into settings")?;
        assert_eq!(model.placements.len(), 2, "two written placements");
        assert_eq!(
            model.variants.len(),
            model.placements.len(),
            "one variant per placement"
        );
        let spec = &loaded.models[0];
        let multi = config_multi(&settings);
        let split = placement_launch(spec, &model.placements[0], &model.variants[0], multi);
        assert_eq!(split.cards, vec![0, 1], "the split's own cards");
        assert_eq!(split.gpu_mode.as_deref(), Some("split"), "the split's gpu-mode");
        assert_eq!(split.shares, vec![3.0, 1.0], "the split's shares, one per card");
        assert_eq!(
            split.vision.as_deref(),
            Some("off"),
            "the entry's vision stands where the placement writes none"
        );
        assert_eq!(split.model_path, spec.entry.path, "the entry's pack");
        assert_eq!(split.engine_words, spec.launch.engine_words, "the entry's engine words");
        let any = placement_launch(spec, &model.placements[1], &model.variants[1], multi);
        assert_eq!(any.cards, vec![2], "the second placement's card");
        assert_eq!(
            any.vision.as_deref(),
            Some("dynamic"),
            "the placement's own vision wins"
        );
        assert_eq!(any.gpu_mode, None, "one card stands alone with no gpu-mode");
        Ok(())
    }

    /// `PL1b`: a four-entry shape mirror of the live config BOOKS without a
    /// refusal - every entry carries placements (`DeepSeek-V4.1`'s
    /// split-then-any shape, `Qwen4-35B`'s any over every card, a vision
    /// model's per-variant cards, a two-card split ahead of one card), and
    /// `multi` stands on. It books, it does not BOOT: no `check_model`, no
    /// backend, no listener - the live config file itself is not in the repo,
    /// so this is the shape's booking, not a live boot proof.
    #[test]
    fn the_four_entry_shape_books_without_a_refusal() -> Result<(), String> {
        let text = r#"{"version": 2, "server": {"co-resident": true}, "engine": {},
            "models": [
                {"model": "packs/ds.basalt", "alias": "deepseek", "backend": "basalt",
                 "placements": [{"gpu": "all", "gpu-mode": "split"}, {"gpu": "any"}]},
                {"model": "packs/qwen4.basalt", "alias": "qwen4", "backend": "basalt",
                 "placements": [{"gpu": "any"}]},
                {"model": "packs/vision.basalt", "alias": "vision", "backend": "basalt", "vision": "dynamic",
                 "placements": [{"gpu": 0, "vision": "1"}, {"gpu": 1, "vision": "dynamic"}]},
                {"model": "packs/fourth.basalt", "alias": "fourth", "backend": "basalt",
                 "placements": [{"gpu": "0,1", "gpu-mode": "split"}, {"gpu": 2}]}]}"#;
        let (loaded, settings) = merged(text, "pl1b_live.json", 4)?;
        assert_eq!(settings.len(), 4, "the four entries merge");
        let mut setup = Setup::new(Config::default());
        let mut cfg = ServerConfig::default();
        let booked = book_settings(&mut setup, &mut cfg, &loaded, &settings)?;
        assert_eq!(booked.len(), 4, "all four book - `LC5b`'s refusal is gone");
        assert_eq!(
            booked[0].placements.len(),
            5,
            "the split plus one placement per card of the any"
        );
        assert_eq!(booked[1].placements.len(), 4, "the any stands for every card");
        assert_eq!(booked[2].placements.len(), 2, "the vision model's two placements");
        assert_eq!(booked[3].placements.len(), 2, "the split plus one card");
        assert!(config_multi(&settings), "four models are multi");
        Ok(())
    }

    /// `PL1b` review (MEDIUM): the lazy drop follows the FRONT placement's
    /// vision, and a dropped sidecar is an explicit off - never `None`, which
    /// the engine's fallback reads as "no mode" and relaunches the model-wide
    /// one. Case one: top-level `dynamic` with a placement `cpu` under
    /// `--lazy` - the sidecar drops, the spec says off, and the warning and
    /// the fact follow the placement. Case two: top-level sidecar with a
    /// placement `dynamic` - nothing drops, the spec keeps dynamic, and the
    /// model-wide figures no longer disagree with the launch.
    #[test]
    fn the_lazy_drop_follows_the_front_placement_vision() -> Result<(), String> {
        let text = r#"{"server": {"co-resident": true},
                       "models": [{"model": "packs/lazy.basalt", "backend": "basalt", "vision": "dynamic",
                       "placements": [{"gpu": "any", "vision": "cpu"}]}]}"#;
        let (loaded, settings) = merged_with(text, "pl1b_lazy_drop.json", 1, &["--lazy"])?;
        let model = settings.first().ok_or("the entry merges into settings")?;
        let multi = config_multi(&settings);
        assert!(!multi, "one model, one placement: the lazy drop stands");
        let spec = &loaded.models[0];
        let launch = placement_launch(spec, &model.placements[0], &model.variants[0], multi);
        assert_eq!(
            launch.vision.as_deref(),
            Some("off"),
            "the dropped sidecar is an explicit off, never None the fallback relaunches"
        );
        let (vision, dropped) = basalt_launch_vision(spec, Some(model), multi);
        assert!(
            matches!(vision, Vision::Off) && dropped,
            "the warning and the fact follow the front placement: {vision:?}, dropped {dropped}"
        );

        let text = r#"{"server": {"co-resident": true},
                       "models": [{"model": "packs/lazy2.basalt", "backend": "basalt", "vision": "1",
                       "placements": [{"gpu": "any", "vision": "dynamic"}]}]}"#;
        let (loaded, settings) = merged_with(text, "pl1b_lazy_dynamic.json", 1, &["--lazy"])?;
        let model = settings.first().ok_or("the entry merges into settings")?;
        let multi = config_multi(&settings);
        let spec = &loaded.models[0];
        let launch = placement_launch(spec, &model.placements[0], &model.variants[0], multi);
        assert_eq!(
            launch.vision.as_deref(),
            Some("dynamic"),
            "the placement's dynamic launches"
        );
        let (vision, dropped) = basalt_launch_vision(spec, Some(model), multi);
        assert!(
            matches!(vision, Vision::InEngine) && !dropped,
            "no drop, and the fact says the model has vision: {vision:?}, dropped {dropped}"
        );
        Ok(())
    }

    /// `PL1b` review (MEDIUM): a placement BOOKS its encoder card with its
    /// own - `_placement_cards`'s one set, for conflicts and watching - while
    /// its launch spec keeps the engine's cards alone.
    #[test]
    fn a_placement_books_its_encoder_card_with_its_own() -> Result<(), String> {
        let text = r#"{"server": {"co-resident": true},
                       "models": [{"model": "packs/fold.basalt", "backend": "basalt",
                       "placements": [{"gpu": 0, "vision": "1"}, {"gpu": 2}]}]}"#;
        let (loaded, settings) = merged(text, "pl1b_fold.json", 4)?;
        let model = settings.first().ok_or("the entry merges into settings")?;
        assert_eq!(
            flowtilla_server::startup::placement_folded_cards(&model.placements[0], &model.variants[0]),
            vec![0, 1],
            "the encoder card folds into the booked cards"
        );
        assert_eq!(
            flowtilla_server::startup::placement_folded_cards(&model.placements[1], &model.variants[1]),
            vec![2],
            "a placement without an encoder card books its own"
        );
        let launch = placement_launch(
            &loaded.models[0],
            &model.placements[0],
            &model.variants[0],
            config_multi(&settings),
        );
        assert_eq!(
            launch.cards,
            vec![0],
            "the launch carries the engine's cards, never the encoder's"
        );
        Ok(())
    }

    /// `PL1b` re-review (MEDIUM): the encoder card folds from the VARIANT's
    /// merged `--vision` - Python builds each variant from the entry's words,
    /// the placement's and the command line's - so the entry's `vision: "1"`
    /// gives the encoder card to every placement that writes none, in the
    /// booked cards and the watched ones alike, while the launch spec keeps
    /// the engine's cards alone.
    #[test]
    fn the_entry_vision_card_folds_into_every_unoverridden_placement() -> Result<(), String> {
        let text = r#"{"server": {"co-resident": true},
                       "models": [{"model": "packs/inherit.basalt", "backend": "basalt", "vision": "1",
                       "placements": [{"gpu": 0}, {"gpu": 2}]}]}"#;
        let (loaded, settings) = merged(text, "pl1b_inherit.json", 4)?;
        let model = settings.first().ok_or("the entry merges into settings")?;
        assert_eq!(
            flowtilla_server::startup::placement_folded_cards(&model.placements[0], &model.variants[0]),
            vec![0, 1],
            "the entry's encoder card folds where the placement writes none"
        );
        assert_eq!(
            flowtilla_server::startup::placement_folded_cards(&model.placements[1], &model.variants[1]),
            vec![2, 1],
            "the same for the second placement"
        );
        let launch = placement_launch(
            &loaded.models[0],
            &model.placements[0],
            &model.variants[0],
            config_multi(&settings),
        );
        assert_eq!(
            launch.vision.as_deref(),
            Some("1"),
            "the launch inherits the entry's mode"
        );
        assert_eq!(launch.cards, vec![0], "the launch carries the engine's cards alone");
        assert_eq!(
            flowtilla_server::startup::watched_cards(&settings),
            vec![0, 1, 2],
            "the sampler watches the folded cards, first seen first"
        );
        Ok(())
    }

    /// `PL1b` r3 review (LOW): the command line's `--vision` stands over the
    /// file's for every variant - the fold runs through the booked AND the
    /// watched cards - and a placement's own vision replaces the entry's
    /// encoder card.
    #[test]
    fn the_cli_vision_card_folds_and_a_placement_replaces_the_entry_s() -> Result<(), String> {
        // The command line's --vision stands over the file's for every variant.
        let text = r#"{"server": {"co-resident": true},
                       "models": [{"model": "packs/cli.basalt", "backend": "basalt",
                       "placements": [{"gpu": "any"}]}]}"#;
        let (_loaded, settings) = merged_with(text, "pl1b_cli.json", 4, &["--vision", "2"])?;
        let model = settings.first().ok_or("the entry merges into settings")?;
        assert_eq!(
            flowtilla_server::startup::placement_folded_cards(&model.placements[0], &model.variants[0]),
            vec![0, 2],
            "the command line's encoder card folds too"
        );
        assert_eq!(
            flowtilla_server::startup::watched_cards(&settings),
            vec![0, 2, 1, 3],
            "the CLI's encoder card folds into the watched cards too"
        );

        // A placement's own vision replaces the entry's encoder card.
        let text = r#"{"server": {"co-resident": true},
                       "models": [{"model": "packs/suppress.basalt", "backend": "basalt", "vision": "1",
                       "placements": [{"gpu": 0, "vision": "2"}, {"gpu": 3}]}]}"#;
        let (_loaded, settings) = merged(text, "pl1b_suppress.json", 4)?;
        let model = settings.first().ok_or("the entry merges into settings")?;
        assert_eq!(
            flowtilla_server::startup::placement_folded_cards(&model.placements[0], &model.variants[0]),
            vec![0, 2],
            "the placement's own vision replaces the entry's encoder card"
        );
        assert_eq!(
            flowtilla_server::startup::placement_folded_cards(&model.placements[1], &model.variants[1]),
            vec![3, 1],
            "the placement that writes none still inherits the entry's"
        );
        Ok(())
    }

    /// `PL1b` re-review (MEDIUM): a per-placement launch spec with no vision
    /// of its own does not fall back to the model-wide/front placement vision -
    /// Python builds the variant with the default off (`serve/server.py:443`) -
    /// so the second placement of `{"gpu":0,"vision":"1"}` + `{"gpu":1}` is
    /// explicitly off and launches with NO vision word even under the
    /// model-wide sidecar options.
    #[test]
    fn a_placement_without_vision_launches_without_one() -> Result<(), String> {
        let text = r#"{"server": {"co-resident": true},
                       "models": [{"model": "packs/novision.basalt", "backend": "basalt",
                       "placements": [{"gpu": 0, "vision": "1"}, {"gpu": 1}]}]}"#;
        let (loaded, settings) = merged(text, "pl1b_novision.json", 4)?;
        let model = settings.first().ok_or("the entry merges into settings")?;
        let multi = config_multi(&settings);
        let spec = &loaded.models[0];
        let front = placement_launch(spec, &model.placements[0], &model.variants[0], multi);
        assert_eq!(
            front.vision.as_deref(),
            Some("1"),
            "the front placement keeps its sidecar mode"
        );
        let second = placement_launch(spec, &model.placements[1], &model.variants[1], multi);
        assert_eq!(
            second.vision.as_deref(),
            Some("off"),
            "a placement that writes no vision is explicitly off, never the front's"
        );
        let opts = BasaltOptions {
            grammar: false,
            more_samplers: false,
            gbnf_grammar: false,
            debug: false,
            vision: Vision::Sidecar,
            cache_dir: PathBuf::from("/cache/pl1b"),
        };
        let argv = launch_argv(&second, &opts)?.argv;
        assert!(
            !argv
                .iter()
                .any(|word| word == "--vision-external" || word == "--vision"),
            "no vision word reaches the engine: {argv:?}"
        );
        Ok(())
    }

    /// `PL1b` r3 review (MEDIUM): the config reads a `--vision` mode
    /// case-insensitively and keeps the raw word in the placement's words, and
    /// the engine's reading normalizes case too - a placement `"OFF"` launches
    /// with NO vision word even under the model-wide sidecar options, and
    /// `"Dynamic"` launches the in-engine word over a sidecar option.
    #[test]
    fn mixed_case_placement_vision_launches_as_the_config_reads_it() -> Result<(), String> {
        let text = r#"{"server": {"co-resident": true},
                       "models": [{"model": "packs/case.basalt", "backend": "basalt",
                       "placements": [{"gpu": 0, "vision": "OFF"}, {"gpu": 1, "vision": "Dynamic"}]}]}"#;
        let (loaded, settings) = merged(text, "pl1b_case.json", 4)?;
        let model = settings.first().ok_or("the entry merges into settings")?;
        let multi = config_multi(&settings);
        let spec = &loaded.models[0];
        let opts = BasaltOptions {
            grammar: false,
            more_samplers: false,
            gbnf_grammar: false,
            debug: false,
            vision: Vision::Sidecar,
            cache_dir: PathBuf::from("/cache/pl1b"),
        };
        let off = placement_launch(spec, &model.placements[0], &model.variants[0], multi);
        let argv = launch_argv(&off, &opts)?.argv;
        assert!(
            !argv
                .iter()
                .any(|word| word == "--vision-external" || word == "--vision"),
            "the OFF placement launches with no vision word: {argv:?}"
        );
        let dynamic = placement_launch(spec, &model.placements[1], &model.variants[1], multi);
        let argv = launch_argv(&dynamic, &opts)?.argv;
        assert!(
            argv.iter().any(|word| word == "--vision"),
            "the Dynamic placement launches the in-engine word over a sidecar option: {argv:?}"
        );
        Ok(())
    }

    /// `PL1b` review (MEDIUM): the sampler watches every placement's cards -
    /// the encoder card folded in, each placement sorted, card 0 where a
    /// placement names none - and a plain model's `--gpu` word as before.
    #[test]
    fn the_sampler_watches_every_placement_card() -> Result<(), String> {
        let text = r#"{"server": {"co-resident": true},
                       "models": [
                           {"model": "packs/a.basalt", "backend": "basalt",
                            "placements": [{"gpu": "0,1", "gpu-mode": "split", "vision": "2"},
                                           {"gpu": 3}]},
                           {"model": "packs/b.basalt", "backend": "basalt", "gpu": "1,0"}]}"#;
        let (_loaded, settings) = merged(text, "pl1b_watched.json", 4)?;
        assert_eq!(
            flowtilla_server::startup::watched_cards(&settings),
            vec![0, 1, 2, 3],
            "every placement's cards with the encoder folded, then the plain model's (already seen)"
        );
        Ok(())
    }

    /// A test backend that reports the [`LaunchSpec`] of every start it takes
    /// over a channel, in order (the workspace bans the locks, so the
    /// recording rides the channel the test holds the reading end of).
    struct ArgvRecorder {
        /// The specs of the starts taken, in order, to the test.
        tx: mpsc::UnboundedSender<LaunchSpec>,
        /// The next pid to report, so each start's tree is its own.
        next_pid: AtomicU32,
    }

    impl ArgvRecorder {
        /// A recorder over the channel the test reads: the sending end and the
        /// reading end, the test keeping the latter.
        fn new() -> (Self, mpsc::UnboundedReceiver<LaunchSpec>) {
            let (tx, rx) = mpsc::unbounded_channel();
            (
                Self {
                    tx,
                    next_pid: AtomicU32::new(4000),
                },
                rx,
            )
        }
    }

    impl Backend for ArgvRecorder {
        /// Records the spec, reports one pid and comes up: the start's whole
        /// answer, so the load ends and the actor needs no clock to drive it.
        fn start(
            &self,
            spec: &LaunchSpec,
            generation: EngineGeneration,
            mut on_spawn: SpawnReport,
        ) -> impl Future<Output = EngineResult<Ready>> + Send {
            let _ = self.tx.send(spec.clone());
            let pid = self.next_pid.fetch_add(1, Ordering::SeqCst);
            on_spawn(Spawned {
                pids: vec![pid],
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
            "argv-recorder".to_string()
        }
    }

    /// Waits, bounded, for the next launch spec the recorder saw.
    async fn await_spec(rx: &mut mpsc::UnboundedReceiver<LaunchSpec>) -> Result<LaunchSpec, String> {
        match tokio::time::timeout(Duration::from_secs(30), rx.recv()).await {
            Ok(Some(spec)) => Ok(spec),
            Ok(None) => Err("the recorder ended before the launch".to_string()),
            Err(_) => Err("the actor never launched".to_string()),
        }
    }

    /// Waits, bounded, for one command's answer - the load's own waiter, the
    /// way the router tests' `settle` does - so the command's whole state has
    /// landed before the next one is sent.
    async fn answered(waiter: ReplyWaiter) -> Result<(), String> {
        match tokio::time::timeout(Duration::from_secs(30), waiter).await {
            Ok(reply) => reply.map(|_| ()).map_err(|err| format!("{err:?}")),
            Err(_) => Err("the actor never answered the waiter".to_string()),
        }
    }

    /// The engine launch one recorded launch spec renders - the same renderer
    /// the backend's start runs (`flowtilla_engine::basalt::argv::launch`),
    /// argv and environment together.
    fn launch_argv(
        spec: &LaunchSpec,
        opts: &BasaltOptions,
    ) -> Result<flowtilla_engine::basalt::argv::BasaltLaunch, String> {
        let mut launches = flowtilla_engine::basalt::argv::launch(spec, "/usr/bin/basalt", None, opts);
        if launches.len() == 1 {
            Ok(launches.remove(0))
        } else {
            Err("the launch rendered no engine".to_string())
        }
    }

    /// The `CUDA_VISIBLE_DEVICES` a launch's environment pins, as nvidia-smi
    /// numbers the engine's cards.
    fn env_card(launch: &flowtilla_engine::basalt::argv::BasaltLaunch) -> Option<&str> {
        launch
            .env
            .iter()
            .find(|(key, _)| key == "CUDA_VISIBLE_DEVICES")
            .map(|(_, value)| value.as_str())
    }

    /// True when `flag` and `value` stand side by side in the argv.
    fn has_pair(argv: &[String], flag: &str, value: &str) -> bool {
        argv.windows(2).any(|pair| pair[0] == flag && pair[1] == value)
    }

    /// Waits, bounded, until the model's engine reads down in the router's
    /// published figures - a replica's generation `None`, the unload's whole
    /// answer - before the next load is sent (the router tests' `await_engine`
    /// wait, which R1.6's round-robin move past the used placement stands
    /// behind).
    async fn await_engine_down(handle: &RouterHandle, name: &str) -> Result<(), String> {
        for _ in 0..6000 {
            let waiter = handle.views(Views::Telemetry).map_err(|err| format!("{err:?}"))?;
            let reply = tokio::time::timeout(Duration::from_secs(10), waiter)
                .await
                .map_err(|_| "the actor never answered the views read".to_string())?
                .map_err(|err| format!("{err:?}"))?;
            let Reply::Telemetry(telemetry) = reply else {
                return Err("the views read answers with its figures".to_string());
            };
            let generation = telemetry
                .models
                .iter()
                .find(|entry| entry.model == name)
                .and_then(|entry| entry.replicas.first())
                .and_then(|replica| replica.generation);
            if generation.is_none() {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        Err("the engine never read down".to_string())
    }

    /// `PL1b`: a spawn-level walk of the two placements' engines. The booked
    /// specs reach the actor through the start-up registry; the first load
    /// launches on the split - its cards renumbered, its gpu-mode, the
    /// sidecar's `--vision-external` - and after a holder model takes card 0
    /// (the split's cards no more free, rule R1.5 step 1 passing the group),
    /// the next load launches on the single card with the dynamic `--vision`:
    /// the argv each start renders carries THAT placement's vision and cards,
    /// and the engine's environment pins them - rendered under the model-wide
    /// options the backend really builds (the FRONT placement's sidecar), which
    /// the second launch beats with its own dynamic mode.
    #[tokio::test]
    async fn the_two_placements_launch_with_their_own_vision_and_cards() -> Result<(), String> {
        let text = r#"{"server": {"co-resident": true},
                       "models": [
                           {"model": "packs/holder.basalt", "backend": "basalt"},
                           {"model": "packs/placed.basalt", "backend": "basalt",
                            "placements": [{"gpu": "0,1", "gpu-mode": "split", "vision": "1"},
                                           {"gpu": 2, "vision": "dynamic"}]}]}"#;
        let (loaded, settings) = merged(text, "pl1b_launch.json", 4)?;
        let mut setup = Setup::new(Config::default());
        let mut cfg = ServerConfig::default();
        let booked = book_settings(&mut setup, &mut cfg, &loaded, &settings)?;
        let (registry, slots) =
            startup_registry(&mut setup, &booked, &settings).ok_or("the booked models and the start-up slots pair")?;
        let holder_replica = booked[0].replica;
        let placed_model = booked[1].model;
        let placed_replica = booked[1].replica;
        let (recorder, mut rx) = ArgvRecorder::new();
        let recorder = Arc::new(recorder);
        let fake = flowtilla_engine::fake::FakeBackend::builder("holder").build();
        let mut backends: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> = BTreeMap::new();
        backends.insert(holder_replica, Arc::new(fake) as Arc<dyn ReplicaBackend>);
        backends.insert(placed_replica, Arc::clone(&recorder) as Arc<dyn ReplicaBackend>);
        let handle = setup.spawn_with_registry(registry, backends, None, Hooks::logging());
        handle
            .hw(flowtilla_server::testing::machine_snapshot(4))
            .map_err(|err| err.to_string())?;
        report_slots(&handle.registry(), &slots, &[None, None]);

        // The first load: no holder yet, so the split - the first group - is
        // free and takes it.
        let turn = handle.ids().next_turn();
        let waiter = handle.load(turn, placed_model).map_err(|err| format!("{err:?}"))?;
        answered(waiter).await?;
        let first = await_spec(&mut rx).await?;

        // The holder takes card 0 - the split's cards are no more free - and
        // the next load falls to the single-card placement.
        let _waiter = handle
            .unload(placed_model, None, None, None)
            .map_err(|err| format!("{err:?}"))?;
        await_engine_down(&handle, &loaded.models[1].name).await?;
        let turn = handle.ids().next_turn();
        let waiter = handle.load(turn, booked[0].model).map_err(|err| format!("{err:?}"))?;
        answered(waiter).await?;
        let turn = handle.ids().next_turn();
        let waiter = handle.load(turn, placed_model).map_err(|err| format!("{err:?}"))?;
        answered(waiter).await?;
        let second = await_spec(&mut rx).await?;

        // The model-wide options the backend really builds: the FRONT
        // placement's vision (`PL1b`), not a test-only Off - the second launch
        // must beat the model-wide kind with its own.
        let multi = config_multi(&settings);
        let placed = settings.get(1).ok_or("the placed model's settings")?;
        let opts = BasaltOptions {
            grammar: false,
            more_samplers: false,
            gbnf_grammar: false,
            debug: false,
            vision: basalt_vision(&loaded.models[1], Some(placed), multi),
            cache_dir: PathBuf::from("/cache/pl1b"),
        };
        assert_eq!(
            opts.vision,
            Vision::Sidecar,
            "the model-wide options really are the front placement's sidecar - the second launch beats them with its own mode"
        );
        assert_the_two_launches(&first, &second, &opts)?;

        handle.stop().await.map_err(|err| format!("{err:?}"))?;
        Ok(())
    }

    /// Renders the two recorded launches under the model-wide options the
    /// backend really builds and pins what each carries: the split's cards
    /// renumbered as the plan's, its gpu-mode and the sidecar's word; the
    /// single card with the dynamic word beating the model-wide kind; and
    /// each engine's environment holding its own cards.
    fn assert_the_two_launches(first: &LaunchSpec, second: &LaunchSpec, opts: &BasaltOptions) -> Result<(), String> {
        assert_eq!(first.cards, vec![0, 1], "the split's engine cards reach the launch");
        assert_eq!(second.cards, vec![2], "the single card reaches the launch");
        let first_launch = launch_argv(first, opts)?;
        let argv1 = &first_launch.argv;
        assert!(
            has_pair(argv1, "--gpu", "0,1"),
            "the split's cards, renumbered as the plan's: {argv1:?}"
        );
        assert!(
            has_pair(argv1, "--gpu-mode", "split"),
            "the split's gpu-mode: {argv1:?}"
        );
        assert!(
            argv1.iter().any(|word| word == "--vision-external"),
            "the sidecar's vision word: {argv1:?}"
        );
        assert!(
            !argv1.iter().any(|word| word == "--vision"),
            "the sidecar is not the in-engine word: {argv1:?}"
        );
        assert_eq!(
            env_card(&first_launch),
            Some("0,1"),
            "the split's cards pinned in the engine's environment"
        );
        let second_launch = launch_argv(second, opts)?;
        let argv2 = &second_launch.argv;
        assert_eq!(
            env_card(&second_launch),
            Some("2"),
            "the single card pinned in its environment"
        );
        assert!(has_pair(argv2, "--gpu", "0"), "the single card, renumbered: {argv2:?}");
        assert!(
            !argv2.windows(2).any(|pair| pair[0] == "--gpu-mode"),
            "one card stands alone with no gpu-mode: {argv2:?}"
        );
        assert!(
            argv2.iter().any(|word| word == "--vision"),
            "the dynamic vision word: {argv2:?}"
        );
        assert!(
            !argv2.iter().any(|word| word == "--vision-external"),
            "the dynamic vision is not a sidecar: {argv2:?}"
        );

        Ok(())
    }

    /// A Basalt entry whose pack cannot be opened refuses the start naming
    /// the model and the pack error (PK2: the tokenizer, the dialect and the
    /// cache dir all come off the pack, `basalt @ 0db0a4faa,
    /// serve/server.py:419-434`; a pack that is not there refuses that model
    /// alone). The old `LC5b` test named a `--tokenizer` dir with a foreign
    /// `pre`; PK2 reads no `--tokenizer` for a Basalt model any more, and a
    /// qwen35 `pre` now boots as Qwen - the boot tests pin it.
    #[test]
    fn a_basalt_entry_whose_pack_cannot_be_opened_is_refused_naming_the_model() -> Result<(), String> {
        let text = r#"{"models": [{"model": "packs/ghost.basalt", "backend": "basalt"}]}"#;
        let (loaded, path) = write_config(text, "pk2_ghost.json")?;
        let words = [
            "--config".to_string(),
            path.display().to_string(),
            "--engine-bin".to_string(),
            "/nowhere/basalt".to_string(),
        ];
        let cli = parse_server_cli(&words)?;
        let settings = model_settings(&loaded.file, &cli)?;
        let mut setup = Setup::new(Config::default());
        let mut cfg = ServerConfig::default();
        let log_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/lc5b2_logs");
        let hardware: Arc<dyn Hardware> = Arc::new(FakeHardware::new());
        let err = book_and_check(&mut setup, &mut cfg, &loaded, &settings, &log_dir, &hardware, &path)
            .err()
            .ok_or("a missing pack must refuse the start")?;
        assert!(err.contains("ghost"), "the refusal names the model: {err}");
        assert!(
            err.contains("No such file or directory"),
            "the refusal carries the pack error's words: {err}"
        );
        Ok(())
    }

    /// ENGINE-FACTS P2a: the `--max-context` the model's engine is launched
    /// with, read off the merged words the way `flag_value` reads a flag
    /// (basalt @ 0db0a4faa serve/engine/flags.py:10-13) for `self.max_context`
    /// at `serve/engine/process.py:317` - the LAST word wins, a word that is
    /// not a number reads 0, and no word at all reads 0.
    #[test]
    fn configured_context_reads_the_last_max_context() -> Result<(), String> {
        assert_eq!(
            configured_context(Some(&settings(&["--max-context", "8192"])?)),
            8192,
            "the flag's own word"
        );
        assert_eq!(
            configured_context(Some(&settings(&["--max-context", "4096", "--max-context", "8192"])?)),
            8192,
            "the LAST --max-context wins, flag_value's rule"
        );
        assert_eq!(
            configured_context(Some(&settings(&[])?)),
            0,
            "no --max-context word names no context"
        );
        assert_eq!(
            configured_context(Some(&settings(&["--max-context", "many"])?)),
            0,
            "a word that is not a number reads 0"
        );
        assert_eq!(configured_context(None), 0, "a model with no settings reads 0");
        Ok(())
    }

    /// ENGINE-FACTS P2a's fit set: `checked_books` hands
    /// `EngineFacts::from_table` the models whose merged words carry
    /// `--fit-max-tokens` (a per-model switch, basalt @ 0db0a4faa
    /// serve/config.py:785-786, which the Python carries to
    /// `Service.fit_max_tokens` at serve/server.py:501) and leaves the others
    /// out. Both entries book for real here: the tiny qwen4 pack at
    /// `tests/data/lc5b_tok` builds the kit, so the table is the production
    /// one, not a refusal's.
    #[test]
    fn the_fit_set_names_the_models_whose_words_ask_for_it() -> Result<(), String> {
        let tokenizer = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/lc5b_tok");
        let text = format!(
            r#"{{"server": {{"tokenizer": "{}"}}, "models": [{{"model": "packs/fit.basalt",
               "fit-max-tokens": true}}, {{"model": "packs/nofit.basalt"}}]}}"#,
            tokenizer.display()
        );
        let (loaded, path) = write_config(&text, "efp2a_fit.json")?;
        let mut words = vec!["--config".to_string(), path.display().to_string()];
        words.push("--engine-bin".to_string());
        words.push("/nowhere/basalt".to_string());
        let cli = parse_server_cli(&words)?;
        let settings = model_settings(&loaded.file, &cli)?;
        let mut setup = Setup::new(Config::default());
        let mut cfg = ServerConfig::default();
        let log_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/efp2a_fit_logs");
        let hardware: Arc<dyn Hardware> = Arc::new(FakeHardware::new());
        let _books = checked_books(&mut setup, &mut cfg, &loaded, &settings, &log_dir, &hardware, &path)?;
        let (fit, nofit) = (cfg.models[0].0, cfg.models[1].0);
        assert!(
            cfg.engine_facts.fit_max_tokens(fit),
            "the model whose words carry --fit-max-tokens is in the set"
        );
        assert!(
            !cfg.engine_facts.fit_max_tokens(nofit),
            "a model without the switch is not in the set"
        );
        Ok(())
    }

    /// B2: `checked_books` wires each checked Basalt model's text port into
    /// `cfg.model_text`, keyed by the booked model - the table the four text
    /// routes (`/tokenize`, `/detokenize`, `/apply-template`,
    /// `/v1/messages/count_tokens`) read - and a model whose checks failed has
    /// no backend and so no port either (its routes keep the port-less 503).
    /// The first model's pack is [`efp3a_pack`]'s tiny qwen4 pack, whose kit
    /// builds for real, so the wired port is the production one; the second is
    /// a pack that does not exist, whose check refuses the model alone.
    #[test]
    fn the_text_port_table_holds_one_port_per_checked_model_and_none_for_a_failed_one() -> Result<(), String> {
        let pack = efp3a_pack("b2ports")?;
        let text = format!(r#"{{"models": [{{"model": "{pack}"}}, {{"model": "packs/ghost.basalt"}}]}}"#);
        let (loaded, path) = write_config(&text, "b2_ports.json")?;
        let mut words = vec!["--config".to_string(), path.display().to_string()];
        words.push("--engine-bin".to_string());
        words.push("/nowhere/basalt".to_string());
        let cli = parse_server_cli(&words)?;
        let settings = model_settings(&loaded.file, &cli)?;
        let mut setup = Setup::new(Config::default());
        let mut cfg = ServerConfig::default();
        let log_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/b2_ports_logs");
        let hardware: Arc<dyn Hardware> = Arc::new(FakeHardware::new());
        let (_books, _backends, failures) =
            checked_books(&mut setup, &mut cfg, &loaded, &settings, &log_dir, &hardware, &path)?;
        let (checked, failed) = (cfg.models[0].0, cfg.models[1].0);
        assert!(failures[0].is_none(), "the tiny pack's model checks: {:?}", failures[0]);
        assert!(
            failures[1].is_some(),
            "the missing pack refuses its model: {:?}",
            failures[1]
        );
        assert_eq!(
            cfg.model_text.len(),
            1,
            "one port per checked model, none for a failed one"
        );
        let port = cfg
            .model_text
            .get(&checked)
            .ok_or_else(|| "the checked model's port is wired".to_string())?;
        // The wired port is the production one: the pack's own tokenizer
        // answers (the tiny qwen4 vocab's "hello" is five byte tokens).
        assert_eq!(
            port.tokenize("hello", true),
            vec![104, 101, 108, 108, 111],
            "the wired port tokenizes with the pack's tokenizer"
        );
        assert!(
            !cfg.model_text.contains_key(&failed),
            "a model whose checks failed carries no port"
        );
        Ok(())
    }

    /// ENGINE-FACTS P3a-2a's harness: the config `text` written by
    /// [`write_config`], parsed and checked the way `run` does it, answered
    /// with the `ServerConfig` whose `engine_facts` table [`checked_books`]
    /// filled. The checks build the real kit from the tiny qwen4 pack at
    /// `tests/data/lc5b_tok`, so the table is the production one, not a
    /// refusal's.
    fn checked_cfg(text: &str, name: &str, logs: &str) -> Result<ServerConfig, String> {
        let (loaded, path) = write_config(text, name)?;
        let mut words = vec!["--config".to_string(), path.display().to_string()];
        words.push("--engine-bin".to_string());
        words.push("/nowhere/basalt".to_string());
        let cli = parse_server_cli(&words)?;
        let settings = model_settings(&loaded.file, &cli)?;
        let mut setup = Setup::new(Config::default());
        let mut cfg = ServerConfig::default();
        let log_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../logs/tmp/{logs}"));
        let hardware: Arc<dyn Hardware> = Arc::new(FakeHardware::new());
        let (_books, _backends, failures) =
            checked_books(&mut setup, &mut cfg, &loaded, &settings, &log_dir, &hardware, &path)?;
        if let Some(reason) = failures.into_iter().flatten().next() {
            return Err(format!("the fixture's own model check refused: {reason}"));
        }
        Ok(cfg)
    }

    /// The machine the reader tests hand [`parked_footprint_reader`]: a fake
    /// the tests script, coerced to the trait the server carries.
    fn fake_machine(scripted: FakeHardware) -> Arc<dyn Hardware> {
        Arc::new(scripted)
    }

    /// CC1 sleep slice A: the parked-footprint reader [`parked_footprint_reader`]
    /// installs is Python's `vram.process_by_gpu` (`serve/util/vram.py:55-67`,
    /// measured at sleep, `serve/engine/process.py:798`): the MiB the pid holds
    /// per card, keyed by the NVML index, the same-pid entries of one card
    /// summed (`vram.py:66`), a card the pid is not on skipped (`vram.py:63`),
    /// and one unreadable amount - or a card list that fails - answering empty,
    /// which the wake check passes on as Python's `None` does
    /// (`serve/service.py:847`: `if not parked: return None`).
    #[test]
    fn the_parked_reader_answers_python_s_process_by_gpu() {
        let machine = FakeHardware::new();
        machine.set_cards(vec![CardReading {
            nvml_index: 0,
            cuda_index: Some(1),
            total_mib: Some(80_000),
            free_mib: Some(40_000),
            processes: Some(vec![
                GpuProcess {
                    pid: 7,
                    used_mib: Some(1024),
                },
                GpuProcess {
                    pid: 7,
                    used_mib: Some(8),
                },
                GpuProcess {
                    pid: 8,
                    used_mib: Some(5),
                },
            ]),
        }]);
        let hardware = fake_machine(machine);
        let reader = parked_footprint_reader(&hardware);
        assert_eq!(
            reader(7),
            vec![(0, 1032)],
            "the pid's two entries sum, on the NVML index"
        );
        assert_eq!(reader(8), vec![(0, 5)], "the other process keeps its own card line");
        assert_eq!(
            reader(99),
            Vec::<(u32, u64)>::new(),
            "a pid no card lists holds nothing"
        );

        // One unreadable amount makes the WHOLE answer empty, as Python's
        // `None` does (`vram.py:64-65`) - never a partial sum.
        let machine = FakeHardware::new();
        machine.set_cards(vec![CardReading {
            nvml_index: 0,
            cuda_index: None,
            total_mib: None,
            free_mib: None,
            processes: Some(vec![GpuProcess { pid: 7, used_mib: None }]),
        }]);
        let reader = parked_footprint_reader(&fake_machine(machine));
        assert_eq!(reader(7), Vec::<(u32, u64)>::new(), "unknown is empty, never zero-held");

        // A card list that fails answers empty too (Python's `_Nvml` failing:
        // `processes()` returns `[]`, `vram.py:31-33`).
        let machine = FakeHardware::new();
        machine.set_cards(vec![CardReading {
            nvml_index: 0,
            cuda_index: None,
            total_mib: None,
            free_mib: None,
            processes: Some(vec![GpuProcess {
                pid: 7,
                used_mib: Some(10),
            }]),
        }]);
        machine.fail_next_cards();
        let reader = parked_footprint_reader(&fake_machine(machine));
        assert_eq!(reader(7), Vec::<(u32, u64)>::new(), "a failed reading measures nothing");
    }

    /// B3 (`docs/design.md` §3.4): the wiring `run` uses for the card
    /// sampler - [`spawn_cards_sampler`] over the machine and the router
    /// handle - refreshes the router's card view from a scripted machine:
    /// the boot reading ([`first_snapshot`], the same composition the
    /// sampler reads with) stands until the first tick, and the tick's
    /// reading replaces it in the view the `/v1/cards` route reads. The test
    /// drives the production wiring function itself with a fake machine and
    /// one resident model, through the router's own view door - no HTTP, no
    /// real cards, no telemetry.
    #[tokio::test]
    async fn the_run_cards_wiring_refreshes_the_cards_view() -> Result<(), String> {
        // A router with one resident model and the boot reading `run` pushes.
        let mut setup = Setup::new(Config::default());
        let (_model, _replica, _generation) = setup.resident("wired", 0, 4242);
        let handle = setup.spawn(BTreeMap::new(), None, Hooks::logging());
        let boot_machine: Arc<dyn Hardware> = fake_machine({
            let boot = FakeHardware::new();
            boot.set_card_count(1);
            boot.set_cards(vec![CardReading {
                nvml_index: 0,
                cuda_index: Some(0),
                total_mib: Some(24_576),
                free_mib: Some(20_000),
                processes: Some(Vec::new()),
            }]);
            boot
        });
        handle
            .hw(first_snapshot(&boot_machine, Instant::now()))
            .map_err(|err| err.to_string())?;

        // The scripted machine - the resident's card at a different figure -
        // and the sampler wiring `run` runs.
        let machine: Arc<dyn Hardware> = fake_machine({
            let scripted = FakeHardware::new();
            scripted.set_card_count(1);
            scripted.set_cards(vec![CardReading {
                nvml_index: 0,
                cuda_index: Some(0),
                total_mib: Some(24_576),
                free_mib: Some(11_111),
                processes: Some(Vec::new()),
            }]);
            scripted
        });
        let sampler = spawn_cards_sampler(&handle, &machine);

        // The view follows the first tick's reading, bounded: the production
        // period is a second, so the wait stands well past one tick.
        for _ in 0..1200 {
            let waiter = handle.views(Views::Cards).map_err(|err| err.to_string())?;
            let reply = tokio::time::timeout(Duration::from_secs(5), waiter)
                .await
                .map_err(|_| "the actor never answered the views read".to_string())?
                .map_err(|err| err.to_string())?;
            let Reply::Cards(rows) = reply else {
                return Err("the views read answers with its figures".to_string());
            };
            if rows.iter().any(|row| row.card == 0 && row.free_mib == Some(11_111)) {
                sampler.stop().await;
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        sampler.stop().await;
        Err("the cards view never carried the scripted reading".to_string())
    }

    /// CC1 sleep slice A: what this proves is the capability/driver WIRING -
    /// [`basalt_backend`] installs the real CUDA driver (`suspend_cuda`), and a
    /// sleep asked of a never-started engine through `sleep_op` passes the
    /// driver's availability gate: `Died` (the process is gone,
    /// `sleep_park.rs:43-50`) where the unwired default answers `Unsupported`,
    /// and on a machine without the driver `Unsupported` exactly as the absent
    /// default did. It does NOT exercise the admin `/sleep` `/wake` routes or a
    /// real suspension - those need the running engine and the GPU window.
    #[tokio::test]
    async fn basalt_backend_wires_the_real_driver_so_a_sleep_reaches_its_gate() -> Result<(), String> {
        let pack = efp3a_pack("sleepwire")?;
        let text = format!(r#"{{"models": [{{"model": "{pack}"}}]}}"#);
        let (loaded, path) = write_config(&text, "cc1_sleepwire.json")?;
        let mut words = vec!["--config".to_string(), path.display().to_string()];
        words.push("--engine-bin".to_string());
        words.push("/nowhere/basalt".to_string());
        let cli = parse_server_cli(&words)?;
        let settings = model_settings(&loaded.file, &cli)?;
        let log_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/cc1_sleepwire_logs");
        let hardware = fake_machine(FakeHardware::new());
        let CheckedBackend { backend, .. } = basalt_backend(
            &loaded.models[0],
            settings.first(),
            &log_dir,
            0,
            false,
            &hardware,
            &mut ProbeCtx::production(&path),
        )?;
        let asked = backend.sleep_op(Box::new(|_parked| true)).await;
        if CudaDriver::new().available() {
            // The real driver is installed and available: the gate passed and
            // the sleep met the engine's absence - `Died`, never `Unsupported`.
            match asked {
                Err(EngineError::Died { .. }) => {}
                other => return Err(format!("the wired driver's sleep answered {other:?}, not Died")),
            }
        } else {
            // No `libcuda.so.1` (or `cuInit(0)` failed) here: the real driver
            // answers unavailable, exactly as the absent default did.
            match asked {
                Err(EngineError::Unsupported(_)) => {}
                other => {
                    return Err(format!(
                        "the unavailable driver's sleep answered {other:?}, not Unsupported"
                    ))
                }
            }
        }
        Ok(())
    }

    /// The PK2 fixture the P3a vision tests need: a REAL minimal Basalt pack at
    /// `logs/tmp/efp3a_rebase/<name>-<pid>-<n>.basalt` (one file per call, see
    /// below), answered as the path the config's `model` word names. PK2 made the model path the pack: [`basalt_backend`]
    /// opens `spec.entry.path` and takes the tokenizer from the pack's
    /// `tokenizer/*` sections (`basalt @ 0db0a4faa serve/server.py:419-434`), so
    /// `server.tokenizer` is not read any more and a config naming a pack that
    /// is not there refuses the model BEFORE the vision fill - the vision fact
    /// of a refused model stays unwired. The pack carries the `qwen4exp` meta
    /// with the `qwen4` chat protocol (`dialect_for` answers Qwen4, the dialect
    /// the tiny qwen4 tokenizer of `tests/data/lc5b_tok` shapes) and the four
    /// tiny tokenizer sections as its `tokenizer/*` sections; no
    /// `chat_template.jinja`, so the bundled template's dialect stands. The
    /// layout is `tests/pk2_pack_boot/support.rs` `write_pack` (basalt @
    /// 0db0a4faa `tools/model_file.py` 21-32): the header, the section index
    /// inside the first 64 KiB, the sections right after, `file_bytes` the whole
    /// file.
    fn efp3a_pack(name: &str) -> Result<String, String> {
        const META: &[u8] =
            br#"{"name":"efp3a","gguf_kv":{"general.architecture":"qwen4exp","tokenizer.chat_protocol":"qwen4"}}"#;
        efp3a_pack_secs(name, META, &[])
    }

    /// A Qwen-dialect pack for the Jinja render's facts (the review's MEDIUM
    /// (2a)): the same minimal layout with a `qwen35moe` meta and NO chat
    /// protocol - `dialect_for` answers the plain Qwen dialect (`QWEN_ARCHS`
    /// without the Qwen4 signal) - plus the pack's own
    /// `tokenizer/chat_template.jinja` (`pack_dialect` reads it and `render_of`
    /// builds a `QwenRenderer` over it), so the booked `chat_template`
    /// fact is the template's own source text.
    fn efp3a_qwen_pack(name: &str, template: &str) -> Result<String, String> {
        const META: &[u8] = br#"{"name":"efp3a","gguf_kv":{"general.architecture":"qwen35moe"}}"#;
        efp3a_pack_secs(
            name,
            META,
            &[("tokenizer/chat_template.jinja", template.as_bytes().to_vec())],
        )
    }

    /// The pack writer's body, parameterized: `meta`'s bytes and any `extra`
    /// sections on the fixture's layout.
    fn efp3a_pack_secs(name: &str, meta: &[u8], extra: &[(&str, Vec<u8>)]) -> Result<String, String> {
        static WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        const HEADER_BYTES: usize = 65_536;
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/efp3a_rebase");
        std::fs::create_dir_all(&dir).map_err(|err| format!("the pack dir {}: {err}", dir.display()))?;
        let tok = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/lc5b_tok");
        let wide = |n: usize| -> Result<u64, String> { u64::try_from(n).map_err(|err| err.to_string()) };
        let mut secs: Vec<(&str, Vec<u8>)> = vec![("meta", meta.to_vec())];
        for (section, file) in [
            ("tokenizer/vocab.json", "vocab.json"),
            ("tokenizer/merges.txt", "merges.txt"),
            ("tokenizer/token_type.json", "token_type.json"),
            ("tokenizer/tokenizer.json", "tokenizer.json"),
        ] {
            let path = tok.join(file);
            let data = std::fs::read(&path).map_err(|err| format!("the tokenizer file {}: {err}", path.display()))?;
            secs.push((section, data));
        }
        secs.extend_from_slice(extra);
        let mut index: Vec<u8> = Vec::new();
        let mut body: Vec<u8> = Vec::new();
        let mut offset = wide(HEADER_BYTES)?;
        for (section, data) in &secs {
            let mut entry = [0u8; 128];
            entry[..section.len()].copy_from_slice(section.as_bytes());
            entry[64..72].copy_from_slice(&offset.to_le_bytes());
            entry[72..80].copy_from_slice(&wide(data.len())?.to_le_bytes());
            entry[80..112].copy_from_slice(&flowtilla_engine::basalt::pack::sha256(data));
            index.extend_from_slice(&entry);
            body.extend_from_slice(data);
            offset += wide(data.len())?;
        }
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(b"BASALTMF");
        out.extend_from_slice(&2u32.to_le_bytes());
        let n = u32::try_from(secs.len()).map_err(|err| err.to_string())?;
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        out.extend_from_slice(&[0u8; 40]);
        out.extend_from_slice(&index);
        out.resize(HEADER_BYTES, 0);
        out.extend_from_slice(&body);
        // One file per CALL: the tests run side by side - `cargo nextest` gives
        // each test a process of its own, `cargo test` a thread of the one
        // process - and several of them ask for the same pack, so a shared name
        // would let one test's write be caught mid-flight by another test's
        // `Pack::open` (the half-written pack refuses the model and its vision
        // fact never gets filled). The process id tells the runs apart, the
        // counter the calls of one run.
        let tag = WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = dir.join(format!("{name}-{}-{tag}.basalt", std::process::id()));
        std::fs::write(&path, &out).map_err(|err| format!("the pack {}: {err}", path.display()))?;
        Ok(path.display().to_string())
    }

    /// ENGINE-FACTS P3a-2a's V1: each Basalt model's vision fact is "vision is
    /// not None" AFTER the lazy drop (`basalt @ 0db0a4faa serve/server.py
    /// 369-375, 438-453, 441-442; serve/service.py 1507-1508`): `dynamic`
    /// encodes in the engine (Some(true)), no vision word is none (Some(false))
    /// and a sidecar `cpu` stays on for a server that is not lazy (Some(true)).
    #[test]
    fn each_basalt_models_vision_fact_follows_its_launch_vision() -> Result<(), String> {
        let dynamic_pack = efp3a_pack("dyn")?;
        let plain = efp3a_pack("plain")?;
        let sidecar = efp3a_pack("sidecar")?;
        let text = format!(
            r#"{{"models": [
               {{"model": "{dynamic_pack}", "vision": "dynamic"}},
               {{"model": "{plain}"}},
               {{"model": "{sidecar}", "vision": "cpu"}}]}}"#
        );
        let cfg = checked_cfg(&text, "efp3a2a_v1.json", "efp3a2a_v1_logs")?;
        assert_eq!(
            cfg.engine_facts.vision(cfg.models[0].0),
            Some(true),
            "dynamic encodes in the engine: vision is not None"
        );
        assert_eq!(
            cfg.engine_facts.vision(cfg.models[1].0),
            Some(false),
            "no vision word is none: the fact is Some(false)"
        );
        assert_eq!(
            cfg.engine_facts.vision(cfg.models[2].0),
            Some(true),
            "a sidecar stays on: the server is not lazy"
        );
        Ok(())
    }

    /// ENGINE-FACTS P3a-2a's V2: a lazy SINGLE model's sidecar is dropped to no
    /// vision (`basalt @ 0db0a4faa serve/server.py 441-442`: `if a.lazy and not
    /// multi: drop_sidecar_vision(cfg)`, 369-375: "lazy loading drops a sidecar
    /// image encoder, vision off; --vision dynamic stays on"), while `dynamic`
    /// stays on.
    #[test]
    fn a_lazy_single_model_sidecar_is_dropped_to_no_vision() -> Result<(), String> {
        let sidecar = efp3a_pack("sidecar")?;
        let lazy = format!(r#"{{"server": {{"lazy": true}}, "models": [{{"model": "{sidecar}", "vision": "cpu"}}]}}"#);
        let cfg = checked_cfg(&lazy, "efp3a2a_v2_lazy.json", "efp3a2a_v2_logs")?;
        assert_eq!(
            cfg.engine_facts.vision(cfg.models[0].0),
            Some(false),
            "lazy and not multi drops the sidecar: vision is none"
        );
        let dynamic_pack = efp3a_pack("dyn")?;
        let dynamic = format!(
            r#"{{"server": {{"lazy": true}}, "models": [{{"model": "{dynamic_pack}", "vision": "dynamic"}}]}}"#
        );
        let cfg = checked_cfg(&dynamic, "efp3a2a_v2_dyn.json", "efp3a2a_v2_dyn_logs")?;
        assert_eq!(
            cfg.engine_facts.vision(cfg.models[0].0),
            Some(true),
            "lazy does not drop dynamic: it encodes inside the engine"
        );
        Ok(())
    }

    /// A `tracing_subscriber::fmt` writer that forwards every slice it is given
    /// over a sync channel, so a test can install it as its default subscriber's
    /// writer (`tracing::subscriber::with_default`) and read the captured lines
    /// back afterwards. The channel is the workspace's answer to the
    /// shared-memory locks (`clippy.toml`: "use channels or task-local state
    /// instead"), the way `tests/logs_tm6_layer.rs` captures its layer's lines;
    /// `Clone` hands the same sender to every writer the subscriber makes, and
    /// the capacity is one no test fills, so `try_send` always lands.
    #[derive(Clone)]
    struct Capture(SyncSender<Vec<u8>>);

    impl std::io::Write for Capture {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0
                .try_send(buf.to_vec())
                .map_err(|_| std::io::Error::other("the capture channel is full or closed"))?;
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl tracing_subscriber::fmt::MakeWriter<'_> for Capture {
        type Writer = Capture;

        fn make_writer(&self) -> Capture {
            self.clone()
        }
    }

    /// Every slice the capture sent, in order, as one text.
    fn captured_text(rx: &Receiver<Vec<u8>>) -> String {
        let mut bytes = Vec::new();
        while let Ok(chunk) = rx.try_recv() {
            bytes.extend_from_slice(&chunk);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// The integrator's fix (efp3a2afix1): a lazy single-model sidecar's drop
    /// prints its warning EXACTLY ONCE through the whole `checked_books` flow -
    /// `check_model` builds the backend, and `basalt_vision` inside
    /// `basalt_backend` is the ONE place that warns (Python's ONE print,
    /// `basalt @ 0db0a4faa serve/server.py:374`, called once per model at
    /// 441-442), while the engine-facts fill asks the PURE
    /// [`basalt_launch_vision`], which does not log. The answer is unchanged
    /// from V2: the sidecar is dropped and the model's vision fact is
    /// `Some(false)`.
    #[test]
    fn a_lazy_single_model_sidecar_warns_once_and_is_dropped_to_no_vision() -> Result<(), String> {
        let sidecar = efp3a_pack("sidecar")?;
        let lazy = format!(r#"{{"server": {{"lazy": true}}, "models": [{{"model": "{sidecar}", "vision": "cpu"}}]}}"#);
        let (tx, rx) = sync_channel::<Vec<u8>>(64);
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(Capture(tx))
            .finish();
        let mut checked: Option<ServerConfig> = None;
        tracing::subscriber::with_default(subscriber, || -> Result<(), String> {
            checked = Some(checked_cfg(
                &lazy,
                "efp3a2afix1_warns_once.json",
                "efp3a2afix1_warns_once_logs",
            )?);
            Ok(())
        })?;
        let cfg = checked.ok_or("the checked config never came back")?;
        let text = captured_text(&rx);
        let phrase = "lazy loading drops a sidecar image encoder";
        let hits = text.matches(phrase).count();
        assert_eq!(
            hits, 1,
            "the drop's line prints exactly once (once per model, from \
             basalt_vision in basalt_backend), got {hits}:\n{text}"
        );
        assert_eq!(
            cfg.engine_facts.vision(cfg.models[0].0),
            Some(false),
            "lazy and not multi drops the sidecar: vision is none"
        );
        Ok(())
    }

    /// ENGINE-FACTS P3a-2a's V3: a lazy SET keeps its sidecars - `multi` is the
    /// Python's own (more than one configured model, `basalt @ 0db0a4faa
    /// serve/server.py:607`), and `drop_sidecar_vision` is called only `if a.lazy
    /// and not multi` (441-442): the first model's `cpu` sidecar stays
    /// (Some(true)), the second's absence of vision stands none (Some(false)).
    #[test]
    fn a_lazy_set_keeps_its_sidecar() -> Result<(), String> {
        let sidecar = efp3a_pack("sidecar")?;
        let plain = efp3a_pack("plain")?;
        let text = format!(
            r#"{{"server": {{"lazy": true}}, "models": [
               {{"model": "{sidecar}", "vision": "cpu"}},
               {{"model": "{plain}"}}]}}"#
        );
        let cfg = checked_cfg(&text, "efp3a2a_v3.json", "efp3a2a_v3_logs")?;
        assert_eq!(
            cfg.engine_facts.vision(cfg.models[0].0),
            Some(true),
            "a multi set keeps the sidecar: vision is not None"
        );
        assert_eq!(
            cfg.engine_facts.vision(cfg.models[1].0),
            Some(false),
            "a model with no vision word is none"
        );
        Ok(())
    }

    /// The review's MEDIUM (1): the static `model_path` is the engine's
    /// `--model` BYTE for byte - and the launch renders that word through
    /// `std::path::absolute` (argv.rs's `launch`, the Python's `os.path.abspath`,
    /// `modelfile.py:101`), while the facts once recorded the raw spec path, so
    /// a RELATIVE, dotted `model` word made `/props` and the engine's argv
    /// disagree. The loader joins the config's model word onto the config file's
    /// OWN directory (`flowtilla-config` schema.rs 899, `here` the
    /// canonicalized config dir at 628-631), so the booked spec's path carries
    /// the config dir plus the dotted word - and `absolute` strips the `.`
    /// segments the raw string keeps. Both sides read the ONE helper
    /// ([`flowtilla_engine::basalt::argv::absolute_model_path`]) now: this pins
    /// the booked fact and the launch's own argv together on a relative, dotted
    /// path that exists.
    #[test]
    fn the_static_model_path_is_the_launch_absolute_path_byte_for_byte() -> Result<(), String> {
        let pack = efp3a_pack("relpath")?;
        // The config dir `checked_cfg`'s `write_config` writes into, canonicalized
        // the way the loader canonicalizes the config file itself.
        let config_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/lc5b2_book");
        std::fs::create_dir_all(&config_dir).map_err(|err| err.to_string())?;
        let config_dir = std::fs::canonicalize(&config_dir).map_err(|err| err.to_string())?;
        let pack_path = std::fs::canonicalize(&pack).map_err(|err| err.to_string())?;
        let rel = relative_dotted(&config_dir, &pack_path);
        assert!(rel.starts_with("./"), "the word is relative and dotted: {rel}");
        // The loader's join (`here.join(expanduser(&model))`): the spec's own path.
        let joined = config_dir.join(&rel).to_string_lossy().into_owned();
        assert_ne!(joined, rel, "the join is not the raw word");
        let text = format!(r#"{{"models": [{{"model": "{rel}"}}]}}"#);
        let cfg = checked_cfg(&text, "efp3_relpath.json", "efp3_relpath_logs")?;
        let facts = cfg
            .engine_facts
            .of_model(cfg.models[0].0)
            .ok_or("the booked model has no facts")?;
        let expected = flowtilla_engine::basalt::argv::absolute_model_path(&joined);
        assert_ne!(
            facts.model_path.as_deref(),
            Some(joined.as_str()),
            "the fact is not the spec path raw - the launch's absolute strips what the raw string keeps"
        );
        assert_eq!(
            facts.model_path.as_deref(),
            Some(expected.as_str()),
            "the booked model_path is the launch's absolute path"
        );
        // The launch side of the same equality: argv's --model carries the
        // helper's answer for the spec's own path.
        let spec = LaunchSpec::new("m", joined.clone());
        let opts = BasaltOptions {
            grammar: true,
            more_samplers: false,
            gbnf_grammar: false,
            debug: false,
            vision: Vision::Off,
            cache_dir: std::path::PathBuf::from("/cache"),
        };
        let launches = flowtilla_engine::basalt::argv::launch(&spec, "/nowhere/basalt", None, &opts);
        let one = launches.first().ok_or("the launch produced no argv")?;
        let at = one
            .argv
            .iter()
            .position(|word| word == "--model")
            .ok_or("no --model word")?;
        let model_word = one.argv.get(at + 1).ok_or("the --model word carries no value")?;
        assert_eq!(model_word, &expected, "the launch's --model is the helper's answer");
        assert_eq!(
            facts.model_path.as_deref(),
            Some(model_word.as_str()),
            "/props' model_path and the engine's --model are byte for byte"
        );
        Ok(())
    }

    /// The pack's path as a RELATIVE, dotted string from `cwd`: `./` plus the
    /// `..`-hopping path - the `.` segment is what `absolute` normalizes, and
    /// the `..` hops make the string differ from the raw absolute one whatever
    /// the cwd stands.
    fn relative_dotted(cwd: &Path, target: &Path) -> String {
        let cp: Vec<_> = cwd.components().collect();
        let tp: Vec<_> = target.components().collect();
        let common = cp.iter().zip(tp.iter()).take_while(|(a, b)| a == b).count();
        let mut out = String::from("./");
        for _ in common..cp.len() {
            out.push_str("../");
        }
        for part in &tp[common..] {
            out.push_str(&part.as_os_str().to_string_lossy());
            out.push('/');
        }
        out.trim_end_matches('/').to_string()
    }

    /// The review's MEDIUM (2a): a Jinja render's `/props` `chat_template` is
    /// the template's OWN source text - Python's `svc.template.source` for a
    /// Jinja template IS that text (`serve/frontend.py` 65:
    /// `self.source = source`) - not the empty string the facts answered
    /// before. A Qwen-dialect pack (a `qwen35moe` meta, no chat protocol, its
    /// own `tokenizer/chat_template.jinja`) renders through a `QwenRenderer`,
    /// and the booked fact answers the template verbatim.
    #[test]
    fn the_jinja_render_answers_the_template_source_as_its_chat_template() -> Result<(), String> {
        const TEMPLATE: &str = "{% for message in messages %}{{ message.role }}: {{ message.content }}{% endfor %}";
        let pack = efp3a_qwen_pack("jinja", TEMPLATE)?;
        let text = format!(r#"{{"models": [{{"model": "{pack}"}}]}}"#);
        let cfg = checked_cfg(&text, "efp3a_jinja.json", "efp3a_jinja_logs")?;
        let facts = cfg
            .engine_facts
            .of_model(cfg.models[0].0)
            .ok_or("the booked model has no facts")?;
        assert_eq!(
            facts.chat_template, TEMPLATE,
            "a Jinja render's chat_template is the template's own source"
        );
        Ok(())
    }

    /// The review's MEDIUM (2b): the `video` fact records only what Python
    /// knows at start-up - `Some(false)` where the launch vision is off
    /// (Python's `video_on` is `false` whenever the vision is none,
    /// `serve/service.py` 1441-1442), and `None` (no record, never an invented
    /// `false`) where the vision is on and the encoder's `VIDEO` line and the
    /// `FFmpeg` check have no start-up source.
    #[test]
    fn the_video_fact_records_only_the_start_up_knowable() -> Result<(), String> {
        let plain = efp3a_pack("vid-plain")?;
        let dynamic = efp3a_pack("vid-dyn")?;
        let text = format!(
            r#"{{"models": [
               {{"model": "{plain}"}},
               {{"model": "{dynamic}", "vision": "dynamic"}}]}}"#
        );
        let cfg = checked_cfg(&text, "efp3a_video.json", "efp3a_video_logs")?;
        let plain_facts = cfg
            .engine_facts
            .of_model(cfg.models[0].0)
            .ok_or("the plain model has no facts")?;
        assert_eq!(plain_facts.vision, Some(false));
        assert_eq!(
            plain_facts.video,
            Some(false),
            "vision off: Python's video_on is false by rule"
        );
        let dynamic_facts = cfg
            .engine_facts
            .of_model(cfg.models[1].0)
            .ok_or("the dynamic model has no facts")?;
        assert_eq!(dynamic_facts.vision, Some(true));
        assert_eq!(
            dynamic_facts.video, None,
            "vision on: no VIDEO line and no FFmpeg check at start-up - no record"
        );
        Ok(())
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

    #[test]
    fn the_drain_deadline_is_the_grace_after_the_stop_ended() {
        let ended = tokio::time::Instant::now();
        assert_eq!(drain_deadline(ended), ended + DRAIN_GRACE);
    }

    /// The drain's bound counts from the end of the router stop, not from
    /// its first signal: a stop longer than `DRAIN_GRACE` must leave the
    /// drain its full grace after it ends, so a drain that ends one second
    /// after such a stop ends the stop cleanly. Without the re-arm
    /// (`Sleep::reset` in the stop arm) the bound's `Sleep` - whose deadline
    /// `tokio::time::sleep` fixed at its creation, the first signal - has
    /// long elapsed when the stop ends, and the stop leaves through the
    /// overrun at the stop's own end instead: here 12 virtual seconds
    /// instead of the drain's 13.
    #[tokio::test(start_paused = true)]
    async fn the_drain_grace_runs_from_the_end_of_a_long_router_stop() -> Result<(), String> {
        let _signals = signal_lock();
        let stop_ends_at = DRAIN_GRACE + Duration::from_secs(2);
        let drain_ends_at = DRAIN_GRACE + Duration::from_secs(3);
        let (drain_tx, _drain_gate) = tokio::sync::watch::channel(false);
        let sigint = signal(SignalKind::interrupt()).map_err(|err| format!("SIGINT: {err}"))?;
        let sigterm = signal(SignalKind::terminate()).map_err(|err| format!("SIGTERM: {err}"))?;
        let drain_ended = Arc::new(AtomicBool::new(false));
        let ended = Arc::clone(&drain_ended);
        let stop = move || async move {
            tokio::time::sleep(stop_ends_at).await;
            Ok(())
        };
        let served = async move {
            tokio::time::sleep(drain_ends_at).await;
            ended.store(true, Ordering::SeqCst);
            Ok(())
        };
        let mut served = std::pin::pin!(served);
        let began = tokio::time::Instant::now();
        let code = stop_after_first(
            stop,
            sigint,
            sigterm,
            drain_tx,
            First::Terminate,
            served.as_mut(),
            || false,
        )
        .await;
        let elapsed = tokio::time::Instant::now() - began;
        assert_eq!(code, 0, "the stop leaves with the rc decided before it");
        assert!(
            drain_ended.load(Ordering::SeqCst),
            "the stop left with the drain still open: the bound counted from the signal, not from the stop's end"
        );
        assert_eq!(
            elapsed, drain_ends_at,
            "the stop waited for the drain to its own end, the bound armed from the stop's end"
        );
        Ok(())
    }

    /// The served future of the stop tests: the drain gate's twin - like
    /// `drain_gate`'s axum graceful shutdown it stands `pending` while the
    /// gate is closed and ends the moment the gate opens, so the stop leaves
    /// through the drain's end and never through the `DRAIN_GRACE`.
    async fn served_until_open(mut gate: tokio::sync::watch::Receiver<bool>) -> Result<(), std::io::Error> {
        loop {
            if *gate.borrow_and_update() {
                return Ok(());
            }
            if gate.changed().await.is_err() {
                return Ok(());
            }
        }
    }

    /// The drain opens only when the router stop has RETURNED, and only
    /// then: the Python's closers run IN ORDER, `router.stop()` returns and
    /// only then does `httpd.shutdown()` run (`serve/server.py:884-890
    /// @ basalt 0db0a4faa`), so HTTP keeps serving - the drain gate stands
    /// closed - for the whole stop, and the stop's end opens it.
    /// The order the current-thread runtime of `#[tokio::test]` cannot see:
    /// `main` drives the stop through `block_on` on the MAIN THREAD of a
    /// multi-threaded runtime (the builder in `main`), where a worker polls
    /// the spawned stop whenever it gets to it, so only the stop's OWN END
    /// may open the gate. This test rebuilds that shape: `new_multi_thread`
    /// with two workers, `block_on` from the test thread, a stop that sleeps
    /// 50 ms and records the drain gate just BEFORE returning `Ok`, and a
    /// served future standing `pending` until the gate opens - so the 10 s
    /// `DRAIN_GRACE` never runs. The gate must read closed at every stop's
    /// end and stand open once `stop_after_first` has returned. Fifty
    /// drives: the order is a race, and one lucky drive proves nothing.
    #[test]
    fn the_drain_opens_only_when_the_router_stop_returns_on_a_multi_thread_runtime() -> Result<(), String> {
        let _signals = signal_lock();
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .map_err(|err| format!("the multi-threaded runtime: {err}"))?;
        for drive in 1..=50 {
            let (drain_tx, drain_rx) = tokio::sync::watch::channel(false);
            let gate_at_stop_end = Arc::new(AtomicBool::new(true));
            let outer_gate = drain_rx.clone();
            let (code, open_at_stop_end) = runtime
                .block_on(async move {
                    let sigint = signal(SignalKind::interrupt()).map_err(|err| format!("SIGINT: {err}"))?;
                    let sigterm = signal(SignalKind::terminate()).map_err(|err| format!("SIGTERM: {err}"))?;
                    let stop_gate = drain_rx.clone();
                    let stop = {
                        let record = Arc::clone(&gate_at_stop_end);
                        move || {
                            let record = Arc::clone(&record);
                            let gate = stop_gate.clone();
                            async move {
                                tokio::time::sleep(Duration::from_millis(50)).await;
                                record.store(*gate.borrow(), Ordering::SeqCst);
                                Ok(())
                            }
                        }
                    };
                    let mut served = std::pin::pin!(served_until_open(drain_rx));
                    let code = stop_after_first(
                        stop,
                        sigint,
                        sigterm,
                        drain_tx,
                        First::Terminate,
                        served.as_mut(),
                        || false,
                    )
                    .await;
                    Ok::<(u8, bool), String>((code, gate_at_stop_end.load(Ordering::SeqCst)))
                })
                .map_err(|err| format!("drive {drive}: {err}"))?;
            assert_eq!(code, 0, "drive {drive}: the stop leaves with the rc decided before it");
            assert!(
                !open_at_stop_end,
                "drive {drive}: the drain gate stood open as the router stop returned: the Python's `router.stop()` RETURNS before `httpd.shutdown()` runs (`serve/server.py:884-890 @ basalt 0db0a4faa`), so the drain must stay closed while the stop runs"
            );
            assert!(
                *outer_gate.borrow(),
                "drive {drive}: the drain gate stood closed after `stop_after_first` returned: the stop ended, so the drain must have opened with it"
            );
        }
        Ok(())
    }

    /// A Stop the router REFUSED is not a stop and must not end the server:
    /// the Python's `router.stop()` blocks until the Stop is done
    /// (`serve/server.py:885 @ basalt 0db0a4faa`), so a stop future that
    /// ends in the "not filed" answer - `RouterError::Busy`, the queue-full
    /// back-pressure variant (`actor/channel.rs:64`) - is re-filed from a
    /// fresh future of the factory every `STOP_FILING_RETRY` until the
    /// router takes it, never a clean exit with the Stop unfiled. Here the
    /// first two futures are refused and the third is filed and ends `Ok`;
    /// the shared log (an unbounded channel, the lock-free shape the
    /// workspace ban on shared-memory locks leaves: `clippy.toml`: "use
    /// channels") shows the gate closed at all three calls and the drain
    /// opening only after the third. `start_paused`: the two retry beats are
    /// virtual 100 ms.
    #[tokio::test(start_paused = true)]
    async fn a_refused_router_stop_is_refiled_until_the_router_takes_it() -> Result<(), String> {
        let _signals = signal_lock();
        let (event_tx, mut event_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let (drain_tx, drain_rx) = tokio::sync::watch::channel(false);
        let flip_tx = event_tx.clone();
        let mut flip_gate = drain_rx.clone();
        tokio::spawn(async move {
            if flip_gate.changed().await.is_ok() {
                let _ = flip_tx.send("drain opened".to_owned());
            }
        });
        let calls = Arc::new(AtomicUsize::new(0));
        let stop_gate = drain_rx.clone();
        let stop = {
            let events = event_tx.clone();
            let calls = Arc::clone(&calls);
            move || {
                let events = events.clone();
                let calls = Arc::clone(&calls);
                let gate = stop_gate.clone();
                async move {
                    let call = calls.fetch_add(1, Ordering::SeqCst) + 1;
                    let _ = events.send(format!("stop {call}: drain open={}", *gate.borrow()));
                    if call < 3 {
                        Err(RouterError::Busy)
                    } else {
                        Ok(())
                    }
                }
            }
        };
        let sigint = signal(SignalKind::interrupt()).map_err(|err| format!("SIGINT: {err}"))?;
        let sigterm = signal(SignalKind::terminate()).map_err(|err| format!("SIGTERM: {err}"))?;
        let mut served = std::pin::pin!(served_until_open(drain_rx));
        let never_force = || false;
        let code = stop_after_first(
            stop,
            sigint,
            sigterm,
            drain_tx,
            First::Terminate,
            served.as_mut(),
            never_force,
        )
        .await;
        assert_eq!(
            code, 0,
            "the stop whose Stop stands filed leaves with the rc decided before it"
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            3,
            "a refused Stop must be re-filed from a fresh future until the router takes it, never left unfiled"
        );
        tokio::task::yield_now().await;
        event_rx.close();
        let mut events: Vec<String> = Vec::new();
        while let Ok(event) = event_rx.try_recv() {
            events.push(event);
        }
        assert_eq!(
            events,
            [
                "stop 1: drain open=false",
                "stop 2: drain open=false",
                "stop 3: drain open=false",
                "drain opened",
            ],
            "a refused Stop must keep the drain closed (HTTP serves through the stop, as the Python's does) and the drain must open only when the filed stop has returned"
        );
        Ok(())
    }

    /// The drain's bound is a bound: a served future that stands `pending`
    /// to the end - a connection the client will not give up - must not keep
    /// the stop alive. The router stop ends at the 1st virtual second, and
    /// the stop must return at `stop_ends_at + DRAIN_GRACE` through the
    /// bound's overrun, never with the connection that never ends. The outer
    /// timeout bounds the test, not the stop: with the bound's arm removed
    /// from `stop_after_first` every timer of the stop is disarmed, the
    /// paused clock jumps to the timeout, and the test fails instead of
    /// hanging.
    #[tokio::test(start_paused = true)]
    async fn a_held_connection_leaves_the_stop_to_the_drain_bound() -> Result<(), String> {
        let _signals = signal_lock();
        let stop_ends_at = Duration::from_secs(1);
        let (drain_tx, _drain_gate) = tokio::sync::watch::channel(false);
        let sigint = signal(SignalKind::interrupt()).map_err(|err| format!("SIGINT: {err}"))?;
        let sigterm = signal(SignalKind::terminate()).map_err(|err| format!("SIGTERM: {err}"))?;
        let stop = move || async move {
            tokio::time::sleep(stop_ends_at).await;
            Ok(())
        };
        let mut served = std::pin::pin!(std::future::pending::<Result<(), std::io::Error>>());
        let began = tokio::time::Instant::now();
        let code = tokio::time::timeout(
            DRAIN_GRACE * 4,
            stop_after_first(
                stop,
                sigint,
                sigterm,
                drain_tx,
                First::Terminate,
                served.as_mut(),
                || false,
            ),
        )
        .await
        .map_err(|_| {
            "stop_after_first never returned: the drain's bound is gone, so the held connection holds the stop forever"
                .to_owned()
        })?;
        let elapsed = tokio::time::Instant::now() - began;
        assert_eq!(code, 0, "the bound leaves with the rc decided before the stop");
        assert_eq!(
            elapsed,
            stop_ends_at + DRAIN_GRACE,
            "the stop did not leave at the drain's bound measured from the stop's end"
        );
        Ok(())
    }

    /// The start-up load's outcome read off the row sequence (`F3`'s row on
    /// [`EAGER_ROW_POLL`]): a `failed` row, and an `unloaded` after a
    /// `loading` that never saw the model stand up, are the boot error, and
    /// any row that says the model stands up - `loaded`, `parked`, `asleep`,
    /// or an `unloaded` behind a standing row already seen - ends the poll as
    /// served. A `loading` row, and an `unloaded` before any `loading`, keep
    /// the poll going: the queued preload has not ended.
    #[test]
    fn the_eager_row_sequence_decides_the_start_up_outcome() {
        const NO_LOADING_YET: bool = false;
        const AFTER_A_LOADING: bool = true;
        const NO_STANDING_ROW_YET: bool = false;
        const STANDING_ROW_SEEN: bool = true;
        let table: [(&str, bool, bool, ModelValue, EagerRow); 11] = [
            (
                "failed, no loading yet",
                NO_LOADING_YET,
                NO_STANDING_ROW_YET,
                ModelValue::Failed,
                EagerRow::Failed,
            ),
            (
                "failed after a loading",
                AFTER_A_LOADING,
                NO_STANDING_ROW_YET,
                ModelValue::Failed,
                EagerRow::Failed,
            ),
            (
                "loaded, no loading yet",
                NO_LOADING_YET,
                NO_STANDING_ROW_YET,
                ModelValue::Loaded,
                EagerRow::Served,
            ),
            (
                "loaded after a loading",
                AFTER_A_LOADING,
                NO_STANDING_ROW_YET,
                ModelValue::Loaded,
                EagerRow::Served,
            ),
            (
                "parked after a loading",
                AFTER_A_LOADING,
                NO_STANDING_ROW_YET,
                ModelValue::Parked,
                EagerRow::Served,
            ),
            (
                "asleep after a loading",
                AFTER_A_LOADING,
                NO_STANDING_ROW_YET,
                ModelValue::Asleep,
                EagerRow::Served,
            ),
            (
                "unloaded after a loading",
                AFTER_A_LOADING,
                NO_STANDING_ROW_YET,
                ModelValue::Unloaded,
                EagerRow::Failed,
            ),
            (
                "unloaded after a loading, a standing row seen",
                AFTER_A_LOADING,
                STANDING_ROW_SEEN,
                ModelValue::Unloaded,
                EagerRow::Served,
            ),
            (
                "loading, no loading yet",
                NO_LOADING_YET,
                NO_STANDING_ROW_YET,
                ModelValue::Loading,
                EagerRow::Keep,
            ),
            (
                "loading after a loading",
                AFTER_A_LOADING,
                NO_STANDING_ROW_YET,
                ModelValue::Loading,
                EagerRow::Keep,
            ),
            (
                "unloaded, no loading yet",
                NO_LOADING_YET,
                NO_STANDING_ROW_YET,
                ModelValue::Unloaded,
                EagerRow::Keep,
            ),
        ];
        let mut failures: Vec<String> = Vec::new();
        for (case, saw_loading, saw_loaded, value, want) in table {
            let got = eager_outcome(saw_loading, saw_loaded, value);
            if got != want {
                failures.push(format!(
                    "{case}: eager_outcome({saw_loading}, {saw_loaded}, {}) gave {got:?}, want {want:?}",
                    value.as_str()
                ));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// The reported sequence (2026-12-19, router ecb6654e): the eager load ends
    /// well and a re-place unloads the model 0.1 ms later, so the poll's next
    /// row is `unloaded` with the finished load behind it - `loads_done = 1`.
    /// The start-up is served, not failed: the finished load is the standing
    /// row the poll missed between its beats. The same rows with no finished
    /// load (`loads_done = 0`) are the boot failure the existing rule keeps.
    #[test]
    fn a_replaced_eager_load_is_served_when_the_load_finished() {
        let row = |value: ModelValue, loads_done: u64| ModelStatus {
            name: "m".to_string(),
            value,
            error: None,
            last_load_error: None,
            progress_percent: None,
            parked_mib: None,
            loads_done,
        };
        // Loading, then Unloaded with a finished load behind it: served.
        let mut saw_loading = false;
        let mut saw_loaded = false;
        assert_eq!(
            eager_beat(&mut saw_loading, &mut saw_loaded, &row(ModelValue::Loading, 0)),
            EagerRow::Keep,
            "the load under way keeps the poll going"
        );
        assert_eq!(
            eager_beat(&mut saw_loading, &mut saw_loaded, &row(ModelValue::Unloaded, 1)),
            EagerRow::Served,
            "a re-place between two polls is the standing row the poll missed"
        );
        // Loading, then Unloaded with no finished load: the existing rule fails it.
        let mut saw_loading = false;
        let mut saw_loaded = false;
        assert_eq!(
            eager_beat(&mut saw_loading, &mut saw_loaded, &row(ModelValue::Loading, 0)),
            EagerRow::Keep
        );
        assert_eq!(
            eager_beat(&mut saw_loading, &mut saw_loaded, &row(ModelValue::Unloaded, 0)),
            EagerRow::Failed,
            "a load that fell back without ever standing up still fails the start"
        );
    }

    // ---- the signal rules and the force path (`serve/server.py:857-860,
    // 884-899 @ basalt 0db0a4faa`) ----
    //
    // The Python's shapes these tests pin:
    // * `on_sigterm` (858-860): the FIRST TERM sets SIGTERM to SIG_IGN and
    //   raises KeyboardInterrupt - so a second TERM is IGNORED, always;
    // * SIGINT is `default_int_handler` (865): every INT raises
    //   KeyboardInterrupt, and a TERM after a first INT raises it too,
    //   because the TERM handler is still armed;
    // * a KeyboardInterrupt during the closers (888-894) does not leave: it
    //   kills the engine processes and CARRIES ON with the remaining closers;
    //   `lifeline.reap()` (898-899) ends any engine still running, and the
    //   stop returns the rc decided BEFORE (0, or 1 after a failed start-up
    //   load) - a forced stop never changes it.

    /// Raise `sig` at THIS process only: the `Signal` listeners
    /// `stop_after_first` waits on armed their handler when they were made,
    /// so the raise lands in the listener's queue and nothing else on the
    /// machine is signalled. SAFETY rule of these tests: nothing signals any
    /// process it did not spawn itself - the test process signalling itself
    /// through the listener it registered is the one exception the rule
    /// allows, and even that never reaches a `KillTree`.
    fn raise_self(sig: rustix::process::Signal, name: &str) -> Result<(), String> {
        rustix::process::kill_process(rustix::process::getpid(), sig)
            .map_err(|err| format!("raising {name} at this process: {err}"))
    }

    /// A force hook that only COUNTS its calls and answers "no engine was
    /// found": it signals nothing (the tests' safety rule) and its count
    /// pins the whole force path, because `stop_after_first` calls it once
    /// per force AND once for the final `lifeline.reap()` pass
    /// (`serve/server.py:897-899 @ basalt 0db0a4faa`) on EVERY stop, forced
    /// or not.
    fn counting_force() -> (Arc<AtomicUsize>, impl Fn() -> bool) {
        let count = Arc::new(AtomicUsize::new(0));
        let hook = {
            let count = Arc::clone(&count);
            move || {
                count.fetch_add(1, Ordering::SeqCst);
                false
            }
        };
        (count, hook)
    }

    // The SHAPE every real-signal test drives. Two facts of the tokio
    // delivery decide it: the raise reaches the process at once, but the
    // listener's watch is bumped only when the runtime's IO driver next
    // reads the signal self-pipe, and a PAUSED clock auto-advances to the
    // next timer on every park - a stop that ends on a virtual timer could
    // therefore run out before the raise is ever delivered. So the rig
    // hands the tests the levers directly: the router stop ends only when
    // the TEST releases it (a watch, no timer to race the delivery), and
    // the test beats the paused clock in 1 ms sleeps - every beat is a
    // park, every park turns the IO driver once, so the raise is delivered
    // within a beat of being raised and the test SEES the force land
    // (`force_count`) before it releases anything. One thread, paused
    // clock: the interleaving is fixed.
    struct StopRig {
        join: tokio::task::JoinHandle<u8>,
        release: tokio::sync::watch::Sender<bool>,
        stop_ended: Arc<AtomicBool>,
        force_count: Arc<AtomicUsize>,
    }

    /// Start `stop_after_first` as a task with the rig's counting force and
    /// a router stop that ends only on `release`, park it in its select
    /// (three yields: the task reaches its first `Pending`), and hand back
    /// the levers. The raiser runs while the task sits in `recv`.
    fn stop_rig<Srv>(
        sigint: Signal,
        sigterm: Signal,
        drain_tx: tokio::sync::watch::Sender<bool>,
        first: First,
        served: Srv,
    ) -> StopRig
    where
        Srv: Future<Output = Result<(), std::io::Error>> + Send + 'static,
    {
        let (release, release_rx) = tokio::sync::watch::channel(false);
        let stop_ended = Arc::new(AtomicBool::new(false));
        let (force_count, force) = counting_force();
        let ended_in_task = Arc::clone(&stop_ended);
        let join = tokio::spawn(async move {
            let release = release_rx.clone();
            let ended = ended_in_task;
            let stop = move || {
                let ended = Arc::clone(&ended);
                let mut release = release.clone();
                async move {
                    while !*release.borrow_and_update() {
                        if release.changed().await.is_err() {
                            break;
                        }
                    }
                    ended.store(true, Ordering::SeqCst);
                    Ok(())
                }
            };
            let served = served;
            tokio::pin!(served);
            stop_after_first(stop, sigint, sigterm, drain_tx, first, served.as_mut(), force).await
        });
        StopRig {
            join,
            release,
            stop_ended,
            force_count,
        }
    }

    impl StopRig {
        /// Park the runtime in 1 ms virtual beats until `landed` answers
        /// `true` - every beat is one IO-driver turn, so a raised signal is
        /// delivered within a beat - and answer whether it landed inside
        /// the virtual budget.
        async fn beat_until(&self, landed: impl Fn(usize) -> bool, budget: Duration) -> bool {
            let mut spent = Duration::ZERO;
            while !landed(self.force_count.load(Ordering::SeqCst)) {
                if spent >= budget {
                    return landed(self.force_count.load(Ordering::SeqCst));
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
                spent += Duration::from_millis(1);
            }
            true
        }

        /// End the router stop (the Python's `router.stop()` returning,
        /// `serve/server.py:885 @ basalt 0db0a4faa`) and await the stop.
        async fn release_and_join(&mut self) -> Result<u8, String> {
            self.release.send_replace(true);
            (&mut self.join)
                .await
                .map_err(|err| format!("the stop task ended: {err}"))
        }
    }

    /// The common rig: the two listeners, a served future that ends when the
    /// drain gate opens, and `stop_after_first` started with `first`.
    fn gated_rig(first: First) -> Result<StopRig, String> {
        let (drain_tx, drain_rx) = tokio::sync::watch::channel(false);
        let sigint = signal(SignalKind::interrupt()).map_err(|err| format!("SIGINT: {err}"))?;
        let sigterm = signal(SignalKind::terminate()).map_err(|err| format!("SIGTERM: {err}"))?;
        Ok(stop_rig(sigint, sigterm, drain_tx, first, served_until_open(drain_rx)))
    }

    /// Raise `sig`, then wait through `wait_until_landed` (bounded by
    /// `budget`) for `landed`.
    async fn raise_and_wait_until(
        rig: &StopRig,
        sig: rustix::process::Signal,
        name: &str,
        landed: impl Fn(usize) -> bool,
        budget: Duration,
    ) -> Result<bool, String> {
        for _ in 0..3 {
            tokio::task::yield_now().await;
        }
        raise_self(sig, name)?;
        Ok(wait_until_landed(rig, landed, budget).await)
    }

    /// Wait in REAL time (bounded by `budget`) for `landed`, yielding so the
    /// runtime turns its IO driver and the kernel delivers the signal. A
    /// virtual-time bound (LC5-F2) would let the paused clock's auto-advance
    /// expire it before that delivery.
    async fn wait_until_landed(rig: &StopRig, landed: impl Fn(usize) -> bool, budget: Duration) -> bool {
        let deadline = std::time::Instant::now() + budget;
        loop {
            if landed(rig.force_count.load(Ordering::SeqCst)) {
                return true;
            }
            if std::time::Instant::now() >= deadline {
                return landed(rig.force_count.load(Ordering::SeqCst));
            }
            tokio::task::yield_now().await;
        }
    }

    /// M1: a `served` that ended on its own already put the stop into the
    /// Python's close loop - so one Ctrl+C there IS the `KeyboardInterrupt` at
    /// `serve/server.py:891-894 @ basalt 0db0a4faa`: the engines end NOW, as
    /// one force plus the final reap pass, never the old soft "first" signal.
    /// `First::Ended(Ok(()))` is the shape the production `run` never hands
    /// (the drain gate can only open inside `stop_after_first`, so the served
    /// of the first wait ends `Err` or not at all - see `first_stop_lines`):
    /// this test is what makes that arm reachable.
    #[tokio::test(start_paused = true)]
    async fn after_the_served_ended_one_ctrl_c_forces() -> Result<(), String> {
        let _signals = signal_lock();
        let (close_tx, _close_gate) = tokio::sync::watch::channel(false);
        let intr = signal(SignalKind::interrupt()).map_err(|err| format!("SIGINT: {err}"))?;
        let term = signal(SignalKind::terminate()).map_err(|err| format!("SIGTERM: {err}"))?;
        let open_forever = std::future::pending::<Result<(), std::io::Error>>();
        let mut rig = stop_rig(intr, term, close_tx, First::Ended(Ok(())), open_forever);
        let forced = raise_and_wait_until(
            &rig,
            rustix::process::Signal::INT,
            "SIGINT",
            |count| count >= 1,
            Duration::from_secs(2),
        )
        .await?;
        assert!(forced, "one Ctrl+C during the stop must force");
        let code = rig.release_and_join().await?;
        assert_eq!(code, 0, "the forced stop keeps the rc decided before it");
        assert_eq!(
            rig.force_count.load(Ordering::SeqCst),
            2,
            "one force for the Ctrl+C, one reap pass at the end (`serve/server.py:898-899 @ basalt 0db0a4faa`)"
        );
        Ok(())
    }

    /// L2: the first TERM set SIGTERM to `SIG_IGN` (`serve/server.py:859
    /// @ basalt 0db0a4faa`: "a later TERM must not cut the engine's QUIT
    /// short"), so the second TERM is IGNORED: no force at all, the stop
    /// runs on and leaves with the decided rc - and it still ends with the
    /// one unconditional reap pass (`serve/server.py:897-899 @ basalt
    /// 0db0a4faa`: `lifeline.reap()` runs after every stop, forced or not).
    /// The full 2 s virtual budget
    /// of beats passes after the raise - the ignored TERM is delivered and
    /// the arm runs well inside it - and still nothing is forced.
    #[tokio::test(start_paused = true)]
    async fn a_second_sigterm_after_a_sigterm_stop_is_ignored() -> Result<(), String> {
        let _signals = signal_lock();
        let (drain_tx, drain_rx) = tokio::sync::watch::channel(false);
        let sigint = signal(SignalKind::interrupt()).map_err(|err| format!("SIGINT: {err}"))?;
        let sigterm = signal(SignalKind::terminate()).map_err(|err| format!("SIGTERM: {err}"))?;
        let mut rig = stop_rig(sigint, sigterm, drain_tx, First::Terminate, served_until_open(drain_rx));
        let budget = Duration::from_secs(2);
        let any_forced = raise_and_wait_until(
            &rig,
            rustix::process::Signal::TERM,
            "SIGTERM",
            |count| count >= 1,
            budget,
        )
        .await?;
        assert!(!any_forced, "a second TERM forces - the first TERM's SIG_IGN is gone");
        let code = rig.release_and_join().await?;
        assert_eq!(code, 0, "the ignored TERM leaves the decided rc alone");
        assert_eq!(
            rig.force_count.load(Ordering::SeqCst),
            1,
            "a TERM after the first TERM is ignored (`serve/server.py:859 @ basalt 0db0a4faa`): nothing forced, yet the final reap pass (`serve/server.py:897-899 @ basalt 0db0a4faa`) still runs once"
        );
        Ok(())
    }

    /// UNFORCED: the Python's `lifeline.reap()` runs after the closer loop
    /// UNCONDITIONALLY (`serve/server.py:897-899 @ basalt 0db0a4faa`:
    /// `if lifeline.reap(): print("[server] an engine was still running and
    /// was ended")`), so a stop that saw no force at all - one TERM as the
    /// first signal, the router stop and the drain ending normally - still
    /// calls the kill hook EXACTLY ONCE, and only AFTER the stop and the
    /// drain have both ended: the shared event channel pins the order - the
    /// router stop ends, the gate opens and the served ends, and only then
    /// the reap pass. The hook signals nothing (the tests' safety rule).
    #[tokio::test(start_paused = true)]
    async fn an_unforced_stop_reaps_once_after_the_drain() -> Result<(), String> {
        let _signals = signal_lock();
        let (drain_tx, drain_rx) = tokio::sync::watch::channel(false);
        let sigint = signal(SignalKind::interrupt()).map_err(|err| format!("SIGINT: {err}"))?;
        let sigterm = signal(SignalKind::terminate()).map_err(|err| format!("SIGTERM: {err}"))?;
        let (events_tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel::<&'static str>();
        let count = Arc::new(AtomicUsize::new(0));
        let (release, release_rx) = tokio::sync::watch::channel(false);
        let stop = {
            let events = events_tx.clone();
            let release = release_rx.clone();
            move || {
                let events = events.clone();
                let mut release = release.clone();
                async move {
                    while !*release.borrow_and_update() {
                        if release.changed().await.is_err() {
                            break;
                        }
                    }
                    let _ = events.send("stop ended");
                    Ok(())
                }
            }
        };
        let hook_events = events_tx.clone();
        let hook_count = Arc::clone(&count);
        let force = move || {
            hook_count.fetch_add(1, Ordering::SeqCst);
            let _ = hook_events.send("reap");
            false
        };
        let drain_events = events_tx;
        let served = async move {
            let ended = served_until_open(drain_rx).await;
            let _ = drain_events.send("drain ended");
            ended
        };
        let join = tokio::spawn(async move {
            let mut served = std::pin::pin!(served);
            stop_after_first(
                stop,
                sigint,
                sigterm,
                drain_tx,
                First::Terminate,
                served.as_mut(),
                force,
            )
            .await
        });
        release.send_replace(true);
        let code = join.await.map_err(|err| format!("the stop task ended: {err}"))?;
        assert_eq!(code, 0, "the unforced stop keeps the rc decided before it");
        assert_eq!(
            count.load(Ordering::SeqCst),
            1,
            "the unforced stop runs the Python's final reap pass exactly once (`serve/server.py:897-899 @ basalt 0db0a4faa`)"
        );
        events_rx.close();
        let mut events: Vec<&'static str> = Vec::new();
        while let Ok(event) = events_rx.try_recv() {
            events.push(event);
        }
        assert_eq!(
            events,
            ["stop ended", "drain ended", "reap"],
            "the final reap pass did not run after the stop and the drain had both ended (`serve/server.py:897-899 @ basalt 0db0a4faa`: `lifeline.reap()` is the closer AFTER the loop)"
        );
        Ok(())
    }

    /// L2: a first Ctrl+C leaves the TERM handler ARMED (`serve/server.py:865
    /// @ basalt 0db0a4faa` only touches SIGINT), so the TERM that follows
    /// raises its `KeyboardInterrupt` inside the close loop
    /// (`serve/server.py:858-860, 888-894`): it forces once and the stop
    /// reaps once on the way out.
    #[tokio::test(start_paused = true)]
    async fn a_sigterm_after_a_first_ctrl_c_forces() -> Result<(), String> {
        let _signals = signal_lock();
        let (drain_tx, drain_rx) = tokio::sync::watch::channel(false);
        let sigint = signal(SignalKind::interrupt()).map_err(|err| format!("SIGINT: {err}"))?;
        let sigterm = signal(SignalKind::terminate()).map_err(|err| format!("SIGTERM: {err}"))?;
        let mut rig = stop_rig(sigint, sigterm, drain_tx, First::Interrupt, served_until_open(drain_rx));
        let forced = raise_and_wait_until(
            &rig,
            rustix::process::Signal::TERM,
            "SIGTERM",
            |count| count >= 1,
            Duration::from_secs(2),
        )
        .await?;
        assert!(
            forced,
            "a TERM after a first INT forces (`serve/server.py:865 @ basalt 0db0a4faa`: the TERM handler is still armed)"
        );
        let code = rig.release_and_join().await?;
        assert_eq!(code, 0, "the forced stop keeps the rc decided before it");
        assert_eq!(
            rig.force_count.load(Ordering::SeqCst),
            2,
            "one force for the TERM, one reap pass at the end (`serve/server.py:898-899 @ basalt 0db0a4faa`)"
        );
        Ok(())
    }

    /// SIGINT is `default_int_handler` (`serve/server.py:865 @ basalt
    /// 0db0a4faa`): the second Ctrl+C raises inside `router.stop()`, the
    /// close loop kills the engines and ABANDONS that closer (888-894), going
    /// on to `httpd.shutdown()` - so the stop leaves without the router stop
    /// ever ending (the release lever untouched), with one force and the one
    /// reap pass.
    #[tokio::test(start_paused = true)]
    async fn a_second_ctrl_c_forces_and_abandons_the_router_stop() -> Result<(), String> {
        let _signals = signal_lock();
        let mut rig = gated_rig(First::Interrupt)?;
        let forced = raise_and_wait_until(
            &rig,
            rustix::process::Signal::INT,
            "SIGINT",
            |count| count >= 1,
            Duration::from_secs(2),
        )
        .await?;
        assert!(forced, "the second Ctrl+C forces");
        let code = (&mut rig.join)
            .await
            .map_err(|err| format!("the stop task ended: {err}"))?;
        assert!(
            !rig.stop_ended.load(Ordering::SeqCst),
            "the stop waited for the router stop after the force; the Python abandons the interrupted closer (`serve/server.py:888-894 @ basalt 0db0a4faa`)"
        );
        assert_eq!(code, 0, "the forced stop keeps the rc decided before it");
        assert_eq!(
            rig.force_count.load(Ordering::SeqCst),
            2,
            "one force, then the one reap pass (`serve/server.py:897-899 @ basalt 0db0a4faa`)"
        );
        Ok(())
    }

    /// #1: a signal during the two seconds after a failed start-up load cuts
    /// `time.sleep(2)` BEFORE `rc = 1` runs (`serve/server.py:876-879 @ basalt
    /// 0db0a4faa`): it is a normal first-signal stop - no force, rc 0 - and
    /// the stop ends with the one reap pass.
    #[tokio::test(start_paused = true)]
    async fn a_signal_in_the_failed_start_wait_is_a_normal_stop_with_rc_0() -> Result<(), String> {
        let _signals = signal_lock();
        let mut rig = gated_rig(First::BootFailed)?;
        let began = tokio::time::Instant::now();
        let any_forced = raise_and_wait_until(
            &rig,
            rustix::process::Signal::INT,
            "SIGINT",
            |count| count >= 1,
            Duration::from_millis(500),
        )
        .await?;
        assert!(
            tokio::time::Instant::now() - began < BOOT_ERROR_WAIT,
            "the Ctrl+C must land inside the two-second wait"
        );
        assert!(
            !any_forced,
            "a Ctrl+C in the failed-start wait is the FIRST signal, not a force"
        );
        let code = rig.release_and_join().await?;
        assert_eq!(
            code, 0,
            "the Ctrl+C cut the wait before `rc = 1` (`serve/server.py:877-878 @ basalt 0db0a4faa`)"
        );
        assert_eq!(
            rig.force_count.load(Ordering::SeqCst),
            1,
            "no force, only the reap pass"
        );
        Ok(())
    }

    /// The failed start-up load with no signal: after the two seconds the rc
    /// is 1 (`serve/server.py:877-879 @ basalt 0db0a4faa`), and a Ctrl+C
    /// during the stop that follows forces, abandons the router stop and
    /// keeps the 1.
    #[tokio::test(start_paused = true)]
    async fn after_the_failed_start_wait_the_rc_is_1_and_a_ctrl_c_forces() -> Result<(), String> {
        let _signals = signal_lock();
        let mut rig = gated_rig(First::BootFailed)?;
        tokio::time::sleep(BOOT_ERROR_WAIT + Duration::from_millis(10)).await;
        assert_eq!(
            rig.force_count.load(Ordering::SeqCst),
            0,
            "nothing forced during the wait"
        );
        let forced = raise_and_wait_until(
            &rig,
            rustix::process::Signal::INT,
            "SIGINT",
            |count| count >= 1,
            Duration::from_secs(2),
        )
        .await?;
        assert!(forced, "a Ctrl+C after the wait lands in the close loop and forces");
        let code = (&mut rig.join)
            .await
            .map_err(|err| format!("the stop task ended: {err}"))?;
        assert_eq!(code, BOOT_ERROR_RC, "the force keeps the rc 1 set after the wait");
        assert_eq!(rig.force_count.load(Ordering::SeqCst), 2, "one force, one reap pass");
        Ok(())
    }

    /// The LC5-F2 fix pinned at ANY load: this test raises its SIGINT 200 ms
    /// of REAL time late, from a `std::thread` of its own, while the wait runs
    /// against a 2 s REAL-time bound. A `beat_until`-style wait would answer
    /// `false` every time: its 1 ms virtual sleeps run on the paused clock
    /// under `start_paused`, so that clock auto-advances through the whole 2 s
    /// budget in a few real milliseconds, long before the raise could land.
    ///
    /// No signal mask keeps the raise for later: this file is
    /// `#![forbid(unsafe_code)]` and rustix's sigprocmask is `unsafe`. The
    /// SIGINT listener `gated_rig` installs is what catches it, and it is
    /// armed BEFORE the raiser thread starts, so the raise can never take the
    /// default action and kill the test process. nextest runs each test in a
    /// process of its own, so that late SIGINT reaches only this test's own
    /// listener.
    ///
    /// COUPLING: the raise comes 200 ms late and the real-time bound is 2 s.
    /// Anyone shrinking the bound must keep it well above that 200 ms delay,
    /// or this fixed wait fails too.
    #[tokio::test(start_paused = true)]
    async fn a_ctrl_c_delivered_late_still_lands_inside_the_real_time_bound() -> Result<(), String> {
        let _signals = signal_lock();
        let mut rig = gated_rig(First::BootFailed)?;
        tokio::time::sleep(BOOT_ERROR_WAIT + Duration::from_millis(10)).await;
        for _ in 0..3 {
            tokio::task::yield_now().await;
        }
        let raiser = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(200));
            raise_self(rustix::process::Signal::INT, "SIGINT")
        });
        let forced = wait_until_landed(&rig, |count| count >= 1, Duration::from_secs(2)).await;
        raiser.join().map_err(|_| "the raiser thread panicked".to_string())??;
        assert!(
            forced,
            "a Ctrl+C delivered 200 ms late still lands inside the 2 s real-time bound"
        );
        let code = (&mut rig.join)
            .await
            .map_err(|err| format!("the stop task ended: {err}"))?;
        assert_eq!(code, BOOT_ERROR_RC, "the force keeps the rc 1 set after the wait");
        assert_eq!(rig.force_count.load(Ordering::SeqCst), 2, "one force, one reap pass");
        Ok(())
    }

    /// FORCE during the drain: the Ctrl+C abandons `httpd.shutdown()` too
    /// (`serve/server.py:888-894 @ basalt 0db0a4faa`), so a connection held
    /// open no longer keeps the stop for the drain's bound: the stop leaves
    /// at once, with the force and the reap pass.
    #[tokio::test(start_paused = true)]
    async fn a_force_during_the_drain_abandons_it_at_once() -> Result<(), String> {
        let _signals = signal_lock();
        let (drain_tx, _drain_gate) = tokio::sync::watch::channel(false);
        let sigint = signal(SignalKind::interrupt()).map_err(|err| format!("SIGINT: {err}"))?;
        let sigterm = signal(SignalKind::terminate()).map_err(|err| format!("SIGTERM: {err}"))?;
        let mut rig = stop_rig(
            sigint,
            sigterm,
            drain_tx,
            First::Interrupt,
            std::future::pending::<Result<(), std::io::Error>>(),
        );
        rig.release.send_replace(true);
        let stop_seen = rig
            .beat_until(|_| rig.stop_ended.load(Ordering::SeqCst), Duration::from_secs(2))
            .await;
        assert!(stop_seen, "the released router stop must end, opening the drain");
        let began = tokio::time::Instant::now();
        let forced = raise_and_wait_until(
            &rig,
            rustix::process::Signal::INT,
            "SIGINT",
            |count| count >= 1,
            Duration::from_secs(2),
        )
        .await?;
        assert!(forced, "the Ctrl+C during the drain forces");
        let code = (&mut rig.join)
            .await
            .map_err(|err| format!("the stop task ended: {err}"))?;
        let elapsed = tokio::time::Instant::now() - began;
        assert_eq!(code, 0, "the force keeps the rc decided before the stop");
        assert!(
            elapsed < Duration::from_secs(1),
            "the force must abandon the drain, not wait out its {} s bound: {elapsed:?}",
            DRAIN_GRACE.as_secs()
        );
        assert_eq!(rig.force_count.load(Ordering::SeqCst), 2, "one force, one reap pass");
        Ok(())
    }

    /// T1: the stop tests raise SIGINT/SIGTERM at THIS process, and a raise
    /// lands in every listener the process holds. nextest runs each test in a
    /// process of its own, `cargo test` runs them as threads of one: this
    /// guard serializes every test that makes signal listeners, so one
    /// test's raise never reaches another's stop. (`std::sync::Mutex` is
    /// banned workspace-wide by clippy.toml; an atomic flag is enough here.)
    struct SignalLock;

    static SIGNAL_TESTS: AtomicBool = AtomicBool::new(false);

    fn signal_lock() -> SignalLock {
        while SIGNAL_TESTS
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::thread::sleep(Duration::from_millis(5));
        }
        SignalLock
    }

    impl Drop for SignalLock {
        fn drop(&mut self) {
            SIGNAL_TESTS.store(false, Ordering::Release);
        }
    }

    /// The stop as a table: every phase (serving, the failed-start wait, the
    /// router stop, the drain) against every event (a first and a later
    /// INT/TERM, the router stop's ends including a panic, the HTTP server's
    /// end, the drain bound), each cell traced to the Python
    /// (`serve/server.py @ basalt 0db0a4faa`). A row is (phase, TERM armed,
    /// rc, HTTP server ended, event) -> (phase, rc, TERM armed, act), with the
    /// Python lines it follows. The rows are the cells where something
    /// happens; the sweep after them asserts that every OTHER reachable
    /// combination moves nothing - so no review can find a combination the
    /// table does not decide.
    ///
    /// Not in the table: the start-up before step j, where no handler is
    /// installed yet. A signal there takes the default disposition (the
    /// process dies by the signal) in the Python before 858-866 and here
    /// before `signal_pair`; neither runs any stop.
    /// One table row: (phase, TERM armed, rc, HTTP server ended, event) ->
    /// (phase, rc, TERM armed, HTTP server ended, act), and the Python lines
    /// it follows. Every expected value is a literal written by hand from
    /// `serve/server.py` and the declared deviations, never computed.
    type Row = (
        Phase,
        bool,
        u8,
        bool,
        StopEvent,
        Phase,
        u8,
        bool,
        bool,
        Act,
        &'static str,
    );

    #[test]
    fn the_stop_table_matches_the_python() {
        use Phase::{BootWait, Done, Draining, Running, Stopping};
        use StopEvent::{
            BootFailed, BootWaitOver, DrainTimedOut, Fatal, Int, ServedEnded, ServedFailed, StopBusy, StopClosed,
            StopErr, StopOk, StopPanicked, Term,
        };
        const ARMED: bool = true;
        const OFF: bool = false;
        const OPEN: bool = false;
        const GONE: bool = true;
        let line_stop = Act::STOPPING_LINE | Act::START_STOP;
        let kill_drain = Act::FORCE | Act::OPEN_DRAIN;
        #[rustfmt::skip]
        let cells: [Row; 35] = [
            (Stopping, OFF, 0, OPEN, Int, Draining, 0, OFF, OPEN, kill_drain, "865, 888-894: an INT after a first TERM still raises: force"),
            (Draining, OFF, 0, OPEN, Int, Done, 0, OFF, OPEN, Act::FORCE, "865, 888-894: an INT after a first TERM forces in the drain too"),
            (Stopping, ARMED, 0, GONE, StopClosed, Done, 1, ARMED, GONE, Act::OPEN_DRAIN, "deviation: rc 1, and nothing left to drain"),
            (BootWait, ARMED, 0, GONE, BootWaitOver, Stopping, 1, ARMED, GONE, Act::START_STOP, "878-879: rc = 1 even with the HTTP server gone"),
            (Running, ARMED, 0, OPEN, Int, Stopping, 0, ARMED, OPEN, line_stop, "865, 880-885: the first Ctrl+C: the stopping line, router.stop()"),
            (Running, ARMED, 0, OPEN, Term, Stopping, 0, OFF, OPEN, line_stop, "858-860: the first TERM sets SIG_IGN, takes Ctrl+C's path"),
            (Running, ARMED, 0, OPEN, ServedEnded, Stopping, 0, ARMED, GONE, Act::START_STOP, "deviation: the HTTP server ending on its own starts the stop"),
            (Running, ARMED, 0, OPEN, BootFailed, BootWait, 0, ARMED, OPEN, Act::BOOT_WAIT, "876-877: a failed eager load waits 2 s, rc not set yet"),
            (Running, ARMED, 0, OPEN, Fatal, Stopping, 2, ARMED, OPEN, Act::START_STOP, "873-875, 881-883: the registration gave up: rc 2, no stopping line"),
            (BootWait, ARMED, 0, OPEN, Fatal, Stopping, 2, ARMED, OPEN, Act::START_STOP, "873-875 read before 876-878: a fatal beats a pending boot wait, rc 2 not 1"),
            (BootWait, ARMED, 0, OPEN, Int, Stopping, 0, ARMED, OPEN, line_stop, "877-878: Ctrl+C cuts sleep(2) before rc = 1: a normal stop"),
            (BootWait, ARMED, 0, OPEN, Term, Stopping, 0, OFF, OPEN, line_stop, "858-860, 877-878: a TERM cuts the wait the same way"),
            (BootWait, ARMED, 0, OPEN, BootWaitOver, Stopping, 1, ARMED, OPEN, Act::START_STOP, "878-879, 882: rc = 1, no stopping line"),
            (BootWait, ARMED, 0, OPEN, ServedEnded, BootWait, 0, ARMED, GONE, Act::default(), "the HTTP server ending in the wait is only recorded"),
            (Stopping, ARMED, 0, OPEN, Int, Draining, 0, ARMED, OPEN, kill_drain, "888-894: kill the engines, abandon router.stop(), drain"),
            (Stopping, ARMED, 1, OPEN, Int, Draining, 1, ARMED, OPEN, kill_drain, "888-894 after a failed load: the force keeps rc 1"),
            (Stopping, ARMED, 0, OPEN, Term, Draining, 0, OFF, OPEN, kill_drain, "858-860, 888-894: a TERM after a first Ctrl+C forces"),
            (Stopping, OFF, 0, OPEN, Term, Stopping, 0, OFF, OPEN, Act::IGNORED, "859: a TERM after the first TERM is ignored"),
            (Stopping, ARMED, 0, OPEN, StopOk, Draining, 0, ARMED, OPEN, Act::OPEN_DRAIN, "884-890: router.stop() returned, httpd.shutdown()"),
            (Stopping, ARMED, 0, OPEN, StopErr, Draining, 0, ARMED, OPEN, Act::OPEN_DRAIN, "895-896: another exception: a warning, rc unchanged"),
            (Stopping, ARMED, 0, OPEN, StopClosed, Draining, 1, ARMED, OPEN, Act::OPEN_DRAIN, "deviation (integrator): an unproven filing: rc 1"),
            (Stopping, ARMED, 0, OPEN, StopPanicked, Draining, 1, ARMED, OPEN, Act::OPEN_DRAIN, "deviation (integrator, #4): a panicked stop task: rc 1"),
            (Stopping, ARMED, 0, OPEN, StopBusy, Stopping, 0, ARMED, OPEN, Act::REFILE, "deviation (defence): a Busy Stop is filed again (885 blocks)"),
            (Stopping, ARMED, 0, OPEN, ServedEnded, Stopping, 0, ARMED, GONE, Act::default(), "the HTTP server ending in router.stop() is only recorded"),
            (Stopping, ARMED, 0, GONE, StopOk, Done, 0, ARMED, GONE, Act::OPEN_DRAIN, "884-890: the HTTP server already gone: nothing to drain"),
            (Draining, ARMED, 0, OPEN, Int, Done, 0, ARMED, OPEN, Act::FORCE, "888-894: kill the engines, abandon httpd.shutdown()"),
            (Draining, ARMED, 0, OPEN, Term, Done, 0, OFF, OPEN, Act::FORCE, "858-860, 888-894: an armed TERM in the drain forces"),
            (Draining, OFF, 0, OPEN, Term, Draining, 0, OFF, OPEN, Act::IGNORED, "859: a later TERM is ignored in the drain too"),
            (Draining, ARMED, 0, OPEN, ServedEnded, Done, 0, ARMED, GONE, Act::default(), "884-890: the drain ended: the closers are over"),
            (Draining, ARMED, 0, OPEN, DrainTimedOut, Done, 0, ARMED, OPEN, Act::default(), "deviation: the drain's own bound (the Python's exit Timer, 905-909, starts only after main() returns)"),
            (Running, ARMED, 0, OPEN, ServedFailed, Stopping, 1, ARMED, GONE, Act::START_STOP, "deviation: an HTTP server that ends with an error starts the stop, rc 1"),
            (BootWait, ARMED, 0, OPEN, ServedFailed, BootWait, 1, ARMED, GONE, Act::default(), "an error end in the wait is recorded with rc 1; the wait runs on"),
            (Stopping, ARMED, 0, OPEN, ServedFailed, Stopping, 1, ARMED, GONE, Act::default(), "an error end in router.stop() is recorded with rc 1"),
            (Draining, ARMED, 0, OPEN, ServedFailed, Done, 1, ARMED, GONE, Act::default(), "884-890: the drain ended, with an error: rc 1"),
            (Done, ARMED, 0, OPEN, ServedFailed, Done, 0, ARMED, OPEN, Act::default(), "unreachable: the driver returns at Done, before any HTTP end can reach it; pinned as nothing moving"),
        ];
        for (phase, term_armed, rc, served_ended, event, next_phase, next_rc, next_armed, next_served, want, why) in
            cells
        {
            let (next, act) = stop_step(
                StopState {
                    phase,
                    rc,
                    term_armed,
                    served_ended,
                },
                event,
            );
            assert_eq!(
                (next.phase, next.rc, next.term_armed, next.served_ended, act),
                (next_phase, next_rc, next_armed, next_served, want),
                "{phase:?} + {event:?} (TERM armed {term_armed}, rc {rc}, served ended {served_ended}): `serve/server.py @ basalt 0db0a4faa` {why}"
            );
        }
        every_other_cell_moves_nothing(&cells);
    }

    /// The sweep of the table test: every reachable combination no row names
    /// moves nothing - the phase and the rc stay, no act is taken; a TERM
    /// there is only ignored or disarms.
    fn every_other_cell_moves_nothing(cells: &[Row]) {
        use Phase::{BootWait, Done, Draining, Running, Stopping};
        use StopEvent::{
            BootFailed, BootWaitOver, DrainTimedOut, Fatal, Int, ServedEnded, ServedFailed, StopBusy, StopClosed,
            StopErr, StopOk, StopPanicked, Term,
        };
        // The sweep: every combination the rows above do not name moves
        // nothing - the phase and the rc stay, no act is taken. A TERM
        // there still disarms (an armed one raised into a phase where the
        // raise changes nothing) or is ignored (a disarmed one).
        // Only states the machine can stand in: serving and the failed-start
        // wait come before any signal (rc 0, TERM armed) and, serving, before
        // the HTTP server's end (which starts the stop); the drain is never
        // held with the HTTP server already ended (it moves on to the end).
        let reachable = |state: StopState| match state.phase {
            Running => state.rc == 0 && state.term_armed && !state.served_ended,
            BootWait => state.term_armed && (state.rc == 0 || state.served_ended),
            Draining => !state.served_ended,
            Stopping | Done => true,
        };
        let phases = [Running, BootWait, Stopping, Draining, Done];
        let events = [
            Int,
            Term,
            ServedEnded,
            ServedFailed,
            BootFailed,
            BootWaitOver,
            Fatal,
            StopOk,
            StopBusy,
            StopClosed,
            StopErr,
            StopPanicked,
            DrainTimedOut,
        ];
        for phase in phases {
            for event in events {
                for term_armed in [true, false] {
                    for rc in [0_u8, 1] {
                        for served_ended in [false, true] {
                            // A row names its (phase, event) whatever the rc
                            // and the served flag ride along; for a TERM the
                            // armed flag is part of the name, for nothing
                            // else does it matter.
                            let state = StopState {
                                phase,
                                rc,
                                term_armed,
                                served_ended,
                            };
                            if !reachable(state) {
                                continue;
                            }
                            let (next, act) = stop_step(state, event);
                            if let Some(want) = derived_cell(cells, state, event) {
                                assert_eq!(
                                    (next.phase, next.rc, next.term_armed, next.served_ended, act),
                                    want,
                                    "{phase:?} + {event:?} (TERM armed {term_armed}, rc {rc}, served ended {served_ended}): a named cell at another rc or served flag must do what its row does"
                                );
                                continue;
                            }
                            let expected_ignored = event == Term && !term_armed && phase != Done;
                            // A cell no row names moves nothing - the HTTP
                            // server's flag included.
                            assert_eq!(
                                (next.phase, next.rc, next.served_ended, act),
                                (phase, rc, served_ended, if expected_ignored { Act::IGNORED } else { Act::default() }),
                                "{phase:?} + {event:?} (TERM armed {term_armed}, rc {rc}, served ended {served_ended}) is in no row of the table, so it must move nothing"
                            );
                        }
                    }
                }
            }
        }
    }
    /// The first-select tie order (the round-5 review's F1): a signal in the
    /// same poll as a pending eager failure is a normal stop with rc 0 - the
    /// Python's loop sleeps one second and only then reads
    /// `first.boot_error` (`serve/server.py:869-879 @ basalt 0db0a4faa`), so a
    /// Ctrl+C or TERM during that sleep raises before the check, rc still 0 -
    /// while a pending eager failure beats an HTTP end in the same poll, so
    /// its rc 1 is never masked.
    #[tokio::test]
    async fn a_signal_racing_a_pending_eager_failure_stops_with_rc_0() {
        use std::future::{pending, ready};
        let failed = || async { "the eager load failed".to_string() };
        let served = || ready(Ok::<(), std::io::Error>(()));
        let first = first_of(ready(()), pending::<()>(), failed(), pending::<String>(), served()).await;
        assert!(matches!(first, First::Interrupt), "a Ctrl+C in the same poll wins");
        let (next, act) = stop_step(StopState::start(), first_event(first));
        assert_eq!(
            (next.phase, next.rc),
            (Phase::Stopping, 0),
            "869-879: the interrupted sleep stops with rc 0"
        );
        assert!(act.has(Act::STOPPING_LINE), "882-883: rc 0 says the stopping line");

        let first = first_of(pending::<()>(), ready(()), failed(), pending::<String>(), served()).await;
        assert!(matches!(first, First::Terminate), "a TERM in the same poll wins");
        let (next, _) = stop_step(StopState::start(), first_event(first));
        assert_eq!(
            (next.phase, next.rc),
            (Phase::Stopping, 0),
            "858-860, 869-879: rc 0 for a TERM too"
        );

        let http_error = || ready(Err::<(), std::io::Error>(std::io::Error::other("the listener died")));
        let first = first_of(
            pending::<()>(),
            pending::<()>(),
            failed(),
            pending::<String>(),
            http_error(),
        )
        .await;
        assert!(
            matches!(first, First::BootFailed),
            "a pending eager failure beats an HTTP end in the same poll"
        );
        let (next, _) = stop_step(StopState::start(), first_event(first));
        assert_eq!(
            next.phase,
            Phase::BootWait,
            "876-877: the failed load's wait, on to rc 1"
        );
    }

    /// H8 (lane E): the arm order the binary can never show - through it the
    /// registration's fatal is always published before the eager load can
    /// start (the registration finishes before the load spawns), so only a
    /// tie pinned here decides the order: with the fatal and the failed eager
    /// load both ready at once, the fatal wins (the rc 2, not the rc 1 of the
    /// boot error) - the Python reads `registry.fatal` BEFORE
    /// `first.boot_error` (`serve/server.py:873` before `:876`).
    #[tokio::test]
    async fn fatal_wins_a_tie_with_a_failed_eager_load() {
        use std::future::{pending, ready};
        let first = first_of(
            pending::<()>(),
            pending::<()>(),
            ready(String::from("the eager load failed")),
            ready(String::from("give up")),
            pending::<Result<(), std::io::Error>>(),
        )
        .await;
        assert!(
            matches!(first, First::Fatal),
            "the registration's fatal wins the tie with a failed eager load, not BootFailed"
        );
        assert!(
            !matches!(first, First::BootFailed),
            "the failed eager load must not win the tie: :873 reads registry.fatal before :876 reads first.boot_error"
        );
    }

    /// What a row's (phase, event) does at an rc or served flag the row does
    /// not name, or `None` when no row names the pair: the row's phase and
    /// act; an rc the row raises is raised (never lowered), any other rc is
    /// carried; the stopping line only at rc 0 (882, `if not rc`); a drain
    /// with the HTTP server already gone ends at once; a TERM disarms, no
    /// other event touches the armed flag; the HTTP server's end is the row's
    /// own literal - an end its row records (OPEN to GONE) is recorded here
    /// too, a server already gone stays gone. The row with the same served
    /// flag is preferred, so the GONE rows decide their own cells.
    fn derived_cell(cells: &[Row], state: StopState, event: StopEvent) -> Option<(Phase, u8, bool, bool, Act)> {
        let names = |cell: &&Row| {
            cell.0 == state.phase && cell.4 == event && (event != StopEvent::Term || cell.1 == state.term_armed)
        };
        let row = cells
            .iter()
            .filter(names)
            .find(|cell| cell.3 == state.served_ended)
            .or_else(|| cells.iter().find(names))?;
        let mut phase = row.5;
        if phase == Phase::Draining && state.served_ended {
            phase = Phase::Done;
        }
        let rc = if row.6 > row.2 { state.rc.max(row.6) } else { state.rc };
        let mut act = row.9;
        if state.rc != 0 && act.has(Act::STOPPING_LINE) {
            act = Act(act.0 & !Act::STOPPING_LINE.0);
        }
        let armed = state.term_armed && event != StopEvent::Term;
        let records_an_end = row.8 && !row.3;
        let served = state.served_ended || records_an_end;
        Some((phase, rc, armed, served, act))
    }

    /// The PRODUCTION force pass, run for real on the one engine this test
    /// spawned: LC5-F1 (integrator decision 2026-12-10) - the pass ends the
    /// engines the supervisor spawned through the engine registry
    /// (`flowtilla_engine::process::registry::kill_all`), so the engine here
    /// is spawned through the supervisor and registered, and the pass
    /// SIGKILLs it (`serve/server.py:891-894 @ basalt 0db0a4faa`:
    /// `proc.kill()`, the engine runs in a process group of its own, as the
    /// supervisor's spawn does). A second child of this test - a bare
    /// `sleep 30` in a process group of its own, registered nowhere - is a
    /// non-engine child that looks engine-shaped: the pass must leave it
    /// alone (P3: selection is by provenance, not by pgid), and the test
    /// ends it itself below. `nextest` runs every test in a process of its
    /// own, so this process has no child but this test's own.
    #[test]
    fn the_production_force_pass_sigkills_the_child_this_test_spawned() -> Result<(), String> {
        use std::os::unix::process::{CommandExt, ExitStatusExt};
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/lc5f1_force_pass");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).map_err(|err| format!("the scratch dir creates: {err}"))?;
        let mut engine = flowtilla_engine::process::spawn::spawn(&flowtilla_engine::process::spawn::SpawnRequest::new(
            vec!["sleep".to_string(), "30".to_string()],
            dir,
            "lc5f1_force_pass",
        ))
        .map_err(|err| format!("the engine spawns: {err}"))?;
        let pid = engine.pid();
        // A second child of this test in a process group of its own but
        // registered nowhere: not an engine, so the pass must leave it alone.
        // The test ends it itself below.
        let mut helper = std::process::Command::new("sleep")
            .arg("30")
            .process_group(0)
            .spawn()
            .map_err(|err| format!("the helper `sleep 30` spawns: {err}"))?;
        let listed = flowtilla_server::startup::direct_child_pids();
        assert!(
            listed.contains(&pid),
            "`/proc/{}/task/*/children` must list this test's own engine {pid}, it read {listed:?}",
            std::process::id()
        );
        let ended = kill_engine_children();
        assert!(ended, "the pass must report the engine it found");
        let status = engine
            .wait_bounded(Duration::from_secs(2))
            .map_err(|err| format!("the engine this test spawned is waited for: {err}"))?
            .ok_or_else(|| "the killed engine must end within the bound".to_string())?;
        assert_eq!(
            status.signal(),
            Some(9),
            "the production pass must SIGKILL the registered engine"
        );
        // A SIGKILL is not reaped at once: watch the helper for 300 ms, so a
        // kill the pass sent it has time to show.
        let mut helper_alive = true;
        for _ in 0..30 {
            if helper
                .try_wait()
                .map_err(|err| format!("the helper is polled: {err}"))?
                .is_some()
            {
                helper_alive = false;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        helper
            .kill()
            .map_err(|err| format!("the test ends its own helper: {err}"))?;
        helper
            .wait()
            .map_err(|err| format!("the helper is waited for: {err}"))?;
        assert!(
            helper_alive,
            "the pass killed a child the supervisor never spawned: only engines may be killed"
        );
        Ok(())
    }

    /// The panic guard: `None` when the work PANICKED - the Python's own
    /// `:848-851` give-up, never a lost report - and `Some` of its answer
    /// otherwise. The guard is generic over the answer, so the report's
    /// `true` only when it reached `finish` and the checks' books ride the
    /// same body.
    #[test]
    fn a_panicking_report_is_none() {
        assert!(
            guarded(|| panic!("boom")).is_none(),
            "a panicking report is None, the crash is the give-up"
        );
        assert_eq!(guarded(|| true), Some(true), "a report that finished is Some(true)");
        assert_eq!(guarded(|| false), Some(false), "a give-up is Some(false)");
        assert_eq!(guarded(|| 7), Some(7), "the guard carries any answer through");
    }

    /// Step g's checks under the guard (M2): a PANICKING check is the
    /// give-up, and the seam `run` calls answers with run's own give-up
    /// answer, [`REFUSED`], never unwinding the start. The checks' own `Err`
    /// is a refusal the caller still answers with [`REFUSED`], so both the
    /// crash and a refused model end the start on the same code.
    #[test]
    fn a_panicking_check_gives_up() {
        let answer = guarded_books(|| panic!("check"));
        assert_eq!(
            answer.err(),
            Some(REFUSED),
            "a panicking check gives up on run's answer, REFUSED"
        );
        let refused = guarded_books(|| Err("a model refused".to_string()));
        assert_eq!(refused.err(), Some(REFUSED), "a refused model is refused on REFUSED");
    }

    /// The eager gate's truth table: the load starts only when the
    /// registration FINISHED and SLOT 0 passed - a crash or a give-up
    /// (`finished` false) never starts it, nor does a refused slot 0 nor a
    /// later model's pass.
    #[test]
    fn the_eager_load_needs_a_finished_registration_and_slot_zero() {
        assert!(
            eager_may_start(true, &[None, Some("x".to_string())]),
            "a finished registration with slot 0 passed starts the load"
        );
        assert!(
            !eager_may_start(false, &[None]),
            "a crash or a give-up never starts the load, slot 0 or not"
        );
        assert!(
            !eager_may_start(true, &[Some("x".to_string()), None]),
            "a refused slot 0 never starts the load, never a later model's"
        );
        assert!(!eager_may_start(true, &[]), "no slots means no load");
    }

    /// The eager poll's name (L4): the SLOT 0 name off the start-up registry's
    /// slots - matched by index 0, kept as written, so an all-whitespace alias
    /// stays `" "` and the poll matches the row the router installs at READY -
    /// and `None` when the slots carry no slot 0.
    #[test]
    fn the_eager_poll_matches_the_slot_zero_name() {
        let slots = vec![(0, " ".to_string()), (1, "second".to_string())];
        assert_eq!(
            eager_poll_name(&slots).as_deref(),
            Some(" "),
            "the poll matches slot 0's name as written, whitespace and all"
        );
        let ordered = vec![(0, "first".to_string()), (1, "second".to_string())];
        assert_eq!(
            eager_poll_name(&ordered).as_deref(),
            Some("first"),
            "the poll matches the index-0 slot, not the first in the list"
        );
        let swapped = vec![(1, "second".to_string()), (0, "first".to_string())];
        assert_eq!(
            eager_poll_name(&swapped).as_deref(),
            Some("first"),
            "the poll finds index 0 wherever it stands in the list"
        );
        assert_eq!(eager_poll_name(&[]).as_deref(), None, "no slot 0 is no name");
    }

    /// The count-mismatch give-up of `startup_registry`: the booked models and
    /// the start-up slots of different lengths are the whole start's give-up -
    /// the give-up line, then `None`, which the caller turns into the rc 2
    /// abort, the same whole-start give-up the books' refusal takes.
    #[test]
    fn a_slot_count_mismatch_gives_up() -> Result<(), String> {
        let text = r#"{"models": [{"model": "packs/alpha.basalt", "backend": "basalt"},
                                  {"model": "packs/beta.basalt", "backend": "basalt"}]}"#;
        let (loaded, path) = write_config(text, "lc_h9_mismatch.json")?;
        let words = ["--config".to_string(), path.display().to_string()];
        let cli = parse_server_cli(&words)?;
        let settings = model_settings(&loaded.file, &cli)?;
        let mut setup = Setup::new(Config::default());
        let mut cfg = ServerConfig::default();
        let booked = book_settings(&mut setup, &mut cfg, &loaded, &settings)?;
        // One slot short of the books: the mismatch is the whole start's.
        let answer = startup_registry(&mut setup, &booked, &settings[..1]);
        assert!(answer.is_none(), "a count mismatch gives up on the whole start");
        Ok(())
    }

    /// Books two models on card 0 under card-share, loads both and reads the
    /// card view's residents: the booked `vram-budget-mib` values are the
    /// only thing that lets the second load stand beside the first, so the
    /// residents are the booking's proof (the `Setup` core is not readable
    /// from here). `budgets` gives both entries the same budget, or neither
    /// the key.
    async fn residents_after_two_loads(budgets: bool, file: &str) -> Result<Vec<String>, String> {
        let budget = if budgets { ", \"vram-budget-mib\": 48000" } else { "" };
        let text = format!(
            r#"{{"server": {{"co-resident": true, "card-share": true}},
                        "models": [
                            {{"model": "packs/a.basalt", "alias": "A", "backend": "basalt"{budget}}},
                            {{"model": "packs/b.basalt", "alias": "B", "backend": "basalt"{budget}}}]}}"#
        );
        let (loaded, settings) = merged(&text, file, 1)?;
        let mut setup = Setup::new(Config {
            co_resident: true,
            card_share: true,
            card_share_reserve_mib: 1024,
            ..Config::default()
        });
        let mut cfg = ServerConfig::default();
        let booked = book_settings(&mut setup, &mut cfg, &loaded, &settings)?;
        let (registry, slots) =
            startup_registry(&mut setup, &booked, &settings).ok_or("the booked models and the start-up slots pair")?;
        let (recorder, _rx) = ArgvRecorder::new();
        let recorder = Arc::new(recorder);
        let mut backends: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> = BTreeMap::new();
        for entry in &booked {
            backends.insert(entry.replica, Arc::clone(&recorder) as Arc<dyn ReplicaBackend>);
        }
        let handle = setup.spawn_with_registry(registry, backends, None, Hooks::logging());
        // Both budgets plus the reserve fit the total, and the free VRAM
        // covers a budget, so a budgeted pair shares (docs/card-share-design.md).
        handle
            .hw(Snapshot {
                taken_at: Instant::now(),
                cards: vec![CardReading {
                    nvml_index: 0,
                    cuda_index: Some(0),
                    total_mib: Some(100_000),
                    free_mib: Some(90_000),
                    processes: Some(Vec::new()),
                }],
                available_ram_mib: Some(65_536),
            })
            .map_err(|err| err.to_string())?;
        report_slots(&handle.registry(), &slots, &[None, None]);
        for entry in &booked {
            let turn = handle.ids().next_turn();
            let waiter = handle.load(turn, entry.model).map_err(|err| format!("{err:?}"))?;
            answered(waiter).await?;
        }
        let mut residents = Vec::new();
        for _ in 0..500 {
            let waiter = handle.views(Views::Cards).map_err(|err| err.to_string())?;
            let reply = tokio::time::timeout(Duration::from_secs(5), waiter)
                .await
                .map_err(|_| "the actor never answered the cards view".to_string())?
                .map_err(|err| err.to_string())?;
            let Reply::Cards(rows) = reply else {
                return Err("the cards view answers with its rows".to_string());
            };
            residents = rows
                .into_iter()
                .find(|row| row.card == 0)
                .map(|row| row.residents)
                .unwrap_or_default();
            residents.sort();
            if residents == ["A".to_string(), "B".to_string()] || residents == ["B".to_string()] {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        handle.stop().await.map_err(|err| format!("{err:?}"))?;
        Ok(residents)
    }

    /// A `"vram-budget-mib": 48000` entry books `Model.vram_budget_mib ==
    /// Some(48000)`: with budgets on both models the second load stands
    /// beside the first on card 0. Without the key the budget is `None` and
    /// the second load swaps the first out as S6 does today.
    #[tokio::test]
    async fn booking_a_vram_budget_shares_the_card() -> Result<(), String> {
        assert_eq!(
            residents_after_two_loads(true, "card_share_booking_budget.json").await?,
            ["A".to_string(), "B".to_string()],
            "two budgeted models share card 0"
        );
        assert_eq!(
            residents_after_two_loads(false, "card_share_booking_no_budget.json").await?,
            ["B".to_string()],
            "without a budget the second load swaps the first out"
        );
        Ok(())
    }

    /// Books one model from `text` (plus `extra` command-line words),
    /// loads it through a recording backend and returns the booked launch
    /// spec the actor launched with - the `Setup` store itself is not
    /// readable from here.
    async fn booked_launch_spec(text: &str, file: &str, extra: &[&str]) -> Result<LaunchSpec, String> {
        let (loaded, settings) = merged_with(text, file, 1, extra)?;
        let mut setup = Setup::new(Config::default());
        let mut cfg = ServerConfig::default();
        let booked = book_settings(&mut setup, &mut cfg, &loaded, &settings)?;
        let (registry, slots) =
            startup_registry(&mut setup, &booked, &settings).ok_or("the booked models and the start-up slots pair")?;
        let (recorder, mut rx) = ArgvRecorder::new();
        let mut backends: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> = BTreeMap::new();
        backends.insert(booked[0].replica, Arc::new(recorder) as Arc<dyn ReplicaBackend>);
        let handle = setup.spawn_with_registry(registry, backends, None, Hooks::logging());
        handle
            .hw(flowtilla_server::testing::machine_snapshot(1))
            .map_err(|err| err.to_string())?;
        report_slots(&handle.registry(), &slots, &[None]);
        let turn = handle.ids().next_turn();
        let waiter = handle.load(turn, booked[0].model).map_err(|err| format!("{err:?}"))?;
        answered(waiter).await?;
        let spec = await_spec(&mut rx).await?;
        handle.stop().await.map_err(|err| format!("{err:?}"))?;
        Ok(spec)
    }

    /// A `"kv-pool": 1000000` entry books a launch spec whose engine words
    /// carry `--kv-pool 1000000` and no `--vram-budget-mib` (the budget is
    /// a server setting); `--kv-pool full` on the command line wins over
    /// the entry's value, and an entry without a kv-pool books no word.
    #[tokio::test]
    async fn booking_a_kv_pool_reaches_the_engine_words() -> Result<(), String> {
        let spec = booked_launch_spec(
            r#"{"models": [{"model": "packs/kv.basalt", "backend": "basalt", "kv-pool": 1000000, "vram-budget-mib": 48000}]}"#,
            "f2_kv_entry.json",
            &[],
        )
        .await?;
        assert!(
            has_pair(&spec.engine_words, "--kv-pool", "1000000"),
            "the entry's kv-pool reaches the engine: {:?}",
            spec.engine_words
        );
        assert!(
            !spec.engine_words.iter().any(|word| word == "--vram-budget-mib"),
            "the vram budget is a server setting, not an engine word: {:?}",
            spec.engine_words
        );

        let spec = booked_launch_spec(
            r#"{"models": [{"model": "packs/kv.basalt", "backend": "basalt", "kv-pool": 1000000}]}"#,
            "f2_kv_cli.json",
            &["--kv-pool", "full"],
        )
        .await?;
        assert!(
            has_pair(&spec.engine_words, "--kv-pool", "full"),
            "the command line wins over the entry: {:?}",
            spec.engine_words
        );
        assert!(
            !has_pair(&spec.engine_words, "--kv-pool", "1000000"),
            "the entry's value does not stand beside the command line's: {:?}",
            spec.engine_words
        );

        let spec = booked_launch_spec(
            r#"{"models": [{"model": "packs/kv.basalt", "backend": "basalt"}]}"#,
            "f2_kv_none.json",
            &[],
        )
        .await?;
        assert!(
            !spec.engine_words.iter().any(|word| word == "--kv-pool"),
            "no kv-pool, no word: {:?}",
            spec.engine_words
        );
        Ok(())
    }

    /// A placement variant of a `"kv-pool"` entry gets the floor too: the
    /// variant's launch spec carries `--kv-pool 1000000` and no
    /// `--vram-budget-mib`.
    #[test]
    fn a_placement_variant_gets_the_kv_pool() -> Result<(), String> {
        let text = r#"{"server": {"co-resident": true},
                       "models": [{"model": "packs/kvplaced.basalt", "backend": "basalt", "kv-pool": 1000000, "vram-budget-mib": 48000,
                       "placements": [{"gpu": 0}, {"gpu": 1}]}]}"#;
        let (loaded, settings) = merged(text, "f2_kv_placement.json", 2)?;
        let model = settings.first().ok_or("the entry merges into settings")?;
        let multi = config_multi(&settings);
        for (one, variant) in model.placements.iter().zip(&model.variants) {
            let launch = placement_launch(&loaded.models[0], one, variant, multi);
            assert!(
                has_pair(&launch.engine_words, "--kv-pool", "1000000"),
                "the variant's launch carries the entry's kv-pool: {:?}",
                launch.engine_words
            );
            assert!(
                !launch.engine_words.iter().any(|word| word == "--vram-budget-mib"),
                "the vram budget is a server setting, not an engine word: {:?}",
                launch.engine_words
            );
        }
        Ok(())
    }

    #[test]
    fn booking_a_model_with_no_pack_books_its_launch_sampling_in_launch_order() -> Result<(), String> {
        let text = r#"{"models": [{"model": "packs/alpha.basalt", "backend": "basalt", "temperature": 0.7, "seed": 42, "reasoning-effort": "high"}]}"#;
        let (loaded, path) = write_config(text, "lc_h2_booking.json")?;
        let words = ["--config".to_string(), path.display().to_string()];
        let cli = parse_server_cli(&words)?;
        let settings = model_settings(&loaded.file, &cli)?;
        let mut setup = Setup::new(Config::default());
        let mut cfg = ServerConfig::default();
        let booked = book_settings(&mut setup, &mut cfg, &loaded, &settings)?;
        let model = booked[0].model;
        let Some(defaults) = cfg.sampling_defaults_of(model) else {
            panic!("the model booked its sampling");
        };
        let keys: Vec<&str> = defaults.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            ["temperature", "seed"],
            "the merged sampling keys, in Python's order"
        );
        let chat = cfg.chat_defaults_of(model);
        assert_eq!(chat.sampling.temperature, Some(0.7));
        assert_eq!(chat.sampling.seed, Some(42));
        assert_eq!(chat.reasoning_effort.as_deref(), Some("high"));
        Ok(())
    }

    #[test]
    fn a_launch_value_python_refuses_refuses_the_booking_naming_the_model() -> Result<(), String> {
        let text = r#"{"models": [{"model": "packs/alpha.basalt", "backend": "basalt"}]}"#;
        let (loaded, path) = write_config(text, "lc_h2_refused.json")?;
        let words = ["--config".to_string(), path.display().to_string()];
        let cli = parse_server_cli(&words)?;
        let mut settings = model_settings(&loaded.file, &cli)?;
        settings[0].argv.push("--temperature".to_string());
        settings[0].argv.push("-1".to_string());
        let mut setup = Setup::new(Config::default());
        let mut cfg = ServerConfig::default();
        let Err(err) = book_settings(&mut setup, &mut cfg, &loaded, &settings) else {
            panic!("the launch value Python refuses must refuse the booking");
        };
        assert!(
            err.starts_with("--config: model "),
            "the refusal is the whole start's: {err}"
        );
        assert!(err.contains("alpha"), "the refusal names the model: {err}");
        Ok(())
    }

    #[test]
    fn a_model_without_a_readable_pack_books_its_launch_defaults_and_is_left_to_the_check() -> Result<(), String> {
        let text =
            r#"{"models": [{"model": "packs/absent.basalt", "backend": "basalt", "temperature": 0.3, "seed": 7}]}"#;
        let (loaded, path) = write_config(text, "lc_h2_absent_pack.json")?;
        let words = ["--config".to_string(), path.display().to_string()];
        let cli = parse_server_cli(&words)?;
        let settings = model_settings(&loaded.file, &cli)?;
        let mut setup = Setup::new(Config::default());
        let mut cfg = ServerConfig::default();
        let booked = book_settings(&mut setup, &mut cfg, &loaded, &settings)?;
        let model = booked[0].model;
        let Some(defaults) = cfg.sampling_defaults_of(model) else {
            panic!("the launch defaults are booked");
        };
        assert_eq!(
            defaults.get("temperature").and_then(serde_json::Value::as_f64),
            Some(0.3)
        );
        assert!(
            cfg.chat_defaults.contains_key(&model),
            "the model is booked despite the absent pack"
        );
        Ok(())
    }
}
