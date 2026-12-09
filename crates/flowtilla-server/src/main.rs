//! The `flowtilla` binary entry point: parse config, build the router and serve
//! HTTP (`docs/plan.md` §3).
//!
//! Task LC5 (run 4b): the generic OpenAI-child adapter only. The Basalt arm
//! lands with LA4 and the mock engine with LA7, so a build without `--config`,
//! with `--mock-engine` or with a model whose backend is not `openai_child`
//! refuses at start-up (step `c`). The Python's order is kept: telemetry before
//! the runtime, the command line, the machine reading the config load needs,
//! the config, the router books, the bind (`serve/server.py:660-663
//! @ basalt 0db0a4faa`: a taken port fails before anything starts), the actor,
//! serving, the eager first load (`serve/server.py:824-834
//! @ basalt 0db0a4faa`), and the stop (`serve/server.py:847-905
//! @ basalt 0db0a4faa`: the first signal stops, the second leaves at once).
//! Basalt's `[server]` console lines are not kept (`docs/design.md` line 87):
//! every line here is a `tracing` event.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Instant, UNIX_EPOCH};

use flowtilla_config::cli::{model_settings, parse_server_cli, Cli, ModelSettings};
use flowtilla_config::profile::BackendKind;
use flowtilla_config::schema::{load_config_file_with_profiles, LoadedConfig};
use flowtilla_engine::backend::LaunchSpec;
use flowtilla_engine::openai_child::backend::{LifeBounds, OpenAiChildBackend};
use flowtilla_hw::hardware::{Hardware, MachineReader, Snapshot};
use flowtilla_hw::nvml::Nvml;
use flowtilla_hw::procfs::ProcFs;
use flowtilla_router::api::{Config, ModelId, ReplicaBackend, ReplicaId, Reply, RouterHandle, Setup};
use flowtilla_server::routes::{self, ServerConfig};
use flowtilla_server::startup;
use tokio::signal::unix::{signal, Signal, SignalKind};

/// The refused-start-up exit code (the Python's `SystemExit` texts).
const REFUSED: u8 = 2;

/// The exit code of a process the second signal ended, the shell's 128+SIGINT
/// (`serve/server.py:847-905 @ basalt 0db0a4faa` re-raises the second one).
const SIGNALLED: u8 = 130;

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
    // a. telemetry first (plan §12 item 3, docs/design.md line 9).
    let _telemetry = match startup::init_telemetry(|key| std::env::var(key).ok()) {
        Ok(telemetry) => telemetry,
        Err(err) => {
            eprintln!("flowtilla: {err}");
            return ExitCode::from(REFUSED);
        }
    };
    // b. the command line (`serve/config.py`'s parse; a refusal is its text).
    let words: Vec<String> = std::env::args().skip(1).collect();
    let cli = match parse_server_cli(&words) {
        Ok(cli) => cli,
        Err(err) => {
            tracing::error!("{err}");
            return ExitCode::from(REFUSED);
        }
    };
    // c. what this build does not run yet (task LC5: the Basalt arm lands with
    // LA4, the mock backend with LA7).
    if cli.args.mock_engine {
        tracing::error!("--mock-engine is not wired yet: the mock backend lands with LA7");
        return ExitCode::from(REFUSED);
    }
    let Some(config_path) = cli.args.config.clone() else {
        tracing::error!("only --config model entries with \"backend\": \"openai_child\" run in this build; the Basalt arm lands with LA4");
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
    runtime.block_on(run(&cli, Path::new(&config_path)))
}

/// The runtime-side steps (task LC5 e-l): the machine, the config, the router
/// books, the bind, the actor, serving, the eager first load and the stop.
async fn run(cli: &Cli, config_path: &Path) -> ExitCode {
    // e. the machine: NVML for the cards, `/proc` for the RAM (docs/plan.md
    // §12a); without NVML there are no cards to assume, `/proc` alone.
    let hardware: Arc<dyn Hardware> = match Nvml::new() {
        Ok(nvml) => Arc::new(MachineReader::new(nvml, ProcFs::new())),
        Err(err) => {
            tracing::warn!("no NVML ({err}); running without card readings");
            Arc::new(ProcFs::new())
        }
    };
    let card_count = hardware.card_count().unwrap_or(0);
    // f. the config and the merged settings (`--config` refusals carry the
    // Python's `--config` word: `serve/server.py:603-605 @ basalt 0db0a4faa`).
    let (loaded, settings) = match read_models(cli, config_path, card_count) {
        Ok(models) => models,
        Err(line) => {
            tracing::error!("{line}");
            return ExitCode::from(REFUSED);
        }
    };
    let Some(first) = settings.first() else {
        tracing::error!("--config: {} gives no models", config_path.display());
        return ExitCode::from(REFUSED);
    };
    let mut cfg = match startup::server_config(cli, first) {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::error!("{err}");
            return ExitCode::from(REFUSED);
        }
    };
    // g. the router's books. Only the two `Config` fields a `ServerArgs` field
    // names 1:1 are wired (`serve/server.py:686-687 @ basalt 0db0a4faa` wires
    // `outside_mib`; `--co-resident` is the same flag under the same name); the
    // rest keep the `Config` defaults this far.
    let mut setup = Setup::new(Config {
        co_resident: cli.args.co_resident,
        outside_mib: u64::try_from(cli.args.outside_mib).unwrap_or(0),
        ..Config::default()
    });
    let ledger = startup::ledger_path(|key| std::env::var(key).ok());
    if let Some(path) = &ledger {
        for line in startup::read_ledger(&mut setup, path) {
            tracing::warn!("{line}");
        }
    }
    // The child logs live beside the ledger (`logs` under the ledger's
    // directory), or under the working directory without one.
    let log_dir = ledger
        .as_deref()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("logs"), |dir| dir.join("logs"));
    let mut backends: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> = BTreeMap::new();
    if let Err(line) = book_models(&mut setup, &mut cfg, &mut backends, &loaded, &settings, &log_dir) {
        tracing::error!("{line}");
        return ExitCode::from(REFUSED);
    }
    let first_model: Option<ModelId> = cfg.models.first().map(|(model, _)| *model);
    cfg.card_count = card_count;
    cfg.created = UNIX_EPOCH.elapsed().map_or(0, |since| since.as_secs());
    let host = first.host().to_owned();
    let port = first.port();
    // h. bind first: a taken port fails before anything starts
    // (`serve/server.py:660-663 @ basalt 0db0a4faa`).
    let listener = match tokio::net::TcpListener::bind((host.as_str(), port)).await {
        Ok(listener) => listener,
        Err(_err) => {
            tracing::error!("port {port} is in use (--port {port})");
            return ExitCode::from(REFUSED);
        }
    };
    // i. the actor, and one machine reading pushed before the first request
    // (the second `Arc` of the same reader stands behind `hardware`).
    let handle = setup.spawn(backends, Some(Arc::clone(&hardware)), startup::production_hooks(ledger));
    if let Err(err) = handle.hw(first_snapshot(&hardware, Instant::now())) {
        tracing::warn!("the first machine reading did not reach the actor ({err})");
    }
    // j. serve (`serve/server.py:690-692 @ basalt 0db0a4faa`; the `[ready]`
    // console line is a `tracing` event instead: docs/design.md line 87).
    let signals = match signal_pair() {
        Ok(signals) => signals,
        Err(err) => {
            tracing::error!("cannot install the stop signal handlers: {err}");
            return ExitCode::from(REFUSED);
        }
    };
    let api_key = cfg.api_key.clone();
    let app = routes::app(handle.clone(), cfg);
    tracing::info!("ready http://{host}:{port}/v1");
    // `serve/server.py:693-701 @ basalt 0db0a4faa`: beyond loopback the Python
    // lists its LAN addresses and warns about an open server with no key. The
    // address lines stand skipped: `security::lan_addresses` lives behind the
    // crate's private `mod security` (`lib.rs`), and the binary has no public
    // door to it.
    if flowtilla_config::cli::exposed_without_key(&host, &api_key) {
        tracing::warn!("no api key, open to the network (--api-key KEY)");
    }
    let (mut sigint, mut sigterm) = signals;
    let served = axum::serve(listener, app).with_graceful_shutdown(async move {
        tokio::select! {
            Some(_info) = sigint.recv() => tracing::info!("SIGINT: stopping"),
            Some(_info) = sigterm.recv() => tracing::info!("SIGTERM: stopping"),
        }
    });
    // k. the eager first load unless the first model's settings say `--lazy`
    // (`serve/server.py:824-834 @ basalt 0db0a4faa`).
    if !first.lazy() {
        if let Some(model) = first_model {
            spawn_eager_load(&handle, model);
        }
    }
    if let Err(err) = served.await {
        tracing::error!("the HTTP server ended ({err})");
    }
    // l. the stop.
    stop_router(handle).await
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

/// Step g: the router's books for every configured model, in the file's order:
/// the cold model on its first `--gpu` card, its full launch spec, its
/// OpenAI-child backend logging under `log_dir`, and the `/v1/models` row.
/// Refuses a model this build cannot run yet (task LC5: the Basalt arm lands
/// with LA4).
///
/// # Errors
///
/// The refusal line.
fn book_models(
    setup: &mut Setup,
    cfg: &mut ServerConfig,
    backends: &mut BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>>,
    loaded: &LoadedConfig,
    settings: &[ModelSettings],
    log_dir: &Path,
) -> Result<(), String> {
    if let Some(bad) = loaded
        .models
        .iter()
        .find(|spec| spec.backend != BackendKind::OpenAiChild)
    {
        return Err(format!(
            "only --config model entries with \"backend\": \"openai_child\" run in this build; the Basalt arm lands with LA4 (model {})",
            bad.name
        ));
    }
    for (index, spec) in loaded.models.iter().enumerate() {
        let card = first_card(settings.get(index));
        let (model, replica) = setup.model(&spec.name, card, Vec::new());
        setup.launch_spec(model, LaunchSpec::from_model_spec(spec));
        // `load_config_file_with_profiles` refuses an `openai_child` entry
        // without a profile, so this is the one case the loader never leaves.
        let Some(profile) = spec.profile.clone() else {
            return Err(format!(
                "--config: model {}: an \"openai_child\" entry carries no profile",
                spec.name
            ));
        };
        let backend = OpenAiChildBackend::new(profile, log_dir.to_path_buf(), spec.name.clone())
            .with_bounds(LifeBounds::production());
        backends.insert(replica, Arc::new(backend) as Arc<dyn ReplicaBackend>);
        cfg.models.push((model, spec.name.clone()));
    }
    Ok(())
}

/// Step k: the eager first load (`serve/server.py:824-834
/// @ basalt 0db0a4faa`): `Preload` on a turn from the core's own ids, sent off
/// the serving path; its refusal is logged, never fatal (the Python logs the
/// eager load's `EngineError` and serves anyway).
fn spawn_eager_load(handle: &RouterHandle, model: ModelId) {
    let handle = handle.clone();
    tokio::spawn(async move {
        let waiter = match handle.preload(handle.ids().next_turn(), model) {
            Ok(waiter) => waiter,
            Err(err) => {
                tracing::warn!("the eager start-up load was not queued ({err})");
                return;
            }
        };
        match waiter.await {
            Ok(Reply::Preloaded { .. }) => tracing::debug!("the eager start-up load was queued"),
            Ok(reply) => tracing::warn!("the eager start-up load answered {reply}"),
            Err(err) => tracing::warn!("the eager start-up load failed ({err})"),
        }
    });
}

/// Step l: the stop (`serve/server.py:847-905 @ basalt 0db0a4faa`): `Stop` to
/// the router and the wait for its end; a second SIGINT/SIGTERM while it stops
/// leaves at once with the signal's code (the Python re-raises it, the shell
/// sees 128+SIGINT).
async fn stop_router(handle: RouterHandle) -> ExitCode {
    let stop = handle.stop();
    match signal_pair() {
        Ok((mut sigint, mut sigterm)) => {
            tokio::select! {
                stopped = stop => {
                    if let Err(err) = stopped {
                        tracing::warn!("the router did not stop cleanly ({err})");
                    }
                }
                _ = async {
                    tokio::select! {
                        info = sigint.recv() => info,
                        info = sigterm.recv() => info,
                    }
                } => {
                    tracing::error!("another stop signal: leaving now");
                    return ExitCode::from(SIGNALLED);
                }
            }
        }
        Err(err) => {
            tracing::warn!("no second stop-signal listener ({err}); waiting for the stop");
            if let Err(err) = stop.await {
                tracing::warn!("the router did not stop cleanly ({err})");
            }
        }
    }
    ExitCode::SUCCESS
}

/// The SIGINT and SIGTERM listeners (`tokio::signal::unix`): the graceful
/// shutdown waits on the first of the pair, and the stop waits on a fresh pair
/// for the second one.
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
/// read contributes `None`, never an error of its own.
fn first_snapshot(reader: &Arc<dyn Hardware>, now: Instant) -> Snapshot {
    Snapshot {
        taken_at: now,
        cards: reader.cards().unwrap_or_default(),
        available_ram_mib: reader.available_ram_mib().ok(),
    }
}

#[cfg(test)]
mod tests {
    use super::first_card;
    use flowtilla_config::cli::{model_settings, parse_server_cli, ModelSettings};
    use flowtilla_config::schema::ConfigFile;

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

    fn card(words: &[&str]) -> Result<u32, String> {
        Ok(first_card(Some(&settings(words)?)))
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
}
