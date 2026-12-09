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
//! serving, the eager first load and its failed-load exit 1
//! (`serve/server.py:824-834, 876-879 @ basalt 0db0a4faa`), and the stop
//! (`serve/server.py:847-909
//! @ basalt 0db0a4faa`: the first signal stops the router beside the HTTP
//! drain, a second TERM is ignored (857-860), a second INT forces (888-894),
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

use flowtilla_config::cli::{model_settings, parse_server_cli, Cli, ModelSettings};
use flowtilla_config::profile::BackendKind;
use flowtilla_config::schema::{load_config_file_with_profiles, LoadedConfig};
use flowtilla_engine::backend::LaunchSpec;
use flowtilla_engine::openai_child::backend::{LifeBounds, OpenAiChildBackend};
use flowtilla_hw::hardware::{Hardware, MachineReader, Snapshot};
use flowtilla_hw::nvml::Nvml;
use flowtilla_hw::procfs::ProcFs;
use flowtilla_router::api::{
    ModelId, ModelValue, ReplicaBackend, ReplicaId, Reply, RouterError, RouterHandle, Setup, Views,
};
use flowtilla_server::routes::{self, ServerConfig};
use flowtilla_server::startup;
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

/// The two seconds a failed eager first load lets the server serve before
/// the stop begins, so the requests already waiting on the load receive the
/// error (`serve/server.py:876-878 @ basalt 0db0a4faa`: `time.sleep(2)`,
/// then `rc = 1`, then the ordinary stop).
const BOOT_ERROR_WAIT: Duration = Duration::from_secs(2);

/// The exit code of a failed eager first load (`serve/server.py:878
/// @ basalt 0db0a4faa`: `rc = 1`, decided before the stop).
const BOOT_ERROR_RC: u8 = 1;

/// The beat the eager load's status row is read on: the Python's main loop
/// looks at `first.boot_error` once a second (`serve/server.py:870-876
/// @ basalt 0db0a4faa`).
const EAGER_ROW_POLL: Duration = Duration::from_secs(1);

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
        tracing::error!(
            "only --config model entries with \"backend\": \"openai_child\" run in this build; the Basalt arm lands with LA4"
        );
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
    let code = runtime.block_on(run(&cli, Path::new(&config_path)));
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

/// The runtime-side steps (task LC5 e-l): the machine, the config, the router
/// books, the bind, the actor, serving, the eager first load and the stop.
/// The answer is the exit code: the Python's `rc` - 2 for a refused start-up,
/// 1 for a failed eager first load, 0 once the server ran and stopped
/// (`serve/server.py:868-901 @ basalt 0db0a4faa`).
///
/// The Python's `registry.fatal` (`serve/server.py:873-875 @ basalt
/// 0db0a4faa`: the checks of the whole start failed, `rc = 2`) has no signal
/// this binary could read, and none is invented for it: there the
/// registration pass of the model checks is a thread that reports into the
/// server's own `registry`, whose `fatal` the main loop reads; here the
/// models are booked synchronously with `Setup` before its `spawn` and this
/// build starts no registration pass at all. The router's registry seam
/// reports INTO the actor only - `RouterHandle::registry` hands out a
/// `RegistryCtl` that files `ready`/`failed`/`finish`/`abort` and reads
/// nothing back - so no fatal start can be observed from `run`.
async fn run(cli: &Cli, config_path: &Path) -> u8 {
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
            return REFUSED;
        }
    };
    let Some(first) = settings.first() else {
        tracing::error!("--config: {} gives no models", config_path.display());
        return REFUSED;
    };
    let mut cfg = match startup::server_config(cli, first) {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::error!("{err}");
            return REFUSED;
        }
    };
    // g. the router's books. Only the two `Config` fields a settings option
    // names 1:1 are wired, off the first model's merged settings: the Python
    // reads both off `a = settings[0][0]` (`serve/server.py:606
    // @ basalt 0db0a4faa`) - the config file's `"server"` section included -
    // and wires them into the router's books beside `outside_mib`
    // (`serve/server.py:686-687 @ basalt 0db0a4faa`; `co-resident` is the same
    // option under the same name); the rest keep the `Config` defaults this
    // far.
    let mut setup = Setup::new(startup::router_config(first));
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
        return REFUSED;
    }
    let (first_model, first_name): (Option<ModelId>, Option<String>) = cfg
        .models
        .first()
        .map_or((None, None), |(model, name)| (Some(*model), Some(name.clone())));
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
            return REFUSED;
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
    // The first signal opens this gate beside the router stop - the Python's
    // `router.stop` runs before `httpd.shutdown` (`serve/server.py:885
    // @ basalt 0db0a4faa`): the stop begins first and the HTTP drain begins
    // with it, it never has to finish before the stop.
    let (drain_tx, served) = drain_gate(listener, app);
    tokio::pin!(served);
    // k. the eager first load unless the first model's settings say `--lazy`
    // (`serve/server.py:824-834 @ basalt 0db0a4faa`). Its outcome is the
    // Python's `first.boot_error` (`serve/server.py:876-879 @ basalt
    // 0db0a4faa`): a failure reaches `run` on this oneshot and the server
    // stops with exit code 1; a success drops the sender.
    let (eager_tx, eager_rx) = tokio::sync::oneshot::channel::<Result<(), String>>();
    if !first.lazy() {
        if let (Some(model), Some(name)) = (first_model, first_name.as_deref()) {
            spawn_eager_load(&handle, model, name, eager_tx);
        }
    }
    // The outcome as a serve-loop arm, sleeping on for a success or `--lazy`.
    let eager_failed = eager_failure(eager_rx);
    // l. the stop: the one signal pair and the served future go to
    // `stop_after_first` whole - the listeners live as long as the stop. The
    // failed eager load joins the wait like the Python's main loop
    // (`serve/server.py:870-879 @ basalt 0db0a4faa`): it decides its rc
    // BEFORE the stop, then raises its own Ctrl+C.
    let (first, rc) = tokio::select! {
        biased;
        _ = sigint.recv() => (First::Interrupt, 0_u8),
        _ = sigterm.recv() => (First::Terminate, 0_u8),
        ended = served.as_mut() => (First::Ended(ended), 0_u8),
        why = eager_failed => (First::BootFailed(why), BOOT_ERROR_RC),
    };
    if let First::BootFailed(why) = &first {
        // `serve/server.py:876-879 @ basalt 0db0a4faa`: the two seconds let
        // the requests already waiting on the load receive the error before
        // the stop begins.
        tracing::error!("the eager start-up load failed ({why}); stopping with exit code {rc}");
        tokio::time::sleep(BOOT_ERROR_WAIT).await;
    }
    // The router stop as a future: `RouterHandle::stop` answers with the
    // final `Core`, of which the stop keeps no use here - only its error
    // speaks. The stop's end is the drain bound's start (`stop_after_first`).
    let stop = async move { handle.stop().await.map(|_core| ()) };
    stop_after_first(stop, sigint, sigterm, drain_tx, first, served.as_mut(), rc).await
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

/// How the wait for the first stop ended: one of the two signals, or a
/// `served` that ended on its own - the Python's serve loop dying is no
/// reason to leave the engines up, and the next signal then finds the stop
/// already begun.
enum First {
    Interrupt,
    Terminate,
    Ended(Result<(), std::io::Error>),
    /// The eager first load failed - the Python's `first.boot_error`
    /// (`serve/server.py:876-879 @ basalt 0db0a4faa`). `run` logged the
    /// reason and waited the two seconds before entering the stop; the
    /// reason is carried for the log alone. The rc was decided before the
    /// stop, so the stop's "stopping" line stays unspoken (882: `if not
    /// rc`) and every exit path of the stop returns the decided rc.
    BootFailed(String),
}

/// The served future with its drain gate: axum's graceful shutdown waits on
/// the watch's `true`, which the first signal sends once the router stop has
/// begun - the Python arms `httpd.shutdown` beside `router.stop`, the stop
/// first (`serve/server.py:877-890 @ basalt 0db0a4faa`), and the gate is
/// that beside.
fn drain_gate(
    listener: tokio::net::TcpListener,
    app: axum::Router,
) -> (
    tokio::sync::watch::Sender<bool>,
    impl Future<Output = Result<(), std::io::Error>>,
) {
    let (drain_tx, drain_rx) = tokio::sync::watch::channel(false);
    let served = axum::serve(listener, app)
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
    (drain_tx, served)
}

/// Step l: the stop (`serve/server.py:847-909 @ basalt 0db0a4faa`). The first
/// signal - of either kind, the TERM takes Ctrl+C's path
/// (`server.py:857-860 @ basalt 0db0a4faa`) - logs the Python's line (883),
/// starts `handle.stop()` right away and opens the HTTP drain once the stop
/// has begun - the Python awaits `router.stop()` before `httpd.shutdown()`
/// (885, 877-890): the stop task is spawned first and a oneshot handshake
/// below opens the gate only after the stop's first poll has returned. The
/// router stop never
/// waits for the drain, a held stream or a queued request included. A second
/// TERM is ignored (859: `SIG_IGN`, "a later TERM must not cut the engine's
/// QUIT short"); a second INT forces like the Python's close loop (888-894):
/// the engine processes end and the stop returns - the exit code is the
/// Python's rc decided before the stop (0 for a signal, 1 for a failed eager
/// first load), never the signal's 130.
/// Once the router stop has ended, the drain may hold for `DRAIN_GRACE` at
/// most, the figure of the Python's exit timer (905-909). The `stop` is the
/// router stop's future (`RouterHandle::stop`), spawned so its beginning
/// precedes the drain and its end can re-arm the drain bound (see
/// `Sleep::reset` below). The `rc` is the
/// exit code decided BEFORE the stop - 0 for a signal, 1 for a failed eager
/// first load (`serve/server.py:868-901 @ basalt 0db0a4faa`: `rc` is set
/// first and every stop path returns it, the second Ctrl+C included); every
/// exit path of this stop returns exactly it.
async fn stop_after_first<S, F>(
    stop: F,
    mut sigint: Signal,
    mut sigterm: Signal,
    drain_tx: tokio::sync::watch::Sender<bool>,
    first: First,
    mut served: std::pin::Pin<&mut S>,
    rc: u8,
) -> u8
where
    S: Future<Output = Result<(), std::io::Error>>,
    F: Future<Output = Result<(), RouterError>> + Send + 'static,
{
    let mut drain_done = matches!(first, First::Ended(_));
    let mut stop_begun = false;
    let mut term_disarmed = false;
    let mut term_ignored_logged = false;
    match first {
        First::Interrupt => {
            tracing::info!("stopping (Ctrl+C again to force)");
            stop_begun = true;
        }
        First::Terminate => {
            tracing::info!("stopping (Ctrl+C again to force)");
            stop_begun = true;
            term_disarmed = true;
        }
        First::BootFailed(_) => {
            // `run` logged the failure and served the Python's two seconds
            // before entering; the stop is the ordinary one, and `if not
            // rc` (`serve/server.py:882-883 @ basalt 0db0a4faa`) keeps the
            // "stopping (Ctrl+C again to force)" line from a stop that
            // already knows its exit code.
            stop_begun = true;
        }
        First::Ended(Err(err)) => tracing::error!("the HTTP server ended ({err})"),
        First::Ended(Ok(())) => {}
    }
    // The stop is begun before the drain is opened, the order of the Python
    // (`serve/server.py:877-890 @ basalt 0db0a4faa`: `await router.stop()`
    // runs before `httpd.shutdown()`). `tokio::spawn` alone only queues the
    // task and this task's own yield is no order for it: on the
    // multi-threaded runtime `main` builds, a worker polls the stop whenever
    // it gets to it, and the drain used to open before any worker had polled
    // the stop. The oneshot is the real handshake: the wrapper polls the stop
    // once and signals only AFTER that first poll has RETURNED, so the drain
    // opens only once the first poll is over - not while it still runs on the
    // worker. A broken oneshot means the task was cancelled before it ever
    // polled - there is then no stop left to begin before the drain, and the
    // drain opens.
    let (stop_polled_tx, stop_polled_rx) = tokio::sync::oneshot::channel::<()>();
    let mut stop_task = tokio::spawn(async move {
        tokio::pin!(stop);
        let mut first_poll = None;
        std::future::poll_fn(|cx| {
            if first_poll.is_none() {
                first_poll = Some(stop.as_mut().poll(cx));
            }
            std::task::Poll::Ready(())
        })
        .await;
        if let Some(std::task::Poll::Ready(outcome)) = first_poll {
            let _ = stop_polled_tx.send(());
            outcome
        } else {
            let _ = stop_polled_tx.send(());
            stop.await
        }
    });
    let _ = stop_polled_rx.await;
    drain_tx.send_replace(true);
    let mut stop_done = false;
    // The drain's bound. `tokio::time::sleep` fixes its deadline at
    // `Instant::now() + d` when the `Sleep` is created, not at its first
    // poll, so this timer counts from the first signal until the stop arm
    // re-arms it (`Sleep::reset` below): from there it runs the full
    // `DRAIN_GRACE` from the moment the router stop ends, as the Python's
    // timer runs from the moment `main` returns (`serve/server.py:905-909
    // @ basalt 0db0a4faa`).
    let drain_timer = tokio::time::sleep(DRAIN_GRACE);
    tokio::pin!(drain_timer);
    loop {
        tokio::select! {
            biased;
            _ = sigint.recv() => {
                if stop_begun {
                    // The second Ctrl+C: the Python's close loop catches it,
                    // `kill()`s the engines and returns rc
                    // (`serve/server.py:888-894 @ basalt 0db0a4faa`). The
                    // router API has no forced engine end to call:
                    // `RegistryCtl::abort` (`actor/handles.rs:207-214`) is
                    // the registration pass's whole-start failure report
                    // (rule 12c) and ends no process. So the forced leave
                    // returns from the stop and lets the process exit; the
                    // engines still standing go with their parent-death
                    // signal - the `setpriv --pdeathsig TERM --` prefix of
                    // the spawn (`flowtilla-engine/src/process/spawn.rs`
                    // header), armed from the long-lived anchor thread.
                    tracing::warn!("second SIGINT: forcing the exit");
                    return rc;
                }
                tracing::info!("stopping (Ctrl+C again to force)");
                stop_begun = true;
            }
            _ = sigterm.recv() => {
                if term_disarmed {
                    if !term_ignored_logged {
                        term_ignored_logged = true;
                        tracing::info!(
                            "second SIGTERM ignored: the stop runs on \
             (`serve/server.py:857-860 @ basalt 0db0a4faa`)"
                        );
                    }
                } else {
                    term_disarmed = true;
                    tracing::info!("stopping (Ctrl+C again to force)");
                    stop_begun = true;
                }
            }
            stopped = &mut stop_task, if !stop_done => {
                stop_done = true;
                // The drain's bound starts here: the `Sleep`'s deadline was
                // fixed when it was created, so it is re-armed to run the
                // full `DRAIN_GRACE` from the moment the router stop ends.
                drain_timer.as_mut().reset(drain_deadline(tokio::time::Instant::now()));
                match stopped {
                    Ok(Ok(())) => {}
                    Ok(Err(err)) => tracing::warn!("the router did not stop cleanly ({err})"),
                    Err(err) => tracing::warn!("the router stop task ended ({err})"),
                }
            }
            ended = served.as_mut(), if !drain_done => {
                drain_done = true;
                if let Err(err) = ended {
                    tracing::error!("the HTTP server ended ({err})");
                }
            }
            () = drain_timer.as_mut(), if stop_done && !drain_done => {
                tracing::warn!(
                    "the HTTP drain overran the {} s bound: leaving with the connections it holds",
                    DRAIN_GRACE.as_secs()
                );
                return rc;
            }
        }
        if stop_done && drain_done {
            return rc;
        }
    }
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
/// model stands up - `loaded`, `parked`, `asleep` - has been seen before.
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
/// stand up joins the `failed` row as the boot error. A read that cannot reach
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
        // rows says the load got the model up.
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
            match row.value {
                ModelValue::Loading => saw_loading = true,
                ModelValue::Loaded | ModelValue::Parked | ModelValue::Asleep => saw_loaded = true,
                ModelValue::Failed | ModelValue::Unloaded => {}
            }
            match eager_outcome(saw_loading, saw_loaded, row.value) {
                EagerRow::Keep => {}
                EagerRow::Served => return,
                EagerRow::Failed => {
                    return report(match &row.error {
                        Some(error) => format!("the eager start-up load failed: {error}"),
                        None => "the eager start-up load failed".to_owned(),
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
    use super::{drain_deadline, eager_outcome, first_card, stop_after_first, Duration, EagerRow, First, DRAIN_GRACE};
    use flowtilla_config::cli::{model_settings, parse_server_cli, ModelSettings};
    use flowtilla_config::schema::ConfigFile;
    use flowtilla_router::api::ModelValue;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use tokio::signal::unix::{signal, SignalKind};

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
        let stop_ends_at = DRAIN_GRACE + Duration::from_secs(2);
        let drain_ends_at = DRAIN_GRACE + Duration::from_secs(3);
        let (drain_tx, _drain_gate) = tokio::sync::watch::channel(false);
        let sigint = signal(SignalKind::interrupt()).map_err(|err| format!("SIGINT: {err}"))?;
        let sigterm = signal(SignalKind::terminate()).map_err(|err| format!("SIGTERM: {err}"))?;
        let drain_ended = Arc::new(AtomicBool::new(false));
        let ended = Arc::clone(&drain_ended);
        let stop = async move {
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
        let code = stop_after_first(stop, sigint, sigterm, drain_tx, First::Terminate, served.as_mut(), 0).await;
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

    /// The stop begins before the drain opens: the Python awaits
    /// `router.stop()` before `httpd.shutdown()` (`serve/server.py:877-890
    /// @ basalt 0db0a4faa`), so the router stop's first poll must find the
    /// drain gate still closed. The shared log - an unbounded channel, the
    /// lock-free shape the workspace ban on shared-memory locks leaves
    /// (`clippy.toml`: "use channels") - records the stop's first poll
    /// together with the gate as the stop sees it at that moment, and a
    /// watcher task records the flip of the gate; stop-first is the stop's
    /// entry standing first with a closed gate in it. The served future
    /// stands `pending` - a connection the client holds - so the stop leaves
    /// through the drain's bound, long after both entries were sent.
    #[tokio::test(start_paused = true)]
    async fn the_router_stop_begins_before_the_drain_opens() -> Result<(), String> {
        let (event_tx, mut event_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let (drain_tx, drain_rx) = tokio::sync::watch::channel(false);
        let flip_tx = event_tx.clone();
        let mut flip_gate = drain_rx.clone();
        tokio::spawn(async move {
            if flip_gate.changed().await.is_ok() {
                let _ = flip_tx.send("drain opened".to_owned());
            }
        });
        let stop_gate = drain_rx;
        let stop = async move {
            let _ = event_tx.send(format!("router stop first poll: drain open={}", *stop_gate.borrow()));
            tokio::time::sleep(Duration::from_secs(1)).await;
            Ok(())
        };
        let sigint = signal(SignalKind::interrupt()).map_err(|err| format!("SIGINT: {err}"))?;
        let sigterm = signal(SignalKind::terminate()).map_err(|err| format!("SIGTERM: {err}"))?;
        let mut served = std::pin::pin!(std::future::pending::<Result<(), std::io::Error>>());
        let code = stop_after_first(stop, sigint, sigterm, drain_tx, First::Terminate, served.as_mut(), 0).await;
        assert_eq!(code, 0, "the stop leaves with the rc decided before it");
        event_rx.close();
        let mut events: Vec<String> = Vec::new();
        while let Ok(event) = event_rx.try_recv() {
            events.push(event);
        }
        assert_eq!(
            events,
            ["router stop first poll: drain open=false", "drain opened"],
            "the drain gate opened before the router stop's first poll: the stop must begin first, as the Python awaits router.stop before httpd.shutdown"
        );
        Ok(())
    }

    /// The order the current-thread runtime of `#[tokio::test]` cannot see:
    /// `main` drives the stop through `block_on` on the MAIN THREAD of a
    /// multi-threaded runtime (the builder in `main`), where `tokio::spawn`
    /// only queues the stop task and this task's own yield is no order - a
    /// worker may first poll the stop only after the drain has opened. This
    /// test rebuilds that shape: `new_multi_thread` with two workers,
    /// `block_on` from the test thread, the stop recording the drain gate at
    /// its first poll, busy-waiting 2 ms on the worker and recording the gate
    /// AGAIN before returning `Pending` on a real 50 ms sleep, and a served
    /// future standing `pending` until the gate opens - so the 10 s
    /// `DRAIN_GRACE` never runs.
    /// Fifty drives: the reversal is a race, and one lucky drive proves
    /// nothing.
    #[test]
    fn the_stop_is_first_polled_before_the_drain_opens_on_a_multi_thread_runtime() -> Result<(), String> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .map_err(|err| format!("the multi-threaded runtime: {err}"))?;
        for drive in 1..=50 {
            let (drain_tx, drain_rx) = tokio::sync::watch::channel(false);
            let gate_at_first_poll = Arc::new(AtomicBool::new(false));
            let gate_after_busy_wait = Arc::new(AtomicBool::new(false));
            let record_first = Arc::clone(&gate_at_first_poll);
            let record_second = Arc::clone(&gate_after_busy_wait);
            let read_first = Arc::clone(&gate_at_first_poll);
            let read_second = Arc::clone(&gate_after_busy_wait);
            let (code, open_at_first_poll, open_after_busy_wait) = runtime
                .block_on(async move {
                    let sigint = signal(SignalKind::interrupt()).map_err(|err| format!("SIGINT: {err}"))?;
                    let sigterm = signal(SignalKind::terminate()).map_err(|err| format!("SIGTERM: {err}"))?;
                    let stop_gate = drain_rx.clone();
                    let stop = async move {
                        record_first.store(*stop_gate.borrow(), Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(2));
                        record_second.store(*stop_gate.borrow(), Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        Ok(())
                    };
                    let mut served_gate = drain_rx;
                    let served = async move {
                        loop {
                            if *served_gate.borrow_and_update() {
                                return Ok(());
                            }
                            if served_gate.changed().await.is_err() {
                                return Ok(());
                            }
                        }
                    };
                    let mut served = std::pin::pin!(served);
                    let code =
                        stop_after_first(stop, sigint, sigterm, drain_tx, First::Terminate, served.as_mut(), 0).await;
                    Ok::<(u8, bool, bool), String>((
                        code,
                        read_first.load(Ordering::SeqCst),
                        read_second.load(Ordering::SeqCst),
                    ))
                })
                .map_err(|err| format!("drive {drive}: {err}"))?;
            assert_eq!(code, 0, "drive {drive}: the stop leaves with the rc decided before it");
            assert!(
                !open_at_first_poll,
                "drive {drive}: the drain gate stood open at the router stop's first poll: on a multi-threaded runtime `tokio::spawn` + `yield_now` does not hand the stop a poll before `send_replace` opens the drain"
            );
            assert!(
                !open_after_busy_wait,
                "drive {drive}: the drain gate stood open when the router stop's FIRST poll returned: the handshake signalled before that first poll had run its body to `Pending`, so the drain opened while the stop was still on its first poll"
            );
        }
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
        let stop_ends_at = Duration::from_secs(1);
        let (drain_tx, _drain_gate) = tokio::sync::watch::channel(false);
        let sigint = signal(SignalKind::interrupt()).map_err(|err| format!("SIGINT: {err}"))?;
        let sigterm = signal(SignalKind::terminate()).map_err(|err| format!("SIGTERM: {err}"))?;
        let stop = async move {
            tokio::time::sleep(stop_ends_at).await;
            Ok(())
        };
        let mut served = std::pin::pin!(std::future::pending::<Result<(), std::io::Error>>());
        let began = tokio::time::Instant::now();
        let code = tokio::time::timeout(
            DRAIN_GRACE * 4,
            stop_after_first(stop, sigint, sigterm, drain_tx, First::Terminate, served.as_mut(), 0),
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
}
