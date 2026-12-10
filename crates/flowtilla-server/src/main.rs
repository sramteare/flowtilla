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

use flowtilla_config::cli::{model_settings, parse_server_cli, Cli, ModelSettings};
use flowtilla_config::profile::BackendKind;
use flowtilla_config::schema::{load_config_file_with_profiles, LoadedConfig};
use flowtilla_engine::backend::LaunchSpec;
use flowtilla_engine::openai_child::backend::{LifeBounds, OpenAiChildBackend};
use flowtilla_hw::hardware::{Hardware, MachineReader, Snapshot};
use flowtilla_hw::nvml::Nvml;
use flowtilla_hw::procfs::ProcFs;
use flowtilla_router::api::{
    KillHook, ModelId, ModelValue, ReplicaBackend, ReplicaId, Reply, RouterError, RouterHandle, Setup, Views,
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
    // The gate of the HTTP drain: the first signal starts the router stop
    // and this gate opens only once that stop has ENDED - the Python's
    // closers run in order, `router.stop()` returns before `httpd.shutdown()`
    // (`serve/server.py:884-890 @ basalt 0db0a4faa`): HTTP keeps serving
    // through the stop.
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
    // The router stop as a FACTORY of futures: `RouterHandle::stop` answers
    // with the final `Core`, of which the stop keeps no use here - only its
    // error speaks, and a stop the router refused is re-filed from a fresh
    // future (`stop_after_first`). The stop's end is the drain's opening and
    // the drain bound's start (`stop_after_first`).
    let stop = stop_factory(handle);
    let force = kill_engine_children;
    stop_after_first(stop, sigint, sigterm, drain_tx, first, served.as_mut(), force).await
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
/// reason to leave the engines up, the stop runs from that moment and its
/// next signal FORCES the engine end (`serve/server.py:888-894
/// @ basalt 0db0a4faa`: the close loop is already entered). The `Ok` of an
/// `Ended` cannot occur in production - see `first_stop_lines`.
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
/// the watch's `true`, which the stop sends once the router stop has ENDED -
/// the Python's closers run in order, `router.stop()` returns before
/// `httpd.shutdown()` runs (`serve/server.py:884-890 @ basalt 0db0a4faa`).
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
/// (`server.py:857-860 @ basalt 0db0a4faa`) - logs the Python's line (883)
/// and starts `handle.stop()` right away; HTTP keeps serving through it. The
/// Python's closers run IN ORDER (`serve/server.py:884-890 @ basalt
/// 0db0a4faa`: `router.stop()` RETURNS and only then does `httpd.shutdown()`
/// run), so the drain gate opens only when the router stop has ENDED, never
/// on its first poll or before. The router stop never
/// waits for the drain, a held stream or a queued request included.
/// A stop the router REFUSED is not a stop: the Python's `router.stop()`
/// blocks until the Stop is done (885), so a stop future that ends in the
/// "not filed" answer - `RouterError::Busy`, the queue-full back-pressure
/// variant (`flowtilla-router/src/actor/channel.rs:64`) - is re-filed from a
/// fresh future of the factory every `STOP_FILING_RETRY` until the router
/// takes it: an unfiled Stop must never end the server with rc 0. That API
/// cannot tell "the Stop was never filed" from "filed, then the actor died",
/// for both end `RouterHandle::stop` in `RouterError::Closed` (the filing
/// over the closed report channel at `actor/handles.rs:523` and `553-555`,
/// the death after filing at `528-529`) - so a stop that ends `Closed`, the
/// one whose filing cannot be proven, ends here with rc 1, never 0. Any
/// other stop error is logged as now and leaves the decided rc.
/// The signal arms speak the Python's handler table EXACTLY:
///
/// *   the SIGINT arm is `default_int_handler` (865): EVERY INT raises
///     `KeyboardInterrupt`, and this function IS the except block the raise
///     lands in (880), so every INT here FORCES - the first one included,
///     whenever it arrives: the `First::Ended` shape has the stop already
///     running, so even its first Ctrl+C forces (the Python's close loop
///     catches it at 891). A force never leaves: it calls `force` (below) and
///     the loop carries on with the remaining closers (892-894), and more
///     forces only repeat the engine end;
/// *   the SIGTERM arm is `on_sigterm` (858-860): the first TERM sets SIGTERM
///     to `SIG_IGN` and raises `KeyboardInterrupt` - so a second TERM is
///     IGNORED, always, while a TERM with the handler still armed (after a
///     first INT, or after the failed-load stop that took Ctrl+C's path
///     itself) disarms it here and FORCES like the INT.
///
/// `force` is the Python's `s.engine.proc.kill()`
/// (`serve/server.py:891-894 @ basalt 0db0a4faa`) - in production
/// [`kill_engine_children`], injectable so tests count forces without
/// signalling anything - and it answers whether it ended anything, the
/// Python's `lifeline.reap()` answer: the SAME pass runs once more after
/// the stop and the drain on EVERY stop, forced or not (897-899, "whatever
/// one an engine object no longer holds ends here"), and logs the Python's
/// line only when it finds one. The exit points are the Python's closers in order: the
/// router stop's end opens the drain, the drain holds for `DRAIN_GRACE` at
/// most - the figure of the Python's exit timer (905-909) - and BOTH exits
/// run the reap pass before returning. The `stop` is a FACTORY of the router
/// stop futures (`RouterHandle::stop`): its first future is spawned at entry,
/// a refused one is replaced by the next after the retry beat, and the
/// future that ends opens the drain and re-arms the drain bound (see
/// `Sleep::reset` below). The rc is decided BEFORE the stop - 0 for a signal,
/// 1 for a failed eager first load, off `first` alone (`serve/server.py
/// 868-901 @ basalt 0db0a4faa`: `rc` is set first and every stop path returns
/// it, the forced Ctrl+C included - a force does not change it); every exit
/// path of this stop returns it, alone excepted the `Closed` end, whose
/// unprovable filing returns 1.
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
    // The rc decided BEFORE the stop (`serve/server.py:868-901 @ basalt
    // 0db0a4faa`): 1 only for the failed eager load, 0 for a signal - and
    // never changed by a force.
    let mut rc = if matches!(first, First::BootFailed(_)) {
        BOOT_ERROR_RC
    } else {
        0
    };
    let mut drain_done = matches!(first, First::Ended(_));
    let mut term_ignored_logged = false;
    let mut term_disarmed = first_stop_lines(first);
    // The stop runs first and the drain opens when it ENDS, the Python's
    // in-order closers (`serve/server.py:884-890 @ basalt 0db0a4faa`:
    // `router.stop()` returns and only then does `httpd.shutdown()` run):
    // HTTP keeps serving through the stop, so nothing below opens the gate
    // before the stop's own end. A stop the router refused with `Busy` -
    // the control queue full, the Stop unfiled (`actor/channel.rs:64`) - is
    // re-filed from a fresh future of the factory after `STOP_FILING_RETRY`,
    // bounded only by the signals: a signal from the arm above forces the
    // engines but the loop CARRIES ON, so this wait is never cut short.
    let mut stop_task = tokio::spawn(stop());
    let mut stop_pending = true;
    let mut stop_refile_armed = false;
    let stop_refile = tokio::time::sleep(STOP_FILING_RETRY);
    tokio::pin!(stop_refile);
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
                // `serve/server.py:865 + 888-894 @ basalt 0db0a4faa`:
                // `default_int_handler` - every INT raises KeyboardInterrupt,
                // and inside the close loop (this function) the raise kills
                // the engine processes and the loop CARRIES ON with the rest
                // of the closers. The forced end therefore does NOT rely on
                // the engine spawn's `setpriv --pdeathsig TERM --` prefix
                // (`flowtilla-engine/src/process/spawn.rs` header): pdeathsig
                // fires when the SPAWNING THREAD exits, so it is a backstop
                // alone - here the direct children are SIGKILLed NOW through
                // `force`, and the stop waits for its stop and its drain as
                // if no signal had come. More INTs only repeat the kill.
                tracing::warn!("SIGINT during the stop: the engine children are SIGKILLed and the stop carries on");
                force();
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
                    // `serve/server.py:858-860 @ basalt 0db0a4faa`:
                    // `on_sigterm` sets SIGTERM to SIG_IGN - this flag is
                    // that `SIG_IGN` - and raises KeyboardInterrupt, which
                    // inside the close loop forces the engine end and carries
                    // on like the INT arm.
                    term_disarmed = true;
                    tracing::warn!("SIGTERM during the stop: the engine children are SIGKILLed and the stop carries on");
                    force();
                }
            }
            outcome = &mut stop_task, if stop_pending => {
                stop_pending = false;
                match outcome {
                    Ok(Ok(())) => stop_done = true,
                    Ok(Err(err @ RouterError::Busy)) => {
                        // The Stop was refused, not run: the Python's
                        // `router.stop()` blocks until the Stop is done
                        // (`serve/server.py:885 @ basalt 0db0a4faa`), so the
                        // server must not leave with the Stop unfiled -
                        // re-file it from a fresh future after the beat.
                        tracing::warn!(
                            "the router refused the Stop ({err}): re-filing it in {} ms",
                            STOP_FILING_RETRY.as_millis()
                        );
                        stop_refile_armed = true;
                        stop_refile
                            .as_mut()
                            .reset(tokio::time::Instant::now() + STOP_FILING_RETRY);
                    }
                    Ok(Err(err)) => {
                        tracing::warn!("the router did not stop cleanly ({err})");
                        if matches!(err, RouterError::Closed) {
                            // `Closed` is the API's only other end before a
                            // filed stop answers, and it covers both "the
                            // Stop was never filed" (the filing over the
                            // closed report channel, `actor/handles.rs:523`)
                            // and "filed, then the actor died"
                            // (`actor/handles.rs:528-529`): the API cannot
                            // tell the two apart, so a stop that may have
                            // never been filed ends with 1, never the
                            // signal's 0.
                            rc = 1;
                        }
                        stop_done = true;
                    }
                    Err(err) => {
                        tracing::warn!("the router stop task ended ({err})");
                        stop_done = true;
                    }
                }
                if stop_done {
                    // The stop ENDED: now the Python's next closer may run -
                    // the drain opens (`serve/server.py:884-890
                    // @ basalt 0db0a4faa`).
                    drain_tx.send_replace(true);
                    // The drain's bound starts here: the `Sleep`'s deadline
                    // was fixed when it was created, so it is re-armed to
                    // run the full `DRAIN_GRACE` from the moment the router
                    // stop ends.
                    drain_timer
                        .as_mut()
                        .reset(drain_deadline(tokio::time::Instant::now()));
                }
            }
            () = stop_refile.as_mut(), if stop_refile_armed => {
                stop_refile_armed = false;
                stop_task = tokio::spawn(stop());
                stop_pending = true;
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
                // The bound is the Python's exit timer (`serve/server.py:905-909
                // @ basalt 0db0a4faa`): the drain ENDS here, so a force that
                // came during the drain carried on with this bound to its
                // full length - and the exit below still runs the reap pass.
                drain_done = true;
            }
        }
        if stop_done && drain_done {
            // The Python's last closer, the one AFTER the closer loop
            // (`serve/server.py:897-899 @ basalt 0db0a4faa`): `lifeline.reap()`
            // runs on EVERY stop, forced or not - "whatever one an engine
            // object no longer holds ends here" - the same direct-children
            // pass, its answer logging the Python's line only when it found
            // one. Without a force the stop closed the engines through the
            // router's own ladder, so the pass finds nothing and nothing is
            // signalled. Then the rc decided BEFORE the stop comes back - a
            // force never changed it.
            final_reap(&force);
            return rc;
        }
    }
}

/// The Python's last closer, the one AFTER the closer loop
/// (`serve/server.py:897-899 @ basalt 0db0a4faa`): `lifeline.reap()` runs
/// after EVERY stop - forced or not - "no engine outlives a server that
/// says it stopped" - and its answer logs the Python's line only when it
/// ended one. Without a force the router's own stop ladder closed the
/// engines, so the pass finds nothing and nothing is signalled. A forced
/// stop has already made its first kill pass when the force arrived: the
/// hook runs twice for it, once for a stop that was never forced.
fn final_reap(force: &impl Fn() -> bool) {
    if force() {
        tracing::warn!("an engine was still running and was ended (`serve/server.py:897-899 @ basalt 0db0a4faa`)");
    }
}

/// The first stop's log lines and the TERM handler state it leaves, as
/// `stop_after_first` speaks them: every first SIGNAL logs the Python's
/// "stopping (Ctrl+C again to force)" (`serve/server.py:882-883
/// @ basalt 0db0a4faa`), the TERM taking Ctrl+C's path disarming its own
/// further receipt right away (857-860: `on_sigterm` starts with
/// `signal(SIGTERM, SIG_IGN)`) - the returned flag IS that `SIG_IGN`, and
/// every later TERM is ignored. An INT does not disarm the TERM handler
/// (865: only SIGINT is touched), nor does the failed-load stop that raised
/// its own `KeyboardInterrupt`. A failed eager load and a silent `served`
/// begin no signal's log: `run` logged the failure with its rc, and the
/// served's stop has been running since the wait ended - the next signal
/// FORCES in both (the close loop is already entered). Returns
/// `term_disarmed`.
fn first_stop_lines(first: First) -> bool {
    match first {
        First::Interrupt => {
            tracing::info!("stopping (Ctrl+C again to force)");
            false
        }
        First::Terminate => {
            tracing::info!("stopping (Ctrl+C again to force)");
            true
        }
        First::Ended(Err(err)) => {
            tracing::error!("the HTTP server ended ({err})");
            false
        }
        // X3: production `run` can never hand the `Ok` below. `served` ends
        // `Ok` only when the drain gate opens (`drain_gate`'s graceful
        // shutdown), and the gate opens only once the router stop has ENDED -
        // which happens only INSIDE `stop_after_first`, never before the
        // first wait this value comes from; a `served` that ends before the
        // stop ends is the listener dying, and that is the `Err` arm. The
        // variant stays for the future's own type, and the arm is pinned as
        // reachable by `after_the_served_ended_one_ctrl_c_forces`, the test
        // that hands it. The failed eager load speaks nothing and is not
        // disarmed either: `run` logged the failure and `if not rc` (882)
        // keeps the stopping line, while 865 left the TERM handler armed.
        First::BootFailed(_) | First::Ended(Ok(())) => false,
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
/// holds (`serve/server.py:891-894 @ basalt 0db0a4faa`:
/// `s.engine.proc.kill()` sends SIGKILL) and its `lifeline.reap()` ending
/// whatever the
/// loop no longer holds (898-899), in one pass over THIS process's direct
/// children from `/proc` ([`startup::direct_child_pids`]): every engine this
/// server runs is its own direct child, so that list is exactly what a force
/// may end. Each pid goes through [`startup::KillTree::kill`] - the pidfd pin
/// and the descendant/pid-1 guards - and the answer says whether the pass
/// found one, the Python's `lifeline.reap()` answer that logs "an engine was
/// still running and was ended". This does NOT rely on the engine spawn's
/// `setpriv --pdeathsig` prefix: pdeathsig fires when the SPAWNING THREAD
/// exits, so it is a backstop alone, never the forced stop's mechanism.
fn kill_engine_children() -> bool {
    let children = startup::direct_child_pids();
    for pid in &children {
        startup::KillTree.kill(*pid);
    }
    !children.is_empty()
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
    use super::{
        drain_deadline, eager_outcome, first_card, kill_engine_children, stop_after_first, Duration, EagerRow, First,
        Future, BOOT_ERROR_RC, DRAIN_GRACE,
    };
    use flowtilla_config::cli::{model_settings, parse_server_cli, ModelSettings};
    use flowtilla_config::schema::ConfigFile;
    use flowtilla_router::api::{ModelValue, RouterError};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::signal::unix::{signal, Signal, SignalKind};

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

    /// Raise `sig`, then hand the runtime the beats that deliver it.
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
        Ok(rig.beat_until(landed, budget).await)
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

    /// L2: SIGINT is `default_int_handler` (`serve/server.py:865
    /// @ basalt 0db0a4faa`): EVERY INT raises `KeyboardInterrupt`, so the
    /// second INT forces and a third only repeats the engine end
    /// (`serve/server.py:888-894`), then the stop reaps once on the way out.
    #[tokio::test(start_paused = true)]
    async fn a_second_ctrl_c_forces_and_more_ctrl_cs_only_repeat_the_end() -> Result<(), String> {
        let (drain_tx, drain_rx) = tokio::sync::watch::channel(false);
        let sigint = signal(SignalKind::interrupt()).map_err(|err| format!("SIGINT: {err}"))?;
        let sigterm = signal(SignalKind::terminate()).map_err(|err| format!("SIGTERM: {err}"))?;
        let mut rig = stop_rig(sigint, sigterm, drain_tx, First::Interrupt, served_until_open(drain_rx));
        let first_forced = raise_and_wait_until(
            &rig,
            rustix::process::Signal::INT,
            "SIGINT",
            |count| count >= 1,
            Duration::from_secs(2),
        )
        .await?;
        assert!(first_forced, "the first Ctrl+C of the close loop forces");
        let repeated = raise_and_wait_until(
            &rig,
            rustix::process::Signal::INT,
            "SIGINT",
            |count| count >= 2,
            Duration::from_secs(2),
        )
        .await?;
        assert!(
            repeated,
            "the second Ctrl+C forces too - `default_int_handler` never disarms (`serve/server.py:865 @ basalt 0db0a4faa`)"
        );
        let code = rig.release_and_join().await?;
        assert_eq!(code, 0, "the forced stop keeps the rc decided before it");
        assert_eq!(
            rig.force_count.load(Ordering::SeqCst),
            3,
            "the two Ctrl+C force, the stop reaps once (`serve/server.py:898-899 @ basalt 0db0a4faa`)"
        );
        Ok(())
    }

    /// One Ctrl+C into a stop that never ends on its own, then the release:
    /// the rig answers (forced, the stop STILL RUNNING and the drain gate
    /// STILL SHUT at the force, the rc, the force count) - the shared body
    /// of the two slow-stop tests, which differ only in the `first` and the
    /// rc they expect.
    async fn one_force_in_a_slow_stop(first: First) -> Result<(bool, bool, u8, usize), String> {
        let (drain_tx, drain_rx) = tokio::sync::watch::channel(false);
        let gate = drain_rx.clone();
        let sigint = signal(SignalKind::interrupt()).map_err(|err| format!("SIGINT: {err}"))?;
        let sigterm = signal(SignalKind::terminate()).map_err(|err| format!("SIGTERM: {err}"))?;
        let mut rig = stop_rig(sigint, sigterm, drain_tx, first, served_until_open(drain_rx));
        let forced = raise_and_wait_until(
            &rig,
            rustix::process::Signal::INT,
            "SIGINT",
            |count| count >= 1,
            Duration::from_secs(2),
        )
        .await?;
        let carried_on = !rig.stop_ended.load(Ordering::SeqCst) && !*gate.borrow();
        let code = rig.release_and_join().await?;
        Ok((forced, carried_on, code, rig.force_count.load(Ordering::SeqCst)))
    }

    /// FORCE: a force does NOT leave at once (`serve/server.py:888-894
    /// @ basalt 0db0a4faa`: the `KeyboardInterrupt` kills the engines and the
    /// loop CARRIES ON with the remaining closers). After the force the
    /// router stop still stands (the release lever has not been touched,
    /// `stop_ended` still false, the drain gate still shut), and only the
    /// test's release ends it - the stop then awaits the drain to its own
    /// end and leaves with the rc 0 decided BEFORE the stop.
    #[tokio::test(start_paused = true)]
    async fn a_force_during_a_slow_stop_still_awaits_the_stop_and_the_drain() -> Result<(), String> {
        let (forced, carried_on, code, ends) = one_force_in_a_slow_stop(First::Terminate).await?;
        assert!(forced, "the Ctrl+C must force");
        assert!(
            carried_on,
            "the force left the stop at once: the router stop must still run and the drain gate \
             stay shut (`serve/server.py:888-894 @ basalt 0db0a4faa` kills the engines and \
             CARRIES ON - HTTP keeps serving through the carried-on stop)"
        );
        assert_eq!(code, 0, "the force must not change the rc decided before the stop");
        assert_eq!(
            ends, 2,
            "one force during the stop, one reap pass after it (`serve/server.py:898-899 @ basalt 0db0a4faa`)"
        );
        Ok(())
    }

    /// The same carry-on with the rc of a FAILED eager start-up load: 1 was
    /// decided before the stop (`serve/server.py:878 @ basalt 0db0a4faa`)
    /// and the force must carry it out, not 0 - `serve/server.py:868-901`:
    /// every exit path of the close loop returns the decided rc.
    #[tokio::test(start_paused = true)]
    async fn a_force_during_a_slow_stop_of_a_failed_load_carries_the_rc_1() -> Result<(), String> {
        let failed = First::BootFailed("the start-up load failed".to_owned());
        let (forced, _carried_on, code, ends) = one_force_in_a_slow_stop(failed).await?;
        assert!(forced, "the Ctrl+C must force during the failed-load stop too");
        assert_eq!(
            code, BOOT_ERROR_RC,
            "the force must not change the rc 1 decided before the stop"
        );
        assert_eq!(
            ends, 2,
            "one force during the stop, one reap pass after it (`serve/server.py:898-899 @ basalt 0db0a4faa`)"
        );
        Ok(())
    }

    /// FORCE during the drain: the `KeyboardInterrupt` kills the engines at
    /// once, but the drain's bound still runs its full course
    /// (`serve/server.py:888-894`: the closers carry on - the kill is of the
    /// engines, not of the shutdown): the held connection gives the drain
    /// the whole `DRAIN_GRACE` from the stop's end even across the force,
    /// the reap pass ends whatever the stop left behind, and the decided rc
    /// comes back.
    #[tokio::test(start_paused = true)]
    async fn a_force_during_the_drain_carries_on_with_the_drains_bound() -> Result<(), String> {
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
        let forced = raise_and_wait_until(
            &rig,
            rustix::process::Signal::INT,
            "SIGINT",
            |count| count >= 1,
            Duration::from_secs(2),
        )
        .await?;
        assert!(forced, "the Ctrl+C must force during the stop");
        // The stop ENDS - the drain opens and its bound arms - and the
        // second Ctrl+C lands while the held connection runs the bound out.
        rig.release.send_replace(true);
        let stop_seen = rig
            .beat_until(|_| rig.stop_ended.load(Ordering::SeqCst), Duration::from_secs(2))
            .await;
        assert!(stop_seen, "the released router stop must end");
        // The beat that OBSERVED the stop's end sees it at most one beat
        // (1 ms of virtual time) after it ended: the bound's start.
        let began = tokio::time::Instant::now();
        let forced_in_drain = raise_and_wait_until(
            &rig,
            rustix::process::Signal::INT,
            "SIGINT",
            |count| count >= 2,
            Duration::from_secs(2),
        )
        .await?;
        assert!(forced_in_drain, "the Ctrl+C during the drain must force too");
        let code = (&mut rig.join)
            .await
            .map_err(|err| format!("the stop task ended: {err}"))?;
        let elapsed = tokio::time::Instant::now() - began;
        assert_eq!(code, 0, "the force must not change the rc decided before the stop");
        assert!(
            elapsed >= DRAIN_GRACE.saturating_sub(Duration::from_millis(20)),
            "the force cut the drain's bound short: the held connection left it after {elapsed:?} \
             (the bound: {} s from the stop's end, the beat sees the end at most 1 ms late)",
            DRAIN_GRACE.as_secs()
        );
        assert!(
            elapsed <= DRAIN_GRACE + Duration::from_millis(20),
            "the held drain did not end at its bound: {elapsed:?}"
        );
        assert_eq!(
            rig.force_count.load(Ordering::SeqCst),
            3,
            "one force at the stop, one at the drain, one reap pass after the bound (`serve/server.py:898-899 @ basalt 0db0a4faa`)"
        );
        Ok(())
    }
    /// The PRODUCTION force pass, run for real on the one child this test
    /// spawned: it SIGKILLs this process's direct children
    /// (`serve/server.py:891-894 @ basalt 0db0a4faa`: `proc.kill()`, the
    /// engines run in a process group of their own, as the pass's own
    /// `process_group(0)` child here does), each through `KillTree`'s pidfd
    /// path with its guards. Nothing else is ever signalled: the pids come
    /// from `/proc/<own pid>/task/*/children`, and `nextest` runs every test
    /// in a process of its own, so this process has no child but this test's
    /// own sleeper.
    #[test]
    fn the_production_force_pass_sigkills_the_child_this_test_spawned() -> Result<(), String> {
        use std::os::unix::process::{CommandExt, ExitStatusExt};
        let mut sleeper = std::process::Command::new("sleep")
            .arg("30")
            .process_group(0)
            .spawn()
            .map_err(|err| format!("`sleep 30` spawns: {err}"))?;
        let pid = sleeper.id();
        let listed = flowtilla_server::startup::direct_child_pids();
        assert!(
            listed.contains(&pid),
            "`/proc/{}/task/*/children` must list this test's own child {pid}, it read {listed:?}",
            std::process::id()
        );
        let ended = kill_engine_children();
        assert!(ended, "the pass must report the engine it found");
        let status = sleeper
            .wait()
            .map_err(|err| format!("the sleeper this test spawned is waited for: {err}"))?;
        assert_eq!(
            status.signal(),
            Some(9),
            "the production pass must SIGKILL the direct child"
        );
        Ok(())
    }
}
