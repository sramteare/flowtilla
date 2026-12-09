//! The server settings at start-up as one pure function over the parsed
//! command line and the merged model settings: the port of
//! `serve/server.py:637-668 @ basalt 0db0a4faa`.
//!
//! Every refusal is an `Err` carrying the Python's own sentence without its
//! `[server] error: ` prefix (the Python prints that prefix through
//! `SystemExit`; the caller of this function prints the text). `models`,
//! `card_count` and `slot_rows` keep their defaults: a later run fills them.
//!
//! The file also holds the logging start-up (plan §12 item 3, docs/design.md
//! line 9): `tracing` with `OpenTelemetry` (OTLP export) through
//! [`init_telemetry`]. Basalt's `[server]` console lines are not kept
//! (docs/design.md line 87: no tool parses them) - nothing here prints, every
//! line is a `tracing` event.
//!
//! And it holds the router's production machine hooks (plan §12 item 5):
//! [`KillTree`] ends the processes `Effect::Kill` names, [`LedgerFile`]
//! writes `ram-needs.json`, [`ledger_path`] says where that ledger lives and
//! [`read_ledger`] reads it into a [`Setup`], and [`production_hooks`]
//! assembles the pair the server spawns the actor with.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use flowtilla_config::cli::{Cli, ModelSettings};
use flowtilla_router::api::{serialize_ledger, Hooks, KillHook, PersistHook, RamNeeds, Setup};
use rustix::process::Signal;
#[cfg(not(feature = "otel"))]
use tracing_subscriber::layer::Identity;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::EnvFilter;

#[cfg(feature = "otel")]
use opentelemetry::trace::TracerProvider as _;
#[cfg(feature = "otel")]
use opentelemetry_sdk::trace::SdkTracerProvider;

use crate::routes::ServerConfig;
use crate::security;

/// The [`ServerConfig`] the server starts with (the order of
/// `serve/server.py:637-668 @ basalt 0db0a4faa`): the empty-key word check,
/// the payload cap, the key (option or file), the CORS origins, the session
/// headers, the allowed hosts and the host names.
///
/// # Errors
///
/// One of the Python's start-up refusals, as its text names it.
pub fn server_config(cli: &Cli, settings: &ModelSettings) -> Result<ServerConfig, String> {
    // `serve/server.py:637-668 @ basalt 0db0a4faa`, in the Python's order.
    reject_empty_api_key_word(&cli.words)?;
    let max_payload = max_payload_bytes(settings)?;
    let raw_key = key_from_cli(cli)?;
    let api_key = security::api_key_of(&raw_key).map_err(|e| format!("{e}: give a key, or leave --api-key out"))?;
    let cors_origins = cors_origins_of(settings)?;
    let session_headers = session_headers_of(settings);
    let allowed_hosts = allowed_hosts_of(settings)?;
    let host_names = host_names_of(settings, &allowed_hosts);
    Ok(ServerConfig {
        api_key,
        cors_origins,
        session_headers,
        allowed_hosts,
        host_names,
        max_payload,
        co_resident: cli.args.co_resident,
        ..ServerConfig::default()
    })
}

/// An `--api-key` among the words must carry a key (`serve/server.py:637-668
/// @ basalt 0db0a4faa`): the word `--api-key` followed by a blank word, or
/// the word `--api-key=` after trimming, is the Python's refusal. Leaving the
/// flag out is the "no key" path and passes.
fn reject_empty_api_key_word(words: &[String]) -> Result<(), String> {
    for (i, word) in words.iter().enumerate() {
        let w = word.trim();
        let next = words.get(i + 1).map_or("", String::as_str);
        if w == "--api-key=" || (w == "--api-key" && next.trim().is_empty()) {
            return Err("--api-key is empty (give a key, or leave it out)".to_owned());
        }
    }
    Ok(())
}

/// The request body cap in bytes (`serve/server.py:643-645
/// @ basalt 0db0a4faa`): `--max-payload-mib` (`serve/config.py:809`'s default
/// 256) parsed as a whole number of MiB, at least 1, shifted by 20.
fn max_payload_bytes(settings: &ModelSettings) -> Result<usize, String> {
    let word = settings.get("--max-payload-mib").unwrap_or("256");
    let given = word.trim();
    let n: i64 = given
        .parse()
        .map_err(|_| format!("--max-payload-mib: '{given}' is not a whole number"))?;
    if n < 1 {
        return Err(format!("--max-payload-mib {n} must be at least 1"));
    }
    let mib = usize::try_from(n).map_err(|_| format!("--max-payload-mib {n} must be at least 1"))?;
    Ok(mib << 20)
}

/// The key as given (`serve/server.py:637-668 @ basalt 0db0a4faa`): a key
/// file and an `--api-key` together is the Python's refusal; a key file gives
/// its raw first line ([`security::api_key_from_file`]), which the caller
/// trims; otherwise the `--api-key` value itself.
fn key_from_cli(cli: &Cli) -> Result<String, String> {
    if !cli.args.api_key_file.is_empty() {
        if !cli.args.api_key.is_empty() {
            return Err("give --api-key or --api-key-file, not both".to_owned());
        }
        return security::api_key_from_file(Path::new(&cli.args.api_key_file));
    }
    Ok(cli.args.api_key.clone())
}

/// The trusted web origins (`serve/server.py:646-652 @ basalt 0db0a4faa`):
/// the `--cors-origin` values through [`security::origins_of`], wildcards
/// allowed.
fn cors_origins_of(settings: &ModelSettings) -> Result<Vec<String>, String> {
    let items: Vec<String> = settings.cors_origin().into_iter().map(str::to_owned).collect();
    security::origins_of(&items, "--cors-origin", true)
}

/// The session headers (`serve/server.py:639 @ basalt 0db0a4faa`):
/// `--session-headers` split on commas, each name trimmed and lowercased,
/// the empty ones dropped.
fn session_headers_of(settings: &ModelSettings) -> Vec<String> {
    settings
        .get("--session-headers")
        .unwrap_or("")
        .split(',')
        .map(|h| h.trim().to_lowercase())
        .filter(|h| !h.is_empty())
        .collect()
}

/// The `--allowed-host` names (`security.py:109-127 @ basalt 0db0a4faa`,
/// fed from `serve/server.py:637-668`): through
/// [`security::allowed_hosts_of`].
fn allowed_hosts_of(settings: &ModelSettings) -> Result<Vec<String>, String> {
    let items: Vec<String> = settings
        .values("--allowed-host")
        .into_iter()
        .map(str::to_owned)
        .collect();
    security::allowed_hosts_of(&items)
}

/// Every non-IP name this server answers to (`serve/server.py:653-656
/// @ basalt 0db0a4faa` calls `security.py:130-146` from
/// `serve/handler.py:1685`): [`security::host_names_for`] over the bind
/// address and the allowed hosts - `trusted_origins` is always empty in the
/// Python's production path, so the list stays empty here.
fn host_names_of(settings: &ModelSettings, allowed_hosts: &[String]) -> BTreeSet<String> {
    security::host_names_for(
        settings.host(),
        allowed_hosts,
        &[],
        security::pc_name().as_deref(),
        &security::lan_addresses(),
    )
}

/// The OTLP collector's base URL: `OTEL_EXPORTER_OTLP_ENDPOINT` read through
/// the given lookup and trimmed, `None` when absent or blank (plan §12 item 3,
/// docs/design.md line 9: `tracing` with `OpenTelemetry`, OTLP export). Pure
/// over the lookup, so a test passes its own and no environment is touched.
/// [`traces_endpoint`] turns this base into the URL the exporter gets.
#[must_use]
pub fn otlp_endpoint(var: impl Fn(&str) -> Option<String>) -> Option<String> {
    var("OTEL_EXPORTER_OTLP_ENDPOINT")
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

/// The URL the span exporter is pointed at (the OTLP/HTTP signal-path rule,
/// which opentelemetry-otlp 0.33 applies only to endpoints read from the
/// environment, never to a programmatically set one): a set
/// `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` (trimmed, non-blank - the per-signal
/// variable of the OTLP specification) stands as-is; else the
/// [`otlp_endpoint`] base without its trailing `/` plus the traces path
/// `/v1/traces`; else `None`. Pointing the exporter at the bare base instead
/// posts spans to `http://host:4318` where a collector answers 404.
#[must_use]
pub fn traces_endpoint(var: impl Fn(&str) -> Option<String>) -> Option<String> {
    var("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .or_else(|| otlp_endpoint(&var).map(|base| format!("{}/v1/traces", base.trim_end_matches('/'))))
}

/// The telemetry half of the installed global subscriber. With the `otel`
/// feature and a [`traces_endpoint`] it owns the `SdkTracerProvider` whose
/// batch exporter feeds the collector; without either it owns nothing and
/// [`Telemetry::exporting`] says so. Dropping it flushes and shuts that
/// provider down, so spans recorded before the process exits still reach the
/// collector (`shutdown` drains the batch buffer and joins the batch
/// processor's worker thread; it needs no async runtime). Basalt's `[server]`
/// console lines are not kept (docs/design.md line 87) - log lines are
/// `tracing` events only.
pub struct Telemetry {
    #[cfg(feature = "otel")]
    provider: Option<SdkTracerProvider>,
}

impl Telemetry {
    /// Whether an OTLP exporter is live: only with the `otel` feature and a
    /// provider built from an endpoint; false whenever nothing is exported.
    #[must_use]
    pub fn exporting(&self) -> bool {
        #[cfg(feature = "otel")]
        {
            self.provider.is_some()
        }
        #[cfg(not(feature = "otel"))]
        {
            false
        }
    }
}

#[cfg(feature = "otel")]
impl Drop for Telemetry {
    fn drop(&mut self) {
        if let Some(provider) = self.provider.take() {
            if let Err(err) = provider.shutdown() {
                tracing::debug!("otel tracer provider shutdown failed: {err}");
            }
        }
    }
}

/// Installs the global `tracing` subscriber exactly once (plan §12 item 3,
/// docs/design.md line 9): a `fmt` layer to stderr filtered by an `EnvFilter`
/// from `RUST_LOG` read through `var` (default `info`), plus - `otel` feature
/// compiled in AND [`traces_endpoint`] answering `Some` - an OTLP http/proto
/// span exporter on the stable `BatchSpanProcessor` (its own worker thread),
/// bridged by `tracing_opentelemetry::layer()`. Without an endpoint no
/// exporter, no provider and no network client is built at all. The service
/// name resource of the provider is `flowtilla`. Basalt's `[server]` console
/// lines are not kept (docs/design.md line 87): every line goes through
/// `tracing`.
///
/// Call it BEFORE a tokio runtime is built (`main.rs` will do so in a later
/// run): with an endpoint the exporter's blocking reqwest client is created
/// here, and reqwest's blocking client panics when built inside a runtime.
///
/// # Errors
///
/// - `RUST_LOG` does not parse as an `EnvFilter`;
/// - the exporter half fails to build (`otlp_provider`'s text);
/// - a subscriber is already installed: `"telemetry is already set up"`.
pub fn init_telemetry(var: impl Fn(&str) -> Option<String>) -> Result<Telemetry, String> {
    let filter = EnvFilter::try_new(var("RUST_LOG").unwrap_or_else(|| "info".to_owned()))
        .map_err(|err| format!("RUST_LOG: {err}"))?;

    #[cfg(feature = "otel")]
    let provider = traces_endpoint(&var).map(|url| otlp_provider(&url)).transpose()?;
    #[cfg(feature = "otel")]
    let otel_layer = provider
        .as_ref()
        .map(|provider| tracing_opentelemetry::layer().with_tracer(provider.tracer("flowtilla")));
    #[cfg(not(feature = "otel"))]
    let otel_layer: Option<Identity> = None;

    let subscriber = tracing_subscriber::registry()
        .with(filter)
        .with(tracing_subscriber::fmt::layer().with_writer(std::io::stderr))
        .with(otel_layer);
    subscriber
        .try_init()
        .map_err(|_| "telemetry is already set up".to_owned())?;

    tracing::debug!("telemetry subscriber installed");
    Ok(Telemetry {
        #[cfg(feature = "otel")]
        provider,
    })
}

/// The exporting half on its own (only compiled with `otel`): the OTLP
/// http/proto span exporter aimed at the full traces URL `traces_url` (what
/// [`traces_endpoint`] answers - the exporter uses a programmatic endpoint
/// as-is and appends no signal path), batched on the stable
/// `BatchSpanProcessor` (its own worker thread, no runtime argument) under a
/// provider whose `service.name` is `flowtilla`. Nothing touches the network:
/// the exporter connects only when a batch is sent, so building against an
/// absent collector succeeds. It does build the blocking reqwest client, so
/// like `init_telemetry` it must not run inside a tokio runtime.
#[cfg(feature = "otel")]
fn otlp_provider(traces_url: &str) -> Result<SdkTracerProvider, String> {
    use opentelemetry_otlp::WithExportConfig as _;
    use opentelemetry_sdk::trace::BatchSpanProcessor;

    let exporter = opentelemetry_otlp::SpanExporter::builder()
        .with_http()
        .with_endpoint(traces_url)
        .build()
        .map_err(|err| format!("OTLP span exporter for {traces_url}: {err}"))?;
    let batch = BatchSpanProcessor::builder(exporter).build();
    let resource = opentelemetry_sdk::Resource::builder()
        .with_service_name("flowtilla".to_owned())
        .build();
    Ok(SdkTracerProvider::builder()
        .with_span_processor(batch)
        .with_resource(resource)
        .build())
}

/// The process ends the router asks for (`Effect::Kill`, design.md §4.1:
/// "only the actor kills"): SIGKILL to the process group `pid` leads
/// (`flowtilla_engine::process::signal::to_group`) and SIGKILL to `pid`
/// itself (`flowtilla_engine::process::signal::to_process`). The core emits
/// one `Effect::Kill` per pid of the engine's process tree
/// (`flowtilla-router/src/placements.rs` lines 5-14), so a member that left
/// the group (`setsid`, as a `vLLM` or `SGLang` worker may) is still reached
/// through its own pid while the group signal takes the members still in it.
///
/// The hook runs in the actor's loop (`KillHook`): `kill(2)` never waits, and
/// a process or group that is already gone reads `Ok` inside the two engine
/// wrappers (their review B5: ESRCH is an answer, not a failure), so this
/// never blocks and never panics - a refusal for another reason (a permission
/// problem) is a `tracing::warn!` naming the pid and the error.
pub struct KillTree;

impl KillHook for KillTree {
    fn kill(&self, pid: u32) {
        if let Err(err) = flowtilla_engine::process::signal::to_group(pid, Signal::KILL) {
            tracing::warn!("SIGKILL to the process group of {pid} failed ({err})");
        }
        if let Err(err) = flowtilla_engine::process::signal::to_process(pid, Signal::KILL) {
            tracing::warn!("SIGKILL to the process {pid} failed ({err})");
        }
    }
}

/// Where flowtilla keeps its OWN `ram-needs.json` ledger, read through the
/// given lookup: `XDG_CACHE_HOME` when it is set, non-blank and absolute
/// (the XDG base directory spec ignores a relative value) joined with
/// `flowtilla/ram-needs.json`; else `HOME` when non-blank joined with
/// `.cache/flowtilla/ram-needs.json`; else `None` - the server then runs
/// with no ledger file at all.
///
/// The path is flowtilla's own, an intentional divergence from the Python's
/// `cache_root()/ram-needs.json` (`serve/server.py:687`,
/// `serve/engine/modelfile.py:26` @ basalt 0db0a4faa): during parallel
/// operation both servers run at once, and a last-writer-wins rename onto a
/// shared path would drop the other server's records. The record format is
/// the same, so a one-time copy of the Python's file seeds this one at
/// cutover.
#[must_use]
pub fn ledger_path(var: impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    let value = |name: &str| {
        var(name)
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
    };
    if let Some(xdg) = value("XDG_CACHE_HOME") {
        if Path::new(&xdg).is_absolute() {
            return Some(PathBuf::from(xdg).join("flowtilla").join("ram-needs.json"));
        }
    }
    value("HOME").map(|home| {
        PathBuf::from(home)
            .join(".cache")
            .join("flowtilla")
            .join("ram-needs.json")
    })
}

/// The counter behind the temp names of [`LedgerFile`]: one process may
/// persist twice before a rename lands, and two processes never share a
/// process id (the other half of the name).
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// The ledger seam (`Effect::PersistRamNeeds`, rule R4.4): [`serialize_ledger`]
/// written to one path exactly as the Python's `_write_ram_needs` does it
/// (`serve/router.py:237-251` @ basalt 0db0a4faa) - the parent dir created,
/// the text written to a unique temp file named
/// `.ram-needs.json.PID.COUNTER.tmp` (PID the process id, COUNTER a
/// process-wide counter) IN THE SAME DIRECTORY as the target, where a rename
/// is atomic, and the temp `rename`d over the target. Any error removes the
/// temp file and answers `Err` naming the path and the error; the core only
/// logs that (R4.4: a ledger that will not write must not fail a load).
pub struct LedgerFile {
    path: PathBuf,
}

impl LedgerFile {
    /// Write the ledger at `path`.
    #[must_use]
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }
}

impl PersistHook for LedgerFile {
    fn persist(&self, needs: &RamNeeds) -> Result<(), String> {
        write_atomic(&self.path, &serialize_ledger(&needs.ledger))
            .map_err(|err| format!("writing the RAM needs to {} failed ({err})", self.path.display()))
    }
}

/// The Python's `_write_ram_needs` (`serve/router.py:237-251
/// @ basalt 0db0a4faa`): create the parent dir, write `text` to a unique
/// temp file in the target's own directory, `rename` it over `path`; whatever
/// fails, the temp file is removed before the error comes back.
fn write_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    let temp = parent.unwrap_or_else(|| Path::new(".")).join(format!(
        ".ram-needs.json.{}.{}.tmp",
        std::process::id(),
        TEMP_COUNTER.fetch_add(1, Ordering::Relaxed),
    ));
    let done = (|| -> std::io::Result<()> {
        if let Some(parent) = parent {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&temp, text)?;
        std::fs::rename(&temp, path)
    })();
    if done.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    done
}

/// The start-up read of the ledger file (the Python's `_read_ram_needs`,
/// `serve/router.py:169-201` @ basalt 0db0a4faa), the text handed to
/// [`Setup::load_ledger`]: a missing file is no records and says nothing (the
/// Python's `FileNotFoundError` branch - the empty `Vec`), any other read
/// error answers one warning line naming the path and the error, and what
/// `load_ledger` makes of the text (its one corrupt warning line included)
/// comes back as-is. Must run before [`Setup::spawn`].
pub fn read_ledger(setup: &mut Setup, path: &Path) -> Vec<String> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
        Err(err) => return vec![format!("warning: RAM needs file {} not read ({err})", path.display())],
    };
    setup.load_ledger(&path.display().to_string(), &text)
}

/// The machine hooks a production router runs with: [`KillTree`] for
/// `Effect::Kill`, and `Effect::PersistRamNeeds` to a [`LedgerFile`] when a
/// ledger path is given (from [`ledger_path`]) - without one the persist half
/// is the logging stand-in of [`Hooks::logging`] (it warns and writes
/// nothing), whose kill half is dropped here because the real one stands.
#[must_use]
pub fn production_hooks(ledger: Option<PathBuf>) -> Hooks {
    let persist: Arc<dyn PersistHook> = match ledger {
        Some(path) => Arc::new(LedgerFile::new(path)),
        None => Hooks::logging().persist,
    };
    Hooks {
        kill: Arc::new(KillTree),
        persist,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::os::unix::process::{CommandExt, ExitStatusExt};

    use flowtilla_router::api::Config;

    /// The two inputs the way `flowtilla-config` builds them:
    /// `parse_server_cli` over the words, `model_settings` over the empty
    /// config file behind them (cli.rs's own merge path).
    fn start(words: &[&str]) -> Result<ServerConfig, String> {
        let given: Vec<String> = words.iter().map(|w| (*w).to_owned()).collect();
        let cli = flowtilla_config::cli::parse_server_cli(&given).expect("the words parse");
        let settings = flowtilla_config::cli::model_settings(&flowtilla_config::schema::ConfigFile::default(), &cli)
            .expect("the settings merge")
            .into_iter()
            .next()
            .expect("the empty file leaves the command line's one model");
        server_config(&cli, &settings)
    }

    /// The refusal text of a start-up that must fail (`ServerConfig` carries
    /// an `Arc` and is not `Debug`, so `expect_err` is out of reach).
    fn refused(words: &[&str]) -> String {
        match start(words) {
            Err(err) => err,
            Ok(_) => panic!("{} must be refused", words.join(" ")),
        }
    }

    /// The key files live under `logs/tmp/` (the way `security.rs`'s own
    /// tests keep them), one file per test.
    fn key_dir() -> std::path::PathBuf {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp");
        std::fs::create_dir_all(&dir).expect("logs/tmp exists");
        dir
    }

    /// The scratch directory of ONE test under `logs/tmp/` (`lc5-` + the
    /// test's name), removed and re-created fresh.
    fn test_dir(name: &str) -> std::path::PathBuf {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp").join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("logs/tmp holds the test dir");
        dir
    }

    /// Whether `dir` holds a leftover temp file of a ledger write.
    fn dir_has_tmp(dir: &Path) -> bool {
        std::fs::read_dir(dir)
            .expect("the test dir reads")
            .filter_map(Result::ok)
            .any(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
    }

    // The empty `--api-key` word: `--api-key ""` and `--api-key=`.
    #[test]
    fn empty_api_key_is_refused() {
        for words in [vec!["--api-key", ""], vec!["--api-key="]] {
            let err = refused(&words);
            assert_eq!(err, "--api-key is empty (give a key, or leave it out)", "{words:?}");
        }
    }

    // A key option and a key file at once.
    #[test]
    fn key_and_key_file_are_not_both() {
        let err = refused(&["--api-key", "k", "--api-key-file", "f"]);
        assert_eq!(err, "give --api-key or --api-key-file, not both");
    }

    // The key file's first line is the key; a missing file names its path.
    #[test]
    fn key_file_gives_its_first_line() {
        let path = key_dir().join("lc5-key_file_gives_its_first_line.txt");
        std::fs::write(&path, "secret\n").expect("the key file writes");
        let shown = path.to_str().expect("the path is utf-8").to_owned();
        let cfg = start(&["--api-key-file", &shown]).expect("the key file reads");
        assert_eq!(cfg.api_key, "secret");
        let missing = format!("{shown}.missing");
        let err = refused(&["--api-key-file", &missing]);
        assert!(err.starts_with("--api-key-file"), "{err}");
        assert!(err.contains("lc5-key_file_gives_its_first_line.txt.missing"), "{err}");
    }

    // The payload cap: the Python's default 256 (`serve/config.py:809`),
    // at least 1, and the given MiB.
    #[test]
    fn max_payload_default_minimum_and_given() {
        assert_eq!(start(&[]).expect("no word parses").max_payload, 256 * 1_048_576);
        let err = refused(&["--max-payload-mib", "0"]);
        assert_eq!(err, "--max-payload-mib 0 must be at least 1");
        assert_eq!(
            start(&["--max-payload-mib", "2"]).expect("2 MiB parses").max_payload,
            2 * 1_048_576
        );
    }

    // `--session-headers` split on commas, trimmed, lowercased, blanks out.
    #[test]
    fn session_headers_split_trim_lower() {
        let cfg = start(&["--session-headers", " X-A , ,x-b"]).expect("the headers parse");
        assert_eq!(cfg.session_headers, ["x-a", "x-b"]);
    }

    // `--cors-origin` through `security::origins_of`: an origin stands, a
    // bad one is refused naming the flag.
    #[test]
    fn cors_origin_good_and_bad() {
        let cfg = start(&["--cors-origin", "https://a.example"]).expect("the origin parses");
        assert_eq!(cfg.cors_origins, ["https://a.example"]);
        let err = refused(&["--cors-origin", "https://a.example/x"]);
        assert!(err.contains("--cors-origin"), "{err}");
    }

    // `--allowed-host` lands in `allowed_hosts` and in `host_names`.
    #[test]
    fn allowed_host_enters_hosts_and_names() {
        let cfg = start(&["--allowed-host", "foo.example"]).expect("the host parses");
        assert_eq!(cfg.allowed_hosts, ["foo.example"]);
        assert!(cfg.host_names.contains("foo.example"));
    }

    // `--co-resident` passes through to `ServerConfig`.
    #[test]
    fn co_resident_flag_passes() {
        assert!(!start(&[]).expect("no word parses").co_resident);
        assert!(start(&["--co-resident"]).expect("the flag parses").co_resident);
    }

    // `otlp_endpoint`: absent, blank (trimmed away) and set (trimmed).
    #[test]
    fn otlp_endpoint_absent_blank_or_trimmed() {
        assert_eq!(otlp_endpoint(|_| None), None);
        assert_eq!(otlp_endpoint(|_| Some("  ".to_owned())), None);
        let found = otlp_endpoint(|k| {
            if k == "OTEL_EXPORTER_OTLP_ENDPOINT" {
                Some(" http://127.0.0.1:4318 ".to_owned())
            } else {
                None
            }
        });
        assert_eq!(found.as_deref(), Some("http://127.0.0.1:4318"));
    }

    // `traces_endpoint`: the base gets the traces path (with or without a
    // trailing `/`), the per-signal variable stands as-is and wins over the
    // base, blank or absent values answer `None`.
    #[test]
    fn traces_endpoint_appends_the_path_or_takes_the_per_signal_url() {
        let base = |v: &str| {
            let v = v.to_owned();
            move |k: &str| (k == "OTEL_EXPORTER_OTLP_ENDPOINT").then(|| v.clone())
        };
        assert_eq!(
            traces_endpoint(base("http://h:4318")).as_deref(),
            Some("http://h:4318/v1/traces")
        );
        assert_eq!(
            traces_endpoint(base("http://h:4318/")).as_deref(),
            Some("http://h:4318/v1/traces")
        );
        assert_eq!(
            traces_endpoint(|k| match k {
                "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT" => Some(" http://t:4318/v1/traces?sig=1 ".to_owned()),
                "OTEL_EXPORTER_OTLP_ENDPOINT" => Some("http://h:4318".to_owned()),
                _ => None,
            })
            .as_deref(),
            Some("http://t:4318/v1/traces?sig=1"),
        );
        assert_eq!(traces_endpoint(|_| None), None);
        assert_eq!(traces_endpoint(|_| Some("  ".to_owned())), None);
    }

    // The global subscriber is a process-wide singleton, so EVERYTHING that
    // installs one lives in this one test: the first `init_telemetry` (its
    // `RUST_LOG` through the lookup, no endpoint) installs the fmt-only
    // subscriber and exports nothing, and the second call is refused. No
    // other test may call `init_telemetry`.
    #[test]
    fn telemetry_installs_once_and_never_exports_without_endpoint() {
        let telemetry = init_telemetry(|k| if k == "RUST_LOG" { Some("warn".to_owned()) } else { None })
            .expect("the first install succeeds");
        assert!(!telemetry.exporting(), "no endpoint means no exporter");
        drop(telemetry);
        match init_telemetry(|_| None) {
            Err(err) => assert_eq!(err, "telemetry is already set up"),
            Ok(_) => panic!("the second install must be refused"),
        }
    }

    // With `otel` on: `traces_endpoint` turns a set base into the full
    // traces URL, and the exporter half alone (`otlp_provider`) builds for
    // `http://127.0.0.1:4318/v1/traces` with no collector listening -
    // building sends nothing. A plain `#[test]` on purpose: the exporter's
    // blocking reqwest client must be built OUTSIDE a tokio runtime, and the
    // std-thread batch processor needs none. The test does not flush; the
    // `shutdown` error (there is no collector) is ignored.
    #[cfg(feature = "otel")]
    #[test]
    fn traces_endpoint_value_and_provider_builds_without_collector() {
        let found = traces_endpoint(|k| {
            if k == "OTEL_EXPORTER_OTLP_ENDPOINT" {
                Some(" http://127.0.0.1:4318 ".to_owned())
            } else {
                None
            }
        });
        assert_eq!(found.as_deref(), Some("http://127.0.0.1:4318/v1/traces"));
        let provider =
            otlp_provider("http://127.0.0.1:4318/v1/traces").expect("the exporter half builds with nothing listening");
        let _ = provider.shutdown();
    }

    // `ledger_path`: an absolute `XDG_CACHE_HOME` wins, a relative one is
    // ignored (the XDG spec), a blank one falls back too, `HOME` alone gives
    // the cache path under it, and neither gives `None`.
    #[test]
    fn ledger_path_prefers_absolute_xdg_then_home() {
        let env = |pairs: &[(&str, &str)]| {
            let owned: Vec<(String, String)> = pairs
                .iter()
                .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
                .collect();
            move |key: &str| {
                owned
                    .iter()
                    .find(|(name, _)| name == key)
                    .map(|(_, value)| value.clone())
            }
        };
        assert_eq!(
            ledger_path(env(&[("XDG_CACHE_HOME", "/xdg/cache"), ("HOME", "/home/u")])),
            Some(PathBuf::from("/xdg/cache/flowtilla/ram-needs.json"))
        );
        assert_eq!(
            ledger_path(env(&[("XDG_CACHE_HOME", "relative/cache"), ("HOME", "/home/u")])),
            Some(PathBuf::from("/home/u/.cache/flowtilla/ram-needs.json"))
        );
        assert_eq!(
            ledger_path(env(&[("XDG_CACHE_HOME", "  "), ("HOME", "/home/u")])),
            Some(PathBuf::from("/home/u/.cache/flowtilla/ram-needs.json"))
        );
        assert_eq!(ledger_path(env(&[])), None);
    }

    // The ledger read at start rides the actor and lands back on disk:
    // `read_ledger` loads the file's two records with no warning, the stopped
    // core hands `ram_needs` to `LedgerFile::persist`, the written file
    // parses to the same JSON value as the input, and the directory holds no
    // temp file afterwards.
    #[tokio::test]
    async fn persisted_ledger_round_trips_through_the_actor() {
        let dir = test_dir("lc5-persisted_ledger_round_trips_through_the_actor");
        let input = dir.join("in.json");
        let text = "[\
            {\"pack\": \"/packs/a.gguf\", \"size_bytes\": 1024, \"cards\": [0], \"flags\": \"aaaa00000000\", \"need_mib\": 4096},\
            {\"pack\": \"/packs/b.gguf\", \"size_bytes\": 2048, \"cards\": [1, 2], \"flags\": \"bbbb11111111\", \"need_mib\": 8192}\
        ]";
        std::fs::write(&input, text).expect("the ledger text is written");
        let mut setup = Setup::new(Config::default());
        assert!(
            read_ledger(&mut setup, &input).is_empty(),
            "a good file answers no warning"
        );
        let handle = setup.spawn(BTreeMap::new(), None, production_hooks(None));
        let core = handle.stop().await.expect("the actor hands the core back");
        let out = dir.join("out.json");
        LedgerFile::new(out.clone())
            .persist(&core.ram_needs)
            .expect("the ledger writes");
        let written = std::fs::read_to_string(&out).expect("the ledger file is there");
        let value = |t: &str| serde_json::from_str::<serde_json::Value>(t).expect("both texts are JSON");
        assert_eq!(value(&written), value(text));
        assert!(!dir_has_tmp(&dir), "no temp file is left behind");
    }

    // A path whose parent is a FILE (not a directory) is refused: the `Err`
    // names the path, and no temp file is left behind.
    #[test]
    fn persist_refuses_a_parent_that_is_a_file() {
        let dir = test_dir("lc5-persist_refuses_a_parent_that_is_a_file");
        let blocker = dir.join("notadir");
        std::fs::write(&blocker, "I am a file").expect("the blocker is written");
        let out = blocker.join("out.json");
        let err = LedgerFile::new(out.clone())
            .persist(&RamNeeds::default())
            .expect_err("the write must be refused");
        assert!(err.contains(&out.display().to_string()), "{err} must name the path");
        assert!(!dir_has_tmp(&dir), "no temp file is left behind");
    }

    // `read_ledger`: a missing file says nothing (the Python's
    // `FileNotFoundError` branch), corrupt text answers exactly the core's
    // one warning line.
    #[test]
    fn read_ledger_is_silent_when_missing_and_warns_once_when_corrupt() {
        let dir = test_dir("lc5-read_ledger");
        let mut setup = Setup::new(Config::default());
        let absent = read_ledger(&mut setup, &dir.join("absent.json"));
        assert_eq!(absent, Vec::<String>::new(), "a missing file says nothing");
        let corrupt = dir.join("corrupt.json");
        std::fs::write(&corrupt, "this is not json").expect("the corrupt text is written");
        let lines = read_ledger(&mut setup, &corrupt);
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains("not read (corrupt)"), "{}", lines[0]);
    }

    // `KillTree`: a `sleep 30` in a process group of its own dies by signal
    // 9, and pid 0 is survived - `as_pid(0)` is `None`, so it signals
    // nothing. Only pids this test still owns are ever signalled: a pid the
    // test has reaped can be handed to any other process on the machine,
    // and `KillTree` would SIGKILL that stranger and its group.
    #[test]
    fn kill_tree_sigkills_its_group_and_ignores_pid_zero() {
        let mut sleeper = std::process::Command::new("sleep")
            .arg("30")
            .process_group(0)
            .spawn()
            .expect("`sleep 30` spawns");
        KillTree.kill(sleeper.id());
        let status = sleeper.wait().expect("the sleeper is waited for");
        assert_eq!(status.signal(), Some(9), "SIGKILL must end the sleeper");
        KillTree.kill(0);
    }
}
