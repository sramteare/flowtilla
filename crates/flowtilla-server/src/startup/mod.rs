//! The server settings at start-up as one pure function over the parsed
//! command line and the merged model settings: the port of
//! `serve/server.py:637-668 @ basalt 0db0a4faa`.
//!
//! Every refusal is an `Err` carrying the Python's own sentence without its
//! `[server] error: ` prefix (the Python prints that prefix through
//! `SystemExit`; the caller of this function prints the text). `models`,
//! `card_count` and `slot_rows` keep their defaults: a later run fills them.
//!
//! The `telemetry` submodule also holds the logging start-up (plan §12 item 3,
//! docs/design.md line 9): `tracing` with `OpenTelemetry` (OTLP export)
//! through [`init_telemetry`]. Basalt's `[server]` console lines are not kept
//! (docs/design.md line 87: no tool parses them) - nothing here prints, every
//! line is a `tracing` event.
//!
//! And the `hooks` submodule holds the router's production machine hooks
//! (plan §12 item 5): [`KillTree`] ends the processes `Effect::Kill` names,
//! [`LedgerFile`] writes `ram-needs.json`, [`ledger_path`] says where that
//! ledger lives and [`read_ledger`] reads it into a
//! [`flowtilla_router::api::Setup`], and [`production_hooks`] assembles the
//! pair the server spawns the actor with.

mod hooks;
mod telemetry;

pub use hooks::{ledger_path, production_hooks, read_ledger, KillTree, LedgerFile};
pub use telemetry::{init_telemetry, otlp_endpoint, traces_endpoint, Telemetry};

use std::collections::BTreeSet;
use std::path::Path;

use flowtilla_config::cli::{Cli, ModelSettings};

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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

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
}
