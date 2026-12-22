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

pub use hooks::{
    direct_child_pids, engine_child_pids, ledger_path, production_hooks, read_ledger, KillTree, LedgerFile,
};
pub use telemetry::{init_telemetry, init_telemetry_with, otlp_endpoint, traces_endpoint, Telemetry};

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use flowtilla_api::openai::request::{AnswerRoom, ChatDefaults};
use flowtilla_config::cli::{AnswerRoom as SettingAnswerRoom, Cli, ModelSettings};
use flowtilla_config::placements::Placement;
use flowtilla_config::sampling::{self, ModelDefault, SamplingValue};
use flowtilla_engine::generate::Sampling;
use serde_json::{Map, Value};

use crate::routes::ServerConfig;
use crate::security;

/// The refusal of a negative `--outside-mib` (see [`reject_negative_outside_mib`]).
const OUTSIDE_MIB_REFUSAL: &str =
    "--outside-mib must be >= 0; Python's negative 'every outside process counts' form is not supported yet";

/// The [`ServerConfig`] the server starts with (the order of
/// `serve/server.py:637-668 @ basalt 0db0a4faa`): the empty-key word check,
/// the payload cap, the key (option or file), the CORS origins, the session
/// headers, the allowed hosts and the host names.
///
/// # Errors
///
/// One of the Python's start-up refusals, as its text names it, or the
/// negative `--outside-mib` guard's own text.
pub fn server_config(cli: &Cli, settings: &ModelSettings) -> Result<ServerConfig, String> {
    // `serve/server.py:637-668 @ basalt 0db0a4faa`, in the Python's order.
    reject_empty_api_key_word(&cli.words)?;
    reject_negative_outside_mib(settings)?;
    reject_card_share_without_co_resident(settings)?;
    reject_services_without_co_resident(settings)?;
    reject_bad_replace_grace(settings)?;
    reject_bad_replace_drain_wait(settings)?;
    reject_bad_grow_evict(settings)?;
    reject_bad_swap_policy(settings)?;
    let max_payload = max_payload_bytes(settings)?;
    let audio_max = audio_max_bytes(settings)?;
    let raw_key = key_from_cli(cli)?;
    let api_key = security::api_key_of(&raw_key).map_err(|e| format!("{e}: give a key, or leave --api-key out"))?;
    let cors_origins = cors_origins_of(settings)?;
    let session_headers = session_headers_of(settings);
    let allowed_hosts = allowed_hosts_of(settings)?;
    let host_names = host_names_of(settings, &allowed_hosts);
    Ok(ServerConfig {
        api_key,
        events_dir: std::env::var("FLOWTILLA_EVENTS_DIR")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from),
        cors_origins,
        session_headers,
        allowed_hosts,
        host_names,
        max_payload,
        audio_max,
        co_resident: settings.args.co_resident,
        card_share: settings.args.card_share,
        placed_holds: settings.args.placed_holds,
        stop_drain: std::time::Duration::from_secs(settings.args.stop_drain_s),
        monitor: !settings.args.no_monitor,
        ..ServerConfig::default()
    })
}

/// The card-share reserve in MiB: the model's `--vram-reserve-mib` engine
/// word from the merged settings (the command line's over the config file's,
/// the last occurrence winning), else 1024.
fn card_share_reserve_mib(settings: &ModelSettings) -> u64 {
    let word = flowtilla_config::schema::flag_value(&settings.cli_words, "--vram-reserve-mib")
        .or_else(|| flowtilla_config::schema::flag_value(&settings.file_words, "--vram-reserve-mib"));
    word.and_then(|word| word.parse::<u64>().ok()).unwrap_or(1024)
}

/// The router's `Config` the server starts with: the fields a settings
/// option names 1:1, read off the first model's merged settings. The Python
/// takes both off `a = settings[0][0]` (`serve/server.py:606
/// @ basalt 0db0a4faa`) and wires them into the router's books beside
/// `outside_mib` (`serve/server.py:686-687 @ basalt 0db0a4faa`) - the config
/// file's `"server"` section included, not the command line alone. A model
/// entry cannot set `--outside-mib`/`--co-resident`: the loader refuses them
/// (schema.rs:865; basalt @ 0db0a4faa config.py:39), so `server_argv` + CLI
/// is the full merge; pinned by
/// `the_entry_level_server_options_are_refused_before_the_merge`. The idle
/// bounds (CC1 sleep slice B) read off the first model's MERGED words instead
/// of its `args`: `--idle-sleep`/`--idle-unload` are model options
/// (`serve/config.py:27`'s `MODEL_OPTIONS`), so a config file's entry carries
/// its own value, and the Python's per-service `svc.idle_sleep_s =
/// a.idle_sleep or 0` (`serve/server.py:507-508`) reads each model's own
/// parse. The router's `Config` is one global pair, so the first model's
/// value is the run's: with models that set DIFFERENT bounds the Python sleeps
/// each at its own and this wires them all at the first's - the start-up
/// announcement says so ([`idle_announce`]'s [`DIFFER_WARNING`]) and stands
/// the per-model timing lines refused, so no line promises a bound the
/// runtime does not deliver (the review's MEDIUM). Per-model bounds would
/// need a per-model `Config`/`Model` field in the router - the one-`Core`
/// shape of `docs/design.md` does not carry them yet. The rest keep the
/// `Config` defaults this far - `--min-free-vram-mib` among them: the
/// router's `Config.min_free_vram_mib` field exists but the start-up wiring
/// does not set it yet, so the field's 0 (no wait, no refusal) stands for
/// every run (the config gap the CC1 sleep slice B review asked to document).
/// A negative `outside_mib` never gets this far
/// on the server's path: [`server_config`] refuses it at start-up
/// ([`reject_negative_outside_mib`]), so the `u64` conversion below stands
/// for the width check alone, never a silent clamp of the Python's negative
/// form to the off value 0. `--replace-grace` is a server option read off the
/// merged server words, no Python counterpart (Phase 6 step 7). `card_share`
/// and `card_share_reserve_mib` are the card-share switch and its reserve
/// ([`card_share_reserve_mib`]).
#[must_use]
pub fn router_config(settings: &ModelSettings) -> flowtilla_router::api::Config {
    flowtilla_router::api::Config {
        co_resident: settings.args.co_resident,
        card_share: settings.args.card_share,
        card_share_reserve_mib: card_share_reserve_mib(settings),
        outside_mib: u64::try_from(settings.args.outside_mib).unwrap_or(0),
        idle_sleep: idle_bound(settings.idle_sleep()),
        idle_unload: idle_bound(settings.idle_unload()),
        replace_grace: replace_grace_of(settings.args.replace_grace),
        replace_drain: settings.args.replace_drain,
        placed_holds: settings.args.placed_holds,
        services: settings.args.services,
        replace_drain_wait: replace_drain_wait_of(settings.args.replace_drain_wait_s),
        grow_evict_idle: settings.args.grow_evict_idle,
        grow_evict_idle_for: grow_evict_idle_for_of(settings.args.grow_evict_idle_s),
        grow_evict_cooldown: grow_evict_cooldown_of(settings.args.grow_evict_cooldown_s),
        swap_fewest_tokens: swap_fewest_tokens_of(settings.args.swap_policy.as_deref()),
        swap_fairness: swap_fairness_of(settings.args.swap_fairness.as_deref()),
        ..flowtilla_router::api::Config::default()
    }
}

/// The seconds an idle option gives the router's bound (Python
/// `svc.idle_sleep_s = a.idle_sleep or 0`, `serve/server.py:507-508`, read at
/// `serve/service.py:938, 967, 991` - a falsy 0 is the check off): `None` and
/// 0 are the check off; a positive finite number is the bound.
///
/// The Python's truthy pathological forms map to the closest bound a
/// `Duration` carries, as their `service.py` behaviour reads: a negative or
/// NaN idle time makes `time.time() - last < idle_for` never true, so EVERY
/// idle check sleeps - a zero bound does the same here; an infinite idle time
/// makes it always true, so the model never sleeps - the largest duration. A
/// FINITE figure past the `Duration` range never idles in Python either
/// (`elapsed < 1e20` is always true), so it saturates to the same largest
/// duration instead of panicking in `from_secs_f64` (the review's HIGH:
/// `Duration::from_secs_f64` panics past `u64::MAX` seconds, and the
/// `is_infinite` check alone does not catch e.g. `1e20`).
///
/// adapted: the merge validated every occurrence as Python's `float`
/// (`flowtilla-config`'s `check_idle_values`), so the parse cannot fail here.
fn idle_bound(value: Option<f64>) -> Option<std::time::Duration> {
    let seconds = value?;
    if seconds == 0.0 {
        return None;
    }
    if seconds.is_nan() || seconds < 0.0 {
        return Some(std::time::Duration::ZERO);
    }
    // `2^64`, the figure `u64::MAX` seconds rounds up to as a float (the
    // `u64 as f64` cast would trip the precision-loss lint; `powi` is exact):
    // the comparison catches the figure that overflows `from_secs_f64` as
    // well, and every finite figure below it carries without a panic.
    if seconds.is_infinite() || seconds >= 2.0f64.powi(64) {
        return Some(std::time::Duration::from_secs(u64::MAX));
    }
    Some(std::time::Duration::from_secs_f64(seconds))
}

/// The drain-wait seconds a `--replace-drain-wait-s` word gives the router's
/// bound: unset is the default 300 s; a positive finite number within the
/// `Duration` range is the bound. A negative, NaN, infinite, too-large or
/// at-or-past-the-limit number is refused at start-up
/// ([`reject_bad_replace_drain_wait`]) before this runs, and the catch-all maps
/// any such value to the default rather than panicking (P6.7 extension).
fn replace_drain_wait_of(seconds: Option<f64>) -> std::time::Duration {
    let Some(seconds) = seconds else {
        return std::time::Duration::from_secs(300);
    };
    std::time::Duration::try_from_secs_f64(seconds).unwrap_or(std::time::Duration::from_secs(300))
}

/// The idle seconds a `--grow-evict-idle-s` word gives the router's bound:
/// unset is the default 120 s; an invalid value maps to that default rather
/// than panicking (start-up refusal happens in [`reject_bad_grow_evict`]).
fn grow_evict_idle_for_of(seconds: Option<f64>) -> std::time::Duration {
    let Some(seconds) = seconds else {
        return std::time::Duration::from_secs(120);
    };
    std::time::Duration::try_from_secs_f64(seconds).unwrap_or(std::time::Duration::from_secs(120))
}

/// The cooldown seconds a `--grow-evict-cooldown-s` word gives the router's
/// bound: unset is the default 600 s; an invalid value maps to that default
/// rather than panicking (start-up refusal happens in [`reject_bad_grow_evict`]).
fn grow_evict_cooldown_of(seconds: Option<f64>) -> std::time::Duration {
    let Some(seconds) = seconds else {
        return std::time::Duration::from_secs(600);
    };
    std::time::Duration::try_from_secs_f64(seconds).unwrap_or(std::time::Duration::from_secs(600))
}

/// The grace seconds a `--replace-grace` word gives the router's bound: `None`
/// and 0 are the check off; a positive finite number within the `Duration`
/// range is the bound. A negative, NaN, infinite or too-large number is
/// refused at start-up ([`reject_bad_replace_grace`]) before this runs, and
/// the catch-all maps any such value to `None` (off) (Phase 6 step 7).
fn replace_grace_of(seconds: Option<f64>) -> Option<std::time::Duration> {
    let seconds = seconds?;
    if seconds == 0.0 {
        return None;
    }
    std::time::Duration::try_from_secs_f64(seconds).ok()
}

/// Whether a `--swap-policy` word selects the fewest-tokens policy (P6.5):
/// only `"fewest-tokens"` is on; `"ported"`, unset and (refused at start-up
/// before this runs) any other word map to today's ported rule.
fn swap_fewest_tokens_of(policy: Option<&str>) -> bool {
    policy == Some("fewest-tokens")
}

/// The `--swap-fairness` count a word gives the router (P6.5): a positive
/// whole number as given, else the default 3. A 0, negative, fractional or
/// non-numeric word is refused at start-up ([`reject_bad_swap_policy`]) before
/// this runs, so this maps any such word to the default rather than clamping.
fn swap_fairness_of(fairness: Option<&str>) -> u32 {
    fairness
        .and_then(|text| text.parse::<u32>().ok())
        .filter(|count| *count > 0)
        .unwrap_or(3)
}

/// One model's idle-sleep facts for [`idle_announce`].
#[derive(Debug, Clone, PartialEq)]
pub struct IdleModel {
    /// The name the announce names the model by - the Python's `s.model`
    /// (`serve/server.py:500`: the alias, else the model file's name): `Some`
    /// with several models, `None` for the single one, which the Python names
    /// "model" (`serve/service.py:974`'s `name or 'model'`).
    pub name: Option<String>,
    /// The model's `--idle-sleep` in seconds off its merged words
    /// ([`ModelSettings::idle_sleep`]); `None` is the Python's unset.
    pub idle_sleep: Option<f64>,
    /// The model's `--idle-unload` in seconds off its merged words
    /// ([`ModelSettings::idle_unload`]); `None` is the Python's unset.
    pub idle_unload: Option<f64>,
    /// Whether the model passed its checks: a refused model says nothing
    /// (the Python's `refuse(i, ...)` skips the model before its
    /// `start_idle_sleep`, `serve/server.py:788-790, 804 @ basalt 0db0a4faa`).
    pub passed: bool,
}

/// One start-up idle line: its text and the `tracing` level it belongs on.
/// The Python prints the warning through `print` with the `warning:` text in
/// it (`serve/service.py` L969-971); Flowtilla's console lines are `tracing`
/// events (docs/design.md line 87), so the level is the caller's - an announce
/// or the shared line is `info`, a `warning: ...` line is `warn` (the review's
/// LOW: the driver-unavailable line is a warning, not an info).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IdleLine {
    /// An announce or the shared-sleep line: `tracing::info!`.
    Info(String),
    /// A `warning: ...` line: `tracing::warn!`.
    Warn(String),
}

impl IdleLine {
    /// The text, without the level.
    #[must_use]
    pub fn text(&self) -> &str {
        match self {
            Self::Info(text) | Self::Warn(text) => text,
        }
    }
}

/// The driver-unavailable warning, verbatim from the Python's
/// `start_idle_sleep` (`serve/service.py` L969-971).
const DRIVER_WARNING: &str = "warning: idle sleep is not available here (the driver cannot suspend a process); \
                              use idle_unload";

/// The differing-bounds warning (the review's MEDIUM): the router carries ONE
/// pair of bounds for every model - the first model's, [`router_config`] - so
/// models that set different bounds are told so, and their per-model timing
/// lines stand refused rather than promise bounds the runtime does not
/// deliver. The Python has no such line: it gives every Service its own
/// bounds (`serve/server.py` L506-507), which this build's one-`Core` `Config`
/// does not carry yet.
const DIFFER_WARNING: &str = "warning: models set different idle bounds; the router carries one bound for all \
                              models - the first model's applies";

/// The start-up idle lines (CC1 sleep slice B), in the Python's order: the
/// shared-sleep line of several models that all sleep after the same time
/// (`serve/server.py:751-755 @ basalt 0db0a4faa` +
/// `serve/config.py:498-503`'s `shared_line`), then per passed model - its
/// "model unloads after N s idle" line (`serve/service.py` L1024's
/// `start_idle_unload`, which runs first, `serve/server.py` L803) and its
/// "sleeps after N s idle" announce or the driver-unavailable warning in its
/// place (`serve/service.py:965-974`'s `start_idle_sleep`,
/// `serve/server.py` L804).
///
/// The lines carry no `[server]` prefix: Flowtilla's console lines are
/// `tracing` events and the prefix is the caller's (docs/design.md line 87),
/// and the shared line carries the sleep figure alone - the Python's line
/// also lists the models' shared startup ITEMS (`gpu=...`, `ctx=...`), a
/// start-up-line mechanism this build does not carry.
///
/// `rust_differs`: the Python prints one line per REPLICA
/// (`serve/server.py:803-804 @ basalt 0db0a4faa`), so a pool's replicas
/// repeat the same lines; this answers one set per model. The shared line's
/// membership is EVERY model's figure, as the Python's `ok` list is built
/// before the models are built (`serve/server.py` L751-753); the per-model
/// lines are the passed models' alone.
///
/// Capability (the review's MEDIUM): every engine this build wires carries
/// the sleep family ([`BasaltBackend`]'s `SLEEP`/`WAKE`), so the only
/// capability that can deny the sleep is the checkpoint driver -
/// `driver_available` carries it, and the mock engine that has no `sleep` at
/// all (`serve/service.py` L967's `hasattr` return) is refused at start-up
/// before any line is printed (`flowtilla-server`'s `--mock-engine is not
/// wired yet`). The unload line carries no capability check, as the Python's
/// unloading needs no driver (`serve/service.py` L1021-1024).
#[must_use]
pub fn idle_announce(models: &[IdleModel], driver_available: bool) -> Vec<IdleLine> {
    // `shared_line` (serve/config.py:498-503): several models, every one at
    // the same falsy-or-not 0, and that one time greater than 0. The figures
    // compare by bits, not by `==`: the Python's set equality is exact
    // equality of those figures, and the `> 0` below rules the 0.0/-0.0 bit
    // difference out of the shared case. The membership is every model's
    // figure (the Python's `ok` is pre-build), the per-model lines the
    // passed models' alone.
    let sleeps: Vec<f64> = models.iter().map(|m| m.idle_sleep.unwrap_or(0.0)).collect();
    let shared_sleep =
        sleeps.len() > 1 && sleeps.windows(2).all(|pair| pair[0].to_bits() == pair[1].to_bits()) && sleeps[0] > 0.0;
    // The router carries one pair of bounds (the first model's): models that
    // set DIFFERENT bounds are told so, and their timing lines stand refused.
    let pairs: Vec<(u64, u64)> = models
        .iter()
        .map(|m| (norm_bits(m.idle_sleep), norm_bits(m.idle_unload)))
        .collect();
    let differ = pairs.windows(2).any(|pair| pair[0] != pair[1]);
    let mut out = Vec::new();
    if shared_sleep {
        out.push(IdleLine::Info(format!("engine sleep={}s", py_g(sleeps[0]))));
    }
    if differ {
        out.push(IdleLine::Warn(DIFFER_WARNING.to_string()));
    }
    for model in models.iter().filter(|m| m.passed) {
        let seconds = model.idle_sleep.unwrap_or(0.0);
        let unload = model.idle_unload.unwrap_or(0.0);
        // The unload line comes first, as `start_idle_unload` runs before
        // `start_idle_sleep` (serve/server.py L803-804); it carries no
        // capability check - unloading needs no driver. The figure is the
        // Python's plain float str (`f"{self.idle_unload_s}"`,
        // serve/service.py L1024): 300.0 prints "300.0", NOT %g's "300".
        if !differ && unload != 0.0 {
            out.push(IdleLine::Info(format!(
                "model unloads after {} s idle",
                flowtilla_models::pyfmt::repr(unload)
            )));
        }
        if seconds == 0.0 {
            continue; // the Python's falsy 0 (`a.idle_sleep or 0`): no line
        }
        if !driver_available {
            out.push(IdleLine::Warn(DRIVER_WARNING.to_string()));
            continue;
        }
        if !differ && !shared_sleep {
            out.push(IdleLine::Info(format!(
                "{} sleeps after {} s idle",
                model.name.as_deref().unwrap_or("model"),
                py_g(seconds)
            )));
        }
    }
    out
}

/// A figure normalised for the differ check: `None` and 0 read as the same
/// falsy off (the Python's `or 0`), and -0.0 with 0.0 (both falsy).
fn norm_bits(value: Option<f64>) -> u64 {
    let v = value.unwrap_or(0.0);
    if v == 0.0 { 0.0f64 } else { v }.to_bits()
}

/// Python's `%g` (`f"{self.idle_sleep_s:g}"`, `serve/service.py:974`): up to
/// 6 significant digits, fixed notation with the trailing zeros dropped while
/// the ROUNDED value's exponent stays in -4..6, exponential outside it - the
/// `1e-05` / `1.23457e+06` forms, two exponent digits with sign, the
/// mantissa's trailing zeros dropped as in the fixed form. The rounding comes
/// first, as C's `%g` (and Python's) does it: `999999.5` rounds up to the
/// exponent 6 and answers `1e+06`, not `1000000`.
fn py_g(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value.is_sign_negative() { "-inf" } else { "inf" }.to_string();
    }
    if value == 0.0 {
        return "0".to_string();
    }
    // The value rounded to 6 significant digits, as its `%e` form reads: the
    // rounded exponent is what `%g` decides the notation on.
    let text = format!("{value:.5e}");
    let (mantissa, raw_ex) = text.split_once('e').unwrap_or((text.as_str(), "0"));
    let exponent: i32 = raw_ex.parse().unwrap_or(0);
    let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
    if !(-4..6).contains(&exponent) {
        let sign = if exponent < 0 { '-' } else { '+' };
        return format!("{mantissa}e{sign}{:02}", exponent.abs());
    }
    let rounded: f64 = text.parse().unwrap_or(value);
    let places = usize::try_from(5 - exponent).unwrap_or(0);
    let fixed = format!("{rounded:.places$}");
    fixed.trim_end_matches('0').trim_end_matches('.').to_string()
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

/// `--card-share` without `--co-resident` is a refused start: card sharing
/// needs co-residency (docs/card-share-design.md).
fn reject_card_share_without_co_resident(settings: &ModelSettings) -> Result<(), String> {
    if settings.args.card_share && !settings.args.co_resident {
        return Err("--card-share needs --co-resident (docs/card-share-design.md)".to_owned());
    }
    Ok(())
}

fn reject_services_without_co_resident(settings: &ModelSettings) -> Result<(), String> {
    if settings.args.services && !settings.args.co_resident {
        return Err("--services needs --co-resident (P6.10 slice 2a)".to_owned());
    }
    Ok(())
}

/// A negative `--outside-mib` (command line or the config file's `"server"`
/// section - both land in the merged settings' `outside_mib`) is a refused
/// start, not a clamp: the Python reads a negative value as the outside-
/// process detection staying ON with every outside process counting
/// (`serve/router.py:451-454 @ basalt 0db0a4faa`), while the router's
/// `Config.outside_mib` is a `u64` whose 0 switches the reading off
/// (`flowtilla-router` `core/state.rs`'s `Config`, `choice.rs:203-204`), so
/// clamping a negative value there would turn the detection OFF - the
/// Python's opposite. This build does not carry the negative form through to
/// the router, so the start refuses with [`OUTSIDE_MIB_REFUSAL`].
fn reject_negative_outside_mib(settings: &ModelSettings) -> Result<(), String> {
    if settings.args.outside_mib < 0 {
        return Err(OUTSIDE_MIB_REFUSAL.to_owned());
    }
    Ok(())
}

/// A `--replace-grace` that is not a number of seconds, 0 or more (negative,
/// NaN, infinite or past the `Duration` range - command line or the config
/// file's `"server"` section, both landing in the merged settings) is a refused
/// start, like the negative `--outside-mib`: the router's `Config.replace_grace`
/// is an `Option<Duration>` with no safe mapping for such a value, so start-up
/// refuses it before [`replace_grace_of`] runs (Phase 6 step 7).
fn reject_bad_replace_grace(settings: &ModelSettings) -> Result<(), String> {
    if let Some(seconds) = settings.args.replace_grace {
        if std::time::Duration::try_from_secs_f64(seconds).is_err() {
            return Err("--replace-grace must be a number of seconds, 0 or more".to_owned());
        }
    }
    Ok(())
}

/// A `--replace-drain-wait-s` that is not a number of seconds, 0 or more, or
/// is at or past half of `QUEUE_DEADLINE` (900 s) is a refused start (P6.7
/// extension): the router's `Config.replace_drain_wait` is a `Duration` with no
/// safe mapping for such a value, and a bound at or past the queue deadline's
/// half would let a drain hold a turn most of the way to `QUEUE_GAVE_UP`.
/// Refused before [`replace_drain_wait_of`] runs.
fn reject_bad_replace_drain_wait(settings: &ModelSettings) -> Result<(), String> {
    if let Some(seconds) = settings.args.replace_drain_wait_s {
        if std::time::Duration::try_from_secs_f64(seconds).is_err() || seconds >= 900.0 {
            return Err("--replace-drain-wait-s must be a number of seconds, 0 or more and under 900".to_owned());
        }
    }
    Ok(())
}

/// The grow-eviction options are refused when their bounds are outside the
/// router's safe range, or when the idle switch lacks its required
/// co-residency, replacement drain and positive replacement grace.
fn reject_bad_grow_evict(settings: &ModelSettings) -> Result<(), String> {
    if let Some(seconds) = settings.args.grow_evict_idle_s {
        if !seconds.is_finite() || seconds <= 0.0 || seconds >= 3600.0 {
            return Err("--grow-evict-idle-s must be a number of seconds, above 0 and under 3600".to_owned());
        }
    }
    if let Some(seconds) = settings.args.grow_evict_cooldown_s {
        if !seconds.is_finite() || seconds < 0.0 || seconds >= 3600.0 {
            return Err("--grow-evict-cooldown-s must be a number of seconds, 0 or more and under 3600".to_owned());
        }
    }
    if settings.args.grow_evict_idle
        && (!settings.args.replace_drain
            || !settings.args.replace_grace.is_some_and(|seconds| seconds > 0.0)
            || !settings.args.co_resident)
    {
        return Err("--grow-evict-idle needs --replace-drain, --replace-grace above 0 and --co-resident".to_owned());
    }
    Ok(())
}

/// A `--swap-policy` that is not `"ported"` or `"fewest-tokens"`, or a
/// `--swap-fairness` that is not a positive integer (0, negative, fractional
/// or non-numeric - command line or the config file's `"server"` section,
/// both landing in the merged settings), is a refused start (P6.5). The
/// router's `Config.swap_fewest_tokens`/`swap_fairness` have no safe mapping
/// for such a value, so start-up refuses it before
/// [`swap_fewest_tokens_of`]/[`swap_fairness_of`] run. `swap-fairness` is
/// accepted with either policy (ignored under `ported`).
fn reject_bad_swap_policy(settings: &ModelSettings) -> Result<(), String> {
    if let Some(policy) = &settings.args.swap_policy {
        if policy != "ported" && policy != "fewest-tokens" {
            return Err(format!(
                "--swap-policy must be \"ported\" or \"fewest-tokens\", not \"{policy}\""
            ));
        }
    }
    if let Some(fairness) = &settings.args.swap_fairness {
        if fairness.parse::<u32>().map_or(true, |count| count == 0) {
            return Err("--swap-fairness must be a positive integer".to_owned());
        }
    }
    Ok(())
}

/// The audio upload cap in bytes (`--audio-max-mib`), parsed as whole MiB, at least 1, shifted by 20.
fn audio_max_bytes(settings: &ModelSettings) -> Result<usize, String> {
    let word = settings.get("--audio-max-mib").unwrap_or("100");
    let given = word.trim();
    let n: i64 = given
        .parse()
        .map_err(|_| format!("--audio-max-mib: '{given}' is not a whole number"))?;
    if n < 1 {
        return Err(format!("--audio-max-mib {n} must be at least 1"));
    }
    let mib = usize::try_from(n).map_err(|_| format!("--audio-max-mib {n} must be at least 1"))?;
    Ok(mib << 20)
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

/// The cards the hardware sampler watches: every configured model's `--gpu`
/// cards, in config order, first sight of a card winning and the order never
/// sorted.
///
/// Python: a plain model's engine cards are set at start-up with
/// `svc.gpu_indices = gpus_in_play(cfg, ...)` - "the cards /metrics reads"
/// (`serve/server.py:514 @ basalt 0db0a4faa`) - and the sampler's list is the
/// union `cards = list(dict.fromkeys(i for svc in self.engines for i in
/// _watched_cards(svc)))` (`serve/router.py:1382 @ basalt 0db0a4faa`): every
/// engine in order, `_watched_cards` per engine (`serve/router.py:119-129`, a
/// plain engine's is `getattr(svc, "gpu_indices", None) or [0]`), the
/// `dict.fromkeys` the dedup - first seen first, never a sort.
///
/// The cards come from the model SETTINGS, not the router books: at telemetry
/// start the books hold every model STAGED (the registration installs them at
/// READY, after the sampler has its list), and a plain model's replica is
/// booked on its FIRST `--gpu` card only (`first_card` in `main.rs`), so the
/// books would give neither a placed model's every placement nor `--gpu 1,0`'s
/// card 0. (`flowtilla_router::views::watched_union` stays the books' union
/// over the registered models.)
///
/// The `--gpu` word is read the way this build's engine start reads it: the
/// FIRST `--gpu` word of the merged words, the choice `first_card` (`main.rs`)
/// makes with `values("--gpu").next()`; `basalt_backend` and the launch spec
/// read no other `--gpu`.
#[must_use]
pub fn watched_cards(settings: &[ModelSettings]) -> Vec<u32> {
    let mut watched: Vec<u32> = Vec::new();
    for model in settings {
        for card in model_watched_cards(model) {
            if !watched.contains(&card) {
                watched.push(card);
            }
        }
    }
    watched
}

/// One model's watched cards (`_watched_cards`, `serve/router.py:119-129 @
/// basalt 0db0a4faa`): a model with placements, every placement's - the router
/// picks between them and the engine's cards follow only the one loaded - each
/// placement's watched on [`placement_folded_cards`]'s cards, sorted, and card
/// 0 where a placement names no cards; a plain model's is [`model_cards`].
fn model_watched_cards(model: &ModelSettings) -> Vec<u32> {
    if model.placements.is_empty() {
        return model_cards(model);
    }
    let mut out: Vec<u32> = Vec::new();
    for (one, variant) in model.placements.iter().zip(&model.variants) {
        if one.cards.is_empty() {
            // `_placement_cards` is None for a placement with no `gpu_indices`
            // - encoder card or not - and `_watched_cards` watches card 0.
            out.push(0);
            continue;
        }
        let mut cards = placement_folded_cards(one, variant);
        cards.sort_unstable();
        out.extend(cards);
    }
    out
}

/// The cards a placement is BOOKED and watched on: its own with its encoder
/// card folded in - Python `_placement_cards` (`serve/router.py:87-97 @ basalt
/// 0db0a4faa`, `vision_gpu` joins `gpu_indices` as ONE set for conflicts and
/// watching). The encoder card is the one the VARIANT's merged `--vision`
/// words name: Python builds each variant from the entry's words, the
/// placement's and the command line's, last word winning (`serve/config.py`
/// `model_settings` @ basalt 0db0a4faa), so the entry's or the command line's
/// encoder card reaches every placement that writes none. Only a card number
/// is an encoder card: `"dynamic"`, `"cpu"` and `"off"` name none. A placement
/// that names no cards stays empty - unknown, encoder card or not, conflicting
/// with everything. The ENGINE's cards stay separate: the placement's launch
/// spec carries [`Placement::cards`] alone.
#[must_use]
pub fn placement_folded_cards(one: &Placement, variant: &ModelSettings) -> Vec<u32> {
    if one.cards.is_empty() {
        return Vec::new();
    }
    let mut cards = one.cards.clone();
    if let Some(card) = vision_card_of(variant.get("--vision")) {
        if !cards.contains(&card) {
            cards.push(card);
        }
    }
    cards
}

/// The encoder card a `--vision` mode text names: a card number as nvidia-smi
/// numbers them, ASCII digits only (the config's own rule,
/// `flowtilla_config::placements::card_number`); None for the modes that name
/// no card and for a text that is not a card.
fn vision_card_of(mode: Option<&str>) -> Option<u32> {
    let text = mode?.trim();
    if text.is_empty() || !text.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// A PLAIN model's cards: `gpus_in_play` of its `--gpu` word (`serve/engine/
/// vision.py:800-805 @ basalt 0db0a4faa`). Its `gpu_smi` reading is ALWAYS
/// empty in this build - `gpu_smi` is set only by Python's placement/plan paths
/// (`serve/server.py:181, 299 @ basalt 0db0a4faa`), which this build does not
/// run (a placed model's cards come from its placements,
/// [`model_watched_cards`]) - so the cards are `gpu_list` of the word: `gpu_text` trims it ("" when
/// absent, `serve/engine/vision.py:741-747`), `gpu_list` splits on commas,
/// trims each item and drops the empty ones ("" or "all" name none,
/// `serve/engine/vision.py:788-793`), and `gpus_in_play` keeps the numbers
/// only - `isinstance(i, int)`, so a UUID item drops - or `[0]` when none is.
fn model_cards(model: &ModelSettings) -> Vec<u32> {
    let text = gpu_text(model.values("--gpu").into_iter().next());
    if text.is_empty() || text == "all" {
        return vec![0];
    }
    let cards: Vec<u32> = text
        .split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .filter(|item| item.chars().all(|c| c.is_ascii_digit()))
        .filter_map(|item| item.parse::<u32>().ok())
        .collect();
    if cards.is_empty() {
        vec![0]
    } else {
        cards
    }
}

/// Python's `gpu_text` (`serve/engine/vision.py:741-747 @ basalt 0db0a4faa`)
/// for the one shape this build's settings carry: the value is a single word or
/// absent, never a list - the config schema joins a list `gpu` into one comma
/// word (`flowtilla-config` `schema.rs` `option_words`) - so the list branch is
/// unreachable and the value is the word trimmed, "" when absent.
#[must_use]
fn gpu_text(value: Option<&str>) -> String {
    value.map(str::trim).unwrap_or_default().to_string()
}

/// The thinking-loop guard's default (`--thinking-loop-tokens`, 256, 0 never:
/// `basalt @ 0db0a4faa, serve/config.py:864`), the number `main.rs`'s `kit_settings` reads
/// the same flag with.
const DEFAULT_THINKING_LOOP_TOKENS: u32 = 256;

/// The words `--reasoning-effort` takes (`serve/config.py:857`: `type=str.lower, choices=(...)`).
const REASONING_EFFORTS: [&str; 6] = ["none", "low", "medium", "high", "xhigh", "max"];

/// One model's chat defaults: what every request of that model starts from before its own
/// body is read - the per-model `svc` fields `basalt @ 0db0a4faa, serve/server.py:509-512`
/// sets at start-up, over the `sampling_defaults` merge of `serve/server.py:440`.
///
/// `pack_sampling` is the model PACK's own sampling metadata, not the `--config` file's:
/// `serve/engine/modelfile.py` 56-59 and 109 set `cfg["sampling"]` from the GGUF's
/// `general.sampling.*` keys, and that `cfg` is what `serve/server.py:440` reads the first side
/// of the merge from. It goes through [`flowtilla_config::sampling::sampling_defaults_from_config`],
/// so a null value and a `top_k` of 0 (no top-k cut, `serve/config.py:611`) leave their key out
/// and a value outside `SAMPLING_KEYS`' range refuses the start (`serve/config.py:607-628`).
/// [`ModelSettings::sampling_launch`] goes over that, the launch flag's winning for a key both
/// gave, and a launch `top_k` of 0 stands (`serve/config.py:416`: every flag the parse gave a
/// value for). `None` is a pack that names no sampling metadata, or none was read: `main.rs`'s
/// `pack_sampling_of` passes the `PackInfo.sampling` of a Basalt model's pack.
///
/// # Errors
///
/// The Python's `argparse` text for a sampling value, a slot count, a budget or an answer room
/// the model's words give badly - the re-parse of the merged words `serve/config.py` runs, which
/// [`flowtilla_config::sampling::check_launch_values`] ports. The merge refuses those before a
/// `ModelSettings` exists, so this is the guard for a settings pair built another way - and the
/// pack's own bad value, which [`flowtilla_config::sampling::sampling_defaults_from_config`]
/// answers as the start-up refusal. A value Python takes and the engine's types cannot carry is refused
/// too, naming the flag and the value (a declared `rust_differs`): an answer room, a budget or a loop
/// guard above `u32`, a seed above `i64`.
pub fn chat_defaults(
    model: &ModelSettings,
    pack_sampling: Option<&Map<String, Value>>,
) -> Result<ChatDefaults, String> {
    sampling::check_launch_values(&model.argv)?;
    let merged = sampling_defaults_map(model, pack_sampling)?;
    // rust_differs: Python takes a seed in -2**63 <= seed < 2**64 (`serve/config.py:540`); the engine's
    // typed `Sampling.seed` is an `i64`, so a seed above it is refused, never dropped.
    if let Some(seed) = merged
        .get("seed")
        .and_then(Value::as_u64)
        .filter(|n| i64::try_from(*n).is_err())
    {
        return Err(format!(
            "seed {seed}: a seed above {} cannot be carried (rust_differs: Python takes any seed below 2**64)",
            i64::MAX
        ));
    }
    Ok(ChatDefaults {
        reasoning_effort: effort_of(model)?,
        reasoning_budget_tokens: budget_tokens(model)?,
        sampling: sampling_from_map(&merged),
        grammar: grammar_on(model),
        answer_room: answer_room_of(model.answer_room())?,
        thinking_loop_tokens: thinking_loop_tokens(model)?,
    })
}

/// The `/props` sampling params of a model's merged sampling defaults
/// (`basalt @ 0db0a4faa, serve/handler.py:962-966`): the nine sampling keys the props route
/// reports, two of them renamed the way the engine names them (`repetition_penalty` ->
/// `repeat_penalty`, `penalty_last_n` -> `repeat_last_n`), and `n_predict` -1 - the props
/// answer carries no generation length of its own.
///
/// The keys stand in the order `defaults` carries them, because that is the order the route's
/// own comprehension walks (`serve/handler.py:963`: `for k, v in svc.sampling_defaults.items()`),
/// and Python writes the body with `json.dumps` and no `sort_keys` (`serve/handler.py:439`):
/// the body's key order IS the merged dict's insertion order. `defaults` is the ordered map
/// [`sampling_defaults_map`] answers, so the filter keeps that order and appends `n_predict`
/// last.
#[must_use]
pub fn sampling_params(defaults: &Map<String, Value>) -> Map<String, Value> {
    let mut out: Map<String, Value> = Map::new();
    for (name, value) in defaults {
        let Some(name) = prop_name(name) else {
            continue;
        };
        out.insert(name, value.clone());
    }
    out.insert("n_predict".to_owned(), Value::from(-1_i64));
    out
}

/// The `/props` name of a sampling key, or `None` for a key the route does not report. The two
/// renames are `serve/handler.py` 962's `names` table; the nine kept keys are its filter.
fn prop_name(name: &str) -> Option<String> {
    let renamed = match name {
        "repetition_penalty" => "repeat_penalty",
        "penalty_last_n" => "repeat_last_n",
        "temperature" | "top_p" | "top_k" | "min_p" | "seed" | "presence_penalty" | "frequency_penalty" => name,
        _ => return None,
    };
    Some(renamed.to_owned())
}

/// The merged sampling defaults as Python's `sampling_defaults` dict, in ITS insertion order
/// (`serve/server.py:440`: `{**sampling_defaults_from_config(cfg), **a.sampling_launch}`). The
/// pack's keys come first in the pack map's own order; each launch key overrides IN PLACE - a
/// key the pack named keeps the pack's position with the launch's value - and a key the pack did
/// not name is appended, in `SAMPLING_KEYS` order, which [`ModelSettings::sampling_launch`]
/// already answers them in (`serve/config.py:416`). `serde_json`'s `preserve_order` is on in this
/// crate, so the [`Map`] keeps that insertion order.
///
/// # Errors
///
/// The start-up refusal for a pack value `SAMPLING_KEYS`' range does not hold
/// (`serve/config.py:607-628`: a bad pack value refuses to start).
pub fn sampling_defaults_map(
    model: &ModelSettings,
    pack_sampling: Option<&Map<String, Value>>,
) -> Result<Map<String, Value>, String> {
    let mut out: Map<String, Value> = Map::new();
    for (name, value) in pack_defaults(pack_sampling)? {
        out.insert(name, value_to_json(value));
    }
    for (name, value) in model.sampling_launch() {
        out.insert(name.to_owned(), value_to_json(value));
    }
    Ok(out)
}

/// A [`SamplingValue`] as the JSON value the merged dict carries: a whole number stands as an
/// integer, a decimal as a float, a `Flag` as a bool - the way Python's `json.dumps` writes the
/// `int` and `float` `SAMPLING_KEYS` produces.
fn value_to_json(value: SamplingValue) -> Value {
    match value {
        SamplingValue::Whole(n) => {
            if let Ok(i) = i64::try_from(n) {
                Value::Number(serde_json::Number::from(i))
            } else if let Ok(u) = u64::try_from(n) {
                Value::Number(serde_json::Number::from(u))
            } else {
                // Unreachable: the config's range check (`serve/config.py:540`) bounds a seed to
                // -2**63 <= seed < 2**64, so every whole number that got this far fits i64 or u64.
                Value::Number(serde_json::Number::from(i64::MAX))
            }
        }
        SamplingValue::Decimal(f) => number(f),
        SamplingValue::Flag(on) => Value::Bool(on),
    }
}

/// A sampling number as JSON. Every value that got this far is finite - the check that let it
/// in is `SAMPLING_KEYS`' `ok` lambda (`serve/config.py:530-551`) - so a non-finite one would
/// stand as `null` rather than panic.
fn number(value: f64) -> Value {
    serde_json::Number::from_f64(value).map_or(Value::Null, Value::Number)
}

/// The pack's own sampling metadata as the merge's first side: the GGUF `general.sampling.*`
/// keys `serve/engine/modelfile.py` 56-59 collects into `cfg["sampling"]`, wrapped as the
/// `{"sampling": ...}` block [`flowtilla_config::sampling::sampling_defaults_from_config`]
/// reads. `None` - a pack whose metadata names no sampling key - leaves the launch flags the
/// whole answer.
///
/// # Errors
///
/// The start-up refusal for a pack value `SAMPLING_KEYS`' range does not hold
/// (`serve/config.py:607-628`: a bad pack value refuses to start).
fn pack_defaults(pack_sampling: Option<&Map<String, Value>>) -> Result<Vec<(String, SamplingValue)>, String> {
    let Some(pack) = pack_sampling else {
        return Ok(Vec::new());
    };
    let mut cfg: Map<String, Value> = Map::new();
    cfg.insert("sampling".to_owned(), Value::Object(Map::clone(pack)));
    let pairs = sampling::sampling_defaults_from_config(&Value::Object(cfg))?;
    Ok(pairs
        .into_iter()
        .map(|(name, default)| (name, sampled(default)))
        .collect())
}

/// A [`ModelDefault`] as the value the merge carries: a `SAMPLING_KEYS` field's own, or
/// `experimental_speed_projection`'s bool - the one key the pack's block can name that is not
/// a number.
fn sampled(default: ModelDefault) -> SamplingValue {
    match default {
        ModelDefault::Sampled(value) => value,
        ModelDefault::Projection(on) => SamplingValue::Flag(on),
    }
}

/// The merged sampling dict as [`Sampling`]: the fields the engine knows by name
/// (`serve/config.py:530-551`'s `SAMPLING_KEYS` past the common ones), and every other key -
/// the horde samplers, `relaxed_drafting`, the speed projection - carried as given by
/// [`Sampling::extra`], never dropped. The map is [`sampling_defaults_map`]'s, so the engine
/// reads the same keys and values the `/props` route reports, in the same order.
fn sampling_from_map(map: &Map<String, Value>) -> Sampling {
    let mut sampling = Sampling::default();
    let mut extra: BTreeMap<String, SamplingValue> = BTreeMap::new();
    for (name, value) in map {
        match name.as_str() {
            "temperature" => sampling.temperature = value.as_f64(),
            "top_p" => sampling.top_p = value.as_f64(),
            "min_p" => sampling.min_p = value.as_f64(),
            "presence_penalty" => sampling.presence_penalty = value.as_f64(),
            "frequency_penalty" => sampling.frequency_penalty = value.as_f64(),
            "repetition_penalty" => sampling.repeat_penalty = value.as_f64(),
            "top_k" => sampling.top_k = value.as_i64(),
            "penalty_last_n" => sampling.penalty_last_n = value.as_i64(),
            "seed" => sampling.seed = value.as_i64(),
            other => {
                extra.insert(other.to_owned(), json_to_sampling_value(value));
            }
        }
    }
    sampling.extra = extra;
    sampling
}

/// A JSON value of the merged dict back as a [`SamplingValue`], for the keys [`Sampling`] names
/// no field for: a number stands as whole when it is one and as a decimal when it is not, a bool
/// as a `Flag`.
fn json_to_sampling_value(value: &Value) -> SamplingValue {
    match value {
        Value::Number(n) => n.as_i64().map_or_else(
            || SamplingValue::Decimal(n.as_f64().unwrap_or(0.0)),
            |i| SamplingValue::Whole(i128::from(i)),
        ),
        Value::Bool(on) => SamplingValue::Flag(*on),
        Value::Null | Value::String(_) | Value::Array(_) | Value::Object(_) => SamplingValue::Decimal(0.0),
    }
}

/// The default reasoning effort: EVERY `--reasoning-effort` word is lower-cased and checked, as argparse checks each
/// occurrence (`serve/config.py:857`: `type=str.lower, choices=(...)`), and the last one stands.
fn effort_of(model: &ModelSettings) -> Result<Option<String>, String> {
    let mut last = None;
    for word in model.values("--reasoning-effort") {
        let lowered = word.to_lowercase();
        if !REASONING_EFFORTS.contains(&lowered.as_str()) {
            return Err(format!(
                "argument --reasoning-effort: invalid choice: '{lowered}' (choose from {})",
                REASONING_EFFORTS.join(", ")
            ));
        }
        last = Some(lowered);
    }
    Ok(last)
}

/// Whether the server's grammar switch is on for a model's merged words: the last `--grammar`
/// against the last `--no-grammar`, whichever stands later winning, and on when neither word
/// is there. The reading `main.rs`'s `grammar_on` gives (`argparse`'s `BooleanOptionalAction`
/// keeps the last of the pair, `basalt @ 0db0a4faa, serve/config.py:33` `GRAMMAR_DEFAULT`:
/// grammar on by default); this build repeats it here because `main.rs` is the binary's own
/// and the library cannot call into it.
fn grammar_on(model: &ModelSettings) -> bool {
    let yes = model.argv.iter().rposition(|w| w == "--grammar");
    let no = model.argv.iter().rposition(|w| w == "--no-grammar");
    match (yes, no) {
        (Some(yes), Some(no)) => yes > no,
        (Some(_) | None, None) => true,
        (None, Some(_)) => false,
    }
}

/// The answer room the chat defaults carry (`--answer-room`,
/// `basalt @ 0db0a4faa, serve/config.py:867`, read off the merged settings by
/// `serve/server.py:510`): `auto` leaves the reserve to the cap, a whole number fixes it. A
/// number past `u32` is REFUSED, naming the flag and the value (`rust_differs`: Python takes any
/// whole number >= 0, `serve/config.py:696-704`; the engine's field is a `u32`).
fn answer_room_of(room: SettingAnswerRoom) -> Result<AnswerRoom, String> {
    match room {
        SettingAnswerRoom::Auto => Ok(AnswerRoom::Auto),
        SettingAnswerRoom::Tokens(n) => u32::try_from(n).map(AnswerRoom::Fixed).map_err(|_| {
            format!(
                "--answer-room {n}: a fixed answer room above {} tokens cannot be carried (rust_differs: Python takes any whole number)",
                u32::MAX
            )
        }),
    }
}

/// The thinking-loop guard (`--thinking-loop-tokens`, default 256, 0 never:
/// `basalt @ 0db0a4faa, serve/config.py:864`, carried by `serve/server.py:512`), read the way
/// `main.rs`'s `kit_settings` reads it - the merged words' last value, the default when the
/// flag is not there. The merge refused a value that is not a whole number >= 0
/// (`flowtilla_config::sampling::budget_count`); one above `u32` is REFUSED, naming the flag and
/// the value (`rust_differs`: Python takes any whole number; the engine's field is a `u32`).
fn thinking_loop_tokens(model: &ModelSettings) -> Result<u32, String> {
    let Some(text) = model.get("--thinking-loop-tokens") else {
        return Ok(DEFAULT_THINKING_LOOP_TOKENS);
    };
    let n = sampling::budget_count(text)?;
    u32::try_from(n).map_err(|_| {
        format!(
            "--thinking-loop-tokens {n}: a loop guard above {} tokens cannot be carried (rust_differs: Python takes any whole number)",
            u32::MAX
        )
    })
}

/// The default thinking budget (`--reasoning-budget-tokens`,
/// `basalt @ 0db0a4faa, serve/config.py:851`, carried by `serve/server.py:509`:
/// `a.reasoning_budget_tokens or 0`). 0 is none, so it leaves the default out; a budget past
/// `u32` is REFUSED, naming the flag and the value (`rust_differs`: [`ChatDefaults`]' field is the
/// engine's `u32`, Python takes any whole number).
fn budget_tokens(model: &ModelSettings) -> Result<Option<u32>, String> {
    match model.reasoning_budget_tokens() {
        None | Some(0) => Ok(None),
        Some(n) => u32::try_from(n).map(Some).map_err(|_| {
            format!(
                "--reasoning-budget-tokens {n}: a budget above {} tokens cannot be carried (rust_differs: Python takes any whole number)",
                u32::MAX
            )
        }),
    }
}

/// The words the registration pass gives up with, verbatim from
/// `serve/server.py:802, 851 @ basalt 0db0a4faa`: the last one is what
/// `give_up` aborts with when it was given nothing to say, and the first two
/// are the reasons `register` hands it when no model survived its checks.
pub const NO_MODEL_PASSED: &str = "no model passed its checks";
/// The reason a crash inside the check pass is given up with
/// (`serve/server.py:848-851 @ basalt 0db0a4faa`).
pub const CHECKS_CRASHED: &str = "the model checks crashed";
/// The reason `give_up` aborts with when it was given nothing to say
/// (`serve/server.py:846 @ basalt 0db0a4faa`: `registry.abort(why or "start
/// failed")`).
pub const START_FAILED: &str = "start failed";

/// One configured model's slot: the id `/v1/models` lists, the model file's
/// name, and the configured context (`flowtilla_router::api::SlotEntry`).
///
/// Python: `serve/server.py:681-684 @ basalt 0db0a4faa`, the list
/// comprehension `serve()` builds the registry from, in the config's order:
///
/// ```text
/// registry = Registry([(m.alias or (Path(m.model).name if m.model else "basalt"),
///                       Path(m.model).name if m.model else "basalt",
///                       int(flag_value(cli_engine, "--max-context")
///                           or flag_value(file_engine, "--max-context") or 0))
///                      for m, _, file_engine, cli_engine in settings])
/// ```
///
/// The three readings of the formula, each where the Python's own truth test
/// puts it:
///
/// - the NAME is the `--alias` when there is one, else the model file's name,
///   else `"basalt"`. An empty alias is the Python's falsy `""` and falls
///   through; a whitespace one is truthy there and stands as written here, so
///   nothing is trimmed. The model file's name is `Path(m.model).name`, the
///   last component of the path - `Path::file_name`, which reads a `/`
///   separator on every platform, so the Python's own `C:/m/...` case names
///   `DeepSeek.gguf` here too. A path whose last component is empty is the
///   Python's `Path("/").name == ""`; [`flowtilla_config::schema`]'s loader
///   refuses an empty `model` and `model_file_problems` refuses a model file
///   that is a directory, so neither reaches this, and a `None` file name
///   reads as no model at all - `"basalt"`.
/// - the FILE is the same last component, `None`/empty standing for `"basalt"`
///   exactly as the name's does.
/// - the CONTEXT is `--max-context` off the command line's engine words first
///   and the file's engine words after (`cli_engine or file_engine`, the two
///   `parse_settings` hands the settings row at `serve/config.py:404`), 0 when
///   neither gives one. The Python's `int()` raises on a word that is not a
///   whole number; here one that does not parse reads as 0, the same as no word
///   at all, and a negative one cannot stand in a `u64` and reads as 0 too.
///
/// Pinned by `crates/flowtilla-server/tests/registry_pass_config.rs` against
/// `tests/data/registry_pass/goldens.json`, written by
/// `tools/registry_pass_fixtures.py` from the real reference tree.
#[must_use]
pub fn slot_entries(settings: &[ModelSettings]) -> Vec<flowtilla_router::api::SlotEntry> {
    settings
        .iter()
        .map(|model| {
            let file = model_file_name(model);
            let name = model
                .alias()
                .filter(|alias| !alias.is_empty())
                .map_or_else(|| file.clone(), str::to_owned);
            flowtilla_router::api::SlotEntry::new(name, file, max_context_of(model))
        })
        .collect()
}

/// The `"basalt"` a model with no model file names its slot after
/// (`serve/server.py:682 @ basalt 0db0a4faa`).
const BASALT_SLOT_NAME: &str = "basalt";

/// The model file's name: `Path(m.model).name`, and `"basalt"` with no model
/// file at all (`serve/server.py:682 @ basalt 0db0a4faa`).
fn model_file_name(model: &ModelSettings) -> String {
    model
        .path
        .as_deref()
        .filter(|path| !path.is_empty())
        .map(Path::new)
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .unwrap_or(BASALT_SLOT_NAME)
        .to_owned()
}

/// One model's configured context: `--max-context` off the command line's
/// engine words, then the file's, then 0 (`serve/server.py:683 @ basalt
/// 0db0a4faa`). Python's `int(a or b or 0)`: an EMPTY word is falsy and falls
/// through to the next side, so an empty (or all-whitespace) word is skipped at
/// each step before parsing.
fn max_context_of(model: &ModelSettings) -> u64 {
    let cli_word =
        flowtilla_config::schema::flag_value(&model.cli_words, "--max-context").filter(|word| !word.trim().is_empty());
    let file_word =
        flowtilla_config::schema::flag_value(&model.file_words, "--max-context").filter(|word| !word.trim().is_empty());
    cli_word
        .or(file_word)
        .and_then(|word| word.parse::<u64>().ok())
        .unwrap_or(0)
}

/// One refused model's stderr line (`serve/server.py:838-841 @ basalt
/// 0db0a4faa`): `refuse` names the SLOT - the name `/v1/models` lists, which
/// after a `ready` is the Service's own model name - and carries the reason
/// the check gave. The `[server] ` prefix is the Python's; this build's
/// console lines are `tracing` events (`docs/design.md` line 87), so the
/// caller logs this text and the subscriber's own prefix stands in front.
#[must_use]
pub fn refuse_line(name: &str, why: &str) -> String {
    format!("[server] error: model '{name}': {why}")
}

/// A failed start's stderr line (`serve/server.py:843-846 @ basalt 0db0a4faa`):
/// `give_up` says the reason only when it was given one - an empty reason is
/// the `fail()`-already-printed path, which says nothing more - and aborts
/// with [`START_FAILED`] when it had none.
#[must_use]
pub fn give_up_line(why: &str) -> String {
    format!("[server] error: {why}")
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

    #[test]
    fn audio_max_default_minimum_and_given() {
        assert_eq!(start(&[]).expect("no word parses").audio_max, 100 * 1_048_576);
        let err = refused(&["--audio-max-mib", "0"]);
        assert_eq!(err, "--audio-max-mib 0 must be at least 1");
        assert_eq!(
            start(&["--audio-max-mib", "2"]).expect("2 MiB parses").audio_max,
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

    // `card-share` is off by default and passes through to both
    // `ServerConfig` and the router's `Config` when flagged; the reserve
    // defaults to 1024 and takes the config file's `--vram-reserve-mib`.
    #[test]
    fn card_share_flag_and_reserve_reach_the_configs() {
        assert!(!start(&[]).expect("no word parses").card_share);
        let cfg = start(&["--card-share", "--co-resident"]).expect("both flags parse");
        assert!(cfg.card_share, "--card-share must reach ServerConfig");

        let (_cli, settings) = file_settings(&[], &plain_model(), "lc5-card_share_default.json");
        let router = router_config(&settings);
        assert!(!router.card_share, "card-share is off by default");
        assert_eq!(router.card_share_reserve_mib, 1024, "no reserve word: 1024");

        let (_cli, settings) = file_settings(
            &["--card-share", "--co-resident"],
            &plain_model(),
            "lc5-card_share_cli.json",
        );
        let router = router_config(&settings);
        assert!(router.card_share, "--card-share must reach the router Config");
        assert_eq!(router.card_share_reserve_mib, 1024, "still no reserve word: 1024");

        let file = serde_json::json!({
            "version": 2,
            "models": [{"model": "m.basalt"}],
            "engine": {"vram-reserve-mib": 3772}
        });
        let (_cli, settings) = file_settings(&[], &file, "lc5-card_share_reserve_file.json");
        assert_eq!(
            router_config(&settings).card_share_reserve_mib,
            3772,
            "\"engine\": {{\"vram-reserve-mib\": 3772}} must reach the router Config"
        );
    }

    // `--card-share` without `--co-resident` is a refused start; with both
    // it is accepted.
    #[test]
    fn card_share_without_co_resident_is_refused() {
        assert_eq!(
            refused(&["--card-share"]),
            "--card-share needs --co-resident (docs/card-share-design.md)"
        );
        start(&["--card-share", "--co-resident"]).expect("both flags together start");
    }

    #[test]
    fn services_without_co_resident_is_refused() {
        assert_eq!(
            refused(&["--services"]),
            "--services needs --co-resident (P6.10 slice 2a)"
        );
        start(&["--services", "--co-resident"]).expect("services with co-resident start");
    }

    // `--co-resident` passes through to `ServerConfig`.
    #[test]
    fn co_resident_flag_passes() {
        assert!(!start(&[]).expect("no word parses").co_resident);
        assert!(start(&["--co-resident"]).expect("the flag parses").co_resident);
    }

    /// The `Cli` and the first model's merged `ModelSettings` behind a config
    /// file, built the way `flowtilla-config`'s own tests build a `ConfigFile`
    /// with a `"server"` section
    /// (`tests/parity_sweep3.rs::test_the_config_file_sets_it`): the JSON
    /// written under `logs/tmp/`, one file per test like the key files above,
    /// read back through `load_config_file`, then merged over the command line
    /// exactly like `main.rs` does.
    fn file_settings(
        words: &[&str],
        file: &serde_json::Value,
        name: &str,
    ) -> (flowtilla_config::cli::Cli, ModelSettings) {
        let given: Vec<String> = words.iter().map(|w| (*w).to_owned()).collect();
        let cli = flowtilla_config::cli::parse_server_cli(&given).expect("the words parse");
        let path = key_dir().join(name);
        std::fs::write(&path, file.to_string()).expect("the config writes");
        let loaded = flowtilla_config::schema::load_config_file(&path).expect("the config loads");
        let settings = flowtilla_config::cli::model_settings(&loaded, &cli)
            .expect("the settings merge")
            .into_iter()
            .next()
            .expect("the file leaves its one model");
        (cli, settings)
    }

    /// A `"server"` section with the two settings the router's books read, and
    /// a command line that gives neither flag.
    fn server_section() -> serde_json::Value {
        serde_json::json!({
            "version": 2,
            "models": [{"model": "m.basalt"}],
            "server": {"co-resident": true, "outside-mib": 1234}
        })
    }

    // The request monitor is on by default; `--no-monitor` and the config
    // file's `"server": {"monitor": false}` both turn it off, and
    // `--no-monitor` wins over a file that leaves it on.
    #[test]
    fn monitor_is_on_by_default_and_no_monitor_turns_it_off() {
        assert!(
            start(&[]).expect("no word parses").monitor,
            "the monitor is on by default"
        );
        assert!(
            !start(&["--no-monitor"]).expect("the flag parses").monitor,
            "--no-monitor turns the monitor off"
        );
        let off = serde_json::json!({
            "version": 2,
            "models": [{"model": "m.basalt"}],
            "server": {"monitor": false}
        });
        let (cli, settings) = file_settings(&[], &off, "lc5-monitor_file_false.json");
        let cfg = server_config(&cli, &settings).expect("the file makes a server config");
        assert!(!cfg.monitor, "\"server\": {{\"monitor\": false}} turns the monitor off");
        let on = serde_json::json!({
            "version": 2,
            "models": [{"model": "m.basalt"}],
            "server": {"monitor": true}
        });
        let (cli, settings) = file_settings(&["--no-monitor"], &on, "lc5-monitor_cli_wins.json");
        let cfg = server_config(&cli, &settings).expect("the merged settings make a server config");
        assert!(!cfg.monitor, "--no-monitor wins over \"server\": {{\"monitor\": true}}");
    }

    // Python `serve/server.py:606 @ basalt 0db0a4faa`: the server's settings
    // are `a = settings[0][0]`, the first model's merged settings - config
    // file plus command line - so a `"server": {"co-resident": true}` in the
    // file reaches `ServerConfig` without the flag on the command line.
    #[test]
    fn the_server_section_reaches_the_server_config() {
        let (cli, settings) = file_settings(&[], &server_section(), "lc5-server_section_server_config.json");
        let cfg = server_config(&cli, &settings).expect("the merged settings make a server config");
        assert!(
            cfg.co_resident,
            "\"server\": {{\"co-resident\": true}} must reach ServerConfig"
        );
    }

    // The same `a` feeds the router's books (`serve/server.py:686-687
    // @ basalt 0db0a4faa`): both settings must reach the router's `Config`
    // from the merged settings, not from the command line alone.
    #[test]
    fn the_server_section_reaches_the_router_config() {
        let (_cli, settings) = file_settings(&[], &server_section(), "lc5-server_section_router_config.json");
        let router = router_config(&settings);
        assert!(
            router.co_resident,
            "\"server\": {{\"co-resident\": true}} must reach the router Config"
        );
        assert_eq!(
            router.outside_mib, 1234,
            "\"server\": {{\"outside-mib\": 1234}} must reach the router Config"
        );
    }

    // The command line still wins over the file for both (`parse_server_args`
    // merges with the command line's words last).
    #[test]
    fn the_command_line_still_wins_over_the_server_section() {
        let (_cli, settings) = file_settings(
            &["--outside-mib", "7"],
            &server_section(),
            "lc5-server_section_cli_win.json",
        );
        let router = router_config(&settings);
        assert!(router.co_resident, "the file's co-resident stands without a --no- form");
        assert_eq!(
            router.outside_mib, 7,
            "the command line's --outside-mib wins over the file's"
        );
    }

    // A negative `--outside-mib` is a refused start, on the command line and
    // from the `"server"` section alike: clamping it to the router `Config`'s
    // 0 would turn the outside-process detection OFF, while the Python's
    // negative value keeps it ON with every outside process counting
    // (`serve/router.py:451-454 @ basalt 0db0a4faa`) - the opposite.
    #[test]
    fn negative_outside_mib_is_refused() {
        let want = concat!(
            "--outside-mib must be >= 0; Python's negative ",
            "'every outside process counts' form is not supported yet"
        );
        assert_eq!(refused(&["--outside-mib", "-1"]), want);
        let given = serde_json::json!({
            "version": 2,
            "models": [{"model": "m.basalt"}],
            "server": {"outside-mib": -1}
        });
        let (cli, settings) = file_settings(&[], &given, "lc5-negative_outside_mib_file.json");
        match server_config(&cli, &settings) {
            Err(err) => assert_eq!(err, want, "\"server\": {{\"outside-mib\": -1}}"),
            Ok(_) => panic!("\"server\": {{\"outside-mib\": -1}} must be refused"),
        }
    }

    // X2 (integrator's DeepSeek re-check): the first model's `a` is one parse
    // of `server_argv + entry.argv + cli` (`serve/config.py:390`, parsing the
    // file's words with the command line's behind them at
    // `serve/config.py:413-414`: the command line over the entry, the entry
    // over the `"server"` section) - but the entry's rung of that precedence
    // is pinned UNREACHABLE here with the loader's own refusal (red first:
    // the three files below did not load at all): `outside-mib` and
    // `co-resident` are server options, not `MODEL_OPTIONS`
    // (`serve/config.py:26-30`), and a model entry refuses a server option
    // (`serve/config.py:338-339`, `schema.rs:865` - the refusal
    // `flowtilla-config`'s parity test pins at `tests/every_option.rs:331`).
    // No config file can give an entry these two flags, so `entry.argv`
    // carries neither and `server_argv` + CLI is the full merge
    // [`router_config`] and [`server_config`] read.

    // An entry's `"outside-mib"` - either sign - and `"co-resident"` are
    // refused by the loader before anything reads them: the negative form
    // never reaches [`reject_negative_outside_mib`] from an entry either.
    #[test]
    fn the_entry_level_server_options_are_refused_before_the_merge() {
        for (key, value, name) in [
            (
                "outside-mib",
                serde_json::json!(512),
                "lc5-entry_level_outside_mib.json",
            ),
            (
                "outside-mib",
                serde_json::json!(-1),
                "lc5-entry_level_negative_outside_mib.json",
            ),
            (
                "co-resident",
                serde_json::json!(true),
                "lc5-entry_level_co_resident.json",
            ),
        ] {
            let given = serde_json::json!({
                "version": 2,
                "models": [{ "model": "m.basalt", (key): value }]
            });
            let path = key_dir().join(name);
            std::fs::write(&path, given.to_string()).expect("the config writes");
            let err = flowtilla_config::schema::load_config_file(&path)
                .expect_err("an entry-level server option must be refused");
            assert!(err.contains("models[0]"), "{name}: {err}");
            assert!(
                err.contains("a server option, set it under \"server\""),
                "{name}: {err}"
            );
        }
    }

    // End to end through one loading file: the command line gives both flags
    // and they reach the router's books off the `server_argv` + CLI parse,
    // the same words `serve/config.py:413-414` merges with the command line
    // last.
    #[test]
    fn the_merged_words_feed_the_router_config() {
        let given = serde_json::json!({
            "version": 2,
            "models": [{"model": "m.basalt"}]
        });
        let (_cli, settings) = file_settings(
            &["--outside-mib", "9", "--co-resident"],
            &given,
            "lc5-merged_words_router_config.json",
        );
        let router = router_config(&settings);
        assert_eq!(
            router.outside_mib, 9,
            "the command line's --outside-mib must reach the router through the merged words"
        );
        assert!(
            router.co_resident,
            "the command line's --co-resident must reach the router through the merged words"
        );
    }

    // L3 (prep 2, lane E): Python's `int(a or b or 0)`
    // (`serve/server.py:683`) - an EMPTY `--max-context` word is falsy and
    // falls through to the file's, a real command-line word wins over the
    // file's, and neither side gives one reads 0.
    #[test]
    fn an_empty_max_context_word_falls_through_to_the_file() {
        let with_context = serde_json::json!({
            "version": 2,
            "models": [{"model": "m.basalt", "max-context": "4096"}]
        });
        let (_cli, settings) = file_settings(
            &["--max-context", ""],
            &with_context,
            "lc5-max_context_empty_cli_word.json",
        );
        assert_eq!(
            max_context_of(&settings),
            4096,
            "the command line's empty --max-context word must fall through to the file's 4096"
        );
        let (_cli, settings) = file_settings(
            &["--max-context", "8192"],
            &with_context,
            "lc5-max_context_cli_wins.json",
        );
        assert_eq!(
            max_context_of(&settings),
            8192,
            "the command line's --max-context must win over the file's 4096"
        );
        let without_context = serde_json::json!({
            "version": 2,
            "models": [{"model": "m.basalt"}]
        });
        let (_cli, settings) = file_settings(&[], &without_context, "lc5-max_context_neither.json");
        assert_eq!(max_context_of(&settings), 0, "no --max-context anywhere must give 0");
    }

    fn plain_model() -> serde_json::Value {
        serde_json::json!({
            "version": 2,
            "models": [{"model": "m.basalt"}]
        })
    }

    // CC1 sleep slice B: the idle options reach the router's `Config` off the
    // first model's MERGED words - the command line, the `"server"` section
    // and the entry's own key alike (`--idle-sleep`/`--idle-unload` are
    // `MODEL_OPTIONS`, `serve/config.py:27`, so an entry carries its own).
    #[test]
    fn idle_options_reach_the_router_config() {
        let seconds = std::time::Duration::from_secs;
        let (_cli, settings) = file_settings(
            &["--idle-sleep", "300", "--idle-unload", "60"],
            &plain_model(),
            "cc1-idle_cli.json",
        );
        let router = router_config(&settings);
        assert_eq!(
            router.idle_sleep,
            Some(seconds(300)),
            "--idle-sleep 300 on the command line"
        );
        assert_eq!(
            router.idle_unload,
            Some(seconds(60)),
            "--idle-unload 60 on the command line"
        );

        // The `"engine"` section carries it to the entry (a `MODEL_OPTION`;
        // the `"server"` section refuses model settings,
        // `serve/config.py:306-307`); 0 is the falsy off.
        let file = serde_json::json!({
            "version": 2,
            "models": [{"model": "m.basalt"}],
            "engine": {"idle-sleep": 120.5, "idle-unload": 0}
        });
        let (_cli, settings) = file_settings(&[], &file, "cc1-idle_engine_section.json");
        let router = router_config(&settings);
        assert_eq!(router.idle_sleep, Some(std::time::Duration::from_secs_f64(120.5)));
        assert_eq!(
            router.idle_unload, None,
            "0 is the Python's falsy off (`a.idle_sleep or 0`)"
        );

        let entry = serde_json::json!({
            "version": 2,
            "models": [{"model": "m.basalt", "idle-sleep": 45}]
        });
        let (_cli, settings) = file_settings(&[], &entry, "cc1-idle_entry_key.json");
        let router = router_config(&settings);
        assert_eq!(
            router.idle_sleep,
            Some(seconds(45)),
            "the entry's own \"idle-sleep\" key"
        );
        assert_eq!(router.idle_unload, None);

        // The command line wins over the file, and the file's `"server"`
        // section over nothing else (the merge's one precedence).
        let (_cli, settings) = file_settings(
            &["--idle-sleep", "900"],
            &serde_json::json!({
                "version": 2,
                "models": [{"model": "m.basalt"}],
                "engine": {"idle-sleep": 120}
            }),
            "cc1-idle_cli_wins.json",
        );
        assert_eq!(router_config(&settings).idle_sleep, Some(seconds(900)));
    }

    // A value that is not Python's `float` refuses the merge - the command
    // line at the CLI parse, the config file's words at the merge
    // (`check_idle_values`), with `argparse`'s own text
    // (`serve/config.py:816, 829`'s `type=float`).
    #[test]
    fn idle_bad_values_are_refused() {
        let want = "argument --idle-sleep: invalid float value: 'abc'";
        match flowtilla_config::cli::parse_server_cli(&["--idle-sleep".to_string(), "abc".to_string()]) {
            Err(err) => assert_eq!(err, want),
            Ok(_) => panic!("--idle-sleep abc must refuse"),
        }
        let file = serde_json::json!({
            "version": 2,
            "models": [{"model": "m.basalt", "idle-sleep": "abc"}]
        });
        let path = key_dir().join("cc1-idle_bad_entry.json");
        std::fs::write(&path, file.to_string()).expect("the config writes");
        let loaded = flowtilla_config::schema::load_config_file(&path).expect("the config loads");
        let cli = flowtilla_config::cli::parse_server_cli(&[]).expect("the empty command line");
        match flowtilla_config::cli::model_settings(&loaded, &cli) {
            Err(err) => assert_eq!(err, want, "the entry's bad \"idle-sleep\" refuses the merge"),
            Ok(_) => panic!("a non-float \"idle-sleep\" must refuse the merge"),
        }
    }

    // The start-up lines (CC1 sleep slice B): one line set per passed model -
    // the unload line first (`serve/server.py` L803), then the sleep announce
    // or the driver-unavailable warning (`serve/server.py` L804) - with the
    // shared-sleep line standing in for several models at the same time.
    #[test]
    fn idle_announce_lines() {
        let model = |name: Option<&str>, sleep: Option<f64>| IdleModel {
            name: name.map(str::to_string),
            idle_sleep: sleep,
            idle_unload: None,
            passed: true,
        };
        let info = |text: &str| IdleLine::Info(text.to_string());
        // One model: it names itself "model" (the Python's `name or 'model'`).
        assert_eq!(
            idle_announce(&[model(None, Some(300.0))], true),
            vec![info("model sleeps after 300 s idle")]
        );
        // Several at the SAME time: the shared line stands in for the
        // announces (`serve/server.py:753, 804`: `announce=not shared_sleep`).
        let shared = vec![model(Some("qwen"), Some(300.0)), model(Some("deepseek"), Some(300.0))];
        assert_eq!(idle_announce(&shared, true), vec![info("engine sleep=300s")]);
        // Two at 0 (the falsy off) are NOT a shared sleep (config.py:502's
        // `> 0`), and a 0 model says nothing at all.
        let zero = vec![model(Some("a"), Some(0.0)), model(Some("b"), None)];
        assert!(idle_announce(&zero, true).is_empty(), "0 and unset say nothing");
        // The driver unavailable: the warning in place of the announce, per
        // model that asked (`serve/service.py:968-972`), at the `warn` level.
        assert_eq!(
            idle_announce(&[model(None, Some(300.0))], false),
            vec![IdleLine::Warn(DRIVER_WARNING.to_string())]
        );
        // A refused model says nothing (`serve/server.py:788-790` refuses
        // before `start_idle_sleep`).
        let refused_model = IdleModel {
            name: Some("qwen".to_string()),
            idle_sleep: Some(300.0),
            idle_unload: None,
            passed: false,
        };
        assert!(
            idle_announce(&[refused_model], true).is_empty(),
            "a refused model says nothing"
        );
        // The `%g` figures (`serve/service.py:974`).
        assert_eq!(
            idle_announce(&[model(None, Some(0.25))], true),
            vec![info("model sleeps after 0.25 s idle")]
        );
        assert_eq!(
            idle_announce(&[model(None, Some(1200.0))], true),
            vec![info("model sleeps after 1200 s idle")]
        );
        // The shared line's membership is EVERY model's figure, as the
        // Python's `ok` list is built before the models are built
        // (`serve/server.py` L751-753): a failed model at the same time still
        // makes the pair shared, and the passed one then says nothing.
        let mut failed_shared = model(Some("deepseek"), Some(300.0));
        failed_shared.passed = false;
        assert_eq!(
            idle_announce(&[model(Some("qwen"), Some(300.0)), failed_shared], true),
            vec![info("engine sleep=300s")]
        );
    }

    // The idle-unload announce (the review's MEDIUM): the Python's plain
    // float str - `f"{self.idle_unload_s}"`, `serve/service.py` L1024: 300.0
    // prints "300.0", NOT %g's "300" - first in the model's pair
    // (`serve/server.py` L803-804), with no capability check (unloading needs
    // no driver, `serve/service.py` L1021-1024).
    #[test]
    fn idle_unload_announce_lines() {
        let info = |text: &str| IdleLine::Info(text.to_string());
        let model = |sleep: Option<f64>, unload: Option<f64>| IdleModel {
            name: None,
            idle_sleep: sleep,
            idle_unload: unload,
            passed: true,
        };
        assert_eq!(
            idle_announce(&[model(None, Some(300.0))], true),
            vec![info("model unloads after 300.0 s idle")]
        );
        assert_eq!(
            idle_announce(&[model(None, Some(0.25))], true),
            vec![info("model unloads after 0.25 s idle")]
        );
        assert_eq!(
            idle_announce(&[model(None, Some(120.5))], true),
            vec![info("model unloads after 120.5 s idle")]
        );
        // The unload line comes FIRST, then the sleep announce (the Python's
        // start order, L803-804).
        assert_eq!(
            idle_announce(&[model(Some(600.0), Some(300.0))], true),
            vec![
                info("model unloads after 300.0 s idle"),
                info("model sleeps after 600 s idle")
            ]
        );
        // No capability check on the unload line: the driver warning stands
        // AFTER it, in the sleep's place.
        assert_eq!(
            idle_announce(&[model(Some(600.0), Some(300.0))], false),
            vec![
                info("model unloads after 300.0 s idle"),
                IdleLine::Warn(DRIVER_WARNING.to_string())
            ]
        );
        // 0 and unset say nothing (the Python's falsy `or 0`).
        assert!(
            idle_announce(&[model(None, Some(0.0))], true).is_empty(),
            "0 says nothing"
        );
        assert!(
            idle_announce(&[model(None, None)], true).is_empty(),
            "unset says nothing"
        );
    }

    // The differing-bounds warning (the review's MEDIUM): the router carries
    // one pair of bounds - the first model's - so models that set different
    // bounds are told so and their per-model timing lines stand refused
    // rather than promise bounds the runtime does not deliver.
    #[test]
    fn idle_differing_bounds_warn_and_suppress_timing_lines() {
        let warn = || IdleLine::Warn(DIFFER_WARNING.to_string());
        let model = |name: Option<&str>, sleep: Option<f64>, unload: Option<f64>| IdleModel {
            name: name.map(str::to_string),
            idle_sleep: sleep,
            idle_unload: unload,
            passed: true,
        };
        // The sleep bounds differ: the warning, and no timing line.
        let several = vec![
            model(Some("qwen"), Some(300.0), None),
            model(Some("deepseek"), Some(600.0), None),
        ];
        assert_eq!(idle_announce(&several, true), vec![warn()]);
        // The unload bounds differ while the sleep is shared: the shared line
        // stands (its own membership), the warning too, no timing line.
        let unload_differ = vec![
            model(Some("qwen"), Some(300.0), Some(60.0)),
            model(Some("deepseek"), Some(300.0), Some(120.0)),
        ];
        assert_eq!(
            idle_announce(&unload_differ, true),
            vec![IdleLine::Info("engine sleep=300s".to_string()), warn()]
        );
        // Set against unset differs; unset against 0 does not (both falsy).
        assert_eq!(
            idle_announce(&[model(None, Some(300.0), None), model(None, None, None)], true),
            vec![warn()]
        );
        assert!(
            idle_announce(&[model(None, Some(0.0), None), model(None, None, None)], true).is_empty(),
            "0 and unset are the same off"
        );
        // Several models at one time, all the same: no warning (the shared
        // line's own case).
        let same = vec![
            model(Some("a"), Some(300.0), None),
            model(Some("b"), Some(300.0), None),
            model(Some("c"), Some(300.0), None),
        ];
        assert_eq!(
            idle_announce(&same, true),
            vec![IdleLine::Info("engine sleep=300s".to_string())]
        );
    }

    // The bound figures a `--idle-sleep`/`--idle-unload` value maps to (the
    // review's HIGH: no panic on a finite huge float). Python's falsy 0 is
    // the check off; negative/NaN sleep every round; infinite AND finite-past-
    // the-range figures never idle (`elapsed < 1e20` is always true).
    #[test]
    fn idle_bound_figures() {
        let largest = std::time::Duration::from_secs(u64::MAX);
        assert_eq!(idle_bound(None), None);
        assert_eq!(idle_bound(Some(0.0)), None, "the Python's falsy 0");
        assert_eq!(idle_bound(Some(-0.0)), None);
        assert_eq!(idle_bound(Some(f64::NAN)), Some(std::time::Duration::ZERO));
        assert_eq!(idle_bound(Some(-5.0)), Some(std::time::Duration::ZERO));
        assert_eq!(idle_bound(Some(f64::INFINITY)), Some(largest));
        assert_eq!(
            idle_bound(Some(1e20)),
            Some(largest),
            "a finite huge float saturates, never panics"
        );
        assert_eq!(idle_bound(Some(2.0f64.powi(64))), Some(largest));
        assert_eq!(idle_bound(Some(0.25)), Some(std::time::Duration::from_secs_f64(0.25)));
        assert_eq!(
            idle_bound(Some(1200.0)),
            Some(std::time::Duration::from_secs_f64(1200.0))
        );
        assert_eq!(idle_bound(Some(120.5)), Some(std::time::Duration::from_secs_f64(120.5)));
        assert_eq!(idle_bound(Some(300.0)), Some(std::time::Duration::from_secs_f64(300.0)));
    }

    // The grace figures a `--replace-grace` value maps to (Phase 6 step 7):
    // unset and the falsy 0 are the check off; a positive finite number is the
    // bound. Negative/NaN/infinite are refused at start-up before this runs
    // (`reject_bad_replace_grace`), so this maps them to `None` (off).
    #[test]
    fn replace_grace_of_figures() {
        assert_eq!(replace_grace_of(None), None);
        assert_eq!(replace_grace_of(Some(0.0)), None, "0 is the check off");
        assert_eq!(replace_grace_of(Some(60.0)), Some(std::time::Duration::from_secs(60)));
        assert_eq!(replace_grace_of(Some(0.5)), Some(std::time::Duration::from_millis(500)));
        assert_eq!(
            replace_grace_of(Some(1e20)),
            None,
            "past the Duration range is off, never a panic"
        );
        assert_eq!(replace_grace_of(Some(f64::NAN)), None);
    }

    // A `--replace-grace` that is not a number of seconds, 0 or more is a
    // refused start, like the negative `--outside-mib`
    // (`negative_outside_mib_is_refused`).
    #[test]
    fn negative_replace_grace_is_refused() {
        let want = "--replace-grace must be a number of seconds, 0 or more";
        assert_eq!(refused(&["--replace-grace", "-1"]), want);
        assert_eq!(refused(&["--replace-grace", "nan"]), want);
        assert_eq!(refused(&["--replace-grace", "inf"]), want);
        assert_eq!(refused(&["--replace-grace", "1e20"]), want);
    }

    /// The router `Config` behind a command line alone (the empty config
    /// file's one model), as `start` builds it for `server_config`.
    fn router_from_words(words: &[&str]) -> flowtilla_router::api::Config {
        let given: Vec<String> = words.iter().map(|w| (*w).to_owned()).collect();
        let cli = flowtilla_config::cli::parse_server_cli(&given).expect("the words parse");
        let settings = flowtilla_config::cli::model_settings(&flowtilla_config::schema::ConfigFile::default(), &cli)
            .expect("the settings merge")
            .into_iter()
            .next()
            .expect("the empty file leaves the command line's one model");
        router_config(&settings)
    }

    // P6.5 step A: with neither swap option given the router carries the
    // ported rule and the default fairness of 3.
    #[test]
    fn swap_options_default() {
        let default = flowtilla_router::api::Config::default();
        assert!(!default.swap_fewest_tokens);
        assert_eq!(default.swap_fairness, 3);
        let router = router_from_words(&[]);
        assert!(!router.swap_fewest_tokens);
        assert_eq!(router.swap_fairness, 3);
    }

    #[test]
    fn replace_drain_reaches_router_config() {
        assert!(router_from_words(&["--replace-drain"]).replace_drain);
        assert!(!router_from_words(&[]).replace_drain);
        let given = serde_json::json!({
            "version": 2,
            "models": [{"model": "m.basalt"}],
            "server": {"replace-drain": true}
        });
        let (_cli, settings) = file_settings(&[], &given, "replace-drain-server-section.json");
        assert!(
            router_config(&settings).replace_drain,
            "the file key reaches the router"
        );
    }

    #[test]
    fn placed_holds_reaches_router_config() {
        assert!(router_from_words(&["--placed-holds"]).placed_holds);
        assert!(!router_from_words(&[]).placed_holds);
        let given = serde_json::json!({
            "version": 2,
            "models": [{"model": "m.basalt"}],
            "server": {"placed-holds": true}
        });
        let (_cli, settings) = file_settings(&[], &given, "placed-holds-server-section.json");
        assert!(router_config(&settings).placed_holds, "the file key reaches the router");
    }

    #[test]
    fn services_reaches_router_config() {
        assert!(router_from_words(&["--services"]).services);
        assert!(!router_from_words(&[]).services);
    }

    #[test]
    fn replace_drain_wait_reaches_router_config() {
        assert_eq!(
            router_from_words(&["--replace-drain-wait-s", "120"]).replace_drain_wait,
            std::time::Duration::from_secs(120)
        );
        assert_eq!(
            router_from_words(&[]).replace_drain_wait,
            std::time::Duration::from_secs(300),
            "absent gives the 300 s default"
        );
        let given = serde_json::json!({
            "version": 2,
            "models": [{"model": "m.basalt"}],
            "server": {"replace-drain-wait-s": 120}
        });
        let (_cli, settings) = file_settings(&[], &given, "replace-drain-wait-server-section.json");
        assert_eq!(
            router_config(&settings).replace_drain_wait,
            std::time::Duration::from_secs(120),
            "the file key reaches the router"
        );
    }

    #[test]
    fn replace_drain_wait_bad_values_are_refused() {
        for words in [
            vec!["--replace-drain-wait-s", "900"],
            vec!["--replace-drain-wait-s", "-1"],
            vec!["--replace-drain-wait-s", "nan"],
            vec!["--replace-drain-wait-s", "inf"],
        ] {
            let err = refused(&words);
            assert!(err.contains("--replace-drain-wait-s"), "{words:?}: {err}");
            assert!(err.contains("900"), "{words:?}: {err}");
        }
        assert_eq!(
            refused(&["--replace-drain-wait-s", "900"]),
            "--replace-drain-wait-s must be a number of seconds, 0 or more and under 900"
        );
        let err = flowtilla_config::cli::parse_server_cli(&["--replace-drain-wait-s".to_string(), "abc".to_string()])
            .expect_err("a non-number refuses at parse");
        assert!(err.contains("--replace-drain-wait-s"), "{err}");
        assert!(err.contains("invalid float value"), "{err}");
    }

    #[test]
    fn grow_evict_defaults() {
        let router = router_from_words(&[]);
        assert!(!router.grow_evict_idle);
        assert_eq!(router.grow_evict_idle_for, std::time::Duration::from_secs(120));
        assert_eq!(router.grow_evict_cooldown, std::time::Duration::from_secs(600));
    }

    #[test]
    fn grow_evict_cli_reaches_router_config() {
        let router = router_from_words(&[
            "--co-resident",
            "--replace-grace",
            "60",
            "--replace-drain",
            "--grow-evict-idle",
            "--grow-evict-idle-s",
            "600",
            "--grow-evict-cooldown-s",
            "30",
        ]);
        assert!(router.grow_evict_idle);
        assert_eq!(router.grow_evict_idle_for, std::time::Duration::from_secs(600));
        assert_eq!(router.grow_evict_cooldown, std::time::Duration::from_secs(30));
    }

    #[test]
    fn grow_evict_server_section_reaches_router_config() {
        let given = serde_json::json!({
            "version": 2,
            "models": [{"model": "m.basalt"}],
            "server": {
                "co-resident": true,
                "replace-grace": 60,
                "replace-drain": true,
                "grow-evict-idle": true,
                "grow-evict-idle-s": 600
            }
        });
        let (_cli, settings) = file_settings(&[], &given, "grow-evict-server-section.json");
        let router = router_config(&settings);
        assert!(router.grow_evict_idle);
        assert_eq!(router.grow_evict_idle_for, std::time::Duration::from_secs(600));
        assert_eq!(router.grow_evict_cooldown, std::time::Duration::from_secs(600));
    }

    #[test]
    fn grow_evict_bad_values_are_refused() {
        let needs = "--grow-evict-idle needs --replace-drain, --replace-grace above 0 and --co-resident";
        assert_eq!(
            refused(&["--grow-evict-idle", "--replace-grace", "60", "--co-resident"]),
            needs
        );
        assert_eq!(
            refused(&[
                "--grow-evict-idle",
                "--replace-drain",
                "--replace-grace",
                "0",
                "--co-resident",
            ]),
            needs
        );
        assert_eq!(
            refused(&["--grow-evict-idle", "--replace-drain", "--replace-grace", "60"]),
            needs
        );

        let idle = "--grow-evict-idle-s must be a number of seconds, above 0 and under 3600";
        for value in ["0", "-1", "3600", "nan", "inf"] {
            assert_eq!(refused(&["--grow-evict-idle-s", value]), idle);
        }
        let cooldown = "--grow-evict-cooldown-s must be a number of seconds, 0 or more and under 3600";
        for value in ["-1", "3600", "nan"] {
            assert_eq!(refused(&["--grow-evict-cooldown-s", value]), cooldown);
        }
    }

    #[test]
    fn swap_policy_fewest_tokens_reaches_router_config() {
        assert!(router_from_words(&["--swap-policy", "fewest-tokens"]).swap_fewest_tokens);
    }

    #[test]
    fn swap_policy_ported_reaches_router_config() {
        assert!(!router_from_words(&["--swap-policy", "ported"]).swap_fewest_tokens);
    }

    #[test]
    fn swap_fairness_reaches_router_config() {
        assert_eq!(router_from_words(&["--swap-fairness", "5"]).swap_fairness, 5);
        // Accepted with either policy (ignored under `ported`).
        let router = router_from_words(&["--swap-policy", "ported", "--swap-fairness", "5"]);
        assert!(!router.swap_fewest_tokens);
        assert_eq!(router.swap_fairness, 5);
    }

    #[test]
    fn swap_policy_bogus_is_refused() {
        let err = refused(&["--swap-policy", "bogus"]);
        assert!(err.contains("--swap-policy"), "{err}");
        assert!(err.contains("ported"), "{err}");
        assert!(err.contains("fewest-tokens"), "{err}");
    }

    #[test]
    fn swap_fairness_bad_values_are_refused() {
        for words in [
            vec!["--swap-fairness", "0"],
            vec!["--swap-fairness", "-1"],
            vec!["--swap-fairness", "2.5"],
            vec!["--swap-fairness", "abc"],
            vec!["--swap-fairness", "4294967296"],
        ] {
            let err = refused(&words);
            assert!(err.contains("--swap-fairness"), "{words:?}: {err}");
        }
    }

    // The `"server"` section carries both options to the router the same way
    // the command line does, and bad file values are refused at start-up.
    #[test]
    fn swap_options_from_server_section() {
        let given = serde_json::json!({
            "version": 2,
            "models": [{"model": "m.basalt"}],
            "server": {"swap-policy": "fewest-tokens", "swap-fairness": 5}
        });
        let (_cli, settings) = file_settings(&[], &given, "p65-swap_options_server_section.json");
        let router = router_config(&settings);
        assert!(router.swap_fewest_tokens);
        assert_eq!(router.swap_fairness, 5);

        let bogus = serde_json::json!({
            "version": 2,
            "models": [{"model": "m.basalt"}],
            "server": {"swap-policy": "bogus"}
        });
        let (cli, settings) = file_settings(&[], &bogus, "p65-swap_policy_bogus_file.json");
        match server_config(&cli, &settings) {
            Err(err) => {
                assert!(err.contains("--swap-policy"), "{err}");
                assert!(err.contains("fewest-tokens"), "{err}");
            }
            Ok(_) => panic!("a file \"swap-policy\": \"bogus\" must be refused"),
        }

        let fractional = serde_json::json!({
            "version": 2,
            "models": [{"model": "m.basalt"}],
            "server": {"swap-fairness": 2.5}
        });
        let (cli, settings) = file_settings(&[], &fractional, "p65-swap_fairness_fractional_file.json");
        match server_config(&cli, &settings) {
            Err(err) => assert!(err.contains("--swap-fairness"), "{err}"),
            Ok(_) => panic!("a file \"swap-fairness\": 2.5 must be refused"),
        }
    }
}
