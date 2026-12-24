//! Command-line argument parsing and its precedence over the config file
//! (`docs/plan.md` §3).
//!
//! The server's own options are parsed by `clap`; the unknown `--flags` pass
//! through to the engine as typed words, like `config.py`'s
//! `parse_known_args` + `split_engine_extras`.

use std::fmt::Write as _;

use clap::{CommandFactory, Parser};

use crate::placements;
use crate::sampling::{self, SamplingValue};
use crate::schema::{self, error, ConfigError, ConfigFile, ModelKind};

/// The server's own command-line options; a `--config` file names the same
/// options without the dashes.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Parser, Default)]
pub struct ServerArgs {
    /// the TCP port to listen on
    #[arg(long, default_value_t = 8080, allow_hyphen_values = true)]
    pub port: u16,
    /// the address to listen on: 127.0.0.1 = this PC only
    #[arg(long, default_value = "127.0.0.1", allow_hyphen_values = true)]
    pub host: String,
    /// the JSON file of server, engine and model settings
    #[arg(long, allow_hyphen_values = true)]
    pub config: Option<String>,
    /// let a model whose cards are all free load beside the loaded ones
    #[arg(long)]
    pub co_resident: bool,
    /// let two models share a card when their vram budgets fit; needs --co-resident
    #[arg(long)]
    pub card_share: bool,
    /// a process the router did not start holding more of this on a card takes it; 0 = off
    #[arg(long, default_value_t = 4096, allow_hyphen_values = true)]
    pub outside_mib: i64,
    /// MiB across which a switched-away model may park in RAM; 0 = off
    #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
    pub model_cache_mib: i64,
    /// MiB the router keeps free outside the models; 0 = off
    #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
    pub ram_reserve_mib: i64,
    /// the most requests that run at once
    #[arg(long, allow_hyphen_values = true)]
    pub max_running: Option<u32>,
    /// put the model to sleep after this many seconds without requests; 0 = off
    /// (Python `--idle-sleep`, `serve/config.py:829`: a float of seconds)
    #[arg(long, allow_hyphen_values = true)]
    pub idle_sleep: Option<f64>,
    /// unload the model after this many seconds without requests; 0 = off
    /// (Python `--idle-unload`, `serve/config.py:816`: a float of seconds)
    #[arg(long, allow_hyphen_values = true)]
    pub idle_unload: Option<f64>,
    /// drain a busy model to move it back to a preferred placement (needs --replace-grace; off by default)
    #[arg(long)]
    pub replace_drain: bool,
    /// let POST /v1/cards place work on a free or idle card the router chooses (off by default)
    #[arg(long)]
    pub placed_holds: bool,
    /// allow model entries with "kind": "embeddings" (router-started services, P6.10 slice 2a; off by default)
    #[arg(long)]
    pub services: bool,
    /// re-place a resident model on a more preferred placement once it has had no requests this many seconds; 0 = off
    #[arg(long, allow_hyphen_values = true)]
    pub replace_grace: Option<f64>,
    /// seconds a drain may hold a busy model's new turns before it gives up (default 300, under 900)
    #[arg(long, allow_hyphen_values = true)]
    pub replace_drain_wait_s: Option<f64>,
    /// evict an idle model to make room for a growing model (needs --replace-drain, --replace-grace above 0 and --co-resident)
    #[arg(long)]
    pub grow_evict_idle: bool,
    /// seconds idle before grow-eviction (default 120, under 3600)
    #[arg(long, allow_hyphen_values = true)]
    pub grow_evict_idle_s: Option<f64>,
    /// seconds after a shrink or swap during which no grow-evict starts (default 600, under 3600)
    #[arg(long, allow_hyphen_values = true)]
    pub grow_evict_cooldown_s: Option<f64>,
    /// the swap victim rule: "ported" (the default) or "fewest-tokens"
    #[arg(long, allow_hyphen_values = true)]
    pub swap_policy: Option<String>,
    /// swaps in a row one model may be the victim under fewest-tokens before it is protected; a positive integer, default 3
    #[arg(long, allow_hyphen_values = true)]
    pub swap_fairness: Option<String>,
    /// run a scripted engine instead of the model
    #[arg(long)]
    pub mock_engine: bool,
    /// the key required on /v1/*; command line only
    #[arg(long, default_value = "")]
    pub api_key: String,
    /// read the API key from the first line of this file; command line only
    #[arg(long, default_value = "")]
    pub api_key_file: String,
    /// seconds the first stop signal waits for running turn requests to finish before the router stop cuts them (Python has no such option: its stop cuts running replies at once)
    #[arg(long, default_value_t = 300, allow_hyphen_values = true)]
    pub stop_drain_s: u64,
    /// turn off the request monitor: it keeps the last 100 requests per model in memory for the Requests page; on by default (Python has no such switch)
    #[arg(long)]
    pub no_monitor: bool,
    /// file for persistent token counts (default: <config>.totals.json next to the config, and with several models <config>.totals.<model>.json, the name lowercased with spaces dropped; 'none' or 'off' disables)
    #[arg(long, default_value = "")]
    pub totals_file: String,
    /// reset the persistent counters: move the current file to .prev.json and start fresh
    #[arg(long)]
    pub totals_reset: bool,
}

/// The parsed command line: the server's typed options, the words as given
/// and the engine words the unknown flags became. The merge in
/// [`model_settings`] reads the words with the config file's behind them,
/// so the command line wins over the file.
#[derive(Debug, Clone)]
pub struct Cli {
    pub args: ServerArgs,
    pub words: Vec<String>,
    /// the server's own options among the words, `--flag value` form: what
    /// `model_settings` parses behind the config file's words
    pub server_words: Vec<String>,
    pub engine_words: Vec<String>,
}

/// The name the command line's parse result was known by.
pub type Parsed = Cli;

/// The addresses that mean "this PC only" (`serve.security.LOOPBACK_NAMES`).
const LOOPBACK_NAMES: &[&str] = &["localhost", "127.0.0.1", "::1"];

/// `argparse`'s `_negative_number_matcher` (`^-\d+$|^-\d*\.\d+$`): a word it
/// takes as a value although it starts with a dash.
fn negative_number(word: &str) -> bool {
    let Some(rest) = word.strip_prefix('-') else {
        return false;
    };
    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }
    match rest.split_once('.') {
        Some((head, tail)) => {
            head.bytes().all(|b| b.is_ascii_digit()) && !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit())
        }
        None => false,
    }
}

/// True when the word starts an option rather than carrying a value: a dash
/// opens one, except for the bare `-` and a negative number, which no server
/// option's name can be.
fn looks_like_option(word: &str) -> bool {
    word.starts_with('-') && word != "-" && !negative_number(word)
}

/// The server's own long options with whether each takes a value.
fn long_options() -> Vec<(String, bool)> {
    ServerArgs::command()
        .get_arguments()
        .filter_map(|arg| {
            arg.get_long().map(|name| {
                (
                    name.to_string(),
                    matches!(arg.get_action(), clap::ArgAction::Set | clap::ArgAction::Append),
                )
            })
        })
        .collect()
}

/// The words in `--flag value` form: every `--flag=VALUE` word becomes two.
/// `argparse` reads the two forms the same, and one lookup (`flag_value`,
/// a sampling key) then finds every value the command line gave.
fn normalise(words: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(words.len());
    for word in words {
        match word.split_once('=') {
            Some((flag, value)) if word.starts_with("--") && flag.len() > 2 => {
                out.push(flag.to_string());
                out.push(value.to_string());
            }
            Some(_) | None => out.push(word.clone()),
        }
    }
    out
}

/// `argparse`'s refusal of a value given to a switch it does not take.
fn ignored_explicit(options: &str, value: &str) -> ConfigError {
    error(format!("argument {options}: ignored explicit argument '{value}'"))
}

/// True when the word is a value the option takes: not another option.
fn is_value(word: &str) -> bool {
    !looks_like_option(word)
}

/// Parse the server's command line (`cli` without the program name). Words a
/// server option does not consume pass through as engine words.
///
/// # Errors
/// A bad server option, a value given to a switch, or a first engine word
/// that is not a flag.
pub fn parse_server_cli(cli: &[String]) -> Result<Parsed, ConfigError> {
    let known = long_options();
    let mut words: Vec<String> = Vec::new();
    let mut all: Vec<String> = Vec::new();
    let mut extras: Vec<String> = Vec::new();
    let mut i = 0;
    // Every pass advances `i` by at least one, so a well-formed scan needs at
    // most `cli.len()` passes. The budget makes the loop unable to run away: if
    // the index ever stops advancing, it stops with an error after one pass per
    // word instead of spinning while `words`/`all`/`extras` grow without bound
    // (a stalled index here once grew this binary to 221 GB and OOM-killed the
    // router).
    let mut passes = cli.len();
    while i < cli.len() {
        if passes == 0 {
            return Err(error("internal: the command-line scan did not advance"));
        }
        passes -= 1;
        let word = &cli[i];
        let Some(name) = flag_name(word) else {
            all.push(word.clone());
            extras.push(word.clone());
            i += 1;
            continue;
        };
        let explicit = word.split_once('=').map(|(_, value)| value);
        if name == "no-kv-pool" && explicit.is_none() {
            return Err(error(schema::KV_POOL_USAGE.to_string()));
        }
        if name == "kv-pool" {
            let value = explicit
                .map(str::to_string)
                .or_else(|| cli.get(i + 1).filter(|next| is_value(next)).cloned());
            let Some(value) = value else {
                return Err(error(schema::KV_POOL_USAGE.to_string()));
            };
            schema::kv_pool_value(&value).map_err(error)?;
        }
        let takes = if let Some(takes) = known.iter().find(|(opt, _)| opt == name).map(|(_, takes)| *takes) {
            if !takes {
                if let Some(value) = explicit {
                    return Err(ignored_explicit(&format!("--{name}"), value));
                }
            }
            words.push(format!("--{name}"));
            if let Some(value) = explicit {
                words.push(value.to_string());
            }
            takes
        } else if schema::is_server_option(name) {
            if !schema::server_option_takes_value(name) {
                if let Some(value) = explicit {
                    return Err(ignored_explicit(&schema::server_option_forms(name), value));
                }
            }
            schema::server_option_takes_value(name)
        } else {
            extras.push(word.clone());
            all.push(word.clone());
            i += 1;
            continue;
        };
        all.push(word.clone());
        if takes && explicit.is_none() && cli.get(i + 1).is_some_and(|next| is_value(next)) {
            i += 1;
            all.push(cli[i].clone());
            if known.iter().any(|(opt, _)| opt == name) {
                words.push(cli[i].clone());
            }
        }
        i += 1;
    }
    let all = normalise(&all);
    let server_words = keep_known(&all, &known);
    let args = parse_server_args(&server_words)?;
    Ok(Parsed {
        args,
        words: all,
        server_words,
        engine_words: split_engine_extras(&extras)?,
    })
}

/// The `--flag value` words of the options `clap` carries, with their values;
/// every other word, and the value of every other option, is dropped.
fn keep_known(words: &[String], known: &[(String, bool)]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    // A correct pass advances `i` by at least one (see `parse_server_cli`), so
    // this runs at most `words.len()` times; a stalled index stops the scan
    // instead of growing `out` forever.
    let mut passes = words.len();
    while i < words.len() {
        if passes == 0 {
            break;
        }
        passes -= 1;
        let Some(name) = flag_name(&words[i]) else {
            i += 1;
            continue;
        };
        match known.iter().find(|(opt, _)| opt == name) {
            Some((_, takes)) => {
                out.push(format!("--{name}"));
                if *takes {
                    if let Some(value) = words.get(i + 1).filter(|v| is_value(v)) {
                        out.push(value.clone());
                        i += 1;
                    }
                }
            }
            None => {
                if schema::is_server_option(name)
                    && schema::server_option_takes_value(name)
                    && words.get(i + 1).is_some_and(|v| is_value(v))
                {
                    i += 1;
                }
            }
        }
        i += 1;
    }
    out
}

/// `argparse` lets an option stand more than once and keeps the last value;
/// `clap` refuses a repeated `Set`, so the words are reduced to the last
/// occurrence of each option before the parse (the file's words are behind
/// the command line's, which is the order they are given in).
fn last_wins(words: &[String], known: &[(String, bool)]) -> Vec<String> {
    let mut order: Vec<String> = Vec::new();
    let mut values: Vec<(String, Option<String>)> = Vec::new();
    let mut i = 0;
    // A correct pass advances `i` by at least one (see `parse_server_cli`); a
    // stalled index stops the scan instead of growing `order`.
    let mut passes = words.len();
    while i < words.len() {
        if passes == 0 {
            break;
        }
        passes -= 1;
        let Some(name) = flag_name(&words[i]) else {
            i += 1;
            continue;
        };
        let Some((_, takes)) = known
            .iter()
            .find(|(opt, _)| opt == name)
            .map(|(opt, takes)| (opt.clone(), *takes))
        else {
            i += 1;
            continue;
        };
        let value = if takes {
            words.get(i + 1).filter(|v| is_value(v)).cloned()
        } else {
            None
        };
        if takes && value.is_some() {
            i += 1;
        }
        if let Some(slot) = values.iter_mut().find(|(seen, _)| seen.as_str() == name) {
            slot.1.clone_from(&value);
            order.retain(|seen| seen.as_str() != name);
        } else {
            values.push((name.to_string(), value.clone()));
        }
        order.push(name.to_string());
        i += 1;
    }
    let mut out: Vec<String> = Vec::new();
    for name in order {
        out.push(format!("--{name}"));
        if let Some((_, Some(value))) = values.iter().find(|(seen, _)| seen == &name) {
            out.push(value.clone());
        }
    }
    out
}

/// `parse_server_words`, with the program name `argparse` would have used.
fn parse_server_args(server_words: &[String]) -> Result<ServerArgs, ConfigError> {
    let mut full = vec!["basalt-serve".to_string()];
    full.extend(last_wins(server_words, &long_options()));
    ServerArgs::try_parse_from(full).map_err(|e| argparse_refusal(&e))
}

/// A parse refusal in the words `argparse` gives: a value it cannot read as
/// the option's type is `argument --port: invalid int value: 'abc'`, and the
/// same shape for the float options (`--idle-sleep`, `--idle-unload`,
/// `serve/config.py:816, 829`'s `type=float`): `invalid float value`.
fn argparse_refusal(e: &clap::error::Error) -> ConfigError {
    if e.kind() == clap::error::ErrorKind::ValueValidation {
        let flag = context_text(e, clap::error::ContextKind::InvalidArg);
        let flag = flag.split(' ').next().unwrap_or_default();
        let value = context_text(e, clap::error::ContextKind::InvalidValue);
        let kind = if FLOAT_OPTIONS.contains(&flag) { "float" } else { "int" };
        return error(format!(
            "argument {flag}: invalid {kind} value: {}",
            py_text_repr(&value)
        ));
    }
    error(format!("arguments: {e}"))
}

/// The options whose `argparse` type is `float` (`serve/config.py:816, 829`):
/// a bad value refuses as `invalid float value`, every other valued option's
/// as `invalid int value`.
const FLOAT_OPTIONS: &[&str] = &[
    "--grow-evict-cooldown-s",
    "--grow-evict-idle-s",
    "--idle-sleep",
    "--idle-unload",
    "--replace-drain-wait-s",
];

/// One piece of `clap`'s error context, as text where it carries one.
fn context_text(e: &clap::error::Error, kind: clap::error::ContextKind) -> String {
    match e.get(kind) {
        Some(clap::error::ContextValue::String(text)) => text.clone(),
        Some(_) | None => String::new(),
    }
}

/// The unknown command-line words, which go to the engine as typed: it parses
/// its own flags and their values. A `--flag=VALUE` word is split in two, as
/// the engine has no `=` form.
///
/// # Errors
/// The Python `ValueError` text for a leading word that is not a flag.
pub fn split_engine_extras(extras: &[String]) -> Result<Vec<String>, ConfigError> {
    if let Some(first) = extras.first() {
        if !(first.starts_with("--") && first.len() > 2) {
            return Err(error(format!("unexpected '{first}'")));
        }
    }
    let mut out: Vec<String> = Vec::new();
    for word in extras {
        match word.split_once('=') {
            Some((flag, value)) if word.starts_with("--") && flag.len() > 2 => {
                out.push(flag.to_string());
                out.push(value.to_string());
            }
            Some(_) | None => out.push(word.clone()),
        }
    }
    Ok(out)
}

/// True when the server listens beyond this PC without an API key.
#[must_use]
pub fn exposed_without_key(host: &str, api_key: &str) -> bool {
    !LOOPBACK_NAMES.contains(&host) && api_key.is_empty()
}

/// `--model` and `--alias` belong to a config file's entries, not to its side
/// (the Python's refusal inside `model_settings`).
///
/// # Errors
/// The Python `ValueError` text when either was given with `--config`.
pub fn reject_model_cli_with_config(model: Option<&str>, alias: Option<&str>) -> Result<(), ConfigError> {
    let mut given: Vec<&str> = Vec::new();
    if model.is_some() {
        given.push("--model");
    }
    if alias.is_some() {
        given.push("--alias");
    }
    if given.is_empty() {
        return Ok(());
    }
    let verb = if given.len() == 1 { "is" } else { "are" };
    Err(error(format!(
        "{} {verb} not supported when using a config file",
        given.join(" and ")
    )))
}

/// The option name of a `--flag` or `--flag=VALUE` word.
fn flag_name(word: &str) -> Option<&str> {
    word.strip_prefix("--")
        .map(|body| body.split('=').next().unwrap_or(body))
}

/// True when the command line gave `--name`, with or without a value.
fn cli_gave_flag(words: &[String], name: &str) -> bool {
    let flag = format!("--{name}");
    let eq = format!("--{name}=");
    words.iter().any(|w| w == &flag || w.starts_with(&eq))
}

/// The value the command line gave `--name` (the `=` form or the next word),
/// the last occurrence winning.
fn cli_flag(words: &[String], name: &str) -> Option<String> {
    let flag = format!("--{name}");
    let eq = format!("--{name}=");
    words.iter().enumerate().rev().find_map(|(i, w)| {
        if let Some(rest) = w.strip_prefix(&eq) {
            Some(rest.to_string())
        } else if w == &flag {
            words.get(i + 1).filter(|v| is_value(v)).map(|v| (*v).clone())
        } else {
            None
        }
    })
}

/// One model's settings as the router will read them: the config file's
/// words for this model with the command line over them (`serve.config.
/// parse_settings`). The engine reads flags in order and a later one wins,
/// so `argv` holds the file's server and model options with the command
/// line's words behind them; a repeatable option given on the command line
/// replaces the file's instead of joining them.
#[derive(Debug, Clone)]
pub struct ModelSettings {
    /// the server's own options: the file's words parsed with the command
    /// line's behind them (Python `parse_known_args(file_argv + cli)[0]`)
    pub args: ServerArgs,
    /// the model file (the entry's, resolved, or the `--model` given)
    pub path: Option<String>,
    /// the merged source words: the file's, then the command line's
    pub argv: Vec<String>,
    /// the engine words the config file gave this model
    pub file_words: Vec<String>,
    /// the engine words the command line gave it
    pub cli_words: Vec<String>,
    /// the words the command line itself typed: which `--flags` it gave
    /// (Python `a.sampling_cli` reads the keys off this parse)
    pub cli_source: Vec<String>,
    /// the shared engine flags the model's engine refused (the probe filter
    /// lands with the engine probes)
    pub skipped: Vec<String>,
    /// the entry's parsed placements, one per card a shape stands for
    /// (Python `a.placements`); empty for an entry without "placements"
    pub placements: Vec<placements::Placement>,
    /// one argument set per placement: the entry's options with that
    /// placement's words, the command line over all of them (Python
    /// `a.variants`); empty without placements
    pub variants: Vec<ModelSettings>,
    /// the written placement this set came from, `None` for the entry itself
    pub placement_group: Option<usize>,
    /// true when a shape ("any"/"all") stood for this placement
    pub from_shape: bool,
    /// `Some((kept, ignored))` when this model's file set `engine-bin` and
    /// the command line's `--engine-bin` was dropped for it: the kept file
    /// value and the ignored command-line value, for the start-up log.
    /// `None` when the command line's value was kept or none was given.
    pub engine_bin_cli_ignored: Option<(String, String)>,
}

impl ModelSettings {
    /// The value of the last `flag` in the merged words (a later flag wins).
    #[must_use]
    pub fn get(&self, flag: &str) -> Option<&str> {
        schema::flag_value(&self.argv, flag)
    }

    /// True when the merged words carry `flag` (a switch that stayed on).
    #[must_use]
    pub fn has(&self, flag: &str) -> bool {
        self.argv.iter().any(|w| w == flag)
    }

    /// The value words of every `flag` in the merged words (a repeatable one,
    /// the command line's replacing the file's when given).
    #[must_use]
    pub fn values(&self, flag: &str) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        let mut i = 0;
        let len = self.argv.len();
        // Both scans advance their index by at least one, so neither can take
        // more than `len` passes (see `parse_server_cli`); a stalled index stops
        // the scan instead of growing `out`.
        let mut outer = len;
        while i < len {
            if outer == 0 {
                break;
            }
            outer -= 1;
            if self.argv[i] == flag {
                let mut j = i + 1;
                let mut inner = len;
                while j < len && !self.argv[j].starts_with("--") {
                    if inner == 0 {
                        break;
                    }
                    inner -= 1;
                    out.push(self.argv[j].as_str());
                    j += 1;
                }
                i = j;
            } else {
                i += 1;
            }
        }
        out
    }

    /// The TCP port to listen on (Python `a.port`: one parse of the file's
    /// server words with the command line's behind them).
    #[must_use]
    pub fn port(&self) -> u16 {
        self.args.port
    }

    /// The address to listen on (Python `a.host`).
    #[must_use]
    pub fn host(&self) -> &str {
        self.args.host.as_str()
    }

    /// The model name the API reports.
    #[must_use]
    pub fn alias(&self) -> Option<&str> {
        self.get("--alias")
    }

    /// True when the server starts unloaded and loads on the first request.
    #[must_use]
    pub fn lazy(&self) -> bool {
        self.has("--lazy")
    }

    /// The web origins allowed on `/v1/*`.
    #[must_use]
    pub fn cors_origin(&self) -> Vec<&str> {
        self.values("--cors-origin")
    }

    /// The sampling values the merged words give, in `serve.config.
    /// SAMPLING_KEYS` order (Python `a.sampling_launch`).
    #[must_use]
    pub fn sampling_launch(&self) -> Vec<(&'static str, SamplingValue)> {
        sampling::launch_values(&self.argv)
    }

    /// The sampling keys the command line itself gave (Python
    /// `a.sampling_cli`): the command line's value wins over the file's for
    /// every one of them.
    #[must_use]
    pub fn sampling_cli(&self) -> Vec<&'static str> {
        sampling::launch_values(&self.cli_source)
            .into_iter()
            .map(|(name, _)| name)
            .collect()
    }

    /// The default temperature for requests that leave it out (Python
    /// `a.temperature`).
    #[must_use]
    pub fn temperature(&self) -> Option<f64> {
        sampling::launch_value_of(&self.argv, "temperature").map(SamplingValue::as_f64)
    }

    /// The default seed, its full 64-bit range kept (Python `a.seed`).
    #[must_use]
    pub fn seed(&self) -> Option<sampling::Seed> {
        sampling::launch_value_of(&self.argv, "seed").and_then(SamplingValue::as_whole)
    }

    /// The most requests that run at once (Python `a.max_running`), `None`
    /// when neither side set it: the model's most.
    #[must_use]
    pub fn max_running(&self) -> Option<u32> {
        sampling::given(&self.argv, "--max-running").and_then(|text| sampling::running_count(text).ok())
    }

    /// The model's `--vram-budget-mib` in MiB, the last occurrence winning
    /// (like [`ModelSettings::max_running`]): the most VRAM the model may
    /// hold on each of its cards. Router-only - never an engine word.
    /// `None` when neither side set it. A per-card value reads as `None` here; the router reads
    /// [`ModelSettings::vram_budget`].
    #[must_use]
    pub fn vram_budget_mib(&self) -> Option<u64> {
        sampling::given(&self.argv, "--vram-budget-mib").and_then(|text| sampling::vram_budget_count(text).ok())
    }

    /// The model's `--vram-budget-mib` as given, the last occurrence winning: one figure for every card or one per
    /// card. Router-only - never an engine word. `None` when neither side set it.
    #[must_use]
    pub fn vram_budget(&self) -> Option<sampling::VramBudget> {
        sampling::given(&self.argv, "--vram-budget-mib").and_then(|text| sampling::vram_budget_value(text).ok())
    }

    /// What this model serves: the last `--kind` occurrence wins, defaulting to chat.
    #[must_use]
    pub fn kind(&self) -> ModelKind {
        sampling::given(&self.argv, "--kind")
            .and_then(|text| sampling::model_kind(text).ok())
            .unwrap_or(ModelKind::Chat)
    }

    /// Whether grow-eviction is enabled for this model: the last of
    /// `--grow-evict` and `--no-grow-evict` wins, and the default is true.
    #[must_use]
    pub fn grow_evict(&self) -> bool {
        let mut enabled = true;
        for word in &self.argv {
            match word.as_str() {
                "--grow-evict" => enabled = true,
                "--no-grow-evict" => enabled = false,
                _ => {}
            }
        }
        enabled
    }

    /// The model's `--idle-sleep` in seconds (Python `a.idle_sleep`, read at
    /// `serve/server.py:507`): the merged words' last occurrence - the
    /// command line over the entry's over the file's `"server"` section, as
    /// `argparse`'s one parse of `server_argv + model_argv + cli` gives it -
    /// and `None` when neither side set it. Every occurrence was validated at
    /// the merge ([`check_idle_values`]), so the parse here cannot fail; a
    /// word that somehow is not a number reads as unset rather than panicking.
    #[must_use]
    pub fn idle_sleep(&self) -> Option<f64> {
        idle_seconds(&self.argv, "--idle-sleep")
    }

    /// The model's `--idle-unload` in seconds (Python `a.idle_unload`, read at
    /// `serve/server.py:506`), with [`ModelSettings::idle_sleep`]'s merge and
    /// validation.
    #[must_use]
    pub fn idle_unload(&self) -> Option<f64> {
        idle_seconds(&self.argv, "--idle-unload")
    }

    /// The launch default of the request's `reasoning_budget_tokens` (Python
    /// `a.reasoning_budget_tokens`): `None` leaves the request to decide.
    #[must_use]
    pub fn reasoning_budget_tokens(&self) -> Option<sampling::Seed> {
        sampling::given(&self.argv, "--reasoning-budget-tokens").and_then(|text| sampling::budget_count(text).ok())
    }

    /// True when every slot's KV comes from the pool: Basalt 0.8+ takes no
    /// `--kv-pool off`, so every accepted value (`on`, `full`, a token
    /// count) keeps it on, as does leaving it unset.
    #[must_use]
    pub fn kv_pool(&self) -> bool {
        true
    }

    /// The output room kept for closing the thinking and the answer (Python
    /// `a.answer_room`): `auto` when neither side set it.
    #[must_use]
    pub fn answer_room(&self) -> AnswerRoom {
        match sampling::given(&self.argv, "--answer-room") {
            None | Some("auto") => AnswerRoom::Auto,
            Some(text) => text
                .parse::<sampling::Seed>()
                .map_or(AnswerRoom::Auto, AnswerRoom::Tokens),
        }
    }

    /// The `--image-dir` entries, in the merged words' order: the directories a
    /// request may name files under (Python `a.image_dir`,
    /// `serve/config.py:762-764`: repeatable, empty by default). A config
    /// file's relative entry arrives resolved against the file's directory and
    /// `~`-expanded at load (`schema.rs`'s `CONFIG_PATHS`), as the Python's
    /// `option_words` resolves it (`serve/config.py:23`). The start-up check of
    /// each entry (a directory that exists, as a real path) is the server's
    /// `image_sources_of` (`serve/engine/image_source.py:116-125`), not this
    /// reader's.
    #[must_use]
    pub fn image_dir(&self) -> Vec<&str> {
        self.values("--image-dir")
    }

    /// The `--image-url-host` entries, in the merged words' order: the hosts
    /// (and ports) a request from another machine may name http(s) URLs on
    /// (Python `a.image_url_host`, `serve/config.py:758-761`: repeatable,
    /// empty by default). The format of each entry (`HOST[:PORT]`) is checked
    /// by the server's `image_sources_of` at start-up (`serve/engine/
    /// image_source.py:101-125`), not this reader's.
    #[must_use]
    pub fn image_url_host(&self) -> Vec<&str> {
        self.values("--image-url-host")
    }

    /// True with `--image-remote-only`: every request counts as remote, however
    /// it arrives (Python `a.image_remote_only`, `serve/config.py:765-767`:
    /// off by default).
    #[must_use]
    pub fn image_remote_only(&self) -> bool {
        self.has("--image-remote-only")
    }

    /// The `--video-max-tokens` budget: the most image tokens one video may take
    /// over all its frames (Python `a.video_max_tokens`, argparse type
    /// `video_tokens`, `serve/config.py:720-728`: a whole number from 64 to
    /// 262144), `None` when neither side set it.
    ///
    /// A bad value is a refusal, as the Python's argparse type makes it (it
    /// raises its `ArgumentTypeError`, `serve/config.py:725-727`, and the
    /// parse exits): this reader answers `Err` with the Python's own message.
    /// The caller turns it into a refused start (`flowtilla-server`'s
    /// `book_settings`, where the image options' entries refuse too); the
    /// value never reaches the media path silently, which is what the Python
    /// never allows either.
    ///
    /// # Errors
    /// The Python's `ArgumentTypeError` text for a value that is not a whole
    /// number from 64 to 262144.
    pub fn video_max_tokens(&self) -> Result<Option<u32>, ConfigError> {
        // Every occurrence validates, as argparse converts them all, and the
        // first bad one refuses the parse (`check_launch_values`'s rule): an
        // earlier invalid value is not healed by a later valid one. The value
        // is the last occurrence's, as argparse's last-wins gives it.
        let mut value = None;
        for (i, word) in self.argv.iter().enumerate() {
            if word != "--video-max-tokens" && !word.starts_with("--video-max-tokens=") {
                continue;
            }
            let Some(text) = sampling::value_of(&self.argv, i) else {
                continue;
            };
            value = Some(video_tokens(text)?);
        }
        Ok(value)
    }
}

/// The last value words of a float option in the merged words
/// (`sampling::given`'s shape), read as Python's `float`.
fn idle_seconds(argv: &[String], flag: &str) -> Option<f64> {
    sampling::given(argv, flag).and_then(py_float)
}

/// Python's `float(text)` (`serve/config.py:816, 829`'s `type=float`): the
/// surrounding whitespace stripped, then the number - including the `inf`,
/// `-inf` and `nan` forms Python's `float` reads.
///
/// `rust_differs`: Python's `float` also accepts underscores between digits
/// (`1_000.5`) and Unicode whitespace; this reads the ASCII set the CLI's and
/// the config file's words carry (the same narrowing [`py_int`] documents).
fn py_float(text: &str) -> Option<f64> {
    text.trim_matches(|c: char| c.is_ascii_whitespace()).parse::<f64>().ok()
}

/// Every `--kv-pool` occurrence in the merged words validates through
/// [`schema::kv_pool_value`] (the one check the file path uses too), and
/// `--no-kv-pool` refuses: Basalt 0.8+ has no off.
///
/// # Errors
/// [`schema::KV_POOL_USAGE`] for a missing, bad or `off` value.
fn check_kv_pool_values(merged: &[String]) -> Result<(), ConfigError> {
    let mut i = 0;
    let mut passes = merged.len();
    while i < merged.len() {
        if passes == 0 {
            break;
        }
        passes -= 1;
        let word = &merged[i];
        if word == "--no-kv-pool" || word.starts_with("--no-kv-pool=") {
            return Err(error(schema::KV_POOL_USAGE.to_string()));
        }
        if word == "--kv-pool" {
            let Some(value) = merged.get(i + 1).filter(|v| is_value(v)) else {
                return Err(error(schema::KV_POOL_USAGE.to_string()));
            };
            schema::kv_pool_value(value).map_err(error)?;
            i += 2;
            continue;
        }
        if let Some(value) = word.strip_prefix("--kv-pool=") {
            schema::kv_pool_value(value).map_err(error)?;
        }
        i += 1;
    }
    Ok(())
}

/// Every occurrence of the two float options in the merged words validates as
/// Python's `float` (`serve/config.py:816, 829`): `argparse` converts each
/// occurrence's value as it parses, and the first bad one refuses the parse
/// (`check_launch_values`'s rule, as for the sampling values).
///
/// # Errors
/// The Python's `argparse` text `argument --idle-sleep: invalid float value:
/// 'x'` for the first occurrence that is not a number.
fn check_idle_values(merged: &[String]) -> Result<(), ConfigError> {
    for flag in ["--idle-sleep", "--idle-unload"] {
        let mut i = 0;
        // Both scans advance `i` by at least one, so this takes at most
        // `merged.len()` passes (see `parse_server_cli`); a stalled index
        // stops the scan instead of spinning.
        let mut passes = merged.len();
        while i < merged.len() {
            if passes == 0 {
                break;
            }
            passes -= 1;
            if merged[i] == flag {
                if let Some(value) = merged.get(i + 1).filter(|v| is_value(v)) {
                    if py_float(value).is_none() {
                        return Err(error(format!(
                            "argument {flag}: invalid float value: {}",
                            py_text_repr(value)
                        )));
                    }
                }
                i += 2;
                continue;
            }
            i += 1;
        }
    }
    Ok(())
}

/// The `--video-max-tokens` argparse type (`serve/config.py:720-728`): a whole
/// number from 64 to 262144; anything else is the Python's
/// `ArgumentTypeError` text here.
///
/// The Python's `int(text)` runs FIRST (`config.py` 721-724): the sign, the
/// underscores between digits and the surrounding whitespace are the int's
/// (`int(" 64 ")`, `int("+64")`, `int("064")`, `int("1_000")` all read), and
/// only then the range refuses - the out-of-range value UNQUOTED (`not -1`,
/// `not 262145`), the non-int quoted (`not 'many'`). A value past any integer
/// type still prints as the Python's `str(int)` would (the digits, no leading
/// zeros, no underscores).
fn video_tokens(text: &str) -> Result<u32, ConfigError> {
    let refusal =
        |detail: String| format!("--video-max-tokens: expected a whole number from 64 to 262144, not {detail}");
    match py_int(text) {
        None => Err(refusal(py_text_repr(text))),
        Some(value) => {
            // In range only as a positive number of at most six digits:
            // 262144 is six digits, so any longer digit run is past it.
            let parsed = if !value.negative && value.digits.len() <= 6 {
                value.digits.parse::<u32>().ok()
            } else {
                None
            };
            match parsed {
                Some(n) if (64..=262_144).contains(&n) => Ok(n),
                _ => Err(refusal(value.text())),
            }
        }
    }
}

/// A Python `int` as the refusal texts print it: `str(int(text))` - the sign
/// (dropped for zero and for positive), the digits without leading zeros or
/// underscores.
struct PyInt {
    negative: bool,
    digits: String,
}

impl PyInt {
    fn text(&self) -> String {
        if self.negative && self.digits != "0" {
            format!("-{}", self.digits)
        } else {
            self.digits.clone()
        }
    }
}

/// Python's `int(text)` (`serve/config.py` 721): optional sign, underscores
/// between digits only (never leading, trailing or doubled), surrounding
/// whitespace stripped; `None` when the text is not a Python int.
///
/// `rust_differs`: the Python strips Unicode whitespace; this trims the ASCII
/// set the CLI's words carry.
fn py_int(text: &str) -> Option<PyInt> {
    let trimmed = text.trim_matches(|c: char| c.is_ascii_whitespace());
    let (negative, body) = match trimmed.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, trimmed.strip_prefix('+').unwrap_or(trimmed)),
    };
    let mut digits = String::with_capacity(body.len());
    let mut prev_digit = false;
    for c in body.chars() {
        if c == '_' {
            if !prev_digit {
                return None; // leading, trailing or doubled
            }
            prev_digit = false;
        } else if c.is_ascii_digit() {
            digits.push(c);
            prev_digit = true;
        } else {
            return None;
        }
    }
    if !prev_digit {
        return None; // trailing underscore, or no digits at all
    }
    let trimmed_digits = digits.trim_start_matches('0');
    Some(PyInt {
        negative: negative && !trimmed_digits.is_empty(),
        digits: if trimmed_digits.is_empty() {
            "0".to_string()
        } else {
            trimmed_digits.to_string()
        },
    })
}

/// Python's `repr()` of a string for an error text: the quote rule (double
/// quotes when it holds a single and no double), the standard escapes, and
/// every other non-printable or non-ASCII character as `\xNN`/`\uNNNN`
/// (`ascii()`-strong: a Rust `&str` cannot carry the lone surrogates the
/// Python's `repr` would show). The config crate carries no dependency that
/// has this already (`flowtilla-models`' `py_repr_str` is one crate up).
fn py_text_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for c in text.chars() {
        let code = u32::from(c);
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            _c if code < 0x20 || code == 0x7f || code >= 0x80 => {
                if code < 0x100 {
                    let _ = write!(out, "\\x{code:02x}");
                } else if code < 0x10000 {
                    let _ = write!(out, "\\u{code:04x}");
                } else {
                    let _ = write!(out, "\\U{code:08x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// The `--answer-room` setting (`serve.config.answer_room`): the engine's
/// own choice, or a fixed number of answer tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnswerRoom {
    /// `auto` (the default): a quarter of the cap, at least 512, at most half
    Auto,
    /// a whole number of tokens (0: none)
    Tokens(sampling::Seed),
}

/// `parse_settings` for each model the server runs (`serve.config.
/// model_settings`): the config file's entries, the command line's settings
/// applying to every one of them; or the command line's one model when the
/// file gives none.
///
/// # Errors
/// The Python `ValueError` text for `--model` or `--alias` given with a
/// config file, for a `placements` entry without the `co-resident` server
/// option or with the command line's own cards, and for a sampling value, a
/// slot count, a budget or an answer room the merged words give badly.
pub fn model_settings(file: &ConfigFile, cli: &Cli) -> Result<Vec<ModelSettings>, ConfigError> {
    // `serve.config.parse_settings` parses `cfg.server_argv + cli` with one
    // parser: the file's server options are typed just like the command
    // line's, the command line's words over them winning.
    let known = long_options();
    let mut server_words = keep_known(&normalise(&file.server_argv), &known);
    server_words.extend(cli.server_words.iter().cloned());
    let args = parse_server_args(&server_words)?;
    if args.config.is_none() && file.models.is_empty() {
        return Ok(vec![merged_settings(
            &args,
            cli_flag(&cli.words, "model").as_deref(),
            &[],
            &[],
            &[],
            cli,
        )?]);
    }
    reject_model_cli_with_config(
        cli_flag(&cli.words, "model").as_deref(),
        cli_flag(&cli.words, "alias").as_deref(),
    )?;
    if let Some(i) = file.models.iter().position(|entry| !entry.placements.is_empty()) {
        if !args.co_resident {
            return Err(error(format!(
                "models[{i}]: \"placements\" needs the server option \"co-resident\" \
                 (\"server\": {{\"co-resident\": true}}, or --co-resident on the command line)"
            )));
        }
        let given: std::collections::BTreeSet<String> = cli
            .words
            .iter()
            .filter_map(|w| flag_name(w))
            .map(|name| name.trim().to_lowercase().replace('_', "-"))
            .collect();
        let clash: Vec<&str> = ["gpu", "gpu-mode", "gpu-share"]
            .into_iter()
            .filter(|k| given.contains(*k))
            .collect();
        if !clash.is_empty() {
            return Err(error(format!(
                "models[{i}]: \"placements\" gives the cards itself; {} is not used with it, on the command line",
                clash.join(", ")
            )));
        }
    }
    file.models
        .iter()
        .map(|entry| {
            let mut model_words: Vec<String> = Vec::new();
            model_words.extend(file.server_argv.iter().cloned());
            model_words.extend(entry.argv.iter().cloned());
            let mut engine_words: Vec<String> = Vec::new();
            engine_words.extend(entry.shared_words.iter().cloned());
            engine_words.extend(entry.own_words.iter().cloned());
            merged_settings(
                &args,
                Some(entry.path.as_str()),
                &entry.placements,
                &model_words,
                &engine_words,
                cli,
            )
        })
        .collect()
}

/// One model's merged words and engine words: the file's words first (a
/// repeatable option the command line gave drops its file groups), the
/// command line's words last so they win - the one exception being
/// `--engine-bin`, which the file's per-model value beats and the command
/// line falls back to (EU3); then the engine words each side
/// adds, `--max-running` and `--kv-pool VALUE` going to the side that gave
/// them (`serve.config.parse_settings`, its `argparse` re-parse included).
///
/// # Errors
/// The Python's `argparse` text for a sampling value, a slot count, a
/// budget or an answer room the merged words give badly.
#[allow(clippy::too_many_arguments)] // the merge's own parts, read once each
fn merged_settings(
    args: &ServerArgs,
    path: Option<&str>,
    entry_placements: &[placements::Placement],
    model_words: &[String],
    engine_words: &[String],
    cli: &Cli,
) -> Result<ModelSettings, ConfigError> {
    let mut settings = merge_once(
        args,
        path.map(str::to_string),
        model_words,
        engine_words,
        cli,
        None,
        false,
    )?;
    settings.placements = entry_placements.to_vec();
    // `serve.config.model_settings`: one argument set per placement, the
    // entry's options with that placement's cards, the command line over
    // every set
    for placement in entry_placements {
        let mut words = model_words.to_vec();
        words.extend(placement.words.iter().cloned());
        let mut variant = merge_once(
            args,
            path.map(str::to_string),
            &words,
            engine_words,
            cli,
            Some(placement.group),
            placement.from_shape,
        )?;
        variant.placements.clone_from(&settings.placements);
        settings.variants.push(variant);
    }
    Ok(settings)
}

/// The merge of one argument set (Python `parse_settings`): the words, the
/// engine words each side adds and the launch values checked.
#[allow(clippy::too_many_arguments)] // the merge's own parts, read once each
fn merge_once(
    args: &ServerArgs,
    path: Option<String>,
    model_words: &[String],
    engine_words: &[String],
    cli: &Cli,
    placement_group: Option<usize>,
    from_shape: bool,
) -> Result<ModelSettings, ConfigError> {
    let mut merged: Vec<String> = Vec::new();
    let mut i = 0;
    // Both scans advance `i` by at least one, so each takes at most
    // `model_words.len()` passes (see `parse_server_cli`); a stalled index stops
    // with an error rather than spinning or growing `merged`.
    let len = model_words.len();
    let mut outer = len;
    while i < len {
        if outer == 0 {
            return Err(error("internal: the model-word scan did not advance"));
        }
        outer -= 1;
        let replaced = flag_name(&model_words[i])
            .is_some_and(|name| schema::is_repeatable_option(name) && cli_gave_flag(&cli.words, name));
        if replaced {
            i += 1;
            let mut inner = len;
            while i < len && !model_words[i].starts_with("--") {
                if inner == 0 {
                    return Err(error("internal: the model-word skip did not advance"));
                }
                inner -= 1;
                i += 1;
            }
            continue;
        }
        merged.push(model_words[i].clone());
        i += 1;
    }
    // EU3: the one exception to "the command line wins" - a model whose file
    // set `engine-bin` (its entry's, then the "engine" section's) keeps it,
    // and the command line's `--engine-bin` is the fallback for the models
    // that set none. Every other option keeps the command line over the file.
    let file_engine_bin = schema::flag_value(model_words, "--engine-bin").map(str::to_string);
    // `parse_server_cli` normalises `--flag=value` into two words, but `Cli`
    // is public, so a direct caller may pass `--engine-bin=...`: split it
    // into two words here, in the kept-words path, before the drop below.
    let mut cli_words_in: Vec<String> = Vec::with_capacity(cli.words.len());
    for word in &cli.words {
        match word.strip_prefix("--engine-bin=") {
            Some(value) => {
                cli_words_in.push("--engine-bin".to_string());
                cli_words_in.push(value.to_string());
            }
            None => cli_words_in.push(word.clone()),
        }
    }
    let mut drop_engine_bin = false;
    let mut ignored_engine_bin: Option<String> = None;
    for (idx, word) in cli_words_in.iter().enumerate() {
        if drop_engine_bin {
            drop_engine_bin = false;
            ignored_engine_bin = cli_words_in.get(idx).cloned();
            continue;
        }
        if file_engine_bin.is_some() && word == "--engine-bin" {
            drop_engine_bin = true;
            continue;
        }
        merged.push(word.clone());
    }
    let engine_bin_cli_ignored = match (file_engine_bin, ignored_engine_bin) {
        (Some(kept), Some(ignored)) => Some((kept, ignored)),
        _ => None,
    };
    let mut file_words = engine_words.to_vec();
    let mut cli_words = cli.engine_words.clone();
    // the engine takes its model options as flags; the side that set it speaks
    if let Some(value) = schema::flag_value(&merged, "--max-running") {
        if value.parse::<i64>().is_ok_and(|n| n != 0) {
            let words = ["--max-running".to_string(), value.to_string()];
            if cli_gave_flag(&cli.words, "max-running") {
                cli_words.extend(words);
            } else {
                file_words.extend(words);
            }
        }
    }
    check_kv_pool_values(&merged)?;
    if let Some(value) = schema::flag_value(&merged, "--kv-pool") {
        let word = schema::kv_pool_value(value).map_err(error)?;
        let words = ["--kv-pool".to_string(), word];
        if cli_gave_flag(&cli.words, "kv-pool") {
            cli_words.extend(words);
        } else {
            file_words.extend(words);
        }
    }
    sampling::check_launch_values(&merged)?;
    check_idle_values(&merged)?;
    Ok(ModelSettings {
        args: args.clone(),
        path,
        argv: merged,
        file_words,
        cli_words,
        cli_source: cli.words.clone(),
        skipped: Vec::new(),
        placements: Vec::new(),
        variants: Vec::new(),
        placement_group,
        from_shape,
        engine_bin_cli_ignored,
    })
}

/// One plain line for each configured model whose model file is missing, a
/// directory or unreadable: the binary prints every one of them, each on its
/// own `[server] error:` line, before anything loads - the whole list is
/// built before the first engine starts, so a broken config is reported
/// complete. The paths are the ones the engine is given: a relative one is
/// already resolved against the config file.
///
/// Python: `model_file_problems` (`serve/server.py` L123-144)
#[must_use]
pub fn model_file_problems(settings: &[ModelSettings]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for (i, m) in settings.iter().enumerate() {
        // A mocked model file from a config file is not opened by anyone, and
        // a model without an engine binary has nobody to open it.
        let Some(model) = m.path.as_deref().filter(|p| !p.is_empty()) else {
            continue;
        };
        if m.get("--engine-bin").is_none_or(str::is_empty) || (m.args.mock_engine && m.args.config.is_some()) {
            continue;
        }
        let (who, where_key) = match m.args.config.as_deref() {
            Some(config) => {
                let who = match m.alias().filter(|a| !a.is_empty()) {
                    Some(alias) => format!("model '{alias}'"),
                    None => format!("models[{i}]"),
                };
                let file = config.rsplit('/').next().unwrap_or(config);
                (who, format!(" (the \"model\" key in {file})"))
            }
            None => ("model".to_string(), " (--model)".to_string()),
        };
        let path = std::path::Path::new(model);
        let why = if path.is_dir() {
            format!("{model} is a directory, not a model file")
        } else if !path.exists() {
            format!("file not found: {model}")
        } else {
            match std::fs::File::open(path) {
                Ok(_) => continue,
                Err(e) => format!("can't read {model}: {}", os_message(&e)),
            }
        };
        out.push(format!("{who}: {why}{where_key}"));
    }
    out
}

/// The message Python reads as `e.strerror`: the `io::Error`'s text without
/// its `(os error N)` ending.
fn os_message(error: &std::io::Error) -> String {
    let text = error.to_string();
    match text.split_once(" (os error ") {
        Some((head, _rest)) => head.to_string(),
        None => text,
    }
}

/// Kept free above the engines' own RAM reserve while models are parked.
///
/// Python: `RAM_FLOOR_BEAT_MIB` (`serve/server.py` L487)
pub const RAM_FLOOR_BEAT_MIB: u64 = 1024;

/// The `--ram-reserve-mib` of an engine that names none.
///
/// Python: `RAM_RESERVE_DEFAULT_MIB` (`serve/server.py` L488)
pub const RAM_RESERVE_DEFAULT_MIB: u64 = 2048;

/// The RAM floor in MiB, whether or not the model cache is on: the highest
/// reserve of any model and the margin, so a load is refused before the
/// engines' own RAM guard acts. A `None` reserve is a model whose spawn words
/// carry no `--ram-reserve-mib`: the engine's own default; the caller reads
/// the figures off the models' engine words (Python reads them off
/// `s.engine.spawn[1]`).
///
/// Python: `ram_floor_of` (`serve/server.py` L506-511)
#[must_use]
pub fn ram_floor_of(reserves: &[Option<i64>]) -> u64 {
    let default = RAM_RESERVE_DEFAULT_MIB.cast_signed();
    let highest = reserves
        .iter()
        .map(|reserve| reserve.unwrap_or(default))
        .max()
        .unwrap_or(default);
    (highest + RAM_FLOOR_BEAT_MIB.cast_signed()).cast_unsigned()
}

/// What the model cache's setting says to the binary: the budget and the RAM
/// floor in MiB, and the start-up line the binary prints when the cache is
/// on (Python's `tagged("parking", ...)` line).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelCachePlan {
    /// the MiB of switched-away models the cache may hold; `0` = off
    pub budget_mib: i64,
    /// the MiB of RAM the router keeps free; `0` when the cache is off
    pub floor_mib: u64,
    /// the start-up line, `None` when the cache is off and nothing prints
    pub line: Option<String>,
}

/// The model cache's budget and RAM floor from the options and the models'
/// own reserves, or the reason the setting cannot work: the binary prints
/// that as a `[server] error:` line and stops the start.
///
/// adapted: `suspend.available` and `meminfo_mib("MemTotal")` are machine
/// reads the caller brings in - `flowtilla-hw`'s procfs reading gives
/// `total_mib` and the target platform says `suspend_available`; the config
/// crate reads neither.
///
/// # Errors
/// The Python's `fail()` text for a setting that cannot work: a negative
/// budget, a cache with fewer than two models, `--mock-engine`, a platform
/// without the driver's process suspend, or a budget above what the machine
/// can park.
///
/// Python: `check_model_cache` and `model_cache_plan` (`serve/server.py`
/// L491-528)
pub fn model_cache_plan(
    model_cache_mib: i64,
    mock_engine: bool,
    models: usize,
    reserves: &[Option<i64>],
    suspend_available: bool,
    total_mib: Option<u64>,
) -> Result<ModelCachePlan, ConfigError> {
    if model_cache_mib < 0 {
        return Err(format!("--model-cache-mib {model_cache_mib} must be 0 (off) or more"));
    }
    if model_cache_mib == 0 {
        return Ok(ModelCachePlan {
            budget_mib: 0,
            floor_mib: 0,
            line: None,
        });
    }
    if models < 2 {
        return Err(
            "--model-cache-mib parks a model when the router switches to another: it needs two or more models in \
             --config"
                .to_string(),
        );
    }
    if mock_engine {
        return Err("--model-cache-mib needs the engine, not --mock-engine".to_string());
    }
    if !suspend_available {
        return Err(
            "--model-cache-mib needs the driver's process suspend, which is Linux only: it parks a model as an engine \
             asleep in RAM (idle-sleep uses the same)"
                .to_string(),
        );
    }
    let floor = ram_floor_of(reserves);
    if let Some(total) = total_mib {
        if model_cache_mib.cast_unsigned() > total.saturating_sub(floor) {
            return Err(format!(
                "--model-cache-mib {model_cache_mib} is more than this machine can park: {total} MiB of RAM, {floor} \
                 MiB of it kept free (ram-reserve-mib {})",
                floor - RAM_FLOOR_BEAT_MIB
            ));
        }
    }
    Ok(ModelCachePlan {
        budget_mib: model_cache_mib,
        floor_mib: floor,
        line: Some(format!(
            "[server] parking  up to {model_cache_mib} MiB of switched-away models, least recently used out first; \
             ends one when RAM available drops under {floor} MiB"
        )),
    })
}

#[cfg(test)]
mod tests {
    use super::{is_value, looks_like_option, negative_number, normalise};

    fn words(items: &[&str]) -> Vec<String> {
        items.iter().copied().map(String::from).collect()
    }

    /// `argparse`'s `_negative_number_matcher` is `^-\d+$|^-\d*\.\d+$`: a
    /// leading dash, then all digits, or optional digits, one dot, and at
    /// least one digit after the dot.
    #[test]
    fn negative_number_matches_the_argparse_matcher() {
        assert!(negative_number("-1"));
        assert!(negative_number("-42"));
        assert!(negative_number("-3.5"));
        assert!(negative_number("-.5"));
        assert!(!negative_number(""));
        assert!(!negative_number("1"));
        assert!(!negative_number("abc"));
        assert!(!negative_number("-"));
        assert!(!negative_number("-x"));
        assert!(!negative_number("-1a"));
        assert!(!negative_number("-."));
        assert!(!negative_number("-3."));
        assert!(!negative_number("-x.5"));
        assert!(!negative_number("-1.2.3"));
    }

    /// A dash opens an option (argparse's prefix char), except the bare `-`
    /// (length 1 is a positional) and a negative number, and `--`, which is
    /// an option word (argparse treats it as the end-of-options marker).
    #[test]
    fn looks_like_option_follows_argparse_prefix_rules() {
        assert!(looks_like_option("--flag"));
        assert!(looks_like_option("--flag=1"));
        assert!(looks_like_option("-x"));
        assert!(looks_like_option("--"));
        assert!(!looks_like_option(""));
        assert!(!looks_like_option("x"));
        assert!(!looks_like_option("-"));
        assert!(!looks_like_option("-1"));
        assert!(!looks_like_option("-3.5"));
    }

    /// A value is any word that does not open an option.
    #[test]
    fn is_value_is_the_negation_of_looks_like_option() {
        assert!(is_value("x"));
        assert!(is_value("-"));
        assert!(is_value("-1"));
        assert!(is_value("-3.5"));
        assert!(!is_value("--flag"));
        assert!(!is_value("-x"));
        assert!(!is_value("--"));
    }

    /// The request monitor is on by default: `--no-monitor` is the one
    /// off switch (the config file's `monitor: false` maps to the same word).
    #[test]
    fn no_monitor_defaults_off_and_flag_sets_it() {
        let parsed = super::parse_server_cli(&[]).unwrap_or_else(|err| panic!("no words parse: {err}"));
        assert!(!parsed.args.no_monitor, "the monitor is on by default");
        let parsed = super::parse_server_cli(&["--no-monitor".to_string()])
            .unwrap_or_else(|err| panic!("the flag parses: {err}"));
        assert!(parsed.args.no_monitor, "--no-monitor turns the monitor off");
        assert!(super::schema::is_server_option("monitor"), "monitor is a server option");
    }

    /// Only a `--flag=VALUE` word whose flag is longer than `--` splits:
    /// `--` alone ends options and takes no explicit value, a single-dash
    /// word is no long option, and a positional keeps its `=`.
    #[test]
    fn normalise_splits_only_long_double_dash_flags() {
        assert_eq!(normalise(&words(&["--port=8080"])), words(&["--port", "8080"]));
        assert_eq!(normalise(&words(&["--=x"])), words(&["--=x"]));
        assert_eq!(normalise(&words(&["-=x"])), words(&["-=x"]));
        assert_eq!(normalise(&words(&["-x=1"])), words(&["-x=1"]));
        assert_eq!(normalise(&words(&["a=1"])), words(&["a=1"]));
        assert_eq!(normalise(&words(&["--", "-1", "x"])), words(&["--", "-1", "x"]));
    }
}
