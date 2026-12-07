//! Command-line argument parsing and its precedence over the config file
//! (`docs/plan.md` §3).
//!
//! The server's own options are parsed by `clap`; the unknown `--flags` pass
//! through to the engine as typed words, like `config.py`'s
//! `parse_known_args` + `split_engine_extras`.

use clap::{CommandFactory, Parser};
use serde_json::Value;

use crate::sampling::{self, SamplingValue};
use crate::schema::{self, error, ConfigError, ConfigFile};

/// The server's own command-line options; a `--config` file names the same
/// options without the dashes.
#[derive(Debug, Clone, Parser, Default)]
pub struct ServerArgs {
    /// the TCP port to listen on
    #[arg(long, default_value_t = 8080)]
    pub port: u16,
    /// the address to listen on: 127.0.0.1 = this PC only
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    /// the JSON file of server, engine and model settings
    #[arg(long)]
    pub config: Option<String>,
    /// let a model whose cards are all free load beside the loaded ones
    #[arg(long)]
    pub co_resident: bool,
    /// a process the router did not start holding more of this on a card takes it; 0 = off
    #[arg(long, default_value_t = 4096)]
    pub outside_mib: i64,
    /// MiB across which a switched-away model may park in RAM; 0 = off
    #[arg(long, default_value_t = 0)]
    pub model_cache_mib: i64,
    /// MiB the router keeps free outside the models; 0 = off
    #[arg(long, default_value_t = 0)]
    pub ram_reserve_mib: i64,
    /// the most requests that run at once
    #[arg(long)]
    pub max_running: Option<u32>,
    /// run a scripted engine instead of the model
    #[arg(long)]
    pub mock_engine: bool,
    /// the key required on /v1/*; command line only
    #[arg(long, default_value = "")]
    pub api_key: String,
    /// read the API key from the first line of this file; command line only
    #[arg(long, default_value = "")]
    pub api_key_file: String,
}

/// The parsed command line: the server's typed options, the words as given
/// and the engine words the unknown flags became. The merge in
/// [`model_settings`] reads the words with the config file's behind them,
/// so the command line wins over the file.
#[derive(Debug, Clone)]
pub struct Cli {
    pub args: ServerArgs,
    pub words: Vec<String>,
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

/// Parse the server's command line (`cli` without the program name). Words a
/// server option does not consume pass through as engine words.
///
/// # Errors
/// A bad server option, or a first engine word that is not a flag.
pub fn parse_server_cli(cli: &[String]) -> Result<Parsed, ConfigError> {
    let known = long_options();
    let mut words: Vec<String> = Vec::new();
    let mut extras: Vec<String> = Vec::new();
    let mut i = 0;
    while i < cli.len() {
        let word = &cli[i];
        let Some(name) = word
            .strip_prefix("--")
            .map(|body| body.split('=').next().unwrap_or(body))
        else {
            extras.push(word.clone());
            i += 1;
            continue;
        };
        if let Some(takes) = known.iter().find(|(opt, _)| opt == name).map(|(_, takes)| *takes) {
            words.push(word.clone());
            if takes && !word.contains('=') && cli.get(i + 1).is_some_and(|next| !looks_like_option(next)) {
                i += 1;
                words.push(cli[i].clone());
            }
        } else if schema::is_server_option(name) {
            // a server option `clap` does not carry: consumed here, its words
            // join the file's in `model_settings`
            if schema::server_option_takes_value(name)
                && !word.contains('=')
                && cli.get(i + 1).is_some_and(|next| !looks_like_option(next))
            {
                i += 1;
            }
        } else {
            extras.push(word.clone());
        }
        i += 1;
    }
    let mut full = vec!["basalt-serve".to_string()];
    full.extend(words);
    let args = ServerArgs::try_parse_from(full).map_err(|e| error(format!("arguments: {e}")))?;
    Ok(Parsed {
        args,
        words: cli.to_vec(),
        engine_words: split_engine_extras(&extras)?,
    })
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
            words.get(i + 1).filter(|v| !v.starts_with('-')).map(|v| (*v).clone())
        } else {
            None
        }
    })
}

/// The state a `--name` / `--no-name` switch pair ends in in `words`, the
/// last occurrence winning; `None` leaves it at its default (on).
fn last_switch(words: &[String], name: &str) -> Option<bool> {
    let yes = format!("--{name}");
    let no = format!("--no-{name}");
    match (
        words.iter().rposition(|w| w == &yes),
        words.iter().rposition(|w| w == &no),
    ) {
        (None, None) => None,
        (Some(_), None) => Some(true),
        (None, Some(_)) => Some(false),
        (Some(y), Some(n)) => Some(y > n),
    }
}

/// One model's settings as the router will read them: the config file's
/// words for this model with the command line over them (`serve.config.
/// parse_settings`). The engine reads flags in order and a later one wins,
/// so `argv` holds the file's server and model options with the command
/// line's words behind them; a repeatable option given on the command line
/// replaces the file's instead of joining them.
#[derive(Debug, Clone)]
pub struct ModelSettings {
    /// the server's own options the command line typed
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
    /// the entry's `gpu` as written (the placements parser lands next)
    pub gpu_raw: Option<Value>,
    /// the entry's `placements` as written (the placements parser lands next)
    pub placements_raw: Option<Value>,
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
        while i < self.argv.len() {
            if self.argv[i] == flag {
                let mut j = i + 1;
                while j < self.argv.len() && !self.argv[j].starts_with("--") {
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

    /// The TCP port to listen on.
    #[must_use]
    pub fn port(&self) -> u16 {
        self.get("--port")
            .and_then(|v| v.parse().ok())
            .unwrap_or(self.args.port)
    }

    /// The address to listen on.
    #[must_use]
    pub fn host(&self) -> &str {
        self.get("--host").map_or(self.args.host.as_str(), |h| h)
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

    /// The launch default of the request's `reasoning_budget_tokens` (Python
    /// `a.reasoning_budget_tokens`): `None` leaves the request to decide.
    #[must_use]
    pub fn reasoning_budget_tokens(&self) -> Option<sampling::Seed> {
        sampling::given(&self.argv, "--reasoning-budget-tokens").and_then(|text| sampling::budget_count(text).ok())
    }

    /// True when every slot's KV comes from the pool (Python `a.kv_pool`):
    /// on by default, `--no-kv-pool` gives each slot its own.
    #[must_use]
    pub fn kv_pool(&self) -> bool {
        last_switch(&self.argv, "kv-pool").unwrap_or(true)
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
    if cli.args.config.is_none() && file.models.is_empty() {
        return Ok(vec![merged_settings(
            &cli.args,
            cli_flag(&cli.words, "--model"),
            None,
            None,
            &[],
            &[],
            cli,
        )?]);
    }
    reject_model_cli_with_config(
        cli_flag(&cli.words, "--model").as_deref(),
        cli_flag(&cli.words, "--alias").as_deref(),
    )?;
    if let Some(i) = file.models.iter().position(|entry| entry.placements_raw.is_some()) {
        if !(cli.args.co_resident || file.server_argv.iter().any(|w| w == "--co-resident")) {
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
                &cli.args,
                Some(entry.path.clone()),
                entry.gpu_raw.clone(),
                entry.placements_raw.clone(),
                &model_words,
                &engine_words,
                cli,
            )
        })
        .collect()
}

/// One model's merged words and engine words: the file's words first (a
/// repeatable option the command line gave drops its file groups), the
/// command line's words last so they win; then the engine words each side
/// adds, `--max-running` and `--kv-pool off` going to the side that gave
/// them (`serve.config.parse_settings`, its `argparse` re-parse included).
///
/// # Errors
/// The Python's `argparse` text for a sampling value, a slot count, a
/// budget or an answer room the merged words give badly.
#[allow(clippy::too_many_arguments)] // the merge's own parts, read once each
fn merged_settings(
    args: &ServerArgs,
    path: Option<String>,
    gpu_raw: Option<Value>,
    placements_raw: Option<Value>,
    model_words: &[String],
    engine_words: &[String],
    cli: &Cli,
) -> Result<ModelSettings, ConfigError> {
    let mut merged: Vec<String> = Vec::new();
    let mut i = 0;
    while i < model_words.len() {
        let replaced = flag_name(&model_words[i])
            .is_some_and(|name| schema::is_repeatable_option(name) && cli_gave_flag(&cli.words, name));
        if replaced {
            i += 1;
            while i < model_words.len() && !model_words[i].starts_with("--") {
                i += 1;
            }
            continue;
        }
        merged.push(model_words[i].clone());
        i += 1;
    }
    merged.extend(cli.words.iter().cloned());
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
    if last_switch(&merged, "kv-pool") == Some(false) {
        let words = ["--kv-pool".to_string(), "off".to_string()];
        if cli_gave_flag(&cli.words, "no-kv-pool") {
            cli_words.extend(words);
        } else {
            file_words.extend(words);
        }
    }
    sampling::check_launch_values(&merged)?;
    Ok(ModelSettings {
        args: args.clone(),
        path,
        argv: merged,
        file_words,
        cli_words,
        cli_source: cli.words.clone(),
        skipped: Vec::new(),
        gpu_raw,
        placements_raw,
    })
}
