//! Command-line argument parsing and its precedence over the config file
//! (`docs/plan.md` §3).
//!
//! The server's own options are parsed by `clap`; the unknown `--flags` pass
//! through to the engine as typed words, like `config.py`'s
//! `parse_known_args` + `split_engine_extras`.

use clap::{CommandFactory, Parser};

use crate::schema::{error, ConfigError};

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

/// The parsed server options plus the engine words the unknown flags became.
#[derive(Debug, Clone)]
pub struct Parsed {
    pub args: ServerArgs,
    pub engine_words: Vec<String>,
}

/// The addresses that mean "this PC only" (`serve.security.LOOPBACK_NAMES`).
const LOOPBACK_NAMES: &[&str] = &["localhost", "127.0.0.1", "::1"];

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
        match word.strip_prefix("--").and_then(|body| {
            let name = body.split('=').next().unwrap_or(body);
            known.iter().find(|(known, _)| known == name).map(|(_, takes)| *takes)
        }) {
            Some(true) => {
                words.push(word.clone());
                if !word.contains('=') && cli.get(i + 1).is_some_and(|next| !next.starts_with('-')) {
                    i += 1;
                    words.push(cli[i].clone());
                }
            }
            Some(false) => words.push(word.clone()),
            None => extras.push(word.clone()),
        }
        i += 1;
    }
    let mut full = vec!["basalt-serve".to_string()];
    full.extend(words);
    let args = ServerArgs::try_parse_from(full).map_err(|e| error(format!("arguments: {e}")))?;
    Ok(Parsed {
        args,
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
