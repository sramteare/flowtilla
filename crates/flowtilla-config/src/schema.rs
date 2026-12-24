//! The one config schema: file format, sections, version, defaults, precedence
//! and refused keys (single source, `docs/plan.md` §3).
//!
//! The JSON file `{"version": 2, "server": {...}, "engine": {...}, "models":
//! [{...}]}` read into typed structs, ported from `serve/config.py`. Settings
//! become command-line words (as the Python does), so every command-line check
//! applies to a file setting too. A model entry's `placements` (and its `gpu`)
//! stay the raw `serde_json::Value`: the placements parser lands with the
//! integration step.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::placements;
use crate::profile::{self, BackendKind, CardIndexSpace, EngineProfile};

/// The config file's "version"; a file without one is this format's first.
pub const CONFIG_VERSION: i64 = 2;

/// What a model serves (P6.10 slice 2a, beyond parity): chat (the default) or a service.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModelKind {
    /// A chat model: today's behaviour.
    #[default]
    Chat,
    /// An embeddings service (`POST /v1/embeddings`), allowed only with `--services`.
    Embeddings,
    /// A speech-to-text service (`POST /v1/audio/transcriptions`),
    /// allowed only with `--services`.
    Asr,
}

impl ModelKind {
    #[must_use]
    pub const fn config_word(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Embeddings => "embeddings",
            Self::Asr => "asr",
        }
    }
}

/// A model entry's own options, and what it may also inherit from "engine".
pub const MODEL_OPTIONS: &[&str] = &[
    "engine-bin",
    "gpu",
    "gpu-mode",
    "gpu-share",
    "vision",
    "max-running",
    "kv-pool",
    "idle-sleep",
    "idle-unload",
    "min-free-vram-mib",
    "vram-budget-mib",
    "grow-evict",
    "kind",
    "fit-max-tokens",
    "wire-tap",
    "allow-unverified-engine",
    "grammar",
    "reasoning-effort",
    "reasoning-budget-tokens",
    "thinking-loop-tokens",
    "answer-room",
    "temperature",
    "top-p",
    "top-k",
    "min-p",
    "presence-penalty",
    "frequency-penalty",
    "repetition-penalty",
    "penalty-last-n",
    "seed",
    "video-max-tokens",
];

/// The migration command a v1 file is refused with, as `serve/config.py`
/// prints it (the tool itself lives in the engine's repository).
const MIGRATION_TOOL: &str = "tools/migrations/config_v1_to_v2.py";

const ENTRY_OPTIONS: &[&str] = &["model", "alias"];
const CONFIG_PATHS: &[&str] = &["model", "tokenizer", "image-dir", "engine-bin", "wire-tap"];

/// A refused config: the Python `ValueError` text, carried verbatim.
///
/// A `String` alias: the module-cycle gate (`tools/check.sh cycles`, plan
/// §7.11) reads an `impl` item that names its own type as a cycle, so the
/// error carries no methods of ours; build it with [`error`].
pub type ConfigError = String;

/// The text of a refused config.
pub(crate) fn error(text: impl Into<String>) -> ConfigError {
    text.into()
}

/// What one server option is: a switch, a `--no-` switch, one value, or a
/// repeatable value (`argparse` actions in the Python).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OptKind {
    Switch,
    BoolOpt,
    Value,
    Append,
}

/// The server's own options (names without the dashes), apart from `--config`
/// and `--help`: what `serve_options()` reads off the argparse parser.
fn server_option(name: &str) -> Option<OptKind> {
    let kind = match name {
        "allow-unverified-engine"
        | "card-share"
        | "co-resident"
        | "debug"
        | "fit-max-tokens"
        | "force-call-on-reopen"
        | "grow-evict-idle"
        | "image-remote-only"
        | "lazy"
        | "mock-engine"
        | "open"
        | "placed-holds"
        | "replace-drain"
        | "request-lines"
        | "services"
        | "totals-reset" => OptKind::Switch,
        "grammar" | "grow-evict" | "monitor" | "no-grammar" | "no-grow-evict" | "no-kv-pool" => OptKind::BoolOpt,
        "allowed-host" | "cors-origin" | "image-dir" | "image-url-host" | "script" => OptKind::Append,
        "alias"
        | "answer-room"
        | "api-key"
        | "api-key-file"
        | "audio-max-mib"
        | "cost-cache-hit"
        | "cost-cache-write"
        | "cost-in"
        | "cost-out"
        | "dynatemp-exponent"
        | "dynatemp-max"
        | "dynatemp-min"
        | "engine-bin"
        | "frequency-penalty"
        | "gbnf-grammar"
        | "gpu"
        | "gpu-mode"
        | "gpu-share"
        | "grow-evict-cooldown-s"
        | "grow-evict-idle-s"
        | "host"
        | "idle-sleep"
        | "idle-unload"
        | "kind"
        | "kv-pool"
        | "max-payload-mib"
        | "max-running"
        | "min-free-vram-mib"
        | "min-p"
        | "model"
        | "model-cache-mib"
        | "more-samplers"
        | "outside-mib"
        | "penalty-last-n"
        | "port"
        | "presence-penalty"
        | "reasoning-budget-tokens"
        | "reasoning-effort"
        | "repetition-penalty"
        | "replace-drain-wait-s"
        | "replace-grace"
        | "seed"
        | "session-headers"
        | "smoothing-curve"
        | "smoothing-factor"
        | "stop-drain-s"
        | "swap-fairness"
        | "swap-policy"
        | "temperature"
        | "thinking-loop-tokens"
        | "tokenizer"
        | "top-a"
        | "top-k"
        | "top-p"
        | "totals-file"
        | "tfs"
        | "typical"
        | "video-max-tokens"
        | "vision"
        | "vram-budget-mib"
        | "wire-tap"
        | "xtc-probability"
        | "xtc-threshold" => OptKind::Value,
        _ => return None,
    };
    Some(kind)
}

/// True when `name` (without the dashes) is one of the server's own options.
#[must_use]
pub fn is_server_option(name: &str) -> bool {
    server_option(name).is_some()
}

/// The option strings `argparse` names a switch by in a refusal: a
/// `BooleanOptionalAction` is named with both its forms.
pub(crate) fn server_option_forms(name: &str) -> String {
    match server_option(name) {
        Some(OptKind::BoolOpt) => format!("--{name}/--no-{name}"),
        Some(OptKind::Switch | OptKind::Value | OptKind::Append) | None => format!("--{name}"),
    }
}

/// True when `--name` on the command line carries its value with it.
pub(crate) fn server_option_takes_value(name: &str) -> bool {
    matches!(server_option(name), Some(OptKind::Value | OptKind::Append))
}

/// True when `name` is repeatable: the command line's values replace the
/// file's instead of joining them.
pub(crate) fn is_repeatable_option(name: &str) -> bool {
    server_option(name) == Some(OptKind::Append)
}

fn is_model_option(name: &str) -> bool {
    MODEL_OPTIONS.contains(&name)
}

fn is_entry_option(name: &str) -> bool {
    ENTRY_OPTIONS.contains(&name)
}

/// One entry of "models" (Python `ModelEntry`). `placements` is the entry's
/// "placements" parsed (`serve.config.placement_words`): one placement per
/// card a shape stands for, each with its option words; empty when the entry
/// gives none (its `gpu` is then an ordinary model option in `argv`).
#[derive(Debug, Clone, Default)]
pub struct ModelEntry {
    pub path: String,
    pub argv: Vec<String>,
    pub shared_words: Vec<String>,
    pub own_words: Vec<String>,
    pub placements: Vec<placements::Placement>,
}

/// A loaded `--config` file (Python `ConfigFile`).
#[derive(Debug, Clone, Default)]
pub struct ConfigFile {
    pub server_argv: Vec<String>,
    pub models: Vec<ModelEntry>,
}

/// What the router hands an engine at launch that the profile's template does
/// not carry: the model's own words, and the card settings its entry gave.
///
/// These are the model-level settings. An entry that gives `placements` instead
/// is refused for giving `gpu`, `gpu-mode` or `gpu-share` alongside them
/// (`load_model_entry`), so those three are empty here and the router reads them
/// off the [`placements::Placement`] it chose
/// (`ModelEntry::placements`); `vision` is not in that clash and stays here.
///
/// Python: no counterpart as a whole — `serve/` builds these words at the call
/// (`docs/plan.md` §3). P0a folds them into the engine's `LaunchSpec`.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct LaunchOptions {
    /// The ROUTER's entry words (`ModelEntry::argv`: `--alias`, `--gpu`,
    /// `--gpu-share`, `--max-running`, the sampling defaults). They never go on
    /// a child engine's command line: vLLM and llama-server exit on words they
    /// do not know (LB1 review, HIGH). The engine's own words are
    /// [`LaunchOptions::engine_words`].
    pub flags: Vec<String>,
    /// The model's own engine words (`ModelEntry::shared_words` then
    /// `ModelEntry::own_words`: ctx-size, mmproj, ...), which a profile-driven
    /// launch appends to the child's argv.
    ///
    /// Python: the order is `serve/config.py`'s — the kept shared engine words
    /// then the entry's own (`kept + entry.own_words`, `model_settings`; the
    /// `ModelEntry` is built `s_words, own_words`).
    pub engine_words: Vec<String>,
    /// The `--gpu-mode` the entry gave, `None` when it gave none or when its
    /// `placements` give the cards themselves.
    pub gpu_mode: Option<String>,
    /// The per-card shares of `--gpu-share`, empty when the entry gave none or
    /// when its `placements` give the cards themselves.
    pub shares: Vec<f64>,
    /// The `--vision` the entry gave, `None` when it gave none.
    pub vision: Option<String>,
}

/// One model as the router runs it: its entry, the engine that runs it, the
/// profile that drives it, and what a launch needs.
///
/// Python: no counterpart — `serve/` drives Basalt alone and in code, so a model
/// is just its entry (`docs/plan.md` §3, §4).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ModelSpec {
    /// The model's config entry, as parsed.
    pub entry: ModelEntry,
    /// Which engine runs it.
    pub backend: BackendKind,
    /// The profile that drives it, `None` for a Basalt model: Basalt is driven
    /// in code over its stdin/stdout protocol (`docs/plan.md` §4), so it has no
    /// profile.
    pub profile: Option<EngineProfile>,
    /// The model's name: its `--alias`, else its model file's name, else
    /// "basalt" — what `/v1/models` lists and what a profile's `{alias}` fills
    /// in (`serve/server.py`, `flowtilla_router::registry::SlotEntry::name`).
    pub name: String,
    /// What the router hands the engine at launch beyond the profile's template.
    pub launch: LaunchOptions,
    /// Which numbering the model's card numbers use: the profile's, or the
    /// router's hardware layer's when the model has no profile.
    pub card_index: CardIndexSpace,
}

/// A loaded `--config` file: what the file said, the profiles it named, and the
/// models it named with their engines resolved.
///
/// Python: no counterpart — the Python reads no `"profiles"` section
/// (`docs/plan.md` §3).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct LoadedConfig {
    /// The file as `load_config_file` reads it.
    pub file: ConfigFile,
    /// Every profile the file named, keyed by the name it writes inside itself,
    /// which is the word a model entry's "profile" names.
    pub profiles: BTreeMap<String, EngineProfile>,
    /// Every model, in the file's order, with its engine resolved.
    pub models: Vec<ModelSpec>,
}

/// One entry of "models" as the file wrote it: its `ModelEntry`, and the
/// "backend" and "profile" words it named, which the caller resolves against the
/// "profiles" section.
struct RawEntry {
    entry: ModelEntry,
    backend: Option<String>,
    profile: Option<String>,
}

/// `os.path.expanduser`: a leading `~` as the home directory.
fn expanduser(item: &str) -> String {
    let home = std::env::var("HOME").ok();
    match (home, item) {
        (Some(home), "~") => home,
        (Some(home), rest) => match rest.strip_prefix("~/") {
            Some(tail) => format!("{home}/{tail}"),
            None => item.to_string(),
        },
        (None, _) => item.to_string(),
    }
}

/// The text of a string or number (`str(item)` in the Python).
fn scalar(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other @ (Value::Null | Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_)) => {
            other.to_string()
        }
    }
}

fn is_scalar(value: &Value) -> bool {
    !value.is_boolean() && (value.is_string() || value.is_number())
}

/// `json.dumps(value)` (the Python's separators, with the space after `", "`).
fn json_text(value: &Value) -> String {
    match value {
        Value::Array(items) => {
            format!("[{}]", items.iter().map(json_text).collect::<Vec<_>>().join(", "))
        }
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("{}: {}", json_text(&Value::String(k.clone())), json_text(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other @ (Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_)) => other.to_string(),
    }
}

/// `serve.engine.vision.vision_mode`: one of `VISION_MODES` or a GPU number,
/// the placements parser's typed one; a refusal names the value as Python's
/// `repr` writes it.
fn vision_mode(value: &Value) -> Result<String, String> {
    placements::vision_mode(value).map_or_else(
        || {
            Err(format!(
                "{} (got {})",
                placements::VISION_USAGE,
                placements::py_repr(value)
            ))
        },
        |mode| Ok(mode.to_string()),
    )
}

/// The `answer_room` argparse type: `auto`, or a whole number of tokens >= 0.
pub(crate) fn answer_room(text: &str) -> Result<String, String> {
    if text == "auto" {
        return Ok(text.to_string());
    }
    match text.parse::<i64>() {
        Ok(n) if n >= 0 => Ok(n.to_string()),
        _ => Err(format!("expected auto or a whole number of tokens >= 0, not '{text}'")),
    }
}

/// Refuse an empty or whitespace-only `engine-bin` at this occurrence,
/// before path joining - every occurrence, even one an entry overrides.
fn blank_engine_bin(where_: &str, key: &str, value: &Value, detail: &str) -> Result<(), ConfigError> {
    if let Value::String(text) = value {
        if text.trim().is_empty() {
            return Err(error(format!(
                "{where_}.{key}: an empty value is not an engine binary ({detail})"
            )));
        }
    }
    Ok(())
}

/// The refusal for a `kv-pool` value Basalt 0.8+ does not take.
pub(crate) const KV_POOL_USAGE: &str =
    r#"kv-pool: "on", "full" or a token count (300000, "300k", "1M"); false/off is gone since Basalt 0.8"#;

/// The one `kv-pool` value check, used by the config-file path
/// (`option_words`) and the command-line path (`cli::parse_server_cli` and
/// `cli::merge_once`): `"on"` and `"full"` as given, or a token count -
/// digits alone, or digits with a `k` (x1000) or `M` (x1000000) suffix - of
/// a positive number, passed as given. Anything else refuses with
/// [`KV_POOL_USAGE`]. A JSON `true` is handled by the file path as `"on"`
/// before this is called; the text `"true"` is not a value.
pub(crate) fn kv_pool_value(text: &str) -> Result<String, String> {
    if text == "on" || text == "full" {
        return Ok(text.to_string());
    }
    let digits = text
        .strip_suffix('k')
        .or_else(|| text.strip_suffix('M'))
        .unwrap_or(text);
    let positive =
        !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) && !digits.trim_start_matches('0').is_empty();
    if positive {
        Ok(text.to_string())
    } else {
        Err(KV_POOL_USAGE.to_string())
    }
}

/// The `--kv-pool` words of one config-file value: JSON `true` is `"on"`,
/// a string or number goes through [`kv_pool_value`], anything else refuses.
fn kv_pool_words(where_: &str, key: &str, value: &Value, flag: &str) -> Result<Vec<String>, ConfigError> {
    let text = match value {
        Value::Bool(true) => return Ok(vec![flag.to_string(), "on".to_string()]),
        Value::String(text) => text.clone(),
        Value::Number(number) => number.to_string(),
        Value::Bool(false) | Value::Null | Value::Array(_) | Value::Object(_) => {
            return Err(error(format!("{where_}.{key}: {KV_POOL_USAGE}")));
        }
    };
    kv_pool_value(&text).map_or_else(
        |e| Err(error(format!("{where_}.{key}: {e}"))),
        |word| Ok(vec![flag.to_string(), word]),
    )
}

/// The `--vram-budget-mib` words of one config-file value: an integer MiB `> 0` (every card), or an object of card
/// numbers (digits, no leading zero) to MiB `> 0`, rendered as `CARD:MIB` pairs sorted by card number.
fn vram_budget_words(where_: &str, key: &str, value: &Value, flag: &str) -> Result<Vec<String>, ConfigError> {
    let refusal = || {
        error(format!(
            "{where_}.{key}: an integer MiB > 0 or an object of card numbers to MiB, not {}",
            placements::py_repr(value)
        ))
    };
    if let Some(object) = value.as_object() {
        let mut cards = Vec::new();
        for (card, mib) in object {
            if card.is_empty()
                || !card.bytes().all(|byte| byte.is_ascii_digit())
                || (card.len() > 1 && card.starts_with('0'))
            {
                return Err(refusal());
            }
            let Ok(card) = card.parse::<u32>() else {
                return Err(refusal());
            };
            let Some(mib) = mib.as_u64().filter(|mib| *mib > 0) else {
                return Err(refusal());
            };
            cards.push((card, mib));
        }
        if cards.is_empty() {
            return Err(refusal());
        }
        cards.sort_by_key(|(card, _)| *card);
        let text = cards
            .into_iter()
            .map(|(card, mib)| format!("{card}:{mib}"))
            .collect::<Vec<_>>()
            .join(",");
        return Ok(vec![flag.to_string(), text]);
    }
    let Some(mib) = value.as_u64().filter(|mib| *mib > 0) else {
        return Err(refusal());
    };
    Ok(vec![flag.to_string(), mib.to_string()])
}

fn budget_or_kind_words(
    where_: &str,
    key: &str,
    value: &Value,
    flag: &str,
    name: &str,
) -> Result<Vec<String>, ConfigError> {
    match name {
        "kind" => kind_words(where_, key, value, flag),
        _ => vram_budget_words(where_, key, value, flag),
    }
}

/// The `--kind` words of one config-file value.
fn kind_words(where_: &str, key: &str, value: &Value, flag: &str) -> Result<Vec<String>, ConfigError> {
    match value.as_str() {
        Some(text) if text == "chat" || text == "embeddings" || text == "asr" => {
            Ok(vec![flag.to_string(), text.to_string()])
        }
        _ => Err(error(format!(
            "{where_}.{key}: \"chat\", \"embeddings\" or \"asr\", not {}",
            placements::py_repr(value)
        ))),
    }
}

/// The command-line words of the `monitor` server key: on by default and
/// the only off form is `--no-monitor`, so `true` needs no word and
/// `false` becomes the one switch.
fn monitor_words(where_: &str, key: &str, value: &Value) -> Result<Vec<String>, ConfigError> {
    match value {
        Value::Bool(true) => Ok(Vec::new()),
        Value::Bool(false) => Ok(vec!["--no-monitor".to_string()]),
        Value::Null | Value::Number(_) | Value::String(_) | Value::Array(_) | Value::Object(_) => {
            Err(error(format!("{where_}.{key}: true or false")))
        }
    }
}

/// The command-line words of one server option from a config file, so every
/// command-line check applies.
fn option_words(
    where_: &str,
    key: &str,
    value: &Value,
    kind: OptKind,
    here: &Path,
) -> Result<Vec<String>, ConfigError> {
    let name = placements::config_name(key);
    let flag = format!("--{name}");
    if name == "wire-tap" {
        if let Value::String(text) = value {
            if text.trim().is_empty() {
                return Err(error(format!(
                    "{where_}.{key}: an empty value is not a wire-tap directory"
                )));
            }
        }
    }
    if name == "vision" {
        return vision_mode(value)
            .map(|mode| vec!["--vision".to_string(), mode])
            .map_err(|e| error(format!("{where_}.{key}: {e}")));
    }
    if name == "answer-room" {
        if value.is_boolean() || !(value.is_string() || value.is_i64() || value.is_u64()) {
            return Err(error(format!(
                "{where_}.{key}: \"auto\" or a whole number of tokens (0 = none), not {}",
                placements::py_repr(value)
            )));
        }
        let text = scalar(value);
        return match answer_room(&text) {
            Ok(room) => Ok(vec![flag, room]),
            Err(e) => Err(error(format!("{where_}.{key}: {e}"))),
        };
    }
    if name == "kv-pool" {
        return kv_pool_words(where_, key, value, &flag);
    }
    if name == "no-kv-pool" {
        return Err(error(format!("{where_}.{key}: {KV_POOL_USAGE}")));
    }
    if name == "monitor" {
        return monitor_words(where_, key, value);
    }
    if name == "vram-budget-mib" || name == "kind" {
        return budget_or_kind_words(where_, key, value, &flag, &name);
    }
    if (name == "gpu" || name == "gpu-share") && value.is_array() {
        let items = match value {
            Value::Array(items) => items,
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Object(_) => {
                return Err(error("gpu: a number, a list of numbers or a string".to_string()))
            }
        };
        if !items.iter().all(Value::is_number) {
            return Err(error(format!(
                "{where_}.{key}: a number, a list of numbers or a string"
            )));
        }
        return Ok(vec![flag, items.iter().map(scalar).collect::<Vec<_>>().join(",")]);
    }
    let items: Vec<&Value> = match kind {
        OptKind::Switch | OptKind::BoolOpt => {
            return match value {
                Value::Bool(true) => Ok(vec![flag]),
                Value::Bool(false) if kind == OptKind::Switch => Ok(vec![]),
                Value::Bool(false) => Ok(vec![format!("--no-{name}")]),
                Value::Null | Value::Number(_) | Value::String(_) | Value::Array(_) | Value::Object(_) => {
                    Err(error(format!("{where_}.{key}: true or false")))
                }
            };
        }
        OptKind::Append => match value {
            Value::Array(items) => items.iter().collect(),
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Object(_) => {
                vec![value]
            }
        },
        OptKind::Value => {
            if value.is_array() {
                return Err(error(format!("{where_}.{key}: one value, not a list")));
            }
            vec![value]
        }
    };
    let mut words: Vec<String> = Vec::new();
    for item in items {
        if !is_scalar(item) {
            return Err(error(format!(
                "{where_}.{key}: expected a string or number, not {}",
                placements::py_repr(item)
            )));
        }
        let mut text = scalar(item);
        // A bare `engine-bin` name (no '/', not '~') keeps the PATH lookup,
        // as the command line's `--engine-bin basalt` does; other paths, and
        // every other CONFIG_PATHS name, resolve against the config dir.
        if CONFIG_PATHS.contains(&name.as_str())
            && !text.is_empty()
            && !(name == "engine-bin" && !text.contains('/') && !text.starts_with('~'))
        {
            text = here.join(expanduser(&text)).to_string_lossy().into_owned();
        }
        words.push(flag.clone());
        words.push(text);
    }
    Ok(words)
}

/// The engine words for one config entry: a switch is `true` (the flag) or
/// false (nothing), a string or number is one value, and a flag that takes
/// several values is a list of exactly that many.
fn engine_words(key: &str, value: &Value) -> Result<Vec<String>, ConfigError> {
    let name = placements::config_name(key);
    let flag = format!("--{name}");
    if let Value::Bool(on) = value {
        return Ok(if *on { vec![flag] } else { Vec::new() });
    }
    let mut items: Vec<&Value> = Vec::new();
    if name == "control-vector-layer-range" {
        match value {
            Value::Array(list) if list.len() == 2 => items = list.iter().collect(),
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Object(_) | Value::Array(_) => {
                return Err(error(format!(
                    "{name} must be a list [start, end], got {}",
                    json_text(value)
                )));
            }
        }
    } else if value.is_array() {
        return Err(error(format!("{name} takes one value, got {}", json_text(value))));
    } else {
        items.push(value);
    }
    for item in &items {
        let bad = error(format!(
            "engine.{key}: expected a string or number, or true/false for a switch, not {}",
            placements::py_repr(value)
        ));
        if !is_scalar(item) || scalar(item).trim().is_empty() {
            return Err(bad);
        }
    }
    Ok(std::iter::once(flag).chain(items.iter().map(|v| scalar(v))).collect())
}

/// `api-key` in any spelling: the Python's `re.sub(r"[^a-z]", "", key.lower()).startswith("apikey")`.
fn looks_like_api_key(key: &str) -> bool {
    key.to_lowercase()
        .chars()
        .filter(char::is_ascii_lowercase)
        .collect::<String>()
        .starts_with("apikey")
}

/// `object_section`: a section that must be a JSON object.
fn object_section(value: Option<&Value>, name: &str) -> Result<Map<String, Value>, ConfigError> {
    match value {
        None => Ok(Map::new()),
        Some(Value::Object(map)) => Ok(map.clone()),
        Some(Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Array(_)) => {
            Err(error(format!("\"{name}\" must be an object")))
        }
    }
}

/// The file's object, of this format and version.
fn read_config(path: &Path) -> Result<Map<String, Value>, ConfigError> {
    let text = fs::read_to_string(path).map_err(|e| error(format!("cannot read: {e}")))?;
    let raw: Value = serde_json::from_str(&text).map_err(|e| error(format!("not valid JSON: {e}")))?;
    let Value::Object(map) = raw else {
        return Err(error(format!(
            "expected {{\"version\": {CONFIG_VERSION}, \"server\": {{...}}, \"engine\": {{...}}, \"models\": [...]}}"
        )));
    };
    let version = match map.get("version") {
        None => CONFIG_VERSION,
        Some(Value::Number(n)) => {
            let Some(n) = n.as_i64() else {
                return Err(error("\"version\" must be a whole number".to_string()));
            };
            n
        }
        Some(Value::Null | Value::Bool(_) | Value::String(_) | Value::Array(_) | Value::Object(_)) => {
            return Err(error("\"version\" must be a whole number".to_string()));
        }
    };
    if version > CONFIG_VERSION {
        return Err(error(format!(
            "this is a v{version} config; this Basalt reads v{CONFIG_VERSION}"
        )));
    }
    if version < CONFIG_VERSION || !map.contains_key("models") || map.contains_key("v") {
        let old = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let stem = old.file_stem().and_then(OsStr::to_str).unwrap_or_default();
        let suffix = old
            .extension()
            .map_or_else(String::new, |e| format!(".{}", e.to_string_lossy()));
        let new = old.with_file_name(format!("{stem}.v{CONFIG_VERSION}{suffix}"));
        return Err(error(format!(
            "Basalt requires v{CONFIG_VERSION} config, please upgrade: python3 {MIGRATION_TOOL} {} -o {}",
            old.display(),
            new.display()
        )));
    }
    let mut extra: Vec<&str> = map
        .keys()
        .filter(|k| !matches!(k.as_str(), "version" | "server" | "engine" | "profiles" | "models"))
        .map(String::as_str)
        .collect();
    extra.sort_unstable();
    if let Some(key) = extra.first() {
        return Err(error(format!("unexpected key '{key}'")));
    }
    Ok(map)
}

/// Read and check a `--config` JSON file.
///
/// `server` holds what the whole server shares; `engine` what applies to every
/// model that takes it; each entry of `models` names one model, and its
/// settings win over `engine`'s. Engine flags map to values (`true`: switch,
/// `false`: off, a list: several values). Paths are relative to the file.
///
/// # Errors
/// The Python `ValueError` text for anything the file gets wrong.
pub fn load_config_file(path: &Path) -> Result<ConfigFile, ConfigError> {
    load_config_file_with_cards(path, 0)
}

/// `load_config_file` with the server's card count, which a placement's shape
/// ("any", "all") expands over. `0`: no card to place on, what a server
/// without GPUs (or without NVML) reads.
///
/// # Errors
/// As `load_config_file`, plus the placements refusal of a shape's cards.
pub fn load_config_file_with_cards(path: &Path, card_count: u32) -> Result<ConfigFile, ConfigError> {
    Ok(load_config(path, card_count)?.file)
}

/// `load_config_file` keeping the `"profiles"` section and resolving every
/// model's engine into a [`ModelSpec`].
///
/// # Errors
/// As `load_config_file`, plus the profile refusals: a key that is not a profile
/// setting, a placeholder that is not one of [`profile::PLACEHOLDERS`], an empty
/// `argv`, two profiles with one name, and a model entry whose "backend" and
/// "profile" do not agree.
pub fn load_config_file_with_profiles(path: &Path, card_count: u32) -> Result<LoadedConfig, ConfigError> {
    load_config(path, card_count)
}

/// The one reader: every section of the file, the `"profiles"` section parsed,
/// and each model's engine resolved against it.
fn load_config(path: &Path, card_count: u32) -> Result<LoadedConfig, ConfigError> {
    let raw = read_config(path)?;
    let server = object_section(raw.get("server"), "server")?;
    let shared = object_section(raw.get("engine"), "engine")?;
    let profiles = match raw.get("profiles") {
        None => BTreeMap::new(),
        Some(value) => profile::parse_profiles("profiles", value)?,
    };
    let entries: &Vec<Value> = match raw.get("models") {
        Some(Value::Array(items)) if !items.is_empty() && items.iter().all(Value::is_object) => items,
        Some(_) | None => {
            return Err(error(
                "\"models\" must be a list of at least one {\"model\": FILE, ...}".to_string(),
            ));
        }
    };
    for section in std::iter::once(&server)
        .chain(std::iter::once(&shared))
        .chain(entries.iter().filter_map(Value::as_object))
    {
        for key in section.keys() {
            if looks_like_api_key(key) {
                return Err(error(
                    "api-key can't be set in a config file; pass --api-key on the command line".to_string(),
                ));
            }
        }
    }
    let here = match fs::canonicalize(path) {
        Ok(p) => p.parent().map_or_else(PathBuf::new, Path::to_path_buf),
        Err(_) => PathBuf::new(),
    };

    let mut server_argv: Vec<String> = Vec::new();
    for (key, value) in &server {
        let name = placements::config_name(key);
        if name == "engine-bin" {
            return Err(error("server.engine-bin: engine-bin is set by basalt serve"));
        }
        if is_entry_option(&name) || is_model_option(&name) {
            return Err(error(format!(
                "server.{key}: a model setting, set it under \"engine\" or in a model entry"
            )));
        }
        let Some(kind) = server_option(&name) else {
            return Err(error(format!(
                "server.{key}: not a server option (engine flags go under \"engine\")"
            )));
        };
        server_argv.append(&mut option_words("server", key, value, kind, &here)?);
    }

    let mut shared_model: Vec<(String, Vec<String>)> = Vec::new();
    let mut shared_engine: Vec<(String, Vec<String>)> = Vec::new();
    for (key, value) in &shared {
        let name = placements::config_name(key);
        if name == "engine-bin" {
            blank_engine_bin("engine", key, value, "the engine section")?;
        }
        if is_entry_option(&name) {
            return Err(error(format!("engine.{key}: set it in a model entry")));
        }
        if is_model_option(&name) {
            let kind = server_option(&name).unwrap_or(OptKind::Value);
            shared_model.push((name, option_words("engine", key, value, kind, &here)?));
        } else if server_option(&name).is_some() {
            return Err(error(format!("engine.{key}: a server option, set it under \"server\"")));
        } else {
            shared_engine.push((name, engine_words(key, value)?));
        }
    }

    let mut raws: Vec<RawEntry> = Vec::new();
    for (i, entry) in entries.iter().enumerate() {
        let where_ = format!("models[{i}]");
        let Some(entry) = entry.as_object() else {
            return Err(error(
                "\"models\" must be a list of at least one {\"model\": FILE, ...}".to_string(),
            ));
        };
        raws.push(load_model_entry(
            &where_,
            entry,
            &shared_model,
            &shared_engine,
            &here,
            card_count,
        )?);
    }
    let mut models: Vec<ModelSpec> = Vec::with_capacity(raws.len());
    let mut file_models: Vec<ModelEntry> = Vec::with_capacity(raws.len());
    for (i, raw) in raws.into_iter().enumerate() {
        let spec = resolve_model(&format!("models[{i}]"), raw, &profiles)?;
        file_models.push(spec.entry.clone());
        models.push(spec);
    }
    Ok(LoadedConfig {
        file: ConfigFile {
            server_argv,
            models: file_models,
        },
        profiles,
        models,
    })
}

/// One model entry resolved: its "backend" word checked, its "profile" looked up
/// in the `"profiles"` section, then among the built-ins (the file's own wins),
/// and the rest of its [`ModelSpec`] filled in.
///
/// # Errors
/// The refusal text for a "backend" that is not one of [`profile::BACKEND_KINDS`],
/// for an `openai_child` with no "profile", for a "profile" on a Basalt model,
/// and for a "profile" that names none in the section and no built-in.
fn resolve_model(
    where_: &str,
    raw: RawEntry,
    profiles: &BTreeMap<String, EngineProfile>,
) -> Result<ModelSpec, ConfigError> {
    let RawEntry {
        entry,
        backend,
        profile: name,
    } = raw;
    let backend = match backend.as_deref() {
        None => BackendKind::default(),
        Some(word) => profile::backend_kind(word).ok_or_else(|| {
            error(format!(
                "{where_}: \"backend\": '{word}' is not one of {}",
                profile::BACKEND_KINDS.join(", ")
            ))
        })?,
    };
    let profile = match (backend, name.as_deref()) {
        (BackendKind::Basalt, None) => None,
        (BackendKind::Basalt, Some(name)) => {
            return Err(error(format!(
                "{where_}: \"profile\": '{name}' needs \"backend\": \"openai_child\"; \
                 a Basalt model has no profile"
            )));
        }
        (BackendKind::OpenAiChild, None) => {
            return Err(error(format!(
                "{where_}: \"backend\": \"openai_child\" needs a \"profile\""
            )));
        }
        (BackendKind::OpenAiChild, Some(name)) => Some(
            profiles
                .get(name)
                .cloned()
                .or_else(|| profile::builtin(name))
                .ok_or_else(|| {
                    error(format!(
                        "{where_}: \"profile\": '{name}' names no profile in \"profiles\""
                    ))
                })?,
        ),
    };
    let card_index = match &profile {
        Some(profile) => profile.card_index,
        None => CardIndexSpace::default(),
    };
    Ok(ModelSpec {
        name: model_name(&entry),
        launch: LaunchOptions {
            flags: entry.argv.clone(),
            engine_words: entry
                .shared_words
                .iter()
                .chain(entry.own_words.iter())
                .cloned()
                .collect(),
            gpu_mode: flag_value(&entry.argv, "--gpu-mode").map(str::to_string),
            shares: gpu_shares(&entry.argv),
            vision: flag_value(&entry.argv, "--vision").map(str::to_string),
        },
        entry,
        backend,
        profile,
        card_index,
    })
}

/// The model's name: its `--alias`, else its model file's name, else "basalt" —
/// what `/v1/models` lists and what a profile's `{alias}` fills in
/// (`serve/server.py`, `flowtilla_router::registry::SlotEntry::name`).
fn model_name(entry: &ModelEntry) -> String {
    if let Some(alias) = flag_value(&entry.argv, "--alias") {
        if !alias.trim().is_empty() {
            return alias.to_string();
        }
    }
    Path::new(&entry.path)
        .file_name()
        .and_then(OsStr::to_str)
        .filter(|name| !name.is_empty())
        .unwrap_or("basalt")
        .to_string()
}

/// The per-card shares of the entry's `--gpu-share`, which the config writes as
/// one comma-joined value; empty when the entry gave none.
fn gpu_shares(argv: &[String]) -> Vec<f64> {
    flag_value(argv, "--gpu-share")
        .map(|text| {
            text.split(',')
                .filter_map(|one| one.trim().parse::<f64>().ok())
                .collect()
        })
        .unwrap_or_default()
}

/// One entry of "models": the shared settings it does not override, its own,
/// and its `placements` parsed. Its "backend" and "profile" are kept as the
/// words the file wrote; [`resolve_model`] checks them against the profiles.
#[allow(clippy::too_many_arguments)] // the two shared sections, the file's dir and the card count
fn load_model_entry(
    where_: &str,
    entry: &Map<String, Value>,
    shared_model: &[(String, Vec<String>)],
    shared_engine: &[(String, Vec<String>)],
    here: &Path,
    card_count: u32,
) -> Result<RawEntry, ConfigError> {
    let model = match entry.get("model") {
        Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
        Some(
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Array(_) | Value::Object(_),
        )
        | None => {
            return Err(error(format!("{where_}: \"model\" names the model file")));
        }
    };
    let mut entry_model: Vec<(String, Vec<String>)> = Vec::new();
    let mut entry_engine: Vec<(String, Vec<String>)> = Vec::new();
    let mut placements: Vec<placements::Placement> = Vec::new();
    let (mut backend, mut profile): (Option<String>, Option<String>) = (None, None);
    for (key, value) in entry {
        let name = placements::config_name(key);
        if name == "placements" {
            placements = placements::parse_placements(where_, value, card_count).map_err(|e| error(e.message))?;
        } else if name == "backend" || name == "profile" {
            let word = match value {
                Value::String(word) if !word.trim().is_empty() => word.clone(),
                Value::Null
                | Value::Bool(_)
                | Value::Number(_)
                | Value::String(_)
                | Value::Array(_)
                | Value::Object(_) => {
                    return Err(error(format!(
                        "{where_}.{key}: expected the name of a {} as a string, not {}",
                        if name == "backend" { "engine" } else { "profile" },
                        placements::py_repr(value)
                    )));
                }
            };
            let slot = if name == "backend" { &mut backend } else { &mut profile };
            *slot = Some(word);
        } else if is_entry_option(&name) || is_model_option(&name) {
            if name == "engine-bin" {
                blank_engine_bin(where_, key, value, &format!("model \"{model}\""))?;
            }
            let kind = server_option(&name).unwrap_or(OptKind::Value);
            entry_model.push((name, option_words(where_, key, value, kind, here)?));
        } else if server_option(&name).is_some() {
            return Err(error(format!(
                "{where_}.{key}: a server option, set it under \"server\""
            )));
        } else {
            entry_engine.push((name, engine_words(key, value)?));
        }
    }
    // An entry's own `wire-tap` is for Basalt models only; the "engine"
    // section's is not refused here - it applies to the file's Basalt models.
    if entry_model.iter().any(|(k, _)| k == "wire-tap") && backend.as_deref() == Some("openai_child") {
        return Err(error(format!(
            "{where_}.wire-tap: wire-tap applies to Basalt models only (model \"{model}\", backend \"openai_child\")"
        )));
    }
    // An entry's own `engine-bin` is for Basalt models only; the "engine"
    // section's is not refused here - it applies to the file's Basalt models.
    if entry_model.iter().any(|(k, _)| k == "engine-bin") && backend.as_deref() == Some("openai_child") {
        return Err(error(format!(
            "{where_}.engine-bin: engine-bin applies to Basalt models only (model \"{model}\", backend \"openai_child\")"
        )));
    }
    if !placements.is_empty() {
        let given =
            |name: &str| entry_model.iter().any(|(k, _)| k == name) || shared_model.iter().any(|(k, _)| k == name);
        let clash: Vec<&str> = ["gpu", "gpu-mode", "gpu-share"]
            .into_iter()
            .filter(|k| given(k))
            .collect();
        if !clash.is_empty() {
            return Err(error(format!(
                "{where_}: \"placements\" gives the cards itself; {} is not used with it, \
                 at the top level or under \"engine\"",
                clash.join(", ")
            )));
        }
    }
    let kept = |shared: &[(String, Vec<String>)], own: &[(String, Vec<String>)]| {
        shared
            .iter()
            .filter(|(k, _)| !own.iter().any(|(o, _)| o == k))
            .flat_map(|(_, words)| words.clone())
            .collect::<Vec<String>>()
    };
    let argv = kept(shared_model, &entry_model)
        .into_iter()
        .chain(entry_model.iter().flat_map(|(_, words)| words.clone()))
        .collect();
    let shared_words = kept(shared_engine, &entry_engine);
    let own_words = entry_engine.iter().flat_map(|(_, words)| words.clone()).collect();
    let path = here.join(expanduser(&model)).to_string_lossy().into_owned();
    Ok(RawEntry {
        entry: ModelEntry {
            path,
            argv,
            shared_words,
            own_words,
            placements,
        },
        backend,
        profile,
    })
}

/// The word after the last `flag` (Python `serve.engine.flags.flag_value`).
#[must_use]
pub fn flag_value<'a>(words: &'a [String], flag: &str) -> Option<&'a str> {
    words
        .iter()
        .rposition(|w| w == flag)
        .and_then(|i| words.get(i + 1))
        .map(String::as_str)
}

/// The `ValueError` naming the first flag (a word starting with `--`) the
/// engine rejects; value words are not names (unchecked when the binary is
/// unreadable).
///
/// # Errors
/// The Python `ValueError` text when a word is not a known engine flag.
pub fn check_engine_flags(words: &[String], known: Option<&BTreeSet<String>>, where_: &str) -> Result<(), ConfigError> {
    for word in words {
        if matches!(word.as_str(), "--gpu" | "--gpu-mode" | "--gpu-share") {
            let name = word.trim_start_matches('-');
            return Err(error(format!(
                "{where_}: {name} is a server setting ({word}, or \"{name}\" in a model entry)"
            )));
        }
        if let Some(known) = known {
            if word.starts_with("--") && !known.contains(word) {
                return Err(error(format!("{where_}: {word} is not an engine flag")));
            }
        }
    }
    Ok(())
}

/// Refuse two model entries answering to one alias (`serve/server.py`'s
/// check before the server listens).
///
/// # Errors
/// The Python `fail()` text when an alias names two models.
pub fn check_duplicate_aliases(cfg: &ConfigFile) -> Result<(), ConfigError> {
    let aliases: Vec<&str> = cfg
        .models
        .iter()
        .filter_map(|m| flag_value(&m.argv, "--alias"))
        .collect();
    for alias in &aliases {
        if aliases.iter().filter(|a| **a == *alias).count() > 1 {
            return Err(error(format!(
                "--config: '{alias}' names two models: give each its own alias"
            )));
        }
    }
    Ok(())
}

/// `words` as `[flag, value, ...]` groups, each starting at a word that
/// begins with `--` (`serve.config.engine_groups`).
#[must_use]
pub fn engine_groups(words: &[String]) -> Vec<Vec<String>> {
    let mut groups: Vec<Vec<String>> = Vec::new();
    for word in words {
        if word.starts_with("--") || groups.is_empty() {
            groups.push(vec![word.clone()]);
        } else if let Some(last) = groups.last_mut() {
            last.push(word.clone());
        }
    }
    groups
}

/// One engine flag with its values as `name=value`; a switch is its bare
/// name, a `-mib` or `-gib` flag's unit follows its value
/// (`serve.config.engine_item`).
fn engine_item(group: &[String]) -> String {
    let raw = &group[0];
    let flag = raw.strip_prefix("--").unwrap_or(raw);
    let values = &group[1..];
    let unit = if values.len() == 1 && flag.ends_with("-mib") {
        "MiB"
    } else if values.len() == 1 && flag.ends_with("-gib") {
        "GiB"
    } else {
        ""
    };
    let name = match flag {
        "max-context" => "ctx".to_string(),
        "pool-workers" => "pool".to_string(),
        "conversation-cache-disk-mib" => "disk-cache".to_string(),
        "conversation-cache-mib" => "ram-cache".to_string(),
        "vram-reserve-mib" => "reserve".to_string(),
        other if !unit.is_empty() => other[..other.len() - 4].to_string(),
        other => other.to_string(),
    };
    if values.is_empty() {
        return name;
    }
    format!("{name}={}{unit}", values.join(","))
}

/// The engine words from the config file and the command line as `key=value`
/// items for a model's startup line, a flag given twice shown once with the
/// value that wins (`serve.config.start_items`). The conversation folder
/// shows only with `debug`; `grammar` is the option's on/off state, `None`
/// when left at its default (the Python's `(on, origin)` pair uses only the
/// `on`).
#[must_use]
pub fn start_items(file_words: &[String], cli_words: &[String], grammar: Option<bool>, debug: bool) -> Vec<String> {
    let groups = engine_groups(file_words)
        .into_iter()
        .chain(engine_groups(cli_words))
        .collect::<Vec<_>>();
    let mut items: Vec<String> = Vec::new();
    for (i, group) in groups.iter().enumerate() {
        let last_wins = groups.iter().rposition(|other| other[0] == group[0]) == Some(i);
        if !last_wins || (group[0] == "--conversation-cache-dir" && !debug) {
            continue;
        }
        items.push(engine_item(group));
    }
    if let Some(on) = grammar {
        items.push(format!("grammar={}", if on { "on" } else { "off" }));
    }
    items
}

/// A model's startup line: its name padded to the column of the longest
/// name, then its items (`serve.config.model_line`).
#[must_use]
pub fn model_line(name: &str, width: usize, items: &[String]) -> String {
    format!("[server] {name:<width$} {}", items.join(" "), width = width)
        .trim_end()
        .to_string()
}
