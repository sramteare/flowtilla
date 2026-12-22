//! Engine profiles: the data the generic OpenAI-HTTP child adapter is driven by
//! (single source, `docs/plan.md` §3; frozen 2026-12-07, `docs/design.md` §5.6).
//!
//! Data only: no I/O, no process code, and no branching beyond parsing and
//! checking what a profile says. A profile is a template the adapter fills at
//! launch: its `argv` and `env` words carry the placeholders in [`PLACEHOLDERS`],
//! and `{free_vram_mib}` is handed in by the router at launch, because the
//! engine crate may not read the hardware (`docs/plan.md` §3).
//!
//! Every struct here is `#[non_exhaustive]` (a later phase adds fields); every
//! enum is exhaustive, so the router and the adapters match them with no `_`.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use crate::placements;

/// The placeholders a profile's `argv` and `env` words may carry, written
/// `{model_path}`, `{port}`, `{alias}`, `{cards}`, `{free_vram_mib}`,
/// `{n_cards}`, `{shares}` and `{save_dir}`.
///
/// `{cards}` is the comma-separated card list and `{free_vram_mib}` the free
/// VRAM of each launch card as a comma-separated list, which the router reads
/// from its hardware snapshot and hands in at launch. `{n_cards}` is the number
/// of cards in the launch, decimal, and `{shares}` the per-card shares as a
/// comma-separated list in the order of `{cards}`, each the shortest decimal of
/// its `f64` — what a multi-card launch word needs (`--tensor-parallel-size
/// {n_cards}`, `--tp-size {n_cards}`, `--tensor-split {shares}`).
///
/// `{save_dir}` is the replica's save folder, which the adapter fills at launch.
/// Any other `{...}` in an argv or env word is a refusal.
pub const PLACEHOLDERS: &[&str] = &[
    "model_path",
    "port",
    "alias",
    "cards",
    "free_vram_mib",
    "n_cards",
    "shares",
    "save_dir",
];

/// The keys a profile object may carry, in the order a refusal names them.
const PROFILE_KEYS: [&str; 14] = [
    "name",
    "argv",
    "env",
    "cwd",
    "health",
    "slots",
    "metrics",
    "stop",
    "sleep",
    "caps",
    "card_index",
    "service_path",
    "service_timeout_s",
    "save",
];

/// The keys a `health` object may carry.
const HEALTH_KEYS: [&str; 3] = ["path", "loading_status", "ready_status"];

/// The keys a `slots` or `metrics` object may carry.
const ENDPOINT_KEYS: [&str; 2] = ["path", "format"];

/// The keys a `save` object may carry.
const SAVE_KEYS: [&str; 4] = ["save_path", "restore_path", "bound_s", "min_tokens"];

/// The keys a `sleep` object may carry.
const SLEEP_KEYS: [&str; 2] = ["sleep_path", "wake_path"];

/// The keys a `caps` object may carry.
const CAPS_KEYS: [&str; 6] = ["tools", "grammar", "logprobs", "vision", "prompt_cache", "multi_card"];

/// Which engine a model runs on: the config word `"basalt"` or `"openai_child"`.
///
/// A model entry that names none is [`BackendKind::Basalt`], so every Basalt v2
/// config parses exactly as it did before profiles existed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackendKind {
    /// Basalt: `bin/basalt --serve`, driven over its stdin/stdout protocol
    /// (`docs/plan.md` §4, the code adapter).
    #[default]
    Basalt,
    /// Any OpenAI-compatible server (`llama-server`, `vLLM`, `SGLang`, Maya),
    /// driven by an [`EngineProfile`] through the generic adapter.
    OpenAiChild,
}

/// Which numbering the card numbers in a model's config use.
///
/// The default is what the router's hardware layer reports; the engine adapter
/// maps to CUDA order when it launches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CardIndexSpace {
    /// The numbers the router's hardware layer reports (NVML order). The default.
    #[default]
    Nvml,
    /// The CUDA order an engine's own device numbering uses.
    Cuda,
}

/// The payload an endpoint answers: its format decides how the adapter reads
/// the rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PayloadFormat {
    /// llama-server's `/slots` and `/props` JSON.
    LlamaServerJson,
    /// Prometheus text exposition (`/metrics`).
    PrometheusText,
    /// `vLLM`'s JSON.
    VllmJson,
    /// `SGLang`'s JSON.
    SglangJson,
}

/// How the adapter stops an engine to unload it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopMethod {
    /// TERM, then KILL past the bound.
    Signals,
    /// QUIT first (an engine that drains on it), then the signals.
    QuitThenSignals,
}

/// How a model's cards work together, in the engine's own words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiCard {
    /// One card only.
    One,
    /// The layers split across the cards (tensor parallel).
    TensorParallel,
    /// The layers run in sequence across the cards (pipeline parallel).
    PipelineParallel,
}

/// One endpoint the engine serves: its path and the payload's format.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Endpoint {
    /// The path the adapter reads, as the engine serves it (`/slots`).
    pub path: String,
    /// How the answer is written.
    pub format: PayloadFormat,
}

/// Where the engine answers while it loads, and what ends the wait.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct HealthProbe {
    /// The path the adapter polls (`/health`).
    pub path: String,
    /// The statuses the engine answers while it loads; the adapter keeps
    /// polling through them.
    pub loading_status: Vec<u16>,
    /// The status that means the engine is up.
    pub ready_status: u16,
}

/// How the adapter asks the engine to save and restore one slot's conversation (P6.11): llama-server's
/// `POST /slots/{slot}?action=save|restore` with the body `{"filename": ...}`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SaveCalls {
    /// The path a slot's save is posted to; `{slot}` is the slot's id.
    pub save_path: String,
    /// The path a slot's restore is posted to; `{slot}` is the slot's id.
    pub restore_path: String,
    /// The whole save at a stop, every slot together, in seconds (1 to 3600, default 60); the restore at a start
    /// has the same bound.
    pub bound_s: u64,
    /// A slot with fewer tokens than this is not saved (default 1024).
    pub min_tokens: u32,
}

/// The checkpoint sleep's two calls.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SleepCalls {
    /// The path the adapter calls to put the engine to sleep.
    pub sleep_path: String,
    /// The path the adapter calls to wake it.
    pub wake_path: String,
}

/// What the engine can do, as the profile says it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
#[allow(clippy::struct_excessive_bools)] // six things an engine can do, each its own switch
pub struct ProfileCaps {
    /// Tool calls.
    pub tools: bool,
    /// Grammars and structured output.
    pub grammar: bool,
    /// Token logprobs.
    pub logprobs: bool,
    /// Image input.
    pub vision: bool,
    /// A prompt cache the engine keeps between requests.
    pub prompt_cache: bool,
    /// How the cards work together.
    pub multi_card: MultiCard,
}

/// The generic adapter's data for one engine: the command to launch it with, how
/// to know it is up, where its slot rows and metrics are, how to stop and sleep
/// it, and what it can do.
///
/// Python: no counterpart — `serve/` drives Basalt alone and in code
/// (`docs/plan.md` §4). A new OpenAI-compatible engine plugs in by writing one
/// of these instead.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct EngineProfile {
    /// The profile's name: the word a model entry's "profile" names.
    pub name: String,
    /// The command to launch, a template: every word may carry the placeholders
    /// in [PLACEHOLDERS], which the adapter fills at launch. Never empty.
    pub argv: Vec<String>,
    /// The child's environment, as (name, value) pairs in the order written; the
    /// values may carry the same placeholders.
    pub env: Vec<(String, String)>,
    /// The working directory the child starts in, `None` when the profile writes
    /// none (the launcher is then found on PATH). A path takes no placeholders:
    /// a `{...}` span in it is a refusal.
    ///
    /// Python: no counterpart — `serve/` drives Basalt alone and in code
    /// (`docs/design.md` §5.6: Maya runs `python maya.py` from its checkout, so
    /// a config profile names the checkout).
    pub cwd: Option<String>,
    /// Where the engine answers while it loads.
    pub health: HealthProbe,
    /// Where the engine's slot rows are, `None` when it serves none.
    pub slots: Option<Endpoint>,
    /// Where the engine's metrics are, `None` when it serves none.
    pub metrics: Option<Endpoint>,
    /// How the adapter stops it to unload.
    pub stop: StopMethod,
    /// The checkpoint sleep's two calls, `None` when the engine has no sleep.
    pub sleep: Option<SleepCalls>,
    /// How to save and restore the engine's
    /// conversations at a stop and a start (P6.11), `None` when the engine has no such API.
    pub save: Option<SaveCalls>,
    /// What the engine can do.
    pub caps: ProfileCaps,
    /// Which numbering the model's card numbers use.
    pub card_index: CardIndexSpace,
    /// The path a service's route posts to on the child (P6.10 slice 2b), `None` for the kind's default.
    pub service_path: Option<String>,
    /// How long a service request may run on the child, in seconds (P6.10 slice 2b; default 600, whisper-server's
    /// own read/write timeout).
    pub service_timeout_s: u64,
}

/// The config words that name a [`BackendKind`], in the order a refusal lists them.
pub const BACKEND_KINDS: [&str; 2] = ["basalt", "openai_child"];

const CARD_INDEX_WORDS: [(&str, CardIndexSpace); 2] = [("nvml", CardIndexSpace::Nvml), ("cuda", CardIndexSpace::Cuda)];

const PAYLOAD_FORMAT_WORDS: [(&str, PayloadFormat); 4] = [
    ("llama_server_json", PayloadFormat::LlamaServerJson),
    ("prometheus_text", PayloadFormat::PrometheusText),
    ("vllm_json", PayloadFormat::VllmJson),
    ("sglang_json", PayloadFormat::SglangJson),
];

const STOP_METHOD_WORDS: [(&str, StopMethod); 2] = [
    ("signals", StopMethod::Signals),
    ("quit_then_signals", StopMethod::QuitThenSignals),
];

const MULTI_CARD_WORDS: [(&str, MultiCard); 3] = [
    ("one", MultiCard::One),
    ("tensor_parallel", MultiCard::TensorParallel),
    ("pipeline_parallel", MultiCard::PipelineParallel),
];

/// The [`BackendKind`] a config word names, `None` for one it does not name.
#[must_use]
pub fn backend_kind(word: &str) -> Option<BackendKind> {
    match word {
        "basalt" => Some(BackendKind::Basalt),
        "openai_child" => Some(BackendKind::OpenAiChild),
        _ => None,
    }
}

/// The `"profiles"` section: the list of profiles it carries, every one keyed
/// by the name it writes inside itself, which is the word a model entry's
/// "profile" names.
///
/// `at` is where the section sits in the file, which a refusal names the profile
/// by: its place in the list (`profiles[0].argv`). Each profile writes its own
/// "name" once — the list carries one name per profile — so no two profiles may
/// carry one name.
///
/// # Errors
/// The refusal text for a section that is not a list, a profile that is not an
/// object, a key that is not a profile setting, a word that is not one of the
/// config words, a placeholder that is not one of [PLACEHOLDERS], a setting that
/// is missing or of the wrong kind, or two profiles with one name.
pub fn parse_profiles(at: &str, section: &Value) -> Result<BTreeMap<String, EngineProfile>, String> {
    let Some(given) = section.as_array() else {
        return Err(format!("\"{at}\": expected a list of profiles"));
    };
    let mut out: BTreeMap<String, EngineProfile> = BTreeMap::new();
    for (index, value) in given.iter().enumerate() {
        let profile = parse_profile(&format!("{at}[{index}]"), value)?;
        if out.contains_key(&profile.name) {
            return Err(format!(
                "{at}: '{}' names two profiles: give each its own name",
                profile.name
            ));
        }
        out.insert(profile.name.clone(), profile);
    }
    Ok(out)
}

/// One profile object: its settings read in `PROFILE_KEYS` order, so a refusal
/// names the same setting whichever order the file wrote them in.
fn parse_profile(here: &str, value: &Value) -> Result<EngineProfile, String> {
    let Some(given) = value.as_object() else {
        return Err(format!("{here}: a profile is an object of {}", PROFILE_KEYS.join(", ")));
    };
    check_keys(here, "a profile", given, &PROFILE_KEYS)?;
    let name = text_at(&format!("{here}.name"), given.get("name"))?;
    let argv = argv_words(here, given.get("argv"))?;
    let env = env_pairs(here, given.get("env"))?;
    let cwd = cwd_at(here, given.get("cwd"))?;
    let health = health_at(here, given.get("health"))?;
    let slots = endpoint_at(here, "slots", given.get("slots"))?;
    let metrics = endpoint_at(here, "metrics", given.get("metrics"))?;
    let stop = word_at(&format!("{here}.stop"), given.get("stop"), &STOP_METHOD_WORDS)?;
    let sleep = sleep_at(here, given.get("sleep"))?;
    let save = save_at(here, given.get("save"))?;
    if save.is_some() && slots.is_none() {
        return Err(format!(
            "{here}.save: needs \"slots\" (the slot ids to save come from the slot table)"
        ));
    }
    let caps = caps_at(here, given.get("caps"))?;
    let card_index = match given.get("card_index") {
        None => CardIndexSpace::default(),
        Some(value) => word_at(&format!("{here}.card_index"), Some(value), &CARD_INDEX_WORDS)?,
    };
    let service_path = match given.get("service_path") {
        None => None,
        Some(value) => {
            let at = format!("{here}.service_path");
            let path = string_at(&at, Some(value))?;
            if !path.starts_with('/') {
                return Err(format!("{at}: an absolute path such as \"/inference\""));
            }
            check_no_placeholder(&at, &path)?;
            Some(path)
        }
    };
    let service_timeout_s = match given.get("service_timeout_s") {
        None => 600,
        Some(value) => {
            let at = format!("{here}.service_timeout_s");
            match value.as_u64() {
                Some(seconds) if (1..=86400).contains(&seconds) => seconds,
                _ => return Err(format!("{at}: whole seconds from 1 to 86400")),
            }
        }
    };
    Ok(EngineProfile {
        name,
        argv,
        env,
        cwd,
        health,
        slots,
        metrics,
        stop,
        sleep,
        save,
        caps,
        card_index,
        service_path,
        service_timeout_s,
    })
}

/// A profile's "argv": never empty, and no word carrying a placeholder that is
/// not one of [PLACEHOLDERS].
fn argv_words(here: &str, value: Option<&Value>) -> Result<Vec<String>, String> {
    let at = format!("{here}.argv");
    let words = words_at(&at, value)?;
    if words.is_empty() {
        return Err(format!("{at}: a profile needs a command to launch"));
    }
    for (index, word) in words.iter().enumerate() {
        check_placeholders(&format!("{at}[{index}]"), word)?;
    }
    Ok(words)
}

/// A profile's "env": no word carrying a placeholder that is not one of
/// [PLACEHOLDERS].
fn env_pairs(here: &str, value: Option<&Value>) -> Result<Vec<(String, String)>, String> {
    let at = format!("{here}.env");
    let pairs = pairs_at(&at, value)?;
    for (index, (name, word)) in pairs.iter().enumerate() {
        check_placeholders(&format!("{at}[{index}][0]"), name)?;
        check_placeholders(&format!("{at}[{index}][1]"), word)?;
    }
    Ok(pairs)
}

/// A profile's "cwd": the working directory the child starts in, `None` when the
/// profile writes none. A path takes no placeholders: a `{...}` span in it is a
/// refusal naming the key.
fn cwd_at(here: &str, value: Option<&Value>) -> Result<Option<String>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let at = format!("{here}.cwd");
    let path = string_at(&at, Some(value))?;
    check_no_placeholder(&at, &path)?;
    Ok(Some(path))
}

/// Refuse a `{...}` span in a path: a cwd takes no placeholders. A `{` with no
/// `}` after it is a brace, not a placeholder, and is left alone, as
/// `check_placeholders` leaves it.
fn check_no_placeholder(at: &str, path: &str) -> Result<(), String> {
    let Some(open) = path.find('{') else {
        return Ok(());
    };
    let Some(close) = path[open..].find('}') else {
        return Ok(());
    };
    let name = &path[open + 1..open + close];
    Err(format!(
        "{at}: unknown placeholder '{{{name}}}' (a path takes no placeholders)"
    ))
}

/// A profile's "health": where the engine answers while it loads, and what ends
/// the wait.
fn health_at(here: &str, value: Option<&Value>) -> Result<HealthProbe, String> {
    let at = format!("{here}.health");
    let given = object_at(&at, value)?;
    check_keys(&at, "a health probe", given, &HEALTH_KEYS)?;
    let path = text_at(&format!("{at}.path"), given.get("path"))?;
    let loading_status = number_list_at(&format!("{at}.loading_status"), given.get("loading_status"))?;
    let ready_status = number_at(&format!("{at}.ready_status"), given.get("ready_status"))?;
    Ok(HealthProbe {
        path,
        loading_status,
        ready_status,
    })
}

/// A profile's "slots" or "metrics": an endpoint, `None` when the profile writes
/// none (the engine serves no such rows).
fn endpoint_at(here: &str, key: &str, value: Option<&Value>) -> Result<Option<Endpoint>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let at = format!("{here}.{key}");
    let given = object_at(&at, Some(value))?;
    check_keys(&at, "an endpoint", given, &ENDPOINT_KEYS)?;
    let path = text_at(&format!("{at}.path"), given.get("path"))?;
    let format = word_at(&format!("{at}.format"), given.get("format"), &PAYLOAD_FORMAT_WORDS)?;
    Ok(Some(Endpoint { path, format }))
}

/// A profile's "sleep": the checkpoint sleep's two calls, `None` when the
/// engine has no sleep.
fn sleep_at(here: &str, value: Option<&Value>) -> Result<Option<SleepCalls>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let at = format!("{here}.sleep");
    let given = object_at(&at, Some(value))?;
    check_keys(&at, "a sleep call", given, &SLEEP_KEYS)?;
    let sleep_path = text_at(&format!("{at}.sleep_path"), given.get("sleep_path"))?;
    let wake_path = text_at(&format!("{at}.wake_path"), given.get("wake_path"))?;
    Ok(Some(SleepCalls { sleep_path, wake_path }))
}

fn check_save_path(at: &str, path: &str, action: &str) -> Result<(), String> {
    let mut rest = path;
    while let Some(open) = rest.find('{') {
        let Some(close) = rest[open..].find('}') else {
            break;
        };
        let name = &rest[open + 1..open + close];
        if name != "slot" {
            return Err(format!("{at}: unknown placeholder '{{{name}}}' (only {{slot}})"));
        }
        rest = &rest[open + close + 1..];
    }
    if !path.starts_with('/') || !path.contains("{slot}") {
        return Err(format!(
            "{at}: a path such as \"/slots/{{slot}}?action={action}\" (it names the slot with {{slot}})"
        ));
    }
    Ok(())
}

fn save_at(here: &str, value: Option<&Value>) -> Result<Option<SaveCalls>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let at = format!("{here}.save");
    let given = object_at(&at, Some(value))?;
    check_keys(&at, "a save call", given, &SAVE_KEYS)?;
    let save_path_at = format!("{at}.save_path");
    let save_path = text_at(&save_path_at, given.get("save_path"))?;
    check_save_path(&save_path_at, &save_path, "save")?;
    let restore_path_at = format!("{at}.restore_path");
    let restore_path = text_at(&restore_path_at, given.get("restore_path"))?;
    check_save_path(&restore_path_at, &restore_path, "restore")?;
    let bound_s = match given.get("bound_s") {
        None => 60,
        Some(value) => match value.as_u64() {
            Some(seconds) if (1..=3600).contains(&seconds) => seconds,
            _ => return Err(format!("{at}.bound_s: whole seconds from 1 to 3600")),
        },
    };
    let min_tokens = match given.get("min_tokens") {
        None => 1024,
        Some(value) => match value.as_u64().and_then(|tokens| u32::try_from(tokens).ok()) {
            Some(tokens) => tokens,
            None => return Err(format!("{at}.min_tokens: a whole number of tokens (0 or more)")),
        },
    };
    Ok(Some(SaveCalls {
        save_path,
        restore_path,
        bound_s,
        min_tokens,
    }))
}

/// A profile's "caps": what the engine can do.
fn caps_at(here: &str, value: Option<&Value>) -> Result<ProfileCaps, String> {
    let at = format!("{here}.caps");
    let given = object_at(&at, value)?;
    check_keys(&at, "the caps", given, &CAPS_KEYS)?;
    let tools = bool_at(&format!("{at}.tools"), given.get("tools"))?;
    let grammar = bool_at(&format!("{at}.grammar"), given.get("grammar"))?;
    let logprobs = bool_at(&format!("{at}.logprobs"), given.get("logprobs"))?;
    let vision = bool_at(&format!("{at}.vision"), given.get("vision"))?;
    let prompt_cache = bool_at(&format!("{at}.prompt_cache"), given.get("prompt_cache"))?;
    let multi_card = word_at(&format!("{at}.multi_card"), given.get("multi_card"), &MULTI_CARD_WORDS)?;
    Ok(ProfileCaps {
        tools,
        grammar,
        logprobs,
        vision,
        prompt_cache,
        multi_card,
    })
}

/// The refusal for a setting that is missing or of the wrong kind, naming what
/// it should have been.
fn wrong_type(at: &str, value: Option<&Value>, want: &str) -> String {
    match value {
        None => format!("{at}: missing"),
        Some(value) => format!("{at}: expected {want}, got {}", placements::py_repr(value)),
    }
}

/// Refuse a key of an object that is not one of `allowed`.
fn check_keys(here: &str, what: &str, given: &Map<String, Value>, allowed: &[&str]) -> Result<(), String> {
    for key in given.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("{here}.{key}: not {what} setting ({})", allowed.join(", ")));
        }
    }
    Ok(())
}

/// A setting that must be an object.
fn object_at<'a>(at: &str, value: Option<&'a Value>) -> Result<&'a Map<String, Value>, String> {
    match value.and_then(Value::as_object) {
        Some(given) => Ok(given),
        None => Err(wrong_type(at, value, "an object")),
    }
}

/// A setting that must be a string, empty or not.
fn string_at(at: &str, value: Option<&Value>) -> Result<String, String> {
    match value.and_then(Value::as_str) {
        Some(text) => Ok(text.to_string()),
        None => Err(wrong_type(at, value, "a string")),
    }
}

/// A setting that must be a string with something in it.
fn text_at(at: &str, value: Option<&Value>) -> Result<String, String> {
    match value.and_then(Value::as_str) {
        Some(text) if !text.trim().is_empty() => Ok(text.to_string()),
        _ => Err(wrong_type(at, value, "a non-empty string")),
    }
}

/// A setting that must be a list of strings.
fn words_at(at: &str, value: Option<&Value>) -> Result<Vec<String>, String> {
    let Some(items) = value.and_then(Value::as_array) else {
        return Err(wrong_type(at, value, "a list of strings"));
    };
    items
        .iter()
        .enumerate()
        .map(|(index, item)| text_at(&format!("{at}[{index}]"), Some(item)))
        .collect()
}

/// A setting that must be a list of `[NAME, VALUE]` pairs; the value may be
/// empty, the name may not.
fn pairs_at(at: &str, value: Option<&Value>) -> Result<Vec<(String, String)>, String> {
    let Some(items) = value.and_then(Value::as_array) else {
        return Err(wrong_type(at, value, "a list of [NAME, VALUE] pairs"));
    };
    items
        .iter()
        .enumerate()
        .map(|(index, item)| {
            let here = format!("{at}[{index}]");
            let Some(pair) = item.as_array().filter(|pair| pair.len() == 2) else {
                return Err(wrong_type(&here, Some(item), "a [NAME, VALUE] pair"));
            };
            let name = text_at(&format!("{here}[0]"), Some(&pair[0]))?;
            let word = string_at(&format!("{here}[1]"), Some(&pair[1]))?;
            Ok((name, word))
        })
        .collect()
}

/// A setting that must be a whole number a status fits in.
fn number_at(at: &str, value: Option<&Value>) -> Result<u16, String> {
    match value.and_then(Value::as_u64).and_then(|n| u16::try_from(n).ok()) {
        Some(number) => Ok(number),
        None => Err(wrong_type(at, value, "a whole number up to 65535")),
    }
}

/// A setting that must be a list of whole numbers a status fits in.
fn number_list_at(at: &str, value: Option<&Value>) -> Result<Vec<u16>, String> {
    let Some(items) = value.and_then(Value::as_array) else {
        return Err(wrong_type(at, value, "a list of whole numbers"));
    };
    items
        .iter()
        .enumerate()
        .map(|(index, item)| number_at(&format!("{at}[{index}]"), Some(item)))
        .collect()
}

/// A setting that must be `true` or `false`.
fn bool_at(at: &str, value: Option<&Value>) -> Result<bool, String> {
    match value.and_then(Value::as_bool) {
        Some(flag) => Ok(flag),
        None => Err(wrong_type(at, value, "true or false")),
    }
}

/// A setting that must be one of the config words in `words`.
fn word_at<T>(at: &str, value: Option<&Value>, words: &[(&str, T)]) -> Result<T, String>
where
    T: Copy,
{
    let text = text_at(at, value)?;
    for (word, found) in words {
        if *word == text {
            return Ok(*found);
        }
    }
    let known = words.iter().map(|(word, _)| *word).collect::<Vec<_>>().join(", ");
    Err(format!("{at}: '{text}' is not one of {known}"))
}

/// Refuse a `{...}` in a profile word that is not one of [PLACEHOLDERS]. A `{`
/// with no `}` after it is not a placeholder and is left alone.
fn check_placeholders(at: &str, word: &str) -> Result<(), String> {
    let mut rest = word;
    while let Some(open) = rest.find('{') {
        let Some(close) = rest[open..].find('}') else {
            return Ok(());
        };
        let name = &rest[open + 1..open + close];
        if !PLACEHOLDERS.contains(&name) {
            let expected = PLACEHOLDERS
                .iter()
                .map(|name| format!("{{{name}}}"))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!("{at}: unknown placeholder '{{{name}}}' (expected {expected})"));
        }
        rest = &rest[open + close + 1..];
    }
    Ok(())
}

const LLAMA_SERVER: &str = include_str!("../profiles/llama_server.json");
const VLLM: &str = include_str!("../profiles/vllm.json");
const SGLANG: &str = include_str!("../profiles/sglang.json");
const MAYA: &str = include_str!("../profiles/maya.json");

/// The four built-in profiles (`crates/flowtilla-config/profiles/`): the JSON
/// file's stem and its text, in [`builtins`] order. A model entry may name one
/// without a `"profiles"` section; the file's own profile of the same name wins
/// (`schema.rs`'s `resolve_model`). Flowtilla only: Basalt has no profiles.
const BUILTINS: [(&str, &str); 4] = [
    ("llama_server", LLAMA_SERVER),
    ("vllm", VLLM),
    ("sglang", SGLANG),
    ("maya", MAYA),
];

/// One built-in file wrapped as the list [`parse_profiles`] takes, parsed to
/// the profile it holds. A file that fails to parse is a bug the tests catch;
/// at run time it is only `None`.
fn parse_one(name: &str, text: &str) -> Option<EngineProfile> {
    let value: Value = serde_json::from_str(text).ok()?;
    parse_profiles(&format!("builtins.{name}"), &Value::Array(vec![value]))
        .ok()?
        .remove(name)
}

/// The built-in profile a name gives, `None` when no built-in carries it or a
/// built-in file does not parse (a bug: the tests prove all four parse).
#[must_use]
pub fn builtin(name: &str) -> Option<EngineProfile> {
    BUILTINS
        .iter()
        .find(|(stem, _)| *stem == name)
        .and_then(|(stem, text)| parse_one(stem, text))
}

/// All four built-in profiles, in `BUILTINS` order; one that fails to parse is
/// skipped, never a panic.
#[must_use]
pub fn builtins() -> Vec<EngineProfile> {
    BUILTINS
        .iter()
        .filter_map(|(stem, text)| parse_one(stem, text))
        .collect()
}
