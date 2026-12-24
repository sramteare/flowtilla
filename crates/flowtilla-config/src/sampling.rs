//! The launch sampling options, the thinking budget and the slot line
//! (`serve.config`): the `SAMPLING_KEYS` rules the command line, the config
//! file and the model file share, the slot count, the budgets and the answer
//! room a start accepts, and the startup texts.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use crate::placements::py_repr;
use crate::schema;
use crate::schema::{ConfigError, ModelKind};

/// The most slots (`serve.config.RUNNING_MAX`); each engine refuses a start
/// above its own.
pub const RUNNING_MAX: u32 = 64;

/// The engine's penalty window holds at most this many tokens
/// (`serve.config.PENALTY_WINDOW_MAX`, `src/program/serve/state.hpp`).
pub const PENALTY_WINDOW_MAX: i128 = 4096;

/// The seed as the Python keeps it: any 64-bit integer, signed or unsigned
/// (`-2^63 <= v < 2^64`), so an `i128` carries it without losing a digit.
pub type Seed = i128;

/// One sampling value as `SAMPLING_KEYS` keeps it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SamplingValue {
    /// `int`
    Whole(i128),
    /// `float`
    Decimal(f64),
    /// `bool`: a switch whose wire text differs from a number's —
    /// `relaxed_drafting: false` sends `relax=0` where the number `0` sends
    /// `relax=0.0`, and `experimental_speed_projection` is sent only as a
    /// bool (`cvec=0|1`) (`serve/engine/process.py`). A `Flag` comes only
    /// from a JSON request: this crate's command-line parser never produces
    /// one.
    Flag(bool),
}

impl SamplingValue {
    /// The value as a float (Python `float(v)`; a `Flag` is the bool-is-int
    /// `1.0`/`0.0`, as `float(True)` is `1.0`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)] // a seed beyond 2^53 loses its last digits as a float, as Python's `float(v)` does
    pub fn as_f64(self) -> f64 {
        match self {
            Self::Whole(v) => v as f64,
            Self::Decimal(v) => v,
            Self::Flag(on) => {
                if on {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }

    /// The value as a whole number; a `float` counts as whole when it has no
    /// fraction (Python `_whole`). A `Flag` is not whole: `_whole` refuses a
    /// bool as it refuses a string, so a `Flag` converts to no number here —
    /// the bool-is-int reading lives in [`Self::as_f64`], where Python's
    /// `float(v)` accepts the bool.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)] // guarded whole and finite; the seed's range keeps it inside `i128`
    pub fn as_whole(self) -> Option<i128> {
        match self {
            Self::Whole(v) => Some(v),
            Self::Decimal(v) if v.is_finite() && v.fract() == 0.0 => Some(v as i128),
            Self::Decimal(_) | Self::Flag(_) => None,
        }
    }
}

/// One model file's sampling default (`sampling_defaults_from_config`'s out):
/// a sampling value, or the speed-projection switch the request reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ModelDefault {
    /// one of the `SAMPLING_KEYS` fields
    Sampled(SamplingValue),
    /// `experimental_speed_projection`: `true` or `false` for the requests
    /// that leave it out
    Projection(bool),
}

/// What `SAMPLING_KEYS` expects of a value (its `ok` lambda).
#[derive(Debug, Clone, Copy)]
enum Check {
    /// `_num`: a finite number
    Num,
    /// a finite number `>= 0`
    NumGe0,
    /// a finite number `> 0`
    NumGt0,
    /// a finite number `0..=1`
    ZeroTo1,
    /// a finite number `0 < v <= 1`
    Exclusive0To1,
    /// a finite number `0..=0.5`
    ZeroToHalf,
    /// a whole number `>= -1`
    WholeGeMinus1,
    /// a whole number inside the engine's penalty window
    WholeInWindow,
    /// a whole number inside the seed's 64-bit range
    SeedRange,
}

impl Check {
    /// Python `ok(v)` (`serve.config`'s lambdas).
    fn passes(self, value: SamplingValue) -> bool {
        // `_num`: a number the range applies to, `int` and `float` alike and
        // never a `bool` — the range is not skipped by a whole value.
        let number = |limit: f64, below: fn(f64, f64) -> bool| {
            let v = value.as_f64();
            !matches!(value, SamplingValue::Flag(_)) && v.is_finite() && below(v, limit)
        };
        match self {
            Self::Num => number(0.0, |_, _| true),
            Self::NumGe0 => number(0.0, |v, at| v >= at),
            Self::NumGt0 => number(0.0, |v, at| v > at),
            Self::ZeroTo1 => number(1.0, |v, at| (0.0..=at).contains(&v)),
            Self::Exclusive0To1 => number(1.0, |v, at| v > 0.0 && v <= at),
            Self::ZeroToHalf => number(0.5, |v, at| (0.0..=at).contains(&v)),
            Self::WholeGeMinus1 => value.as_whole().is_some_and(|v| v >= -1),
            Self::WholeInWindow => value.as_whole().is_some_and(|v| (0..=PENALTY_WINDOW_MAX).contains(&v)),
            Self::SeedRange => value
                .as_whole()
                .is_some_and(|v| (-(1i128 << 63)..=(1i128 << 64) - 1).contains(&v)),
        }
    }
}

/// One launch sampling key (`serve.config.SAMPLING_KEYS`).
#[derive(Debug, Clone, Copy)]
struct SamplingKey {
    /// the key as the request and the model file name it
    name: &'static str,
    /// its command-line flag
    flag: &'static str,
    /// the `int` keys parse a whole number, the `float` keys a number
    int: bool,
    check: Check,
    /// what the refusal names (`SAMPLING_KEYS`' third element)
    expected: &'static str,
}

const fn key(name: &'static str, flag: &'static str, int: bool, check: Check, expected: &'static str) -> SamplingKey {
    SamplingKey {
        name,
        flag,
        int,
        check,
        expected,
    }
}

/// The sampling keys, in `serve.config.SAMPLING_KEYS` order.
const SAMPLING_KEYS: &[SamplingKey] = &[
    key(
        "temperature",
        "--temperature",
        false,
        Check::NumGe0,
        "a number >= 0 (0 = greedy)",
    ),
    key("top_p", "--top-p", false, Check::Exclusive0To1, "0 < top_p <= 1"),
    key("min_p", "--min-p", false, Check::ZeroTo1, "0 <= min_p <= 1"),
    key(
        "top_k",
        "--top-k",
        true,
        Check::WholeGeMinus1,
        "an integer >= 0 (0 or -1 = off: every token)",
    ),
    key("presence_penalty", "--presence-penalty", false, Check::Num, "a number"),
    key(
        "frequency_penalty",
        "--frequency-penalty",
        false,
        Check::Num,
        "a number",
    ),
    key(
        "repetition_penalty",
        "--repetition-penalty",
        false,
        Check::NumGt0,
        "a number > 0 (1 = off)",
    ),
    key(
        "penalty_last_n",
        "--penalty-last-n",
        true,
        Check::WholeInWindow,
        "an integer 0..4096 (the engine's penalty window)",
    ),
    key("seed", "--seed", true, Check::SeedRange, "an integer"),
    key("tfs", "--tfs", false, Check::ZeroTo1, "a number 0..1 (0 or 1 = off)"),
    key(
        "typical",
        "--typical",
        false,
        Check::ZeroTo1,
        "a number 0..1 (0 or 1 = off)",
    ),
    key("top_a", "--top-a", false, Check::ZeroTo1, "a number 0..1 (0 = off)"),
    key(
        "xtc_threshold",
        "--xtc-threshold",
        false,
        Check::ZeroToHalf,
        "a number 0..0.5",
    ),
    key(
        "xtc_probability",
        "--xtc-probability",
        false,
        Check::ZeroTo1,
        "a number 0..1 (0 = off)",
    ),
    key("dynatemp_min", "--dynatemp-min", false, Check::NumGe0, "a number >= 0"),
    key("dynatemp_max", "--dynatemp-max", false, Check::NumGe0, "a number >= 0"),
    key(
        "dynatemp_exponent",
        "--dynatemp-exponent",
        false,
        Check::NumGe0,
        "a number >= 0",
    ),
    key(
        "smoothing_factor",
        "--smoothing-factor",
        false,
        Check::NumGe0,
        "a number >= 0 (0 = off)",
    ),
    key("smoothing_curve", "--smoothing-curve", false, Check::Num, "a number"),
];

fn key_of_name(name: &str) -> Option<&'static SamplingKey> {
    SAMPLING_KEYS.iter().find(|k| k.name == name)
}

fn key_of_flag(name: &str) -> Option<&'static SamplingKey> {
    SAMPLING_KEYS.iter().find(|k| k.flag == format!("--{name}"))
}

/// The text of `sampling_option`: the model file's check on a typed value.
fn launch_value(key: &SamplingKey, text: &str) -> Result<SamplingValue, String> {
    let typed: Option<SamplingValue> = if key.int {
        text.parse::<i128>().ok().map(SamplingValue::Whole)
    } else {
        text.parse::<f64>().ok().map(SamplingValue::Decimal)
    };
    match typed {
        Some(value) if key.check.passes(value) => Ok(value),
        Some(_) | None => Err(format!("expected {}, not '{text}'", key.expected)),
    }
}

/// The typed launch value of one sampling key in the source words, `None`
/// when the key was not given (words that check were already refused by
/// [`check_launch_values`]).
#[must_use]
pub fn launch_value_of(words: &[String], name: &str) -> Option<SamplingValue> {
    let key = key_of_name(name)?;
    let text = given(words, key.flag)?;
    launch_value(key, text).ok()
}

/// Every sampling key the words give, in the table's order (Python
/// `a.sampling_launch`): the last word for a key wins, the command line's
/// standing behind the file's in the merged words.
#[must_use]
pub fn launch_values(words: &[String]) -> Vec<(&'static str, SamplingValue)> {
    SAMPLING_KEYS
        .iter()
        .filter_map(|key| {
            let text = given(words, key.flag)?;
            launch_value(key, text).ok().map(|value| (key.name, value))
        })
        .collect()
}

/// The value the last `flag` word carries: the `--flag=VALUE` form, or the
/// next word, a negative number included as `argparse` takes it; `None`
/// when the flag was not given or carries no value.
#[must_use]
pub fn given<'a>(words: &'a [String], flag: &str) -> Option<&'a str> {
    let eq = format!("{flag}=");
    words.iter().enumerate().rev().find_map(|(i, word)| {
        if let Some(rest) = word.strip_prefix(&eq) {
            Some(rest)
        } else if word == flag {
            words.get(i + 1).filter(|v| !v.starts_with("--")).map(String::as_str)
        } else {
            None
        }
    })
}

/// The value this very flag word carries (its `=` form, or the word behind
/// it) — every occurrence checks, as `argparse` converts them all. The typed
/// readers of the server options (`cli.rs`'s `video_max_tokens`) walk the
/// occurrences with it, as `check_launch_values` does.
pub(crate) fn value_of(words: &[String], i: usize) -> Option<&str> {
    let word = &words[i];
    match word.split_once('=') {
        Some((_, rest)) => Some(rest),
        None => words.get(i + 1).filter(|v| !v.starts_with("--")).map(String::as_str),
    }
}

/// The given sampling fields against `SAMPLING_KEYS` (`serve.config.
/// checked_sampling`'s sampling part; the request-only fields —
/// `relaxed_drafting`, `mirostat`, `samplers_order` — land with the request
/// schema): the first key out of range names the error, a field left out
/// takes the defaults. A value is never changed.
///
/// # Errors
/// The Python `ValueError` text naming the first field out of range.
pub fn checked_sampling(given: &[(&str, SamplingValue)]) -> Result<(), ConfigError> {
    for key in SAMPLING_KEYS {
        if let Some((_, value)) = given.iter().find(|(name, _)| *name == key.name) {
            if !key.check.passes(*value) {
                return Err(schema::error(format!(
                    "{}: expected {}, not {}",
                    key.name,
                    key.expected,
                    value_text(*value)
                )));
            }
        }
    }
    Ok(())
}

/// The model file's `sampling` block as defaults (`serve.config.
/// sampling_defaults_from_config`): defaults for the fields a request omits;
/// `top_k` 0 is no cut and a null value leaves its key out; a bad value
/// refuses the start. An unknown key is left out (the Python prints a
/// `[server] warning` naming it, which the console step does); a
/// non-object `sampling` block leaves no defaults.
///
/// # Errors
/// The Python's `[server] error:` text naming the first bad value.
pub fn sampling_defaults_from_config(cfg: &Value) -> Result<Vec<(String, ModelDefault)>, ConfigError> {
    let empty = Map::new();
    let block = match cfg.get("sampling") {
        Some(Value::Object(map)) => map,
        Some(_) | None => &empty,
    };
    let mut out: Vec<(String, ModelDefault)> = Vec::new();
    for (key, value) in block {
        if value.is_null() || (key == "top_k" && is_zero(value)) {
            continue;
        }
        if let Some(sk) = key_of_name(key) {
            let typed = from_json(value).filter(|v| sk.check.passes(*v));
            let Some(typed) = typed else {
                return Err(schema::error(format!(
                    "[server] error: sampling.{key}={}: expected {}",
                    py_repr(value),
                    sk.expected
                )));
            };
            let converted = if sk.int {
                SamplingValue::Whole(typed.as_whole().unwrap_or(0))
            } else {
                SamplingValue::Decimal(typed.as_f64())
            };
            out.push((key.clone(), ModelDefault::Sampled(converted)));
        } else if key == "experimental_speed_projection" {
            let Value::Bool(on) = value else {
                return Err(schema::error(format!(
                    "[server] error: sampling.{key}={}: expected true or false (the default for requests \
                     that leave it out, when the engine has the vector)",
                    py_repr(value)
                )));
            };
            out.push((key.clone(), ModelDefault::Projection(*on)));
        }
    }
    Ok(out)
}

/// `serve.engine.modelfile`'s numbers as `SAMPLING_KEYS` see them; anything
/// that is not a number fails every check, as Python's `_num` and `_whole`
/// do with a string or a boolean.
fn from_json(value: &Value) -> Option<SamplingValue> {
    match value {
        Value::Number(n) => n
            .as_i128()
            .map(SamplingValue::Whole)
            .or_else(|| n.as_f64().map(SamplingValue::Decimal)),
        Value::Null | Value::Bool(_) | Value::String(_) | Value::Array(_) | Value::Object(_) => None,
    }
}

/// Python `value == 0`: a number, or `False`.
fn is_zero(value: &Value) -> bool {
    match value {
        Value::Number(n) => n.as_i128().is_some_and(|v| v == 0) || n.as_f64().is_some_and(|v| v == 0.0),
        Value::Bool(false) => true,
        Value::Null | Value::Bool(true) | Value::String(_) | Value::Array(_) | Value::Object(_) => false,
    }
}

/// The startup console's short names (`serve.config.SAMPLING_NAMES`).
const SAMPLING_NAMES: &[(&str, &str)] = &[
    ("temperature", "temp"),
    ("presence_penalty", "pres"),
    ("frequency_penalty", "freq"),
    ("repetition_penalty", "rep"),
];

/// The value that changes nothing (`serve.config.SAMPLING_OFF`); a `top_k`
/// of 0 is off too, whatever the launch says.
const SAMPLING_OFF: &[(&str, f64)] = &[
    ("min_p", 0.0),
    ("presence_penalty", 0.0),
    ("frequency_penalty", 0.0),
    ("repetition_penalty", 1.0),
    ("top_k", -1.0),
];

/// The effective sampling defaults as startup items, leaving out those that
/// change nothing (`serve.config.sampling_items`).
#[must_use]
#[allow(clippy::float_cmp)] // Python's `v == OFF[k]`: the same text parsed twice matches exactly
pub fn sampling_items(effective: &[(&str, SamplingValue)]) -> Vec<String> {
    effective
        .iter()
        .filter(|(key, value)| {
            let same = |at: f64| value.as_f64() == at;
            !(SAMPLING_OFF.iter().any(|(name, at)| *name == *key && same(*at)) || (*key == "top_k" && same(0.0)))
        })
        .map(|(key, value)| {
            let name = SAMPLING_NAMES
                .iter()
                .find(|(k, _)| *k == *key)
                .map_or(*key, |(_, short)| *short);
            format!("{name}={}", value_text(*value))
        })
        .collect()
}

/// The startup slot line: the slots and the context each one can reach
/// (`pool`, always true from `ModelSettings::kv_pool` since Basalt 0.8+ has
/// no `--kv-pool off`) — `serve.config.slots_text`.
#[must_use]
pub fn slots_text(slots: u32, per_slot: i64, pool: bool) -> String {
    format!(
        "slots {slots} \u{d7} {}{per_slot} ctx",
        if pool { "up to " } else { "" }
    )
}

/// `serve.config.running_count`: a whole number of request slots,
/// `1..=RUNNING_MAX`.
///
/// # Errors
/// The Python `ArgumentTypeError` text for anything else.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // the range guard keeps it a `u32`
pub fn running_count(text: &str) -> Result<u32, String> {
    match text.parse::<i128>() {
        Ok(n) if (1..=i128::from(RUNNING_MAX)).contains(&n) => Ok(n as u32),
        Ok(n) => Err(format!("expected 1..{RUNNING_MAX}, not {n}")),
        Err(_) => Err(format!("expected a whole number 1..{RUNNING_MAX}, not '{text}'")),
    }
}

/// `serve.config.budget_count`: a token count, a whole number `>= 0`
/// (0: none).
///
/// # Errors
/// The Python `ArgumentTypeError` text for anything else.
pub fn budget_count(text: &str) -> Result<Seed, String> {
    match text.parse::<Seed>() {
        Ok(n) if n >= 0 => Ok(n),
        Ok(n) => Err(format!("expected a whole number >= 0, not {n}")),
        Err(_) => Err(format!("expected a whole number >= 0, not '{text}'")),
    }
}

/// A model's VRAM budget (docs/card-share-design.md): one figure for every card it uses, or one per card. A card a
/// per-card budget does not name has no budget there, so the model never shares that card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VramBudget {
    /// The same MiB on every card.
    All(u64),
    /// MiB per card number (the router's card numbers).
    PerCard(BTreeMap<u32, u64>),
}

impl VramBudget {
    /// The budget on `card`, or `None` where it has none.
    #[must_use]
    pub fn on(&self, card: u32) -> Option<u64> {
        match self {
            Self::All(mib) => Some(*mib),
            Self::PerCard(cards) => cards.get(&card).copied(),
        }
    }
}

/// A `--vram-budget-mib` value: a whole number of MiB `> 0` for every card, or `CARD:MIB` pairs joined by commas
/// (`0:94000,1:40000`), each MiB `> 0`, each card named once.
///
/// # Errors
/// The refusal text for anything else.
pub fn vram_budget_value(text: &str) -> Result<VramBudget, String> {
    let refusal = || format!("expected an integer MiB > 0 or CARD:MIB pairs such as 0:94000,1:40000, not '{text}'");
    if !text.contains(':') {
        return match text.parse::<u64>() {
            Ok(mib) if mib > 0 => Ok(VramBudget::All(mib)),
            _ => Err(refusal()),
        };
    }

    let mut cards = BTreeMap::new();
    for piece in text.split(',') {
        let Some((card, mib)) = piece.split_once(':') else {
            return Err(refusal());
        };
        if card.is_empty()
            || !card.bytes().all(|byte| byte.is_ascii_digit())
            || (card.len() > 1 && card.starts_with('0'))
        {
            return Err(refusal());
        }
        if mib.is_empty() || !mib.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(refusal());
        }
        let Ok(card) = card.parse::<u32>() else {
            return Err(refusal());
        };
        let Ok(mib) = mib.parse::<u64>() else {
            return Err(refusal());
        };
        if mib == 0 {
            return Err(refusal());
        }
        if cards.insert(card, mib).is_some() {
            return Err(refusal());
        }
    }
    Ok(VramBudget::PerCard(cards))
}

/// A `--vram-budget-mib` value that must be one whole number of MiB `> 0`; a per-card value is refused here (read it
/// with [`vram_budget_value`]).
///
/// # Errors
/// The refusal text for anything else (0, negative, float, non-number).
pub fn vram_budget_count(text: &str) -> Result<u64, String> {
    match vram_budget_value(text) {
        Ok(VramBudget::All(mib)) => Ok(mib),
        Ok(VramBudget::PerCard(_)) => Err(format!("expected an integer MiB > 0, not '{text}'")),
        Err(_) => match text.parse::<u64>() {
            Ok(mib) => Err(format!("expected an integer MiB > 0, not {mib}")),
            Err(_) => Err(format!("expected an integer MiB > 0, not '{text}'")),
        },
    }
}

/// A `--kind` value: chat, an embeddings service or an asr service.
///
/// # Errors
/// The refusal text for every other value.
pub fn model_kind(text: &str) -> Result<ModelKind, String> {
    match text {
        "chat" => Ok(ModelKind::Chat),
        "embeddings" => Ok(ModelKind::Embeddings),
        "asr" => Ok(ModelKind::Asr),
        _ => Err(format!("expected chat, embeddings or asr, not '{text}'")),
    }
}

/// The merged source words against the option types the Python's re-parse of
/// `parse_settings` puts on every word: a sampling value, the slot count,
/// the thinking and the loop budgets, the answer room. Every occurrence
/// checks; the engine words carry none of these names.
///
/// # Errors
/// The Python's `argparse` text naming the first bad value.
pub fn check_launch_values(words: &[String]) -> Result<(), ConfigError> {
    let refused = |flag: &str, e: String| schema::error(format!("argument --{flag}: {e}"));
    for (i, word) in words.iter().enumerate() {
        let Some(body) = word.strip_prefix("--") else { continue };
        let name = body.split('=').next().unwrap_or(body);
        let Some(value) = value_of(words, i) else { continue };
        if let Some(key) = key_of_flag(name) {
            launch_value(key, value).map_err(|e| refused(name, e))?;
        } else if name == "max-running" {
            running_count(value).map_err(|e| refused(name, e))?;
        } else if name == "reasoning-budget-tokens" || name == "thinking-loop-tokens" {
            budget_count(value).map_err(|e| refused(name, e))?;
        } else if name == "answer-room" {
            schema::answer_room(value).map_err(|e| refused(name, e))?;
        } else if name == "vram-budget-mib" {
            vram_budget_value(value).map_err(|e| refused(name, e))?;
        } else if name == "kind" {
            model_kind(value).map_err(|e| refused(name, e))?;
        }
    }
    Ok(())
}

/// The value as the console and the refusals print it (Python `f"{v}"` and
/// `repr`): a whole `float` keeps its `.0`, a `bool` prints `True`/`False`.
fn value_text(value: SamplingValue) -> String {
    match value {
        SamplingValue::Whole(n) => n.to_string(),
        SamplingValue::Decimal(f) if f.is_finite() && f.fract() == 0.0 => format!("{f:.1}"),
        SamplingValue::Decimal(f) => f.to_string(),
        SamplingValue::Flag(on) => (if on { "True" } else { "False" }).to_string(),
    }
}
