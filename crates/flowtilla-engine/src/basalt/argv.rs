//! The Basalt engine's argv and environment, built the way the Python builds
//! them: pure functions, no I/O and no processes.
//!
//! Python: `serve/engine/flags.py:4-12` (`flag_index`, `flag_value`),
//! `serve/engine/modelfile.py:35-41` (`with_conversation_dir`) and `:94-135`
//! (`model_config`'s `args`), `serve/server.py:296-305` (the plan's cards and
//! gpu settings), `serve/server.py:168-185` (`replica_configs`),
//! `serve/config.py:57-60` (`grammar_words`), `serve/server.py:403-416`
//! (`debug_gap_words`, `debug_trace_words`), `serve/server.py:455-480` (the
//! word order and the warnings), `serve/engine/process.py:353`
//! (`[engine_bin, "--serve", *args]`) and `serve/engine/vision.py:810-816`
//! (`child_env`).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use flowtilla_config::pydigits;
use flowtilla_models::pyfmt;

use crate::backend::LaunchSpec;

/// modelfile.py:38 — the flag whose value decides whether a conversation
/// directory is needed at all.
const CACHE_DISK_MIB: &str = "--conversation-cache-disk-mib";
/// modelfile.py:39 — the flag naming the conversation directory.
const CACHE_DIR: &str = "--conversation-cache-dir";
/// server.py:406-408 — the flag `--debug` turns the engine's decode-gap
/// warnings on.
const GAP_WARNINGS: &str = "--gap-warnings";
/// server.py:414-416 — the flag `--debug` turns the engine's flight
/// recorder on.
const TRACE_RING: &str = "--trace-ring";

/// flags.py:4-6 `flag_index`: the index of the *last* word equal to `flag`
/// (the engine's parser lets a later one win), or None.
#[must_use]
pub fn flag_index(words: &[String], flag: &str) -> Option<usize> {
    words.iter().rposition(|word| word == flag)
}

/// flags.py:9-12 `flag_value`: the word after the last `flag`; None when the
/// flag is absent or when no word follows it.
#[must_use]
pub fn flag_value<'a>(words: &'a [String], flag: &str) -> Option<&'a str> {
    let i = flag_index(words, flag)?;
    words.get(i + 1).map(String::as_str)
}

/// modelfile.py:39 — `if budget and budget.isdigit() and int(budget) > 0 and not
/// flag_value(words, "--conversation-cache-dir"):` — the budget's two terms,
/// through [`pydigits`](flowtilla_config::pydigits): Python's `str.isdigit` reads
/// every Unicode digit, not just ASCII, and `decimal_value` is Python's `int()`
/// on the result (`""` is false in both). A Digit-not-Decimal word (`"²"`:
/// Python's `isdigit` is true but `int()` raises `ValueError`) answers "not above
/// zero" here — the helper's `None` — rather than panicking: a declared
/// difference, not a crash.
fn budget_above_zero(budget: &str) -> bool {
    pydigits::isdigit(budget) && pydigits::decimal_value(budget).is_some_and(|value| value > 0)
}

/// modelfile.py:35-41 `with_conversation_dir`: `words` plus the default
/// conversation directory `<cache_dir>/conversations` when the disk budget is
/// above zero and no directory is named.
#[must_use]
pub fn with_conversation_dir(words: &[String], cache_dir: &Path) -> Vec<String> {
    let named = flag_value(words, CACHE_DIR).is_some_and(|dir| !dir.is_empty());
    let budget_is_over_zero = flag_value(words, CACHE_DISK_MIB).is_some_and(budget_above_zero);
    let mut out = words.to_vec();
    if budget_is_over_zero && !named {
        out.push(CACHE_DIR.to_string());
        out.push(cache_dir.join("conversations").display().to_string());
    }
    out
}

/// modelfile.py:104-131: whether the engine encodes the images itself
/// (`vision == "dynamic"`, the word `--vision`) or a sidecar does (a mode of
/// `"cpu"` or a card number, the word `--vision-external`), or there is no
/// vision at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vision {
    /// No vision.
    Off,
    /// `"dynamic"`: the in-engine encoder.
    InEngine,
    /// A sidecar mode: `"cpu"` or a card number.
    Sidecar,
}

impl Vision {
    /// The engine word this kind adds (modelfile.py:131 and :133), None
    /// when there is nothing to add.
    #[must_use]
    pub fn word(self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::InEngine => Some("--vision"),
            Self::Sidecar => Some("--vision-external"),
        }
    }

    /// The discriminant the [`BasaltBackend`](crate::basalt::backend::life::BasaltBackend)
    /// stores the RESOLVED kind in per start (an `AtomicU8`: the kind a
    /// placement's own `--vision` ends with, which the session's gates read -
    /// the model-wide [`BasaltOptions::vision`] alone cannot answer when a
    /// placement overrides it).
    #[must_use]
    pub fn as_u8(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::InEngine => 1,
            Self::Sidecar => 2,
        }
    }

    /// [`as_u8`](Self::as_u8)'s inverse: an unknown discriminant reads as
    /// [`Off`](Self::Off), the kind a backend that never started carries.
    #[must_use]
    pub fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::InEngine,
            2 => Self::Sidecar,
            _ => Self::Off,
        }
    }
}

/// The engine's vision kind from a `--vision` MODE text (modelfile.py:118,
/// :130-133): `"dynamic"` encodes in the engine, `"cpu"` or a card number is
/// a sidecar, and `"off"` is none. The launch spec carries the mode as text
/// (`LaunchSpec::vision`) - the placement's own mode the argv takes (`PL1b`).
/// The match is CASE-INSENSITIVE, as the config's own reading of a mode is
/// (`flowtilla_config::placements::vision_mode` lowercases before matching)
/// and the placement's words keep the raw word: `"OFF"` is off and
/// `"Dynamic"` the in-engine encoder, never a sidecar.
#[must_use]
pub fn vision_of_mode(mode: &str) -> Vision {
    match mode.trim().to_lowercase().as_str() {
        "dynamic" => Vision::InEngine,
        "off" | "" => Vision::Off,
        _ => Vision::Sidecar,
    }
}

/// modelfile.py:105-106 `model_config`'s `args`: `["--model", model_path]`
/// then `words`, then the vision word of :130-133 unless `args` already
/// carries it.
#[must_use]
pub fn model_args(model_path: &str, words: &[String], vision: Vision) -> Vec<String> {
    let mut args = vec!["--model".to_string(), model_path.to_string()];
    args.extend_from_slice(words);
    if let Some(word) = vision.word() {
        if !args.iter().any(|existing| existing == word) {
            args.push(word.to_string());
        }
    }
    args
}

/// server.py:300-304: the plan's card count renumbered for an engine that sees
/// only those cards (`--gpu 0,..,n-1`, nothing for no cards), then
/// `--gpu-mode` and `--gpu-share` when their text is not empty.
#[must_use]
pub fn plan_args(args: &[String], n_cards: usize, gpu_mode: &str, gpu_share: &str) -> Vec<String> {
    let mut out = args.to_vec();
    if n_cards > 0 {
        let cards: Vec<String> = (0..n_cards).map(|i| i.to_string()).collect();
        out.push("--gpu".to_string());
        out.push(cards.join(","));
    }
    for (flag, value) in [("--gpu-mode", gpu_mode), ("--gpu-share", gpu_share)] {
        if !value.is_empty() {
            out.push(flag.to_string());
            out.push(value.to_string());
        }
    }
    out
}

/// server.py:177-180 `replica_configs`: a pool replica's args — the model's
/// plus `--gpu 0` (its own CUDA view holds one card), plus its own
/// `<dir>/<suffix>` when the args name a conversation directory.
#[must_use]
pub fn replica_args(args: &[String], suffix: &str) -> Vec<String> {
    let mut out = args.to_vec();
    out.push("--gpu".to_string());
    out.push("0".to_string());
    let own = flag_value(&out, CACHE_DIR)
        .filter(|where_| !where_.is_empty())
        .map(|where_| Path::new(where_).join(suffix).display().to_string());
    if let Some(dir) = own {
        out.push(CACHE_DIR.to_string());
        out.push(dir);
    }
    out
}

/// config.py:57-60 `grammar_words`: `--grammar on` whenever the engine binary
/// has the flag, so an engine without it still starts.
#[must_use]
pub fn grammar_words(known: Option<&BTreeSet<String>>) -> Vec<String> {
    if known.is_some_and(|flags| flags.contains("--grammar")) {
        vec!["--grammar".to_string(), "on".to_string()]
    } else {
        Vec::new()
    }
}

/// The words `--debug` adds for one engine flag (server.py:403-416): none when
/// `--debug` is off, when the engine does not know the flag, or when the
/// model's own args already carry one (in the `--flag` or the `--flag=` form).
fn debug_words(debug: bool, known: Option<&BTreeSet<String>>, margs: &[String], flag: &str) -> Vec<String> {
    if !debug || known.is_none_or(|flags| !flags.contains(flag)) {
        return Vec::new();
    }
    let with_value = format!("{flag}=");
    if margs.iter().any(|word| word == flag || word.starts_with(&with_value)) {
        return Vec::new();
    }
    vec![flag.to_string()]
}

/// server.py:403-408 `debug_gap_words`: the engine words `--debug` adds to turn
/// the engine's decode-gap warnings on.
#[must_use]
pub fn debug_gap_words(debug: bool, known: Option<&BTreeSet<String>>, margs: &[String]) -> Vec<String> {
    debug_words(debug, known, margs, GAP_WARNINGS)
}

/// server.py:411-416 `debug_trace_words`: the engine words `--debug` adds to
/// turn the engine's flight recorder on.
#[must_use]
pub fn debug_trace_words(debug: bool, known: Option<&BTreeSet<String>>, margs: &[String]) -> Vec<String> {
    debug_words(debug, known, margs, TRACE_RING)
}

/// The engine's argv and the lines the server prints while building it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineArgv {
    /// process.py:353: `[engine_bin, "--serve"] + margs + gwords + gwarn_words`.
    pub argv: Vec<String>,
    /// server.py:458, :464-465 and :470-471, without the `tagged()` prefix.
    pub warnings: Vec<String>,
}

/// server.py:455-480 and process.py:353: the whole argv, `margs + gwords +
/// gwarn_words` behind `[engine_bin, "--serve"]`, and the warnings the same
/// code prints (`warnings`, in the Python's own order). The server's four
/// switches come from `opts`; its other fields are this function's not.
#[must_use]
pub fn engine_argv(
    engine_bin: &str,
    margs: &[String],
    known: Option<&BTreeSet<String>>,
    opts: &BasaltOptions,
) -> EngineArgv {
    let has_grammar = known.is_some_and(|flags| flags.contains("--grammar"));
    let mut warnings = Vec::new();
    if opts.grammar && !has_grammar {
        warnings.push("grammar is on but this engine has no --grammar; requests go without one".to_string());
    }
    let mut gwords = grammar_words(known);
    let mut samplers_on = opts.more_samplers;
    if opts.more_samplers && known.is_none_or(|flags| !flags.contains("--more-samplers")) {
        warnings.push(
            "--more-samplers is on but this engine has no --more-samplers; a request that sets \
             one is refused"
                .to_string(),
        );
        samplers_on = false;
    }
    if samplers_on {
        gwords.push("--more-samplers".to_string());
        gwords.push("on".to_string());
    }
    if opts.gbnf_grammar && !has_grammar {
        warnings
            .push("--gbnf-grammar is on but this engine has no --grammar; a grammar request gets a 400".to_string());
    }
    let mut gwarn_words = debug_gap_words(opts.debug, known, margs);
    gwarn_words.extend(debug_trace_words(opts.debug, known, margs));
    let mut argv = vec![engine_bin.to_string(), "--serve".to_string()];
    argv.extend_from_slice(margs);
    argv.extend(gwords);
    argv.extend(gwarn_words);
    EngineArgv { argv, warnings }
}

/// vision.py:810-816 `child_env`, only the additions: the chosen cards as the
/// engine's CUDA view, empty when no cards were chosen.
#[must_use]
pub fn child_env(cards: &[String]) -> Vec<(String, String)> {
    if cards.is_empty() {
        return Vec::new();
    }
    vec![
        ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
        ("CUDA_VISIBLE_DEVICES".to_string(), cards.join(",")),
    ]
}

/// What a Basalt launch needs beyond the [`LaunchSpec`]: the server's own
/// switches, the vision kind and the model's cache folder.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct BasaltOptions {
    /// The server's `--grammar` (server.py:457).
    pub grammar: bool,
    /// The server's `--more-samplers` (server.py:463).
    pub more_samplers: bool,
    /// The server's `--gbnf-grammar` (server.py:469-471).
    pub gbnf_grammar: bool,
    /// The server's `--debug` (server.py:403, :411).
    pub debug: bool,
    /// modelfile.py:104-131: in-engine, sidecar or none.
    pub vision: Vision,
    /// modelfile.py:35-41: the model's cache folder, home of the default
    /// conversation directory.
    pub cache_dir: PathBuf,
}

/// The engine's argv, environment additions and start warnings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BasaltLaunch {
    /// process.py:353: what `exec` is handed.
    pub argv: Vec<String>,
    /// vision.py:810-816: the additions to the parent environment.
    pub env: Vec<(String, String)>,
    /// The lines the server prints (server.py:458, :464-465, :470-471).
    pub warnings: Vec<String>,
}

/// The whole build for one [`LaunchSpec`], in the Python's own order: the
/// model's words, its conversation directory and vision word, then the plan's
/// gpu words, then the grammar and debug words — one [`BasaltLaunch`] per
/// engine the Python would start, and one per card in pool mode.
///
/// The engine's words are the spec's `engine_words` (shared, then own,
/// `config.py:350-390`); its `flags` are the router's own entry words and
/// never reach the engine. The model path reaches the engine absolute, the
/// Python's `os.path.abspath` (`modelfile.py:101`, no filesystem access).
///
/// The spec's cards are already the engine's CUDA view
/// (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `docs/design.md` §5.6), so the engine sees
/// them renumbered from 0.
///
/// Pool mode is the Python's `replica_configs` (`server.py:168-185`): the
/// plan's gpu words are skipped (`server.py:300-304` — `--gpu-mode pool`
/// never reaches the engine) and each card gets its own engine with `--gpu 0`
/// in its own one-card CUDA view and, when the words name one, its own
/// `<dir>/gpu-<card>` conversation folder. The warnings are the same for
/// every entry.
///
/// The share text is Python's `%g` per card (`flowtilla_models::pyfmt::g`).
#[must_use]
pub fn launch(
    spec: &LaunchSpec,
    engine_bin: &str,
    known: Option<&BTreeSet<String>>,
    opts: &BasaltOptions,
) -> Vec<BasaltLaunch> {
    let words = with_conversation_dir(&spec.engine_words, &opts.cache_dir);
    let model_path = absolute_model_path(&spec.model_path);
    // `PL1b`: the spec's vision mode is the launch's own - a placement's mode
    // reaches the argv the model-wide options alone cannot - and the options'
    // kind stands where the spec carries no mode at all (a lazy drop and a
    // placement that writes none both answer an explicit `"off"` server-side,
    // `serve/server.py:369-375, 443 @ basalt 0db0a4faa`, so neither falls
    // back to the model-wide kind).
    let vision = spec.vision.as_deref().map_or(opts.vision, vision_of_mode);
    let margs = model_args(&model_path, &words, vision);
    let mode_text = spec.gpu_mode.as_deref().unwrap_or("").trim().to_string();
    let gpu_share = spec
        .shares
        .iter()
        .map(|share| pyfmt::g(*share))
        .collect::<Vec<String>>()
        .join(",");
    let plans: Vec<(Vec<String>, Vec<String>)> = if mode_text == "pool" {
        spec.cards
            .iter()
            .map(|card| {
                let own = replica_args(&margs, &format!("gpu-{card}"));
                (own, vec![card.to_string()])
            })
            .collect()
    } else {
        let cards: Vec<String> = spec.cards.iter().map(ToString::to_string).collect();
        let planned = plan_args(&margs, spec.cards.len(), &mode_text, &gpu_share);
        vec![(planned, cards)]
    };
    plans
        .into_iter()
        .map(|(planned, cards)| {
            let EngineArgv { argv, warnings } = engine_argv(engine_bin, &planned, known, opts);
            BasaltLaunch {
                argv,
                env: child_env(&cards),
                warnings,
            }
        })
        .collect()
}

/// The model path as the engine's `--model` carries it: [`std::path::absolute`]
/// of the spec's path - the Python's `os.path.abspath` (`modelfile.py:101`, no
/// filesystem access), and the raw string where the cwd cannot be read. The
/// launch renders `--model` with it, and the server's static engine facts answer
/// the same string as their `model_path`, so `/props` names the model byte for
/// byte the way the engine's own argv does: the facts once recorded the raw
/// config word while the launch rendered it absolute, and a relative or dotted
/// `model` path made the two disagree.
#[must_use]
pub fn absolute_model_path(model_path: &str) -> String {
    std::path::absolute(model_path).map_or_else(|_| model_path.to_string(), |path| path.display().to_string())
}
