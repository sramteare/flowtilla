//! Port of `serve/tests/test_config.py` class `EveryOption`
//! (Basalt's `serve/`, tree basalt-card-choice): every option is accepted
//! in every place the Python accepts it, and refused where it refuses.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::type_complexity
)]

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use serde_json::{json, Value};

use flowtilla_config::cli;
use flowtilla_config::schema;

fn tmp(tag: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("every_{tag}.json"))
}

fn load(tag: &str, obj: &Value) -> schema::ConfigFile {
    let p = tmp(tag);
    fs::write(&p, obj.to_string()).expect("cannot write the test config");
    match schema::load_config_file(&p) {
        Ok(cfg) => cfg,
        Err(e) => panic!("expected {obj} to load, refused: {e}"),
    }
}

fn refuse(tag: &str, obj: &Value) -> String {
    let p = tmp(tag);
    fs::write(&p, obj.to_string()).expect("cannot write the test config");
    match schema::load_config_file(&p) {
        Ok(cfg) => panic!("expected {obj} to be refused, loaded: {cfg:?}"),
        Err(e) => e,
    }
}

fn strs(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn parse_cli(words: &[&str]) -> cli::Cli {
    let words = strs(words);
    match cli::parse_server_cli(&words) {
        Ok(p) => p,
        Err(e) => panic!("expected {words:?} to parse, refused: {e}"),
    }
}

#[test]
fn no_grow_evict_never_reaches_the_engine() {
    let parsed = parse_cli(&["--no-grow-evict"]);
    assert!(parsed.engine_words.is_empty(), "{:?}", parsed.engine_words);
}

fn merged(file: &schema::ConfigFile, parsed: &cli::Cli) -> cli::ModelSettings {
    let mut v = match cli::model_settings(file, parsed) {
        Ok(v) => v,
        Err(e) => panic!("expected a merged model, refused: {e}"),
    };
    assert_eq!(v.len(), 1, "one model");
    v.pop().expect("the one model")
}

/// The merged settings of a file's one model, command line empty.
fn from_file(tag: &str, obj: &Value) -> cli::ModelSettings {
    let file = load(tag, obj);
    merged(&file, &parse_cli(&[]))
}

fn contains_group(words: &[String], group: &[&str]) -> bool {
    !group.is_empty()
        && words.len() >= group.len()
        && (0..=words.len() - group.len()).any(|i| group.iter().enumerate().all(|(j, w)| &words[i + j] == w))
}

/// {flag: takes a value} for the engine's argument parser (the Python reads
/// the engine's own `--help` through a mocked subprocess; the engine is not
/// built here, so this fixture lists the flags the tests use).
fn engine_flags() -> Vec<(&'static str, usize)> {
    vec![
        ("--kv", 1),
        ("--spec", 1),
        ("--resident-experts", 0),
        ("--max-context", 1),
        ("--mtp-max-t", 1),
        ("--peer-exclusive", 0),
        ("--route-tail-skip", 1),
        ("--route-prior", 1),
        ("--pool-workers", 1),
        ("--vram-reserve-mib", 1),
        ("--conversation-cache-disk-mib", 1),
        ("--conversation-cache-disk-queue-mib", 1),
        ("--x", 1),
    ]
}

fn engine_known() -> BTreeSet<String> {
    engine_flags().iter().map(|(flag, _)| (*flag).to_string()).collect()
}

/// Python: tests/test_config.py::EveryOption::test_every_server_option_by_both_paths
/// adapted: loops the `MODEL_OPTIONS` keys (the brief's scope), the values the
/// Python's `sample()` picks; accepted on the command line, under "engine" and
/// in a model entry, refused under "server". A present option differs from its
/// default: none of these emits a word when unset (grammar and kv-pool are on
/// by default, so only their acceptance is checked, as the Python skips them).
#[test]
#[allow(clippy::too_many_lines)] // the Python's one table over every option
fn test_every_model_option_by_both_paths() {
    let cases: Vec<(&str, Vec<&str>, Value, Vec<&str>)> = vec![
        (
            "allow-unverified-engine",
            vec!["--allow-unverified-engine"],
            json!(true),
            vec!["--allow-unverified-engine"],
        ),
        // EU10: `wire-tap` is a model option - an absolute path, so the
        // config file's directory join leaves it as written.
        (
            "wire-tap",
            vec!["--wire-tap", "/tap"],
            json!("/tap"),
            vec!["--wire-tap", "/tap"],
        ),
        // EU3: `engine-bin` is a model option now - an absolute path, so the
        // config file's directory join leaves it as written.
        (
            "engine-bin",
            vec!["--engine-bin", "/bin/basalt"],
            json!("/bin/basalt"),
            vec!["--engine-bin", "/bin/basalt"],
        ),
        ("gpu", vec!["--gpu", "0"], json!("0"), vec!["--gpu", "0"]),
        (
            "gpu-mode",
            vec!["--gpu-mode", "peer"],
            json!("peer"),
            vec!["--gpu-mode", "peer"],
        ),
        (
            "gpu-share",
            vec!["--gpu-share", "3,1"],
            json!("3,1"),
            vec!["--gpu-share", "3,1"],
        ),
        (
            "vision",
            vec!["--vision", "dynamic"],
            json!("dynamic"),
            vec!["--vision", "dynamic"],
        ),
        (
            "max-running",
            vec!["--max-running", "7"],
            json!(7),
            vec!["--max-running", "7"],
        ),
        (
            "kv-pool",
            vec!["--kv-pool", "full"],
            json!("full"),
            vec!["--kv-pool", "full"],
        ),
        (
            "idle-sleep",
            vec!["--idle-sleep", "0.25"],
            json!(0.25),
            vec!["--idle-sleep", "0.25"],
        ),
        (
            "idle-unload",
            vec!["--idle-unload", "0.25"],
            json!(0.25),
            vec!["--idle-unload", "0.25"],
        ),
        (
            "min-free-vram-mib",
            vec!["--min-free-vram-mib", "7"],
            json!(7),
            vec!["--min-free-vram-mib", "7"],
        ),
        (
            "vram-budget-mib",
            vec!["--vram-budget-mib", "48000"],
            json!(48000),
            vec!["--vram-budget-mib", "48000"],
        ),
        (
            "fit-max-tokens",
            vec!["--fit-max-tokens"],
            json!(true),
            vec!["--fit-max-tokens"],
        ),
        ("grammar", vec!["--grammar"], json!(true), vec!["--grammar"]),
        ("grow-evict", vec!["--grow-evict"], json!(true), vec!["--grow-evict"]),
        (
            "kind",
            vec!["--kind", "embeddings"],
            json!("embeddings"),
            vec!["--kind", "embeddings"],
        ),
        (
            "reasoning-effort",
            vec!["--reasoning-effort", "max"],
            json!("max"),
            vec!["--reasoning-effort", "max"],
        ),
        (
            "reasoning-budget-tokens",
            vec!["--reasoning-budget-tokens", "7"],
            json!(7),
            vec!["--reasoning-budget-tokens", "7"],
        ),
        (
            "thinking-loop-tokens",
            vec!["--thinking-loop-tokens", "7"],
            json!(7),
            vec!["--thinking-loop-tokens", "7"],
        ),
        (
            "answer-room",
            vec!["--answer-room", "7"],
            json!(7),
            vec!["--answer-room", "7"],
        ),
        (
            "temperature",
            vec!["--temperature", "0.5"],
            json!(0.5),
            vec!["--temperature", "0.5"],
        ),
        ("top-p", vec!["--top-p", "0.5"], json!(0.5), vec!["--top-p", "0.5"]),
        ("top-k", vec!["--top-k", "7"], json!(7), vec!["--top-k", "7"]),
        ("min-p", vec!["--min-p", "0.5"], json!(0.5), vec!["--min-p", "0.5"]),
        (
            "presence-penalty",
            vec!["--presence-penalty", "0.5"],
            json!(0.5),
            vec!["--presence-penalty", "0.5"],
        ),
        (
            "frequency-penalty",
            vec!["--frequency-penalty", "0.5"],
            json!(0.5),
            vec!["--frequency-penalty", "0.5"],
        ),
        (
            "repetition-penalty",
            vec!["--repetition-penalty", "0.5"],
            json!(0.5),
            vec!["--repetition-penalty", "0.5"],
        ),
        (
            "penalty-last-n",
            vec!["--penalty-last-n", "7"],
            json!(7),
            vec!["--penalty-last-n", "7"],
        ),
        ("seed", vec!["--seed", "7"], json!(7), vec!["--seed", "7"]),
        (
            "video-max-tokens",
            vec!["--video-max-tokens", "1024"],
            json!(1024),
            vec!["--video-max-tokens", "1024"],
        ),
    ];
    for name in schema::MODEL_OPTIONS {
        assert!(cases.iter().any(|(n, ..)| n == name), "the table lacks {name}");
    }
    for (name, cli_words, value, want) in cases {
        // the command line: the server consumes its own option, it never
        // passes to the engine
        let parsed = parse_cli(&cli_words);
        assert!(
            parsed.engine_words.is_empty(),
            "{name} passed to the engine: {:?}",
            parsed.engine_words
        );
        let by_cli = merged(&schema::ConfigFile::default(), &parsed);
        assert!(
            contains_group(&by_cli.argv, &want),
            "cli: {name} {want:?} in {:?}",
            by_cli.argv
        );
        // the "engine" section: shared with every model
        let by_engine = from_file(
            &format!("{name}_engine"),
            &json!({"models": [{"model": "m.basalt"}], "engine": {name: value.clone()}}),
        );
        assert!(
            contains_group(&by_engine.argv, &want),
            "engine: {name} {want:?} in {:?}",
            by_engine.argv
        );
        // a model entry: its own (`gpu` is an ordinary model option: the
        // placements parser landed with the fix round)
        let by_entry = from_file(
            &format!("{name}_entry"),
            &json!({"models": [{"model": "m.basalt", name: value.clone()}]}),
        );
        {
            assert!(
                contains_group(&by_entry.argv, &want),
                "entry: {name} {want:?} in {:?}",
                by_entry.argv
            );
        }
        // the "server" section refuses it: a model setting - except
        // `engine-bin`, which the server section refuses by its own line
        // (EU3: `server.engine-bin` stays refused, "set by basalt serve")
        let msg = refuse(
            &format!("{name}_server"),
            &json!({"models": [{"model": "m.basalt"}], "server": {name: value}}),
        );
        let expected = if name == "engine-bin" {
            "engine-bin is set by basalt serve"
        } else {
            "a model setting"
        };
        assert!(msg.contains(expected), "{name}: got: {msg}");
    }
}

/// Python: tests/test_config.py::EveryOption::test_every_engine_flag_by_both_paths
/// adapted: the Python mocks the engine's `--help`; this fixture lists the
/// engine flags. `control-vector-layer-range` (the Python's
/// `ENGINE_VALUE_FORMS`) is covered by tests/config_file.rs.
#[test]
fn test_every_engine_flag_by_both_paths() {
    let known = engine_known();
    assert!(!engine_flags().is_empty(), "the fixture must name engine flags");
    for (flag, takes_value) in engine_flags() {
        let name = &flag[2..];
        let value = if takes_value > 0 { json!(5) } else { json!(true) };
        let want: Vec<String> = if takes_value > 0 {
            vec![flag.to_string(), "5".to_string()]
        } else {
            vec![flag.to_string()]
        };
        // the "server" section: an engine flag is not a server option
        let msg = refuse(
            &format!("ef_{name}_server"),
            &json!({"models": [{"model": "m.basalt"}], "server": {name: value.clone()}}),
        );
        assert!(
            msg.contains("not a server option (engine flags go under"),
            "{flag}: got: {msg}"
        );
        // the "engine" section: one group, a known engine flag
        let file = load(
            &format!("ef_{name}_engine"),
            &json!({"models": [{"model": "m.basalt"}], "engine": {name: value.clone()}}),
        );
        assert_eq!(file.models[0].shared_words, want, "engine: {flag}");
        schema::check_engine_flags(&file.models[0].shared_words, Some(&known), "config")
            .unwrap_or_else(|e| panic!("{flag} config: {e}"));
        // a model entry: its own words
        let file = load(
            &format!("ef_{name}_entry"),
            &json!({"models": [{"model": "m.basalt", name: value.clone()}]}),
        );
        assert_eq!(file.models[0].own_words, want, "entry: {flag}");
        schema::check_engine_flags(&file.models[0].own_words, Some(&known), "config")
            .unwrap_or_else(|e| panic!("{flag} entry: {e}"));
        // the command line: the same words, a known engine flag
        let cli_words: Vec<&str> = if takes_value > 0 { vec![flag, "5"] } else { vec![flag] };
        let parsed = parse_cli(&cli_words);
        assert_eq!(parsed.engine_words, want, "cli: {flag}");
        schema::check_engine_flags(&parsed.engine_words, Some(&known), "cli")
            .unwrap_or_else(|e| panic!("{flag} cli: {e}"));
    }
    // a server option under "engine" is refused there
    for name in ["port", "host", "debug", "lazy"] {
        let msg = refuse(
            &format!("ef_{name}_engine"),
            &json!({"models": [{"model": "m.basalt"}], "engine": {name: 1}}),
        );
        assert!(
            msg.contains("a server option, set it under \"server\""),
            "{name}: got: {msg}"
        );
    }
}

/// Python: tests/test_config.py::EveryOption::test_the_built_engine_accepts_every_flag
/// adapted: the Python skips without a built `bin/basalt` and spawns it
/// otherwise; this crate never spawns processes (its `clippy.toml`, plan §7),
/// so the probe cannot port (the reported parity gap). What ports is the
/// fixture's invariant the other two tests lean on: engine-only flags exist
/// and every entry is a flag word.
#[test]
fn test_the_built_engine_accepts_every_flag() {
    assert!(
        engine_flags()
            .iter()
            .any(|(flag, _)| !schema::is_server_option(&flag[2..])),
        "the fixture must hold engine-only flags"
    );
    assert!(
        engine_flags()
            .iter()
            .all(|(flag, _)| flag.starts_with("--") && flag.len() > 2),
        "every fixture entry is a flag word"
    );
}
