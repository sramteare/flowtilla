//! Port of `serve/tests/test_config.py` classes `SamplingOptions` and
//! `ThinkingBudget` (`~/dev/basalt-builds/basalt-card-choice/serve`): the
//! sampling keys are server options, consumed here, never passed to the
//! engine; `reasoning-budget-tokens` is the launch default of the request
//! field of the same name.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use serde_json::{json, Value};

use flowtilla_config::cli;
use flowtilla_config::sampling::{self, ModelDefault, SamplingValue};
use flowtilla_config::schema;

fn config_path(tag: &str, obj: &Value) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("smp_{tag}.json"));
    fs::write(&path, obj.to_string()).expect("the test config lands in the target dir");
    path
}

fn words(items: &[&str]) -> Vec<String> {
    items.iter().map(ToString::to_string).collect()
}

fn shown(items: &[String]) -> Vec<&str> {
    items.iter().map(String::as_str).collect()
}

fn d(v: f64) -> SamplingValue {
    SamplingValue::Decimal(v)
}

fn w(v: i128) -> SamplingValue {
    SamplingValue::Whole(v)
}

/// The Python test's `v2`: an entry key goes into the one model entry, the
/// rest stays in `server`, the `engine` block passes through as it is.
fn one_entry(cfg: &Value) -> Value {
    let mut server = serde_json::Map::new();
    let mut entry = serde_json::Map::new();
    entry.insert("model".into(), json!("m.basalt"));
    let shared = cfg.get("server").and_then(Value::as_object).into_iter().flatten();
    for (key, value) in shared {
        let option = key.replace('_', "-").trim_start_matches('-').to_lowercase();
        let in_the_entry = option == "model" || option == "alias" || schema::MODEL_OPTIONS.contains(&option.as_str());
        if in_the_entry {
            entry.insert(key.clone(), value.clone());
        } else {
            server.insert(key.clone(), value.clone());
        }
    }
    json!({
        "version": 2,
        "models": [Value::Object(entry)],
        "server": Value::Object(server),
        "engine": cfg.get("engine").cloned().unwrap_or_else(|| json!({})),
    })
}

/// The Python test's `parse`: the merged settings of the file's one model,
/// or the command line's one model when there is no file; a refused start
/// comes back as the error text instead of exiting.
fn merged_of(tag: &str, cli_words: &[&str], cfg: Option<&Value>) -> Result<cli::ModelSettings, String> {
    let mut argv = words(cli_words);
    let file = match cfg {
        Some(obj) => {
            let path = config_path(tag, &one_entry(obj));
            argv.splice(0..0, ["--config".to_string(), path.display().to_string()]);
            schema::load_config_file(&path)?
        }
        None => schema::ConfigFile::default(),
    };
    let typed = cli::parse_server_cli(&argv)?;
    let mut per_model = cli::model_settings(&file, &typed)?;
    assert_eq!(per_model.len(), 1, "one model");
    Ok(per_model.pop().expect("the one model"))
}

fn parse_ok(tag: &str, cli_words: &[&str], cfg: Option<&Value>) -> cli::ModelSettings {
    let a = merged_of(tag, cli_words, cfg).unwrap_or_else(|e| panic!("expected {cli_words:?} to parse, refused: {e}"));
    assert!(
        a.sampling_launch()
            .iter()
            .all(|(_, v)| !matches!(v, SamplingValue::Flag(_))),
        "the command line and the config file never type a value as a Flag: only a JSON request does"
    );
    a
}

fn refuse(tag: &str, cli_words: &[&str], cfg: Option<&Value>) -> String {
    match merged_of(tag, cli_words, cfg) {
        Ok(a) => panic!("expected {cli_words:?} {cfg:?} to be refused, parsed: {a:?}"),
        Err(e) => e,
    }
}

/// The merged sampling values as a map (a Python `dict` compares without
/// order).
fn launch(a: &cli::ModelSettings) -> BTreeMap<&'static str, SamplingValue> {
    a.sampling_launch().into_iter().collect()
}

/// Python: tests/test_config.py::SamplingOptions::test_command_line_values
#[test]
fn test_command_line_values() {
    let a = parse_ok(
        "clv",
        &[
            "--temperature",
            "0.8",
            "--top-k",
            "20",
            "--top-p=0.95",
            "--min-p",
            "0.05",
            "--presence-penalty",
            "0.5",
            "--frequency-penalty",
            "0.1",
            "--repetition-penalty",
            "1.1",
            "--penalty-last-n",
            "128",
            "--seed",
            "7",
        ],
        None,
    );
    let got = launch(&a);
    let want: BTreeMap<&str, SamplingValue> = [
        ("temperature", d(0.8)),
        ("top_k", w(20)),
        ("top_p", d(0.95)),
        ("min_p", d(0.05)),
        ("presence_penalty", d(0.5)),
        ("frequency_penalty", d(0.1)),
        ("repetition_penalty", d(1.1)),
        ("penalty_last_n", w(128)),
        ("seed", w(7)),
    ]
    .into_iter()
    .collect();
    assert_eq!(got, want);
    assert!(
        matches!(got["top_k"], SamplingValue::Whole(_)),
        "top_k stays a whole number"
    );
    assert!(a.cli_words.is_empty(), "the engine gets no sampling words");
}

/// Python: tests/test_config.py::SamplingOptions::test_none_given_sets_nothing
#[test]
fn test_none_given_sets_nothing() {
    assert!(launch(&parse_ok("none_given", &[], None)).is_empty());
}

/// Python: tests/test_config.py::SamplingOptions::test_config_server_section_and_command_line_wins
#[test]
fn test_config_server_section_and_command_line_wins() {
    let cfg = json!({"server": {"temperature": 0.3, "top-k": 10, "min_p": 0.1}});
    let a = parse_ok("cfg_only", &[], Some(&cfg));
    let want: BTreeMap<&str, SamplingValue> = [("temperature", d(0.3)), ("top_k", w(10)), ("min_p", d(0.1))]
        .into_iter()
        .collect();
    assert_eq!(launch(&a), want);
    assert!(
        a.file_words.is_empty() && a.cli_words.is_empty(),
        "no sampling word reaches the engine"
    );
    let a = parse_ok("cli_wins", &["--temperature", "0.9"], Some(&cfg));
    let want: BTreeMap<&str, SamplingValue> = [("temperature", d(0.9)), ("top_k", w(10)), ("min_p", d(0.1))]
        .into_iter()
        .collect();
    assert_eq!(launch(&a), want);
    assert_eq!(a.sampling_cli(), ["temperature"]);
}

/// Python: tests/test_config.py::SamplingOptions::test_under_engine_in_the_config_applies_to_every_model
#[test]
fn test_under_engine_in_the_config_applies_to_every_model() {
    let a = parse_ok("under_engine", &[], Some(&json!({"engine": {"temperature": 0.5}})));
    assert_eq!(a.temperature(), Some(0.5));
}

/// Python: tests/test_config.py::SamplingOptions::test_bad_values
#[test]
fn test_bad_values() {
    for (flag, bad) in [
        ("--temperature", "-1"),
        ("--temperature", "hot"),
        ("--temperature", "nan"),
        ("--top-p", "0"),
        ("--top-p", "1.5"),
        ("--min-p", "2"),
        ("--top-k", "-2"),
        ("--top-k", "2.5"),
        ("--presence-penalty", "inf"),
        ("--repetition-penalty", "0"),
        ("--penalty-last-n", "-1"),
        ("--penalty-last-n", "4097"),
        ("--seed", "1.5"),
    ] {
        let msg = refuse("bad_cli", &[flag, bad], None);
        assert!(msg.contains("expected"), "{flag} {bad}: refused with: {msg}");
    }
    let msg = refuse("bad_cfg", &[], Some(&json!({"server": {"top_k": -5}})));
    assert!(msg.contains("--top-k"), "the file's bad value names its flag: {msg}");
}

/// Python: tests/test_config.py::SamplingOptions::test_values_the_engine_honours
#[test]
fn test_values_the_engine_honours() {
    let a = parse_ok(
        "engine_honours",
        &[
            "--top-k",
            "0",
            "--seed",
            "0",
            "--presence-penalty",
            "-0.5",
            "--penalty-last-n",
            "4096",
        ],
        None,
    );
    let want: BTreeMap<&str, SamplingValue> = [
        ("top_k", w(0)),
        ("seed", w(0)),
        ("presence_penalty", d(-0.5)),
        ("penalty_last_n", w(4096)),
    ]
    .into_iter()
    .collect();
    assert_eq!(launch(&a), want);
    let a = parse_ok("top_k_big", &["--top-k", "1000"], None);
    let want: BTreeMap<&str, SamplingValue> = [("top_k", w(1000))].into_iter().collect();
    assert_eq!(launch(&a), want);
}

/// Python: tests/test_config.py::SamplingOptions::test_seed_keeps_full_64bit_precision
/// adapted: Python integers are unbounded, the Rust seed is an `i128`, so
/// 10^400 refuses at the command line only (`checked_sampling` never sees it).
#[test]
fn test_seed_keeps_full_64bit_precision() {
    for exact in ["9007199254740993", "18446744073709551615", "-9223372036854775808"] {
        let a = parse_ok("seed_exact", &["--seed", exact], None);
        assert_eq!(
            a.seed().map(|s| s.to_string()).as_deref(),
            Some(exact),
            "seed keeps its digits"
        );
        checked_seed(exact).expect("a seed inside the 64-bit range");
    }
    for huge in ["18446744073709551616", "-9223372036854775809"] {
        let msg = refuse("seed_huge", &["--seed", huge], None);
        assert!(msg.contains("seed"), "{huge}: refused with: {msg}");
        let err = checked_seed(huge).expect_err("a seed outside the 64-bit range");
        assert_eq!(err, format!("seed: expected an integer, not {huge}"));
    }
    let digits = format!("1{}", "0".repeat(400));
    let msg = refuse("seed_astronomic", &["--seed", &digits], None);
    assert!(msg.contains("seed"), "10^400: refused with: {msg}");
}

fn checked_seed(text: &str) -> Result<(), String> {
    sampling::checked_sampling(&[("seed", w(text.parse::<i128>().expect("a seed literal")))])
}

/// Python: tests/test_config.py::SamplingOptions::test_the_model_file_check_is_the_same
#[test]
fn test_the_model_file_check_is_the_same() {
    let err = sampling::sampling_defaults_from_config(&json!({"sampling": {"top_k": -5}}))
        .expect_err("a model file's bad sampling default refuses the start");
    assert!(err.contains("sampling.top_k=-5"), "got: {err}");
    assert!(
        err.contains("expected an integer >= 0 (0 or -1 = off: every token)"),
        "got: {err}"
    );
    assert_eq!(
        sampling::sampling_defaults_from_config(&json!({"sampling": {"top_k": 100}})).expect("a good default"),
        vec![("top_k".to_string(), ModelDefault::Sampled(w(100)))]
    );
}

/// Python: tests/test_config.py::SamplingOptions::test_top_k_zero_in_the_model_file_means_no_cut
#[test]
fn test_top_k_zero_in_the_model_file_means_no_cut() {
    assert_eq!(
        sampling::sampling_defaults_from_config(&json!({"sampling": {"top_k": 0, "temperature": 1.0}}))
            .expect("top_k 0 is no cut"),
        vec![("temperature".to_string(), ModelDefault::Sampled(d(1.0)))]
    );
}

/// Python: tests/test_config.py::SamplingOptions::test_startup_items_leave_out_what_changes_nothing
#[test]
fn test_startup_items_leave_out_what_changes_nothing() {
    assert_eq!(
        shown(&sampling::sampling_items(&[
            ("temperature", d(0.8)),
            ("top_k", w(20)),
            ("top_p", d(0.9)),
            ("min_p", d(0.0)),
            ("presence_penalty", d(0.0)),
            ("repetition_penalty", d(1.0)),
        ])),
        ["temp=0.8", "top_k=20", "top_p=0.9"]
    );
    assert_eq!(
        shown(&sampling::sampling_items(&[
            ("top_k", w(0)),
            ("presence_penalty", d(1.5))
        ])),
        ["pres=1.5"]
    );
}

/// Python: tests/test_config.py::ThinkingBudget::test_left_out_the_request_decides
#[test]
fn test_left_out_the_request_decides() {
    assert_eq!(parse_ok("budget_none", &[], None).reasoning_budget_tokens(), None);
}

/// Python: tests/test_config.py::ThinkingBudget::test_a_bad_budget_is_refused
#[test]
fn test_a_bad_budget_is_refused() {
    for bad in ["-1", "-3072", "lots", "1.5", ""] {
        let msg = refuse("budget_bad", &["--reasoning-budget-tokens", bad], None);
        assert!(msg.contains("expected"), "{bad:?}: refused with: {msg}");
    }
}
