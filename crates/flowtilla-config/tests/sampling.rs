//! Port of `serve/tests/test_config.py` classes `SamplingOptions` and
//! `ThinkingBudget` (Basalt's `serve/`, tree basalt-card-choice): the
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

/// A JSON request's bool: `_num` and `_whole` both refuse it
/// (`serve/config.py:511-524`).
fn flag(on: bool) -> SamplingValue {
    SamplingValue::Flag(on)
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

/// Python `serve/config.py:530-551` (the pinned tree basalt-live-main
/// `0db0a4faa`): every `float` key's test is `_num(v) and <range>`, and
/// `_num` (`serve/config.py:511-516`) is true for an `int` too, so a JSON
/// integer out of range is refused exactly like the float beside it. Each
/// refused value with the Python's `checked_sampling` text
/// (`serve/config.py:556-565`).
#[test]
fn test_an_integer_out_of_a_float_range_is_refused() {
    for (key, value, expected) in [
        ("temperature", -1, "a number >= 0 (0 = greedy)"),
        ("top_p", 0, "0 < top_p <= 1"),
        ("top_p", 2, "0 < top_p <= 1"),
        ("min_p", 2, "0 <= min_p <= 1"),
        ("repetition_penalty", 0, "a number > 0 (1 = off)"),
        ("repetition_penalty", -1, "a number > 0 (1 = off)"),
        ("tfs", 2, "a number 0..1 (0 or 1 = off)"),
        ("typical", 2, "a number 0..1 (0 or 1 = off)"),
        ("top_a", 2, "a number 0..1 (0 = off)"),
        ("xtc_threshold", 1, "a number 0..0.5"),
        ("xtc_probability", 2, "a number 0..1 (0 = off)"),
        ("dynatemp_min", -1, "a number >= 0"),
        ("dynatemp_max", -1, "a number >= 0"),
        ("dynatemp_exponent", -1, "a number >= 0"),
        ("smoothing_factor", -1, "a number >= 0 (0 = off)"),
    ] {
        let err = sampling::checked_sampling(&[(key, w(value))]).expect_err(&format!("{key}={value} is out of range"));
        assert_eq!(err, format!("{key}: expected {expected}, not {value}"));
    }
}

/// The same key's accepted boundaries, as the Python's `checked_sampling`
/// leaves them: the `0` and the `1` of the `0..=1` keys, `top_p` 1,
/// `xtc_threshold` 0, and a negative integer for the `_num` keys, which only
/// ask for a finite number (`serve/config.py:531-551`).
#[test]
fn test_an_integer_on_a_float_ranges_boundary_is_accepted() {
    for (key, value) in [
        ("temperature", 0),
        ("top_p", 1),
        ("min_p", 0),
        ("min_p", 1),
        ("repetition_penalty", 1),
        ("tfs", 0),
        ("tfs", 1),
        ("typical", 0),
        ("typical", 1),
        ("top_a", 0),
        ("xtc_threshold", 0),
        ("xtc_probability", 0),
        ("dynatemp_min", 0),
        ("dynatemp_max", 0),
        ("dynatemp_exponent", 0),
        ("smoothing_factor", 0),
        ("presence_penalty", -5),
        ("frequency_penalty", -5),
        ("smoothing_curve", -5),
    ] {
        sampling::checked_sampling(&[(key, w(value))])
            .unwrap_or_else(|e| panic!("{key}={value} is in range, refused: {e}"));
    }
}

/// The same ranges on the model file's `sampling` block
/// (`sampling_defaults_from_config`, `serve/config.py:568-587`): a JSON
/// integer out of range refuses the start with the Python's `[server] error:`
/// text, naming the value as Python's `repr` of the int prints it.
#[test]
fn test_the_model_file_refuses_an_integer_out_of_a_float_range() {
    for (key, value, expected) in [
        ("temperature", -1, "a number >= 0 (0 = greedy)"),
        ("top_p", 0, "0 < top_p <= 1"),
        ("min_p", 2, "0 <= min_p <= 1"),
        ("repetition_penalty", 0, "a number > 0 (1 = off)"),
        ("tfs", 2, "a number 0..1 (0 or 1 = off)"),
        ("xtc_threshold", 1, "a number 0..0.5"),
        ("smoothing_factor", -1, "a number >= 0 (0 = off)"),
    ] {
        let err = sampling::sampling_defaults_from_config(&json!({"sampling": {key: value}}))
            .expect_err(&format!("a model file's {key}={value} is out of range"));
        assert_eq!(
            err,
            format!("[server] error: sampling.{key}={value}: expected {expected}")
        );
    }
}

/// The model file's accepted integer boundaries, kept as the Python's
/// `convert(value)`: the `float` keys store them as floats
/// (`serve/config.py:579`).
#[test]
fn test_the_model_file_keeps_an_in_range_integer_as_a_float() {
    let got: BTreeMap<String, ModelDefault> =
        sampling::sampling_defaults_from_config(&json!({"sampling": {"top_p": 1, "min_p": 0, "xtc_threshold": 0}}))
            .expect("in range")
            .into_iter()
            .collect();
    let want: BTreeMap<String, ModelDefault> = [
        ("top_p".to_string(), ModelDefault::Sampled(d(1.0))),
        ("min_p".to_string(), ModelDefault::Sampled(d(0.0))),
        ("xtc_threshold".to_string(), ModelDefault::Sampled(d(0.0))),
    ]
    .into_iter()
    .collect();
    assert_eq!(got, want);
}

/// The distinction the Python does make: the `int` keys take `_whole`
/// (`serve/config.py:519-524`), so their boundaries are whole numbers and a
/// value with a fraction is refused where the same fraction is a plain number
/// for a `float` key (`serve/config.py:534, 538-540`).
#[test]
fn test_the_int_keys_keep_the_whole_number_check() {
    for (key, value) in [
        ("top_k", -1),
        ("top_k", 0),
        ("penalty_last_n", 0),
        ("penalty_last_n", 4096),
        ("seed", 0),
    ] {
        sampling::checked_sampling(&[(key, w(value))])
            .unwrap_or_else(|e| panic!("{key}={value} is in range, refused: {e}"));
    }
    for (key, value, expected) in [
        ("top_k", -2, "an integer >= 0 (0 or -1 = off: every token)"),
        ("penalty_last_n", -1, "an integer 0..4096 (the engine's penalty window)"),
        (
            "penalty_last_n",
            4097,
            "an integer 0..4096 (the engine's penalty window)",
        ),
    ] {
        let err = sampling::checked_sampling(&[(key, w(value))]).expect_err(&format!("{key}={value} is out of range"));
        assert_eq!(err, format!("{key}: expected {expected}, not {value}"));
    }
    for (key, expected) in [
        ("top_k", "an integer >= 0 (0 or -1 = off: every token)"),
        ("penalty_last_n", "an integer 0..4096 (the engine's penalty window)"),
        ("seed", "an integer"),
    ] {
        let err = sampling::checked_sampling(&[(key, d(2.5))]).expect_err("a fraction is not a whole number");
        assert_eq!(err, format!("{key}: expected {expected}, not 2.5"));
    }
}

/// A bool is neither `_num` nor `_whole` (`serve/config.py:511-524`): every
/// sampling key refuses it, the range keys and the `_num` keys alike, printing
/// it Python's way (`True`/`False`).
#[test]
fn test_a_bool_is_refused_by_every_sampling_key() {
    for (key, value, expected) in [
        ("presence_penalty", flag(false), "a number"),
        ("frequency_penalty", flag(false), "a number"),
        ("smoothing_curve", flag(true), "a number"),
        ("temperature", flag(true), "a number >= 0 (0 = greedy)"),
        ("top_p", flag(true), "0 < top_p <= 1"),
        ("min_p", flag(false), "0 <= min_p <= 1"),
        ("repetition_penalty", flag(true), "a number > 0 (1 = off)"),
        ("xtc_threshold", flag(true), "a number 0..0.5"),
        ("top_k", flag(true), "an integer >= 0 (0 or -1 = off: every token)"),
        (
            "penalty_last_n",
            flag(true),
            "an integer 0..4096 (the engine's penalty window)",
        ),
        ("seed", flag(true), "an integer"),
    ] {
        let shown = if value == flag(true) { "True" } else { "False" };
        let err = sampling::checked_sampling(&[(key, value)]).expect_err(&format!("{key} is a bool"));
        assert_eq!(err, format!("{key}: expected {expected}, not {shown}"));
    }
    let err = sampling::sampling_defaults_from_config(&json!({"sampling": {"presence_penalty": false}}))
        .expect_err("a model file's bool is not a number");
    assert_eq!(
        err,
        "[server] error: sampling.presence_penalty=False: expected a number"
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

/// Python: the option's value is the launch default the server reads:
/// `serve/config.py:859` (`--reasoning-budget-tokens`, `type=budget_count`) and
/// `serve/server.py:507` (`svc.reasoning_budget_tokens = a.reasoning_budget_tokens
/// or 0`). Given on the command line, in the file, or left out: the merged
/// settings answer with the Python's figure, `0` included.
#[test]
fn test_a_given_budget_is_the_launch_default() {
    assert_eq!(
        parse_ok("budget_cli", &["--reasoning-budget-tokens", "30"], None).reasoning_budget_tokens(),
        Some(30)
    );
    assert_eq!(
        parse_ok("budget_zero", &["--reasoning-budget-tokens", "0"], None).reasoning_budget_tokens(),
        Some(0),
        "0 is a budget (no thinking room), not the default"
    );
    assert_eq!(
        parse_ok(
            "budget_file",
            &[],
            Some(&json!({"server": {"reasoning-budget-tokens": 40}}))
        )
        .reasoning_budget_tokens(),
        Some(40)
    );
    assert_eq!(
        parse_ok(
            "budget_both",
            &["--reasoning-budget-tokens", "30"],
            Some(&json!({"server": {"reasoning-budget-tokens": 40}}))
        )
        .reasoning_budget_tokens(),
        Some(30),
        "the command line wins over the file"
    );
}
