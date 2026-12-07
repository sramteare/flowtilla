//! Port of `serve/tests/test_config.py` class `SlotContext`
//! (`~/dev/basalt-builds/basalt-card-choice/serve`): every slot reaches the
//! whole `--max-context`, the slots, their KV pool and the answer room as the
//! startup line shows them.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use serde_json::{json, Value};

use flowtilla_config::cli;
use flowtilla_config::sampling;
use flowtilla_config::schema;

fn path_of(tag: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("slot_{tag}.json"))
}

fn write_json(tag: &str, obj: &Value) -> PathBuf {
    let path = path_of(tag);
    fs::write(&path, obj.to_string()).expect("the fixture file is writable");
    path
}

fn argv_of(items: &[&str]) -> Vec<String> {
    items.iter().map(|word| (*word).to_owned()).collect()
}

fn one_model(file: &schema::ConfigFile, argv: &[String]) -> cli::ModelSettings {
    let typed = cli::parse_server_cli(argv).unwrap_or_else(|e| panic!("{argv:?} refused: {e}"));
    let mut models = cli::model_settings(file, &typed).unwrap_or_else(|e| panic!("the merge refused: {e}"));
    assert_eq!(models.len(), 1, "the fixture names one model");
    models.pop().expect("the one model")
}

/// The Python's `parse` without a config file: the command line's model.
fn line_settings(items: &[&str]) -> cli::ModelSettings {
    one_model(&schema::ConfigFile::default(), &argv_of(items))
}

/// The Python's `model_settings(build_parser(), ["--config", conf(obj)] +
/// cli)`: the file as it is written (no `v2` reshaping), the command line
/// over it.
fn file_settings(tag: &str, obj: &Value, items: &[&str]) -> cli::ModelSettings {
    let path = write_json(tag, obj);
    let file = schema::load_config_file(&path).unwrap_or_else(|e| panic!("{obj} refused at load: {e}"));
    let mut argv = vec!["--config".to_string(), path.display().to_string()];
    argv.extend(argv_of(items));
    one_model(&file, &argv)
}

/// A refused start (`SystemExit` in the Python): the refusal's text, whether
/// the file's load or the merged words refuse it.
fn refusal(tag: &str, items: &[&str], cfg: Option<&Value>) -> String {
    let (file, argv) = match cfg {
        None => (schema::ConfigFile::default(), argv_of(items)),
        Some(obj) => {
            let path = write_json(tag, obj);
            match schema::load_config_file(&path) {
                Err(e) => return e,
                Ok(f) => {
                    let mut argv = vec!["--config".to_string(), path.display().to_string()];
                    argv.extend(argv_of(items));
                    (f, argv)
                }
            }
        }
    };
    match cli::parse_server_cli(&argv).and_then(|typed| cli::model_settings(&file, &typed)) {
        Ok(models) => panic!("{items:?} {cfg:?} parsed: {models:?}"),
        Err(e) => e,
    }
}

/// The `--max-context` word the engine is given (`serve.engine.flags.
/// flag_value(file_words + cli_words, "--max-context")`).
fn context(a: &cli::ModelSettings) -> Option<String> {
    let words: Vec<String> = a.file_words.iter().chain(a.cli_words.iter()).cloned().collect();
    schema::flag_value(&words, "--max-context").map(str::to_string)
}

fn known(items: &[&str]) -> BTreeSet<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// Python: tests/test_config.py::SlotContext::test_every_slot_reaches_the_whole_context
#[test]
fn test_every_slot_reaches_the_whole_context() {
    let cases: [(&str, &[&str], Option<&str>); 2] = [
        ("4", &["--max-running", "4", "--max-context", "262144"], Some("262144")),
        ("", &["--max-context", "262144"], Some("262144")),
    ];
    for (_, words, want) in cases {
        assert_eq!(context(&line_settings(words)).as_deref(), want);
    }
    assert_eq!(
        context(&file_settings(
            "ctx_engine",
            &json!({"models": [{"model": "m.basalt"}], "engine": {"max-context": 8192}}),
            &["--max-running", "4"]
        ))
        .as_deref(),
        Some("8192")
    );
    assert_eq!(
        context(&line_settings(&["--max-running", "4"])).as_deref(),
        None,
        "the engine's own default"
    );
}

/// Python: tests/test_config.py::SlotContext::test_max_running_takes_up_to_64
#[test]
fn test_max_running_takes_up_to_64() {
    let a = line_settings(&["--max-running", "64", "--max-context", "262144"]);
    assert_eq!(a.max_running(), Some(64));
    for bad in ["0", "65"] {
        let msg = refusal("mr_bad", &["--max-running", bad], None);
        assert!(msg.contains("1..64"), "{bad}: refused with: {msg}");
    }
}

/// Python: tests/test_config.py::SlotContext::test_the_slot_line_shows_each_slots_reach
#[test]
fn test_the_slot_line_shows_each_slots_reach() {
    assert_eq!(
        sampling::slots_text(8, 262_144, true),
        "slots 8 \u{d7} up to 262144 ctx"
    );
}

/// Python: tests/test_config.py::SlotContext::test_parallel_is_not_a_setting
#[test]
fn test_parallel_is_not_a_setting() {
    let a = file_settings(
        "parallel",
        &json!({"models": [{"model": "a.basalt", "parallel": 2}]}),
        &[],
    );
    let err = schema::check_engine_flags(
        &a.file_words,
        Some(&known(&["--max-running", "--max-context"])),
        "config",
    )
    .expect_err("--parallel is not an engine flag");
    assert!(err.contains("--parallel is not an engine flag"), "got: {err}");
}

/// Python: tests/test_config.py::SlotContext::test_engine_line_shows_the_context_as_given
#[test]
fn test_engine_line_shows_the_context_as_given() {
    let a = line_settings(&["--max-running", "4", "--max-context", "65536"]);
    let items = schema::start_items(&a.file_words, &a.cli_words, None, false);
    assert!(
        items.iter().any(|item| item == "ctx=65536"),
        "the line shows the context as given: {items:?}"
    );
}

/// Python: tests/test_config.py::SlotContext::test_slot_full_context_is_gone
#[test]
fn test_slot_full_context_is_gone() {
    let a = line_settings(&["--max-running", "4", "--slot-full-context"]);
    assert!(
        a.cli_words.iter().any(|word| word == "--slot-full-context"),
        "an engine word, as typed: {:?}",
        a.cli_words
    );
    let err = schema::check_engine_flags(
        &a.cli_words,
        Some(&known(&["--max-running", "--max-context"])),
        "command line",
    )
    .expect_err("--slot-full-context is not an engine flag");
    assert!(err.contains("--slot-full-context is not an engine flag"), "got: {err}");
    let a = file_settings(
        "sfc_entry",
        &json!({"models": [{"model": "a.basalt", "slot-full-context": true}]}),
        &[],
    );
    assert!(
        a.file_words.iter().any(|word| word == "--slot-full-context"),
        "the file's word: {:?}",
        a.file_words
    );
}

/// Python: tests/test_config.py::SlotContext::test_kv_pool_setting
#[test]
fn test_kv_pool_setting() {
    let a = line_settings(&["--max-running", "4", "--max-context", "65536"]);
    let words: Vec<String> = a.file_words.iter().chain(a.cli_words.iter()).cloned().collect();
    assert!(
        !words.iter().any(|word| word == "--kv-pool"),
        "on by default: no engine word"
    );
    let a = line_settings(&["--max-running", "4", "--max-context", "65536", "--no-kv-pool"]);
    assert!(!a.kv_pool());
    assert_eq!(schema::flag_value(&a.cli_words, "--kv-pool"), Some("off"));
    assert_eq!(schema::flag_value(&a.cli_words, "--max-running"), Some("4"));
    assert_eq!(schema::flag_value(&a.cli_words, "--max-context"), Some("65536"));
    let a = file_settings(
        "kv_entry",
        &json!({"models": [{"model": "a.basalt", "max-running": 2, "kv-pool": false}]}),
        &[],
    );
    assert!(!a.kv_pool());
    assert_eq!(schema::flag_value(&a.file_words, "--kv-pool"), Some("off"));
    assert_eq!(sampling::slots_text(4, 65_536, true), "slots 4 \u{d7} up to 65536 ctx");
    assert_eq!(sampling::slots_text(4, 65_536, false), "slots 4 \u{d7} 65536 ctx");
}

/// Python: tests/test_config.py::SlotContext::test_answer_room_setting
#[test]
fn test_answer_room_setting() {
    use cli::AnswerRoom::{Auto, Tokens};
    assert_eq!(line_settings(&[]).answer_room(), Auto);
    assert_eq!(line_settings(&["--answer-room", "auto"]).answer_room(), Auto);
    assert_eq!(line_settings(&["--answer-room", "1024"]).answer_room(), Tokens(1024));
    assert_eq!(line_settings(&["--answer-room", "0"]).answer_room(), Tokens(0));
    let room = |tag: &str, value: Value| {
        file_settings(
            tag,
            &json!({"models": [{"model": "m.basalt", "answer-room": value}]}),
            &[],
        )
        .answer_room()
    };
    assert_eq!(room("ar_4096", json!(4096)), Tokens(4096));
    assert_eq!(room("ar_auto", json!("auto")), Auto);
    assert_eq!(room("ar_text", json!("100")), Tokens(100));
    assert_eq!(
        file_settings(
            "ar_engine_zero",
            &json!({"models": [{"model": "m.basalt"}], "engine": {"answer-room": 0}}),
            &[]
        )
        .answer_room(),
        Tokens(0)
    );
    for (i, bad) in [
        json!(false),
        json!(true),
        json!(-1),
        json!("-1"),
        json!("off"),
        json!("1.5"),
        json!(1.5),
        json!(null),
        json!([1]),
        json!(""),
    ]
    .into_iter()
    .enumerate()
    {
        let msg = refusal(
            &format!("ar_bad_{i}"),
            &[],
            Some(&json!({"engine": {"answer-room": bad}, "models": [{"model": "m.basalt"}]})),
        );
        assert!(
            msg.find("answer-room").is_some_and(|at| msg[at..].contains("auto")),
            "{bad}: refused naming the room and auto: {msg}"
        );
    }
    for bad in ["-1", "x", "1.5", "false"] {
        let msg = refusal("ar_bad_cli", &["--answer-room", bad], None);
        assert!(msg.contains("expected"), "{bad:?}: refused with: {msg}");
    }
    let a = line_settings(&["--no-answer-room"]);
    assert_eq!(a.answer_room(), Auto, "no longer a server flag: it goes to the engine");
    assert!(
        a.cli_words.iter().any(|word| word == "--no-answer-room"),
        "{:?}",
        a.cli_words
    );
}
