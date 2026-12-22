//! Port of `serve/tests/test_config.py` classes `ConfigFile` and `ApiKey`
//! (Basalt's `serve/`, tree basalt-card-choice).

// The Python doc tags below name Python identifiers (doc_markdown), and the
// JSON fixtures are passed by value into the helpers.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::doc_markdown,
    clippy::needless_pass_by_value
)]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use flowtilla_config::cli;
use flowtilla_config::schema;

fn tmp(tag: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("cfg_{tag}.json"))
}

fn write_text(tag: &str, text: &str) -> PathBuf {
    let p = tmp(tag);
    fs::write(&p, text).expect("cannot write the test config");
    p
}

fn conf(tag: &str, obj: Value) -> PathBuf {
    write_text(tag, &obj.to_string())
}

fn load(tag: &str, obj: Value) -> schema::ConfigFile {
    let text = obj.to_string();
    let p = write_text(tag, &text);
    match schema::load_config_file(&p) {
        Ok(cfg) => cfg,
        Err(e) => panic!("expected {text} to load, refused: {e}"),
    }
}

fn err_of(tag: &str, obj: Value) -> String {
    let text = obj.to_string();
    let p = write_text(tag, &text);
    match schema::load_config_file(&p) {
        Ok(cfg) => panic!("expected {text} to be refused, loaded: {cfg:?}"),
        Err(e) => e,
    }
}

fn parse_cli(args: &[&str]) -> cli::Parsed {
    let words: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
    match cli::parse_server_cli(&words) {
        Ok(p) => p,
        Err(e) => panic!("expected {args:?} to parse, refused: {e}"),
    }
}

/// The word after the last `flag` (Python `serve.engine.flags.flag_value`).
fn flag_value<'a>(words: &'a [String], flag: &str) -> Option<&'a str> {
    words
        .iter()
        .rposition(|w| w == flag)
        .and_then(|i| words.get(i + 1))
        .map(String::as_str)
}

fn ss(words: &[String]) -> Vec<&str> {
    words.iter().map(String::as_str).collect()
}

fn strs(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// Python: tests/test_config.py::ConfigFile::test_blocks
#[test]
fn test_blocks() {
    let cfg = load(
        "blocks",
        json!({"version": 2,
               "server": {"port": 9000, "lazy": false, "allowed-host": ["a", "b"]},
               "engine": {"--kv": "int8", "resident-experts": true, "vision": 2},
               "models": [{"model": "m.basalt", "max-context": 32768, "--gpu": "0,1"}]}),
    );
    assert_eq!(
        ss(&cfg.server_argv),
        ["--port", "9000", "--allowed-host", "a", "--allowed-host", "b"]
    );
    let entry = &cfg.models[0];
    assert_eq!(ss(&entry.argv[..2]), ["--vision", "2"]);
    assert_eq!(flag_value(&entry.argv, "--gpu"), Some("0,1"));
    assert_eq!(ss(&entry.shared_words), ["--kv", "int8", "--resident-experts"]);
    assert_eq!(ss(&entry.own_words), ["--max-context", "32768"]);
}

/// Python: tests/test_config.py::ConfigFile::test_paths_are_relative_to_the_file
#[test]
fn test_paths_are_relative_to_the_file() {
    let p = conf(
        "paths",
        json!({"server": {"tokenizer": "tok"}, "models": [{"model": "m/x.basalt"}]}),
    );
    let cfg = schema::load_config_file(&p).expect("the file must load");
    let here = fs::canonicalize(p.parent().expect("the file has a parent")).expect("canonicalize");
    assert_eq!(
        ss(&cfg.server_argv),
        ["--tokenizer", here.join("tok").to_str().expect("utf-8")]
    );
    let want = here.join("m").join("x.basalt");
    assert_eq!(ss(&cfg.models[0].argv), ["--model", want.to_str().expect("utf-8")]);
    assert_eq!(cfg.models[0].path, want.to_str().expect("utf-8"));
}

/// Python: tests/test_config.py::ConfigFile::test_the_exact_shape
/// adapted: `model_settings` merges the file with the command line into typed
/// settings; this checks the loaded file's words directly.
#[test]
fn test_the_exact_shape() {
    let cfg = load(
        "exact_shape",
        json!({"engine": {"conversation-cache-disk-mib": 32768, "idle-sleep": 300, "pool-workers": 8, "vram-reserve-mib": 500},
               "models": [
                 {"alias": "Qwen 3.8 FN", "gpu": "all", "gpu-mode": "peer", "kv": "int8", "max-context": 262_144,
                  "model": "a.basalt", "max-running": 4, "vision": "dynamic"},
                 {"alias": "DeepSeek V4.1 Flash", "gpu": [0, 1], "gpu-mode": "peer", "gpu-share": [3, 1], "max-context": 1_048_576,
                  "model": "b.basalt", "vision": "dynamic"}],
               "server": {"host": "0.0.0.0", "port": 8080}}),
    );
    let (qwen, ds) = (&cfg.models[0], &cfg.models[1]);
    assert_eq!(flag_value(&qwen.argv, "--alias"), Some("Qwen 3.8 FN"));
    assert_eq!(flag_value(&qwen.argv, "--max-running"), Some("4"));
    assert_eq!(flag_value(&qwen.argv, "--gpu"), Some("all"));
    assert_eq!(flag_value(&ds.argv, "--gpu-mode"), Some("peer"));
    assert_eq!(flag_value(&ds.argv, "--gpu"), Some("0,1"));
    assert_eq!(flag_value(&ds.argv, "--gpu-share"), Some("3,1"));
    assert_eq!(flag_value(&ds.argv, "--alias"), Some("DeepSeek V4.1 Flash"));
    assert_eq!(flag_value(&ds.argv, "--max-running"), None);
    for entry in &cfg.models {
        assert_eq!(flag_value(&entry.argv, "--vision"), Some("dynamic"));
        assert_eq!(flag_value(&entry.argv, "--idle-sleep"), Some("300"));
        assert_eq!(flag_value(&entry.shared_words, "--pool-workers"), Some("8"));
        assert_eq!(flag_value(&entry.shared_words, "--vram-reserve-mib"), Some("500"));
        assert_eq!(
            flag_value(&entry.shared_words, "--conversation-cache-disk-mib"),
            Some("32768")
        );
    }
    assert_eq!(flag_value(&qwen.own_words, "--kv"), Some("int8"));
    assert_eq!(flag_value(&ds.own_words, "--kv"), None);
    assert_eq!(flag_value(&qwen.argv, "--max-running"), Some("4"));
    assert_eq!(flag_value(&qwen.own_words, "--max-context"), Some("262144"));
    assert_eq!(flag_value(&ds.own_words, "--max-context"), Some("1048576"));
    assert_eq!(ss(&cfg.server_argv), ["--host", "0.0.0.0", "--port", "8080"]);
}

/// Python: serve/tests/test_config.py::test_disk_write_queue_is_independent_of_disk_budget
#[test]
fn test_disk_write_queue_is_independent_of_disk_budget() {
    let cfg = load(
        "disk_write_queue",
        json!({"engine": {"conversation-cache-disk-mib": 32768, "conversation-cache-disk-queue-mib": 16384},
               "models": [{"model": "a.basalt"}, {"model": "b.basalt", "conversation-cache-disk-queue-mib": 0}]}),
    );
    let words = |entry: &schema::ModelEntry| {
        entry
            .shared_words
            .iter()
            .chain(entry.own_words.iter())
            .cloned()
            .collect::<Vec<_>>()
    };
    let inherited = words(&cfg.models[0]);
    let overridden = words(&cfg.models[1]);
    for words in [&inherited, &overridden] {
        assert_eq!(flag_value(words, "--conversation-cache-disk-mib"), Some("32768"));
    }
    assert_eq!(
        flag_value(&inherited, "--conversation-cache-disk-queue-mib"),
        Some("16384")
    );
    assert_eq!(
        flag_value(&overridden, "--conversation-cache-disk-queue-mib"),
        Some("0")
    );
}

/// Python: tests/test_config.py::ConfigFile::test_model_entry_boolean_false_overrides_engine_true
/// adapted: checked as word lists instead of the typed settings `model_settings` parses.
#[test]
fn test_model_entry_boolean_false_overrides_engine_true() {
    let cfg = load(
        "bool_false",
        json!({"version": 2,
               "engine": {"fit-max-tokens": true, "grammar": true, "resident-experts": true, "route-tail-skip": 7},
               "models": [
                 {"model": "a.basalt", "max-running": 2, "max-context": 8192},
                 {"model": "b.basalt", "max-running": 2, "max-context": 8192,
                  "fit-max-tokens": false, "grammar": false, "resident-experts": false, "route-tail-skip": false}]}),
    );
    let (a, b) = (&cfg.models[0], &cfg.models[1]);
    assert_eq!(flag_value(&a.own_words, "--max-context"), Some("8192"));
    assert!(a.argv.iter().any(|w| w == "--fit-max-tokens"));
    assert!(a.argv.iter().any(|w| w == "--grammar"));
    assert!(a.shared_words.iter().any(|w| w == "--resident-experts"));
    assert_eq!(flag_value(&a.shared_words, "--route-tail-skip"), Some("7"));
    assert!(!b.argv.iter().any(|w| w == "--fit-max-tokens"));
    assert!(b.argv.iter().any(|w| w == "--no-grammar"));
    assert_eq!(flag_value(&b.own_words, "--max-context"), Some("8192"));
    assert!(!b.shared_words.iter().any(|w| w == "--resident-experts"));
    assert!(!b.shared_words.iter().any(|w| w == "--route-tail-skip"));
}

/// Python: tests/test_config.py::ConfigFile::test_the_ram_reserve
#[test]
fn test_the_ram_reserve() {
    let cfg = load(
        "ram_reserve",
        json!({"engine": {"ram-reserve-mib": 4096}, "models": [{"model": "a.basalt"}, {"model": "b.basalt"}]}),
    );
    for entry in &cfg.models {
        assert_eq!(flag_value(&entry.shared_words, "--ram-reserve-mib"), Some("4096"));
    }
}

/// Python: tests/test_config.py::ConfigFile::test_the_outside_mib
#[test]
fn test_the_outside_mib() {
    assert_eq!(parse_cli(&[]).args.outside_mib, 4096);
    assert_eq!(parse_cli(&["--outside-mib", "0"]).args.outside_mib, 0);
    let cfg = load(
        "outside_mib",
        json!({"version": 2, "models": [{"model": "m.basalt"}], "server": {"outside-mib": 8192}}),
    );
    assert_eq!(ss(&cfg.server_argv), ["--outside-mib", "8192"]);
}

/// Python: tests/test_config.py::ConfigFile::test_version
/// adapted: the migration command is checked as printed text; this repo has no
/// migration script to stat.
#[test]
fn test_version() {
    let entry = json!({"model": "m.basalt"});
    load("version_none", json!({"models": [entry.clone()]}));
    load("version_two", json!({"version": 2, "models": [entry.clone()]}));
    for (i, old) in [
        json!({"server": {"model": "m.basalt"}, "engine": {"kv": "int8"}}),
        json!({"v": 1, "models": [entry.clone()]}),
        json!({"version": 1, "models": [entry.clone()]}),
        json!({}),
    ]
    .into_iter()
    .enumerate()
    {
        let msg = err_of(&format!("version_old{i}"), old.clone());
        assert!(
            msg.contains("Basalt requires v2 config, please upgrade"),
            "expected the upgrade refusal for {old}, got: {msg}"
        );
    }
    let p = conf("version_v1", json!({"server": {"model": "m.basalt"}}));
    let msg = schema::load_config_file(&p).expect_err("a v1 file must be refused");
    let words: Vec<&str> = msg.split("upgrade: ").nth(1).expect("the command").split(' ').collect();
    assert_eq!(
        (words[0], words[2], words[3]),
        ("python3", p.to_str().expect("utf-8"), "-o")
    );
    assert!(words[1].ends_with("config_v1_to_v2.py"), "migration tool: {}", words[1]);
    assert!(words[4].ends_with(".v2.json"), "suggested file: {}", words[4]);
    let msg = err_of("version_v3", json!({"version": 3, "models": [entry.clone()]}));
    assert!(msg.contains("this is a v3 config; this Basalt reads v2"), "got: {msg}");
    for (i, bad) in [json!("2"), json!(true), json!(2.5)].into_iter().enumerate() {
        let msg = err_of(
            &format!("version_bad{i}"),
            json!({"version": bad, "models": [entry.clone()]}),
        );
        assert!(msg.contains("whole number"), "for {bad}: got: {msg}");
    }
}

/// Python: tests/test_config.py::ConfigFile::test_top_level_settings_a_model_lacks_are_left_out_for_it
/// adapted: the `refused(path, group)` engine-probe filter runs at start
/// (later step); at load every model carries the shared words.
#[test]
fn test_top_level_settings_a_model_lacks_are_left_out_for_it() {
    let cfg = load(
        "shared_left_out",
        json!({"engine": {"kv": "int8", "spec": 7, "pool-workers": 8},
               "models": [{"model": "a.basalt"}, {"model": "b.basalt", "route-prior": 1}]}),
    );
    let shared = ["--kv", "int8", "--spec", "7", "--pool-workers", "8"];
    assert_eq!(ss(&cfg.models[0].shared_words), shared);
    assert_eq!(cfg.models[0].own_words, [] as [String; 0]);
    assert_eq!(ss(&cfg.models[1].shared_words), shared);
    assert_eq!(ss(&cfg.models[1].own_words), ["--route-prior", "1"]);
}

/// Python: tests/test_config.py::ConfigFile::test_model_and_alias_do_not_go_with_a_config
/// adapted: checked on the rejection function instead of through `model_settings`.
#[test]
fn test_model_and_alias_do_not_go_with_a_config() {
    let one = |m: Option<&str>, a: Option<&str>| cli::reject_model_cli_with_config(m, a).expect_err("must refuse");
    assert_eq!(
        one(Some("b.basalt"), None),
        "--model is not supported when using a config file"
    );
    assert_eq!(
        one(None, Some("x")),
        "--alias is not supported when using a config file"
    );
    assert_eq!(
        one(Some("b.basalt"), Some("x")),
        "--model and --alias are not supported when using a config file"
    );
    cli::reject_model_cli_with_config(None, None).expect("nothing given");
}

/// Python: tests/test_config.py::ConfigFile::test_the_command_line_applies_to_every_model
/// adapted: applying command-line settings to every entry is `model_settings`
/// merge work (later step); the engine-word passthrough of unknown flags is not.
#[test]
fn test_the_command_line_applies_to_every_model() {
    let p = conf(
        "cli_every_model",
        json!({"models": [{"model": "a.basalt", "max-running": 2, "max-context": 8192}, {"model": "b.basalt"}]}),
    );
    let parsed = parse_cli(&["--config", p.to_str().expect("utf-8"), "--kv", "int8"]);
    assert_eq!(parsed.args.config.as_deref(), Some(p.to_str().expect("utf-8")));
    assert_eq!(ss(&parsed.engine_words), ["--kv", "int8"]);
    let cfg = schema::load_config_file(&p).expect("the file must load");
    assert_eq!(flag_value(&cfg.models[0].own_words, "--max-context"), Some("8192"));
}

/// Python: tests/test_config.py::ConfigFile::test_errors
#[test]
#[allow(clippy::too_many_lines)] // the Python's one table of refusals
fn test_errors() {
    let entry = json!({"model": "m.basalt"});
    let cases: Vec<(Value, &str)> = vec![
        (json!({"spec": 7, "models": [entry.clone()]}), "unexpected key"),
        (json!({"models": []}), "at least one"),
        (json!({"models": [1]}), "at least one"),
        (json!({"models": {}}), "at least one"),
        (json!({"models": [{"alias": "x"}]}), "models[0]: \"model\" names"),
        (json!({"models": [{"model": 3}]}), "models[0]: \"model\" names"),
        (
            json!({"models": [entry.clone(), {"model": "b", "port": 1}]}),
            "models[1].port: a server option",
        ),
        (
            json!({"models": [{"model": "b", "vision": true}]}),
            "vision: use one of",
        ),
        (json!({"models": [{"model": "b", "max-running": [1]}]}), "one value"),
        (
            json!({"models": [{"model": "b", "fit-max-tokens": 1}]}),
            "true or false",
        ),
        (
            json!({"models": [entry.clone()], "server": {"nope": 1}}),
            "not a server option",
        ),
        (
            json!({"models": [entry.clone()], "server": {"spec": 7}}),
            "not a server option (engine flags go under",
        ),
        (
            json!({"models": [entry.clone()], "server": {"engine-bin": "/x/basalt"}}),
            "engine-bin is set by basalt serve",
        ),
        (
            json!({"models": [entry.clone()], "server": {"max-running": 2}}),
            "a model setting",
        ),
        (
            json!({"models": [entry.clone()], "server": {"model": "m"}}),
            "a model setting",
        ),
        (json!({"models": [entry.clone()], "server": {"port": [1]}}), "one value"),
        (
            json!({"models": [entry.clone()], "server": {"config": "x"}}),
            "not a server option",
        ),
        (
            json!({"models": [entry.clone()], "engine": {"port": 1}}),
            "a server option",
        ),
        (
            json!({"models": [entry.clone()], "engine": {"model": "x"}}),
            "in a model entry",
        ),
        (
            json!({"models": [entry.clone()], "engine": {"spec": null}}),
            "expected a string or number",
        ),
        (
            json!({"models": [entry.clone()], "engine": {"spec": ""}}),
            "expected a string or number",
        ),
        (
            json!({"models": [entry.clone()], "engine": {"control-vector-layer-range": []}}),
            "must be a list [start, end], got []",
        ),
        (
            json!({"models": [entry.clone()], "engine": {"control-vector-layer-range": "4 44"}}),
            "control-vector-layer-range must be a list [start, end], got \"4 44\"",
        ),
        (
            json!({"models": [entry.clone()], "engine": {"control-vector-layer-range": [4]}}),
            "must be a list",
        ),
        (
            json!({"models": [entry.clone()], "engine": {"kv": ["int8", "x"]}}),
            "kv takes one value, got [\"int8\", \"x\"]",
        ),
        (
            json!({"models": [entry.clone(), {"model": "b", "control-vector-layer-range": 4}]}),
            "must be a list",
        ),
        (
            json!({"models": [entry.clone()], "engine": {"control-vector-layer-range": [4, [44]]}}),
            "expected a string or number",
        ),
        (
            json!({"models": [entry.clone()], "engine": {"control-vector-layer-range": [4, true]}}),
            "expected a string or number",
        ),
        (
            json!({"models": [entry.clone()], "engine": {"kv": {"a": 1}}}),
            "expected a string or number",
        ),
        (json!({"models": [entry.clone()], "engine": []}), "must be an object"),
    ];
    for (i, (obj, msg)) in cases.iter().enumerate() {
        let got = err_of(&format!("errors{i}"), obj.clone());
        assert!(got.contains(msg), "for {obj}: expected {msg:?}, got: {got}");
    }
    for (i, text) in ["[1]", "{"].into_iter().enumerate() {
        let p = write_text(&format!("errors_raw{i}"), text);
        assert!(schema::load_config_file(&p).is_err(), "{text} must be refused");
    }
    let err =
        schema::load_config_file(Path::new("/nonexistent/config.json")).expect_err("a missing file must be refused");
    assert!(err.contains("cannot read"), "got: {err}");
}

/// Python: tests/test_config.py::ConfigFile::test_unknown_engine_key
#[test]
fn model_kind_accepts_chat_and_embeddings() {
    for (tag, value, expected) in [
        ("kind_chat", "chat", schema::ModelKind::Chat),
        ("kind_embeddings", "embeddings", schema::ModelKind::Embeddings),
    ] {
        let cfg = load(
            tag,
            json!({"version": 2, "models": [{"model": "a.basalt", "kind": value}]}),
        );
        let parsed = parse_cli(&[]);
        let settings = cli::model_settings(&cfg, &parsed).expect("a valid kind merges");
        assert_eq!(settings[0].kind(), expected);
    }
}

#[test]
fn model_kind_accepts_asr() {
    let cfg = load(
        "kind_asr",
        json!({"version": 2, "models": [{"model": "a.basalt", "kind": "asr"}]}),
    );
    let parsed = parse_cli(&[]);
    let settings = cli::model_settings(&cfg, &parsed).expect("a valid kind merges");
    assert_eq!(settings[0].kind(), schema::ModelKind::Asr);
}

#[test]
fn model_kind_refuses_other_values() {
    let number = err_of(
        "kind_number",
        json!({"version": 2, "models": [{"model": "a.basalt", "kind": 5}]}),
    );
    assert_eq!(number, r#"models[0].kind: "chat", "embeddings" or "asr", not 5"#);
    let bogus = err_of(
        "kind_bogus",
        json!({"version": 2, "models": [{"model": "a.basalt", "kind": "bogus"}]}),
    );
    assert_eq!(bogus, r#"models[0].kind: "chat", "embeddings" or "asr", not 'bogus'"#);
}

#[test]
fn model_settings_kind_defaults_and_last_occurrence_wins() {
    let cfg = load(
        "kind_last_occurrence",
        json!({"version": 2, "models": [{"model": "a.basalt"}]}),
    );
    let parsed = parse_cli(&["--kind", "chat", "--kind", "embeddings"]);
    let settings = cli::model_settings(&cfg, &parsed).expect("the last kind wins");
    assert_eq!(settings[0].kind(), schema::ModelKind::Embeddings);
    let parsed = parse_cli(&[]);
    let settings = cli::model_settings(&cfg, &parsed).expect("the default kind stands");
    assert_eq!(settings[0].kind(), schema::ModelKind::Chat);
}

#[test]
fn test_unknown_engine_key() {
    let known: BTreeSet<String> = ["--spec", "--kv"].iter().map(|s| (*s).to_string()).collect();
    let words = |items: &[&str]| strs(items);
    let shared = load(
        "unknown_engine_key",
        json!({"engine": {"spc": 1}, "models": [{"model": "m"}]}),
    )
    .models[0]
        .shared_words
        .clone();
    let err =
        schema::check_engine_flags(&shared, Some(&known), "--config c.json").expect_err("--spc is not an engine flag");
    assert!(err.contains("--spc is not an engine flag"), "got: {err}");
    schema::check_engine_flags(&words(&["--kv", "int8"]), Some(&known), "x").expect("known flag");
    schema::check_engine_flags(&words(&["--spec", "-1", "--kv", "int8"]), Some(&known), "x")
        .expect("value words are not names");
    schema::check_engine_flags(&words(&["--anything", "1"]), None, "x").expect("no readable binary: unchecked");
    let err = schema::check_engine_flags(&words(&["--kv", "int8", "--kvv", "1"]), Some(&known), "command line")
        .expect_err("--kvv is not an engine flag");
    assert!(err.contains("command line: --kvv is not an engine flag"), "got: {err}");
}

/// Python: tests/test_config.py::ConfigFile::test_list_values_become_words
#[test]
fn test_list_values_become_words() {
    let cfg = load(
        "list_values",
        json!({"models": [{"model": "m"}], "engine": {
            "control-vector-layer-range": [4, 44], "kv": "int8", "resident_experts": true, "no-x": false, "rate": 0.5}}),
    );
    assert_eq!(
        ss(&cfg.models[0].shared_words),
        [
            "--control-vector-layer-range",
            "4",
            "44",
            "--kv",
            "int8",
            "--resident-experts",
            "--rate",
            "0.5"
        ]
    );
}

/// Python: tests/test_config.py::ApiKey::test_the_config_cannot_hold_a_key
#[test]
fn test_the_config_cannot_hold_a_key() {
    for (i, obj) in [
        json!({"server": {"api-key": "k"}}),
        json!({"server": {"--api_key": "k"}}),
        json!({"server": {"API-KEY": "k"}}),
        json!({"engine": {"api-key": "k"}}),
        json!({"models": [{"model": "m", "api-key": "k"}]}),
    ]
    .into_iter()
    .enumerate()
    {
        let mut obj = obj;
        if obj.get("models").is_none() {
            obj["models"] = json!([{"model": "m"}]);
        }
        let msg = err_of(&format!("api_key{i}"), obj.clone());
        assert!(
            msg.contains("api-key can't be set in a config file"),
            "for {obj}: got: {msg}"
        );
    }
}

/// Python: tests/test_config.py::ApiKey::test_a_network_host_from_the_config_starts_without_a_key
/// adapted: the config-into-settings merge is `model_settings` (later step);
/// the command line and the file's `--host` words are checked.
#[test]
fn test_a_network_host_from_the_config_starts_without_a_key() {
    let a = parse_cli(&[]);
    assert_eq!(a.args.host, "127.0.0.1");
    assert_eq!(a.args.api_key, "");
    let a = parse_cli(&["--api-key", "k"]);
    assert_eq!((a.args.host.as_str(), a.args.api_key.as_str()), ("127.0.0.1", "k"));
    let cfg = load(
        "host_public",
        json!({"server": {"host": "0.0.0.0"}, "models": [{"model": "m"}]}),
    );
    assert_eq!(ss(&cfg.server_argv), ["--host", "0.0.0.0"]);
    let cfg = load(
        "host_loop",
        json!({"server": {"host": "127.0.0.1"}, "models": [{"model": "m"}]}),
    );
    assert_eq!(ss(&cfg.server_argv), ["--host", "127.0.0.1"]);
}

/// Python: tests/test_config.py::ApiKey::test_exposed_without_key
#[test]
fn test_exposed_without_key() {
    assert!(cli::exposed_without_key("0.0.0.0", ""));
    assert!(!cli::exposed_without_key("0.0.0.0", "k"));
    assert!(!cli::exposed_without_key("127.0.0.1", ""));
}

/// adapted: `server.py`'s duplicate-alias refusal, required by this task's
/// brief (no `test_config.py` case drives it).
#[test]
fn duplicate_aliases_are_refused() {
    let entry = |alias: &str| schema::ModelEntry {
        argv: strs(&["--model", "m", "--alias", alias]),
        ..schema::ModelEntry::default()
    };
    let twice = schema::ConfigFile {
        server_argv: Vec::new(),
        models: vec![entry("x"), entry("y"), entry("x")],
    };
    let err = schema::check_duplicate_aliases(&twice).expect_err("one alias for two models");
    assert!(
        err.contains("--config: 'x' names two models: give each its own alias"),
        "got: {err}"
    );
    let once = schema::ConfigFile {
        server_argv: Vec::new(),
        models: vec![entry("x"), entry("y")],
    };
    schema::check_duplicate_aliases(&once).expect("each alias names one model");
}

/// adapted: `config.py` `split_engine_extras`, as the CLI hands unknown flags on.
#[test]
fn engine_extras_pass_through_split() {
    assert_eq!(
        ss(&cli::split_engine_extras(&strs(&["--grammar=on"])).expect("a flag")),
        ["--grammar", "on"]
    );
    assert_eq!(
        ss(&cli::split_engine_extras(&strs(&["--kvv=1", "--no-x", "value"])).expect("flags")),
        ["--kvv", "1", "--no-x", "value"]
    );
    let err = cli::split_engine_extras(&strs(&["-x", "--y"])).expect_err("a leading non-flag");
    assert!(err.contains("unexpected '-x'"), "got: {err}");
}

/// Python: a refused value is named with `!r` in every `option_words` and
/// `vision_mode` message: `True`, `'x'`, `None`, `[1]`, `{'a': 1}` — never the
/// Rust debug form (`Bool(true)`, `String("x")`).
#[test]
fn refusals_name_the_value_as_python_does() {
    let entry = json!({"model": "m.basalt"});
    let said = |tag: &str, section: (&str, Value)| {
        let mut obj = serde_json::Map::new();
        obj.insert("version".to_string(), json!(2));
        obj.insert("models".to_string(), json!([entry]));
        obj.insert(section.0.to_string(), section.1);
        schema::load_config_file(&conf(tag, Value::Object(obj))).expect_err("the value must be refused")
    };
    let room = |value: Value| said("repr_room", ("engine", json!({"answer-room": value})));
    assert!(room(json!(true)).contains("not True"));
    assert!(room(json!("abc")).contains("not 'abc'"));
    assert!(room(Value::Null).contains("not None"));
    assert!(room(json!([1])).contains("not [1]"));
    assert!(room(json!({"a": 1})).contains("not {'a': 1}"));
    assert!(said("repr_vision", ("engine", json!({"vision": true}))).contains("(got True)"));
    assert!(said("repr_switch", ("engine", json!({"reasoning-effort": {"a": 1}}))).contains("not {'a': 1}"));
    assert!(said("repr_item", ("server", json!({"script": [["a"]]}))).contains("not ['a']"));
}

/// EU3: `engine-bin` is a model option: the entry's beats the `engine`
/// section's (as other model options do), the section's applies to a model
/// without its own, and a relative path resolves against the config file's
/// directory, as `model` does (CONFIG_PATHS).
#[test]
fn engine_bin_is_a_model_option() {
    let p = conf(
        "engine_bin",
        json!({"engine": {"engine-bin": "shared/bin"},
               "models": [{"model": "m.basalt", "engine-bin": "own/bin"},
                          {"model": "n.basalt"}]}),
    );
    let cfg = schema::load_config_file(&p).expect("the file must load");
    let here = fs::canonicalize(p.parent().expect("the file has a parent")).expect("canonicalize");
    let own_path = here.join("own/bin");
    let shared_path = here.join("shared/bin");
    let own = own_path.to_str().expect("utf-8");
    let shared = shared_path.to_str().expect("utf-8");
    assert_eq!(
        flag_value(&cfg.models[0].argv, "--engine-bin"),
        Some(own),
        "the entry's engine-bin beats the engine section's"
    );
    assert_eq!(
        flag_value(&cfg.models[1].argv, "--engine-bin"),
        Some(shared),
        "the engine section's engine-bin applies to a model without its own"
    );
}

/// EU3 fix 1: a bare `engine-bin` name (no '/') keeps the PATH lookup, as
/// the command line's `--engine-bin basalt` does; values with a '/' and
/// '~' values resolve as before. Only `engine-bin` is exempt: bare
/// `model`/`tokenizer` names still join to the config file's directory.
#[test]
fn engine_bin_bare_name_stays_on_path() {
    let p = conf(
        "engine_bin_bare",
        json!({"server": {"tokenizer": "tok.gguf"}, "engine": {"engine-bin": "basalt"},
               "models": [{"model": "m.basalt"},
                          {"model": "n.basalt", "engine-bin": "bin/basalt"},
                          {"model": "o.basalt", "engine-bin": "/opt/x/basalt"}]}),
    );
    let cfg = schema::load_config_file(&p).expect("the file must load");
    let here = fs::canonicalize(p.parent().expect("the file has a parent")).expect("canonicalize");
    let here_str = here.to_str().expect("utf-8").to_string();
    assert_eq!(
        flag_value(&cfg.models[0].argv, "--engine-bin"),
        Some("basalt"),
        "the engine section's bare name stays for the PATH lookup"
    );
    let rel = format!("{here_str}/bin/basalt");
    assert_eq!(
        flag_value(&cfg.models[1].argv, "--engine-bin"),
        Some(rel.as_str()),
        "a relative path with '/' joins to the config dir"
    );
    assert_eq!(
        flag_value(&cfg.models[2].argv, "--engine-bin"),
        Some("/opt/x/basalt"),
        "an absolute path is unchanged"
    );
    assert_eq!(
        cfg.models[0].path,
        here.join("m.basalt").to_str().expect("utf-8"),
        "a bare model name still joins to the config dir"
    );
    let tok = format!("{here_str}/tok.gguf");
    assert_eq!(
        flag_value(&cfg.server_argv, "--tokenizer"),
        Some(tok.as_str()),
        "a bare tokenizer name still joins to the config dir"
    );
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            let p = conf(
                "engine_bin_tilde",
                json!({"models": [{"model": "t.basalt", "engine-bin": "~/basalt"}]}),
            );
            let cfg = schema::load_config_file(&p).expect("the file must load");
            let want = format!("{home}/basalt");
            assert_eq!(
                flag_value(&cfg.models[0].argv, "--engine-bin"),
                Some(want.as_str()),
                "'~' values expand to the home directory"
            );
        }
    }
}

/// EU3: an empty `engine-bin` is refused with a message naming the key and
/// the model - the entry's own empty value, and the empty section value a
/// model inherits.
#[test]
fn an_empty_engine_bin_is_refused_naming_the_model() {
    let err = err_of(
        "engine_bin_empty",
        json!({"models": [{"model": "m.basalt", "engine-bin": ""}]}),
    );
    assert!(err.contains("engine-bin"), "the refusal names the key: {err}");
    assert!(err.contains("m.basalt"), "the refusal names the model: {err}");
    let err = err_of(
        "engine_bin_empty_shared",
        json!({"engine": {"engine-bin": ""}, "models": [{"model": "n.basalt"}]}),
    );
    assert!(err.contains("engine-bin"), "the refusal names the key: {err}");
    assert!(err.contains("engine"), "the refusal names the engine section: {err}");
}

/// EU3 fix 1: an entry `engine-bin` on a non-Basalt model is refused, but
/// an engine-section `engine-bin` for a file with only non-Basalt models
/// is not (it applies to the file's Basalt models, simply unused here).
#[test]
fn engine_bin_on_a_non_basalt_entry_is_refused() {
    let profile = json!({"name": "child", "argv": ["fake-child"], "env": [],
        "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
        "stop": "signals",
        "caps": {"tools": false, "grammar": false, "logprobs": false,
                 "vision": false, "prompt_cache": false, "multi_card": "one"}});
    let err_obj = json!({"profiles": [profile.clone()],
        "models": [{"model": "m.gguf", "backend": "openai_child", "profile": "child",
                    "engine-bin": "/opt/unused/basalt"}]});
    let p = conf("engine_bin_non_basalt", err_obj);
    match schema::load_config_file_with_profiles(&p, 0) {
        Err(e) => {
            assert!(e.contains("engine-bin"), "the refusal names the key: {e}");
            assert!(e.contains("m.gguf"), "the refusal names the model: {e}");
            assert!(
                e.contains("Basalt models only"),
                "the refusal says engine-bin applies to Basalt models only: {e}"
            );
        }
        Ok(_) => panic!("engine-bin on an openai_child entry must be refused"),
    }
    let ok_obj = json!({"engine": {"engine-bin": "/opt/shared/basalt"}, "profiles": [profile],
        "models": [{"model": "m.gguf", "backend": "openai_child", "profile": "child"}]});
    let p = conf("engine_bin_non_basalt_shared", ok_obj);
    schema::load_config_file_with_profiles(&p, 0)
        .expect("an engine-section engine-bin is not refused for non-Basalt models");
}

/// EU10: `wire-tap` is a model option (a directory path, resolved against
/// the config dir like `engine-bin`): accepted on a Basalt entry and under
/// `"engine"`, refused on a non-Basalt entry, under `"server"`, and blank.
#[test]
fn wire_tap_is_a_model_path_option() {
    let cfg = load(
        "wire_tap_entry",
        json!({"models": [{"model": "m.basalt", "wire-tap": "tapdir"}]}),
    );
    let words = &cfg.models[0].argv;
    assert_eq!(
        schema::flag_value(words, "--wire-tap"),
        Some(tmp("wire_tap_entry").parent().unwrap().join("tapdir").to_str().unwrap()),
        "wire-tap resolves against the config dir: {words:?}"
    );
    let cfg = load(
        "wire_tap_engine_section",
        json!({"engine": {"wire-tap": "shared-tap"}, "models": [{"model": "m.basalt"}]}),
    );
    assert_eq!(
        schema::flag_value(&cfg.models[0].argv, "--wire-tap"),
        Some(
            tmp("wire_tap_engine_section")
                .parent()
                .unwrap()
                .join("shared-tap")
                .to_str()
                .unwrap()
        ),
        "an engine-section wire-tap is shared: {:?}",
        cfg.models[0].argv
    );
    let profile = json!({"name": "child", "argv": ["fake-child"], "env": [],
        "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
        "stop": "signals",
        "caps": {"tools": false, "grammar": false, "logprobs": false,
                 "vision": false, "prompt_cache": false, "multi_card": "one"}});
    let p = conf(
        "wire_tap_non_basalt",
        json!({"profiles": [profile],
            "models": [{"model": "m.gguf", "backend": "openai_child", "profile": "child",
                        "wire-tap": "/opt/tap"}]}),
    );
    match schema::load_config_file_with_profiles(&p, 0) {
        Err(e) => {
            assert!(e.contains("wire-tap"), "the refusal names the key: {e}");
            assert!(
                e.contains("Basalt models only"),
                "the refusal says wire-tap applies to Basalt models only: {e}"
            );
        }
        Ok(_) => panic!("wire-tap on an openai_child entry must be refused"),
    }
    let err = err_of(
        "wire_tap_server",
        json!({"server": {"wire-tap": "/opt/tap"}, "models": [{"model": "m.basalt"}]}),
    );
    assert!(err.contains("wire-tap"), "the server refusal names the key: {err}");
    assert!(err.contains("server"), "the server refusal names the section: {err}");
    let err = err_of(
        "wire_tap_blank_entry",
        json!({"models": [{"model": "m.basalt", "wire-tap": "  "}]}),
    );
    assert!(err.contains("wire-tap"), "the blank refusal names the key: {err}");
    let err = err_of(
        "wire_tap_blank_engine",
        json!({"engine": {"wire-tap": ""}, "models": [{"model": "m.basalt"}]}),
    );
    assert!(
        err.contains("wire-tap"),
        "the blank engine refusal names the key: {err}"
    );
}

/// EU3 fix 1: every occurrence is refused, before path joining - a blank
/// engine-section value even when an entry overrides it, and a
/// whitespace-only entry value.
#[test]
fn a_blank_engine_bin_at_any_occurrence_is_refused() {
    let err = err_of(
        "engine_bin_blank_shared_overridden",
        json!({"engine": {"engine-bin": ""},
               "models": [{"model": "m.basalt", "engine-bin": "/bin/basalt"}]}),
    );
    assert!(err.contains("engine-bin"), "the refusal names the key: {err}");
    assert!(err.contains("engine"), "the refusal names the engine section: {err}");
    let err = err_of(
        "engine_bin_whitespace_entry",
        json!({"models": [{"model": "m.basalt", "engine-bin": "   "}]}),
    );
    assert!(err.contains("engine-bin"), "the refusal names the key: {err}");
    assert!(err.contains("m.basalt"), "the refusal names the model: {err}");
    let err = err_of(
        "engine_bin_whitespace_shared",
        json!({"engine": {"engine-bin": "  "}, "models": [{"model": "n.basalt"}]}),
    );
    assert!(err.contains("engine-bin"), "the refusal names the key: {err}");
    assert!(err.contains("engine"), "the refusal names the engine section: {err}");
}
