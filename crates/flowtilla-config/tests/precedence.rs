//! Port of `serve/tests/test_config.py` class `Precedence`
//! (Basalt's `serve/`, tree basalt-card-choice): the command line wins
//! over the config file, for every model.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use serde_json::{json, Value};

use flowtilla_config::cli;
use flowtilla_config::schema;

fn tmp(tag: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("prec_{tag}.json"))
}

fn conf(tag: &str, obj: &Value) -> PathBuf {
    let p = tmp(tag);
    fs::write(&p, obj.to_string()).expect("cannot write the test config");
    p
}

fn strs(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn ss(words: &[String]) -> Vec<&str> {
    words.iter().map(String::as_str).collect()
}

fn parse_cli(words: &[String]) -> cli::Cli {
    match cli::parse_server_cli(words) {
        Ok(p) => p,
        Err(e) => panic!("expected {words:?} to parse, refused: {e}"),
    }
}

/// The Python test's `v2`: the settings as one model entry and the blocks
/// they belong in (`ENTRY_OPTIONS` are the entry's own keys).
fn v2(cfg: &Value) -> Value {
    let mut entry = serde_json::Map::new();
    entry.insert("model".to_string(), json!("m.basalt"));
    let mut server = serde_json::Map::new();
    if let Some(obj) = cfg.get("server").and_then(Value::as_object) {
        for (key, value) in obj {
            let dashed = key.replace('_', "-");
            let name = dashed.strip_prefix("--").unwrap_or(dashed.as_str()).to_lowercase();
            if name == "model" || name == "alias" || schema::MODEL_OPTIONS.contains(&name.as_str()) {
                entry.insert(key.clone(), value.clone());
            } else {
                server.insert(key.clone(), value.clone());
            }
        }
    }
    let shared = cfg.get("engine").cloned().unwrap_or_else(|| json!({}));
    json!({"version": 2, "models": [Value::Object(entry)], "server": Value::Object(server), "engine": shared})
}

/// The Python test's `parse`: the merged settings of the file's one model,
/// or the command line's one model when there is no file.
fn parse(tag: &str, cli_words: &[&str], cfg: Option<Value>) -> cli::ModelSettings {
    let words = strs(cli_words);
    let (file, parsed) = match cfg {
        None => (schema::ConfigFile::default(), parse_cli(&words)),
        Some(obj) => {
            let p = conf(tag, &v2(&obj));
            let mut full = vec!["--config".to_string(), p.to_string_lossy().into_owned()];
            full.extend(words);
            let file = match schema::load_config_file(&p) {
                Ok(cfg) => cfg,
                Err(e) => panic!("expected {obj} to load, refused: {e}"),
            };
            (file, parse_cli(&full))
        }
    };
    let mut settings = match cli::model_settings(&file, &parsed) {
        Ok(v) => v,
        Err(e) => panic!("expected a merged model, refused: {e}"),
    };
    assert_eq!(settings.len(), 1, "one model");
    settings.pop().expect("the one model")
}

fn known(items: &[&str]) -> BTreeSet<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// Python: tests/test_config.py::Precedence::test_server_options
#[test]
fn test_server_options() {
    let a = parse("srv_file", &[], Some(json!({"server": {"port": 9000, "alias": "cfg"}})));
    assert_eq!((a.port(), a.alias()), (9000, Some("cfg")));
    let a = parse(
        "srv_cli",
        &["--port", "9100"],
        Some(json!({"server": {"port": 9000, "alias": "cfg"}})),
    );
    assert_eq!((a.port(), a.alias()), (9100, Some("cfg")));
    let a = parse("srv_none", &[], None);
    assert_eq!(a.port(), 8080);
}

/// Python: tests/test_config.py::Precedence::test_repeatable_options_replace
#[test]
fn test_repeatable_options_replace() {
    let file = json!({"server": {"cors-origin": ["http://a"]}});
    let a = parse("rep_file", &[], Some(file.clone()));
    assert_eq!(a.cors_origin(), ["http://a"]);
    let a = parse("rep_cli", &["--cors-origin", "http://b"], Some(file));
    assert_eq!(a.cors_origin(), ["http://b"]);
}

/// Python: tests/test_config.py::Precedence::test_switch_true_and_false
#[test]
fn test_switch_true_and_false() {
    assert!(parse("sw_on", &[], Some(json!({"server": {"lazy": true}}))).lazy());
    assert!(!parse("sw_off", &[], Some(json!({"server": {"lazy": false}}))).lazy());
    assert!(parse("sw_cli", &["--lazy"], Some(json!({"server": {"lazy": false}}))).lazy());
}

/// Python: tests/test_config.py::Precedence::test_engine_flags
#[test]
fn test_engine_flags() {
    let a = parse(
        "eng_flags",
        &["--spec", "5", "--kv", "fp16", "--resident-experts"],
        Some(json!({"engine": {"spec": 7, "max-context": 32768, "kv": "int8"}})),
    );
    assert_eq!(
        ss(&a.file_words),
        ["--spec", "7", "--max-context", "32768", "--kv", "int8"]
    );
    assert_eq!(ss(&a.cli_words), ["--spec", "5", "--kv", "fp16", "--resident-experts"]);
}

/// Python: tests/test_config.py::Precedence::test_route_tail_skip_config_words
#[test]
fn test_route_tail_skip_config_words() {
    // the optional-value flag: a number is its value, true is the bare flag, false leaves it off
    let cases: [(&str, Value, &[&str]); 3] = [
        ("rts_num", json!(7), &["--route-tail-skip", "7"]),
        ("rts_true", json!(true), &["--route-tail-skip"]),
        ("rts_false", json!(false), &[]),
    ];
    for (tag, value, words) in cases {
        let a = parse(tag, &[], Some(json!({"engine": {"route-tail-skip": value}})));
        assert_eq!(ss(&a.file_words), words);
    }
    let a = parse("rts_cli", &["--route-tail-skip", "--resident-experts"], None);
    assert_eq!(ss(&a.cli_words), ["--route-tail-skip", "--resident-experts"]);
}

/// Python: tests/test_config.py::Precedence::test_route_prior_config_words
#[test]
fn test_route_prior_config_words() {
    let a = parse("route_prior", &[], Some(json!({"engine": {"route-prior": 1.5}})));
    assert_eq!(ss(&a.file_words), ["--route-prior", "1.5"]);
}

/// Python: tests/test_config.py::Precedence::test_the_command_line_wins_over_the_file
#[test]
fn test_the_command_line_wins_over_the_file() {
    // the engine reads its words in order and a later flag wins
    let a = parse("cli_wins", &["--kv", "fp16"], Some(json!({"engine": {"kv": "int8"}})));
    let words: Vec<String> = a.file_words.iter().chain(a.cli_words.iter()).cloned().collect();
    assert_eq!(ss(&words), ["--kv", "int8", "--kv", "fp16"]);
    assert_eq!(schema::flag_value(&words, "--kv"), Some("fp16"));
}

/// Python: tests/test_config.py::Precedence::test_switches
#[test]
fn test_switches() {
    let a = parse(
        "switches",
        &["--resident-experts"],
        Some(json!({"engine": {"on": true, "off": false}})),
    );
    assert_eq!(ss(&a.file_words), ["--on"]);
    assert_eq!(ss(&a.cli_words), ["--resident-experts"]);
}

/// Python: tests/test_config.py::Precedence::test_cli_passes_a_two_value_flag_as_typed
#[test]
fn test_cli_passes_a_two_value_flag_as_typed() {
    let a = parse(
        "cvlr_cli",
        &["--control-vector-layer-range", "4", "44", "--resident-experts"],
        None,
    );
    assert_eq!(
        ss(&a.cli_words),
        ["--control-vector-layer-range", "4", "44", "--resident-experts"]
    );
    let a = parse(
        "cvlr_both",
        &["--control-vector-layer-range", "1", "2"],
        Some(json!({"engine": {"control-vector-layer-range": [4, 44]}})),
    );
    let words: Vec<String> = a.file_words.iter().chain(a.cli_words.iter()).cloned().collect();
    assert_eq!(
        ss(&words),
        [
            "--control-vector-layer-range",
            "4",
            "44",
            "--control-vector-layer-range",
            "1",
            "2"
        ]
    );
}

/// Python: tests/test_config.py::Precedence::test_negative_value_words
#[test]
fn test_negative_value_words() {
    let a = parse("neg_words", &["--vram-reserve-mib", "-1", "--x=-2"], None);
    assert_eq!(ss(&a.cli_words), ["--vram-reserve-mib", "-1", "--x", "-2"]);
    schema::check_engine_flags(&a.cli_words, Some(&known(&["--vram-reserve-mib", "--x"])), "cli")
        .expect("the engine flags of the command line");
}

/// Python: tests/test_config.py::Precedence::test_gpu_is_a_server_setting
#[test]
fn test_gpu_is_a_server_setting() {
    let gpu_only = known(&["--gpu"]);
    let err = schema::check_engine_flags(&strs(&["--peer-device", "1"]), Some(&gpu_only), "cli")
        .expect_err("--peer-device is not an engine flag");
    assert!(err.contains("--peer-device is not an engine flag"), "got: {err}");
    let err = schema::check_engine_flags(&strs(&["--gpu", "0,1"]), Some(&gpu_only), "--config c.json")
        .expect_err("--gpu is a server setting");
    assert!(err.contains("gpu is a server setting"), "got: {err}");
    for flag in ["--gpu-mode", "--gpu-share"] {
        let err = schema::check_engine_flags(&strs(&[flag, "peer"]), Some(&known(&[flag])), "--config c.json")
            .expect_err("{flag} is a server setting");
        assert!(
            err.contains(&format!("{} is a server setting", &flag[2..])),
            "got: {err}"
        );
    }
}

/// Python: tests/test_config.py::Precedence::test_extras
#[test]
fn test_extras() {
    let ok = |items: &[&str]| cli::split_engine_extras(&strs(items)).expect("a flag list");
    assert_eq!(
        ss(&ok(&["--kv", "int8", "--resident-experts", "--seed=3", "--x", "-1"])),
        ["--kv", "int8", "--resident-experts", "--seed", "3", "--x", "-1"]
    );
    let empty = ok(&[]);
    assert_eq!(ss(&empty), [] as [&str; 0]);
    for bad in [&["stray"][..], &["-1", "--x"], &["--"]] {
        assert!(cli::split_engine_extras(&strs(bad)).is_err(), "{bad:?} must be refused");
    }
}

/// Python: tests/test_config.py::Precedence::test_former_server_options_are_engine_flags
/// adapted: `server_options(build_parser())` is the schema's own table, read
/// through `is_server_option`.
#[test]
fn test_former_server_options_are_engine_flags() {
    for name in ["spec", "mtp-max-t", "max-context", "peer-exclusive"] {
        assert!(!schema::is_server_option(name), "{name} is not a server option");
    }
    let a = parse(
        "former",
        &["--spec", "5", "--peer-exclusive", "--max-context=8192"],
        None,
    );
    assert_eq!(
        ss(&a.cli_words),
        ["--spec", "5", "--peer-exclusive", "--max-context", "8192"]
    );
}

/// Python: tests/test_config.py::Precedence::test_server_read_flags_are_found_last_wins
#[test]
fn test_server_read_flags_are_found_last_wins() {
    assert_eq!(
        schema::flag_value(&strs(&["--spec", "3", "--kv", "x", "--spec", "5"]), "--spec"),
        Some("5")
    );
    assert_eq!(schema::flag_value(&strs(&["--spec"]), "--spec"), None);
    assert_eq!(schema::flag_value(&[], "--spec"), None);
}

/// Python: tests/test_config.py::Precedence::test_startup_items
/// adapted: the grammar's origin string is unused by the items, so it is the
/// on/off `Option<bool>` here.
#[test]
fn test_startup_items() {
    let file_words = strs(&[
        "--max-context",
        "32768",
        "--resident-experts",
        "--kv",
        "int8",
        "--control-vector-layer-range",
        "4",
        "44",
        "--pool-workers",
        "8",
        "--vram-reserve-mib",
        "500",
        "--conversation-cache-disk-mib",
        "32768",
    ]);
    let cli_words = strs(&["--spec", "7", "--pool-workers", "12"]);
    assert_eq!(
        ss(&schema::start_items(&file_words, &cli_words, None, false)),
        [
            "ctx=32768",
            "resident-experts",
            "kv=int8",
            "control-vector-layer-range=4,44",
            "reserve=500MiB",
            "disk-cache=32768MiB",
            "spec=7",
            "pool=12"
        ]
    );
    assert_eq!(ss(&schema::start_items(&[], &[], Some(false), false)), ["grammar=off"]);
    assert_eq!(ss(&schema::start_items(&[], &[], None, false)), [] as [&str; 0]);
    let cache_dir = strs(&["--conversation-cache-dir", "/x"]);
    assert_eq!(ss(&schema::start_items(&cache_dir, &[], None, false)), [] as [&str; 0]);
    assert_eq!(
        ss(&schema::start_items(&cache_dir, &[], None, true)),
        ["conversation-cache-dir=/x"]
    );
}

/// Python: tests/test_config.py::Precedence::test_model_line_pads_the_name
#[test]
fn test_model_line_pads_the_name() {
    assert_eq!(
        schema::model_line("Qwen", 12, &strs(&["kv=int8", "ctx=8192"])),
        "[server] Qwen         kv=int8 ctx=8192"
    );
    assert_eq!(schema::model_line("Qwen", 4, &[]), "[server] Qwen");
}

/// The same merge as `parse`, the refusal returned instead of a panic.
fn refused(tag: &str, cli_words: &[&str], cfg: &Value) -> String {
    let p = conf(tag, &v2(cfg));
    let mut full = strs(&["--config"]);
    full.push(p.to_string_lossy().into_owned());
    full.extend(strs(cli_words));
    let file = match schema::load_config_file(&p) {
        Err(e) => return e,
        Ok(f) => f,
    };
    match cli::parse_server_cli(&full).and_then(|parsed| cli::model_settings(&file, &parsed)) {
        Ok(v) => panic!("expected {cli_words:?} over {cfg} to be refused, parsed: {v:?}"),
        Err(e) => e,
    }
}

/// Python: tests/test_config.py::Precedence::test_server_options, the `=` form
/// of the same words: `argparse` reads `--port=9000` as `--port 9000`, so it
/// wins over the file's word just the same.
#[test]
fn test_the_equals_form_finds_the_value_option() {
    let a = parse("eq_port", &["--port=9000"], Some(json!({"server": {"port": 7000}})));
    assert_eq!(a.port(), 9000);
    let a = parse("eq_seed", &["--seed=7"], None);
    assert_eq!(a.seed(), Some(7));
}

/// Python: tests/test_config.py::Precedence::test_repeatable_options_replace,
/// the `=` form: the command line's `--cors-origin=VALUE` replaces the file's.
#[test]
fn test_the_equals_form_replaces_a_repeatable_option() {
    let a = parse(
        "eq_cors",
        &["--cors-origin=http://cli"],
        Some(json!({"server": {"cors-origin": ["http://file"]}})),
    );
    assert_eq!(a.cors_origin(), ["http://cli"]);
}

/// Python: `argparse` refuses an explicit argument on a switch (`argparse.
/// BooleanOptionalAction` / `store_true`). `--kv-pool` is no longer a
/// switch: `--kv-pool=false` is a value, refused by the Basalt 0.8+
/// `kv-pool` check instead.
#[test]
fn test_a_switch_refuses_an_explicit_argument() {
    let msg = refused("eq_kvpool", &["--kv-pool=false"], &json!({"engine": {"kv-pool": true}}));
    assert!(msg.contains("false/off is gone since Basalt 0.8"), "got: {msg}");
    for (flag, word) in [("lazy", "--lazy=1"), ("mock-engine", "--mock-engine=1")] {
        let msg = refused("eq_switch", &[word], &json!({"server": {"port": 9000}}));
        assert!(
            msg.contains(&format!("argument --{flag}: ignored explicit argument '1'")),
            "{word}: got: {msg}"
        );
    }
}

/// Python: `argparse` takes a negative number as an option's value
/// (`config.py`'s `--seed`, `SAMPLING_KEYS["top_k"] >= -1`): both parse.
#[test]
fn test_a_negative_number_is_the_value() {
    let a = parse("neg_seed", &["--seed", "-1"], None);
    assert_eq!(a.seed(), Some(-1));
    let a = parse("neg_topk", &["--top-k", "-1"], None);
    assert_eq!(
        a.sampling_launch()
            .into_iter()
            .find(|(k, _)| *k == "top_k")
            .map(|(_, v)| v.as_whole()),
        Some(Some(-1)),
        "top_k -1: off, every token"
    );
    assert!(a.cli_words.is_empty(), "a sampling word never reaches the engine");
}

/// Python: `serve.config.parse_settings` parses `file_argv + cli` with one
/// parser (`config.py` ~414): the file's server options reach the typed args,
/// the command line's words over them win.
#[test]
fn test_the_file_s_server_words_are_parsed_too() {
    let a = parse(
        "file_mib",
        &[],
        Some(json!({"server": {"outside-mib": 0, "host": "0.0.0.0"}})),
    );
    assert_eq!(a.args.outside_mib, 0);
    assert_eq!(a.args.host, "0.0.0.0");
    let a = parse(
        "cli_mib",
        &["--outside-mib", "1"],
        Some(json!({"server": {"outside-mib": 0}})),
    );
    assert_eq!(a.args.outside_mib, 1);
    assert_eq!(a.port(), 8080, "an option neither side gave keeps its default");
}

/// Python: a server option the file gives badly makes `argparse` exit
/// (`argument --port: invalid int value: 'abc'`), not fall back to the default.
#[test]
fn test_a_bad_file_value_is_refused_like_the_cli_s() {
    let msg = refused("file_port", &[], &json!({"server": {"port": "abc"}}));
    assert!(msg.contains("argument --port: invalid int value: 'abc'"), "got: {msg}");
    let msg = refused("cli_port", &["--port", "abc"], &json!({"server": {"lazy": true}}));
    assert!(msg.contains("argument --port: invalid int value: 'abc'"), "got: {msg}");
}

/// The last `--kv-pool` value wins; `--no-kv-pool` is gone since Basalt 0.8.
#[test]
fn test_the_last_kv_pool_value_wins() {
    let a = parse("sw_off_last", &["--kv-pool", "on", "--kv-pool", "full"], None);
    assert!(a.kv_pool());
    assert_eq!(schema::flag_value(&a.cli_words, "--kv-pool"), Some("full"));
    let a = parse("sw_on_last", &["--kv-pool", "full", "--kv-pool", "on"], None);
    assert!(a.kv_pool());
    assert_eq!(schema::flag_value(&a.cli_words, "--kv-pool"), Some("on"));
    let msg = refused("sw_no_kv_pool", &["--no-kv-pool"], &json!({}));
    assert!(msg.contains("false/off is gone since Basalt 0.8"), "got: {msg}");
}

/// Python: `serve.config.parse_settings` gives the engine's `--max-running`
/// to the side that set it (`a_cli.max_running` says which).
#[test]
fn test_max_running_goes_to_the_side_that_gave_it() {
    let a = parse("mr_file", &[], Some(json!({"server": {"max-running": 4}})));
    assert_eq!(schema::flag_value(&a.file_words, "--max-running"), Some("4"));
    assert_eq!(schema::flag_value(&a.cli_words, "--max-running"), None);
    let a = parse(
        "mr_cli",
        &["--max-running", "2"],
        Some(json!({"server": {"max-running": 4}})),
    );
    assert_eq!(schema::flag_value(&a.cli_words, "--max-running"), Some("2"));
    assert_eq!(
        schema::flag_value(&a.file_words, "--max-running"),
        None,
        "the command line's value won"
    );
}

/// Python: `argparse` takes `-1` as `--model`'s value, so `--config` still
/// sees a `--model` given and refuses the pair.
#[test]
fn a_model_path_that_starts_with_a_dash_is_still_a_model() {
    // argparse takes `-1` and the bare `-` as values, never as option names
    let msg = refused("neg_dash", &["--model", "-"], &json!({"server": {}}));
    assert!(
        msg.contains("--model is not supported when using a config file"),
        "got: {msg}"
    );
    let msg = refused("neg_model", &["--model", "-1"], &json!({"server": {}}));
    assert!(
        msg.contains("--model is not supported when using a config file"),
        "got: {msg}"
    );
}

/// Python: `serve/config.py:425-427` - a repeatable command-line option
/// replaces the file's whole list (`setattr(a, act.dest, getattr(a_cli,
/// act.dest))`), so the replaced group goes as a group: not one of the file's
/// value words is left in the merged words the launch reads.
#[test]
fn test_a_replaced_group_leaves_no_word_behind() {
    let a = parse(
        "rep_group",
        &["--allowed-host", "cli.example"],
        Some(json!({"server": {"allowed-host": ["file1.example", "file2.example"]}})),
    );
    assert_eq!(a.values("--allowed-host"), ["cli.example"]);
    for gone in ["file1.example", "file2.example"] {
        assert!(
            !a.argv.iter().any(|w| w == gone),
            "the replaced group left {gone} behind in {:?}",
            a.argv
        );
    }
    // The same for a group of one word, given in the `=` form.
    let a = parse(
        "rep_group_one",
        &["--cors-origin=http://cli"],
        Some(json!({"server": {"cors-origin": ["http://file"]}})),
    );
    assert_eq!(a.cors_origin(), ["http://cli"]);
    assert!(
        !a.argv.iter().any(|w| w == "http://file"),
        "the file's origin is gone: {:?}",
        a.argv
    );
}

/// Python: tests/test_config.py::ApiKey::test_a_network_host_from_the_config_starts_without_a_key
/// (`parse([], {"server": {"host": "0.0.0.0"}})[0].host`): the merged settings
/// answer with the address the server binds - `serve/config.py:768` `--host`,
/// default `127.0.0.1` - the file's own and the command line's over it.
/// (`tests/config_file.rs` ports the Python's words half; this is its
/// `(later step)` note: the merge.)
#[test]
fn test_the_merged_settings_answer_with_the_host() {
    assert_eq!(parse("host_none", &[], None).host(), "127.0.0.1");
    assert_eq!(
        parse("host_file", &[], Some(json!({"server": {"host": "0.0.0.0"}}))).host(),
        "0.0.0.0"
    );
    assert_eq!(
        parse(
            "host_cli",
            &["--host", "localhost"],
            Some(json!({"server": {"host": "0.0.0.0"}}))
        )
        .host(),
        "localhost",
        "the command line wins over the file"
    );
}

/// Python: `serve/config.py:425-427` - the replaced group is stepped over word
/// by word and the step stops at the end of the file's words: a repeatable
/// option given as the file's LAST words is dropped without reading past them,
/// and the command line's value is the only one the launch reads.
#[test]
fn test_a_replaced_group_at_the_end_of_the_words_stops_there() {
    // The same `server_argv` a file's `"server"` section gives (see
    // `tests/parity_sweep3.rs::test_the_config_file_sets_it`), here with the
    // repeatable option as the last words and an entry that adds none.
    let file = schema::ConfigFile {
        server_argv: strs(&["--allowed-host", "file1.example", "file2.example"]),
        models: vec![schema::ModelEntry {
            path: "m.basalt".to_string(),
            ..schema::ModelEntry::default()
        }],
    };
    let parsed = parse_cli(&strs(&["--allowed-host", "cli.example"]));
    let mut settings = match cli::model_settings(&file, &parsed) {
        Ok(v) => v,
        Err(e) => panic!("expected the merge to stand, refused: {e}"),
    };
    assert_eq!(settings.len(), 1, "one model");
    let a = settings.pop().expect("the one model");
    assert_eq!(a.values("--allowed-host"), ["cli.example"]);
    for gone in ["file1.example", "file2.example"] {
        assert!(
            !a.argv.iter().any(|w| w == gone),
            "the replaced group left {gone} behind in {:?}",
            a.argv
        );
    }
}

/// CC1 sleep slice B: the typed `--idle-sleep`/`--idle-unload` (Python
/// `a.idle_sleep`/`a.idle_unload`, `serve/config.py:816, 829`'s `type=float`,
/// read at `serve/server.py:506-507`): the command line's value types onto
/// `ServerArgs` AND onto the per-model reader, which reads the merged words -
/// the entry's key over the `"server"` section, the command line over both.
#[test]
fn idle_options_type_and_precedence() {
    let a = parse("idle_cli", &["--idle-sleep", "300.5", "--idle-unload", "60"], None);
    assert_eq!(a.args.idle_sleep, Some(300.5));
    assert_eq!(a.args.idle_unload, Some(60.0));
    assert_eq!(a.idle_sleep(), Some(300.5));
    assert_eq!(a.idle_unload(), Some(60.0));

    // The entry's own key (a `MODEL_OPTION`, `serve/config.py:27`: `v2` puts
    // it on the entry, as the Python's `v2` does).
    let a = parse("idle_entry", &[], Some(json!({"server": {"idle-sleep": 45}})));
    assert_eq!(a.idle_sleep(), Some(45.0));
    assert_eq!(a.idle_unload(), None, "unset reads as None");
    assert_eq!(a.args.idle_sleep, None, "an entry's key is not a server option's parse");

    // The command line wins over the file for the same flag.
    let a = parse(
        "idle_cli_wins",
        &["--idle-sleep", "900"],
        Some(json!({"server": {"idle-sleep": 45}})),
    );
    assert_eq!(a.idle_sleep(), Some(900.0));

    // The `"engine"` section carries it to every entry (a `MODEL_OPTION`;
    // the `"server"` section refuses it - `serve/config.py:306-307` - and so
    // does the loader). Python: test_config.py's `test_the_exact_shape`.
    let p = conf(
        "idle_engine_section",
        &json!({"version": 2,
                "models": [{"model": "m.basalt"}],
                "engine": {"idle-sleep": 120}}),
    );
    let full = vec!["--config".to_string(), p.to_string_lossy().into_owned()];
    let parsed = parse_cli(&full);
    let file = schema::load_config_file(&p).expect("the config loads");
    let mut settings = cli::model_settings(&file, &parsed).expect("the merge stands");
    let a = settings.pop().expect("the one model");
    assert_eq!(a.idle_sleep(), Some(120.0));
}

/// A value that is not Python's `float` refuses - the command line at the
/// parse, the config file's words at the merge - with `argparse`'s own text
/// (`serve/config.py:816, 829`).
#[test]
fn idle_bad_values_refuse() {
    let words = strs(&["--idle-sleep", "abc"]);
    match cli::parse_server_cli(&words) {
        Err(e) => assert_eq!(e, "argument --idle-sleep: invalid float value: 'abc'"),
        Ok(_) => panic!("--idle-sleep abc must refuse"),
    }
    let p = conf(
        "idle_bad_entry",
        &json!({"version": 2, "models": [{"model": "m.basalt", "idle-unload": "many"}]}),
    );
    let full = vec!["--config".to_string(), p.to_string_lossy().into_owned()];
    let parsed = parse_cli(&full);
    let file = schema::load_config_file(&p).expect("the config loads");
    match cli::model_settings(&file, &parsed) {
        Err(e) => assert_eq!(e, "argument --idle-unload: invalid float value: 'many'"),
        Ok(_) => panic!("a non-float \"idle-unload\" must refuse the merge"),
    }
}

/// 0 is the Python's falsy off (`svc.idle_sleep_s = a.idle_sleep or 0`,
/// `serve/server.py:507`): the reader carries the 0.0 through, the start-up
/// wiring (`flowtilla-server`'s `idle_bound`) turns it into no bound.
#[test]
fn idle_zero_reads_through() {
    let a = parse("idle_zero", &["--idle-sleep", "0"], None);
    assert_eq!(a.idle_sleep(), Some(0.0));
    let a = parse("idle_zero_file", &[], Some(json!({"server": {"idle-sleep": 0}})));
    assert_eq!(a.idle_sleep(), Some(0.0));
}

/// `--replace-grace` (Phase 6 step 7): a SERVER option, typed onto `ServerArgs`
/// off the merged server words - the command line's value over the file's
/// `"server"` section, unset reading as `None`.
#[test]
fn replace_grace_option_precedence() {
    // the command line types it onto ServerArgs
    let a = parse("replace_grace_cli", &["--replace-grace", "90"], None);
    assert_eq!(a.args.replace_grace, Some(90.0));

    // the file's "server" section carries it (a server option, not a model one)
    let a = parse(
        "replace_grace_file",
        &[],
        Some(json!({"server": {"replace-grace": 30}})),
    );
    assert_eq!(a.args.replace_grace, Some(30.0));

    // the command line wins over the file
    let a = parse(
        "replace_grace_cli_wins",
        &["--replace-grace", "5"],
        Some(json!({"server": {"replace-grace": 30}})),
    );
    assert_eq!(a.args.replace_grace, Some(5.0));

    // unset reads as None
    let a = parse("replace_grace_none", &[], None);
    assert_eq!(a.args.replace_grace, None);
}

/// `--replace-grace` is a server option only: a model entry that names it is
/// refused like every server option (schema.rs's entry parse, the
/// `server_option` branch), with the same text.
#[test]
fn replace_grace_entry_refused() {
    let p = conf(
        "replace_grace_entry",
        &json!({"version": 2, "models": [{"model": "m.basalt", "replace-grace": 30}]}),
    );
    match schema::load_config_file(&p) {
        Err(e) => assert!(e.contains("a server option, set it under \"server\""), "got: {e}"),
        Ok(_) => panic!("a model entry's \"replace-grace\" must refuse"),
    }
}

/// EU3: the one exception to "the command line wins": `--engine-bin` - the
/// model's config value (its entry's, then the `engine` section's) beats the
/// command line's, which falls back for the models that set none.
#[test]
fn engine_bin_the_file_beats_the_command_line() {
    // the entry's engine-bin (routed there by `v2`, a MODEL_OPTION)
    let a = parse(
        "eb_entry",
        &["--engine-bin", "/cli/bin"],
        Some(json!({"server": {"engine-bin": "/entry/bin"}})),
    );
    assert_eq!(
        a.get("--engine-bin"),
        Some("/entry/bin"),
        "the entry's beats the command line's"
    );
    // the `engine` section's
    let a = parse(
        "eb_shared",
        &["--engine-bin", "/cli/bin"],
        Some(json!({"engine": {"engine-bin": "/shared/bin"}})),
    );
    assert_eq!(
        a.get("--engine-bin"),
        Some("/shared/bin"),
        "the section's beats the command line's"
    );
}

/// EU3 fix 1: when the file's `engine-bin` drops the command line's, the
/// merge records the fact (kept file value, ignored CLI value) for the
/// server's start-up log; with no file value there is no fact.
#[test]
fn engine_bin_dropped_cli_value_is_recorded() {
    let a = parse(
        "eb_drop",
        &["--engine-bin", "/cli/bin"],
        Some(json!({"engine": {"engine-bin": "/shared/bin"}})),
    );
    assert_eq!(
        a.engine_bin_cli_ignored,
        Some(("/shared/bin".to_string(), "/cli/bin".to_string())),
        "the dropped CLI value is recorded against the kept file value"
    );
    let a = parse(
        "eb_no_drop",
        &["--engine-bin", "/cli/bin"],
        Some(json!({"engine": {"kv": "int8"}})),
    );
    assert_eq!(a.engine_bin_cli_ignored, None, "the CLI value is kept, not dropped");
    // A direct `Cli` caller may pass the `=` form (its fields are public,
    // although `parse_server_cli` normalises it away): the merge splits it.
    let p = conf(
        "eb_eq_form",
        &json!({"engine": {"engine-bin": "/shared/bin"}, "models": [{"model": "m.basalt"}]}),
    );
    let file = schema::load_config_file(&p).expect("the file must load");
    let mut parsed = parse_cli(&strs(&[
        "--config",
        p.to_str().expect("utf-8"),
        "--engine-bin",
        "/cli/bin",
    ]));
    parsed.words = strs(&["--config", p.to_str().expect("utf-8"), "--engine-bin=/cli/bin"]);
    let settings = cli::model_settings(&file, &parsed).expect("the merge stands");
    assert_eq!(settings[0].get("--engine-bin"), Some("/shared/bin"));
    assert_eq!(
        settings[0].engine_bin_cli_ignored,
        Some(("/shared/bin".to_string(), "/cli/bin".to_string())),
        "the `=` form is split and dropped the same way"
    );
}

/// EU3: a model whose file sets no `engine-bin` takes the command line's.
#[test]
fn engine_bin_the_command_line_is_the_fallback() {
    let a = parse(
        "eb_fallback",
        &["--engine-bin", "/cli/bin"],
        Some(json!({"engine": {"kv": "int8"}})),
    );
    assert_eq!(
        a.get("--engine-bin"),
        Some("/cli/bin"),
        "the command line's is the fallback"
    );
    let a = parse("eb_fallback_none", &[], Some(json!({"engine": {"kv": "int8"}})));
    assert_eq!(a.get("--engine-bin"), None, "nothing anywhere: no engine binary");
}

/// EU3: every other option keeps "the command line wins" - `reasoning-effort`
/// of the command line beats the file's, as before.
#[test]
fn other_options_the_command_line_still_wins() {
    let a = parse(
        "eb_reason",
        &["--reasoning-effort", "high"],
        Some(json!({"server": {"reasoning-effort": "low"}})),
    );
    assert_eq!(
        a.get("--reasoning-effort"),
        Some("high"),
        "reasoning-effort still takes the command line's"
    );
}

/// EU3: two models in one file, each with a different `engine-bin`, each
/// gets its own - the per-item values DIFFER, so a merge that collapsed them
/// to one value fails; the model that sets none takes the command line's.
#[test]
fn engine_bin_is_per_model() {
    let p = conf(
        "engine_bin_two",
        &json!({"models": [{"model": "a.basalt", "engine-bin": "/bin/a"},
                           {"model": "b.basalt", "engine-bin": "/bin/b"},
                           {"model": "c.basalt"}]}),
    );
    let file = schema::load_config_file(&p).expect("the file must load");
    let words = strs(&["--config", p.to_str().expect("utf-8"), "--engine-bin", "/cli/bin"]);
    let parsed = parse_cli(&words);
    let settings = cli::model_settings(&file, &parsed).expect("the merge stands");
    assert_eq!(settings.len(), 3, "three models");
    assert_eq!(settings[0].get("--engine-bin"), Some("/bin/a"), "the first model's own");
    assert_eq!(
        settings[1].get("--engine-bin"),
        Some("/bin/b"),
        "the second model's own - one value for all fails here"
    );
    assert_eq!(
        settings[2].get("--engine-bin"),
        Some("/cli/bin"),
        "the model that sets none takes the command line's"
    );
}
