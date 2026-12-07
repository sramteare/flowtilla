//! The entry's "placements" through the file and the merge: the words each
//! placement carries, and one argument set per placement (`serve.config.
//! model_settings`).

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use flowtilla_config::{cli, schema};
use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;

fn file_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp")
}

fn conf(tag: &str, obj: &Value) -> PathBuf {
    let dir = file_dir();
    fs::create_dir_all(&dir).expect("the scratch dir");
    let p = dir.join(format!("pl_{tag}.json"));
    fs::write(&p, obj.to_string()).expect("write the file");
    p
}

fn strs(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// The word after the last `flag` (Python `serve.engine.flags.flag_value`).
fn word<'a>(words: &'a [String], flag: &str) -> Option<&'a str> {
    words
        .iter()
        .rposition(|w| w == flag)
        .and_then(|i| words.get(i + 1))
        .map(String::as_str)
}

/// Python's `obj()`: one entry with two placements over a co-resident server.
fn obj() -> Value {
    json!({"version": 2, "server": {"co-resident": true},
           "models": [{"model": "m.basalt", "alias": "DeepSeek", "max-context": 8192, "idle-sleep": 300,
                       "placements": [{"gpu": "0,1", "gpu-mode": "split"}, {"gpu": "1"}]}]})
}

fn settings(tag: &str, cli_words: &[&str]) -> Vec<cli::ModelSettings> {
    let p = conf(tag, &obj());
    let file = schema::load_config_file(&p).expect("the file must load");
    let mut full = strs(&["--config"]);
    full.push(p.to_string_lossy().into_owned());
    full.extend(strs(cli_words));
    cli::model_settings(&file, &cli::parse_server_cli(&full).expect("the command line")).expect("the merge")
}

fn placement_words(settings: &cli::ModelSettings) -> Vec<Vec<String>> {
    settings.placements.iter().map(|p| p.words.clone()).collect()
}

/// Python: tests/test_config.py::Placements::test_the_shape
/// adapted: `a.placements` carries the typed placements; their words are the
/// list the Python compares.
#[test]
fn test_the_shape() {
    let want = vec![strs(&["--gpu", "0,1", "--gpu-mode", "split"]), strs(&["--gpu", "1"])];
    let p = conf("shape", &obj());
    let file = schema::load_config_file(&p).expect("the file must load");
    assert_eq!(
        file.models[0]
            .placements
            .iter()
            .map(|pl| pl.words.clone())
            .collect::<Vec<_>>(),
        want
    );
    let a = settings("shape", &[]).remove(0);
    assert_eq!(placement_words(&a), want);
    assert_eq!(a.alias(), Some("DeepSeek"));
    assert_eq!(word(&a.argv, "--idle-sleep"), Some("300"));
    assert!(a.args.co_resident);
    assert_eq!(word(&a.file_words, "--max-context"), Some("8192"));
    assert_eq!(a.placement_group, None, "the entry's own set is not a placement's");
    assert!(!a.from_shape);
}

/// Python: tests/test_config.py::Placements::test_the_expansion_is_one_checked_cfg_per_placement
/// adapted: `server.placement_variants` is the router's; here the merge builds
/// the variant sets, and the engine's card check belongs to the router.
#[test]
fn test_one_argument_set_per_placement() {
    let a = settings("variants", &[]).remove(0);
    assert_eq!(a.variants.len(), 2);
    assert_eq!(
        a.variants.iter().map(|v| word(&v.argv, "--gpu")).collect::<Vec<_>>(),
        [Some("0,1"), Some("1")]
    );
    assert_eq!(word(&a.variants[0].argv, "--gpu-mode"), Some("split"));
    assert_eq!(word(&a.variants[1].argv, "--gpu-mode"), None);
    assert_eq!(
        a.variants.iter().map(|v| v.alias()).collect::<Vec<_>>(),
        [Some("DeepSeek"), Some("DeepSeek")],
        "every placement keeps the entry's other options"
    );
    assert_eq!(
        a.variants.iter().map(|v| v.placement_group).collect::<Vec<_>>(),
        vec![Some(0), Some(1)]
    );
    assert!(a.variants.iter().all(|v| v.variants.is_empty()), "a variant is a leaf");
    assert_eq!(
        placement_words(&a.variants[0]),
        placement_words(&a),
        "a variant carries the list too"
    );
}

/// Python: tests/test_config.py::Placements::test_a_placement_keeps_the_entry's_other_options
/// adapted: `server.placement_variants` is the router's; the variant's merged
/// words stand for its typed `vision`.
#[test]
fn test_a_placement_keeps_the_entries_other_options() {
    let mut obj = obj();
    obj["engine"] = json!({"vision": "dynamic"});
    obj["models"][0]["placements"][1]["vision"] = json!("2");
    let p = conf("keep", &obj);
    let file = schema::load_config_file(&p).expect("the file must load");
    assert_eq!(word(&file.models[0].argv, "--vision"), Some("dynamic"));
    let mut full = strs(&["--config"]);
    full.push(p.to_string_lossy().into_owned());
    let parsed = cli::parse_server_cli(&full).expect("the command line");
    let a = cli::model_settings(&file, &parsed).expect("the merge").remove(0);
    assert_eq!(word(&a.variants[0].argv, "--vision"), Some("dynamic"));
    assert_eq!(
        word(&a.variants[1].argv, "--vision"),
        Some("2"),
        "the placement's own value"
    );
}

/// Python: tests/test_config.py::Placements::test_the_command_line_wins_over_a_placements_vision
#[test]
fn test_the_command_line_wins_over_a_placements_vision() {
    let mut obj = obj();
    obj["engine"] = json!({"vision": "dynamic"});
    obj["models"][0]["placements"][1]["vision"] = json!("2");
    let p = conf("cli_wins", &obj);
    let file = schema::load_config_file(&p).expect("the file must load");
    let mut full = strs(&["--config", "--vision", "cpu"]);
    full.insert(1, p.to_string_lossy().into_owned());
    let parsed = cli::parse_server_cli(&full).expect("the command line");
    let a = cli::model_settings(&file, &parsed).expect("the merge").remove(0);
    assert_eq!(
        a.variants.iter().map(|v| word(&v.argv, "--vision")).collect::<Vec<_>>(),
        [Some("cpu"), Some("cpu")]
    );
}

/// Python: tests/test_config.py::Shapes::test_the_shape (the entry side): a
/// shape's placements mark the set as one the config did not name.
/// adapted: the card count is the loader's parameter here, not NVML's.
#[test]
fn a_shape_marks_its_variant_sets() {
    let mut obj = obj();
    obj["models"][0]["placements"] = json!([{"gpu": "all", "gpu-mode": "split"}, {"gpu": "1"}]);
    let p = conf("shape_mark", &obj);
    let file = schema::load_config_file_with_cards(&p, 2).expect("the file must load");
    assert_eq!(file.models[0].placements.len(), 2, "all over 2 cards is one placement");
    let mut full = strs(&["--config"]);
    full.push(p.to_string_lossy().into_owned());
    let parsed = cli::parse_server_cli(&full).expect("the command line");
    let a = cli::model_settings(&file, &parsed).expect("the merge").remove(0);
    assert_eq!(a.variants.len(), 2);
    assert!(a.variants[0].from_shape && !a.variants[1].from_shape);
    assert_eq!(word(&a.variants[0].argv, "--gpu"), Some("0,1"));
}

/// Python: tests/test_config.py::Placements::test_the_cards_are_not_given_at_the_top_level_too
/// (the file's side; the command line's side is in tests/precedence.rs).
#[test]
fn cards_beside_placements_are_refused() {
    for key in ["gpu", "gpu-mode", "gpu-share"] {
        let mut obj = obj();
        obj["models"][0][key] = json!("1");
        let p = conf(&format!("clash_{key}"), &obj);
        let msg = schema::load_config_file(&p).expect_err("the cards clash with placements");
        assert!(
            msg.contains(&format!(
                "{key} is not used with it, at the top level or under \"engine\""
            )),
            "{key}: got {msg}"
        );
    }
}

/// Python: tests/test_config.py::Placements::test_the_engine_section_does_not_give_the_cards_either
#[test]
fn cards_under_engine_clash_too() {
    let mut obj = obj();
    obj["engine"] = json!({"gpu": "all", "gpu-mode": "pool"});
    obj["models"][0]["placements"] = json!([{"vision": "dynamic"}, {"vision": 2}]);
    let p = conf("clash_engine", &obj);
    let msg = schema::load_config_file(&p).expect_err("the engine section's cards clash too");
    assert!(
        msg.contains("is not used with it, at the top level or under \"engine\""),
        "got {msg}"
    );
}
