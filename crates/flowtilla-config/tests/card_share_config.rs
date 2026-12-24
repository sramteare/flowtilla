//! Card-share config keys: `kv-pool` Basalt 0.8+ values, the
//! `card-share` server switch and the `vram-budget-mib` model option.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use serde_json::{json, Value};

use flowtilla_config::cli;
use flowtilla_config::sampling::VramBudget;
use flowtilla_config::schema;

const KV_POOL_USAGE: &str =
    r#"kv-pool: "on", "full" or a token count (300000, "300k", "1M"); false/off is gone since Basalt 0.8"#;

fn write_json(tag: &str, obj: &Value) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("card_share_{tag}.json"));
    match fs::write(&path, obj.to_string()) {
        Ok(()) => path,
        Err(e) => panic!("cannot write {}: {e}", path.display()),
    }
}

fn load_file(tag: &str, obj: &Value) -> schema::ConfigFile {
    let path = write_json(tag, obj);
    match schema::load_config_file(&path) {
        Ok(file) => file,
        Err(e) => panic!("expected {obj} to load, refused: {e}"),
    }
}

fn parse_cli(words: &[&str]) -> cli::Cli {
    let argv: Vec<String> = words.iter().map(|word| (*word).to_owned()).collect();
    match cli::parse_server_cli(&argv) {
        Ok(parsed) => parsed,
        Err(e) => panic!("expected {argv:?} to parse, refused: {e}"),
    }
}

fn merged(file: &schema::ConfigFile, parsed: &cli::Cli) -> cli::ModelSettings {
    let mut models = match cli::model_settings(file, parsed) {
        Ok(models) => models,
        Err(e) => panic!("expected a merged model, refused: {e}"),
    };
    assert_eq!(models.len(), 1, "the fixture names one model");
    let Some(model) = models.pop() else {
        panic!("the one model is missing");
    };
    model
}

fn line_settings(items: &[&str]) -> cli::ModelSettings {
    merged(&schema::ConfigFile::default(), &parse_cli(items))
}

fn file_settings(tag: &str, obj: &Value, items: &[&str]) -> cli::ModelSettings {
    let path = write_json(tag, obj);
    let file = match schema::load_config_file(&path) {
        Ok(file) => file,
        Err(e) => panic!("expected {obj} to load, refused: {e}"),
    };
    let mut argv = vec!["--config".to_string(), path.display().to_string()];
    argv.extend(items.iter().map(|word| (*word).to_owned()));
    let parsed = match cli::parse_server_cli(&argv) {
        Ok(parsed) => parsed,
        Err(e) => panic!("expected {argv:?} to parse, refused: {e}"),
    };
    merged(&file, &parsed)
}

fn refusal(tag: &str, items: &[&str], cfg: Option<&Value>) -> String {
    let (file, argv) = match cfg {
        None => (
            schema::ConfigFile::default(),
            items.iter().map(|word| (*word).to_owned()).collect(),
        ),
        Some(obj) => {
            let path = write_json(tag, obj);
            let file = match schema::load_config_file(&path) {
                Ok(file) => file,
                Err(e) => return e,
            };
            let mut argv = vec!["--config".to_string(), path.display().to_string()];
            argv.extend(items.iter().map(|word| (*word).to_owned()));
            (file, argv)
        }
    };
    match cli::parse_server_cli(&argv).and_then(|typed| cli::model_settings(&file, &typed)) {
        Ok(models) => panic!("expected {items:?} {cfg:?} to be refused, parsed: {models:?}"),
        Err(e) => e,
    }
}

fn entry_kv_pool(tag: &str, value: &Value) -> cli::ModelSettings {
    file_settings(tag, &json!({"models": [{"model": "a.basalt", "kv-pool": value}]}), &[])
}

fn engine_words(settings: &cli::ModelSettings) -> Vec<String> {
    settings
        .file_words
        .iter()
        .chain(settings.cli_words.iter())
        .cloned()
        .collect()
}

#[test]
fn kv_pool_file_true_renders_on() {
    let a = entry_kv_pool("true", &json!(true));
    assert!(a.kv_pool());
    assert_eq!(schema::flag_value(&a.file_words, "--kv-pool"), Some("on"));
    assert_eq!(schema::flag_value(&a.argv, "--kv-pool"), Some("on"));
}

#[test]
fn kv_pool_file_full_renders_full() {
    let a = entry_kv_pool("full", &json!("full"));
    assert!(a.kv_pool());
    assert_eq!(schema::flag_value(&a.file_words, "--kv-pool"), Some("full"));
}

#[test]
fn kv_pool_file_integer_renders_count() {
    let a = entry_kv_pool("integer", &json!(1_000_000));
    assert!(a.kv_pool());
    assert_eq!(schema::flag_value(&a.file_words, "--kv-pool"), Some("1000000"));
}

#[test]
fn kv_pool_file_300k_passed_as_given() {
    let a = entry_kv_pool("300k", &json!("300k"));
    assert!(a.kv_pool());
    assert_eq!(schema::flag_value(&a.file_words, "--kv-pool"), Some("300k"));
}

#[test]
fn kv_pool_file_1m_passed_as_given() {
    let a = entry_kv_pool("1m", &json!("1M"));
    assert!(a.kv_pool());
    assert_eq!(schema::flag_value(&a.file_words, "--kv-pool"), Some("1M"));
}

#[test]
fn kv_pool_engine_true_renders_on() {
    let a = file_settings(
        "engine_true",
        &json!({"models": [{"model": "a.basalt"}], "engine": {"kv-pool": true}}),
        &[],
    );
    assert_eq!(schema::flag_value(&a.file_words, "--kv-pool"), Some("on"));
}

#[test]
fn kv_pool_file_false_refused() {
    let msg = refusal(
        "false",
        &[],
        Some(&json!({"models": [{"model": "a.basalt", "kv-pool": false}]})),
    );
    assert!(msg.contains(KV_POOL_USAGE), "got: {msg}");
    assert!(msg.contains("kv-pool"), "got: {msg}");
}

#[test]
fn kv_pool_file_off_refused() {
    let msg = refusal(
        "off",
        &[],
        Some(&json!({"models": [{"model": "a.basalt", "kv-pool": "off"}]})),
    );
    assert!(msg.contains(KV_POOL_USAGE), "got: {msg}");
}

#[test]
fn kv_pool_file_zero_refused() {
    let msg = refusal(
        "kv_zero",
        &[],
        Some(&json!({"models": [{"model": "a.basalt", "kv-pool": 0}]})),
    );
    assert!(msg.contains(KV_POOL_USAGE), "got: {msg}");
}

#[test]
fn kv_pool_file_negative_refused() {
    let msg = refusal(
        "kv_negative",
        &[],
        Some(&json!({"models": [{"model": "a.basalt", "kv-pool": -5}]})),
    );
    assert!(msg.contains(KV_POOL_USAGE), "got: {msg}");
}

#[test]
fn kv_pool_file_float_refused() {
    let msg = refusal(
        "kv_float",
        &[],
        Some(&json!({"models": [{"model": "a.basalt", "kv-pool": 1.5}]})),
    );
    assert!(msg.contains(KV_POOL_USAGE), "got: {msg}");
}

#[test]
fn kv_pool_file_abc_refused() {
    let msg = refusal(
        "abc",
        &[],
        Some(&json!({"models": [{"model": "a.basalt", "kv-pool": "abc"}]})),
    );
    assert!(msg.contains(KV_POOL_USAGE), "got: {msg}");
}

#[test]
fn kv_pool_cli_full_accepted() {
    let a = line_settings(&["--kv-pool", "full"]);
    assert!(a.kv_pool());
    assert_eq!(schema::flag_value(&a.cli_words, "--kv-pool"), Some("full"));
}

#[test]
fn kv_pool_cli_count_accepted() {
    let a = line_settings(&["--kv-pool", "300k"]);
    assert!(a.kv_pool());
    assert_eq!(schema::flag_value(&a.cli_words, "--kv-pool"), Some("300k"));
}

#[test]
fn kv_pool_cli_off_refused() {
    let msg = refusal("cli_off", &["--kv-pool", "off"], None);
    assert!(msg.contains(KV_POOL_USAGE), "got: {msg}");
}

#[test]
fn kv_pool_cli_abc_refused() {
    let msg = refusal("cli_abc", &["--kv-pool", "abc"], None);
    assert!(msg.contains(KV_POOL_USAGE), "got: {msg}");
}

#[test]
fn kv_pool_cli_zero_refused() {
    let msg = refusal("cli_zero", &["--kv-pool", "0"], None);
    assert!(msg.contains(KV_POOL_USAGE), "got: {msg}");
}

#[test]
fn kv_pool_cli_bare_refused() {
    let msg = refusal("cli_bare", &["--kv-pool"], None);
    assert!(msg.contains(KV_POOL_USAGE), "got: {msg}");
}

#[test]
fn no_kv_pool_refused() {
    let msg = refusal("no_kv_pool", &["--no-kv-pool"], None);
    assert!(msg.contains(KV_POOL_USAGE), "got: {msg}");
}

#[test]
fn card_share_server_true() {
    let a = file_settings(
        "server_true",
        &json!({"models": [{"model": "a.basalt"}], "server": {"card-share": true}}),
        &[],
    );
    assert!(a.args.card_share);
}

#[test]
fn card_share_absent_false() {
    let a = line_settings(&[]);
    assert!(!a.args.card_share);
}

#[test]
fn card_share_cli_accepted() {
    let a = line_settings(&["--card-share"]);
    assert!(a.args.card_share);
}

#[test]
fn card_share_in_entry_refused() {
    let msg = refusal(
        "card_entry",
        &[],
        Some(&json!({"models": [{"model": "a.basalt", "card-share": true}]})),
    );
    assert!(
        msg.contains("card-share") && msg.contains("a server option"),
        "got: {msg}"
    );
}

#[test]
fn vram_budget_entry_48000() {
    let a = file_settings(
        "entry",
        &json!({"models": [{"model": "a.basalt", "vram-budget-mib": 48000}]}),
        &[],
    );
    assert_eq!(a.vram_budget_mib(), Some(48_000));
    assert_eq!(schema::flag_value(&a.argv, "--vram-budget-mib"), Some("48000"));
}

#[test]
fn vram_budget_engine_inherited() {
    let a = file_settings(
        "engine",
        &json!({"models": [{"model": "a.basalt"}], "engine": {"vram-budget-mib": 44000}}),
        &[],
    );
    assert_eq!(a.vram_budget_mib(), Some(44_000));
}

#[test]
fn vram_budget_entry_beats_engine() {
    let a = file_settings(
        "beats",
        &json!({
            "models": [{"model": "a.basalt", "vram-budget-mib": 48000}],
            "engine": {"vram-budget-mib": 44000}
        }),
        &[],
    );
    assert_eq!(a.vram_budget_mib(), Some(48_000));
}

#[test]
fn vram_budget_absent_none() {
    let a = line_settings(&[]);
    assert_eq!(a.vram_budget_mib(), None);
}

#[test]
fn vram_budget_cli_accepted() {
    let a = line_settings(&["--vram-budget-mib", "48000"]);
    assert_eq!(a.vram_budget_mib(), Some(48_000));
}

#[test]
fn vram_budget_zero_refused() {
    let msg = refusal(
        "zero",
        &[],
        Some(&json!({"models": [{"model": "a.basalt", "vram-budget-mib": 0}]})),
    );
    assert!(msg.contains("vram-budget-mib"), "got: {msg}");
}

#[test]
fn vram_budget_negative_refused() {
    let msg = refusal(
        "negative",
        &[],
        Some(&json!({"models": [{"model": "a.basalt", "vram-budget-mib": -1}]})),
    );
    assert!(msg.contains("vram-budget-mib"), "got: {msg}");
}

#[test]
fn vram_budget_string_refused() {
    let msg = refusal(
        "string",
        &[],
        Some(&json!({"models": [{"model": "a.basalt", "vram-budget-mib": "x"}]})),
    );
    assert!(msg.contains("vram-budget-mib"), "got: {msg}");
}

#[test]
fn vram_budget_float_refused() {
    let msg = refusal(
        "float",
        &[],
        Some(&json!({"models": [{"model": "a.basalt", "vram-budget-mib": 1.5}]})),
    );
    assert!(msg.contains("vram-budget-mib"), "got: {msg}");
}

#[test]
fn vram_budget_cli_bad_refused() {
    let msg = refusal("cli_bad", &["--vram-budget-mib", "0"], None);
    assert!(msg.contains("vram-budget-mib"), "got: {msg}");
}

#[test]
fn vram_budget_never_in_engine_words() {
    let a = file_settings(
        "never_engine",
        &json!({"models": [{"model": "a.basalt", "vram-budget-mib": 48000}]}),
        &[],
    );
    assert_eq!(a.vram_budget_mib(), Some(48_000));
    assert!(
        !engine_words(&a).iter().any(|word| word == "--vram-budget-mib"),
        "engine words: {:?}",
        engine_words(&a)
    );
    let file = load_file(
        "never_engine_file",
        &json!({"models": [{"model": "a.basalt", "vram-budget-mib": 48000}]}),
    );
    let Some(entry) = file.models.first() else {
        panic!("the fixture names one model");
    };
    assert!(
        !entry.own_words.iter().any(|word| word == "--vram-budget-mib"),
        "own words: {:?}",
        entry.own_words
    );
    assert!(
        !entry.shared_words.iter().any(|word| word == "--vram-budget-mib"),
        "shared words: {:?}",
        entry.shared_words
    );
    assert_eq!(schema::flag_value(&entry.argv, "--vram-budget-mib"), Some("48000"));
}

#[test]
fn vram_budget_per_card_entry() {
    let a = file_settings(
        "per_card_entry",
        &json!({"models": [{"model": "a.basalt", "vram-budget-mib": {"0": 94000, "1": 40000}}]}),
        &[],
    );
    assert_eq!(
        schema::flag_value(&a.argv, "--vram-budget-mib"),
        Some("0:94000,1:40000")
    );
    assert_eq!(
        a.vram_budget(),
        Some(VramBudget::PerCard(BTreeMap::from([(0, 94_000), (1, 40_000)])))
    );
    assert_eq!(a.vram_budget().map(|b| b.on(1)), Some(Some(40_000)));
    assert_eq!(a.vram_budget().map(|b| b.on(2)), Some(None));
    assert_eq!(a.vram_budget_mib(), None);
}

#[test]
fn vram_budget_per_card_sorted_by_number() {
    let a = file_settings(
        "per_card_sorted",
        &json!({"models": [{"model": "a.basalt", "vram-budget-mib": {"10": 5, "2": 7}}]}),
        &[],
    );
    assert_eq!(schema::flag_value(&a.argv, "--vram-budget-mib"), Some("2:7,10:5"));
}

#[test]
fn vram_budget_per_card_cli() {
    let a = line_settings(&["--vram-budget-mib", "1:40000"]);
    assert_eq!(
        a.vram_budget(),
        Some(VramBudget::PerCard(BTreeMap::from([(1, 40_000)])))
    );
}

#[test]
fn vram_budget_all_reads_as_all() {
    let a = file_settings(
        "all_reads_as_all",
        &json!({"models": [{"model": "a.basalt", "vram-budget-mib": 48000}]}),
        &[],
    );
    assert_eq!(a.vram_budget(), Some(VramBudget::All(48_000)));
}

#[test]
fn vram_budget_per_card_bad_file_refused() {
    for (tag, value) in [
        ("bad_card_key", json!({"x": 1})),
        ("zero_card_mib", json!({"0": 0})),
        ("empty_card_object", json!({})),
        ("float_card_mib", json!({"0": 1.5})),
        ("leading_zero_card", json!({"01": 5})),
    ] {
        let msg = refusal(
            tag,
            &[],
            Some(&json!({"models": [{"model": "a.basalt", "vram-budget-mib": value}]})),
        );
        assert!(
            msg.contains("vram-budget-mib") && msg.contains("object of card numbers"),
            "got: {msg}"
        );
    }
}

#[test]
fn vram_budget_per_card_bad_cli_refused() {
    for (tag, value) in [
        ("zero", "0:0"),
        ("duplicate", "0:5,0:6"),
        ("missing_mib", "0:"),
        ("missing_card", ":5"),
        ("bad_card", "a:5"),
        ("leading_zero", "01:5"),
        ("plus_card", "+1:5"),
        ("plus_mib", "0:+5"),
        ("space_mib", "0: 5"),
        ("trailing_comma", "0:5,"),
    ] {
        let msg = refusal(tag, &["--vram-budget-mib", value], None);
        assert!(msg.contains("CARD:MIB pairs"), "got: {msg}");
    }
}
