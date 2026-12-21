//! Swap-policy config keys: the `swap-policy` and `swap-fairness` server
//! options (P6.5 step A: config switch only, nothing reads them yet).

use std::fs;
use std::path::PathBuf;

use serde_json::{json, Value};

use flowtilla_config::cli;
use flowtilla_config::schema;

fn write_json(tag: &str, obj: &Value) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("swap_policy_{tag}.json"));
    match fs::write(&path, obj.to_string()) {
        Ok(()) => path,
        Err(e) => panic!("cannot write {}: {e}", path.display()),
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

#[test]
fn swap_policy_cli_fewest_tokens() {
    let a = line_settings(&["--swap-policy", "fewest-tokens"]);
    assert_eq!(a.args.swap_policy.as_deref(), Some("fewest-tokens"));
}

#[test]
fn swap_policy_cli_ported() {
    let a = line_settings(&["--swap-policy", "ported"]);
    assert_eq!(a.args.swap_policy.as_deref(), Some("ported"));
}

#[test]
fn swap_policy_file_fewest_tokens() {
    let a = file_settings(
        "file_fewest",
        &json!({"models": [{"model": "a.basalt"}], "server": {"swap-policy": "fewest-tokens"}}),
        &[],
    );
    assert_eq!(a.args.swap_policy.as_deref(), Some("fewest-tokens"));
}

#[test]
fn swap_policy_file_ported() {
    let a = file_settings(
        "file_ported",
        &json!({"models": [{"model": "a.basalt"}], "server": {"swap-policy": "ported"}}),
        &[],
    );
    assert_eq!(a.args.swap_policy.as_deref(), Some("ported"));
}

#[test]
fn swap_policy_absent_none() {
    let a = line_settings(&[]);
    assert_eq!(a.args.swap_policy, None);
}

#[test]
fn swap_fairness_cli_accepted() {
    let a = line_settings(&["--swap-fairness", "5"]);
    assert_eq!(a.args.swap_fairness.as_deref(), Some("5"));
}

#[test]
fn swap_fairness_file_accepted() {
    let a = file_settings(
        "fairness_file",
        &json!({"models": [{"model": "a.basalt"}], "server": {"swap-fairness": 5}}),
        &[],
    );
    assert_eq!(a.args.swap_fairness.as_deref(), Some("5"));
}

#[test]
fn swap_fairness_absent_none() {
    let a = line_settings(&[]);
    assert_eq!(a.args.swap_fairness, None);
}

#[test]
fn swap_policy_cli_wins_over_file() {
    let a = file_settings(
        "policy_cli_wins",
        &json!({"models": [{"model": "a.basalt"}], "server": {"swap-policy": "fewest-tokens"}}),
        &["--swap-policy", "ported"],
    );
    assert_eq!(a.args.swap_policy.as_deref(), Some("ported"));
}

#[test]
fn swap_fairness_cli_wins_over_file() {
    let a = file_settings(
        "fairness_cli_wins",
        &json!({"models": [{"model": "a.basalt"}], "server": {"swap-fairness": 9}}),
        &["--swap-fairness", "5"],
    );
    assert_eq!(a.args.swap_fairness.as_deref(), Some("5"));
}

#[test]
fn swap_policy_in_entry_refused() {
    let msg = refusal(
        "entry_policy",
        &[],
        Some(&json!({"models": [{"model": "a.basalt", "swap-policy": "fewest-tokens"}]})),
    );
    assert!(
        msg.contains("swap-policy") && msg.contains("a server option"),
        "got: {msg}"
    );
}

#[test]
fn swap_fairness_in_entry_refused() {
    let msg = refusal(
        "entry_fairness",
        &[],
        Some(&json!({"models": [{"model": "a.basalt", "swap-fairness": 5}]})),
    );
    assert!(
        msg.contains("swap-fairness") && msg.contains("a server option"),
        "got: {msg}"
    );
}

#[test]
fn unknown_swap_name_in_server_refused() {
    let msg = refusal(
        "unknown_name",
        &[],
        Some(&json!({"models": [{"model": "a.basalt"}], "server": {"swap-policyy": "fewest-tokens"}})),
    );
    assert!(
        msg.contains("swap-policyy") && msg.contains("not a server option"),
        "got: {msg}"
    );
}
