//! The server option `totals-file` (basalt v0.10.0 `data/flags.toml`, server scope): the config's
//! `server` block and the command line both reach `ServerArgs::totals_file`, the command line
//! winning; the value is taken verbatim (Python's flag has no `path = true`, so a relative path is
//! NOT resolved against the config's directory); absent, it is empty.
//!
//! No `unwrap()`/`expect()`: a `let`-else into a `panic!`.

use std::fs;
use std::path::PathBuf;

use flowtilla_config::{cli, schema};
use serde_json::{json, Value};

fn config_at(tag: &str, obj: &Value) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("totals_file_{tag}"));
    if let Err(e) = fs::create_dir_all(&dir) {
        panic!("the scratch dir {} creates: {e}", dir.display());
    }
    let path = dir.join("config.json");
    if let Err(e) = fs::write(&path, obj.to_string()) {
        panic!("the config {} writes: {e}", path.display());
    }
    path
}

/// The first model's merged `totals_file` for this config and these extra command-line words.
fn totals_file(tag: &str, server: &Value, extra: &[&str]) -> String {
    let path = config_at(
        tag,
        &json!({"version": 2, "server": server, "models": [{"model": "m.basalt"}]}),
    );
    let file = match schema::load_config_file(&path) {
        Ok(file) => file,
        Err(e) => panic!("{tag}: the config refused at load: {e}"),
    };
    let mut argv = vec!["--config".to_string(), path.to_string_lossy().into_owned()];
    argv.extend(extra.iter().map(|word| (*word).to_string()));
    let parsed = match cli::parse_server_cli(&argv) {
        Ok(parsed) => parsed,
        Err(e) => panic!("{tag}: the command line refused: {e}"),
    };
    let models = match cli::model_settings(&file, &parsed) {
        Ok(models) => models,
        Err(e) => panic!("{tag}: the merge refused: {e}"),
    };
    let Some(first) = models.first() else {
        panic!("{tag}: no model settings")
    };
    first.args.totals_file.clone()
}

#[test]
fn absent_it_is_empty() {
    assert_eq!(totals_file("absent", &json!({}), &[]), "");
}

#[test]
fn the_server_key_is_taken_verbatim() {
    assert_eq!(
        totals_file("key", &json!({"totals-file": "keep/lifetime.json"}), &[]),
        "keep/lifetime.json",
        "a relative path stays as written, not joined to the config's directory"
    );
}

#[test]
fn none_and_off_pass_through_as_words() {
    assert_eq!(totals_file("none", &json!({"totals-file": "none"}), &[]), "none");
    assert_eq!(totals_file("off", &json!({"totals-file": "OFF"}), &[]), "OFF");
}

#[test]
fn the_command_line_wins_over_the_server_key() {
    assert_eq!(
        totals_file(
            "cli",
            &json!({"totals-file": "keep/lifetime.json"}),
            &["--totals-file", "other/totals.json"],
        ),
        "other/totals.json"
    );
}

/// The first model's merged `totals_reset` for this config and these extra command-line words.
fn totals_reset(tag: &str, server: &Value, extra: &[&str]) -> bool {
    let path = config_at(
        tag,
        &json!({"version": 2, "server": server, "models": [{"model": "m.basalt"}]}),
    );
    let file = match schema::load_config_file(&path) {
        Ok(file) => file,
        Err(e) => panic!("{tag}: the config refused at load: {e}"),
    };
    let mut argv = vec!["--config".to_string(), path.to_string_lossy().into_owned()];
    argv.extend(extra.iter().map(|word| (*word).to_string()));
    let parsed = match cli::parse_server_cli(&argv) {
        Ok(parsed) => parsed,
        Err(e) => panic!("{tag}: the command line refused: {e}"),
    };
    let models = match cli::model_settings(&file, &parsed) {
        Ok(models) => models,
        Err(e) => panic!("{tag}: the merge refused: {e}"),
    };
    let Some(first) = models.first() else {
        panic!("{tag}: no model settings")
    };
    first.args.totals_reset
}

#[test]
fn the_reset_is_off_when_absent() {
    assert!(!totals_reset("reset_absent", &json!({}), &[]));
}

#[test]
fn the_reset_server_key_true_turns_it_on() {
    assert!(totals_reset("reset_key_true", &json!({"totals-reset": true}), &[]));
}

#[test]
fn the_reset_server_key_false_leaves_it_off() {
    assert!(!totals_reset("reset_key_false", &json!({"totals-reset": false}), &[]));
}

#[test]
fn the_reset_flag_on_the_command_line_turns_it_on() {
    assert!(totals_reset("reset_cli", &json!({}), &["--totals-reset"]));
}
