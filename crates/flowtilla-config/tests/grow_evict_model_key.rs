use std::fs;
use std::path::PathBuf;

use serde_json::{json, Value};

use flowtilla_config::cli;
use flowtilla_config::schema;

fn write_json(tag: &str, obj: &Value) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("grow_evict_{tag}.json"));
    match fs::write(&path, obj.to_string()) {
        Ok(()) => path,
        Err(e) => panic!("cannot write the test config: {e}"),
    }
}

fn merged(file: &schema::ConfigFile, parsed: &cli::Cli) -> cli::ModelSettings {
    let models = match cli::model_settings(file, parsed) {
        Ok(models) => models,
        Err(e) => panic!("expected the settings merge, refused: {e}"),
    };
    match models.into_iter().next() {
        Some(model) => model,
        None => panic!("expected one model"),
    }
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

#[test]
fn grow_evict_false_disables_the_model() {
    let settings = file_settings(
        "false",
        &json!({"models": [{"model": "a.basalt", "grow-evict": false}]}),
        &[],
    );
    assert!(!settings.grow_evict());
}

#[test]
fn grow_evict_absent_is_true() {
    let settings = file_settings("absent", &json!({"models": [{"model": "a.basalt"}]}), &[]);
    assert!(settings.grow_evict());
}

#[test]
fn grow_evict_true_is_true() {
    let settings = file_settings(
        "true",
        &json!({"models": [{"model": "a.basalt", "grow-evict": true}]}),
        &[],
    );
    assert!(settings.grow_evict());
}

#[test]
fn grow_evict_non_boolean_is_refused() {
    let path = write_json(
        "non-boolean",
        &json!({"models": [{"model": "a.basalt", "grow-evict": 3}]}),
    );
    let Err(err) = schema::load_config_file(&path) else {
        panic!("a numeric grow-evict value must be refused");
    };
    assert!(err.contains("true or false"), "got: {err}");
}
