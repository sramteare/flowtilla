//! EU2 step A: the `allow-unverified-engine` model option in the config schema.
//! The key is a [`flowtilla_config::schema::MODEL_OPTIONS`] key - a boolean the
//! model entry and the "engine" section may carry - emitted as the one word
//! `--allow-unverified-engine` into the model's settings, which the server reads
//! with `ModelSettings::has` for the engine's version gate. A value that is not a
//! boolean is refused the way every other boolean option is: "true or false".

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::type_complexity
)]

use std::fs;
use std::path::PathBuf;

use serde_json::{json, Value};

use flowtilla_config::cli;
use flowtilla_config::schema;

/// A scratch dir of this file under `logs/tmp/` (no `/tmp`; `logs/` is git-ignored):
/// one per call - the process id AND a per-process counter name it, because
/// nextest runs every test of a binary in its OWN process, where a bare counter
/// would restart at 0 and two tests would share one dir.
fn scratch() -> PathBuf {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../logs/tmp/allow_unverified_engine/{}-{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

fn parse_cli(words: &[&str]) -> cli::Cli {
    let owned: Vec<String> = words.iter().map(|s| (*s).to_string()).collect();
    match cli::parse_server_cli(&owned) {
        Ok(parsed) => parsed,
        Err(e) => panic!("expected {words:?} to parse, refused: {e}"),
    }
}

/// The merged settings of a file's one model, the command line empty.
fn from_file(obj: &Value) -> cli::ModelSettings {
    let dir = scratch();
    let path = dir.join("config.json");
    fs::write(&path, obj.to_string()).expect("cannot write the test config");
    let file = match schema::load_config_file(&path) {
        Ok(file) => file,
        Err(e) => panic!("expected {obj} to load, refused: {e}"),
    };
    let mut settings = match cli::model_settings(&file, &parse_cli(&[])) {
        Ok(settings) => settings,
        Err(e) => panic!("expected a merged model, refused: {e}"),
    };
    assert_eq!(settings.len(), 1, "one model");
    settings.pop().expect("the one model")
}

/// The refusal of a config that does not load.
fn refuse(obj: &Value) -> String {
    let dir = scratch();
    let path = dir.join("config.json");
    fs::write(&path, obj.to_string()).expect("cannot write the test config");
    match schema::load_config_file(&path) {
        Ok(file) => panic!("expected {obj} to be refused, loaded: {file:?}"),
        Err(e) => e,
    }
}

/// The word is the one the gate's override names: `--allow-unverified-engine`,
/// and only when the model set it true.
#[test]
fn test_allow_unverified_engine_reaches_the_model_settings() {
    let unset = from_file(&json!({"models": [{"model": "m.basalt"}]}));
    assert!(
        !unset.has("--allow-unverified-engine"),
        "the option is off unless set: {:?}",
        unset.argv
    );

    let by_entry = from_file(&json!({"models": [{"model": "m.basalt", "allow-unverified-engine": true}]}));
    assert!(
        by_entry.has("--allow-unverified-engine"),
        "the model entry's word reaches the settings: {:?}",
        by_entry.argv
    );

    let by_engine = from_file(&json!({
        "models": [{"model": "m.basalt"}],
        "engine": {"allow-unverified-engine": true},
    }));
    assert!(
        by_engine.has("--allow-unverified-engine"),
        "the engine section's word reaches the settings: {:?}",
        by_engine.argv
    );
}

/// A value that is not a boolean is refused the way the other boolean options
/// are: "true or false", in the model entry and under "engine" alike.
#[test]
fn test_allow_unverified_engine_refuses_non_boolean_values() {
    for value in [json!("yes"), json!(1), json!(null), json!([true])] {
        let by_entry = refuse(&json!({"models": [{"model": "m.basalt", "allow-unverified-engine": value.clone()}]}));
        assert!(by_entry.contains("true or false"), "entry {value}: got: {by_entry}");
        let by_engine = refuse(&json!({
            "models": [{"model": "m.basalt"}],
            "engine": {"allow-unverified-engine": value},
        }));
        assert!(by_engine.contains("true or false"), "engine {value}: got: {by_engine}");
    }
}
