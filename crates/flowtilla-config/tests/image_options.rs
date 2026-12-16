//! The image-source and video-budget options' typed readers (MV1b slice 1):
//! the port of `serve/tests/test_image_sources.py` class `Options`' readings
//! (basalt @ 0db0a4faa 1788-1829: `test_flags`, `test_config_keys`,
//! `test_remote_only_flag_and_key`) - every option reads the same from the
//! command line and from the config file's `"server"` section, and unset means
//! the empty list, `false` and `None`.
//!
//! The Python's `test_bad_flags` (a refused `--image-url-host` entry exits at
//! PARSE time, its argparse type `serve/config.py:665-671`) has no counterpart
//! here: this build checks the entries at start-up instead, in the server's
//! `image_sources_of` (`flowtilla-server`'s `media` module), where the Python's
//! own `image_sources_of` checks them too (`serve/server.py:632-635`). The
//! readers carry the values as given; the refusals are tested there.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use std::fs;
use std::path::PathBuf;

use serde_json::{json, Value};

use flowtilla_config::cli;
use flowtilla_config::schema;

fn tmp(tag: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("image_options_{tag}.json"))
}

/// The merged settings of the command line alone, one model named on it
/// (`model_settings`' no-file path: the words as given, nothing resolved).
fn cli_only(words: &[&str]) -> cli::ModelSettings {
    let words: Vec<String> = words.iter().copied().map(String::from).collect();
    let parsed = match cli::parse_server_cli(&words) {
        Ok(parsed) => parsed,
        Err(e) => panic!("expected {words:?} to parse, refused: {e}"),
    };
    let mut settings = match cli::model_settings(&schema::ConfigFile::default(), &parsed) {
        Ok(settings) => settings,
        Err(e) => panic!("expected {words:?} to merge, refused: {e}"),
    };
    assert_eq!(settings.len(), 1, "one model");
    settings.pop().expect("the one model")
}

/// The merged settings of a config file's one model, its `"server"` section as
/// given and the command line's words over it. A relative `image-dir` arrives
/// resolved against the file's directory, as the load's `CONFIG_PATHS` rule
/// (`schema.rs:58`) resolves it.
fn from_file(tag: &str, server: &Value, cli_words: &[&str]) -> cli::ModelSettings {
    let obj = json!({"models": [{"model": "m"}], "server": server});
    let path = tmp(tag);
    fs::write(&path, obj.to_string()).expect("cannot write the test config");
    let file = match schema::load_config_file(&path) {
        Ok(file) => file,
        Err(e) => panic!("expected {obj} to load, refused: {e}"),
    };
    let words: Vec<String> = cli_words.iter().copied().map(String::from).collect();
    let parsed = match cli::parse_server_cli(&words) {
        Ok(parsed) => parsed,
        Err(e) => panic!("expected {words:?} to parse, refused: {e}"),
    };
    let mut settings = match cli::model_settings(&file, &parsed) {
        Ok(settings) => settings,
        Err(e) => panic!("expected the merge to parse, refused: {e}"),
    };
    assert_eq!(settings.len(), 1, "one model");
    settings.pop().expect("the one model")
}

/// Python `test_flags` (1792-1797): the command line's repeatable entries read
/// in order, and unset reads as the empty list, `false` and `None`.
#[test]
fn the_flags_read_in_order_and_unset_reads_empty() {
    let settings = cli_only(&[
        "--model",
        "m",
        "--image-url-host",
        "a.example",
        "--image-url-host",
        "b.example:81",
        "--image-dir",
        "pics",
    ]);
    assert_eq!(settings.image_url_host(), ["a.example", "b.example:81"]);
    assert_eq!(settings.image_dir(), ["pics"]);
    let bare = cli_only(&["--model", "m"]);
    assert!(bare.image_url_host().is_empty(), "no --image-url-host given");
    assert!(bare.image_dir().is_empty(), "no --image-dir given");
    assert!(!bare.image_remote_only());
    assert_eq!(bare.video_max_tokens(), Ok(None));
}

/// Python `test_config_keys` (1805-1812): the `"server"` section reads the same
/// options, a relative `image_dir` resolved against the file's directory.
#[test]
fn the_config_keys_read_the_same() {
    let dir = tmp("keys").parent().expect("the tmp dir").to_path_buf();
    let settings = from_file(
        "keys",
        &json!({"image-url-host": ["a.example", "b.example:81"], "image_dir": ["pics", "/abs"]}),
        &[],
    );
    assert_eq!(settings.image_url_host(), ["a.example", "b.example:81"]);
    let resolved = dir.join("pics").to_string_lossy().into_owned();
    assert_eq!(settings.image_dir(), [resolved.as_str(), "/abs"]);
}

/// Python `test_remote_only_flag_and_key` (1822-1829): the switch reads from
/// both paths, and `false` in the file leaves it off (the default is off).
#[test]
fn remote_only_reads_from_both_paths() {
    assert!(cli_only(&["--model", "m", "--image-remote-only"]).image_remote_only());
    assert!(from_file("ro-file", &json!({"image-remote-only": true}), &[]).image_remote_only());
    assert!(!from_file("ro-off", &json!({"image-remote-only": false}), &[]).image_remote_only());
}

/// The command line over the file for the repeatable options (the merge's rule:
/// a command-line `--image-url-host` replaces the file's groups,
/// `merge_once`'s `is_repeatable_option` skip).
#[test]
fn the_command_line_replaces_the_files_entries() {
    let settings = from_file(
        "over",
        &json!({"image-url-host": ["a.example"], "image-dir": ["/old"]}),
        &["--image-url-host", "b.example"],
    );
    assert_eq!(settings.image_url_host(), ["b.example"]);
    assert_eq!(settings.image_dir(), ["/old"]);
}

/// The `--video-max-tokens` budget: the whole number from 64 to 262144 the
/// argparse type admits (`serve/config.py:720-728`), `None` when unset, and a
/// refusal for a bad value where the Python refuses the parse too
/// (`ModelSettings::video_max_tokens`'s doc; `MV1b` slice 2 made the reader
/// refuse instead of answering `None` silently). In a config file it is
/// a MODEL option (`schema.rs:50`'s `MODEL_OPTIONS`): the `"server"` section
/// refuses it as a model setting, so the file reads it off the model entry.
#[test]
fn video_max_tokens_reads_the_budget_and_its_range() {
    assert_eq!(
        cli_only(&["--model", "m", "--video-max-tokens", "4096"]).video_max_tokens(),
        Ok(Some(4096))
    );
    let obj = json!({"models": [{"model": "m", "video-max-tokens": 12288}]});
    let path = tmp("vmt-file");
    fs::write(&path, obj.to_string()).expect("cannot write the test config");
    let file = match schema::load_config_file(&path) {
        Ok(file) => file,
        Err(e) => panic!("expected {obj} to load, refused: {e}"),
    };
    let parsed = match cli::parse_server_cli(&[]) {
        Ok(parsed) => parsed,
        Err(e) => panic!("expected the empty command line to parse, refused: {e}"),
    };
    let settings = cli::model_settings(&file, &parsed)
        .expect("the merge")
        .pop()
        .expect("one model");
    assert_eq!(settings.video_max_tokens(), Ok(Some(12288)));
    assert_eq!(cli_only(&["--model", "m"]).video_max_tokens(), Ok(None));
    assert_eq!(
        cli_only(&["--model", "m", "--video-max-tokens", "64"]).video_max_tokens(),
        Ok(Some(64))
    );
    assert_eq!(
        cli_only(&["--model", "m", "--video-max-tokens", "262144"]).video_max_tokens(),
        Ok(Some(262_144))
    );
}

/// `MV1b` slice 2: a bad `--video-max-tokens` refuses the way the Python's
/// argparse type refuses it (`serve/config.py:720-728`: the
/// `ArgumentTypeError` text, the value in its `repr`), not silently away.
#[test]
fn video_max_tokens_refuses_a_bad_value() {
    for (value, expected) in [
        ("63", "expected a whole number from 64 to 262144, not 63"),
        ("262145", "expected a whole number from 64 to 262144, not 262145"),
        ("many", "expected a whole number from 64 to 262144, not 'many'"),
        // The Python's `int()` reads these, so the range refuses them
        // UNQUOTED (`config.py` 725-728: `not {n}`) - the review's finding:
        // a parse-first reader had quoted them.
        ("-1", "expected a whole number from 64 to 262144, not -1"),
        (
            "99999999999999999999",
            "expected a whole number from 64 to 262144, not 99999999999999999999",
        ),
        (
            "-99999999999999999999",
            "expected a whole number from 64 to 262144, not -99999999999999999999",
        ),
        ("", "expected a whole number from 64 to 262144, not ''"),
    ] {
        let err = cli_only(&["--model", "m", "--video-max-tokens", value])
            .video_max_tokens()
            .expect_err("a bad value refuses");
        assert!(err.contains("--video-max-tokens"), "{err}");
        assert!(err.contains(expected), "{err} does not carry {expected:?}");
    }
}

/// The review's finding: the Python's `int()` semantics (sign, underscores,
/// whitespace) read BEFORE the range, and EVERY occurrence validates - an
/// earlier bad value refuses the start even when a later one is valid.
#[test]
fn video_max_tokens_int_semantics_and_every_occurrence() {
    for (value, expected) in [
        (" 64 ", "64"),
        ("+64", "64"),
        ("064", "64"),
        ("1_000", "1000"),
        ("65536", "65536"), // inside the range: the Python admits it too
    ] {
        assert_eq!(
            cli_only(&["--model", "m", "--video-max-tokens", value]).video_max_tokens(),
            Ok(Some(expected.parse::<u32>().unwrap())),
            "{value:?} reads as the Python's int() does"
        );
    }
    for (value, expected) in [("1__0", "not '1__0'"), ("_1", "not '_1'"), ("1_", "not '1_'")] {
        let err = cli_only(&["--model", "m", "--video-max-tokens", value])
            .video_max_tokens()
            .expect_err("a non-int refuses");
        assert!(err.contains(expected), "{err} does not carry {expected:?}");
    }
    // Every occurrence checks; the last valid value wins.
    assert_eq!(
        cli_only(&["--model", "m", "--video-max-tokens", "100", "--video-max-tokens", "200"]).video_max_tokens(),
        Ok(Some(200))
    );
    // An earlier bad value refuses even when a later one is valid.
    for words in [
        vec!["--model", "m", "--video-max-tokens", "5", "--video-max-tokens", "100"],
        vec!["--model", "m", "--video-max-tokens", "100", "--video-max-tokens", "5"],
    ] {
        let err = cli_only(&words).video_max_tokens().expect_err("the bad value refuses");
        assert!(err.contains("not 5"), "{err} does not carry 'not 5'");
    }
    // The `=` form, every occurrence.
    assert_eq!(
        cli_only(&["--model", "m", "--video-max-tokens=300"]).video_max_tokens(),
        Ok(Some(300))
    );
}
