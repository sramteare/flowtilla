//! The task 15d parity sweep of the `test_config.py` and `test_router.py`
//! rows in `docs/parity/router.csv` that the config crate owns: the model-file
//! check the start-up runs over the merged settings, and the `server`
//! section's `co-resident` word.
//!
//! The Python runs the model-file check through the server binary's `main()`
//! and the option through `load_config_file`; the Flowtilla binary is not
//! built yet, so what the crate owns is tested through the crate: the whole
//! problem list `cli::model_file_problems` answers with before anything
//! loads, and `schema::load_config_file`'s `server_argv`.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::needless_pass_by_value,
    clippy::unwrap_used
)]

use std::fs;
use std::path::{Path, PathBuf};

use flowtilla_config::cli;
use flowtilla_config::schema;
use serde_json::{json, Value};

fn words(words: &[&str]) -> Vec<String> {
    words.iter().map(|w| (*w).to_string()).collect()
}

/// A path as the Python's `str(path)` names it.
fn s(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn tmp(tag: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("sweep3_{tag}.json"))
}

/// The merged settings of a config file written for the test, with the given
/// command line after it (the Python's `run_server(cfg, *argv)` without the
/// subprocess).
fn merged(tag: &str, obj: Value, extra_cli: &[&str]) -> Vec<cli::ModelSettings> {
    let p = tmp(tag);
    fs::write(&p, obj.to_string()).expect("cannot write the test config");
    let file = schema::load_config_file(&p).expect("the config file loads");
    let mut argv = words(&["--config", &s(&p)]);
    argv.extend(words(extra_cli));
    let parsed = cli::parse_server_cli(&argv).expect("the command line parses");
    cli::model_settings(&file, &parsed).expect("the merge stands")
}

/// A directory under `CARGO_TARGET_TMPDIR`, fresh for the test.
fn dir(tag: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("sweep3_{tag}"));
    fs::create_dir_all(&d).expect("the scratch directory stands");
    d
}

/// Python: tests/test_config.py::Startup::test_model_file_of_the_command_line
/// adapted: the Python runs the binary and reads its stderr; the check the
/// binary runs is `cli::model_file_problems`, and it answers with the line the
/// `[server] error:` prefix is printed over.
#[test]
fn test_model_file_of_the_command_line() {
    let d = dir("cli");
    let gone = d.join("gone.basalt");
    let engine = d.join("python");
    fs::write(&engine, "").expect("the engine file stands");
    let settings = cli::model_settings(
        &schema::ConfigFile::default(),
        &cli::parse_server_cli(&words(&[
            "--model",
            &s(&gone),
            "--engine-bin",
            &s(&engine),
            "--port",
            "18099",
        ]))
        .expect("the command line parses"),
    )
    .expect("the merge stands");
    let problems = cli::model_file_problems(&settings);
    assert_eq!(
        problems,
        vec![format!("model: file not found: {} (--model)", s(&gone))],
        "the command line's model is named by --model, and the message carries no Errno"
    );
    assert!(problems.iter().all(|p| !p.contains("Errno")), "{problems:?}");
}

/// Python: tests/test_config.py::Startup::test_model_files_are_checked_before_anything_loads
/// adapted: the Python counts the `[server] error:` lines of the binary's
/// stderr; at the crate the whole list `model_file_problems` answers with is
/// the proof that every problem is reported before anything loads - one line
/// per bad entry, in file order, the config file named in each.
#[test]
fn test_model_files_are_checked_before_anything_loads() {
    let d = dir("files");
    let fake_engine = d.join("engine");
    fs::write(&fake_engine, "").expect("the engine file stands");
    let gone = d.join("gone.basalt");
    let gone2 = d.join("gone2.basalt");
    let folder = d.join("folder.basalt");
    fs::create_dir_all(&folder).expect("the folder stands");
    let eng = ["--engine-bin", &s(&fake_engine)];

    let one = merged(
        "alias",
        json!({"version": 2, "models": [{"model": s(&gone), "alias": "Big One"}]}),
        &eng,
    );
    let problems = cli::model_file_problems(&one);
    assert_eq!(
        problems,
        vec![format!(
            "model 'Big One': file not found: {} (the \"model\" key in sweep3_alias.json)",
            s(&gone)
        )],
        "the entry's alias names it and the config file says where the key stands"
    );

    let three = merged(
        "three",
        json!({"version": 2, "models": [{"model": s(&gone)}, {"model": s(&folder)}, {"model": s(&gone2)}]}),
        &eng,
    );
    let problems = cli::model_file_problems(&three);
    assert_eq!(problems.len(), 3, "every entry is reported before anything loads");
    assert!(
        problems[0].contains(&format!("models[0]: file not found: {} ", s(&gone))),
        "{problems:?}"
    );
    assert!(
        problems[1].contains(&format!("models[1]: {} is a directory", s(&folder))),
        "{problems:?}"
    );
    assert!(
        problems[2].contains(&format!("models[2]: file not found: {} ", s(&gone2))),
        "{problems:?}"
    );
    assert!(problems.iter().all(|p| !p.contains("Errno")), "{problems:?}");

    // The healthy file: no line at all, so nothing stops the start.
    let good = d.join("good.basalt");
    fs::write(&good, "weights").expect("the model file stands");
    let ok = merged("good", json!({"version": 2, "models": [{"model": s(&good)}]}), &eng);
    assert_eq!(cli::model_file_problems(&ok), Vec::<String>::new());

    // A mocked config-file model is the one the check leaves alone.
    let mocked = merged(
        "mocked",
        json!({"version": 2, "models": [{"model": s(&gone)}], "server": {"mock-engine": true}}),
        &eng,
    );
    assert_eq!(cli::model_file_problems(&mocked), Vec::<String>::new());
}

/// Python: tests/test_router.py::CoResidentOption::test_the_flag_is_off_by_default_and_on_from_the_command_line
#[test]
fn test_the_flag_is_off_by_default_and_on_from_the_command_line() {
    assert!(
        !cli::parse_server_cli(&words(&[]))
            .expect("the empty command line parses")
            .args
            .co_resident,
        "the flag is off by default"
    );
    assert!(
        cli::parse_server_cli(&words(&["--co-resident"]))
            .expect("the flag parses")
            .args
            .co_resident,
        "the flag is on from the command line"
    );
}

/// Python: tests/test_router.py::CoResidentOption::test_the_config_file_sets_it
#[test]
fn test_the_config_file_sets_it() {
    let entry = json!({"version": 2, "models": [{"model": "m.basalt"}]});
    let mut both = entry.as_object().expect("an object").clone();
    let p = tmp("coresident");

    both.insert("server".to_string(), json!({"co-resident": true}));
    fs::write(&p, json!(both).to_string()).expect("the config stands");
    let on = schema::load_config_file(&p).expect("the file loads");
    assert_eq!(on.server_argv, vec!["--co-resident".to_string()]);

    both.insert("server".to_string(), json!({"co-resident": false}));
    fs::write(&p, json!(both).to_string()).expect("the config stands");
    let off = schema::load_config_file(&p).expect("the file loads");
    assert_eq!(off.server_argv, Vec::<String>::new());
}

/// Python: `serve/server.py:123-144` `model_file_problems` - a model file that
/// is there but cannot be opened is named with the OS's own words and nothing
/// else: `why = f"can't read {m.model}: {e.strerror or e}"`, and `e.strerror`
/// is `Permission denied` with no `(os error 13)` ending (the same reason
/// `test_model_file_of_the_command_line` insists no line carries an `Errno`).
#[test]
fn test_a_model_file_that_cannot_be_read_is_named_with_the_os_message() {
    use std::os::unix::fs::PermissionsExt;
    let d = dir("unreadable");
    let engine = d.join("engine");
    fs::write(&engine, "").expect("the engine file stands");
    let locked = d.join("locked.basalt");
    if locked.exists() {
        // A run that ended between the chmod and the assert left it unreadable.
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o600)).expect("the leftover opens up");
        fs::remove_file(&locked).expect("the leftover goes");
    }
    fs::write(&locked, "weights").expect("the model file stands");
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).expect("the model file is unreadable");
    let settings = cli::model_settings(
        &schema::ConfigFile::default(),
        &cli::parse_server_cli(&words(&["--model", &s(&locked), "--engine-bin", &s(&engine)]))
            .expect("the command line parses"),
    )
    .expect("the merge stands");
    let opened = fs::File::open(&locked);
    let problems = cli::model_file_problems(&settings);
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o600)).expect("the model file opens up again");
    assert!(
        opened.is_err(),
        "the check needs an open the OS refuses: as root a 0o000 file still opens"
    );
    assert_eq!(
        problems,
        vec![format!("model: can't read {}: Permission denied (--model)", s(&locked))],
        "the OS message stands alone, without its (os error N) ending"
    );
}
