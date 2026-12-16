//! MV1b slice 1: the image-source start-up gate at the binary's own start -
//! the Python's `serve/server.py:628-635`, which `flowtilla-server`'s `main`
//! runs before anything else is read and before the listener is bound:
//!
//! * `--image-url-host` or `--image-dir` given with every model's vision off
//!   (and no mock engine) is a refused start: `--image-url-host and --image-dir
//!   need --vision (image input is off)`;
//! * the operator policy's own check (`image_sources_of`) refuses a bad host
//!   entry or a directory that is not there, in the Python's words.
//!
//! The gate reads the SETTINGS alone - before any model file is opened and
//! before `--engine-bin` is read - so the test's config names a model file that
//! need not exist. The refusal exits 2 with the line on stderr, as the Python's
//! `fail()` does (`serve/server.py:70-73`).
//!
//! The rules of the boot rigs: every file lives under `logs/tmp/` (no `/tmp`;
//! `logs/` is git-ignored), every wait is bounded, and the only process signalled
//! is the `flowtilla` child this test spawned itself.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// One test's scratch dir under `logs/tmp/` (no `/tmp`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/mv1b_boot_gate")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The bound a refused start gets: the gate reads the settings and exits, so a
/// start that has not refused within it did not refuse at all - and this test's
/// point is the refusal.
const REFUSAL_WAIT: Duration = Duration::from_secs(30);

/// The poll step of the bounded wait.
const POLL: Duration = Duration::from_millis(100);

/// Spawn the built `flowtilla` on `config` with `extra`'s words, wait it out
/// bounded, and answer its exit code and its stderr: a refused start exits 2 with
/// the refusal line; a start that serves (the bug this test fails on) is killed
/// at the bound - the only process signalled is the one this test spawned.
fn refused_start(dir: &Path, config: &str, extra: &[&str]) -> (Option<i32>, String) {
    let config_path = dir.join("config.json");
    fs::write(&config_path, config).expect("the config writes");
    let err_log = dir.join("flowtilla.err.log");
    let out_log = dir.join("flowtilla.out.log");
    let err_file = fs::File::create(&err_log).expect("the stderr log opens");
    let out_file = fs::File::create(&out_log).expect("the stdout log opens");
    let home = dir.join("home");
    fs::create_dir_all(&home).expect("the home dir creates");
    let mut command = Command::new(env!("CARGO_BIN_EXE_flowtilla"));
    command
        .arg("--config")
        .arg(&config_path)
        .args(extra)
        .current_dir(dir)
        .env("HOME", &home)
        .env("RUST_LOG", "info")
        .stdout(Stdio::from(out_file))
        .stderr(Stdio::from(err_file));
    let mut child = command.spawn().expect("the flowtilla binary spawns");
    let deadline = Instant::now() + REFUSAL_WAIT;
    let status = loop {
        match child.try_wait().expect("the child is waited") {
            Some(status) => break status,
            None if Instant::now() >= deadline => {
                // The start did not refuse: it serves. End the child this test
                // spawned and let the assertions below name what happened.
                let _ = child.kill();
                break child.wait().expect("the child is reaped");
            }
            None => std::thread::sleep(POLL),
        }
    };
    let err = fs::read_to_string(&err_log).unwrap_or_default();
    (status.code(), err)
}

/// A config with one model whose file need not exist: the gate reads the
/// settings alone, before any model file is opened.
const NO_PACK: &str = r#"{"models": [{"model": "no-such-model.basalt"}]}"#;

/// `serve/server.py:628-630`: `--image-dir` given with the one model's vision
/// off (the argparse default, `serve/config.py:754`) is a refused start, in the
/// Python's own words.
#[test]
fn image_options_without_vision_refuse_the_start() {
    let dir = scratch("vision_gate");
    let (code, err) = refused_start(&dir, NO_PACK, &["--image-dir", "pics"]);
    assert_eq!(Some(2), code, "the refused start exits 2: {err}");
    assert!(
        err.contains("--image-url-host and --image-dir need --vision (image input is off)"),
        "the refusal is Python's line: {err}"
    );
}

/// The same gate for `--image-url-host` alone (`a.image_url_host or a.image_dir`).
#[test]
fn image_url_host_without_vision_refuses_the_start() {
    let dir = scratch("url_host_gate");
    let (code, err) = refused_start(&dir, NO_PACK, &["--image-url-host", "a.example"]);
    assert_eq!(Some(2), code, "the refused start exits 2: {err}");
    assert!(
        err.contains("--image-url-host and --image-dir need --vision (image input is off)"),
        "the refusal is Python's line: {err}"
    );
}

/// `serve/server.py:632-635`: with the vision on (the gate passed), the operator
/// policy's own check refuses a host entry that is not `HOST[:PORT]`, in the
/// Python's `image_sources_of` words.
#[test]
fn a_bad_host_entry_refuses_the_start() {
    let dir = scratch("bad_host");
    let (code, err) = refused_start(
        &dir,
        NO_PACK,
        &["--image-url-host", "https://a.example/x", "--vision", "dynamic"],
    );
    assert_eq!(Some(2), code, "the refused start exits 2: {err}");
    assert!(
        err.contains("expected HOST or HOST:PORT, not 'https://a.example/x'"),
        "the refusal is the entry's: {err}"
    );
}

/// `serve/server.py:632-635`: a directory that is not there is refused too, in
/// the Python's words - the vision on, so the gate is past.
#[test]
fn a_missing_directory_refuses_the_start() {
    let dir = scratch("missing_dir");
    let (code, err) = refused_start(
        &dir,
        NO_PACK,
        &["--image-dir", "no-such-dir-here", "--vision", "dynamic"],
    );
    assert_eq!(Some(2), code, "the refused start exits 2: {err}");
    assert!(
        err.contains("--image-dir no-such-dir-here: not a directory"),
        "the refusal is the directory's: {err}"
    );
}
