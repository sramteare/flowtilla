//! SWAPLOG r2: the durable daily swap-events file that `init_telemetry_with`
//! adds when `FLOWTILLA_EVENTS_DIR` is set.
//!
//! The layer writes the `flowtilla::swap` events at `INFO` and up - and NO other
//! target - as JSON lines (`fmt::layer().json()` with the event's fields
//! flattened to the top level), one `swaps.YYYY-MM-DD.jsonl` per day, into the
//! directory. This file drives the whole contract through
//! [`flowtilla_server::startup::init_telemetry_with`]:
//!
//! - the dir set: one `flowtilla::swap` event and one event of another target at
//!   `INFO`; the day's file holds exactly one JSON line, the swap event's, with
//!   its fields at the top level, and nothing of the other target;
//! - `RUST_LOG=error` still writes the swap event (the filter sits on the layer,
//!   never on the registry, so a quiet console cannot silence the file);
//! - `FLOWTILLA_EVENTS_KEEP_DAYS=0` and `=abc` are refused, naming the variable;
//! - an unwritable dir (a path under a regular file) is refused, naming the path;
//! - the dir unset: no layer, no file (the behaviour before r2).
//!
//! `init_telemetry_with` installs the GLOBAL subscriber, once per process. Each
//! test below is its own process under nextest, so each may install it (the
//! pattern `logs_tm10b2b_tee_filter.rs` sets). The refusals never reach the
//! install - `FLOWTILLA_EVENTS_KEEP_DAYS` is parsed and the directory created
//! before `try_init` - so those tests install nothing.
//!
//! `init_telemetry_with` is pure over its lookup, so every scenario passes its
//! own `var` closure and never touches the environment it runs in. Files are
//! written under `CARGO_TARGET_TMPDIR`, never `/tmp`.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::manual_let_else,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::path::{Path, PathBuf};

use flowtilla_server::startup::{init_telemetry_with, Telemetry};

/// A fresh directory under the cargo target tmp dir for one test, so the
/// scenarios never share a directory and never write outside the target tree.
fn tmpdir(tag: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("swap_events_{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the test directory is created");
    dir
}

/// Install the global subscriber with `vars` as the whole environment (the
/// lookup answers `None` for every key not listed, which is what a process with
/// those variables unset gives).
fn try_install(vars: &[(&str, &str)]) -> Result<Telemetry, String> {
    init_telemetry_with(
        |key: &str| vars.iter().find(|(k, _)| *k == key).map(|(_, v)| (*v).to_owned()),
        None,
    )
}

/// The single `swaps.YYYY-MM-DD.jsonl` file in `dir`, read back. Exactly one is
/// expected: the appender rotates daily and the test writes one day.
fn day_file(dir: &Path) -> String {
    let files: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("the events directory exists")
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            let is_swaps = path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("swaps."));
            let is_jsonl = path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("jsonl"));
            is_swaps && is_jsonl
        })
        .collect();
    assert_eq!(files.len(), 1, "exactly one daily swaps file in {}", dir.display());
    std::fs::read_to_string(&files[0]).expect("the day's file reads back")
}

/// The non-blank lines of a JSONL file.
fn json_lines(text: &str) -> Vec<&str> {
    text.lines().filter(|line| !line.trim().is_empty()).collect()
}

/// The dir set: the day's file holds exactly one JSON line - the swap event's,
/// with its fields at the top level - and nothing of the other target.
#[test]
fn set_dir_writes_only_the_swap_event() {
    let dir = tmpdir("set_dir");
    let _telemetry = try_install(&[("FLOWTILLA_EVENTS_DIR", dir.to_str().expect("utf-8"))])
        .expect("the install with a set dir succeeds");

    tracing::info!(target: "flowtilla::swap", event = "probe", "swap probe");
    tracing::info!(target: "other::target", "not a swap event");

    let text = day_file(&dir);
    let lines = json_lines(&text);
    assert_eq!(
        lines.len(),
        1,
        "the day's file holds exactly one JSON line, the swap event's"
    );
    let event: serde_json::Value = serde_json::from_str(lines[0]).expect("the line is JSON");
    assert_eq!(
        event["target"],
        serde_json::json!("flowtilla::swap"),
        "the swap event's target"
    );
    assert_eq!(event["event"], serde_json::json!("probe"), "the event's own field");
    assert_eq!(
        event["message"],
        serde_json::json!("swap probe"),
        "the readable message"
    );
    assert_eq!(event["level"], serde_json::json!("INFO"), "the level");
    assert!(
        event.get("fields").is_none(),
        "the event's fields are flattened to the top level, not nested under `fields`: {}",
        lines[0]
    );
    assert!(
        !lines[0].contains("not a swap event"),
        "the other target's event is not in the file: {}",
        lines[0]
    );
}

/// `RUST_LOG=error` still writes the swap event: the events layer's filter sits
/// on the layer, never on the registry, so a quiet console cannot silence it.
#[test]
fn rust_log_error_still_writes_the_swap_event() {
    let dir = tmpdir("rust_log_error");
    let _telemetry = try_install(&[
        ("FLOWTILLA_EVENTS_DIR", dir.to_str().expect("utf-8")),
        ("RUST_LOG", "error"),
    ])
    .expect("the install with a quiet console succeeds");

    tracing::info!(target: "flowtilla::swap", event = "probe", "swap probe under a quiet console");

    let text = day_file(&dir);
    let lines = json_lines(&text);
    assert_eq!(
        lines.len(),
        1,
        "RUST_LOG=error does not silence the events file, so the swap event is still written"
    );
    let event: serde_json::Value = serde_json::from_str(lines[0]).expect("the line is JSON");
    assert_eq!(event["target"], serde_json::json!("flowtilla::swap"));
    assert_eq!(event["event"], serde_json::json!("probe"));
}

/// `FLOWTILLA_EVENTS_KEEP_DAYS=0` is refused, naming the variable.
#[test]
fn keep_days_zero_is_refused_naming_the_variable() {
    let dir = tmpdir("keep_days_zero");
    let err = match try_install(&[
        ("FLOWTILLA_EVENTS_DIR", dir.to_str().expect("utf-8")),
        ("FLOWTILLA_EVENTS_KEEP_DAYS", "0"),
    ]) {
        Err(err) => err,
        Ok(_) => panic!("KEEP_DAYS=0 must be refused"),
    };
    assert!(
        err.contains("FLOWTILLA_EVENTS_KEEP_DAYS"),
        "the refusal names the variable: {err}"
    );
}

/// `FLOWTILLA_EVENTS_KEEP_DAYS=abc` is refused, naming the variable.
#[test]
fn keep_days_non_number_is_refused_naming_the_variable() {
    let dir = tmpdir("keep_days_abc");
    let err = match try_install(&[
        ("FLOWTILLA_EVENTS_DIR", dir.to_str().expect("utf-8")),
        ("FLOWTILLA_EVENTS_KEEP_DAYS", "abc"),
    ]) {
        Err(err) => err,
        Ok(_) => panic!("a non-number KEEP_DAYS must be refused"),
    };
    assert!(
        err.contains("FLOWTILLA_EVENTS_KEEP_DAYS"),
        "the refusal names the variable: {err}"
    );
}

/// An unwritable dir - a path under a regular file - is refused, naming the
/// path. The directory cannot be created, so start-up says so instead of
/// silently keeping no file.
#[test]
fn unwritable_dir_is_refused_naming_the_path() {
    let dir = tmpdir("unwritable_dir");
    let regular_file = dir.join("a_regular_file");
    std::fs::write(&regular_file, b"x").expect("the regular file is written");
    let unwritable = regular_file.join("subdir");

    let err = match try_install(&[("FLOWTILLA_EVENTS_DIR", unwritable.to_str().expect("utf-8"))]) {
        Err(err) => err,
        Ok(_) => panic!("an unwritable dir must be refused"),
    };
    assert!(
        err.contains(unwritable.to_str().expect("utf-8")),
        "the refusal names the path: {err}"
    );
}

/// The dir unset: no layer, no file - the behaviour before r2. Nothing is
/// written anywhere: the witness directory AND the current directory stay free
/// of swap-events files. (A plant that would create one with the dir unset has
/// to default to some path; the current directory is the one it can reach, and
/// this is what catches it.)
#[test]
fn unset_dir_creates_no_file() {
    let witness = tmpdir("unset_dir");
    let cwd = std::env::current_dir().expect("the current directory is readable");
    let _telemetry = try_install(&[]).expect("the install with the dir unset succeeds");

    tracing::info!(target: "flowtilla::swap", event = "probe", "swap probe with no events dir");

    let swaps_in = |dir: &Path| -> Vec<String> {
        std::fs::read_dir(dir)
            .expect("the directory exists")
            .filter_map(Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.starts_with("swaps."))
            .collect()
    };
    assert!(
        swaps_in(&witness).is_empty(),
        "no events file is created in the witness directory when the dir is unset"
    );
    assert!(
        swaps_in(&cwd).is_empty(),
        "no events file is created in the current directory when the dir is unset"
    );
}
