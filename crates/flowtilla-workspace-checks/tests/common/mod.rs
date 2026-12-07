//! Shared helpers for the integration tests that drive cargo-modules
//! (`tests/cycles.rs`, `tests/layers.rs`). Kept in a subdirectory file and
//! pulled in with `#[path]` so the two tests do not duplicate it (the `dup`
//! step fails on a 12-line clone, and a subdirectory file is not a cargo test
//! target, so an unused helper here cannot trip `-D warnings`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;
use std::process::Command;

/// The workspace root, relative to this crate's manifest directory.
pub fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Fail (never silently skip) when `cargo-modules` is not installed.
pub fn assert_cargo_modules_present() {
    let out = Command::new("cargo")
        .args(["modules", "--version"])
        .current_dir(workspace_root())
        .output()
        .expect("cannot run cargo (is cargo on PATH?)");
    assert!(
        out.status.success(),
        "cargo-modules is not installed; install it with `cargo install cargo-modules`.\ncargo output:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}
