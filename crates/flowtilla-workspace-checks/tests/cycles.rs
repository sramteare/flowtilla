//! Module-cycle gate (plan §7.11): every `flowtilla-*` crate under `crates/`
//! must have an acyclic internal module graph. Runs
//! `cargo modules dependencies ... --acyclic` per crate and fails, naming the
//! crate, on any cycle. This is the same check the `cycles` step of
//! `tools/check.sh` runs (see `docs/checks.md`).
//!
//! The `--no-fns --no-types --no-traits --no-externs` filters keep only module
//! nodes and their `use` edges, so derive-generated items (e.g. serde
//! `deserialize`) do not look like cycles, while a real module<->module `use`
//! cycle still fails. If `cargo-modules` is not installed the test FAILS (with
//! an install hint), it never silently skips.

#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "common/mod.rs"]
mod common;

use std::process::Command;

/// Every `flowtilla-*` crate directory under `crates/`, sorted.
fn flowtilla_crates() -> Vec<String> {
    let crates_dir = common::workspace_root().join("crates");
    let mut names = Vec::new();
    for entry in std::fs::read_dir(&crates_dir).unwrap_or_else(|e| panic!("cannot read {}: {e}", crates_dir.display()))
    {
        let entry = entry.expect("cannot read crates/ entry");
        let path = entry.path();
        let is_crate = path.is_dir() && path.join("Cargo.toml").is_file();
        let name = entry.file_name().to_string_lossy().into_owned();
        if is_crate && name.starts_with("flowtilla-") {
            names.push(name);
        }
    }
    names.sort();
    names
}

fn acyclic_check(crate_name: &str) -> (bool, String) {
    let out = Command::new("cargo")
        .args([
            "modules",
            "dependencies",
            "--package",
            crate_name,
            "--lib",
            "--acyclic",
            "--layout",
            "none",
            "--no-externs",
            "--no-fns",
            "--no-types",
            "--no-traits",
        ])
        .current_dir(common::workspace_root())
        .output()
        .unwrap_or_else(|e| panic!("cannot run cargo-modules for {crate_name}: {e}"));
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    (out.status.success(), text)
}

#[test]
fn no_flowtilla_crate_has_a_module_cycle() {
    common::assert_cargo_modules_present();
    let crates = flowtilla_crates();
    assert!(!crates.is_empty(), "no flowtilla-* crates found under crates/");
    let mut failures = Vec::new();
    for crate_name in &crates {
        let (ok, text) = acyclic_check(crate_name);
        if !ok {
            failures.push(format!("crate `{crate_name}` has a module cycle:\n{text}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
fn the_gate_sees_every_flowtilla_crate() {
    // Guards against the filesystem walk silently matching nothing: the crate
    // list is derived from the filesystem, so a cycle in any `flowtilla-*`
    // crate (including one added later) is covered without editing this file.
    let crates = flowtilla_crates();
    assert!(
        crates.iter().any(|c| c == "flowtilla-router"),
        "flowtilla-router must be among the checked crates, got {crates:?}"
    );
}
