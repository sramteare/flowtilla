//! Checks that every `flowtilla-*` workspace crate's `Cargo.toml` opts into
//! the workspace lints and is not publishable (see
//! [`flowtilla_workspace_checks::find_manifest_violations`]). Also carries a
//! fixture test with a manifest lacking `[lints]`, so the check is proven
//! able to fail before any `flowtilla-*` crate exists.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_workspace_checks::find_manifest_violations;
use std::path::PathBuf;
use std::process::Command;

#[derive(serde::Deserialize)]
struct Metadata {
    packages: Vec<Package>,
}

#[derive(serde::Deserialize)]
struct Package {
    name: String,
    manifest_path: PathBuf,
}

fn member_manifests() -> Vec<(String, PathBuf)> {
    let output = Command::new("cargo")
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")))
        .output()
        .expect("cannot run cargo metadata");
    assert!(
        output.status.success(),
        "cargo metadata failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let metadata: Metadata = serde_json::from_slice(&output.stdout).expect("metadata is not valid cargo-metadata JSON");
    metadata
        .packages
        .into_iter()
        .map(|p| (p.name, p.manifest_path))
        .collect()
}

#[test]
fn every_flowtilla_crate_manifest_opts_in() {
    let mut violations = Vec::new();
    for (name, path) in member_manifests() {
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
        violations.extend(find_manifest_violations(&name, &text));
    }
    assert!(
        violations.is_empty(),
        "workspace member manifest violations:\n{}",
        violations.join("\n")
    );
}

#[test]
fn manifest_fixture_without_lints_fails() {
    let manifest = r#"
[package]
name = "flowtilla-lax"
version = "0.1.0"
publish = false
"#;
    let violations = find_manifest_violations("flowtilla-lax", manifest);
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("lints"), "{}", violations[0]);
}

#[test]
fn non_flowtilla_manifest_is_not_checked() {
    let manifest = r#"
[package]
name = "basalt-engine"
version = "0.1.0"
"#;
    let violations = find_manifest_violations("basalt-engine", manifest);
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}
