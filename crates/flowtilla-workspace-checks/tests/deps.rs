//! Checks the real workspace: every dependency edge between `flowtilla-*`
//! crates must be allowed by `tools/deps-allowed.toml` (`docs/plan.md` §3).
//!
//! Runs `cargo metadata --format-version 1 --no-deps` and compares the
//! workspace edges against the table. Setting `FLOWTILLA_DEPS_METADATA` to a
//! cargo-metadata JSON file checks that fixture instead of the live workspace
//! (used to prove this test can fail before any `flowtilla-*` crate exists).
//! This file also carries fixture tests for the checker itself (hand-built
//! edge lists), so the real check is proven able to fail.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_workspace_checks::find_violations;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

/// Env var: path to a cargo-metadata JSON fixture to check instead of the
/// live workspace.
const METADATA_FIXTURE_ENV: &str = "FLOWTILLA_DEPS_METADATA";

#[derive(serde::Deserialize)]
struct Metadata {
    packages: Vec<Package>,
}

#[derive(serde::Deserialize)]
struct Package {
    name: String,
    #[serde(default)]
    dependencies: Vec<Dependency>,
}

#[derive(serde::Deserialize)]
struct Dependency {
    name: String,
}

#[derive(serde::Deserialize)]
struct Allowed {
    allowed: BTreeMap<String, Vec<String>>,
}

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn allowed_table() -> BTreeMap<String, Vec<String>> {
    let path = manifest_dir().join("../../tools/deps-allowed.toml");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    let parsed: Allowed = toml::from_str(&text).unwrap_or_else(|e| panic!("cannot parse {}: {e}", path.display()));
    parsed.allowed
}

/// Returns (names of all workspace crates, edges between them).
///
/// Uses `cargo metadata --format-version 1 --no-deps`, or the JSON file at
/// `$FLOWTILLA_DEPS_METADATA` when that env var is set.
fn metadata_graph() -> (Vec<String>, Vec<(String, String)>) {
    let json = match std::env::var(METADATA_FIXTURE_ENV) {
        Ok(path) => {
            eprintln!("note: using metadata fixture {path}");
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read fixture {path}: {e}"))
        }
        Err(std::env::VarError::NotPresent) => {
            let output = Command::new("cargo")
                .args(["metadata", "--format-version", "1", "--no-deps"])
                .current_dir(manifest_dir())
                .output()
                .expect("cannot run cargo metadata");
            assert!(
                output.status.success(),
                "cargo metadata failed:\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            String::from_utf8_lossy(&output.stdout).into_owned()
        }
        Err(e) => panic!("cannot read ${METADATA_FIXTURE_ENV}: {e}"),
    };
    let metadata: Metadata = serde_json::from_str(&json).expect("metadata is not valid cargo-metadata JSON");
    let members: std::collections::BTreeSet<&str> = metadata.packages.iter().map(|p| p.name.as_str()).collect();
    let mut edges = Vec::new();
    for package in &metadata.packages {
        for dep in &package.dependencies {
            if members.contains(dep.name.as_str()) && dep.name != package.name {
                edges.push((package.name.clone(), dep.name.clone()));
            }
        }
    }
    let crates = metadata.packages.iter().map(|p| p.name.clone()).collect();
    (crates, edges)
}

#[test]
fn dependency_edges_are_allowed() {
    let allowed = allowed_table();
    let (crates, edges) = metadata_graph();
    let violations = find_violations(&crates, &edges, &allowed);
    assert!(
        violations.is_empty(),
        "workspace dependency edges violate tools/deps-allowed.toml (plan §3):\n{}",
        violations.join("\n")
    );
}

// --- Fixture tests for the checker itself (hand-built edge lists), so the
// real check is proven able to fail before any flowtilla-* crate exists.

fn fixture_allowed() -> BTreeMap<String, Vec<String>> {
    let mut map = BTreeMap::new();
    map.insert(
        "flowtilla-router".to_string(),
        vec![
            "flowtilla-config".to_string(),
            "flowtilla-hw".to_string(),
            "flowtilla-engine".to_string(),
        ],
    );
    for name in ["flowtilla-config", "flowtilla-hw", "flowtilla-engine", "flowtilla-api"] {
        map.insert(name.to_string(), Vec::new());
    }
    map
}

fn edge(from: &str, to: &str) -> (String, String) {
    (from.to_string(), to.to_string())
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|n| (*n).to_string()).collect()
}

#[test]
fn laundering_through_a_helper_crate_fails() {
    // router -> helper -> api: both hops must fail.
    let violations = find_violations(
        &names(&["flowtilla-router", "test-helper", "flowtilla-api"]),
        &[
            edge("flowtilla-router", "test-helper"),
            edge("test-helper", "flowtilla-api"),
        ],
        &fixture_allowed(),
    );
    assert_eq!(violations.len(), 2, "unexpected violations: {violations:?}");
    assert!(
        violations
            .iter()
            .any(|v| v.contains("flowtilla-router") && v.contains("test-helper")),
        "{violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("test-helper") && v.contains("flowtilla-api")),
        "{violations:?}"
    );
}

#[test]
fn router_to_non_flowtilla_member_fails() {
    let violations = find_violations(
        &names(&["flowtilla-router", "basalt-engine"]),
        &[edge("flowtilla-router", "basalt-engine")],
        &fixture_allowed(),
    );
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("flowtilla-router") && violations[0].contains("basalt-engine"));
}

#[test]
fn helper_to_flowtilla_crate_fails() {
    let violations = find_violations(
        &names(&["test-helper", "flowtilla-config"]),
        &[edge("test-helper", "flowtilla-config")],
        &fixture_allowed(),
    );
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("test-helper") && violations[0].contains("flowtilla-config"));
}

#[test]
fn allowed_edges_still_pass() {
    let violations = find_violations(
        &names(&["flowtilla-router", "flowtilla-engine", "flowtilla-config"]),
        &[
            edge("flowtilla-router", "flowtilla-engine"),
            edge("flowtilla-router", "flowtilla-config"),
        ],
        &fixture_allowed(),
    );
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}
