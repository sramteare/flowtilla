//! Crate-name dependency rules from `cargo metadata` (plan §3, §7).
//!
//! These rules are about which *external crates* a workspace member may depend
//! on directly (a crate-name rule — a rename would evade it; see docs/checks.md):
//!
//! - `nvml-wrapper` (the NVML FFI) may be depended on only by `flowtilla-hw`;
//! - `nix`/`libc` (process control) may be depended on only by
//!   `flowtilla-engine`, which owns the launch/health/readiness adapters;
//! - the HTTP/transport stack (axum, hyper, hyper-util, tower, tower-http,
//!   http, http-body, h2, reqwest, ureq, isahc, surf, warp, actix-web, tonic)
//!   may NOT be depended on by `flowtilla-router` at all — the router has no
//!   HTTP (plan §3); HTTP lives in `flowtilla-server`.
//!
//! Reads `cargo metadata --format-version 1 --no-deps`, or the JSON file at
//! `$FLOWTILLA_DEPS_METADATA` when that env var is set (used to prove this test
//! can fail). The direct-dependency lists of each workspace package are checked
//! by [`confined_violations`], which is unit-tested below with hand-built inputs.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;
use std::process::Command;

const FIXTURE_ENV: &str = "FLOWTILLA_DEPS_METADATA";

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

/// The external crates that may only be depended on by one specific crate.
const SINGLE_OWNER: &[(&str, &str)] = &[
    ("nvml-wrapper", "flowtilla-hw"),
    ("nix", "flowtilla-engine"),
    ("libc", "flowtilla-engine"),
];

/// External crates a given crate may never depend on. The router has no HTTP at
/// all (plan §3), so the whole HTTP/transport stack is off-limits to it.
const FORBIDDEN: &[(&str, &[&str])] = &[(
    "flowtilla-router",
    &[
        "axum",
        "hyper",
        "hyper-util",
        "reqwest",
        "tower",
        "tower-http",
        "http",
        "http-body",
        "h2",
        "ureq",
        "isahc",
        "surf",
        "warp",
        "actix-web",
        "tonic",
    ],
)];

/// Checks each `(package, its direct dependency names)` pair against the rules.
/// Returns human-readable violations, sorted; empty means allowed.
fn confined_violations(packages: &[(String, Vec<String>)]) -> Vec<String> {
    let mut violations = Vec::new();
    for (package, deps) in packages {
        for dep in deps {
            if let Some((_, owner)) = SINGLE_OWNER.iter().find(|(name, _)| name == dep) {
                if package != owner {
                    violations.push(format!(
                        "`{package}` may not depend on `{dep}`: only `{owner}` may (crate-name rule, tools/deps-allowed.toml / plan §3)"
                    ));
                }
            }
            if let Some((_, banned)) = FORBIDDEN.iter().find(|(name, _)| name == package) {
                if banned.contains(&dep.as_str()) {
                    violations.push(format!(
                        "`{package}` may not depend on `{dep}`: flowtilla-router has no HTTP (plan §3)"
                    ));
                }
            }
        }
    }
    violations.sort();
    violations.dedup();
    violations
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn metadata_json() -> String {
    match std::env::var(FIXTURE_ENV) {
        Ok(path) => {
            eprintln!("note: using metadata fixture {path}");
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read fixture {path}: {e}"))
        }
        Err(std::env::VarError::NotPresent) => {
            let output = Command::new("cargo")
                .args(["metadata", "--format-version", "1", "--no-deps"])
                .current_dir(workspace_root())
                .output()
                .expect("cannot run cargo metadata");
            assert!(
                output.status.success(),
                "cargo metadata failed:\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            String::from_utf8_lossy(&output.stdout).into_owned()
        }
        Err(e) => panic!("cannot read ${FIXTURE_ENV}: {e}"),
    }
}

fn packages_and_deps() -> Vec<(String, Vec<String>)> {
    let metadata: Metadata = serde_json::from_str(&metadata_json()).expect("not valid cargo-metadata JSON");
    metadata
        .packages
        .into_iter()
        .map(|p| {
            let deps = p.dependencies.into_iter().map(|d| d.name).collect();
            (p.name, deps)
        })
        .collect()
}

#[test]
fn external_dependencies_are_confined() {
    let violations = confined_violations(&packages_and_deps());
    assert!(
        violations.is_empty(),
        "external dependency rules violated:\n{}",
        violations.join("\n")
    );
}

// --- Fixture tests for the checker itself, so the rules are proven to fail.

#[test]
fn nvml_wrapper_outside_flowtilla_hw_fails() {
    let packages = vec![
        ("flowtilla-hw".to_string(), vec!["nvml-wrapper".to_string()]),
        ("flowtilla-api".to_string(), vec!["nvml-wrapper".to_string()]),
    ];
    let violations = confined_violations(&packages);
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(
        violations[0].contains("flowtilla-api") && violations[0].contains("nvml-wrapper"),
        "{violations:?}"
    );
}

#[test]
fn process_control_outside_flowtilla_engine_fails() {
    let packages = vec![
        (
            "flowtilla-engine".to_string(),
            vec!["nix".to_string(), "libc".to_string()],
        ),
        ("flowtilla-router".to_string(), vec!["libc".to_string()]),
    ];
    let violations = confined_violations(&packages);
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(
        violations[0].contains("flowtilla-router") && violations[0].contains("libc"),
        "{violations:?}"
    );
}

#[test]
fn http_crate_in_router_fails() {
    let packages = vec![
        ("flowtilla-router".to_string(), vec!["axum".to_string()]),
        ("flowtilla-server".to_string(), vec!["axum".to_string()]),
    ];
    let violations = confined_violations(&packages);
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(
        violations[0].contains("flowtilla-router") && violations[0].contains("axum"),
        "{violations:?}"
    );
}

#[test]
fn tower_http_in_router_fails() {
    let packages = vec![("flowtilla-router".to_string(), vec!["tower-http".to_string()])];
    let violations = confined_violations(&packages);
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(
        violations[0].contains("flowtilla-router") && violations[0].contains("tower-http"),
        "{violations:?}"
    );
}

#[test]
fn allowed_externals_pass() {
    let packages = vec![
        ("flowtilla-hw".to_string(), vec!["nvml-wrapper".to_string()]),
        (
            "flowtilla-engine".to_string(),
            vec!["nix".to_string(), "libc".to_string()],
        ),
        (
            "flowtilla-server".to_string(),
            vec!["axum".to_string(), "hyper".to_string()],
        ),
    ];
    let violations = confined_violations(&packages);
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}
