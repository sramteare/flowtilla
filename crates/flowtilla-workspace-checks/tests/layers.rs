//! Router layering gate (plan §3, §7.4): the intra-crate `use` graph of
//! flowtilla-router must only contain the edges listed in
//! `tools/router-layers.toml`. Runs
//!
//! ```text
//! cargo modules dependencies --package flowtilla-router --lib \
//!   --no-externs --no-fns --no-types --no-traits
//! ```
//!
//! (which collapses every reference to a module->module `use` edge), parses the
//! `uses` edges out of the DOT it prints, and fails — naming each edge — on any
//! edge the allow-list does not permit. If `cargo-modules` is missing the test
//! FAILS (with an install hint); it never silently skips.
//!
//! This runs in the fast tier through the existing `deps` step (which runs the
//! flowtilla-workspace-checks tests) — see docs/checks.md.

#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "common/mod.rs"]
mod common;

use std::collections::BTreeMap;
use std::process::Command;

const CRATE: &str = "flowtilla-router";
const ROOT_NODE: &str = "flowtilla_router";
const PREFIX: &str = "flowtilla_router::";

#[derive(serde::Deserialize)]
struct Layers {
    layers: BTreeMap<String, Vec<String>>,
}

fn allow_list() -> BTreeMap<String, Vec<String>> {
    let path = common::workspace_root().join("tools/router-layers.toml");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    toml::from_str::<Layers>(&text)
        .unwrap_or_else(|e| panic!("cannot parse {}: {e}", path.display()))
        .layers
}

/// The module->module `use` edges as `(from, to)` with the crate prefix stripped.
fn use_edges() -> Vec<(String, String)> {
    let out = Command::new("cargo")
        .args([
            "modules",
            "dependencies",
            "--package",
            CRATE,
            "--lib",
            "--no-externs",
            "--no-fns",
            "--no-types",
            "--no-traits",
        ])
        .current_dir(common::workspace_root())
        .output()
        .unwrap_or_else(|e| panic!("cannot run cargo-modules for {CRATE}: {e}"));
    assert!(
        out.status.success(),
        "cargo-modules failed for {CRATE}:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let dot = String::from_utf8_lossy(&out.stdout).into_owned();
    let mut edges = Vec::new();
    for line in dot.lines() {
        if !line.contains("[label=\"uses\"") || !line.contains("->") {
            continue;
        }
        let nodes = quoted_fields(line);
        if nodes.len() < 2 {
            continue;
        }
        edges.push((module_path(&nodes[0]), module_path(&nodes[1])));
    }
    edges
}

/// The first two double-quoted fields of a DOT edge line are the two nodes.
fn quoted_fields(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '"' {
            continue;
        }
        let mut field = String::new();
        for c in chars.by_ref() {
            if c == '"' {
                break;
            }
            field.push(c);
        }
        out.push(field);
        if out.len() == 2 {
            break;
        }
    }
    out
}

/// `flowtilla_router::core::types` -> `core::types`; the crate root -> `crate`.
fn module_path(node: &str) -> String {
    if let Some(rest) = node.strip_prefix(PREFIX) {
        rest.to_string()
    } else if node == ROOT_NODE {
        "crate".to_string()
    } else {
        node.to_string()
    }
}

fn edge_is_allowed(to: &str, allowed: &[String]) -> bool {
    allowed
        .iter()
        .any(|entry| entry == "*" || to == entry || to.starts_with(&format!("{entry}::")))
}

#[test]
fn router_module_uses_are_within_the_allow_list() {
    common::assert_cargo_modules_present();
    let layers = allow_list();
    let mut violations = Vec::new();
    for (from, to) in use_edges() {
        match layers.get(&from) {
            None => violations.push(format!(
                "module `{from}` uses `{to}` but has no entry in tools/router-layers.toml"
            )),
            Some(allowed) if edge_is_allowed(&to, allowed) => {}
            Some(allowed) => violations.push(format!(
                "forbidden intra-crate use edge `{from}` -> `{to}` (allowed: {allowed:?}, see tools/router-layers.toml)"
            )),
        }
    }
    violations.sort();
    violations.dedup();
    assert!(
        violations.is_empty(),
        "flowtilla-router layering violations:\n{}",
        violations.join("\n")
    );
}
