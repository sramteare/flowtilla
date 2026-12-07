//! Router layering gate (plan §3, §7.4): the intra-crate `use` graph of
//! flowtilla-router must only contain the edges listed in
//! `tools/router-layers.toml`.
//!
//! Two sources of edges, both mapped to module -> module and checked:
//! - the cargo-modules `uses` graph, from
//!   `cargo modules dependencies --package flowtilla-router --lib \
//!     --no-externs --no-fns --no-types --no-traits`;
//! - a TEXT scan of each router module file for `crate::...` / `super::...`
//!   paths, because cargo-modules does not report `crate::x::Y` used only inside
//!   a function body or `impl crate::holds::H` once items are filtered out.
//!
//! The parser FAILS on any `->` line it cannot parse and asserts the expected
//! `owns` edges exist, so a cargo-modules format change cannot make the gate
//! pass silently on zero edges. If `cargo-modules` is missing the test FAILS
//! (with an install hint); it never silently skips. Runs in the `deps` step.

#![allow(clippy::unwrap_used, clippy::expect_used)]

// Shared with tests/cycles.rs; not everything in it is used by this target.
#[allow(dead_code)]
#[path = "common/mod.rs"]
mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::Command;

const CRATE: &str = "flowtilla-router";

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

fn src_dir() -> PathBuf {
    common::workspace_root().join("crates/flowtilla-router/src")
}

fn router_dot() -> String {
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
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn edge_is_allowed(to: &str, allowed: &[String]) -> bool {
    allowed
        .iter()
        .any(|entry| entry == "*" || to == entry || to.starts_with(&format!("{entry}::")))
}

/// Violations for `(from, to)` edges against `layers`. Edges out of the crate
/// root (`"crate"`, the composition root) are not constrained by the table.
fn violations_for(edges: &[(String, String)], layers: &BTreeMap<String, Vec<String>>) -> Vec<String> {
    let mut out = Vec::new();
    for (from, to) in edges {
        if from == "crate" {
            continue;
        }
        match layers.get(from) {
            None => out.push(format!(
                "module `{from}` uses `{to}` but has no entry in tools/router-layers.toml"
            )),
            Some(allowed) if edge_is_allowed(to, allowed) => {}
            Some(allowed) => out.push(format!(
                "forbidden intra-crate use edge `{from}` -> `{to}` (allowed: {allowed:?}, see tools/router-layers.toml)"
            )),
        }
    }
    out.sort();
    out.dedup();
    out
}

/// `Some(file)` for a crate-relative module path (`core` -> core/mod.rs or
/// core.rs; `core::types` -> core/types.rs).
fn module_file(module: &str) -> Option<PathBuf> {
    let rel = module.replace("::", "/");
    let base = src_dir();
    [base.join(format!("{rel}.rs")), base.join(&rel).join("mod.rs")]
        .into_iter()
        .find(|p| p.is_file())
}

/// Text-scan edges: for each module file, every `crate::`/`super::` path naming
/// another router module.
fn text_scan_edges(modules: &BTreeSet<String>) -> Vec<(String, String)> {
    let mut edges = Vec::new();
    for module in modules {
        if module == "crate" {
            continue;
        }
        let Some(path) = module_file(module) else { continue };
        let src = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
        let stripped = common::strip_comments_and_strings(&src);
        for referenced in common::referenced_modules(&stripped, module, modules) {
            edges.push((module.clone(), referenced));
        }
    }
    edges
}

#[test]
fn router_module_uses_are_within_the_allow_list() {
    common::assert_cargo_modules_present();
    let dot = router_dot();
    let edges = common::parse_edges(&dot).unwrap_or_else(|e| panic!("cargo-modules output unparsable: {e}"));
    let root = common::crate_root_node(&dot);
    let modules = common::module_set(&dot, &root);
    let uses = common::module_edges(&edges, "uses", &root, &modules);

    let mut all = uses.clone();
    all.extend(text_scan_edges(&modules));

    let violations = violations_for(&all, &allow_list());
    assert!(
        violations.is_empty(),
        "flowtilla-router layering violations:\n{}",
        violations.join("\n")
    );
}

#[test]
fn parser_sees_expected_owns_edges_for_router_modules() {
    common::assert_cargo_modules_present();
    let dot = router_dot();
    let edges = common::parse_edges(&dot).unwrap_or_else(|e| panic!("cargo-modules output unparsable: {e}"));
    let root = common::crate_root_node(&dot);
    let modules = common::module_set(&dot, &root);
    let owns: BTreeSet<(String, String)> = common::module_edges(&edges, "owns", &root, &modules)
        .into_iter()
        .collect();

    // Every non-root module must be `owns`-connected to its parent module; this
    // is what makes the gate fail loudly on a cargo-modules format change that
    // would otherwise yield zero edges.
    let mut missing = Vec::new();
    for module in &modules {
        if module == "crate" {
            continue;
        }
        let parent = common::parent_module(module).expect("non-root module has a parent");
        if !owns.contains(&(parent.clone(), module.clone())) {
            missing.push(format!("expected owns edge `{parent}` -> `{module}`"));
        }
    }
    assert!(!modules.is_empty(), "no router modules parsed");
    assert!(
        missing.is_empty(),
        "missing owns edges (parser/format change?):\n{}",
        missing.join("\n")
    );
}

// ---------------------------------------------------------- fixture tests ----

fn fixture_layers() -> BTreeMap<String, Vec<String>> {
    BTreeMap::from([("a".to_string(), vec!["b".to_string()]), ("b".to_string(), Vec::new())])
}

#[test]
fn fixture_disallowed_edge_is_caught() {
    // a -> b is allowed (a may use b); b -> a is not (b may use nothing).
    let edges = vec![("a".to_string(), "b".to_string()), ("b".to_string(), "a".to_string())];
    let violations = violations_for(&edges, &fixture_layers());
    assert_eq!(violations.len(), 1, "got {violations:?}");
    assert!(violations[0].contains("`b` -> `a`"), "{violations:?}");
}

#[test]
fn fixture_module_without_layer_entry_is_caught() {
    let edges = vec![("lonely".to_string(), "a".to_string())];
    let violations = violations_for(&edges, &fixture_layers());
    assert_eq!(violations.len(), 1, "got {violations:?}");
    assert!(violations[0].contains("no entry"), "{violations:?}");
}

#[test]
fn fixture_unparsable_line_is_an_error() {
    let dot = "digraph {\n  \"m::a\" -> \"m::b\" ; // no label\n}\n";
    assert!(
        common::parse_edges(dot).is_err(),
        "a `->` line with no label must error"
    );
}

#[test]
fn text_scan_finds_crate_and_super_and_strips_noise() {
    let modules: BTreeSet<String> = ["crate", "core", "core::state", "core::types", "holds"]
        .into_iter()
        .map(str::to_string)
        .collect();
    let src = "\
use crate::holds;
// crate::core is only a comment
/* crate::core and \"crate::core\" in a block comment */
fn f() {
    let _ = super::state;
    let _s = \"crate::holds in a string\";
    let _r = r#\"crate::holds in a raw string\"#;
}
";
    let stripped = common::strip_comments_and_strings(src);
    let refs = common::referenced_modules(&stripped, "core::types", &modules);
    // crate::holds -> holds; super::state (super = core) -> core::state.
    // The comment and both string literals must not count.
    assert!(refs.contains("holds"), "expected holds in {refs:?}");
    assert!(refs.contains("core::state"), "expected core::state in {refs:?}");
    assert!(
        !refs.contains("core"),
        "comment/string crate::core must be stripped: {refs:?}"
    );
    assert!(!refs.contains("core::types"), "self must be excluded: {refs:?}");
}
