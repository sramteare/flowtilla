//! Module-cycle gate (plan §7.11): the internal MODULE graph of every
//! `flowtilla-*` crate must be acyclic. Runs
//!
//! ```text
//! cargo modules dependencies --package CRATE --lib \
//!   --no-externs --no-fns --no-types --no-traits
//! ```
//!
//! maps every `uses` edge to module->module (the module containing each
//! endpoint), drops self-edges and runs a Tarjan SCC over the module graph; a
//! cycle of two or more modules FAILS, naming them.
//!
//! It deliberately does NOT use `cargo modules --acyclic`: that checks the ITEM
//! graph and ignores the `--no-*` filters, so it reports false cycles (`S` <->
//! `S::new`) and misses real module cycles made through `use` + fn signatures.
//!
//! The `cycles` step of `tools/check.sh` runs this test (see docs/checks.md). If
//! `cargo-modules` is missing the test FAILS (with an install hint); it never
//! silently skips. Set `FLOWTILLA_CYCLE_MANIFEST` (and optionally
//! `FLOWTILLA_CYCLE_NAME`) to scan one scratch crate instead of the workspace —
//! used to prove the gate.

#![allow(clippy::unwrap_used, clippy::expect_used)]

// Shared helpers are used by more than one test file; within this one some are
// unused, so dead_code is allowed for the module here.
#[allow(dead_code)]
#[path = "common/mod.rs"]
mod common;

use std::path::PathBuf;
use std::process::Command;

const MODULE_FILTERS: &[&str] = &["--no-externs", "--no-fns", "--no-types", "--no-traits"];

/// A crate to scan: a display name and the cargo-modules selector arguments.
struct Target {
    name: String,
    selector: Vec<String>,
}

fn targets() -> Vec<Target> {
    if let Ok(manifest) = std::env::var("FLOWTILLA_CYCLE_MANIFEST") {
        let name = std::env::var("FLOWTILLA_CYCLE_NAME").unwrap_or_else(|_| "scratch".to_string());
        return vec![Target {
            name,
            selector: vec!["--manifest-path".to_string(), manifest],
        }];
    }
    flowtilla_crates()
        .into_iter()
        .map(|name| Target {
            name: name.clone(),
            selector: vec!["--package".to_string(), name],
        })
        .collect()
}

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

fn crate_dot(target: &Target) -> String {
    let mut args = vec!["modules", "dependencies"];
    args.extend(target.selector.iter().map(String::as_str));
    args.push("--lib");
    // Every feature on: a feature-gated module (flowtilla-hw's `nvml`) is in
    // the graph only then (gate review D-M11 / R2).
    args.push("--all-features");
    args.extend(MODULE_FILTERS);
    let out = Command::new("cargo")
        .args(&args)
        .current_dir(common::workspace_root())
        .output()
        .unwrap_or_else(|e| panic!("cannot run cargo-modules for {}: {e}", target.name));
    assert!(
        out.status.success(),
        "cargo-modules failed for {}:\n{}",
        target.name,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// `Some(report)` when `dot` contains a cycle over two or more modules.
fn cycle_report(crate_name: &str, dot: &str) -> Option<String> {
    let edges =
        common::parse_edges(dot).unwrap_or_else(|e| panic!("cargo-modules output for {crate_name} unparsable: {e}"));
    let root = common::crate_root_node(dot);
    let modules = common::module_set(dot, &root);
    let uses = common::module_edges(&edges, "uses", &root, &modules);
    let cycles = common::graph_cycles(&uses);
    if cycles.is_empty() {
        return None;
    }
    Some(format!(
        "crate `{crate_name}` has module cycle(s): {}",
        cycles
            .iter()
            .map(|scc| scc.join(" <-> "))
            .collect::<Vec<_>>()
            .join("; ")
    ))
}

#[test]
fn no_flowtilla_crate_has_a_module_cycle() {
    common::assert_cargo_modules_present();
    let targets = targets();
    assert!(!targets.is_empty(), "no flowtilla-* crates found under crates/");
    let mut failures = Vec::new();
    for target in &targets {
        if let Some(report) = cycle_report(&target.name, &crate_dot(target)) {
            failures.push(report);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn the_gate_sees_every_flowtilla_crate() {
    // Guards against the filesystem walk silently matching nothing.
    let crates = flowtilla_crates();
    assert!(
        crates.iter().any(|c| c == "flowtilla-router"),
        "flowtilla-router must be among the checked crates, got {crates:?}"
    );
}

// ---------------------------------------------------------- fixture tests ----

// A minimal cargo-modules DOT with a 2-module cycle: `a` uses `b` and vice
// versa (exactly the `use crate::outcome::O` + fn-signature shape cargo-modules
// reports at module granularity).
const CYCLE_DOT: &str = r#"
digraph {
    "cyc" [label="crate|cyc"]; // "crate" node
    "cyc::a" [label="pub mod|cyc::a"]; // "mod" node
    "cyc::b" [label="pub mod|cyc::b"]; // "mod" node
    "cyc" -> "cyc::a" [label="owns"]; // "owns" edge
    "cyc" -> "cyc::b" [label="owns"]; // "owns" edge
    "cyc::a" -> "cyc::b" [label="uses"]; // "uses" edge
    "cyc::b" -> "cyc::a" [label="uses"]; // "uses" edge
}
"#;

// A DOT where a module only references itself (an inherent `impl S { fn new }`
// maps to a schema -> schema self-edge once items are filtered out): NOT a
// cycle.
const SELF_DOT: &str = r#"
digraph {
    "cfg" [label="crate|cfg"]; // "crate" node
    "cfg::schema" [label="pub mod|cfg::schema"]; // "mod" node
    "cfg::schema" -> "cfg::schema" [label="uses"]; // "uses" edge
}
"#;

fn cycles_of(dot: &str) -> Vec<Vec<String>> {
    let edges = common::parse_edges(dot).expect("fixture parses");
    let root = common::crate_root_node(dot);
    let modules = common::module_set(dot, &root);
    let uses = common::module_edges(&edges, "uses", &root, &modules);
    common::graph_cycles(&uses)
}

#[test]
fn a_two_module_cycle_in_dot_fails() {
    let cycles = cycles_of(CYCLE_DOT);
    assert_eq!(cycles, vec![vec!["a".to_string(), "b".to_string()]], "got {cycles:?}");
}

#[test]
fn a_self_edge_is_not_a_module_cycle() {
    let cycles = cycles_of(SELF_DOT);
    assert!(cycles.is_empty(), "a self-edge must not be a cycle, got {cycles:?}");
}

#[test]
fn no_uses_edges_is_not_a_cycle() {
    let dot = r#"
digraph {
    "cyc" [label="crate|cyc"]; // "crate" node
    "cyc::a" [label="pub mod|cyc::a"]; // "mod" node
    "cyc::b" [label="pub mod|cyc::b"]; // "mod" node
    "cyc" -> "cyc::a" [label="owns"]; // "owns" edge
    "cyc::a" -> "cyc::b" [label="owns"]; // "owns" edge
}
"#;
    let cycles = cycles_of(dot);
    assert!(cycles.is_empty(), "owns edges must not be cycles, got {cycles:?}");
}

#[test]
fn module_set_maps_items_to_their_module() {
    let dot = r#"
digraph {
    "cyc" [label="crate|cyc"]; // "crate" node
    "cyc::core" [label="pub mod|cyc::core"]; // "mod" node
    "cyc::core::types" [label="pub struct|cyc::core::types"]; // "struct" node
}
"#;
    let modules = common::module_set(dot, "cyc");
    assert_eq!(common::containing_module("cyc::core", "cyc", &modules), "core");
    assert_eq!(common::containing_module("cyc::core::types", "cyc", &modules), "core");
}

#[test]
fn unparsable_edge_line_is_reported() {
    let dot = "digraph {\n  \"a\" -> \"b\" ; // no label\n}\n";
    assert!(
        common::parse_edges(dot).is_err(),
        "an edge with no label must be an error"
    );
}

#[test]
fn env_scratch_override_is_honored() {
    // Documents the proof hook: when FLOWTILLA_CYCLE_MANIFEST is set, the gate
    // scans that one crate instead of enumerating the workspace.
    std::env::set_var("FLOWTILLA_CYCLE_MANIFEST", "/nope/Cargo.toml");
    std::env::set_var("FLOWTILLA_CYCLE_NAME", "scratch-one");
    let t = targets();
    std::env::remove_var("FLOWTILLA_CYCLE_MANIFEST");
    std::env::remove_var("FLOWTILLA_CYCLE_NAME");
    assert_eq!(t.len(), 1);
    assert_eq!(t[0].name, "scratch-one");
    assert_eq!(t[0].selector[0], "--manifest-path");
    assert_eq!(PathBuf::from(&t[0].selector[1]), PathBuf::from("/nope/Cargo.toml"));
}
