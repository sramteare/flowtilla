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
//!
//! A second gate lives here: `tools/router-layers.toml`'s ALLOWED graph must
//! itself be acyclic (see `allowed_edge_graph_has_no_cycle_outside_the_waivers`
//! below). The per-edge membership check above cannot see a cycle a table edit
//! adds. Set `FLOWTILLA_LAYERS_TOML` to a file of allowed edges to check that
//! table IN ADDITION to the real one (it can never replace it) — used to prove
//! the acyclicity gate on a planted copy.

#![allow(clippy::unwrap_used, clippy::expect_used)]

// Shared with tests/cycles.rs; not everything in it is used by this target.
#[allow(dead_code)]
#[path = "common/mod.rs"]
mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

const CRATE: &str = "flowtilla-router";
const LAYERS_TOML: &str = "tools/router-layers.toml";

#[derive(serde::Deserialize)]
struct Layers {
    layers: BTreeMap<String, Vec<String>>,
}

fn layers_path() -> PathBuf {
    common::workspace_root().join(LAYERS_TOML)
}

fn parse_layers(label: &str, text: &str) -> BTreeMap<String, Vec<String>> {
    toml::from_str::<Layers>(text)
        .unwrap_or_else(|e| panic!("cannot parse {label}: {e}"))
        .layers
}

/// Reads the table at `path` and parses it.
fn read_layers(path: &Path) -> BTreeMap<String, Vec<String>> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    parse_layers(&path.display().to_string(), &text)
}

fn allow_list() -> BTreeMap<String, Vec<String>> {
    read_layers(&layers_path())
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

// ------------------------------------- allowed-edge-graph acyclicity gate ----

/// The one known cycle of the allowed-edge graph, waived by naming its single
/// load-bearing edge: `schedule::fail -> schedule::swap` (`fail` reaches the
/// swap's opener `open_unload_of` for S1's graceful ends, and `swap` reaches
/// `fail`'s F1 transaction for its own refusal — the toml comment by
/// `schedule::fail` says so). Drop that edge and the graph has no cycle: the
/// other cycles of the same component (`fail -> swap -> vram -> fail`,
/// `fail -> swap -> placements -> fail`) all route through it too.
///
/// Tracked in `docs/followups.md` ("router-layers.toml: `schedule::fail ->
/// schedule::swap` (poolkill r2) closes a cycle with `swap -> schedule::fail`"):
/// the fix moves the op opener (`open_op`, `open_unload_of`, `opening_state`)
/// into a leaf `schedule::ops` that both reach, which deletes this edge. That
/// refactor then empties this list, and `stale_waiver_reports` fails on a waived
/// edge the table no longer contains, so a stale waiver cannot be left behind to
/// hide the next cycle.
const KNOWN_CYCLE_EDGES: [(&str, &str); 1] = [("schedule::fail", "schedule::swap")];

/// One edge of the allowed-edge graph: `(from, to)` as two crate-relative
/// module paths.
type LayerEdge = (String, String);

/// The directed graph the table allows, one edge per list entry.
///
/// Two deliberate non-expansions, both of which would otherwise make the gate
/// permanently red on a table that is fine:
/// - `"<m>"` is NOT expanded onto `"<m>::.."`: an entry allows the module and
///   its submodules, so expanding it adds a parent-to-child edge to every
///   module and turns every `"<child>" = ["<parent>"]` entry (e.g.
///   `"core::state" = ["core"]`) into a `core <-> core::state` cycle. Parent to
///   child is containment, not a layer edge; the code graph the prefix really
///   permits is checked for cycles by `tests/cycles.rs`.
/// - `"*"` IS expanded onto every module node of the table, except onto the
///   modules whose own entry list is `"*"` (the declared hubs: `actor` and its
///   submodules, and `core::dispatch`). Expanding the hubs onto each other would
///   make `actor` and `core::dispatch` mutually reachable by definition — a
///   cycle made of nothing but wildcards, with no concrete edge to point at.
fn allowed_edges(layers: &BTreeMap<String, Vec<String>>) -> Vec<LayerEdge> {
    let hubs: BTreeSet<&str> = layers
        .iter()
        .filter(|(_, allowed)| allowed.iter().any(|entry| entry == "*"))
        .map(|(module, _)| module.as_str())
        .collect();
    let mut nodes: BTreeSet<&str> = layers.keys().map(String::as_str).collect();
    for allowed in layers.values() {
        for entry in allowed {
            if entry != "*" {
                nodes.insert(entry);
            }
        }
    }
    let mut edges = Vec::new();
    for (from, allowed) in layers {
        for entry in allowed {
            if entry != "*" {
                if entry != from {
                    edges.push((from.clone(), entry.clone()));
                }
                continue;
            }
            for to in &nodes {
                if *to != from.as_str() && !hubs.contains(to) {
                    edges.push((from.clone(), (*to).to_string()));
                }
            }
        }
    }
    edges
}

/// `(label, text)` for every table the acyclicity gate checks: always
/// `tools/router-layers.toml`, plus the file `FLOWTILLA_LAYERS_TOML` names
/// (relative to the workspace root) when that variable is set. The variable only
/// ever ADDS a table to check — the real one is always checked — so it cannot
/// weaken the gate, and `tools/check.sh` needs no unset for it.
fn toml_sources() -> Vec<(String, String)> {
    let real = layers_path();
    let mut sources = vec![(
        LAYERS_TOML.to_string(),
        std::fs::read_to_string(&real).unwrap_or_else(|e| panic!("cannot read {}: {e}", real.display())),
    )];
    if let Ok(extra) = std::env::var("FLOWTILLA_LAYERS_TOML") {
        let path = common::workspace_root().join(&extra);
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("cannot read FLOWTILLA_LAYERS_TOML target {}: {e}", path.display()));
        sources.push((extra, text));
    }
    sources
}

/// `["a", "b", "a"]` -> `` `a` -> `b` -> `a` ``.
fn render_path(path: &[String]) -> String {
    path.iter()
        .map(|module| format!("`{module}`"))
        .collect::<Vec<_>>()
        .join(" -> ")
}

/// One line per cycle of `layers`' allowed graph that uses NO edge of `waived`,
/// naming the cycle's path and the modules of its component. Dropping the waived
/// edges before the search is what "uses no waived edge" means: a cycle survives
/// exactly when it exists without them.
fn unwaived_cycle_reports(layers: &BTreeMap<String, Vec<String>>, waived: &[(&str, &str)]) -> Vec<String> {
    let kept: Vec<LayerEdge> = allowed_edges(layers)
        .into_iter()
        .filter(|(from, to)| !waived.iter().any(|(w_from, w_to)| w_from == from && w_to == to))
        .collect();
    common::graph_cycles(&kept)
        .into_iter()
        .map(|component| {
            let inside: Vec<LayerEdge> = kept
                .iter()
                .filter(|(from, to)| component.contains(from) && component.contains(to))
                .cloned()
                .collect();
            let path = common::graph_shortest_cycle(&inside).unwrap_or_else(|| {
                panic!("a component of two or more modules always has a cycle, found none in {component:?}")
            });
            format!("cycle {} (component: {})", render_path(&path), component.join(", "))
        })
        .collect()
}

/// One line per waived edge the table no longer contains: the refactor that
/// removes the edge must empty `KNOWN_CYCLE_EDGES` (docs/followups.md), and a
/// waiver that outlives its edge would silently hide the next cycle.
fn stale_waiver_reports(layers: &BTreeMap<String, Vec<String>>, waived: &[(&str, &str)]) -> Vec<String> {
    let edges = allowed_edges(layers);
    waived
        .iter()
        .filter(|(w_from, w_to)| {
            !edges
                .iter()
                .any(|(from, to)| from == w_from && to == w_to)
        })
        .map(|(w_from, w_to)| {
            format!(
                "waived edge `{w_from}` -> `{w_to}` is not in the table any more: empty KNOWN_CYCLE_EDGES in tests/layers.rs (docs/followups.md)"
            )
        })
        .collect()
}

#[test]
fn allowed_edge_graph_has_no_cycle_outside_the_waivers() {
    // The membership gate above only asks "is this real edge in the table?", so
    // a table edit that CLOSES A CYCLE passes it: `schedule::fail ->
    // schedule::swap` landed next to `schedule::swap -> schedule::fail` and
    // nothing caught it (see the comment by `schedule::fail` in the toml and the
    // entry in docs/followups.md). So the ALLOWED graph is checked for cycles
    // here: any cycle that does not use a waived edge fails, printing its path.
    let mut failures = Vec::new();
    for (label, text) in toml_sources() {
        let layers = parse_layers(&label, &text);
        let mut reports = unwaived_cycle_reports(&layers, &KNOWN_CYCLE_EDGES);
        reports.extend(stale_waiver_reports(&layers, &KNOWN_CYCLE_EDGES));
        if !reports.is_empty() {
            failures.push(format!("{label}:\n{}", reports.join("\n")));
        }
    }
    assert!(
        failures.is_empty(),
        "the allowed-edge graph of tools/router-layers.toml must be acyclic apart from the edge(s) waived in KNOWN_CYCLE_EDGES:\n{}",
        failures.join("\n")
    );
}

#[test]
fn the_waived_edge_is_a_real_cycle_of_the_table() {
    // The other side of the waiver: with the list emptied the real table must
    // FAIL, and what fails must be the fail/swap cycle. Proves the waiver is
    // load-bearing and describes a cycle that is still there (once the
    // refactor removes it, this test and `stale_waiver_reports` both say so).
    let layers = read_layers(&layers_path());
    let reports = unwaived_cycle_reports(&layers, &[]);
    assert_eq!(
        reports.len(),
        1,
        "expected exactly one cycle with no waivers, got {reports:?}"
    );
    assert!(
        reports[0].contains("schedule::fail") && reports[0].contains("schedule::swap"),
        "the cycle must be the known fail/swap one, got {reports:?}"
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

// --------------------------- allowed-graph acyclicity fixture tests ---- ----

fn fixture(text: &str) -> BTreeMap<String, Vec<String>> {
    parse_layers("fixture", text)
}

#[test]
fn fixture_allowed_cycle_without_a_waiver_is_caught_with_its_path() {
    let layers = fixture("[layers]\na = [\"b\"]\nb = [\"c\"]\nc = [\"a\"]\n");
    let reports = unwaived_cycle_reports(&layers, &[]);
    assert_eq!(reports.len(), 1, "got {reports:?}");
    assert!(
        reports[0].contains("`a` -> `b` -> `c` -> `a`"),
        "the report must name the cycle's path, got {}",
        reports[0]
    );
    assert!(reports[0].contains("component: a, b, c"), "got {}", reports[0]);
}

#[test]
fn fixture_waiving_one_edge_of_a_cycle_silences_that_cycle() {
    let layers = fixture("[layers]\na = [\"b\"]\nb = [\"c\"]\nc = [\"a\"]\n");
    // Any single edge of the cycle is enough to break it.
    assert!(
        unwaived_cycle_reports(&layers, &[("c", "a")]).is_empty(),
        "the waived edge must break the cycle"
    );
    assert!(
        unwaived_cycle_reports(&layers, &[("a", "b")]).is_empty(),
        "the waived edge must break the cycle"
    );
    // A waiver naming an edge that is not in the cycle waives nothing.
    let reports = unwaived_cycle_reports(&layers, &[("b", "a")]);
    assert_eq!(
        reports.len(),
        1,
        "an unused waiver must not silence the cycle, got {reports:?}"
    );
}

#[test]
fn fixture_cycle_that_avoids_the_waived_edge_still_fails() {
    // Two independent 2-cycles; only `x <-> y` is waived, so `a <-> b` must
    // still fail and be named.
    let layers = fixture("[layers]\na = [\"b\"]\nb = [\"a\"]\nx = [\"y\"]\ny = [\"x\"]\n");
    let reports = unwaived_cycle_reports(&layers, &[("x", "y")]);
    assert_eq!(reports.len(), 1, "got {reports:?}");
    assert!(reports[0].contains("`a` -> `b` -> `a`"), "got {}", reports[0]);
    assert!(
        !reports[0].contains("`x`") && !reports[0].contains("component: x, y"),
        "the waived cycle must not be reported, got {}",
        reports[0]
    );
}

#[test]
fn fixture_planted_edge_that_closes_a_cycle_is_caught() {
    // The proof hook on a string: an acyclic table stays green, and one planted
    // entry that closes a cycle over the hub chain is named.
    let base = "[layers]\ncore = [\"core\", \"bounds\"]\nbounds = []\ndriver = [\"core\"]\nschedule = [\"core\"]\n";
    assert!(
        unwaived_cycle_reports(&fixture(base), &[]).is_empty(),
        "the base table is acyclic"
    );
    let planted = base.replace("bounds = []", "bounds = [\"driver\"]");
    let reports = unwaived_cycle_reports(&fixture(&planted), &[("schedule::fail", "schedule::swap")]);
    assert_eq!(reports.len(), 1, "the planted edge closes a cycle, got {reports:?}");
    assert!(
        reports[0].contains("`bounds` -> `driver` -> `core` -> `bounds`"),
        "got {}",
        reports[0]
    );
}

#[test]
fn fixture_wildcard_hubs_reach_everything_but_form_no_cycle() {
    // `*` expands onto every module of the table (so a real cycle through a hub
    // is visible) except onto the `*` modules themselves, which otherwise reach
    // each other by definition.
    let layers = fixture(
        "[layers]\nactor = [\"*\"]\n\"actor::handles\" = [\"*\"]\n\"core::dispatch\" = [\"*\"]\ncore = [\"core\", \"bounds\"]\nbounds = []\nschedule = [\"core\"]\nswap = [\"core\"]\n",
    );
    let edges = allowed_edges(&layers);
    assert!(
        edges.contains(&("actor".to_string(), "core".to_string())),
        "`*` must expand to a concrete edge, got {edges:?}"
    );
    assert!(
        !edges
            .iter()
            .any(|(_, to)| to == "actor" || to == "core::dispatch" || to == "actor::handles"),
        "a `*` hub may not be a `*` target (that is a cycle with no edge in it), got {edges:?}"
    );
    assert!(
        unwaived_cycle_reports(&layers, &[]).is_empty(),
        "got {:?}",
        unwaived_cycle_reports(&layers, &[])
    );
}

#[test]
fn fixture_prefix_entry_is_not_expanded_onto_submodules() {
    // `"core"` allows `core` and `core::*`, so expanding the prefix onto the
    // children would call every `"<child>" = ["core"]` entry a cycle.
    let layers = fixture("[layers]\ncore = [\"core\", \"bounds\"]\nbounds = []\n\"core::state\" = [\"core\"]\n\"core::types\" = [\"core\", \"bounds\"]\n");
    let edges = allowed_edges(&layers);
    assert!(
        !edges.contains(&("core".to_string(), "core::state".to_string())),
        "got {edges:?}"
    );
    assert!(
        unwaived_cycle_reports(&layers, &[]).is_empty(),
        "got {:?}",
        unwaived_cycle_reports(&layers, &[])
    );
}

#[test]
fn fixture_stale_waiver_is_caught() {
    let with_edge =
        fixture("[layers]\n\"schedule::fail\" = [\"schedule::swap\"]\n\"schedule::swap\" = [\"schedule::fail\"]\n");
    assert!(
        stale_waiver_reports(&with_edge, &KNOWN_CYCLE_EDGES).is_empty(),
        "the waiver matches the table"
    );
    let gone = fixture("[layers]\n\"schedule::fail\" = [\"core\"]\n\"schedule::swap\" = [\"schedule::fail\"]\n");
    let reports = stale_waiver_reports(&gone, &KNOWN_CYCLE_EDGES);
    assert_eq!(
        reports.len(),
        1,
        "the waiver must be reported as stale, got {reports:?}"
    );
    assert!(
        reports[0].contains("KNOWN_CYCLE_EDGES"),
        "the fix must be named, got {}",
        reports[0]
    );
    assert!(
        reports[0].contains("docs/followups.md"),
        "the tracker must be named, got {}",
        reports[0]
    );
}

#[test]
fn shortest_cycle_prefers_the_two_module_cycle_and_ignores_self_edges() {
    let dot_like = vec![
        ("a".to_string(), "a".to_string()),
        ("a".to_string(), "b".to_string()),
        ("b".to_string(), "c".to_string()),
        ("c".to_string(), "a".to_string()),
        ("b".to_string(), "a".to_string()),
    ];
    assert_eq!(
        common::graph_shortest_cycle(&dot_like),
        Some(vec!["a".to_string(), "b".to_string(), "a".to_string()]),
        "the 2-cycle must win over the 3-cycle and a self-edge is not a cycle"
    );
    let acyclic = vec![("a".to_string(), "b".to_string()), ("b".to_string(), "c".to_string())];
    assert_eq!(common::graph_shortest_cycle(&acyclic), None, "a tree has no cycle");
}
