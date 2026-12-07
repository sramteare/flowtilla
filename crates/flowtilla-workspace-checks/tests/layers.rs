//! Intra-crate layering gates (plan §3, §7.4, §6 C5, §7.16): the `use` graph of
//! each gated crate (`flowtilla-router`, `flowtilla-api`, `flowtilla-server` -
//! see `GATES`) must only contain the edges listed in its table
//! (`tools/router-layers.toml`, `tools/api-layers.toml`,
//! `tools/server-layers.toml`). One set of checks, run once per gate; the
//! router's behaviour is unchanged and the api and server tables must be acyclic
//! with no waivers.
//!
//! Two sources of edges per crate, both mapped to module -> module and checked:
//! - the cargo-modules `uses` graph, from
//!   `cargo modules dependencies --package <crate> --lib \
//!     --no-externs --no-fns --no-types --no-traits`;
//! - a TEXT scan of each module file for `crate::...` / `super::...`
//!   paths, because cargo-modules does not report `crate::x::Y` used only inside
//!   a function body or `impl crate::holds::H` once items are filtered out.
//!
//! The parser FAILS on any `->` line it cannot parse and asserts the expected
//! `owns` edges exist for every gated crate, so a cargo-modules format change
//! cannot make the gate pass silently on zero edges. If `cargo-modules` is
//! missing the test FAILS (with an install hint); it never silently skips. Runs
//! in the `deps` step.
//!
//! A second gate lives here: each table's ALLOWED graph must itself be acyclic
//! (see `allowed_edge_graph_has_no_cycle_outside_the_waivers` below). The
//! per-edge membership check above cannot see a cycle a table edit adds. Set
//! `FLOWTILLA_LAYERS_TOML` to a file of allowed edges to check that table IN
//! ADDITION to the real router one (it can never replace it) — used to prove the
//! acyclicity gate on a planted copy.

#![allow(clippy::unwrap_used, clippy::expect_used)]

// Shared with tests/cycles.rs; not everything in it is used by this target.
#[allow(dead_code)]
#[path = "common/mod.rs"]
mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

/// One layering gate: a crate, the table of allowed intra-crate edges for it,
/// the cycle waivers that table's allowed-edge graph needs, and whether a module
/// may reach its own CONTAINING module. `waivers` is empty for a crate whose
/// table must be fully acyclic (`flowtilla-api`, `flowtilla-server`); the router
/// keeps its one known waiver (C5, plan §6 C5, §7.16). The SAME checks run for
/// every gate in `GATES`.
///
/// `allow_ancestor` is `true` for `flowtilla-api` and `flowtilla-server`, whose
/// handlers/helpers share state that lives in their CONTAINING module (a server
/// handler reads the `Shared` handle and the model-name helpers in the `routes`
/// root, and the root is `super` of the handler). An edge to a strict ancestor
/// (a module that contains you) is navigation up your own module path, not a
/// layer edge; it is allowed without a table entry. This is the same containment
/// reasoning the acyclicity gate uses when it refuses to expand a `"<parent>"`
/// entry onto `"<parent>::<child>"`. Reaching a SIBLING (e.g. one handler
/// reaching another, or a helper reaching a handler) is NOT an ancestor edge and
/// still needs an explicit entry, so the direction rule holds.
///
/// `allow_ancestor` is `false` for the router: the router deliberately forbids a
/// submodule backing up into its root (the `tools/router-layers.toml` comments
/// say so), and none of its modules reach an ancestor today, so the flag is
/// `false` and the router's strict membership check is unchanged.
struct Gate {
    krate: &'static str,
    toml: &'static str,
    waivers: &'static [(&'static str, &'static str)],
    allow_ancestor: bool,
}

/// The router crate, named by the tests that stay router-specific (the
/// load-bearing-waiver proof and the `FLOWTILLA_LAYERS_TOML` planted-copy hook).
const ROUTER_CRATE: &str = "flowtilla-router";

/// The three crates the layering gate covers: the router (its behaviour is
/// unchanged by C5) and, added by C5, the api and server. `tools/check.sh`'s
/// `deps` step runs every gate.
const GATES: [Gate; 3] = [
    Gate {
        krate: "flowtilla-router",
        toml: "tools/router-layers.toml",
        waivers: &KNOWN_CYCLE_EDGES,
        allow_ancestor: false,
    },
    Gate {
        krate: "flowtilla-api",
        toml: "tools/api-layers.toml",
        waivers: &[],
        allow_ancestor: true,
    },
    Gate {
        krate: "flowtilla-server",
        toml: "tools/server-layers.toml",
        waivers: &[],
        allow_ancestor: true,
    },
];

#[derive(serde::Deserialize)]
struct Layers {
    layers: BTreeMap<String, Vec<String>>,
}

fn layers_path_for(gate: &Gate) -> PathBuf {
    common::workspace_root().join(gate.toml)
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

/// A short name for a gate's table used inside violation messages.
fn gate_label(gate: &Gate) -> String {
    format!("{} ({})", gate.toml, gate.krate)
}

fn src_dir_for(krate: &str) -> PathBuf {
    common::workspace_root().join(format!("crates/{krate}/src"))
}

fn crate_dot(krate: &str) -> String {
    let out = Command::new("cargo")
        .args([
            "modules",
            "dependencies",
            "--package",
            krate,
            "--lib",
            // Every feature on, so a feature-gated module is in the graph
            // (gate review D-M11 / R2).
            "--all-features",
            "--no-externs",
            "--no-fns",
            "--no-types",
            "--no-traits",
        ])
        .current_dir(common::workspace_root())
        .output()
        .unwrap_or_else(|e| panic!("cannot run cargo-modules for {krate}: {e}"));
    assert!(
        out.status.success(),
        "cargo-modules failed for {krate}:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn edge_is_allowed(to: &str, allowed: &[String]) -> bool {
    allowed
        .iter()
        .any(|entry| entry == "*" || to == entry || to.starts_with(&format!("{entry}::")))
}

/// Violations for `(from, to)` edges against `layers`; `label` names the table
/// in the message. Edges out of the crate root (`"crate"`, the composition root)
/// are not constrained by the table. When `allow_ancestor` is set, an edge to a
/// strict ancestor (a module that contains `from`) is navigation up your own
/// module path and is not a layer edge (see `Gate::allow_ancestor`).
fn violations_for(
    edges: &[(String, String)],
    layers: &BTreeMap<String, Vec<String>>,
    label: &str,
    allow_ancestor: bool,
) -> Vec<String> {
    let mut out = Vec::new();
    for (from, to) in edges {
        if from == "crate" {
            continue;
        }
        if allow_ancestor && from.starts_with(&format!("{to}::")) {
            continue;
        }
        match layers.get(from) {
            None => out.push(format!("module `{from}` uses `{to}` but has no entry in {label}")),
            Some(allowed) if edge_is_allowed(to, allowed) => {}
            Some(allowed) => out.push(format!(
                "forbidden intra-crate use edge `{from}` -> `{to}` (allowed: {allowed:?}, see {label})"
            )),
        }
    }
    out.sort();
    out.dedup();
    out
}

/// `Some(file)` for a crate-relative module path (`core` -> core/mod.rs or
/// core.rs; `core::types` -> core/types.rs), rooted at `src_dir`.
fn module_file(src_dir: &Path, module: &str) -> Option<PathBuf> {
    let rel = module.replace("::", "/");
    [src_dir.join(format!("{rel}.rs")), src_dir.join(&rel).join("mod.rs")]
        .into_iter()
        .find(|p| p.is_file())
}

/// Where a module's text stands, for the text scan (gate review D-M11): the
/// scan must see every module of the graph, and must FAIL on a module it
/// cannot place, instead of skipping it silently.
enum ModuleSource {
    /// A real file: the conventional `<m>.rs` / `<m>/mod.rs`, or the file a
    /// `#[path = "..."]` on the module's declaration names (resolved relative
    /// to the directory of the file declaring it).
    File(PathBuf),
    /// An inline `mod x { .. }` in its parent's file: it has no file of its
    /// own, and the parent file's scan reads its text (edges of the inline
    /// body are recorded for the parent module).
    Inline,
    /// Neither: no conventional file, no `#[path]` file that exists, no inline
    /// declaration. The scan fails on it.
    Unknown,
}

/// The file of `module`, resolved beyond the conventional paths: a
/// `#[path = "..."] mod <name>;` declaration in the parent's file wins over
/// the conventional location's absence, and an inline `mod <name> { .. }`
/// declaration marks the module as parent-covered.
fn module_source(src_dir: &Path, module: &str) -> ModuleSource {
    if let Some(path) = module_file(src_dir, module) {
        return ModuleSource::File(path);
    }
    let name = module.rsplit("::").next().unwrap_or(module);
    // The declaration stands in the parent's file; a top-level module's stands
    // in the crate root's file.
    let parent = common::parent_module(module).expect("a non-root module has a parent");
    let parent_file = if parent == "crate" {
        src_dir.join("lib.rs")
    } else {
        match module_file(src_dir, &parent) {
            Some(file) => file,
            // The parent itself has no file to declare in: nothing to resolve
            // against, and the scan must not guess.
            None => return ModuleSource::Unknown,
        }
    };
    let Ok(text) = std::fs::read_to_string(&parent_file) else {
        return ModuleSource::Unknown;
    };
    let stripped = common::strip_comments_and_strings(&text);
    // The attribute's VALUE is a string literal, which the full strip blanks
    // (`#[path = "x.rs"]` reads `#[path = ]` there - gate review R1): it is
    // read on the comments-only text, and only for a declaration the full
    // strip still shows (a `mod <name>;` inside a string declares nothing).
    let declared = !mod_keywords(&stripped.chars().collect::<Vec<_>>(), name).is_empty();
    let attr = if declared {
        path_attr_of_mod(&common::strip_comments(&text), name)
    } else {
        None
    };
    if let Some(rel) = attr {
        let resolved = parent_file.parent().expect("a file's directory has a parent").join(rel);
        if resolved.is_file() {
            return ModuleSource::File(resolved);
        }
    }
    if declares_inline_mod(&stripped, name) {
        return ModuleSource::Inline;
    }
    ModuleSource::Unknown
}

/// The two forms of a module declaration: `mod <name>;` (a file) and
/// `mod <name> { .. }` (inline).
#[derive(Clone, Copy, PartialEq, Eq)]
enum ModForm {
    File,
    Inline,
}

/// The `#[path = "..."]` value of the `mod <name>` declaration in `text`, if
/// one stands right above it (other attributes and blank lines in between are
/// skipped). `text` is the comments-only text (`common::strip_comments`), so
/// the attribute's string value is still there and a `mod <name>` in a comment
/// never resolves a module; the caller checks the declaration on the fully
/// stripped text first.
fn path_attr_of_mod(text: &str, name: &str) -> Option<String> {
    let chars: Vec<char> = text.chars().collect();
    for kw in mod_keywords(&chars, name) {
        if let Some(value) = path_attr_above(&chars, kw) {
            return Some(value);
        }
    }
    None
}

/// `true` when `text` declares `mod <name> { .. }` inline (a `{` after the
/// name, not a `;`).
fn declares_inline_mod(text: &str, name: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    mod_keywords(&chars, name)
        .iter()
        .any(|&kw| mod_decl_form(&chars, kw, name) == Some(ModForm::Inline))
}

/// The positions of the `mod` keywords of a declaration naming `name`, in
/// either form (visibility prefixes allowed).
fn mod_keywords(chars: &[char], name: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == 'm' && is_mod_keyword(chars, i) && mod_decl_form(chars, i, name).is_some() {
            out.push(i);
        }
        i += 1;
    }
    out
}

/// `true` at `i` for the standalone word `mod` (not `mode`, not `xmod`).
fn is_mod_keyword(chars: &[char], i: usize) -> bool {
    if chars[i..].get(0..3) != Some(&['m', 'o', 'd'][..]) {
        return false;
    }
    let before_ok = i == 0 || !(chars[i - 1].is_alphanumeric() || chars[i - 1] == '_');
    let after = chars.get(i + 3).copied();
    let after_ok = after.is_none_or(|c| !(c.is_alphanumeric() || c == '_'));
    before_ok && after_ok
}

/// The form of the declaration whose `mod` keyword is at `kw`: `Some(File)`
/// for `mod <name>;`, `Some(Inline)` for `mod <name> { .. }`, `None` when the
/// declaration does not name `name` or is malformed. Visibility (`pub`,
/// `pub(...)`, `crate`, ...) between `mod` and the name is skipped.
fn mod_decl_form(chars: &[char], kw: usize, name: &str) -> Option<ModForm> {
    let is_ident = |c: char| c.is_alphanumeric() || c == '_';
    let mut i = kw + 3;
    loop {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        let s = i;
        while i < chars.len() && is_ident(chars[i]) {
            i += 1;
        }
        if i == s {
            return None;
        }
        let word: String = chars[s..i].iter().collect();
        if word == "pub" || word == "crate" || word == "in" || word == "extern" {
            // A visibility keyword: `pub`, `pub(...)`, ... - skip it and loop.
            while i < chars.len() && chars[i].is_whitespace() {
                i += 1;
            }
            if chars.get(i) == Some(&'(') {
                let mut depth = 0usize;
                while i < chars.len() {
                    if chars[i] == '(' {
                        depth += 1;
                    } else if chars[i] == ')' {
                        depth -= 1;
                        if depth == 0 {
                            i += 1;
                            break;
                        }
                    }
                    i += 1;
                }
            }
            continue;
        }
        // This ident is the module name: it must be `name`, and a `;` (the
        // file form) or `{` (the inline form) must follow it.
        if word != name {
            return None;
        }
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        return match chars.get(i) {
            Some(';') => Some(ModForm::File),
            Some('{') => Some(ModForm::Inline),
            _ => None,
        };
    }
}

/// The `#[path = "..."]` attribute value standing directly above the `mod`
/// keyword at `i`: blank lines and other `#[...]` attributes in between are
/// skipped; the first `#[path = "..."]` found wins.
fn path_attr_above(chars: &[char], mut i: usize) -> Option<String> {
    while i > 0 {
        i -= 1;
        let c = chars[i];
        if c.is_whitespace() {
            continue;
        }
        if c == ']' {
            // The end of an attribute: find its `[` (nested brackets balance).
            let mut depth = 1usize;
            let mut j = i;
            while j > 0 {
                j -= 1;
                if chars[j] == ']' {
                    depth += 1;
                } else if chars[j] == '[' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
            }
            if depth != 0 {
                return None;
            }
            // The attribute starts at its `#`, one before the `[` (an outer
            // attribute `#[..]`; the walk used to stop at the `[`, so the
            // `#[` prefix never matched and the next step back hit the `#`).
            if j == 0 || chars[j - 1] != '#' {
                return None;
            }
            let hash = j - 1;
            // hash..=i is the attribute; a `#[path = "..."]` has `path` then
            // `=` then a quoted string.
            if let Some(value) = path_attr_value(&chars[hash..=i]) {
                return Some(value);
            }
            i = hash;
            continue;
        }
        // Any other char (a `]`-less attribute tail, code): no attribute here.
        return None;
    }
    None
}

/// The string of a `#[path = "..."]` attribute, or `None` when the attribute
/// is not a `path` one.
fn path_attr_value(attr: &[char]) -> Option<String> {
    let text: String = attr.iter().collect();
    let trimmed = text.trim();
    let inner = trimmed.strip_prefix("#[")?.strip_suffix(']')?;
    let mut parts = inner.splitn(2, '=');
    let key = parts.next()?.trim();
    let value = parts.next()?.trim();
    if key != "path" {
        return None;
    }
    let value = value.strip_prefix('"')?.strip_suffix('"')?;
    if value.is_empty() || value.contains('"') {
        return None;
    }
    Some(value.to_string())
}

/// Text-scan edges: for each module file, every `crate::`/`super::` path naming
/// another module of the crate rooted at `src_dir`.
///
/// Every module of `modules` must be placeable: a module with no file, no
/// `#[path]` file and no inline declaration FAILS the scan (gate review
/// D-M11) - it is never skipped silently. An inline `mod x { .. }` is covered
/// by its parent's file, which this scan reads as the parent.
fn text_scan_edges(src_dir: &Path, modules: &BTreeSet<String>) -> Vec<(String, String)> {
    let mut edges = Vec::new();
    for module in modules {
        if module == "crate" {
            // The crate root's own uses are not layered (it is the hub), but an
            // inline module it declares is a module of the graph like any
            // other, and only this file holds its text.
            if let Ok(src) = std::fs::read_to_string(src_dir.join("lib.rs")) {
                let stripped = common::strip_comments_and_strings(&src);
                for (owner, text) in inline_parts(&stripped, "crate", modules) {
                    if owner != "crate" {
                        for referenced in common::referenced_modules(&text, &owner, modules) {
                            edges.push((owner.clone(), referenced));
                        }
                    }
                }
            }
            continue;
        }
        let path = match module_source(src_dir, module) {
            ModuleSource::File(path) => path,
            ModuleSource::Inline => continue,
            ModuleSource::Unknown => {
                let rel = module.replace("::", "/");
                panic!(
                    "cannot locate file for module `{module}`: no {rel}.rs, no {rel}/mod.rs, \
                     no #[path] attribute naming an existing file, and no inline `mod {rel} {{ .. }}` \
                     declaration in its parent's file"
                );
            }
        };
        let src = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
        let stripped = common::strip_comments_and_strings(&src);
        for (owner, text) in inline_parts(&stripped, module, modules) {
            for referenced in common::referenced_modules(&text, &owner, modules) {
                edges.push((owner.clone(), referenced));
            }
        }
    }
    edges
}

/// The text of `module`'s file split by inline module: each `mod x { .. }` body
/// whose module `<module>::x` is in the graph is its own part, owned by that
/// module (recursively), so a `super::` inside it resolves from `<module>::x`
/// and its edges are that module's (gate review R2: the whole file used to be
/// read as `module`, so `super::` inside an inline body resolved one level too
/// high). An inline body that is not a graph module (a `#[cfg(test)] mod
/// tests`) stays `module`'s, as before. The outer part keeps every line break,
/// with the inline bodies blanked.
fn inline_parts(stripped: &str, module: &str, modules: &BTreeSet<String>) -> Vec<(String, String)> {
    let chars: Vec<char> = stripped.chars().collect();
    let mut outer = chars.clone();
    let mut parts = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == 'm' && is_mod_keyword(&chars, i) {
            let mut j = i + 3;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            let name_start = j;
            while j < chars.len() && (chars[j].is_alphanumeric() || chars[j] == '_') {
                j += 1;
            }
            let name: String = chars[name_start..j].iter().collect();
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            if !name.is_empty() && chars.get(j) == Some(&'{') {
                let open = j;
                let mut depth = 0usize;
                let mut k = open;
                while k < chars.len() {
                    match chars[k] {
                        '{' => depth += 1,
                        '}' => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        _ => {}
                    }
                    k += 1;
                }
                let close = k.min(chars.len());
                let inner: String = chars[open + 1..close].iter().collect();
                for c in &mut outer[open + 1..close] {
                    if *c != '\n' {
                        *c = ' ';
                    }
                }
                let child = if module == "crate" {
                    name
                } else {
                    format!("{module}::{name}")
                };
                if modules.contains(&child) {
                    parts.extend(inline_parts(&inner, &child, modules));
                } else {
                    parts.push((module.to_string(), inner));
                }
                i = close + 1;
                continue;
            }
        }
        i += 1;
    }
    parts.push((module.to_string(), outer.into_iter().collect()));
    parts
}

/// The combined (cargo-modules `uses` + text-scan) module->module edge set for a
/// gate, mapped to crate-relative module paths.
fn gate_edges(gate: &Gate) -> Vec<(String, String)> {
    let dot = crate_dot(gate.krate);
    let edges = common::parse_edges(&dot).unwrap_or_else(|e| panic!("cargo-modules output unparsable: {e}"));
    let root = common::crate_root_node(&dot);
    let modules = common::module_set(&dot, &root);
    let mut all = common::module_edges(&edges, "uses", &root, &modules);
    all.extend(text_scan_edges(&src_dir_for(gate.krate), &modules));
    all
}

#[test]
fn module_uses_are_within_the_allow_list() {
    common::assert_cargo_modules_present();
    let mut failures = Vec::new();
    for gate in GATES {
        let all = gate_edges(&gate);
        let violations = violations_for(
            &all,
            &read_layers(&layers_path_for(&gate)),
            &gate_label(&gate),
            gate.allow_ancestor,
        );
        if !violations.is_empty() {
            failures.push(format!(
                "{} layering violations:\n{}",
                gate.krate,
                violations.join("\n")
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
fn parser_sees_expected_owns_edges_for_gated_crates() {
    common::assert_cargo_modules_present();
    let mut failures = Vec::new();
    for gate in GATES {
        let dot = crate_dot(gate.krate);
        let edges = common::parse_edges(&dot).unwrap_or_else(|e| panic!("cargo-modules output unparsable: {e}"));
        let root = common::crate_root_node(&dot);
        let modules = common::module_set(&dot, &root);
        let owns: BTreeSet<(String, String)> = common::module_edges(&edges, "owns", &root, &modules)
            .into_iter()
            .collect();

        // Every non-root module must be `owns`-connected to its parent module;
        // this is what makes the gate fail loudly on a cargo-modules format
        // change that would otherwise yield zero edges.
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
        assert!(!modules.is_empty(), "no {} modules parsed", gate.krate);
        if !missing.is_empty() {
            failures.push(format!(
                "{}: missing owns edges (parser/format change?):\n{}",
                gate.krate,
                missing.join("\n")
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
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

/// `(label, text)` for every table the acyclicity gate checks for `gate`: always
/// the gate's own table, plus - for the router only - the file
/// `FLOWTILLA_LAYERS_TOML` names (relative to the workspace root) when that
/// variable is set, which is the planted-copy hook the acyclicity gate is proved
/// on. The variable only ever ADDS a table to check — the real one is always
/// checked — so it cannot weaken the gate, and `tools/check.sh` needs no unset
/// for it.
fn toml_sources(gate: &Gate) -> Vec<(String, String)> {
    let real = layers_path_for(gate);
    let mut sources = vec![(
        gate.toml.to_string(),
        std::fs::read_to_string(&real).unwrap_or_else(|e| panic!("cannot read {}: {e}", real.display())),
    )];
    if gate.krate == ROUTER_CRATE {
        if let Ok(extra) = std::env::var("FLOWTILLA_LAYERS_TOML") {
            let path = common::workspace_root().join(&extra);
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("cannot read FLOWTILLA_LAYERS_TOML target {}: {e}", path.display()));
            sources.push((extra, text));
        }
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
    // here for every gated crate: any cycle that does not use a waived edge
    // fails, printing its path. The api and server tables carry no waivers, so
    // they must be acyclic outright (C5).
    let mut failures = Vec::new();
    for gate in GATES {
        for (label, text) in toml_sources(&gate) {
            let layers = parse_layers(&label, &text);
            let mut reports = unwaived_cycle_reports(&layers, gate.waivers);
            reports.extend(stale_waiver_reports(&layers, gate.waivers));
            if !reports.is_empty() {
                failures.push(format!("{label}:\n{}", reports.join("\n")));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "the allowed-edge graph of each layer table must be acyclic apart from the edge(s) waived for its crate (KNOWN_CYCLE_EDGES for the router):\n{}",
        failures.join("\n")
    );
}

#[test]
fn the_waived_edge_is_a_real_cycle_of_the_table() {
    // The other side of the router's waiver: with the list emptied the real
    // router table must FAIL, and what fails must be the fail/swap cycle. Proves
    // the waiver is load-bearing and describes a cycle that is still there (once
    // the refactor removes it, this test and `stale_waiver_reports` both say so).
    // The api and server tables have no waiver, so this sanity check is the
    // router's alone.
    let router = GATES.iter().find(|g| g.krate == ROUTER_CRATE).expect("router gate");
    let layers = read_layers(&layers_path_for(router));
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
    let violations = violations_for(&edges, &fixture_layers(), "fixture", false);
    assert_eq!(violations.len(), 1, "got {violations:?}");
    assert!(violations[0].contains("`b` -> `a`"), "{violations:?}");
}

#[test]
fn fixture_module_without_layer_entry_is_caught() {
    let edges = vec![("lonely".to_string(), "a".to_string())];
    let violations = violations_for(&edges, &fixture_layers(), "fixture", false);
    assert_eq!(violations.len(), 1, "got {violations:?}");
    assert!(violations[0].contains("no entry"), "{violations:?}");
}

#[test]
fn fixture_ancestor_edge_allowed_only_when_the_flag_is_set() {
    // A helper `routes::body` reaching its containing `routes` root (an ancestor)
    // is navigation up its own path, allowed under the flag; a sibling `routes::gates`
    // (not an ancestor) is still forbidden unless it is listed.
    let layers = fixture("[layers]\nroutes = []\n\"routes::body\" = []\n\"routes::gates\" = []\n");
    let to_parent = vec![("routes::body".to_string(), "routes".to_string())];
    assert!(
        violations_for(&to_parent, &layers, "fixture", true).is_empty(),
        "the ancestor edge must be allowed under the flag"
    );
    assert_eq!(
        violations_for(&to_parent, &layers, "fixture", false).len(),
        1,
        "without the flag (the router) the same edge stays forbidden"
    );
    let to_sibling = vec![("routes::body".to_string(), "routes::gates".to_string())];
    assert_eq!(
        violations_for(&to_sibling, &layers, "fixture", true).len(),
        1,
        "a sibling (not an ancestor) is still forbidden under the flag"
    );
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

// ----------------------- gate-review fixture tests (D-M1, D-H5, D-M10, D-M11) ----
// Each test here failed until the scanner was fixed: the slipping input from
// the gate review (d-gates.md) is one the text scan missed or resolved wrongly.

/// D-M1: a `'"'` char literal must not open a "string" that eats the code up to
/// the next `"`. The `use crate::core::state::Core;` after it must survive the
/// strip, and `&'static` (a lifetime, not a char literal) must not break it.
#[test]
fn fixture_a_char_literal_does_not_eat_following_code() {
    let modules: BTreeSet<String> = ["crate", "core", "core::state", "holds"]
        .into_iter()
        .map(str::to_string)
        .collect();
    let src = "fn q(c: char) -> bool { c == '\"' }\nuse crate::core::state::Core;\nfn r() -> &'static str { \"x\" }\n";
    let stripped = common::strip_comments_and_strings(src);
    let refs = common::referenced_modules(&stripped, "holds", &modules);
    assert!(
        refs.contains("core::state"),
        "the '\"' char literal must not eat the crate:: path that follows it: {refs:?}"
    );
}

/// D-H5: a `use` group (`crate::{a, b::c}`) is invisible to the old text scan,
/// which stops at `{` and emits no token. Each member must resolve to its module.
#[test]
fn fixture_a_use_group_is_expanded_into_member_paths() {
    let modules: BTreeSet<String> = ["crate", "core", "core::state", "core::types", "holds"]
        .into_iter()
        .map(str::to_string)
        .collect();
    let src = "use crate::{holds::H, core::state::S};\n";
    let stripped = common::strip_comments_and_strings(src);
    let refs = common::referenced_modules(&stripped, "core::types", &modules);
    assert!(
        refs.contains("holds"),
        "the group member crate::holds::H must resolve: {refs:?}"
    );
    assert!(
        refs.contains("core::state"),
        "the group member crate::core::state::S must resolve: {refs:?}"
    );
}

/// D-M10: `super::super::x` is the grandparent's `x`. From `routes::openai::chat`
/// (file `routes/openai/chat.rs`), `super::super::gates` is `routes::gates`, a
/// sibling of `routes::openai`; the old scan resolved it to the ancestor
/// `routes::openai`, which `allow_ancestor` exempts, so the real edge went
/// unchecked.
#[test]
fn fixture_super_super_resolves_to_the_grandparent_not_an_ancestor() {
    let modules: BTreeSet<String> = [
        "crate",
        "routes",
        "routes::openai",
        "routes::openai::chat",
        "routes::gates",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    let src = "fn f() { let _ = super::super::gates::check_payload(); }\n";
    let stripped = common::strip_comments_and_strings(src);
    let refs = common::referenced_modules(&stripped, "routes::openai::chat", &modules);
    assert!(
        refs.contains("routes::gates"),
        "super::super::gates must resolve to the grandparent's child: {refs:?}"
    );
    assert!(
        !refs.contains("routes::openai"),
        "it must not resolve to an ancestor of `current`: {refs:?}"
    );
}

/// D-M11: a module whose file cannot be located must FAIL, not be skipped
/// silently. `ghost_module` has no `ghost_module.rs` / `ghost_module/mod.rs` and
/// no `#[path]`/inline declaration, so the scan must report it.
#[test]
#[should_panic(expected = "cannot locate")]
fn fixture_a_module_without_a_file_fails_not_skips() {
    let modules: BTreeSet<String> = ["crate".to_string(), "ghost_module".to_string()].into_iter().collect();
    text_scan_edges(&src_dir_for(ROUTER_CRATE), &modules);
}

/// A scratch `src/` with the given files, for the re-review fixtures.
fn scratch_src(name: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = common::workspace_root().join("logs/tmp").join(name).join("src");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("cannot create {}: {e}", dir.display()));
    for (file, text) in files {
        let path = dir.join(file);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("cannot create a scratch dir");
        }
        std::fs::write(&path, text).expect("cannot plant a scratch file");
    }
    dir
}

fn module_set_of(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|s| (*s).to_string()).collect()
}

/// R1: a `#[path = "..."]` declaration resolves its file (the value is a
/// string literal, which the full strip used to blank).
#[test]
fn fixture_a_path_attribute_resolves_its_file() {
    let src = scratch_src(
        "layers_path_attr",
        &[
            ("lib.rs", "#[path = \"ops_impl.rs\"]\nmod ops;\nmod b;\n"),
            ("ops_impl.rs", "use crate::b::X;\n"),
            ("b.rs", "pub struct X;\n"),
        ],
    );
    let edges = text_scan_edges(&src, &module_set_of(&["crate", "ops", "b"]));
    assert!(
        edges.contains(&("ops".to_string(), "b".to_string())),
        "the #[path] module's edge must be read from its file (got {edges:?})"
    );
}

/// R2: `super::` inside an inline module resolves from that module, and its
/// edges are its own; inline modules of the crate root are scanned too.
#[test]
fn fixture_an_inline_module_owns_its_edges() {
    let src = scratch_src(
        "layers_inline",
        &[
            (
                "lib.rs",
                "mod a;\nmod y;\nmod b;\npub mod inl {\n    use crate::b::X;\n}\n",
            ),
            (
                "a.rs",
                "pub mod x {\n    pub fn f() {\n        super::y::g();\n    }\n}\npub mod y {\n    pub fn g() {}\n}\n",
            ),
            ("y.rs", "pub fn g() {}\n"),
            ("b.rs", "pub struct X;\n"),
        ],
    );
    let edges = text_scan_edges(&src, &module_set_of(&["crate", "a", "a::x", "a::y", "y", "b", "inl"]));
    assert!(
        edges.contains(&("a::x".to_string(), "a::y".to_string())),
        "`super::y` inside `a::x` is `a::y` (got {edges:?})"
    );
    assert!(
        !edges.contains(&("a".to_string(), "y".to_string())),
        "`super::y` inside `a::x` is not the crate's `y` (got {edges:?})"
    );
    assert!(
        edges.contains(&("inl".to_string(), "b".to_string())),
        "an inline module of the crate root is scanned (got {edges:?})"
    );
}
