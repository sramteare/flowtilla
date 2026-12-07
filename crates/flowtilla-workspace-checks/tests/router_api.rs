//! The router API gate (closing task C1, `docs/plan.md` §6 C1, §7.13): every
//! crate outside `flowtilla-router` reaches the router through
//! `flowtilla_router::api` and nothing else.
//!
//! Why a source scan and not the compiler: cargo unifies features across a
//! workspace test build, so the router's `internals` feature - its own
//! tests' dev-dependency on itself - is on for every crate's test build, and
//! a reach-in from another crate into `flowtilla_router::core::...` and
//! friends would still compile there. This test reads the sources instead:
//! every `.rs` file under every other crate's directory - `src/`, `tests/`,
//! `benches/`, `examples/`, `build.rs` and `fuzz/` alike (the router itself is
//! skipped - its own tests reach the internals through the feature; `target`
//! directories are never scanned) is stripped of comments and strings and
//! scanned for `flowtilla_router::<path>`; a path that does not start with
//! `flowtilla_router::api` is a violation, named with its file.
//!
//! A dependency that renames the router in its Cargo.toml
//! (`router = { package = "flowtilla-router" }`) is reached under the renamed
//! extern-crate name: each crate's manifests are read for the renames, and
//! every renamed name is scanned like the canonical one (gate review D-M9).
//!
//! The three forms the task plants are the three the scanner catches: a
//! `use` in another crate's src, the same in its tests, and the
//! `flowtilla_router::{api, core}` group form (every member of a group is
//! checked as a path of its own). A crate alias (`use flowtilla_router as
//! r;`) and a bare crate root (`extern crate flowtilla_router;`) are
//! reported too: they hide the path rule the scan enforces.
//!
//! The scanner strips comments and strings first (`tests/common`), so a
//! mention in prose, a doc link or this file's own fixtures is not a
//! reach-in. Like `tests/layers.rs`, the fixture tests below run the scanner
//! over planted sources so the gate is proven able to fail before any plant
//! lands in a real file.

#![allow(clippy::unwrap_used, clippy::expect_used)]

// Shared with tests/layers.rs and tests/cycles.rs; not everything in it is
// used by this target.
#[allow(dead_code)]
#[path = "common/mod.rs"]
mod common;

use std::path::{Path, PathBuf};

/// The crate whose surface is gated; its own tests are exempt.
const ROUTER_CRATE: &str = "flowtilla-router";
/// The crate's name as a path token.
const CRATE_TOKEN: &str = "flowtilla_router";
/// The one module of the router's public surface.
const API_SEGMENT: &str = "api";

// ---------------------------------------------------------------- scanner ----

fn is_ident(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

/// The identifier at the start of `chars`, if there is one.
fn read_ident(chars: &[char]) -> Option<String> {
    let mut end = 0;
    while end < chars.len() && is_ident(chars[end]) {
        end += 1;
    }
    if end == 0 {
        None
    } else {
        Some(chars[..end].iter().collect())
    }
}

/// The `as` of `use flowtilla_router as <name>;` right after the crate token:
/// whitespace, the word `as`, then a non-identifier (so `as_x` is not it).
fn is_alias(chars: &[char], after: usize) -> bool {
    let mut k = after;
    while k < chars.len() && chars[k].is_whitespace() {
        k += 1;
    }
    if k == after {
        return false;
    }
    let Some(word) = read_ident(&chars[k..]) else {
        return false;
    };
    if word != "as" {
        return false;
    }
    let tail = k + word.chars().count();
    tail == chars.len() || !is_ident(chars[tail])
}

/// The body of the `{...}` group at `start` (`chars[start] == '{'`): the
/// range between the braces, or to the end of the source when it never
/// closes (malformed source: report what is there).
fn group_body(chars: &[char], start: usize) -> (usize, usize) {
    let mut depth = 0usize;
    let mut k = start;
    while k < chars.len() {
        match chars[k] {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return (start + 1, k);
                }
            }
            _ => {}
        }
        k += 1;
    }
    (start + 1, chars.len())
}

/// Split a group body on its top-level commas: a nested `{...}` or `(...)`
/// keeps its commas inside the member (`core::{types, state}` is one member).
fn split_members(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut depth = 0usize;
    for ch in body.chars() {
        match ch {
            '{' | '(' => {
                depth += 1;
                current.push(ch);
            }
            '}' | ')' => {
                depth = depth.saturating_sub(1);
                current.push(ch);
            }
            ',' if depth == 0 => out.push(std::mem::take(&mut current)),
            _ => current.push(ch),
        }
    }
    out.push(current);
    out
}

/// One violation line: the file and the offending path, named against the
/// rule. `token` is the extern-crate name the path was reached through: the
/// canonical `flowtilla_router`, or a Cargo rename of the router in the
/// crate's manifest (gate review D-M9).
fn violation(rel: &str, token: &str, path: &str) -> String {
    format!(
        "{rel}: `{path}` does not start with `{token}::{API_SEGMENT}` \
         (closing task C1: the router's public surface is one module)"
    )
}

/// The violations of one router path: the tail after the `{token}::` at `k`
/// (the position just past the `::`).
fn scan_path_tail(rel: &str, token: &str, chars: &[char], k: usize) -> Vec<String> {
    let mut segments: Vec<String> = Vec::new();
    let mut group: Option<(usize, usize)> = None;
    let mut cursor = k;
    loop {
        let Some(segment) = read_ident(&chars[cursor..]) else {
            // No segment: a group right here (`flowtilla_router::{...}`) is
            // the path's whole remainder; anything else ends it.
            if chars.get(cursor) == Some(&'{') {
                group = Some(group_body(chars, cursor));
            }
            break;
        };
        cursor += segment.chars().count();
        segments.push(segment);
        let double = chars.get(cursor) == Some(&':') && chars.get(cursor + 1) == Some(&':');
        if !double {
            break;
        }
        cursor += 2;
        // A group stands at the end of a use path, after the last `::`;
        // anything else is the next segment.
        if chars.get(cursor) == Some(&'{') {
            group = Some(group_body(chars, cursor));
            break;
        }
    }
    if segments.first().map(String::as_str) == Some(API_SEGMENT) {
        // The whole path stands under the API, a trailing group included:
        // its members are the API's own items.
        return Vec::new();
    }
    let mut out = Vec::new();
    match group {
        Some((body_start, body_end)) if segments.is_empty() => {
            // `flowtilla_router::{members}`: every member is a path of its
            // own; `self` names the crate root, which is not the API.
            let body: String = chars[body_start..body_end].iter().collect();
            for member in split_members(&body) {
                let member = member.trim();
                if member.is_empty() {
                    continue;
                }
                let root = member
                    .split(|c: char| !is_ident(c))
                    .next()
                    .unwrap_or_default()
                    .to_string();
                if root != API_SEGMENT {
                    out.push(violation(rel, token, &format!("{token}::{member}")));
                }
            }
        }
        _ => {
            let mut path = String::from(token);
            for segment in &segments {
                path.push_str("::");
                path.push_str(segment);
            }
            if let Some((body_start, body_end)) = group {
                path.push_str("::{");
                path.push_str(&chars[body_start..body_end].iter().collect::<String>());
                path.push('}');
            }
            out.push(violation(rel, token, &path));
        }
    }
    out
}

/// Every router token of one source file (comments and strings stripped
/// first): a `::` path is checked segment by segment, an `as` alias and a bare
/// crate root are violations of their own.
fn scan_source_with_tokens(rel: &str, src: &str, tokens: &[String]) -> Vec<String> {
    let stripped = common::strip_comments_and_strings(src);
    let chars: Vec<char> = stripped.chars().collect();
    let mut violations = Vec::new();
    for token in tokens {
        let needle: Vec<char> = token.chars().collect();
        let mut i = 0;
        while i + needle.len() <= chars.len() {
            let matches = chars[i..i + needle.len()] == needle[..]
                && (i == 0 || !is_ident(chars[i - 1]))
                && (i + needle.len() == chars.len() || !is_ident(chars[i + needle.len()]));
            if matches {
                let after = i + needle.len();
                if chars.get(after) == Some(&':') && chars.get(after + 1) == Some(&':') {
                    violations.extend(scan_path_tail(rel, token, &chars, after + 2));
                } else if is_alias(&chars, after) {
                    violations.push(format!(
                        "{rel}: `use {token} as ...` - a crate alias hides the path rule; \
                         the surface is `{token}::{API_SEGMENT}`"
                    ));
                } else {
                    violations.push(format!(
                        "{rel}: bare `{token}` - the crate root is not the surface; \
                         the surface is `{token}::{API_SEGMENT}`"
                    ));
                }
                i = after;
                continue;
            }
            i += 1;
        }
    }
    violations.sort();
    violations.dedup();
    violations
}

/// The violations of one source file, with the router tokens of the crate the
/// path stands in: the canonical `flowtilla_router` plus every Cargo rename of
/// the router in that crate's manifests (gate review D-M9 - a dependency
/// renamed in Cargo.toml reaches the router under its new name, which the
/// literal `flowtilla_router` token never matches).
fn scan_source(rel: &str, src: &str) -> Vec<String> {
    let tokens = router_tokens_for_rel(rel);
    scan_source_with_tokens(rel, src, &tokens)
}

/// The router tokens of the crate a repo-relative path stands in: the crate
/// directory is the `crates/<name>` component pair of `rel`, resolved against
/// the workspace root; the crate's Cargo.toml decides the renames. A path
/// whose crate has no manifest is scanned with the canonical token alone.
fn router_tokens_for_rel(rel: &str) -> Vec<String> {
    let parts: Vec<&str> = rel.split('/').collect();
    let dir = parts
        .iter()
        .position(|part| *part == "crates")
        .filter(|&n| n + 1 < parts.len())
        .map(|n| parts[..=n + 1].join("/"));
    let Some(dir) = dir else {
        return vec![CRATE_TOKEN.to_string()];
    };
    router_tokens(&common::workspace_root().join(dir))
}

/// The extern-crate names through which `crate_dir`'s sources can reach the
/// router: the canonical `flowtilla_router`, plus every dependency of the
/// crate's manifests that renames the router package
/// (`router = { package = "flowtilla-router" }` reaches the router as
/// `router`; gate review D-M9).
///
/// Every manifest of the crate counts, not only its top one: a nested package
/// (`fuzz/Cargo.toml`, walked like the crate's other sources) can rename the
/// router too (gate review R8). So does the workspace root's
/// `[workspace.dependencies]`: `router = { workspace = true }` in a crate
/// carries no `package` key of its own and inherits the root's rename. A
/// manifest that does not parse fails the gate (R13): falling back to the
/// canonical token alone would let its renames through unseen.
fn router_tokens(crate_dir: &Path) -> Vec<String> {
    let mut tokens = vec![CRATE_TOKEN.to_string()];
    for manifest in manifests_under(crate_dir) {
        tokens.extend(renamed_router_keys(&parse_manifest(&manifest)));
    }
    if let Some(root) = crate_dir.parent().and_then(Path::parent) {
        let root_manifest = root.join("Cargo.toml");
        if root_manifest.is_file() {
            let value = parse_manifest(&root_manifest);
            if let Some(workspace) = value.get("workspace") {
                tokens.extend(renamed_router_keys(workspace));
            }
        }
    }
    tokens.sort();
    tokens.dedup();
    tokens
}

/// Every `Cargo.toml` under `dir`, recursive, `target/` never entered.
fn manifests_under(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&current) else {
            continue;
        };
        for entry in entries {
            let entry = entry.expect("cannot read a directory entry");
            let path = entry.path();
            if path.is_dir() {
                if entry.file_name().to_string_lossy() != "target" {
                    stack.push(path);
                }
            } else if entry.file_name() == "Cargo.toml" {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

/// A manifest parsed, or the gate fails naming it (R13).
fn parse_manifest(path: &Path) -> toml::Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    text.parse::<toml::Value>().unwrap_or_else(|e| {
        panic!(
            "{} does not parse, so its router renames cannot be read: {e}",
            path.display()
        )
    })
}

/// Every dependency key of one manifest that renames the router: the keys of
/// `dependencies`, `dev-dependencies` and `build-dependencies` (and the same
/// three under each `target.<cfg>` table) whose value carries
/// `package = "flowtilla-router"`. The key is the extern-crate name, with `-`
/// become `_` as Rust spells it.
fn renamed_router_keys(manifest: &toml::Value) -> Vec<String> {
    let mut tables: Vec<&toml::Value> = Vec::new();
    for key in ["dependencies", "dev-dependencies", "build-dependencies"] {
        if let Some(table) = manifest.get(key) {
            tables.push(table);
        }
    }
    if let Some(target) = manifest.get("target").and_then(toml::Value::as_table) {
        for cfg in target.values() {
            for key in ["dependencies", "dev-dependencies", "build-dependencies"] {
                if let Some(table) = cfg.get(key) {
                    tables.push(table);
                }
            }
        }
    }
    let mut out = Vec::new();
    for table in tables {
        let Some(entries) = table.as_table() else { continue };
        for (key, value) in entries {
            let renames = value
                .get("package")
                .and_then(toml::Value::as_str)
                .is_some_and(|package| package == "flowtilla-router");
            if renames {
                out.push(key.replace('-', "_"));
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

// ------------------------------------------------------------------- walk ----

/// Every crate directory under `root/crates/` but the router's, sorted (the
/// fixture tests walk a planted scratch tree through this).
fn crate_dirs_in(root: &Path) -> Vec<PathBuf> {
    let crates_dir = root.join("crates");
    let mut dirs = Vec::new();
    for entry in std::fs::read_dir(&crates_dir).unwrap_or_else(|e| panic!("cannot read {}: {e}", crates_dir.display()))
    {
        let entry = entry.expect("cannot read a crates/ entry");
        let path = entry.path();
        let is_crate = path.is_dir() && path.join("Cargo.toml").is_file();
        let name = entry.file_name().to_string_lossy().into_owned();
        if is_crate && name != ROUTER_CRATE {
            dirs.push(path);
        }
    }
    dirs.sort();
    dirs
}

/// Every `.rs` file under `dir`, recursive; a directory named `target` is
/// never entered (the task's skip, and no build tree is ever a source).
fn rs_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        for entry in std::fs::read_dir(&current).unwrap_or_else(|e| panic!("cannot read {}: {e}", current.display())) {
            let entry = entry.expect("cannot read a directory entry");
            let path = entry.path();
            if path.is_dir() {
                if entry.file_name().to_string_lossy() != "target" {
                    stack.push(path);
                }
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

/// `(repo-relative path, source)` of every scanned file: every `.rs` under
/// every crate directory but the router's - `src/`, `tests/`, `benches/`,
/// `examples/`, `build.rs` and `fuzz/` alike (gate review D-M9: a reach-in
/// hides in any of them), `target/` never entered.
fn scanned() -> Vec<(String, String)> {
    scanned_in(&common::workspace_root())
}

/// [`scanned`] against `root`'s `crates/` directory: the fixture tests plant
/// a scratch crate under `root` and walk it through the same pipeline.
fn scanned_in(root: &Path) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for crate_dir in crate_dirs_in(root) {
        for file in rs_files(&crate_dir) {
            let rel = file.strip_prefix(root).unwrap_or(file.as_path()).display().to_string();
            let src = std::fs::read_to_string(&file).unwrap_or_else(|e| panic!("cannot read {}: {e}", file.display()));
            out.push((rel, src));
        }
    }
    out
}

// ------------------------------------------------------------- the gates ----

#[test]
fn no_other_crate_reaches_past_the_router_api() {
    let mut violations = Vec::new();
    for (rel, src) in scanned() {
        violations.extend(scan_source(&rel, &src));
    }
    violations.sort();
    assert!(
        violations.is_empty(),
        "crates outside {ROUTER_CRATE} reach the router only through `{CRATE_TOKEN}::{API_SEGMENT}` \
         (closing task C1, plan §6 C1, §7.13):\n{}",
        violations.join("\n")
    );
}

#[test]
fn the_walk_covers_every_crate_but_the_router() {
    let files: Vec<String> = scanned().into_iter().map(|(rel, _)| rel).collect();
    let covers = |prefix: &str| files.iter().any(|file| file.starts_with(prefix));
    assert!(covers("crates/flowtilla-server/src/"), "server src must be walked");
    assert!(covers("crates/flowtilla-server/tests/"), "server tests must be walked");
    assert!(covers("crates/flowtilla-api/src/"), "api src must be walked");
    assert!(covers("crates/flowtilla-api/tests/"), "api tests must be walked");
    assert!(
        covers("crates/flowtilla-workspace-checks/tests/"),
        "the checks' own tests must be walked"
    );
    assert!(
        !files
            .iter()
            .any(|file| file.starts_with(&format!("crates/{ROUTER_CRATE}/"))),
        "the router itself is skipped: its own tests reach the internals through the feature"
    );
}

// ------------------------------------------------------------- fixtures ----
// The scanner over planted sources, so the gate is proven able to fail on
// each form before any plant lands in a real file (the real-file plants are
// run against the workspace: see the task's plant list).

#[test]
fn fixture_a_planted_use_in_server_src_is_caught() {
    // Plant (a): the reach-in in another crate's src.
    let violations = scan_source(
        "crates/flowtilla-server/src/lib.rs",
        "use flowtilla_router::core::state::Core;\n",
    );
    assert_eq!(violations.len(), 1, "got {violations:?}");
    assert!(
        violations[0].contains("flowtilla_router::core::state::Core"),
        "the path must be named, got {violations:?}"
    );
}

#[test]
fn fixture_a_planted_use_in_a_server_test_is_caught() {
    // Plant (b): the same reach in the crate's tests - the walk covers them,
    // the scanner does not care which directory the file stands in.
    let violations = scan_source(
        "crates/flowtilla-server/tests/chat.rs",
        "use flowtilla_router::core::state::Core;\n",
    );
    assert_eq!(violations.len(), 1, "got {violations:?}");
    assert!(
        violations[0].contains("flowtilla_router::core::state::Core"),
        "got {violations:?}"
    );
}

#[test]
fn fixture_a_path_in_code_is_caught() {
    let violations = scan_source(
        "crates/flowtilla-server/src/routes/control.rs",
        "let _ = flowtilla_router::core::types::OpResult::Done;\n",
    );
    assert_eq!(violations.len(), 1, "got {violations:?}");
    assert!(
        violations[0].contains("flowtilla_router::core::types::OpResult::Done"),
        "got {violations:?}"
    );
}

#[test]
fn fixture_the_group_form_is_caught() {
    // Plant (c): `flowtilla_router::{api, core}` - the `api` member stands,
    // the `core` member is named.
    let violations = scan_source(
        "crates/flowtilla-api/src/lib.rs",
        "use flowtilla_router::{api, core};\n",
    );
    assert_eq!(violations.len(), 1, "got {violations:?}");
    assert!(
        violations[0].contains("flowtilla_router::core"),
        "the member must be named, got {violations:?}"
    );
}

#[test]
fn fixture_a_nested_group_under_a_wrong_root_is_caught() {
    let violations = scan_source(
        "crates/flowtilla-server/src/lib.rs",
        "use flowtilla_router::core::{state, types};\n",
    );
    assert_eq!(violations.len(), 1, "got {violations:?}");
    assert!(violations[0].contains("flowtilla_router::core"), "got {violations:?}");
}

#[test]
fn fixture_a_crate_alias_is_caught() {
    let violations = scan_source("crates/flowtilla-server/src/lib.rs", "use flowtilla_router as r;\n");
    assert_eq!(violations.len(), 1, "got {violations:?}");
    assert!(violations[0].contains("alias"), "got {violations:?}");
}

#[test]
fn fixture_a_bare_crate_root_is_caught() {
    let violations = scan_source("crates/flowtilla-server/src/lib.rs", "extern crate flowtilla_router;\n");
    assert_eq!(violations.len(), 1, "got {violations:?}");
}

#[test]
fn fixture_the_api_surface_passes() {
    let src = "\
use flowtilla_router::api;
use flowtilla_router::api::{Config, Setup};
use flowtilla_router::api::RouterHandle;
let _ = flowtilla_router::api::OpResult::Done;
let _ = flowtilla_router::api::RETRY_AFTER_S;
";
    let violations = scan_source("crates/flowtilla-server/src/lib.rs", src);
    assert!(violations.is_empty(), "got {violations:?}");
}

#[test]
fn fixture_comments_and_strings_do_not_count() {
    let src = "\
// use flowtilla_router::core::state::Core;
/// [`Setup`][flowtilla_router::api::Setup]
let _ = \"flowtilla_router::core::state::Core\";
let _ = r#\"use flowtilla_router::core::state::Core;\"#;
";
    let violations = scan_source("crates/flowtilla-config/src/schema.rs", src);
    assert!(violations.is_empty(), "got {violations:?}");
}

#[test]
fn fixture_a_longer_name_is_not_the_crate() {
    // `flowtilla_router_x` and `my_flowtilla_router` are not the crate.
    let src = "\
use flowtilla_router_x::core::state::Core;
let _ = my_flowtilla_router::core::state::Core;
";
    let violations = scan_source("crates/flowtilla-server/src/lib.rs", src);
    assert!(violations.is_empty(), "got {violations:?}");
}

/// A scratch crate tree under `logs/tmp/<name>`, removed and re-created fresh.
fn scratch_root(name: &str) -> PathBuf {
    let dir = common::workspace_root().join("logs/tmp").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("cannot create {}: {e}", dir.display()));
    dir
}

/// D-M9: a dependency that renames the router in its Cargo.toml
/// (`router = { package = "flowtilla-router" }`) is reached through the renamed
/// extern-crate name, which the literal `flowtilla_router` token never matches.
/// The crate is planted in a scratch tree whose manifest renames the router;
/// `scan_source` reads the rename from the manifest the path stands in, so the
/// reach-in through `router::` is caught.
#[test]
fn fixture_a_renamed_cargo_dep_reach_in_is_caught() {
    let root = scratch_root("router_api_renamed_dep");
    let crate_dir = root.join("crates/flowtilla-server");
    std::fs::create_dir_all(crate_dir.join("src")).expect("cannot create the scratch crate");
    std::fs::write(
        crate_dir.join("Cargo.toml"),
        "[dependencies]\nrouter = { package = \"flowtilla-router\", path = \"../../flowtilla-router\" }\n",
    )
    .expect("cannot plant the manifest");
    let rel = "logs/tmp/router_api_renamed_dep/crates/flowtilla-server/src/lib.rs";
    let violations = scan_source(rel, "use router::core::state::Core;\n");
    assert!(
        !violations.is_empty(),
        "a reach-in through a renamed router dependency must be caught (got {violations:?})"
    );
    assert!(
        violations[0].contains("router::core::state::Core"),
        "the renamed path must be named, got {violations:?}"
    );
    // The same crate's API surface still passes: the rename does not widen the
    // rule, it only names the crate's own extern name.
    let clean = scan_source(rel, "use router::api::{ModelId, RouterHandle};\n");
    assert!(
        clean.is_empty(),
        "the renamed dep's API surface must pass (got {clean:?})"
    );
}

/// D-M9 (the walk): `benches/`, `examples/`, `build.rs` and `fuzz/` are walked
/// like `src/` and `tests/`: a reach-in planted in each is caught. The crate is
/// planted in a scratch tree and walked by the same `scanned_in` the real gate
/// walks.
#[test]
fn fixture_benches_examples_build_and_fuzz_are_walked() {
    let root = scratch_root("router_api_walk");
    let crate_dir = root.join("crates/flowtilla-server");
    for part in ["src", "benches", "examples", "fuzz/fuzz_targets"] {
        std::fs::create_dir_all(crate_dir.join(part)).expect("cannot create the scratch crate dirs");
    }
    std::fs::write(crate_dir.join("Cargo.toml"), "[package]\nname = \"flowtilla-server\"\n")
        .expect("cannot plant the manifest");
    let plant = "use flowtilla_router::core::state::Core;\n";
    let plants = ["benches/b.rs", "examples/e.rs", "build.rs", "fuzz/fuzz_targets/f.rs"];
    for part in &plants {
        std::fs::write(crate_dir.join(part), plant).expect("cannot plant the reach-in");
    }
    let mut rels = Vec::new();
    let mut violations = Vec::new();
    for (rel, src) in scanned_in(&root) {
        rels.push(rel.clone());
        violations.extend(scan_source(&rel, &src));
    }
    for part in &plants {
        assert!(
            rels.iter().any(|rel| rel.ends_with(part)),
            "the walk must cover `{part}` (walked: {rels:?})"
        );
    }
    assert_eq!(
        violations.len(),
        plants.len(),
        "every planted reach-in must be caught (got {violations:?})"
    );
}

/// R8: a rename inherited from the workspace root
/// (`router = { workspace = true }` in the crate, the `package` key in the
/// root's `[workspace.dependencies]`) is a router token.
#[test]
fn fixture_a_workspace_inherited_rename_is_caught() {
    let root = scratch_root("router_api_ws_rename");
    std::fs::write(
        root.join("Cargo.toml"),
        "[workspace.dependencies]\nrouter = { package = \"flowtilla-router\", path = \"crates/flowtilla-router\" }\n",
    )
    .expect("cannot plant the root manifest");
    let crate_dir = root.join("crates/flowtilla-server");
    std::fs::create_dir_all(crate_dir.join("src")).expect("cannot create the scratch crate");
    std::fs::write(
        crate_dir.join("Cargo.toml"),
        "[dependencies]\nrouter = { workspace = true }\n",
    )
    .expect("cannot plant the manifest");
    let rel = "logs/tmp/router_api_ws_rename/crates/flowtilla-server/src/lib.rs";
    let v = scan_source(rel, "use router::core::state::Core;\n");
    assert!(!v.is_empty(), "a workspace-inherited rename must be caught (got {v:?})");
}

/// R8: a nested package of the crate (`fuzz/Cargo.toml`) that renames the
/// router is read too.
#[test]
fn fixture_a_nested_manifest_rename_is_caught() {
    let root = scratch_root("router_api_nested_rename");
    let crate_dir = root.join("crates/flowtilla-server");
    std::fs::create_dir_all(crate_dir.join("fuzz/fuzz_targets")).expect("cannot create the scratch crate");
    std::fs::write(crate_dir.join("Cargo.toml"), "[package]\nname = \"flowtilla-server\"\n")
        .expect("cannot plant the manifest");
    std::fs::write(
        crate_dir.join("fuzz/Cargo.toml"),
        "[dependencies]\nrouter = { package = \"flowtilla-router\", path = \"../../flowtilla-router\" }\n",
    )
    .expect("cannot plant the nested manifest");
    let rel = "logs/tmp/router_api_nested_rename/crates/flowtilla-server/fuzz/fuzz_targets/f.rs";
    let v = scan_source(rel, "use router::core::state::Core;\n");
    assert!(
        !v.is_empty(),
        "a rename in a nested manifest must be caught (got {v:?})"
    );
}

/// R13: a manifest that does not parse fails the gate instead of falling back
/// to the canonical token.
#[test]
#[should_panic(expected = "does not parse")]
fn fixture_a_malformed_manifest_fails_the_gate() {
    let root = scratch_root("router_api_bad_manifest");
    let crate_dir = root.join("crates/flowtilla-server");
    std::fs::create_dir_all(crate_dir.join("src")).expect("cannot create the scratch crate");
    std::fs::write(crate_dir.join("Cargo.toml"), "[dependencies\nrouter = {\n").expect("cannot plant the manifest");
    let rel = "logs/tmp/router_api_bad_manifest/crates/flowtilla-server/src/lib.rs";
    let _ = scan_source(rel, "use flowtilla_router::api::ModelId;\n");
}
