//! The router API gate (closing task C1, `docs/plan.md` §6 C1, §7.13): every
//! crate outside `flowtilla-router` reaches the router through
//! `flowtilla_router::api` and nothing else.
//!
//! Why a source scan and not the compiler: cargo unifies features across a
//! workspace test build, so the router's `internals` feature - its own
//! tests' dev-dependency on itself - is on for every crate's test build, and
//! a reach-in from another crate into `flowtilla_router::core::...` and
//! friends would still compile there. This test reads the sources instead:
//! every `.rs` file of every other crate's `src/` and `tests/` (the router
//! itself is skipped - its own tests reach the internals through the feature;
//! `target` directories are never scanned) is stripped of comments and
//! strings and scanned for `flowtilla_router::<path>`; a path that does not
//! start with `flowtilla_router::api` is a violation, named with its file.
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
/// rule.
fn violation(rel: &str, path: &str) -> String {
    format!(
        "{rel}: `{path}` does not start with `{CRATE_TOKEN}::{API_SEGMENT}` \
         (closing task C1: the router's public surface is one module)"
    )
}

/// The violations of one `flowtilla_router` path: the tail after the
/// `flowtilla_router::` at `k` (the position just past the `::`).
fn scan_path_tail(rel: &str, chars: &[char], k: usize) -> Vec<String> {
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
                    out.push(violation(rel, &format!("{CRATE_TOKEN}::{member}")));
                }
            }
        }
        _ => {
            let mut path = String::from(CRATE_TOKEN);
            for segment in &segments {
                path.push_str("::");
                path.push_str(segment);
            }
            if let Some((body_start, body_end)) = group {
                path.push_str("::{");
                path.push_str(&chars[body_start..body_end].iter().collect::<String>());
                path.push('}');
            }
            out.push(violation(rel, &path));
        }
    }
    out
}

/// Every `flowtilla_router` token of one source file (comments and strings
/// stripped first): a `::` path is checked segment by segment, an `as` alias
/// and a bare crate root are violations of their own.
fn scan_source(rel: &str, src: &str) -> Vec<String> {
    let stripped = common::strip_comments_and_strings(src);
    let chars: Vec<char> = stripped.chars().collect();
    let token: Vec<char> = CRATE_TOKEN.chars().collect();
    let mut violations = Vec::new();
    let mut i = 0;
    while i + token.len() <= chars.len() {
        let matches = chars[i..i + token.len()] == token[..]
            && (i == 0 || !is_ident(chars[i - 1]))
            && (i + token.len() == chars.len() || !is_ident(chars[i + token.len()]));
        if matches {
            let after = i + token.len();
            if chars.get(after) == Some(&':') && chars.get(after + 1) == Some(&':') {
                violations.extend(scan_path_tail(rel, &chars, after + 2));
            } else if is_alias(&chars, after) {
                violations.push(format!(
                    "{rel}: `use {CRATE_TOKEN} as ...` - a crate alias hides the path rule; \
                     the surface is `{CRATE_TOKEN}::{API_SEGMENT}`"
                ));
            } else {
                violations.push(format!(
                    "{rel}: bare `{CRATE_TOKEN}` - the crate root is not the surface; \
                     the surface is `{CRATE_TOKEN}::{API_SEGMENT}`"
                ));
            }
            i = after;
            continue;
        }
        i += 1;
    }
    violations.sort();
    violations.dedup();
    violations
}

// ------------------------------------------------------------------- walk ----

/// Every crate directory under `crates/` but the router's, sorted.
fn crate_dirs() -> Vec<PathBuf> {
    let crates_dir = common::workspace_root().join("crates");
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

/// `(repo-relative path, source)` of every scanned file: the `src/` and
/// `tests/` of every crate but the router's.
fn scanned() -> Vec<(String, String)> {
    let root = common::workspace_root();
    let mut out = Vec::new();
    for crate_dir in crate_dirs() {
        for part in ["src", "tests"] {
            let dir = crate_dir.join(part);
            if !dir.is_dir() {
                continue;
            }
            for file in rs_files(&dir) {
                let rel = file.strip_prefix(&root).unwrap_or(file.as_path()).display().to_string();
                let src =
                    std::fs::read_to_string(&file).unwrap_or_else(|e| panic!("cannot read {}: {e}", file.display()));
                out.push((rel, src));
            }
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
