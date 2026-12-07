//! The one owner of every kill and every unload (plan §3 "Single sources",
//! closing task A5, `docs/plan.md` §6): `flowtilla-router`'s
//! `schedule::fail` is the one place that asks the actor to end a process
//! (`Effect::Kill`) or opens an engine ending (`OpKind::Unload`). No other
//! module of the router's `src/` may construct either.
//!
//! The rule is checked on the source text: every `.rs` file under
//! `crates/flowtilla-router/src` (comments and strings stripped, so a doc
//! comment naming the effect is not a construction) is read line by line, and
//! an occurrence of `Effect::Kill {` or `OpKind::Unload` outside
//! `schedule/fail.rs` that is a construction fails the test. The owner's
//! answer being folded is not a construction and is allowed: a comparison
//! (`== `), a pattern list (`| OpKind::Unload`, `OpKind::Unload |`), or the
//! pattern side of a match arm (the occurrence sits before the line's `=>`).
//! An occurrence after the arrow - the arm's body - is a construction like any
//! other.
//!
//! The test fails on a planted construction anywhere outside the owner, and it
//! fails on the tree before A5 (the sites it names in its report were the
//! ones the task lists). `JUSTIFIED` below lists the files whose remaining
//! occurrences are not constructions and why; it is empty, because after A5
//! every occurrence outside the owner is a match arm or a comparison.
//!
//! Tests build the effects and the kinds they expect as values (`vec![
//! Effect::Kill { pid: 42 }]`); that is the tests' reading of the core's
//! answer, not the core asking for an end, so this gate reads `src/` only.

#![allow(clippy::unwrap_used, clippy::expect_used)]

// Shared with the other tests; not everything in it is used by this target.
#[allow(dead_code)]
#[path = "common/mod.rs"]
mod common;

use std::path::{Path, PathBuf};

const CRATE: &str = "flowtilla-router";
const OWNER: &str = "schedule/fail.rs";

/// The files whose remaining `Effect::Kill {` / `OpKind::Unload` occurrences
/// are not constructions, each with its reason. Empty: after A5 every
/// occurrence outside the owner is a match arm or a comparison, which the line
/// rules below already allow.
const JUSTIFIED: &[(&str, &str)] = &[];

/// One violation: the crate-relative path, the 1-based line, and the text.
#[derive(Debug, PartialEq, Eq)]
struct Violation {
    path: String,
    line: usize,
    text: String,
}

#[test]
fn no_kill_or_unload_outside_the_owner() {
    let root = common::workspace_root();
    let src = root.join("crates").join(CRATE).join("src");
    assert!(src.is_dir(), "cannot find {}: does the crate exist?", src.display());
    let mut files = Vec::new();
    collect_rs(&src, &mut files);
    files.sort();
    assert!(!files.is_empty(), "no .rs files under {}", src.display());
    let violations = scan(&files, &src);
    assert!(
        violations.is_empty(),
        "a kill or an unload is opened outside the one owner \
         (`{CRATE}`'s `schedule::fail`, plan §3 \"Single sources\", task A5):\n{}",
        violations
            .iter()
            .map(|v| format!("  {}:{}: {}", v.path, v.line, v.text))
            .collect::<Vec<_>>()
            .join("\n")
    );
}

fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display())) {
        let entry = entry.expect("cannot read dir entry");
        let path = entry.path();
        if path.is_dir() {
            collect_rs(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// The violations in `files`: every line outside the owner that constructs
/// `Effect::Kill { .. }` or `OpKind::Unload` and is not a match arm or a
/// comparison, in a file that is not on the justified list.
fn scan(files: &[PathBuf], root: &Path) -> Vec<Violation> {
    let mut out = Vec::new();
    for file in files {
        let rel = file.strip_prefix(root).unwrap_or(file).to_string_lossy().into_owned();
        if rel.ends_with(OWNER) || JUSTIFIED.iter().any(|(path, _)| rel.ends_with(path)) {
            continue;
        }
        let text = std::fs::read_to_string(file).unwrap_or_else(|e| panic!("cannot read {}: {e}", file.display()));
        let stripped = common::strip_comments_and_strings(&text);
        for (number, line) in stripped.lines().enumerate() {
            if let Some(what) = constructs(line) {
                out.push(Violation {
                    path: rel.clone(),
                    line: number + 1,
                    text: format!("{what}: {}", line.trim()),
                });
            }
        }
    }
    out
}

/// What `line` constructs, if it constructs one: the kill effect or the unload
/// op kind, outside a match arm's pattern side, a comparison or a pattern list.
fn constructs(line: &str) -> Option<&'static str> {
    if is_construction(line, "Effect::Kill {", false) {
        return Some("Effect::Kill constructed outside schedule::fail");
    }
    if is_construction(line, "OpKind::Unload", true) {
        return Some("OpKind::Unload opened outside schedule::fail");
    }
    None
}

/// True where `needle` occurs on `line` as a construction rather than as a
/// match pattern, a comparison or a pattern-list member. An occurrence is
/// exempt when:
/// - the line compares it (`== ` before it) - the owner's answer being read;
/// - a `| ` precedes it or ` |` follows it - a pattern list of an arm;
/// - for the op kind, a `(` precedes it (`Some(OpKind::Unload)` of an arm -
///   the arm rule below also covers it, and the paren keeps that arm readable
///   on its own line);
/// - the line has an arm arrow `=>` and the occurrence sits before it - the
///   pattern side of a match arm. An occurrence after the arrow is the arm's
///   body, and a value there (`Some(old) => (replica, OpKind::Unload)`) is a
///   construction like any other.
fn is_construction(line: &str, needle: &str, kind: bool) -> bool {
    let arrow = line.find("=>");
    let mut from = 0usize;
    let mut found = false;
    while let Some(offset) = line[from..].find(needle) {
        let start = from + offset;
        let end = start + needle.len();
        let before = &line[..start];
        let after = line[end..].trim_start();
        let compares = before.trim_end().ends_with("==");
        let in_pattern_list = before.trim_end().ends_with('|') || after.starts_with('|');
        let in_paren = kind && before.trim_end().ends_with('(');
        let pattern_side = arrow.is_some_and(|at| start < at);
        if !(compares || in_pattern_list || in_paren || pattern_side) {
            found = true;
        }
        from = end;
    }
    found
}
