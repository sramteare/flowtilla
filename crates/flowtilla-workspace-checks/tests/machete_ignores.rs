//! Stale `cargo-machete` ignore-list check.
//!
//! `flowtilla-workspace-checks` added `[package.metadata.cargo-machete]
//! ignored = [...]` to the phase-1 skeleton crates because their path
//! dependencies are declared (plan §3) but not yet referenced. That ignore list
//! MUST shrink as real code lands: a dependency listed there but already used
//! in `src/` is a stale ignore that would hide a genuinely-used dependency from
//! the `machete` step. This test fails when any ignored name (its crate
//! identifier, `-` -> `_`) appears in that crate's `src/`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

// Shared with the other tests; not everything in it is used by this target.
#[allow(dead_code)]
#[path = "common/mod.rs"]
mod common;

use std::path::{Path, PathBuf};

#[derive(serde::Deserialize)]
struct Manifest {
    #[serde(default)]
    package: Option<Package>,
}

#[derive(serde::Deserialize)]
struct Package {
    #[serde(default)]
    metadata: Option<Metadata>,
}

#[derive(serde::Deserialize)]
struct Metadata {
    #[serde(rename = "cargo-machete", default)]
    machete: Option<Machete>,
}

#[derive(serde::Deserialize)]
struct Machete {
    #[serde(default)]
    ignored: Vec<String>,
}

/// Violations for `(crate, ignored names, comment/string-stripped src text)`
/// triples: an ignored name whose `-`->`_` identifier occurs in `src` must be
/// removed from the ignore list.
fn stale_ignore_violations(entries: &[(String, Vec<String>, String)]) -> Vec<String> {
    let mut out = Vec::new();
    for (crate_name, ignored, src) in entries {
        for name in ignored {
            let identifier = name.replace('-', "_");
            if contains_identifier(src, &identifier) {
                out.push(format!(
                    "`{crate_name}` references `{identifier}` but still lists `{name}` in [package.metadata.cargo-machete] ignored: remove it from the ignore list"
                ));
            }
        }
    }
    out.sort();
    out
}

/// Does `needle` occur in `haystack` as a whole identifier (not a substring of a
/// longer identifier)?
fn contains_identifier(haystack: &str, needle: &str) -> bool {
    let is_ident = |c: char| c.is_alphanumeric() || c == '_';
    let mut from = 0usize;
    while let Some(offset) = haystack[from..].find(needle) {
        let start = from + offset;
        let end = start + needle.len();
        let before_ok = start == 0 || !is_ident(haystack.as_bytes()[start - 1] as char);
        let after_ok = end >= haystack.len() || !is_ident(haystack.as_bytes()[end] as char);
        if before_ok && after_ok {
            return true;
        }
        from = end;
    }
    false
}

fn workspace_crates() -> Vec<PathBuf> {
    let crates_dir = common::workspace_root().join("crates");
    let mut dirs = Vec::new();
    for entry in std::fs::read_dir(&crates_dir).unwrap_or_else(|e| panic!("cannot read {}: {e}", crates_dir.display()))
    {
        let entry = entry.expect("cannot read crates/ entry");
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if path.is_dir() && path.join("Cargo.toml").is_file() && name.starts_with("flowtilla-") {
            dirs.push(path);
        }
    }
    dirs.sort();
    dirs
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

fn ignored_names(crate_dir: &Path) -> Vec<String> {
    let manifest_path = crate_dir.join("Cargo.toml");
    let text = std::fs::read_to_string(&manifest_path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", manifest_path.display()));
    let manifest: Manifest =
        toml::from_str(&text).unwrap_or_else(|e| panic!("cannot parse {}: {e}", manifest_path.display()));
    manifest
        .package
        .and_then(|p| p.metadata)
        .and_then(|m| m.machete)
        .map_or_else(Vec::new, |machete| machete.ignored)
}

fn stripped_src(crate_dir: &Path) -> String {
    let src = crate_dir.join("src");
    if !src.is_dir() {
        return String::new();
    }
    let mut files = Vec::new();
    collect_rs(&src, &mut files);
    files.sort();
    files
        .iter()
        .map(|f| {
            common::strip_comments_and_strings(
                &std::fs::read_to_string(f).unwrap_or_else(|e| panic!("cannot read {}: {e}", f.display())),
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn cargo_machete_ignore_lists_have_no_stale_entries() {
    let mut entries = Vec::new();
    for dir in workspace_crates() {
        let name = dir.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let ignored = ignored_names(&dir);
        if ignored.is_empty() {
            continue;
        }
        entries.push((name, ignored, stripped_src(&dir)));
    }
    let violations = stale_ignore_violations(&entries);
    assert!(
        violations.is_empty(),
        "stale cargo-machete ignores:\n{}",
        violations.join("\n")
    );
}

#[test]
fn referencing_an_ignored_crate_is_a_violation() {
    let entries = vec![(
        "flowtilla-router".to_string(),
        vec!["flowtilla-engine".to_string()],
        "use flowtilla_engine::Backend;\n".to_string(),
    )];
    let violations = stale_ignore_violations(&entries);
    assert_eq!(violations.len(), 1, "got {violations:?}");
    assert!(
        violations[0].contains("remove it from the ignore list"),
        "{violations:?}"
    );
    assert!(violations[0].contains("flowtilla-engine"), "{violations:?}");
}

#[test]
fn an_ignored_crate_not_referenced_passes() {
    let entries = vec![(
        "flowtilla-router".to_string(),
        vec!["flowtilla-engine".to_string()],
        "//! docs mention flowtilla-engine with a hyphen\n".to_string(),
    )];
    assert!(
        stale_ignore_violations(&entries).is_empty(),
        "hyphen-only mention is not a reference"
    );
}

#[test]
fn substring_of_a_longer_identifier_is_not_a_reference() {
    // `a_b` occurs only inside the longer identifier `a_b_c` (text is fed
    // already comment/string-stripped, as stripped_src does for the real run).
    let entries = vec![("x".to_string(), vec!["a-b".to_string()], "let a_b_c = 1;\n".to_string())];
    let violations = stale_ignore_violations(&entries);
    assert!(violations.is_empty(), "a_b inside a_b_c must not match: {violations:?}");
    // A whole `a_b` identifier IS a reference.
    let whole = vec![("x".to_string(), vec!["a-b".to_string()], "let a_b = 1;\n".to_string())];
    assert_eq!(stale_ignore_violations(&whole).len(), 1);
}
