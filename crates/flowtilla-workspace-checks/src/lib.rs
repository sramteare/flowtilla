//! Workspace self-checks. Test-only crate: it is not published, and nothing
//! depends on it at runtime.
//!
//! [`find_violations`] checks dependency edges between the workspace's
//! `flowtilla-*` crates against the allowed table in
//! `tools/deps-allowed.toml` (`docs/plan.md` §3), and
//! [`find_manifest_violations`] checks that each `flowtilla-*` crate's
//! `Cargo.toml` opts into the workspace lints and is not publishable. Reading
//! `cargo metadata` and running the real checks happens in `tests/deps.rs`
//! and `tests/manifests.rs`; the logic here is unit-tested below with
//! hand-built inputs, so the checkers mean something before any
//! `flowtilla-*` crate exists.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

/// Prefix that marks a crate as one of ours.
pub const OUR_CRATES_PREFIX: &str = "flowtilla-";

/// Checks dependency edges against the allowed table.
///
/// `crates` are the names of all workspace packages, `edges` the `(from, to)`
/// pairs between workspace packages, and `allowed` maps a crate name to the
/// `flowtilla-*` crates it may depend on. Returns human-readable violations,
/// sorted; an empty result means the graph is allowed.
///
/// Rules (`docs/plan.md` §3):
/// - a `flowtilla-*` crate missing from the table is a violation;
/// - an edge leaving a `flowtilla-*` crate that the table does not allow is a
///   violation, naming both crates — including edges to non-`flowtilla-*`
///   workspace crates, which must not launder edges;
/// - an edge from a non-`flowtilla-*` workspace crate to a `flowtilla-*`
///   crate is a violation, naming both crates;
/// - edges between crates that are not `flowtilla-*` are ignored.
#[must_use]
pub fn find_violations(
    crates: &[String],
    edges: &[(String, String)],
    allowed: &BTreeMap<String, Vec<String>>,
) -> Vec<String> {
    let mut violations = Vec::new();
    for name in crates {
        if name.starts_with(OUR_CRATES_PREFIX) && !allowed.contains_key(name) {
            violations.push(format!(
                "crate `{name}` is a flowtilla crate but is missing from tools/deps-allowed.toml"
            ));
        }
    }
    let mut seen = BTreeSet::new();
    for (from, to) in edges {
        if from == to || !seen.insert((from, to)) {
            continue;
        }
        let from_ours = from.starts_with(OUR_CRATES_PREFIX);
        let to_ours = to.starts_with(OUR_CRATES_PREFIX);
        if from_ours {
            // Every edge leaving one of ours must be allowed by the table,
            // even when the target is a non-`flowtilla-*` workspace crate:
            // that would launder edges through it.
            let ok = allowed.get(from).is_some_and(|deps| deps.iter().any(|dep| dep == to));
            if !ok {
                violations.push(format!(
                    "forbidden dependency edge: `{from}` -> `{to}` is not allowed by tools/deps-allowed.toml"
                ));
            }
        } else if to_ours {
            // A non-`flowtilla-*` workspace crate must not depend on one of
            // ours either: that would launder edges in the other direction.
            violations.push(format!(
                "forbidden dependency edge: `{from}` -> `{to}`: a non-flowtilla workspace crate must not depend on a flowtilla crate (tools/deps-allowed.toml)"
            ));
        }
        // Neither endpoint is one of ours: ignored.
    }
    violations.sort();
    violations.dedup();
    violations
}

/// The parts of a member `Cargo.toml` that [`find_manifest_violations`]
/// looks at.
#[derive(serde::Deserialize)]
struct ManifestParts {
    lints: Option<LintsSection>,
    package: Option<PackageSection>,
}

#[derive(serde::Deserialize)]
struct LintsSection {
    workspace: Option<bool>,
}

#[derive(serde::Deserialize)]
struct PackageSection {
    publish: Option<PublishSetting>,
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum PublishSetting {
    Explicit(bool),
    FromWorkspace { workspace: bool },
}

/// Checks one workspace member's `Cargo.toml` text.
///
/// A `flowtilla-*` crate must opt in to the workspace lints
/// (`[lints] workspace = true`) and must not be publishable: `publish = false`
/// directly, or `publish.workspace = true` (the workspace sets
/// `publish = false` in `[workspace.package]`). Crates not named
/// `flowtilla-*` are not checked. Returns violations; empty means ok.
#[must_use]
pub fn find_manifest_violations(name: &str, manifest: &str) -> Vec<String> {
    let mut violations = Vec::new();
    if !name.starts_with(OUR_CRATES_PREFIX) {
        return violations;
    }
    let parts: ManifestParts = match toml::from_str(manifest) {
        Ok(parts) => parts,
        Err(e) => {
            violations.push(format!("crate `{name}`: Cargo.toml does not parse: {e}"));
            return violations;
        }
    };
    let lints_ok = parts.lints.as_ref().is_some_and(|l| l.workspace == Some(true));
    if !lints_ok {
        violations.push(format!("crate `{name}`: missing `[lints] workspace = true`"));
    }
    let publish_ok = matches!(
        parts.package.and_then(|p| p.publish),
        Some(PublishSetting::Explicit(false) | PublishSetting::FromWorkspace { workspace: true })
    );
    if !publish_ok {
        violations.push(format!(
            "crate `{name}`: must set `publish = false` (directly, or via `publish.workspace = true`)"
        ));
    }
    violations
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::find_violations;
    use std::collections::BTreeMap;

    fn allowed() -> BTreeMap<String, Vec<String>> {
        let mut map = BTreeMap::new();
        map.insert(
            "flowtilla-router".to_string(),
            vec![
                "flowtilla-config".to_string(),
                "flowtilla-hw".to_string(),
                "flowtilla-engine".to_string(),
            ],
        );
        map.insert("flowtilla-config".to_string(), Vec::new());
        map.insert("flowtilla-engine".to_string(), Vec::new());
        map.insert("flowtilla-api".to_string(), Vec::new());
        map.insert("flowtilla-workspace-checks".to_string(), Vec::new());
        map
    }

    fn edge(from: &str, to: &str) -> (String, String) {
        (from.to_string(), to.to_string())
    }

    fn crates(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| (*n).to_string()).collect()
    }

    #[test]
    fn allowed_edge_passes() {
        let violations = find_violations(
            &crates(&["flowtilla-router", "flowtilla-engine"]),
            &[edge("flowtilla-router", "flowtilla-engine")],
            &allowed(),
        );
        assert!(violations.is_empty(), "unexpected violations: {violations:?}");
    }

    #[test]
    fn forbidden_edge_fails_naming_both_crates() {
        let violations = find_violations(
            &crates(&["flowtilla-router", "flowtilla-api"]),
            &[edge("flowtilla-router", "flowtilla-api")],
            &allowed(),
        );
        assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
        let violation = &violations[0];
        assert!(violation.contains("flowtilla-router"), "missing from: {violation}");
        assert!(violation.contains("flowtilla-api"), "missing to: {violation}");
    }

    #[test]
    fn unknown_crate_fails() {
        let violations = find_violations(&crates(&["flowtilla-newcomer"]), &[], &allowed());
        assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
        assert!(violations[0].contains("flowtilla-newcomer"));
    }

    #[test]
    fn non_flowtilla_crates_are_ignored() {
        let violations = find_violations(
            &crates(&["basalt-engine", "basalt-models", "flowtilla-config"]),
            &[edge("basalt-engine", "basalt-models")],
            &allowed(),
        );
        assert!(violations.is_empty(), "unexpected violations: {violations:?}");
    }
}
