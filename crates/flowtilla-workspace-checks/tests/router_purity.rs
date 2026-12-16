//! The router purity gate: everything in `crates/flowtilla-router/src` outside
//! the exempt module roots of `tools/router-purity.toml` (today `actor`:
//! `src/actor.rs` and `src/actor/**`) is the pure `core` half of the router
//! (`docs/design.md`, flowtilla-router paragraph): no I/O, no clock reads, no
//! tokio. The `actor` module is the tokio task that feeds events into the core
//! and runs the effects the core returns, so it may do all of those.
//!
//! The checker scans every `.rs` file outside the exempt roots (including
//! `#[cfg(test)]` code inside them) for the banned patterns of [`BANNED`],
//! matched as whole tokens after comments and string/char literals are blanked
//! out, and applies the ratchet of `tools/router-purity.toml`: each `[[allow]]`
//! pins one existing (file, pattern) exception to an exact hit count, so a new
//! hit fails the build and a stale allow fails too.
//!
//! This file also carries fixture tests for the checker itself (hand-built
//! file lists and tables), so the real check is proven able to fail.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Banned patterns and why each is banned. Matched as whole tokens (see
/// [`whole_token_matches`]).
const BANNED: &[(&str, &str)] = &[
    ("tokio", "the tokio runtime lives in the actor layer"),
    ("async", "async code lives in the actor layer"),
    (".await", "awaiting lives in the actor layer"),
    (
        "Instant::now",
        "a clock read: pass `now` in as an event/argument instead",
    ),
    ("SystemTime", "a clock read: pass the timestamp in instead"),
    ("std::fs", "file I/O lives in the actor layer"),
    ("std::net", "network I/O lives in the actor layer"),
    ("std::env", "environment access lives in the actor layer"),
    ("std::thread", "threads live in the actor layer"),
    ("std::process", "process I/O lives in the actor layer"),
    ("std::io", "I/O lives in the actor layer"),
    ("std::sync::mpsc", "channel I/O lives in the actor layer"),
    ("nix", "syscalls live in the actor layer"),
    ("libc", "libc FFI lives in the actor layer"),
    ("rand", "randomness lives in the actor layer: pass values in"),
    ("getrandom", "randomness lives in the actor layer: pass values in"),
    ("tracing", "logging is an effect: return an Effect or log in the actor"),
    ("log::", "logging is an effect: return an Effect or log in the actor"),
    ("println!", "stdout I/O lives in the actor layer"),
    ("print!", "stdout I/O lives in the actor layer"),
    ("eprintln!", "stderr I/O lives in the actor layer"),
    ("eprint!", "stderr I/O lives in the actor layer"),
];

/// Top-level names inside `use std::{ ... }` that each mean a banned
/// `std::<name>` import.
const STD_GROUPED_BANNED: &[&str] = &["fs", "net", "env", "thread", "process", "io"];

/// Top-level names inside `use std::sync::{ ... }` that each mean the banned
/// `std::sync::mpsc` import.
const SYNC_GROUPED_BANNED: &[&str] = &["mpsc"];

/// One pinned exception: `count` hits of `pattern` in `file` (path relative to
/// `crates/flowtilla-router/src`) are allowed; any other number fails the
/// ratchet.
#[derive(serde::Deserialize)]
struct Allow {
    file: String,
    pattern: String,
    count: usize,
    why: String,
}

/// The parsed `tools/router-purity.toml`.
#[derive(serde::Deserialize)]
struct PurityTable {
    #[serde(default)]
    exempt: Vec<String>,
    #[serde(default)]
    allow: Vec<Allow>,
}

fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Replaces comments and string/char literals with spaces, keeping newlines so
/// line numbers stay right. Handles nested `/* */` (Rust block comments nest),
/// `\` escapes in `"..."` and `b"..."`, raw strings `r"..."`, `r#"..."#` (any
/// number of `#`, also with a `br` prefix), byte chars `b'x'`, char literals
/// `'c'` and `'\x'`-style escapes; a lone `'a` (a lifetime) stays.
fn blank_comments_and_literals(text: &str) -> String {
    let mut chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let bare = i == 0 || !is_ident_char(chars[i - 1]);
        if chars[i] == '/' && chars.get(i + 1) == Some(&'/') {
            while i < chars.len() && chars[i] != '\n' {
                chars[i] = ' ';
                i += 1;
            }
        } else if chars[i] == '/' && chars.get(i + 1) == Some(&'*') {
            i = blank_block_comment(&mut chars, i);
        } else if chars[i] == 'r' && bare {
            match raw_string_end(&chars, i) {
                Some(end) => {
                    blank_range(&mut chars, i, end);
                    i = end;
                }
                None => i += 1,
            }
        } else if chars[i] == 'b' && bare {
            match byte_literal_end(&chars, i) {
                Some(end) => {
                    blank_range(&mut chars, i, end);
                    i = end;
                }
                None => i += 1,
            }
        } else if chars[i] == '"' {
            let end = string_end(&chars, i);
            blank_range(&mut chars, i, end);
            i = end;
        } else if chars[i] == '\'' {
            match char_literal_end(&chars, i) {
                Some(end) => {
                    blank_range(&mut chars, i, end);
                    i = end;
                }
                None => i += 1,
            }
        } else {
            i += 1;
        }
    }
    chars.into_iter().collect()
}

fn blank_range(chars: &mut [char], start: usize, end: usize) {
    for c in &mut chars[start..end] {
        if *c != '\n' {
            *c = ' ';
        }
    }
}

/// Blanks the block comment starting at `start` (nested `/* */` included),
/// keeping newlines; returns the index just past the comment.
fn blank_block_comment(chars: &mut [char], start: usize) -> usize {
    let mut i = start + 2;
    let mut depth = 1usize;
    while i < chars.len() && depth > 0 {
        if chars[i] == '/' && chars.get(i + 1) == Some(&'*') {
            depth += 1;
            i += 2;
        } else if chars[i] == '*' && chars.get(i + 1) == Some(&'/') {
            depth -= 1;
            i += 2;
        } else {
            if chars[i] != '\n' {
                chars[i] = ' ';
            }
            i += 1;
        }
    }
    i
}

/// End of the `"..."` literal starting at `start`, or just before the newline
/// if it is unterminated (plain string literals cannot span lines).
fn string_end(chars: &[char], start: usize) -> usize {
    let mut j = start + 1;
    while j < chars.len() {
        match chars[j] {
            '\\' => j += 2,
            '"' => return j + 1,
            '\n' => return j,
            _ => j += 1,
        }
    }
    chars.len()
}

/// End of the raw string `r"..."` / `r#"..."#` / ... starting at `start`
/// (an `r`), or `None` if there is no raw string there. Raw strings may span
/// lines; the caller blanks whatever range is returned, keeping newlines.
fn raw_string_end(chars: &[char], start: usize) -> Option<usize> {
    let mut j = start + 1;
    while chars.get(j) == Some(&'#') {
        j += 1;
    }
    if chars.get(j) != Some(&'"') {
        return None;
    }
    let hashes = j - start - 1;
    j += 1;
    while j < chars.len() {
        if chars[j] == '"' {
            let mut k = j + 1;
            while chars.get(k) == Some(&'#') {
                k += 1;
            }
            if k - j - 1 == hashes {
                return Some(k);
            }
        }
        j += 1;
    }
    Some(chars.len())
}

/// End of the byte literal starting at `start` (a `b`): `b"..."`, `br"..."` or
/// `b'x'`; `None` if there is none.
fn byte_literal_end(chars: &[char], start: usize) -> Option<usize> {
    match chars.get(start + 1) {
        Some('"') => Some(string_end(chars, start + 1)),
        Some('r') => raw_string_end(chars, start + 1),
        Some('\'') => char_literal_end(chars, start + 1),
        _ => None,
    }
}

/// End of the char literal at `start` (a `'`): `'c'` (any one character,
/// including multi-byte ones), `'\n'`, `'\xHH'`, `'\u{...}'`, `'\''`; `None`
/// for a lifetime (`'a`, `'_`, `'static`) or anything else, which stays.
fn char_literal_end(chars: &[char], start: usize) -> Option<usize> {
    match chars.get(start + 1) {
        Some('\\') => {
            let mut j = start + 2;
            match chars.get(j) {
                Some('x') => j += 3,
                Some('u') => {
                    j += 1;
                    while j < chars.len() && chars[j] != '}' {
                        j += 1;
                    }
                    j += 1;
                }
                Some(_) => j += 1,
                None => return None,
            }
            if chars.get(j) == Some(&'\'') {
                Some(j + 1)
            } else {
                None
            }
        }
        Some('\'') => Some(start + 2),
        Some(c) => {
            let width = c.len_utf8();
            if chars.get(start + 1 + width) == Some(&'\'') {
                Some(start + width + 2)
            } else {
                None
            }
        }
        None => None,
    }
}

/// Offsets of `pattern` in `blank` as whole tokens: the char before the match
/// and the char after it must not be an identifier char (`[A-Za-z0-9_]`), so
/// `tokio_util` and `random` do not match `tokio`/`rand`, and `println!` does
/// not count as `print!`. A pattern that starts with `.` or ends with `!`/`::`
/// uses the same rule on its alphanumeric end only: for `.await` the char
/// before is ignored (`fut.await` matches) but the char after must not be an
/// identifier char (`Router.await_model` does not match); for `println!` and
/// `log::` the char before must not be an identifier char.
fn whole_token_matches(blank: &str, pattern: &str) -> Vec<usize> {
    let text: Vec<char> = blank.chars().collect();
    let pat: Vec<char> = pattern.chars().collect();
    let first_alnum = pat.iter().position(char::is_ascii_alphanumeric).unwrap_or_default();
    let last_alnum = pat.iter().rposition(char::is_ascii_alphanumeric).unwrap_or_default();
    let mut hits = Vec::new();
    let mut i = 0;
    while i + pat.len() <= text.len() {
        if text[i..i + pat.len()] == pat[..] {
            let lead_ok = first_alnum > 0 || i == 0 || !is_ident_char(text[i - 1]);
            let end = i + pat.len();
            let trail_ok = last_alnum + 1 < pat.len() || end == text.len() || !is_ident_char(text[end]);
            if lead_ok && trail_ok {
                hits.push(i);
            }
        }
        i += 1;
    }
    hits
}

fn skip_ws(text: &[char], mut i: usize) -> usize {
    while i < text.len() && text[i].is_whitespace() {
        i += 1;
    }
    i
}

fn ident_end(text: &[char], start: usize) -> usize {
    let mut j = start;
    while j < text.len() && is_ident_char(text[j]) {
        j += 1;
    }
    j
}

/// True if the whole identifier `word` starts at `start`.
fn ident_is(text: &[char], start: usize, word: &str) -> bool {
    let word: Vec<char> = word.chars().collect();
    start + word.len() <= text.len()
        && text[start..start + word.len()] == word[..]
        && (start + word.len() == text.len() || !is_ident_char(text[start + word.len()]))
}

/// Index just past the `(...)` group starting at `start` (a `(`), or the end
/// of the text if it is unterminated.
fn skip_balanced(text: &[char], start: usize) -> usize {
    let mut depth = 0usize;
    let mut j = start;
    while j < text.len() {
        match text[j] {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return j + 1;
                }
            }
            _ => {}
        }
        j += 1;
    }
    text.len()
}

/// Index of the `}` matching the `{` at `open`, or `None` if unbalanced.
fn matching_brace(text: &[char], open: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut j = open;
    while j < text.len() {
        match text[j] {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(j);
                }
            }
            _ => {}
        }
        j += 1;
    }
    None
}

/// If the top-level segment `text[start..end]` of a brace group starts (after
/// whitespace) with one of `names`, returns (offset of the name, the canonical
/// pattern `prefix` + name).
fn segment_hit(text: &[char], start: usize, end: usize, names: &[&str], prefix: &str) -> Option<(usize, String)> {
    let mut j = start;
    while j < end && text[j].is_whitespace() {
        j += 1;
    }
    let name_end = ident_end(text, j).min(end);
    if name_end == j {
        return None;
    }
    let name: String = text[j..name_end].iter().copied().collect();
    if names.contains(&name.as_str()) {
        Some((j, format!("{prefix}{name}")))
    } else {
        None
    }
}

/// If a grouped `use std::{ ... }` or `use std::sync::{ ... }` import starts at
/// `start` (the `u` of a `use` keyword), returns (position of the `{`, the
/// banned top-level names, the pattern prefix). A leading `pub`/`pub(...)` is
/// allowed; whitespace (including newlines) is ignored.
fn grouped_use_at(text: &[char], start: usize) -> Option<(usize, &'static [&'static str], &'static str)> {
    let mut j = skip_ws(text, start + 3);
    if ident_is(text, j, "pub") {
        j = ident_end(text, j);
        j = skip_ws(text, j);
        if j < text.len() && text[j] == '(' {
            j = skip_balanced(text, j);
            j = skip_ws(text, j);
        }
    }
    if !ident_is(text, j, "std") {
        return None;
    }
    j = ident_end(text, j);
    if text.get(j) != Some(&':') || text.get(j + 1) != Some(&':') {
        return None;
    }
    j = skip_ws(text, j + 2);
    if j < text.len() && text[j] == '{' {
        return Some((j, STD_GROUPED_BANNED, "std::"));
    }
    if ident_is(text, j, "sync") {
        let after = ident_end(text, j);
        if text.get(after) != Some(&':') || text.get(after + 1) != Some(&':') {
            return None;
        }
        let inner = skip_ws(text, after + 2);
        if inner < text.len() && text[inner] == '{' {
            return Some((inner, SYNC_GROUPED_BANNED, "std::sync::"));
        }
    }
    None
}

/// Hits inside grouped `use std::{ ... }` and `use std::sync::{ ... }` imports
/// (which the plain substring scan cannot see): a top-level name right after
/// `{` or `,` (whitespace ignored, the group may span lines and may nest) that
/// means a banned import. Returns (offset of the name, canonical pattern like
/// `std::fs`).
fn grouped_import_hits(blank: &str) -> Vec<(usize, String)> {
    let text: Vec<char> = blank.chars().collect();
    let mut hits = Vec::new();
    let mut i = 0;
    while i + 3 <= text.len() {
        if text[i..i + 3] != ['u', 's', 'e']
            || (i > 0 && is_ident_char(text[i - 1]))
            || (i + 3 < text.len() && is_ident_char(text[i + 3]))
        {
            i += 1;
            continue;
        }
        let Some((brace, names, prefix)) = grouped_use_at(&text, i) else {
            i += 1;
            continue;
        };
        let Some(close) = matching_brace(&text, brace) else {
            i += 1;
            continue;
        };
        let mut seg_start = brace + 1;
        let mut depth = 0usize;
        let mut k = seg_start;
        while k < close {
            match text[k] {
                '{' => depth += 1,
                '}' => depth = depth.saturating_sub(1),
                ',' if depth == 0 => {
                    if let Some(hit) = segment_hit(&text, seg_start, k, names, prefix) {
                        hits.push(hit);
                    }
                    seg_start = k + 1;
                }
                _ => {}
            }
            k += 1;
        }
        if let Some(hit) = segment_hit(&text, seg_start, close, names, prefix) {
            hits.push(hit);
        }
        i = close + 1;
    }
    hits
}

/// Offsets of line starts of `text` (a newline-preserving blanked text).
fn line_starts(text: &str) -> Vec<usize> {
    let mut starts = vec![0usize];
    for (offset, c) in text.char_indices() {
        if c == '\n' {
            starts.push(offset + 1);
        }
    }
    starts
}

/// 1-based line number of `offset`.
fn line_of(starts: &[usize], offset: usize) -> usize {
    starts.partition_point(|&line_start| line_start <= offset)
}

fn is_exempt(path: &str, exempt: &[String]) -> bool {
    exempt
        .iter()
        .any(|module| path == format!("{module}.rs") || path.starts_with(&format!("{module}/")))
}

/// The pure checker. `files` is every `.rs` file under
/// `crates/flowtilla-router/src` as (path relative to that `src`, text);
/// exempt module roots are skipped inside. Returns sorted violation messages:
/// a banned pattern outside an exempt file, or a ratchet break of
/// `tools/router-purity.toml` (an allow with the wrong number of hits, an
/// allow whose file does not exist, an exempt module that no longer exists).
fn find_violations(files: &[(String, String)], table: &PurityTable) -> Vec<String> {
    let reasons: BTreeMap<&str, &str> = BANNED.iter().copied().collect();
    let mut violations = Vec::new();

    for module in &table.exempt {
        let root_file = format!("{module}.rs");
        let root_dir = format!("{module}/");
        let exists = files
            .iter()
            .any(|(path, _)| *path == root_file || path.starts_with(&root_dir));
        if !exists {
            violations.push(format!(
                "exempt module `{module}` in tools/router-purity.toml: neither src/{module}.rs nor src/{module}/ exists in the scanned tree (stale table)"
            ));
        }
    }

    for allow in &table.allow {
        if !files.iter().any(|(path, _)| *path == allow.file) {
            violations.push(format!(
                "allow entry `{}` for {} in tools/router-purity.toml: no such file in the scanned tree",
                allow.pattern, allow.file
            ));
        }
    }

    for (path, text) in files {
        if is_exempt(path, &table.exempt) {
            continue;
        }
        let blank = blank_comments_and_literals(text);
        let starts = line_starts(&blank);
        let mut hits: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for &(pattern, _) in BANNED {
            for offset in whole_token_matches(&blank, pattern) {
                hits.entry(pattern.to_string()).or_default().push(offset);
            }
        }
        for (offset, pattern) in grouped_import_hits(&blank) {
            hits.entry(pattern).or_default().push(offset);
        }
        for allow in table.allow.iter().filter(|a| a.file == *path) {
            let found = hits.get(&allow.pattern).map_or(0, Vec::len);
            if found < allow.count {
                violations.push(format!(
                    "{path}: allow `{}` ({}): found {found} hit(s) but count = {}: lower the count in tools/router-purity.toml to {found}",
                    allow.pattern, allow.why, allow.count
                ));
            }
        }
        for (pattern, offsets) in &hits {
            let allowed: usize = table
                .allow
                .iter()
                .filter(|a| a.file == *path && a.pattern == *pattern)
                .map(|a| a.count)
                .sum();
            let mut sorted = offsets.clone();
            sorted.sort_unstable();
            for offset in sorted.iter().skip(allowed) {
                let reason = reasons.get(pattern.as_str()).copied().unwrap_or("");
                let line = line_of(&starts, *offset);
                violations.push(format!(
                    "{path}:{line}: banned pattern `{pattern}` ({reason}): move it into the actor (src/actor/) or pass the value in as an event/argument"
                ));
            }
        }
    }

    violations.sort();
    violations
}

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// The live `tools/router-purity.toml`.
fn purity_table() -> PurityTable {
    let path = manifest_dir().join("../../tools/router-purity.toml");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    toml::from_str(&text).unwrap_or_else(|e| panic!("cannot parse {}: {e}", path.display()))
}

fn collect_rs_files(root: &Path, dir: &Path, out: &mut Vec<(String, String)>) {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .map(|entry| {
            entry
                .unwrap_or_else(|e| panic!("bad entry in {}: {e}", dir.display()))
                .path()
        })
        .collect();
    entries.sort();
    for entry in entries {
        if entry.is_dir() {
            collect_rs_files(root, &entry, out);
        } else if entry.extension().is_some_and(|ext| ext == "rs") {
            let rel = entry
                .strip_prefix(root)
                .expect("under the router src")
                .to_string_lossy()
                .replace('\\', "/");
            let text =
                std::fs::read_to_string(&entry).unwrap_or_else(|e| panic!("cannot read {}: {e}", entry.display()));
            out.push((rel, text));
        }
    }
}

/// Every `.rs` file under `crates/flowtilla-router/src`, (path relative to
/// that `src`, text), sorted.
fn router_src_files() -> Vec<(String, String)> {
    let root = manifest_dir().join("../../crates/flowtilla-router/src");
    let mut out = Vec::new();
    collect_rs_files(&root, &root, &mut out);
    out.sort();
    out
}

#[test]
fn router_outside_the_actor_is_pure() {
    let files = router_src_files();
    assert!(
        files.len() > 20,
        "walked only {} files under crates/flowtilla-router/src - the walk is broken",
        files.len()
    );
    assert!(
        files.iter().any(|(path, _)| path == "core/state.rs"),
        "core/state.rs was not scanned - the walk is broken"
    );
    let violations = find_violations(&files, &purity_table());
    assert!(
        violations.is_empty(),
        "router purity violations (tools/router-purity.toml):\n{}",
        violations.join("\n")
    );
}

// --- Fixture tests for the checker itself (hand-built file lists and tables),
// so the real check is proven able to fail before the router is pure.

fn fixture_files(list: &[(&str, &str)]) -> Vec<(String, String)> {
    list.iter()
        .map(|(path, text)| ((*path).to_string(), (*text).to_string()))
        .collect()
}

fn fixture_allow(file: &str, pattern: &str, count: usize, why: &str) -> Allow {
    Allow {
        file: file.to_string(),
        pattern: pattern.to_string(),
        count,
        why: why.to_string(),
    }
}

fn fixture_table(exempt: &[&str], allow: Vec<Allow>) -> PurityTable {
    PurityTable {
        exempt: exempt.iter().map(|m| (*m).to_string()).collect(),
        allow,
    }
}

#[test]
fn tokio_use_fails() {
    let files = fixture_files(&[("f.rs", "fn go() { tokio::spawn(fute); }\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("f.rs:1:"), "{violations:?}");
    assert!(violations[0].contains("tokio"), "{violations:?}");
}

#[test]
fn async_fn_fails() {
    let files = fixture_files(&[("f.rs", "async fn go() {}\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("async"), "{violations:?}");
}

#[test]
fn await_fails() {
    let files = fixture_files(&[("f.rs", "let y = fut.await;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains(".await"), "{violations:?}");
}

#[test]
fn instant_now_fails() {
    let files = fixture_files(&[("f.rs", "let t = Instant::now();\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("Instant::now"), "{violations:?}");
}

#[test]
fn system_time_fails() {
    let files = fixture_files(&[("f.rs", "let t = SystemTime::now();\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("SystemTime"), "{violations:?}");
}

#[test]
fn std_fs_fails() {
    let files = fixture_files(&[("f.rs", "let b = std::fs::read(p);\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std::fs"), "{violations:?}");
}

#[test]
fn std_env_fails() {
    let files = fixture_files(&[("f.rs", "let v = std::env::var(\"HOME\");\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std::env"), "{violations:?}");
}

#[test]
fn println_fails() {
    let files = fixture_files(&[("f.rs", "println!(\"x\");\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("println!"), "{violations:?}");
}

#[test]
fn tracing_fails() {
    let files = fixture_files(&[("f.rs", "tracing::warn!(\"x\");\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("tracing"), "{violations:?}");
}

#[test]
fn grouped_std_import_fs_fails() {
    let files = fixture_files(&[("f.rs", "use std::{collections::HashMap, fs};\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("f.rs:1:"), "{violations:?}");
    assert!(violations[0].contains("std::fs"), "{violations:?}");
}

#[test]
fn grouped_std_import_harmless_passes() {
    let files = fixture_files(&[("f.rs", "use std::{collections::HashMap};\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn grouped_sync_mpsc_fails() {
    let files = fixture_files(&[("f.rs", "use std::sync::{mpsc, Arc};\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std::sync::mpsc"), "{violations:?}");
}

#[test]
fn multiline_grouped_import_fails_with_line_number() {
    let files = fixture_files(&[("f.rs", "use std::{\n    collections::BTreeMap,\n    fs,\n};\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("f.rs:3:"), "{violations:?}");
}

#[test]
fn comments_and_strings_pass() {
    let files = fixture_files(&[(
        "f.rs",
        "// tokio\n/// async\n/* std::fs */\nfn a() { let s = \"tokio\"; }\nfn b() { let r = r#\"Instant::now\"#; }\n",
    )]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn nested_block_comment_passes() {
    let files = fixture_files(&[("f.rs", "/* /* tokio */ */\nfn x() {}\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn string_escapes_pass() {
    let files = fixture_files(&[("f.rs", "let s = \"a\\\" tokio b\";\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn byte_string_passes() {
    let files = fixture_files(&[("f.rs", "let b = b\"tokio\";\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn lifetimes_survive_blanking() {
    let files = fixture_files(&[("f.rs", "fn f<'a>(x: &'a str) -> &'a str { x } // tokio\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn whole_token_rule_passes() {
    let files = fixture_files(&[("f.rs", "let a = tokio_util::x();\nlet b = random();\nmy_println!();\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn exempt_modules_pass() {
    let files = fixture_files(&[
        ("actor.rs", "fn a() { tokio::spawn(f); }\n"),
        ("actor/backend.rs", "fn b() { tokio::spawn(g); }\n"),
        ("core/state.rs", "pub struct State;\n"),
    ]);
    let violations = find_violations(&files, &fixture_table(&["actor"], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn stale_exempt_fails() {
    let files = fixture_files(&[("lib.rs", "pub fn f() {}\n")]);
    let violations = find_violations(&files, &fixture_table(&["nosuch"], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("nosuch"), "{violations:?}");
}

#[test]
fn allow_exact_count_passes() {
    let files = fixture_files(&[("driver.rs", "fn base() -> Instant { Instant::now() }\n")]);
    let table = fixture_table(&[], vec![fixture_allow("driver.rs", "Instant::now", 1, "fixture")]);
    let violations = find_violations(&files, &table);
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn allow_too_many_fails() {
    let files = fixture_files(&[("f.rs", "a();\nInstant::now();\nInstant::now();\n")]);
    let table = fixture_table(&[], vec![fixture_allow("f.rs", "Instant::now", 1, "fixture")]);
    let violations = find_violations(&files, &table);
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("f.rs:3:"), "{violations:?}");
}

#[test]
fn allow_too_few_fails_with_lower_the_count() {
    let files = fixture_files(&[("f.rs", "fn x() {}\n")]);
    let table = fixture_table(&[], vec![fixture_allow("f.rs", "Instant::now", 1, "fixture")]);
    let violations = find_violations(&files, &table);
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(
        violations[0].contains("lower the count in tools/router-purity.toml to 0"),
        "{violations:?}"
    );
}

#[test]
fn allow_missing_file_fails() {
    let files = fixture_files(&[("lib.rs", "pub fn f() {}\n")]);
    let table = fixture_table(&[], vec![fixture_allow("nosuch.rs", "tokio", 1, "fixture")]);
    let violations = find_violations(&files, &table);
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("nosuch.rs"), "{violations:?}");
}

#[test]
fn hit_line_number_is_reported() {
    let files = fixture_files(&[("hit.rs", "fn a() {}\nfn b() {}\ntokio::spawn(f);\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("hit.rs:3:"), "{violations:?}");
}
