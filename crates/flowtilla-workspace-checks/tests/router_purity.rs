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

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Banned patterns and why each is banned. Matched as whole tokens (see
/// [`whole_token_matches`]).
const BANNED: &[(&str, &str)] = &[
    ("tokio::", "the tokio runtime lives in the actor layer"),
    ("async", "async code lives in the actor layer"),
    (".await", "awaiting lives in the actor layer"),
    (
        "std::future",
        "a hand-written future gets around the `async`/`.await` ban: futures live in the actor layer",
    ),
    (
        "std::task",
        "a hand-written poll gets around the `async`/`.await` ban: tasks live in the actor layer",
    ),
    ("::now", "a clock read: pass `now` in as an event/argument instead"),
    ("SystemTime", "a clock read: pass the timestamp in instead"),
    (
        ".elapsed",
        "a clock read: compute `now - then` from the `now` passed in",
    ),
    ("std::fs", "file I/O lives in the actor layer"),
    ("std::net", "network I/O lives in the actor layer"),
    ("std::env", "environment access lives in the actor layer"),
    ("std::thread", "threads live in the actor layer"),
    ("std::process", "process I/O lives in the actor layer"),
    ("std::io", "I/O lives in the actor layer"),
    ("std::sync::mpsc", "channel I/O lives in the actor layer"),
    ("std::sync::mpmc", "channel I/O lives in the actor layer"),
    ("std::os", "OS access lives in the actor layer"),
    (
        "std module import",
        "importing the whole `std` or `std::sync` module hides banned children: import the concrete path instead",
    ),
    ("nix::", "syscalls live in the actor layer"),
    ("libc::", "libc FFI lives in the actor layer"),
    ("rand::", "randomness lives in the actor layer: pass values in"),
    ("getrandom::", "randomness lives in the actor layer: pass values in"),
    ("futures::", "futures and executors live in the actor layer"),
    (
        "crossbeam::",
        "crossbeam concurrency primitives live in the actor layer",
    ),
    (
        "tempfile::",
        "temporary files are file I/O: they live in the actor layer",
    ),
    (
        "tracing::",
        "logging is an effect: return an Effect or log in the actor",
    ),
    ("log::", "logging is an effect: return an Effect or log in the actor"),
    ("dbg!", "debug printing is stderr I/O: it lives in the actor layer"),
    (
        "extern crate",
        "extern crate can hide an effects crate (e.g. log): import it explicitly instead",
    ),
    (
        "macro_use",
        "macro_use hides an effects crate's macros (e.g. log): import them explicitly instead",
    ),
    ("println!", "stdout I/O lives in the actor layer"),
    ("print!", "stdout I/O lives in the actor layer"),
    ("eprintln!", "stderr I/O lives in the actor layer"),
    ("eprint!", "stderr I/O lives in the actor layer"),
];

/// Banned `std` import paths for the use-tree expander: an expanded `use` path
/// that equals one of these, or starts with one at a `::` segment boundary, is
/// a hit under the matching BANNED pattern (`std::time::SystemTime` is banned
/// under its type name).
const USE_BANNED_STD: &[(&str, &str)] = &[
    ("std::fs", "std::fs"),
    ("std::net", "std::net"),
    ("std::env", "std::env"),
    ("std::thread", "std::thread"),
    ("std::process", "std::process"),
    ("std::io", "std::io"),
    ("std::sync::mpsc", "std::sync::mpsc"),
    ("std::sync::mpmc", "std::sync::mpmc"),
    ("std::future", "std::future"),
    ("std::task", "std::task"),
    ("std::os", "std::os"),
    ("std::time::SystemTime", "SystemTime"),
];

/// Banned crates for the use-tree expander: a path whose first segment is one
/// of these is a hit under the crate's `name::` pattern (this catches
/// `use log as l;` and `use tracing::debug;`, which a text scan cannot see).
/// A first segment starting with `crossbeam_` (e.g. `crossbeam_channel`) is
/// also a hit, under the `crossbeam::` pattern.
const USE_BANNED_CRATES: &[&str] = &[
    "tokio",
    "rand",
    "getrandom",
    "nix",
    "libc",
    "tracing",
    "log",
    "futures",
    "crossbeam",
    "tempfile",
];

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
/// `\` escapes in `"..."` and `b"..."` (plain strings may span lines, so this
/// runs to the closing quote across newlines), raw strings `r"..."`, `r#"..."#`
/// (any number of `#`, also with a `br` or `cr` prefix), byte chars `b'x'`,
/// C strings `c"..."` / `cr"..."`, char literals `'c'` (any one char, whatever
/// its UTF-8 width) and `'\x'`-style escapes; a lone `'a` (a lifetime) stays.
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
        } else if (chars[i] == 'b' || chars[i] == 'c') && bare {
            match prefixed_literal_end(&chars, i) {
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

/// The compact view of blanked text, for pattern matching and use-tree
/// parsing: drop all whitespace, but keep one space between two identifier
/// chars that whitespace separated, so `async fn` and `use std` stay apart
/// while `std :: fs`, `Instant :: now` and `fut . await` collapse to their
/// token form. Returns the compact text plus, for every compact char, the
/// 1-based line of the source char it came from (a kept space: the line of
/// the source char before the whitespace run). Hit line numbers come from
/// that map, which fixes the char/byte mismatch the old byte-offset
/// `line_starts` had for multi-byte chars.
fn compact_view(blank: &str) -> (String, Vec<usize>) {
    let src: Vec<char> = blank.chars().collect();
    let mut src_line = vec![1usize; src.len()];
    let mut line = 1usize;
    for (i, &c) in src.iter().enumerate() {
        src_line[i] = line;
        if c == '\n' {
            line += 1;
        }
    }
    let mut compact = String::new();
    let mut lines = Vec::new();
    let mut i = 0;
    while i < src.len() {
        if src[i].is_whitespace() {
            let mut j = i;
            while j < src.len() && src[j].is_whitespace() {
                j += 1;
            }
            if i > 0 && j < src.len() && is_ident_char(src[i - 1]) && is_ident_char(src[j]) {
                compact.push(' ');
                lines.push(src_line[i - 1]);
            }
            i = j;
        } else {
            compact.push(src[i]);
            lines.push(src_line[i]);
            i += 1;
        }
    }
    (compact, lines)
}

/// Blanks the block comment starting at `start` (nested `/* */` included),
/// including the `/*` `*/` delimiters, keeping newlines; returns the index
/// just past the comment.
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
            i += 1;
        }
    }
    blank_range(chars, start, i);
    i
}

/// End of the `"..."` literal starting at `start`. Plain string literals can
/// span lines, so this runs to the closing `"` across newlines (honouring `\`
/// escapes); an unterminated literal runs to the end of the text.
fn string_end(chars: &[char], start: usize) -> usize {
    let mut j = start + 1;
    while j < chars.len() {
        match chars[j] {
            '\\' => j += 2,
            '"' => return j + 1,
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

/// End of the byte/C literal starting at `start` (a `b` or `c`): `b"..."`,
/// `br"..."`, `b'x'`, `c"..."` or `cr"..."` (raw C strings included, any
/// number of `#`); `None` if there is none.
fn prefixed_literal_end(chars: &[char], start: usize) -> Option<usize> {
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
        // Any other single char is exactly one element of `chars`, whatever
        // its UTF-8 width: `'é'` closes at `start + 2`, not at a byte offset.
        Some(_) => {
            if chars.get(start + 2) == Some(&'\'') {
                Some(start + 3)
            } else {
                None
            }
        }
        None => None,
    }
}

/// Offsets of `pattern` in `text` (the compact view, see [`compact_view`]) as
/// whole tokens: the char before the match and the char after it must not be
/// an identifier char (`[A-Za-z0-9_]`), so `tokio_util` and `random` do not
/// match `tokio::`/`rand::`, and `println!` does not count as `print!`. A
/// pattern that starts with `.` or ends with `!`/`::` uses the same rule on
/// its alphanumeric end only: for `.await` the char before is ignored
/// (`fut.await` matches) but the char after must not be an identifier char
/// (`Router.await_model` does not match); for `println!` and `log::` the char
/// before must not be an identifier char.
fn whole_token_matches(text: &str, pattern: &str) -> Vec<usize> {
    let chars: Vec<char> = text.chars().collect();
    let pat: Vec<char> = pattern.chars().collect();
    let first_alnum = pat.iter().position(char::is_ascii_alphanumeric).unwrap_or_default();
    let last_alnum = pat.iter().rposition(char::is_ascii_alphanumeric).unwrap_or_default();
    let mut hits = Vec::new();
    let mut i = 0;
    while i + pat.len() <= chars.len() {
        if chars[i..i + pat.len()] == pat[..] {
            let lead_ok = first_alnum > 0 || i == 0 || !is_ident_char(chars[i - 1]);
            let end = i + pat.len();
            let trail_ok = last_alnum + 1 < pat.len() || end == chars.len() || !is_ident_char(chars[end]);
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

/// Spans `[start, end)` of every `use` *import* item in `text`: from the `u` of
/// the whole-token `use` keyword (an optional `pub`/`pub(...)` in front of it
/// changes nothing below the `use`) through the item's `;`, or the end of the
/// text when unterminated. A `use` starts an import only when, after optional
/// whitespace in the compact view, the next char is an identifier start, `:`
/// (leading `::`) or `{`: a `use<'a>` precise capture is code, not an import,
/// and its span would swallow the code that follows. Use items are expanded by
/// [`use_tree_hits`]; the plain scan drops a hit inside a use span only when
/// the expander reported a hit for that same span. A `use` inside a comment or
/// string is already blanked.
fn use_item_spans(text: &[char]) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut i = 0;
    while i + 3 <= text.len() {
        let whole = text[i..i + 3] == ['u', 's', 'e']
            && (i == 0 || !is_ident_char(text[i - 1]))
            && (i + 3 == text.len() || !is_ident_char(text[i + 3]));
        if !whole {
            i += 1;
            continue;
        }
        let mut j = i + 3;
        while j < text.len() && text[j].is_whitespace() {
            j += 1;
        }
        let starts_import = match text.get(j) {
            Some(&c) => c.is_alphabetic() || c == '_' || c == ':' || c == '{',
            None => false,
        };
        if !starts_import {
            i += 1;
            continue;
        }
        let end = match text[i + 3..].iter().position(|&c| c == ';') {
            Some(off) => i + 3 + off + 1,
            None => text.len(),
        };
        spans.push((i, end));
        i = end;
    }
    spans
}

/// Skips forward to the next `,`, `}` or `;` (or the end): the recovery for a
/// `use` tree that cannot be parsed, so parsing always makes progress.
fn skip_use_tree_garbage(text: &[char], mut i: usize, end: usize) -> usize {
    while i < end && text[i] != ',' && text[i] != '}' && text[i] != ';' {
        i += 1;
    }
    i
}

/// Parses one `use` tree item at `i` (a `segment`, a `segment::...` chain, a
/// `{ ... }` group or a `*`), appending every full path the item denotes to
/// `out` as (segment, offset-of-segment-start) lists. `prefix` is the path
/// accumulated so far; it is restored before returning. `as x` renames and
/// `self` are dropped (they do not change the imported path:
/// `use std::{sync::{mpsc, Arc}, fs as f, io::{self}}` denotes `std::sync::mpsc`,
/// `std::sync::Arc`, `std::fs`, `std::io`). Returns the index after the item.
fn parse_use_item(
    text: &[char],
    mut i: usize,
    end: usize,
    prefix: &mut Vec<(String, usize)>,
    out: &mut Vec<Vec<(String, usize)>>,
) -> usize {
    i = skip_ws(text, i);
    if i >= end {
        return i;
    }
    if text[i] == '{' {
        i += 1;
        let mark = prefix.len();
        loop {
            i = skip_ws(text, i);
            if i >= end {
                break;
            }
            if text[i] == '}' {
                i += 1;
                break;
            }
            i = parse_use_item(text, i, end, prefix, out);
            i = skip_ws(text, i);
            if i < end && text[i] == ',' {
                i += 1;
            } else {
                break;
            }
        }
        prefix.truncate(mark);
        return i;
    }
    if text[i] == '*' {
        let mut path = prefix.clone();
        path.push(("*".to_string(), i));
        out.push(path);
        return i + 1;
    }
    let seg_start = i;
    let seg_end = ident_end(text, seg_start);
    if seg_end == seg_start {
        return skip_use_tree_garbage(text, seg_start, end);
    }
    let name: String = text[seg_start..seg_end].iter().copied().collect();
    let j = skip_ws(text, seg_end);
    // `as x` rename: the path ends at the segment before the rename.
    if ident_is(text, j, "as") {
        let mut path = prefix.clone();
        if name != "self" {
            path.push((name, seg_start));
        }
        if !path.is_empty() {
            out.push(path);
        }
        let after_as = ident_end(text, j);
        let renamed = skip_ws(text, after_as);
        let renamed_end = ident_end(text, renamed);
        return if renamed_end > renamed { renamed_end } else { after_as };
    }
    // `::` continuation: the segment joins the path (`self` collapses onto it).
    if text.get(j) == Some(&':') && text.get(j + 1) == Some(&':') {
        let is_self = name == "self";
        if !is_self {
            prefix.push((name, seg_start));
        }
        let next = parse_use_item(text, skip_ws(text, j + 2), end, prefix, out);
        if !is_self {
            prefix.pop();
        }
        return next;
    }
    // Leaf: the path ends at this segment.
    let mut path = prefix.clone();
    if name != "self" {
        path.push((name, seg_start));
    }
    if !path.is_empty() {
        out.push(path);
    }
    j
}

/// Classifies one expanded `use` path into a hit: (a) it equals or starts with
/// a banned `std` path ([`USE_BANNED_STD`]) — a glob under or equal to one
/// counts too —, (b) it imports the whole `std` or `std::sync` module, which
/// hides banned children (`use std as s;`, `use std::sync;`,
/// `use std::sync as s;`, `use std::*;`, `use std::sync::*;`), or (c) its first
/// segment is a banned crate ([`USE_BANNED_CRATES`], or starts with
/// `crossbeam_`, e.g. `crossbeam_channel`). Returns the offset of the leaf
/// segment (so a grouped import is reported on the line of the offending
/// segment) and the canonical pattern name: the banned path's pattern, the
/// literal `std module import` for (b), or the crate's `name::` for (c).
fn use_path_hit(path: &[(String, usize)]) -> Option<(usize, String)> {
    let leaf = path.last()?.1;
    let joined = path.iter().map(|(seg, _)| seg.as_str()).collect::<Vec<_>>().join("::");
    if path.last().is_some_and(|(seg, _)| seg == "*") {
        // A glob import hides whatever the prefix module re-exports, so it is
        // judged on the prefix alone: `use std::sync::*;` is the whole-module
        // import, and a glob under or equal to a banned std path is banned there.
        let prefix = path[..path.len() - 1]
            .iter()
            .map(|(seg, _)| seg.as_str())
            .collect::<Vec<_>>()
            .join("::");
        if prefix == "std" || prefix == "std::sync" {
            return Some((leaf, "std module import".to_string()));
        }
        for &(banned, pattern) in USE_BANNED_STD {
            if prefix == banned || prefix.starts_with(&format!("{banned}::")) {
                return Some((leaf, pattern.to_string()));
            }
        }
    }
    if joined == "std" || joined == "std::sync" {
        return Some((leaf, "std module import".to_string()));
    }
    for &(banned, pattern) in USE_BANNED_STD {
        if joined == banned || joined.starts_with(&format!("{banned}::")) {
            return Some((leaf, pattern.to_string()));
        }
    }
    let first = path.first()?.0.as_str();
    if USE_BANNED_CRATES.contains(&first) {
        return Some((leaf, format!("{first}::")));
    }
    if first.starts_with("crossbeam_") {
        return Some((leaf, "crossbeam::".to_string()));
    }
    None
}

/// Hits of the use-tree expander: (index of the use span in `spans` the hit
/// came from, offset, canonical pattern name) for every banned import the `use`
/// items in `spans` (see [`use_item_spans`]) denote once expanded. The whole
/// tree is parsed, so grouped, nested, aliased and `pub` imports are all seen,
/// with arbitrary whitespace between tokens.
fn use_tree_hits(text: &[char], spans: &[(usize, usize)]) -> Vec<(usize, usize, String)> {
    let mut hits = Vec::new();
    for (span, &(start, end)) in spans.iter().enumerate() {
        let mut i = skip_ws(text, start + 3);
        // Optional leading `::`.
        if text.get(i) == Some(&':') && text.get(i + 1) == Some(&':') {
            i = skip_ws(text, i + 2);
        }
        let mut prefix: Vec<(String, usize)> = Vec::new();
        let mut paths: Vec<Vec<(String, usize)>> = Vec::new();
        parse_use_item(text, i, end, &mut prefix, &mut paths);
        for path in &paths {
            if let Some((offset, pattern)) = use_path_hit(path) {
                hits.push((span, offset, pattern));
            }
        }
    }
    hits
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
/// allow whose file does not exist, an allow whose pattern is not a banned
/// pattern name, an exempt module that no longer exists).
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

    let mut seen: BTreeSet<(&str, &str)> = BTreeSet::new();
    for allow in &table.allow {
        if !reasons.contains_key(allow.pattern.as_str()) {
            violations.push(format!(
                "allow entry `{}` for {} in tools/router-purity.toml: unknown pattern: `{}` is not a banned pattern name (see BANNED, `std module import` included): fix the typo",
                allow.pattern, allow.file, allow.pattern
            ));
        }
        if !files.iter().any(|(path, _)| *path == allow.file) {
            violations.push(format!(
                "allow entry `{}` for {} in tools/router-purity.toml: no such file in the scanned tree",
                allow.pattern, allow.file
            ));
        }
        if !seen.insert((allow.file.as_str(), allow.pattern.as_str())) {
            violations.push(format!(
                "allow entry `{}` for {} in tools/router-purity.toml: duplicate allow: the same file and pattern are listed twice; keep one entry with the exact count",
                allow.pattern, allow.file
            ));
        }
        if is_exempt(&allow.file, &table.exempt) {
            violations.push(format!(
                "allow entry `{}` for {} in tools/router-purity.toml: exempt files need no allow: remove the entry",
                allow.pattern, allow.file
            ));
        }
    }

    for (path, text) in files {
        if is_exempt(path, &table.exempt) {
            continue;
        }
        let blank = blank_comments_and_literals(text);
        let (compact, lines) = compact_view(&blank);
        let mut hits: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let compact_chars: Vec<char> = compact.chars().collect();
        let use_spans = use_item_spans(&compact_chars);
        let tree_hits = use_tree_hits(&compact_chars, &use_spans);
        // A use span whose expansion reported a hit is counted once, by the
        // expander: the plain scan drops the hits inside that span. A span
        // whose expansion found nothing still has its plain hits counted.
        let expanded: BTreeSet<usize> = tree_hits.iter().map(|&(span, _, _)| span).collect();
        for &(pattern, _) in BANNED {
            for offset in whole_token_matches(&compact, pattern) {
                let in_expanded_span = use_spans
                    .iter()
                    .enumerate()
                    .any(|(span, &(s, e))| s <= offset && offset < e && expanded.contains(&span));
                if in_expanded_span {
                    continue;
                }
                hits.entry(pattern.to_string()).or_default().push(offset);
            }
        }
        for (_, offset, pattern) in &tree_hits {
            hits.entry(pattern.clone()).or_default().push(*offset);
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
                let line = lines[*offset];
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
    assert!(violations[0].contains("::now"), "{violations:?}");
}

#[test]
fn aliased_instant_now_fails() {
    let files = fixture_files(&[("f.rs", "use std::time::Instant as I; fn f() { I::now(); }\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("::now"), "{violations:?}");
}

#[test]
fn nowhere_passes() {
    let files = fixture_files(&[("f.rs", "let now = 1; let t = nowhere();\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn nowhere_path_passes() {
    let files = fixture_files(&[("f.rs", "let t = clock::nowhere();\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn system_time_fails() {
    let files = fixture_files(&[("f.rs", "let t = SystemTime::now();\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 2, "unexpected violations: {violations:?}");
    assert!(violations.iter().any(|v| v.contains("SystemTime")), "{violations:?}");
    assert!(violations.iter().any(|v| v.contains("::now")), "{violations:?}");
}

#[test]
fn elapsed_fails() {
    let files = fixture_files(&[("f.rs", "if now.elapsed() > d {}\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("f.rs:1:"), "{violations:?}");
    assert!(violations[0].contains(".elapsed"), "{violations:?}");
}

#[test]
fn elapsed_ms_field_access_passes() {
    let files = fixture_files(&[("f.rs", "let x = s.elapsed_ms;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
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
fn grouped_nested_sync_mpsc_fails() {
    let files = fixture_files(&[("f.rs", "use std::{sync::mpsc};\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std::sync::mpsc"), "{violations:?}");
}

#[test]
fn grouped_double_nested_sync_mpsc_fails() {
    let files = fixture_files(&[("f.rs", "use std::{sync::{mpsc, Arc}};\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std::sync::mpsc"), "{violations:?}");
}

#[test]
fn std_future_import_fails() {
    let files = fixture_files(&[("f.rs", "use std::future::Future;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std::future"), "{violations:?}");
}

#[test]
fn std_task_grouped_import_fails_per_name() {
    let files = fixture_files(&[("f.rs", "use std::task::{Context, Poll};\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 2, "unexpected violations: {violations:?}");
    assert!(violations.iter().all(|v| v.contains("std::task")), "{violations:?}");
}

#[test]
fn sync_mpmc_channel_fails() {
    let files = fixture_files(&[("f.rs", "let (t, r) = std::sync::mpmc::channel();\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std::sync::mpmc"), "{violations:?}");
}

#[test]
fn std_os_import_fails() {
    let files = fixture_files(&[("f.rs", "use std::os::unix::fs::PermissionsExt;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std::os"), "{violations:?}");
}

#[test]
fn leading_colon_grouped_fs_fails() {
    let files = fixture_files(&[("f.rs", "use ::std::{fs};\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std::fs"), "{violations:?}");
}

#[test]
fn std_module_import_fails() {
    let files = fixture_files(&[("f.rs", "use std as s;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std module import"), "{violations:?}");
}

#[test]
fn std_sync_module_import_fails() {
    let files = fixture_files(&[("f.rs", "use std::sync;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std module import"), "{violations:?}");
}

#[test]
fn std_sync_aliased_module_import_fails() {
    let files = fixture_files(&[("f.rs", "use std::sync as s;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std module import"), "{violations:?}");
}

#[test]
fn std_sync_glob_import_fails() {
    let files = fixture_files(&[("f.rs", "use std::sync::*;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std module import"), "{violations:?}");
}

#[test]
fn std_glob_import_fails() {
    let files = fixture_files(&[("f.rs", "use std::*;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std module import"), "{violations:?}");
}

#[test]
fn std_sync_braced_glob_import_fails() {
    let files = fixture_files(&[("f.rs", "use std::sync::{*};\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std module import"), "{violations:?}");
}

#[test]
fn std_braced_glob_import_fails() {
    let files = fixture_files(&[("f.rs", "use std::{*};\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std module import"), "{violations:?}");
}

#[test]
fn std_fs_glob_import_fails() {
    let files = fixture_files(&[("f.rs", "use std::fs::*;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std::fs"), "{violations:?}");
}

#[test]
fn std_io_prelude_glob_import_fails() {
    let files = fixture_files(&[("f.rs", "use std::io::prelude::*;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std::io"), "{violations:?}");
}

#[test]
fn std_collections_glob_import_passes() {
    let files = fixture_files(&[("f.rs", "use std::collections::*;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn crate_glob_import_passes() {
    let files = fixture_files(&[("f.rs", "use crate::core::types::*;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn precise_capture_use_does_not_hide_code() {
    let files = fixture_files(&[(
        "f.rs",
        "fn f() -> impl Iterator<Item = u8> + use<'a> { tokio::spawn(x); }\n",
    )]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("tokio"), "{violations:?}");
}

#[test]
fn use_std_fs_import_is_counted_once() {
    let files = fixture_files(&[("f.rs", "use std::fs;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std::fs"), "{violations:?}");
}

#[test]
fn pub_use_std_fs_io_import_is_counted_per_name() {
    let files = fixture_files(&[("f.rs", "pub use std::{fs, io};\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 2, "unexpected violations: {violations:?}");
    assert!(violations.iter().any(|v| v.contains("std::fs")), "{violations:?}");
    assert!(violations.iter().any(|v| v.contains("std::io")), "{violations:?}");
}

#[test]
fn log_crate_alias_import_fails() {
    let files = fixture_files(&[("f.rs", "use log as l;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("log::"), "{violations:?}");
}

#[test]
fn futures_executor_fails() {
    let files = fixture_files(&[("f.rs", "futures::executor::block_on(f);\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("futures::"), "{violations:?}");
}

#[test]
fn crossbeam_channel_import_fails() {
    let files = fixture_files(&[("f.rs", "use crossbeam_channel::unbounded;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("crossbeam::"), "{violations:?}");
}

#[test]
fn tempfile_fails() {
    let files = fixture_files(&[("f.rs", "let d = tempfile::tempdir();\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("tempfile::"), "{violations:?}");
}

#[test]
fn poll_queue_and_futures_variable_pass() {
    let files = fixture_files(&[("f.rs", "fn poll_queue() {}\nlet futures = 3;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn actor_prefix_file_is_not_exempt() {
    let files = fixture_files(&[
        ("actor.rs", "pub fn a() {}\n"),
        ("actor_x.rs", "fn b() { tokio::spawn(f); }\n"),
    ]);
    let violations = find_violations(&files, &fixture_table(&["actor"], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("actor_x.rs:1:"), "{violations:?}");
}

#[test]
fn spaced_std_fs_fails() {
    let files = fixture_files(&[("f.rs", "let b = std :: fs::read(p);\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("f.rs:1:"), "{violations:?}");
    assert!(violations[0].contains("std::fs"), "{violations:?}");
}

#[test]
fn spaced_instant_now_fails() {
    let files = fixture_files(&[("f.rs", "let t = Instant :: now();\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("::now"), "{violations:?}");
}

#[test]
fn spaced_await_fails() {
    let files = fixture_files(&[("f.rs", "let y = fut . await;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains(".await"), "{violations:?}");
}

#[test]
fn spaced_grouped_fs_fails() {
    let files = fixture_files(&[("f.rs", "use std :: {fs};\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std::fs"), "{violations:?}");
}

#[test]
fn comment_inside_group_fs_fails() {
    let files = fixture_files(&[("f.rs", "use std::{/*c*/ fs};\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("std::fs"), "{violations:?}");
}

#[test]
fn multibyte_before_hit_reports_line_two() {
    let files = fixture_files(&[("f.rs", "let é = 1;\ntokio::spawn(f);\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("f.rs:2:"), "{violations:?}");
}

#[test]
fn raw_string_with_hashes_passes() {
    let files = fixture_files(&[("f.rs", "let r = r##\"a\"# tokio::x\"##;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn router_await_model_passes() {
    let files = fixture_files(&[("f.rs", "router.await_model(x);\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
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
fn multiline_string_with_code_after_fails_on_line_three() {
    let files = fixture_files(&[("f.rs", "let m = \"a\nb\";\nlet t = std::fs::read(p);\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("f.rs:3:"), "{violations:?}");
    assert!(violations[0].contains("std::fs"), "{violations:?}");
}

#[test]
fn multiline_string_with_banned_text_passes() {
    let files = fixture_files(&[("f.rs", "let m = \"usage:\n tokio::spawn and std::fs\n\";\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn double_quote_in_char_literal_does_not_open_a_string() {
    let files = fixture_files(&[("f.rs", "let q = '\"'; tokio::spawn(f);\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("f.rs:1:"), "{violations:?}");
    assert!(violations[0].contains("tokio"), "{violations:?}");
}

#[test]
fn multibyte_char_literal_then_string_passes() {
    let files = fixture_files(&[("f.rs", "let a = ('é', \"tokio::x\");\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn c_string_passes() {
    let files = fixture_files(&[("f.rs", "let c = c\"tokio::x\";\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn raw_c_string_passes() {
    let files = fixture_files(&[("f.rs", "let s = cr#\"a\"b tokio\"#;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn lifetimes_survive_blanking() {
    let src = "fn f<'a>(x: &'a str) -> &'a str { x } // tokio\n";
    let files = fixture_files(&[("f.rs", src)]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
    let blank = blank_comments_and_literals(src);
    assert!(blank.contains("'a"), "blanked text lost the lifetime: {blank:?}");
}

#[test]
fn whole_token_rule_passes() {
    let files = fixture_files(&[("f.rs", "let a = tokio_util::x();\nlet b = random();\nmy_println!();\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn dbg_macro_fails() {
    let files = fixture_files(&[("f.rs", "dbg!(x);\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("dbg!"), "{violations:?}");
}

#[test]
fn macro_use_extern_crate_log_fails_twice() {
    let files = fixture_files(&[("f.rs", "#[macro_use] extern crate log;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 2, "unexpected violations: {violations:?}");
    assert!(violations.iter().any(|v| v.contains("macro_use")), "{violations:?}");
    assert!(violations.iter().any(|v| v.contains("extern crate")), "{violations:?}");
}

#[test]
fn tokio_test_attribute_fails() {
    let files = fixture_files(&[("f.rs", "#[tokio::test]\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("tokio::"), "{violations:?}");
}

#[test]
fn use_tracing_debug_fails() {
    let files = fixture_files(&[("f.rs", "use tracing::debug;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("tracing::"), "{violations:?}");
}

#[test]
fn bare_rand_fn_passes() {
    let files = fixture_files(&[("f.rs", "fn rand() {}\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn let_tracing_passes() {
    let files = fixture_files(&[("f.rs", "let tracing = 1;\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn log_field_and_access_pass() {
    let files = fixture_files(&[("f.rs", "struct S { log: u8 }\nfn f(s: &S) -> u8 { s.log }\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn lifetime_named_rand_passes() {
    let files = fixture_files(&[("f.rs", "fn f<'rand>(x: &'rand u8) {}\n")]);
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
    let table = fixture_table(&[], vec![fixture_allow("driver.rs", "::now", 1, "fixture")]);
    let violations = find_violations(&files, &table);
    assert!(violations.is_empty(), "unexpected violations: {violations:?}");
}

#[test]
fn allow_too_many_fails() {
    let files = fixture_files(&[("f.rs", "a();\nInstant::now();\nInstant::now();\n")]);
    let table = fixture_table(&[], vec![fixture_allow("f.rs", "::now", 1, "fixture")]);
    let violations = find_violations(&files, &table);
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("f.rs:3:"), "{violations:?}");
}

#[test]
fn allow_too_few_fails_with_lower_the_count() {
    let files = fixture_files(&[("f.rs", "fn x() {}\n")]);
    let table = fixture_table(&[], vec![fixture_allow("f.rs", "::now", 1, "fixture")]);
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
    let table = fixture_table(&[], vec![fixture_allow("nosuch.rs", "tokio::", 1, "fixture")]);
    let violations = find_violations(&files, &table);
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("nosuch.rs"), "{violations:?}");
}

#[test]
fn duplicate_allow_fails() {
    let files = fixture_files(&[("f.rs", "let t = Instant::now();\n")]);
    let table = fixture_table(
        &[],
        vec![
            fixture_allow("f.rs", "::now", 1, "fixture"),
            fixture_allow("f.rs", "::now", 1, "fixture"),
        ],
    );
    let violations = find_violations(&files, &table);
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("duplicate allow"), "{violations:?}");
}

#[test]
fn allow_on_exempt_file_fails() {
    let files = fixture_files(&[("actor/x.rs", "fn a() { tokio::spawn(f); }\n")]);
    let table = fixture_table(&["actor"], vec![fixture_allow("actor/x.rs", "tokio::", 1, "fixture")]);
    let violations = find_violations(&files, &table);
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("exempt files need no allow"), "{violations:?}");
}

#[test]
fn allow_unknown_pattern_fails() {
    let files = fixture_files(&[("f.rs", "fn x() {}\n")]);
    let table = fixture_table(&[], vec![fixture_allow("f.rs", "Instant::now", 0, "fixture")]);
    let violations = find_violations(&files, &table);
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(
        violations[0].contains("allow entry `Instant::now` for f.rs"),
        "{violations:?}"
    );
    assert!(violations[0].contains("unknown pattern"), "{violations:?}");
}

#[test]
fn hit_line_number_is_reported() {
    let files = fixture_files(&[("hit.rs", "fn a() {}\nfn b() {}\ntokio::spawn(f);\n")]);
    let violations = find_violations(&files, &fixture_table(&[], Vec::new()));
    assert_eq!(violations.len(), 1, "unexpected violations: {violations:?}");
    assert!(violations[0].contains("hit.rs:3:"), "{violations:?}");
}
