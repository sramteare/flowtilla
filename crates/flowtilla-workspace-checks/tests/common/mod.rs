//! Shared helpers for the integration tests that drive cargo-modules and scan
//! source text (`tests/cycles.rs`, `tests/layers.rs`). Kept in a subdirectory
//! file and pulled in with `#[path]` so the tests do not duplicate it (the `dup`
//! step fails on a 12-line clone; a subdirectory file is not a cargo test
//! target, so an unused helper here cannot trip `-D warnings`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::PathBuf;
use std::process::Command;

/// The workspace root, relative to this crate's manifest directory.
pub fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Fail (never silently skip) when `cargo-modules` is not installed.
pub fn assert_cargo_modules_present() {
    let out = Command::new("cargo")
        .args(["modules", "--version"])
        .current_dir(workspace_root())
        .output()
        .expect("cannot run cargo (is cargo on PATH?)");
    assert!(
        out.status.success(),
        "cargo-modules is not installed; install it with `cargo install cargo-modules`.\ncargo output:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The crate root node id from the DOT (the node annotated `// "crate" node`).
pub fn crate_root_node(dot: &str) -> String {
    for line in dot.lines() {
        if line.contains("// \"crate\" node") {
            if let Some(id) = quoted_fields(line).into_iter().next() {
                return id;
            }
        }
    }
    panic!("no `crate` node found in cargo-modules DOT output");
}

/// The set of module node ids as crate-relative paths (`"crate"` for the root,
/// `"core"`, `"core::types"`, ...). Node ids are the ones annotated `// "mod"
/// node` plus the crate node.
pub fn module_set(dot: &str, root: &str) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    set.insert("crate".to_string());
    for line in dot.lines() {
        if !line.contains("// \"mod\" node") {
            continue;
        }
        if let Some(id) = quoted_fields(line).into_iter().next() {
            set.insert(rel_path(&id, root));
        }
    }
    set
}

/// A parsed edge: two node ids and the label (`"uses"`, `"owns"`, ...).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Edge {
    pub from: String,
    pub to: String,
    pub label: String,
}

/// Parse every edge line (a line containing `->`) out of the DOT. Fails (names
/// the line) on a `->` line it cannot parse, so a cargo-modules format change
/// fails loudly instead of silently yielding no edges.
pub fn parse_edges(dot: &str) -> Result<Vec<Edge>, String> {
    let mut edges = Vec::new();
    for line in dot.lines() {
        if !line.contains("->") {
            continue;
        }
        let fields = quoted_fields(line);
        let label = edge_label(line).ok_or_else(|| format!("edge line has no label=\"..\": {line}"))?;
        if fields.len() < 2 {
            return Err(format!("edge line has fewer than two quoted nodes: {line}"));
        }
        edges.push(Edge {
            from: fields[0].clone(),
            to: fields[1].clone(),
            label: label.to_string(),
        });
    }
    Ok(edges)
}

/// `crate::core::state` -> `core::state`; the crate root -> `crate`.
pub fn rel_path(node: &str, root: &str) -> String {
    if node == root {
        "crate".to_string()
    } else if let Some(rest) = node.strip_prefix(&format!("{root}::")) {
        rest.to_string()
    } else {
        node.to_string()
    }
}

/// The module containing a node id: a module node maps to itself, an item node
/// maps to the deepest module that is a prefix of it.
pub fn containing_module(node: &str, root: &str, modules: &BTreeSet<String>) -> String {
    let rel = rel_path(node, root);
    if modules.contains(&rel) {
        return rel;
    }
    let mut parts: Vec<&str> = rel.split("::").collect();
    while parts.len() > 1 {
        parts.pop();
        let candidate = parts.join("::");
        if modules.contains(&candidate) {
            return candidate;
        }
    }
    "crate".to_string()
}

/// The crate-relative edges of one label, with each endpoint mapped to the
/// module that contains it (self-edges kept; callers drop them if needed).
pub fn module_edges(edges: &[Edge], label: &str, root: &str, modules: &BTreeSet<String>) -> Vec<(String, String)> {
    edges
        .iter()
        .filter(|e| e.label == label)
        .map(|e| {
            (
                containing_module(&e.from, root, modules),
                containing_module(&e.to, root, modules),
            )
        })
        .collect()
}

/// Cycles (SCCs of two or more modules) in a directed module graph. Self-edges
/// are ignored. Returns each cycle as a sorted list of module names.
#[must_use]
pub fn graph_cycles(edges: &[(String, String)]) -> Vec<Vec<String>> {
    let mut nodes: BTreeSet<&str> = BTreeSet::new();
    for (from, to) in edges {
        nodes.insert(from);
        nodes.insert(to);
    }
    let names: Vec<&str> = nodes.into_iter().collect();
    let index_of: BTreeMap<&str, usize> = names.iter().enumerate().map(|(i, n)| (*n, i)).collect();
    let n = names.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (from, to) in edges {
        if from == to {
            continue;
        }
        adj[index_of[from.as_str()]].push(index_of[to.as_str()]);
    }
    tarjan_scc(n, &adj)
        .into_iter()
        .filter(|scc| scc.len() >= 2)
        .map(|scc| {
            let mut names_in = scc.iter().map(|&i| names[i].to_string()).collect::<Vec<_>>();
            names_in.sort();
            names_in
        })
        .collect()
}

/// One concrete cycle of a directed graph, as the node sequence that closes on
/// itself (`["a", "b", "a"]` for `a -> b -> a`); `None` when the graph is
/// acyclic. Self-edges are ignored. A shortest cycle is returned and, among the
/// equal-length ones, the alphabetically smallest path, so a failing run always
/// names the same path.
#[must_use]
pub fn graph_shortest_cycle(edges: &[(String, String)]) -> Option<Vec<String>> {
    let mut neighbours: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    let mut nodes: BTreeSet<&str> = BTreeSet::new();
    for (from, to) in edges {
        nodes.insert(from);
        nodes.insert(to);
        if from != to {
            neighbours.entry(from).or_default().insert(to);
        }
    }
    let mut best: Option<Vec<String>> = None;
    // One BFS per node: the shortest cycle through that node is the shortest
    // `start -> .. -> here` plus the closing `here -> start` edge.
    for &start in &nodes {
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        let mut previous: BTreeMap<&str, &str> = BTreeMap::new();
        let mut queue: VecDeque<(&str, usize)> = VecDeque::new();
        seen.insert(start);
        queue.push_back((start, 0));
        while let Some((here, depth)) = queue.pop_front() {
            let Some(neighbour_list) = neighbours.get(here) else {
                continue;
            };
            for &next in neighbour_list {
                if next == start {
                    let mut path = path_back_to_start(&previous, start, here);
                    path.push(start.to_string());
                    if is_improvement(best.as_ref(), &path) {
                        best = Some(path);
                    }
                    continue;
                }
                if seen.insert(next) {
                    previous.insert(next, here);
                    queue.push_back((next, depth + 1));
                }
            }
        }
    }
    best
}

/// The path `start -> .. -> from` built from a BFS predecessor map, `from` last.
fn path_back_to_start<'a>(previous: &BTreeMap<&'a str, &'a str>, start: &'a str, from: &'a str) -> Vec<String> {
    let mut reversed = vec![from.to_string()];
    let mut cursor = from;
    while cursor != start {
        let Some(&parent) = previous.get(cursor) else { break };
        reversed.push(parent.to_string());
        cursor = parent;
    }
    reversed.reverse();
    reversed
}

/// `true` when `candidate` beats `best`: shorter, or as long and
/// alphabetically smaller (the tie-break keeps the reported path deterministic).
fn is_improvement(best: Option<&Vec<String>>, candidate: &[String]) -> bool {
    match best {
        None => true,
        Some(current) => {
            candidate.len() < current.len() || (candidate.len() == current.len() && candidate < current.as_slice())
        }
    }
}

/// Tarjan's strongly-connected-components algorithm (iterative) over an
/// index-based adjacency list, returning each component as a list of node
/// indices.
fn tarjan_scc(n: usize, adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut index = vec![usize::MAX; n];
    let mut low = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut next_neighbour = vec![0usize; n];
    let mut counter = 0usize;
    let mut sccs = Vec::new();

    for start in 0..n {
        if index[start] != usize::MAX {
            continue;
        }
        let mut work: Vec<usize> = vec![start];
        index[start] = counter;
        low[start] = counter;
        counter += 1;
        stack.push(start);
        on_stack[start] = true;

        while let Some(&v) = work.last() {
            let neighbours = &adj[v];
            let mut descended = false;
            while next_neighbour[v] < neighbours.len() {
                let w = neighbours[next_neighbour[v]];
                next_neighbour[v] += 1;
                if index[w] == usize::MAX {
                    index[w] = counter;
                    low[w] = counter;
                    counter += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    work.push(w);
                    descended = true;
                    break;
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
            }
            if descended {
                continue;
            }
            work.pop();
            if let Some(&parent) = work.last() {
                low[parent] = low[parent].min(low[v]);
            }
            if low[v] == index[v] {
                let mut component = Vec::new();
                while let Some(w) = stack.pop() {
                    on_stack[w] = false;
                    component.push(w);
                    if w == v {
                        break;
                    }
                }
                sccs.push(component);
            }
        }
    }
    sccs
}

/// The first two double-quoted fields of a line, in order.
pub fn quoted_fields(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '"' {
            continue;
        }
        let mut field = String::new();
        for c in chars.by_ref() {
            if c == '"' {
                break;
            }
            field.push(c);
        }
        out.push(field);
        if out.len() == 2 {
            break;
        }
    }
    out
}

/// The `label=".."` value on an edge line, if present.
fn edge_label(line: &str) -> Option<&str> {
    let after = line.split_once("label=\"")?.1;
    after.split('"').next()
}

// ---------------------------------------------------------- text scanning ----

/// Remove `//` and `/* */` comments (block comments may nest) and string,
/// raw-string, byte-string and char literals, so a `crate::foo` path inside a
/// comment or string is not counted as a reference. Newlines inside a blanked
/// comment or raw string are kept, so line numbers of what survives line up
/// with the source.
///
/// A `'` opens a char literal only when a closing `'` follows exactly one char
/// or one escape (`'x'`, `'\"'`, `'\n'`, `'\''`); a lifetime (`'a`, `'_`,
/// `'static`) has no such closing quote and is left for the scanners, which
/// never read past an identifier. Without this rule the `"` of a `'"'` char
/// literal opens a "string" that eats the code up to the next real `"` and
/// flips string parity from there on (gate review D-M1).
#[must_use]
pub fn strip_comments_and_strings(src: &str) -> String {
    strip(src, false)
}

/// `src` with its comments removed and its string, raw-string, byte-string and
/// char literals KEPT verbatim: the reading an attribute value needs
/// (`#[path = "x.rs"]` - gate review R1: on the fully stripped text the value
/// is gone). Literal boundaries follow the same rules as
/// [`strip_comments_and_strings`], so a `//` inside a string is not a comment.
#[must_use]
pub fn strip_comments(src: &str) -> String {
    strip(src, true)
}

fn strip(src: &str, keep_strings: bool) -> String {
    let chars: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut prev_ident = false;
    let is_ident = |c: char| c.is_alphanumeric() || c == '_';
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        if c == '/' && next == Some('/') {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            prev_ident = false;
            continue;
        }
        if c == '/' && next == Some('*') {
            i += 2;
            let mut depth = 1usize;
            while i < chars.len() && depth > 0 {
                if chars[i] == '/' && chars.get(i + 1) == Some(&'*') {
                    depth += 1;
                    i += 2;
                } else if chars[i] == '*' && chars.get(i + 1) == Some(&'/') {
                    depth -= 1;
                    i += 2;
                } else {
                    if chars[i] == '\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
            prev_ident = false;
            continue;
        }
        // A byte raw string `br"..."` / `br#"..."#`: the `b` makes the `r` an
        // identifier char, so the raw-string rule below never sees it.
        if c == 'b' && !prev_ident && next == Some('r') && looks_like_raw_string_start(&chars, i + 1) {
            let start = i;
            let mut blanked = String::new();
            i = skip_raw_string(&chars, i + 1, &mut blanked);
            keep_or_blank(&mut out, &chars[start..i], &blanked, keep_strings);
            prev_ident = false;
            continue;
        }
        if c == 'r' && !prev_ident && looks_like_raw_string_start(&chars, i) {
            let start = i;
            let mut blanked = String::new();
            i = skip_raw_string(&chars, i, &mut blanked);
            keep_or_blank(&mut out, &chars[start..i], &blanked, keep_strings);
            prev_ident = false;
            continue;
        }
        // A char or byte-char literal (not a lifetime): blanked whole.
        if let Some(end) = char_literal_end(&chars, i) {
            if keep_strings {
                out.extend(&chars[i..end]);
            }
            i = end;
            prev_ident = false;
            continue;
        }
        if c == '"' {
            // A plain string, and the tail of a byte string `b"..."`.
            let start = i;
            let mut blanked = String::new();
            i += 1;
            while i < chars.len() {
                if chars[i] == '\\' {
                    // A `\`-newline continuation still ends a line: keep it,
                    // or every line number after it is off by one (R11).
                    if chars.get(i + 1) == Some(&'\n') {
                        blanked.push('\n');
                    }
                    i += 2;
                } else if chars[i] == '"' {
                    i += 1;
                    break;
                } else {
                    if chars[i] == '\n' {
                        blanked.push('\n');
                    }
                    i += 1;
                }
            }
            let end = i.min(chars.len());
            keep_or_blank(&mut out, &chars[start..end], &blanked, keep_strings);
            prev_ident = false;
            continue;
        }
        out.push(c);
        prev_ident = is_ident(c);
        i += 1;
    }
    out
}

/// Push a literal's text: verbatim when the caller keeps strings, else only
/// the newlines the blanking kept (so line numbers survive).
fn keep_or_blank(out: &mut String, literal: &[char], blanked: &str, keep_strings: bool) {
    if keep_strings {
        out.extend(literal);
    } else {
        out.push_str(blanked);
    }
}

fn looks_like_raw_string_start(chars: &[char], mut i: usize) -> bool {
    i += 1; // past 'r'
    while chars.get(i) == Some(&'#') {
        i += 1;
    }
    chars.get(i) == Some(&'"')
}

/// The end (exclusive) of the char literal at `i` (`chars[i] == '\''`), or
/// `None` when `chars[i]` is not a quote or what stands there is a lifetime:
/// `'` must be followed by exactly one char or one `\`-escape and then a
/// closing `'`. `'a` and `'static` (lifetimes) fail the closing-quote test;
/// `'"'`, `'\"'`, `'\n'` and `'\''` (char literals) pass.
fn char_literal_end(chars: &[char], i: usize) -> Option<usize> {
    if chars.get(i) != Some(&'\'') {
        return None;
    }
    let mut j = i + 1;
    if chars.get(j) == Some(&'\\') {
        j += 2;
    } else {
        match chars.get(j) {
            Some(&'\'' | &'\\') | None => return None,
            Some(_) => j += 1,
        }
    }
    if chars.get(j) == Some(&'\'') {
        Some(j + 1)
    } else {
        None
    }
}

/// Skip the raw string starting at `i` (`chars[i] == 'r'`), pushing every
/// newline inside it so line numbers survive, and return the position just
/// past its closing quote (or the end of the source when it never closes).
fn skip_raw_string(chars: &[char], mut i: usize, out: &mut String) -> usize {
    i += 1; // past 'r'
    let mut hashes = 0usize;
    while chars.get(i) == Some(&'#') {
        hashes += 1;
        i += 1;
    }
    i += 1; // past opening '"'
            // Read until '"' followed by `hashes` '#'.
    while i < chars.len() {
        if chars[i] == '"' {
            let mut j = i + 1;
            let mut k = 0;
            while k < hashes && chars.get(j) == Some(&'#') {
                j += 1;
                k += 1;
            }
            if k == hashes {
                return j;
            }
        }
        if chars[i] == '\n' {
            out.push('\n');
        }
        i += 1;
    }
    i
}

/// The parent of a crate-relative module path (`"crate"` has no parent;
/// `"core::state"` -> `Some("core")`; `"driver"` -> `Some("crate")`).
#[must_use]
pub fn parent_module(module: &str) -> Option<String> {
    match module.rfind("::") {
        Some(pos) => Some(module[..pos].to_string()),
        None => {
            if module == "crate" {
                None
            } else {
                Some("crate".to_string())
            }
        }
    }
}

/// Modules referenced by `crate::...` and `super::...` paths in `src` (already
/// comment/string-stripped), from within `current`, mapped to the deepest known
/// module prefix, excluding `current` itself.
///
/// A `super` path is resolved exactly: the leading `super` keyword pops one
/// parent of `current`, and every further leading `super` segment pops one more
/// (`super::super::x` from `routes::openai::chat` is `routes::x`, the
/// grandparent's child - gate review D-M10), a leading `self` segment is a
/// no-op. A run of `super`s that pops past the crate root resolves to nothing.
#[must_use]
pub fn referenced_modules(stripped: &str, current: &str, modules: &BTreeSet<String>) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    for (kind, rest) in path_tokens(stripped) {
        let mut segments: Vec<String> = Vec::new();
        let mut idx = 0usize;
        match kind {
            PathKind::Crate => {}
            PathKind::Super => {
                // The `super` keyword itself: one parent pop.
                let Some(mut cur) = parent_module(current) else {
                    continue;
                };
                // Further leading `super`/`self` segments of the same path.
                let mut unresolved = false;
                while idx < rest.len() && (rest[idx] == "super" || rest[idx] == "self") {
                    if rest[idx] == "super" {
                        if let Some(parent) = parent_module(&cur) {
                            cur = parent;
                        } else {
                            unresolved = true;
                            break;
                        }
                    }
                    idx += 1;
                }
                if unresolved {
                    continue;
                }
                if cur != "crate" {
                    segments.extend(cur.split("::").map(str::to_string));
                }
            }
        }
        segments.extend(rest[idx..].iter().cloned());
        // Longest known-module prefix wins.
        let mut best: Option<String> = None;
        let mut acc: Vec<String> = Vec::new();
        for seg in &segments {
            acc.push(seg.clone());
            let candidate = acc.join("::");
            if modules.contains(&candidate) {
                best = Some(candidate);
            }
        }
        if let Some(module) = best {
            if module != current {
                found.insert(module);
            }
        }
    }
    found
}

#[derive(Clone, Copy)]
enum PathKind {
    Crate,
    Super,
}

/// Emit `(kind, trailing `::`-separated idents)` for each `crate::a::b` or
/// `super::a::b` path token (the `crate`/`super` keyword must be a standalone
/// word, not a suffix of an identifier).
///
/// A `{...}` group is expanded into one token per member, nested groups
/// included (gate review D-H5): `use crate::{holds::H, core::state::S};`
/// emits `crate::holds::H` and `crate::core::state::S`; the old scan stopped
/// at the `{` and saw neither. A member that is `self` or `*`, or one with an
/// `as` alias, yields what its leading segments say (`self`/`*` resolve to no
/// module downstream; the alias's target is ignored).
fn path_tokens(stripped: &str) -> Vec<(PathKind, Vec<String>)> {
    let mut out = Vec::new();
    let chars: Vec<char> = stripped.chars().collect();
    let mut i = 0usize;
    let is_ident = |c: char| c.is_alphanumeric() || c == '_';
    while i < chars.len() {
        let word_start = i;
        while i < chars.len() && is_ident(chars[i]) {
            i += 1;
        }
        if i == word_start {
            i += 1;
            continue;
        }
        let word: String = chars[word_start..i].iter().collect();
        // Must be preceded by a non-identifier char.
        let preceded_ok = word_start == 0 || !is_ident(chars[word_start - 1]);
        if preceded_ok
            && (word == "crate" || word == "super")
            && chars.get(i) == Some(&':')
            && chars.get(i + 1) == Some(&':')
        {
            let kind = if word == "crate" {
                PathKind::Crate
            } else {
                PathKind::Super
            };
            let (alts, end) = path_tail_segments(&chars, i + 2);
            for segs in alts {
                if !segs.is_empty() {
                    out.push((kind, segs));
                }
            }
            // Resume past the whole tail: a `super::super::x` tail contains a
            // `super` that is a segment of this path, not a new path's start.
            i = end;
        }
    }
    out
}

/// Every segment list of the path tail at `j` (just past a `crate::`/`super::`
/// keyword), groups expanded: `a::b` -> `[[a, b]]`; `a::{b, c::d}` ->
/// `[[a, b], [a, c, d]]`; `{b}` -> `[[b]]`; `a::{b::{c, d}}` ->
/// `[[a, b, c], [a, b, d]]`. A tail that starts with neither an identifier
/// nor a `{` (a `*`, a `(`, the end) yields no segment list. The second
/// element is the position the tail ends at (where the caller resumes).
fn path_tail_segments(chars: &[char], j: usize) -> (Vec<Vec<String>>, usize) {
    let is_ident = |c: char| c.is_alphanumeric() || c == '_';
    let mut segs: Vec<String> = Vec::new();
    let mut j = j;
    loop {
        if chars.get(j) == Some(&'{') {
            // A group ends the path: every member is a path of its own,
            // prefixed by the segments read so far.
            let (body_start, body_end) = group_body(chars, j);
            let body: String = chars[body_start..body_end].iter().collect();
            let mut out = Vec::new();
            for member in split_group_members(&body) {
                let member = member.trim();
                if member.is_empty() {
                    continue;
                }
                let mchars: Vec<char> = member.chars().collect();
                let (alts, _) = path_tail_segments(&mchars, 0);
                for alt in alts {
                    let mut combined = segs.clone();
                    combined.extend(alt);
                    out.push(combined);
                }
            }
            let end = if body_end < chars.len() {
                body_end + 1
            } else {
                chars.len()
            };
            return (out, end);
        }
        let s = j;
        while j < chars.len() && is_ident(chars[j]) {
            j += 1;
        }
        if j == s {
            break;
        }
        segs.push(chars[s..j].iter().collect::<String>());
        if chars.get(j) == Some(&':') && chars.get(j + 1) == Some(&':') {
            j += 2;
        } else {
            break;
        }
    }
    let alts = if segs.is_empty() { Vec::new() } else { vec![segs] };
    (alts, j)
}

/// The body range of the `{...}` group at `chars[start] == '{'`: between the
/// matching braces, or to the end of the slice when it never closes (the same
/// malformed-source policy as the router API scan: report what is there).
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
fn split_group_members(body: &str) -> Vec<String> {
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
