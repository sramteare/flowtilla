//! The one owner of every kill and every unload (plan §3 "Single sources",
//! closing task A5, `docs/plan.md` §6): `flowtilla-router`'s
//! `schedule::fail` is the one place that asks the actor to end a process
//! (`Effect::Kill`) or opens an engine ending (`OpKind::Unload`). No other
//! module of the router's `src/` may construct either.
//!
//! The rule is checked on the source text: every `.rs` file under
//! `crates/flowtilla-router/src` (comments and strings stripped, so a doc
//! comment naming the effect is not a construction) is scanned for every
//! occurrence of the two variants - `Effect::Kill`, `OpKind::Unload`, a
//! `Self::Kill`/`Self::Unload` inside an `impl`, and a bare `Kill`/`Unload`
//! a `use` of that file imports - outside `schedule/fail.rs` (matched by its
//! exact crate-relative path). An occurrence that constructs fails the test;
//! the owner's answer being READ is not a construction and is allowed: a
//! comparison (`== `), a `matches!` pattern, an `if let`/`while let` pattern,
//! the pattern side of a match arm (a `=>` follows it on the line), or a
//! pattern-list member (a `|` both before and after). A call argument
//! (`push(OpKind::Unload)`) or a closure body (`|_| OpKind::Unload`) is a
//! construction like any other.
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
        if is_exempt(&rel) {
            continue;
        }
        let text = std::fs::read_to_string(file).unwrap_or_else(|e| panic!("cannot read {}: {e}", file.display()));
        out.extend(scan_source(&rel, &text));
    }
    out
}

/// `true` for a file the rule does not police: the one owner (`OWNER`), whose
/// constructions are the whole point, or a `JUSTIFIED` file. Matched on the
/// exact crate-relative path: a file whose path merely ENDS with the owner's
/// (a look-alike under another directory, gate review D-L3) is not the owner
/// and is not exempt.
fn is_exempt(rel: &str) -> bool {
    rel == OWNER || JUSTIFIED.iter().any(|(path, _)| rel == *path)
}

/// The two variants the gate polices.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Variant {
    Kill,
    Unload,
}

impl Variant {
    fn label(self) -> &'static str {
        match self {
            Variant::Kill => "Effect::Kill constructed outside schedule::fail",
            Variant::Unload => "OpKind::Unload opened outside schedule::fail",
        }
    }
}

/// The variants a file's `use` statements bring into scope as bare names:
/// `use ...::Effect::Kill;`, `use ...::OpKind::Unload;`, group members of
/// those, and the globs `use ...::Effect::*;` / `use ...::OpKind::*;`. A bare
/// `Kill`/`Unload` with no such import is some other name (the `Unload` struct,
/// another enum's variant), not the policed one.
fn variant_imports(chars: &[char]) -> [bool; 2] {
    let mut imports = [false, false];
    for &(start, end) in &use_statement_ranges(chars) {
        let stmt = &chars[start..end];
        if imports_path(stmt, "Effect", "Kill") {
            imports[Variant::Kill as usize] = true;
        }
        if imports_path(stmt, "OpKind", "Unload") {
            imports[Variant::Unload as usize] = true;
        }
        if imports_glob(stmt, "Effect") {
            imports[Variant::Kill as usize] = true;
        }
        if imports_glob(stmt, "OpKind") {
            imports[Variant::Unload as usize] = true;
        }
    }
    imports
}

/// The char ranges of the `use` statements of `chars`: from each standalone
/// `use` keyword (`pub use` included) to the next `;`.
fn use_statement_ranges(chars: &[char]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        if word_at(chars, i) == "use" && (i == 0 || !is_ident_char(chars[i - 1])) {
            let mut j = i;
            while j < chars.len() && chars[j] != ';' {
                j += 1;
            }
            out.push((i, j));
            i = j + 1;
            continue;
        }
        i += 1;
    }
    out
}

/// `true` when `stmt` (a `use` statement) imports `<enum>::<variant>`, directly
/// or as a member of a group (`<enum>::{Load, <variant>}` - gate review R3).
fn imports_path(stmt: &[char], enum_name: &str, variant: &str) -> bool {
    let mut i = 0usize;
    while i < stmt.len() {
        if word_at(stmt, i) == enum_name && (i == 0 || !is_ident_char(stmt[i - 1])) {
            if let Some(after) = path_sep_after(stmt, i + enum_name.chars().count()) {
                if stmt.get(after) == Some(&'{') && group_names(stmt, after, variant) {
                    return true;
                }
                if word_at(stmt, after) == variant {
                    let end = after + variant.chars().count();
                    if end == stmt.len() || !is_ident_char(stmt[end]) {
                        return true;
                    }
                }
            }
        }
        i += 1;
    }
    false
}

/// `true` when the `{ .. }` group opening at `open` names `variant` as a
/// standalone word (at any depth of the group).
fn group_names(stmt: &[char], open: usize, variant: &str) -> bool {
    let mut depth = 0usize;
    let mut i = open;
    while i < stmt.len() {
        match stmt[i] {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return false;
                }
            }
            c if is_ident_char(c) && (i == 0 || !is_ident_char(stmt[i - 1])) => {
                let word = word_at(stmt, i);
                if word == variant {
                    return true;
                }
                i += word.chars().count();
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    false
}

/// `true` when `stmt` (a `use` statement) globs `<enum>::*`.
fn imports_glob(stmt: &[char], enum_name: &str) -> bool {
    let mut i = 0usize;
    while i < stmt.len() {
        if word_at(stmt, i) == enum_name && (i == 0 || !is_ident_char(stmt[i - 1])) {
            if let Some(after) = path_sep_after(stmt, i + enum_name.chars().count()) {
                if stmt.get(after) == Some(&'*') {
                    let end = after + 1;
                    if end == stmt.len() || !is_ident_char(stmt[end]) {
                        return true;
                    }
                }
            }
        }
        i += 1;
    }
    false
}

/// The position just past the `::` at or after `i`, when one stands there.
fn path_sep_after(chars: &[char], i: usize) -> Option<usize> {
    if chars.get(i) == Some(&':') && chars.get(i + 1) == Some(&':') {
        Some(i + 2)
    } else {
        None
    }
}

/// The identifier at `i`, when a standalone word starts there.
fn word_at(chars: &[char], i: usize) -> String {
    let mut end = i;
    while end < chars.len() && is_ident_char(chars[end]) {
        end += 1;
    }
    chars[i..end].iter().collect()
}

fn is_ident_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// The violations of one source file: every construction of `Effect::Kill` or
/// `OpKind::Unload` outside a match arm's pattern side, a comparison, a
/// `matches!`/`if let` pattern or a pattern list. The variant is recognised in
/// every path shape - `Effect::Kill`, `OpKind::Unload`, a `Self::Kill` inside
/// an `impl`, and a bare `Kill`/`Unload` a `use` of this file imports - not
/// just the two literal spellings (gate review D-H3), and the exemptions are
/// position-shaped: a closure body (`|_| OpKind::Unload`) or a call argument
/// (`push(OpKind::Unload)`) is a construction, never an exemption.
fn scan_source(rel: &str, src: &str) -> Vec<Violation> {
    let stripped = common::strip_comments_and_strings(src);
    let chars: Vec<char> = stripped.chars().collect();
    let imports = variant_imports(&chars);
    let use_ranges = use_statement_ranges(&chars);
    let macros = macro_rules_ranges(&chars);
    let mut out = alias_violations(rel, &chars, &use_ranges);
    let mut i = 0usize;
    while i < chars.len() {
        if !is_ident_char(chars[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && is_ident_char(chars[i]) {
            i += 1;
        }
        let variant = match word_at(&chars, start).as_str() {
            "Kill" => Some(Variant::Kill),
            "Unload" => Some(Variant::Unload),
            _ => None,
        };
        let Some(variant) = variant else { continue };
        // A `Kill`/`Unload` followed by `::` is a path prefix (another name,
        // e.g. `park::evict::Unload::Busy`), not the variant itself; a
        // `.Kill` is a field or method, not a path.
        if path_sep_after(&chars, i).is_some() {
            continue;
        }
        if start > 0 && chars[start - 1] == '.' {
            continue;
        }
        let qualified = qualified_by(&chars, start, &["Effect", "OpKind", "Self"]);
        let bare = imports[variant as usize] && !preceded_by_sep(&chars, start);
        if !qualified && !bare {
            continue;
        }
        // The `use` statement that imports the variant is the import, not a
        // construction.
        if use_ranges.iter().any(|&(s, e)| s <= start && start < e) {
            continue;
        }
        let in_macro = macros.iter().any(|&(s, e)| s <= start && start < e);
        if let Some(what) = construction_label(&chars, start, i, variant, in_macro) {
            out.push(Violation {
                path: rel.to_string(),
                line: line_of(&chars, start),
                text: format!("{what}: {}", line_text(&chars, start).trim()),
            });
        }
    }
    out
}

/// The `use` statements that hide a policed variant from this scan (gate
/// review R4): an alias of `Effect`/`OpKind` (`use ..::Effect as E;` then
/// `E::Kill`), an alias of the variant itself (`use ..::OpKind::Unload as U;`),
/// or a `pub use` re-export of the variant (another file then imports it under
/// a path that names neither enum). The scan cannot follow a rename through
/// files, so outside the owner a rename is itself the violation; none exists
/// in the router today.
fn alias_violations(rel: &str, chars: &[char], use_ranges: &[(usize, usize)]) -> Vec<Violation> {
    let mut out = Vec::new();
    for &(start, end) in use_ranges {
        let stmt = &chars[start..end];
        let mut why: Option<&str> = None;
        for name in ["Effect", "OpKind", "Kill", "Unload"] {
            if renames(stmt, name) {
                let policed = match name {
                    "Kill" => imports_path(stmt, "Effect", "Kill"),
                    "Unload" => imports_path(stmt, "OpKind", "Unload"),
                    _ => true,
                };
                if policed {
                    why = Some("aliases a policed enum or variant (the gate cannot follow the new name)");
                }
            }
        }
        let reexported = (imports_path(stmt, "Effect", "Kill")
            || imports_path(stmt, "OpKind", "Unload")
            || imports_glob(stmt, "Effect")
            || imports_glob(stmt, "OpKind"))
            && is_pub_before(chars, start);
        if reexported {
            why = Some("re-exports a policed variant (another file can then name it without its enum)");
        }
        if let Some(what) = why {
            out.push(Violation {
                path: rel.to_string(),
                line: line_of(chars, start),
                text: format!("{what}: {}", line_text(chars, start).trim()),
            });
        }
    }
    out
}

/// `true` when `stmt` renames the standalone word `name` (`<name> as <alias>`).
fn renames(stmt: &[char], name: &str) -> bool {
    let mut i = 0usize;
    while i < stmt.len() {
        if word_at(stmt, i) == name && (i == 0 || !is_ident_char(stmt[i - 1])) {
            let mut j = i + name.chars().count();
            if j < stmt.len() && is_ident_char(stmt[j]) {
                i += 1;
                continue;
            }
            while j < stmt.len() && stmt[j].is_whitespace() {
                j += 1;
            }
            if word_at(stmt, j) == "as" {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// `true` when a `pub` visibility (`pub`, `pub(crate)`, `pub(super)`, ..)
/// stands right before the `use` keyword at `use_at`.
fn is_pub_before(chars: &[char], use_at: usize) -> bool {
    let mut j = use_at;
    while j > 0 && chars[j - 1].is_whitespace() {
        j -= 1;
    }
    if j > 0 && chars[j - 1] == ')' {
        while j > 0 && chars[j - 1] != '(' {
            j -= 1;
        }
        j = j.saturating_sub(1);
        while j > 0 && chars[j - 1].is_whitespace() {
            j -= 1;
        }
    }
    j >= 3 && chars[j - 3..j].iter().collect::<String>() == "pub" && (j == 3 || !is_ident_char(chars[j - 4]))
}

/// The char ranges of the `macro_rules!` bodies of `chars` (gate review R5):
/// rustfmt does not format a macro body, so a construction there can share a
/// line with a later `=>` of the macro's own rules - the line-shaped arm and
/// pattern-list exemptions do not apply inside them.
fn macro_rules_ranges(chars: &[char]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        if word_at(chars, i) == "macro_rules"
            && (i == 0 || !is_ident_char(chars[i - 1]))
            && chars.get(i + "macro_rules".len()) == Some(&'!')
        {
            let mut j = i + "macro_rules".len() + 1;
            while j < chars.len() && chars[j] != '{' && chars[j] != '(' && chars[j] != '[' {
                j += 1;
            }
            let close = matching_close(chars, j);
            out.push((i, close));
            i = close;
            continue;
        }
        i += 1;
    }
    out
}

/// The position of the bracket closing the one that opens at `open` (any of
/// `{([`, balanced over all three), or the end of `chars`.
fn matching_close(chars: &[char], open: usize) -> usize {
    let mut depth = 0usize;
    let mut k = open;
    while k < chars.len() {
        match chars[k] {
            '{' | '(' | '[' => depth += 1,
            '}' | ')' | ']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return k;
                }
            }
            _ => {}
        }
        k += 1;
    }
    chars.len()
}

/// `true` when the segment before the identifier at `s` (skipping whitespace)
/// is `::` and the segment before that is one of `parents`.
fn qualified_by(chars: &[char], s: usize, parents: &[&str]) -> bool {
    let mut j = s;
    while j > 0 && chars[j - 1].is_whitespace() {
        j -= 1;
    }
    if j < 2 || chars[j - 2] != ':' || chars[j - 1] != ':' {
        return false;
    }
    j -= 2;
    while j > 0 && chars[j - 1].is_whitespace() {
        j -= 1;
    }
    let mut k = j;
    while k > 0 && is_ident_char(chars[k - 1]) {
        k -= 1;
    }
    let word: String = chars[k..j].iter().collect();
    parents.contains(&word.as_str())
}

/// `true` when a `::` (skipping whitespace) precedes the position at `s`.
fn preceded_by_sep(chars: &[char], s: usize) -> bool {
    let mut j = s;
    while j > 0 && chars[j - 1].is_whitespace() {
        j -= 1;
    }
    j >= 2 && chars[j - 2] == ':' && chars[j - 1] == ':'
}

/// The violation label for the occurrence at `chars[start..end]`, or `None`
/// when the occurrence reads the owner's answer rather than constructing one:
/// - a comparison (`==`/`!=` immediately before it);
/// - a `matches!` pattern (inside the macro's parens, after its first
///   top-level comma - the first argument is an expression, the rest patterns);
/// - an `if let`/`while let` pattern (before the binding's `=`);
/// - the pattern side of a match arm (a `=>` follows it on the line);
/// - a pattern-list member (a `|` both before and after). A closure body is
///   never exempt: `|_| OpKind::Unload` has no `|` after it and constructs.
fn construction_label(
    chars: &[char],
    start: usize,
    end: usize,
    variant: Variant,
    in_macro: bool,
) -> Option<&'static str> {
    if compares_before(chars, start) {
        return None;
    }
    if in_matches_pattern(chars, start) {
        return None;
    }
    if in_if_let_pattern(chars, start) || in_let_pattern(chars, start) {
        return None;
    }
    // Inside a `macro_rules!` body the position-shaped exemptions below do not
    // hold (R5): rustfmt never lays a macro body out, so a later `=>` or `|`
    // on the line may be the macro's own.
    if in_macro {
        return Some(variant.label());
    }
    if arm_pattern_side(chars, end) || arm_pattern_continues(chars, end, variant) {
        return None;
    }
    if pattern_list_member(chars, start, end) {
        return None;
    }
    Some(variant.label())
}

/// The start of the path whose last segment is the identifier at `s`:
/// `OpKind::Unload` from `Unload` walks back over `::OpKind` (the whole path -
/// `==` and `|` stand before the path, not before its leaf), a bare `Kill` is
/// its own start.
fn path_start(chars: &[char], s: usize) -> usize {
    let mut j = s;
    loop {
        let mut k = j;
        while k > 0 && is_ident_char(chars[k - 1]) {
            k -= 1;
        }
        let mut m = k;
        while m > 0 && chars[m - 1].is_whitespace() {
            m -= 1;
        }
        if m >= 2 && chars[m - 2] == ':' && chars[m - 1] == ':' {
            j = m - 2;
            continue;
        }
        return k;
    }
}

/// `true` when `==` or `!=` (skipping whitespace) stands right before the
/// path at `s` (`record.kind == OpKind::Unload` compares the whole path).
fn compares_before(chars: &[char], s: usize) -> bool {
    let mut j = path_start(chars, s);
    while j > 0 && chars[j - 1].is_whitespace() {
        j -= 1;
    }
    j >= 2 && chars[j - 1] == '=' && (chars[j - 2] == '=' || chars[j - 2] == '!')
}

/// `true` when `s` stands inside a `matches!(..)` call, after the macro's
/// first top-level comma (the pattern side of the macro).
fn in_matches_pattern(chars: &[char], s: usize) -> bool {
    let mut kw: Option<usize> = None;
    let mut i = 0usize;
    while i + "matches!".chars().count() <= chars.len() {
        if word_at(chars, i) == "matches" && chars.get(i + 7) == Some(&'!') && (i == 0 || !is_ident_char(chars[i - 1]))
        {
            let after_bang = i + 8;
            if after_bang <= s {
                kw = Some(after_bang);
            }
        }
        i += 1;
    }
    let Some(open) = kw else { return false };
    let mut j = open;
    while j < chars.len() && chars[j].is_whitespace() {
        j += 1;
    }
    if chars.get(j) != Some(&'(') {
        return false;
    }
    let mut depth = 0usize;
    let mut comma_seen = false;
    while j < s {
        match chars[j] {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                // The macro closed before `s`: whatever stands at `s` is not
                // one of its patterns (a later `(` must not re-open it).
                if depth == 0 {
                    return false;
                }
            }
            ',' if depth == 1 => comma_seen = true,
            _ => {}
        }
        j += 1;
    }
    depth >= 1 && comma_seen
}

/// `true` when `s` stands in the pattern of an `if let`/`while let` whose
/// binding `=` comes after `s` (the pattern side of the binding).
fn in_if_let_pattern(chars: &[char], s: usize) -> bool {
    // The last `if let`/`while let` before `s`.
    let mut binding: Option<usize> = None;
    let mut i = 0usize;
    while i < s {
        let word = word_at(chars, i);
        if (word == "if" || word == "while") && (i == 0 || !is_ident_char(chars[i - 1])) {
            let mut j = i + word.chars().count();
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            if word_at(chars, j) == "let" && j < s {
                let mut k = j + 3;
                while k < chars.len() && chars[k].is_whitespace() {
                    k += 1;
                }
                binding = Some(k);
            }
        }
        i += 1;
    }
    let Some(from) = binding else { return false };
    // The first `=` from `from` that ends the pattern (not `==`, `!=`, `=>`,
    // a comparison or a compound assignment).
    let mut k = from;
    while k < chars.len() {
        if chars[k] == '='
            && chars.get(k + 1) != Some(&'=')
            && chars.get(k + 1) != Some(&'>')
            && (k == 0
                || !matches!(
                    chars[k - 1],
                    '=' | '!' | '<' | '>' | '+' | '-' | '*' | '/' | '%' | '^' | '&' | '|'
                ))
        {
            return s < k;
        }
        k += 1;
    }
    // No `=` at all: the binding is incomplete, but the occurrence still sits
    // in a pattern position - do not flag it.
    true
}

/// `true` when `s` stands in the pattern of a plain `let` (let-else included,
/// gate review R7): the last `let` before `s` binds with an `=` that comes
/// after `s`. A `;` before any `=` ends the search: a `let x;` with no
/// initialiser holds no pattern position beyond its own statement.
fn in_let_pattern(chars: &[char], s: usize) -> bool {
    let mut from: Option<usize> = None;
    let mut i = 0usize;
    while i < s {
        if word_at(chars, i) == "let" && (i == 0 || !is_ident_char(chars[i - 1])) {
            from = Some(i + 3);
        }
        i += 1;
    }
    let Some(mut k) = from else { return false };
    while k < chars.len() {
        if chars[k] == ';' {
            return false;
        }
        if chars[k] == '='
            && chars.get(k + 1) != Some(&'=')
            && chars.get(k + 1) != Some(&'>')
            && !matches!(chars[k - 1], '=' | '!' | '<' | '>')
        {
            return s < k;
        }
        k += 1;
    }
    false
}

/// `true` when the pattern the occurrence ends continues over the following
/// lines into a `=>` (gate review R6: rustfmt splits a long arm pattern, so
/// `OpKind::Unload` and the `| OpKind::Evict =>` after it, or `Effect::Kill {`,
/// its fields and `} =>`, stand on different lines). The scan crosses only what
/// a pattern holds - whitespace, single `|` bars, paths and words, balanced
/// `{}`/`()`/`[]` groups, `..`, `@`, `&`, and the `)`/`]` that close an
/// enclosing tuple or slice pattern - and stops at a `,`, a `;`, an unmatched
/// `}` or anything else. A guard (`if ..`) counts when its `=>` comes before
/// the next `;`. A construction in an arm's body is followed by `,`, `;`, `)`
/// then `;`, or the block's `}`, so it never reaches a `=>`.
fn arm_pattern_continues(chars: &[char], end: usize, variant: Variant) -> bool {
    let mut i = end;
    // What the last token was: the occurrence itself, a path word after a `|`
    // of the alternative chain, or anything else. A `{..}` is a struct
    // pattern's field list only right after a path: `Kill {` (the occurrence;
    // `Unload` has no fields, so `Unload {` opens a block), or an alternative's
    // path (`| Effect::Other {`). After a `)`/`]` closer or anywhere else a `{`
    // opens a BLOCK - the body of an unbraced `if`/`match`/`for` arm
    // (`Gone => if let Some(op) = open(OpKind::Unload) { .. }`, re-check of
    // 618bed4's fix) - and the scan stops: a later arm's `=>` must not exempt
    // a construction in a body.
    let mut at_occurrence = true;
    let mut seen_bar = false;
    let mut after_path_word = false;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c == '=' && chars.get(i + 1) == Some(&'>') {
            return true;
        }
        let struct_fields_here = (at_occurrence && variant == Variant::Kill) || (seen_bar && after_path_word);
        at_occurrence = false;
        let was_path_word = after_path_word;
        after_path_word = false;
        match c {
            '{' if struct_fields_here => i = matching_close(chars, i) + 1,
            '{' => return false,
            '(' | '[' => i = matching_close(chars, i) + 1,
            ')' | ']' | '@' | '&' => i += 1,
            '|' if chars.get(i + 1) != Some(&'|') => {
                seen_bar = true;
                i += 1;
            }
            ':' if chars.get(i + 1) == Some(&':') => {
                after_path_word = was_path_word;
                i += 2;
            }
            ':' if chars.get(i + 1) == Some(&':') => i += 2,
            '.' if chars.get(i + 1) == Some(&'.') => i += 2,
            c if is_ident_char(c) => {
                let word = word_at(chars, i);
                if word == "if" {
                    let mut k = i;
                    while k < chars.len() && chars[k] != ';' {
                        if chars[k] == '=' && chars.get(k + 1) == Some(&'>') {
                            return true;
                        }
                        k += 1;
                    }
                    return false;
                }
                after_path_word = true;
                i += word.chars().count().max(1);
            }
            _ => return false,
        }
    }
    false
}

/// `true` when a `=>` (skipping to the end of the line) follows `end`: the
/// occurrence is on the pattern side of a match arm.
fn arm_pattern_side(chars: &[char], end: usize) -> bool {
    let mut i = end;
    while i < chars.len() && chars[i] != '\n' {
        if chars[i] == '=' && chars.get(i + 1) == Some(&'>') {
            return true;
        }
        i += 1;
    }
    false
}

/// `true` when a `|` (skipping whitespace) stands both before the path at
/// `start` and after `end`: an alternative of a pattern list (`A | OpKind::
/// Unload | B`). One bar alone is not enough: a closure's closing bar
/// (`|_| OpKind::Unload`) must not exempt the body.
fn pattern_list_member(chars: &[char], start: usize, end: usize) -> bool {
    let mut b = path_start(chars, start);
    while b > 0 && chars[b - 1].is_whitespace() {
        b -= 1;
    }
    let before = b > 0 && chars[b - 1] == '|';
    let mut a = end;
    while a < chars.len() && chars[a].is_whitespace() {
        a += 1;
    }
    let after = a < chars.len() && chars[a] == '|';
    before && after
}

/// The 1-based line of the char at `pos`.
fn line_of(chars: &[char], pos: usize) -> usize {
    chars[..pos].iter().filter(|&&c| c == '\n').count() + 1
}

/// The text of the line holding the char at `pos`.
fn line_text(chars: &[char], pos: usize) -> String {
    let start = chars[..pos].iter().rposition(|&c| c == '\n').map_or(0, |p| p + 1);
    let end = chars[pos..]
        .iter()
        .position(|&c| c == '\n')
        .map_or(chars.len(), |p| pos + p);
    chars[start..end].iter().collect()
}

// ---------------------------------------------------------- fixture tests ----
// Each slipping input from the gate review (d-gates.md D-H3 / D-L3) is a
// construction (or the owner rule) the scanner must handle. Every test here
// fails until the scanner is fixed: the text-shaped exemptions let each of
// these through, and the owner was matched by suffix.

/// D-H3: a kill or an unload opened in an expression the text-shaped scanner
/// exempts — a call argument (`push(..)`, `Some(..)`, `open_op(..)`), a closure
/// body (`|_| ..`, `|&pid| ..`), or a `Self::` path. Each must be caught.
#[test]
fn fixture_a_construction_in_an_expression_is_caught() {
    let cases = [
        "pending.push(OpKind::Unload);",
        "let op = open_op(OpKind::Unload);",
        "let next = Some(OpKind::Unload);",
        ".map(|_| OpKind::Unload)",
        "effects.extend(pids.iter().map(|&pid| Effect::Kill { pid }));",
        "pub fn kill(pid: u32) -> Self { Self::Kill { pid } }",
    ];
    for case in cases {
        let violations = scan_source("crates/flowtilla-router/src/x.rs", case);
        assert!(
            !violations.is_empty(),
            "the scanner must catch this construction: `{case}` (got {violations:?})"
        );
    }
}

/// D-H3: a `use`-imported variant used bare (`use ..::Effect::Kill;` then
/// `Kill { pid }`) is the same construction as `Effect::Kill { pid }`.
#[test]
fn fixture_an_imported_bare_variant_is_caught() {
    let src = "\
use crate::core::types::Effect::Kill;
fn f(effects: &mut Vec<Effect>) {
    effects.push(Kill { pid });
}
";
    let violations = scan_source("crates/flowtilla-router/src/x.rs", src);
    assert!(
        !violations.is_empty(),
        "an imported bare `Kill {{ pid }}` must be caught (got {violations:?})"
    );
}

/// D-H3 regression: a match-arm pattern, a `matches!` pattern and an `if let`
/// pattern are the owner's answer being READ, not constructed, and stay allowed.
#[test]
fn fixture_a_pattern_is_not_a_construction() {
    let allowed = [
        "Effect::Kill { pid } => effects.push(pid),",
        "matches!(kind, OpKind::Unload | OpKind::Evict),",
        "if let OpKind::Unload = record.kind { }",
        "if record.kind == OpKind::Unload { }",
    ];
    for case in allowed {
        let violations = scan_source("crates/flowtilla-router/src/x.rs", case);
        assert!(
            violations.is_empty(),
            "a pattern must not be flagged: `{case}` (got {violations:?})"
        );
    }
}

/// D-L3: the owner is one exact crate-relative path. A file whose path merely
/// ENDS with the owner's (a look-alike under another directory) is not the owner
/// and is not exempt.
#[test]
fn fixture_the_owner_is_matched_by_exact_path_not_suffix() {
    assert!(is_exempt("schedule/fail.rs"), "the owner itself is exempt");
    assert!(
        !is_exempt("park/reschedule/fail.rs"),
        "a suffix look-alike is not the owner and must not be exempt"
    );
    assert!(
        !is_exempt("sleep/schedule/fail.rs"),
        "a suffix look-alike is not the owner and must not be exempt"
    );
    let violations = scan_source("park/reschedule/fail.rs", "effects.push(Effect::Kill { pid });");
    assert!(
        !violations.is_empty(),
        "a look-alike file's construction must be caught (got {violations:?})"
    );
}

// ------------------------------------------------- re-review fixtures (R3-R7) ----
// Each input below is one the first fix round let through or flagged wrongly
// (independent re-review of 618bed4); each test fails on that round's scanner.

/// R3: a variant imported as a member of a group is a policed bare name.
#[test]
fn fixture_a_group_imported_variant_is_caught() {
    let src = "use crate::core::types::OpKind::{Load, Unload};\n\
               fn f(p: &mut Vec<OpKind>) {\n    p.push(Unload);\n}\n";
    let v = scan_source("x.rs", src);
    assert!(
        v.iter().any(|v| v.line == 3),
        "a group-imported `Unload` pushed is a construction (got {v:?})"
    );
}

/// R4: an alias of the enum or the variant, and a re-export of the variant,
/// are violations in themselves: the scan cannot follow the new name.
#[test]
fn fixture_aliases_and_reexports_are_caught() {
    for src in [
        "use crate::core::types::Effect as E;\nfn f() -> E {\n    E::Kill { pid: 1 }\n}\n",
        "use crate::core::types::OpKind::Unload as U;\nfn f(p: &mut Vec<OpKind>) {\n    p.push(U);\n}\n",
        "pub use crate::core::types::OpKind::Unload;\n",
        "pub(crate) use crate::core::types::OpKind::*;\n",
    ] {
        let v = scan_source("x.rs", src);
        assert!(!v.is_empty(), "must be caught: {src:?} (got {v:?})");
    }
    // A plain import of the enum, and an alias of an unrelated `Unload`, pass.
    for src in [
        "use crate::core::types::{Effect, OpKind};\n",
        "use crate::park::evict::Unload as EvictUnload;\n",
    ] {
        let v = scan_source("x.rs", src);
        assert!(v.is_empty(), "must pass: {src:?} (got {v:?})");
    }
}

/// R5: a construction inside a `macro_rules!` body is caught even though the
/// macro's own `=>` follows it on the line.
#[test]
fn fixture_a_construction_in_a_macro_body_is_caught() {
    let src = "macro_rules! k { ($p:expr) => { Effect::Kill { pid: $p } }; () => {} }\n\
               fn f() {\n    k!(1);\n}\n";
    let v = scan_source("x.rs", src);
    assert!(!v.is_empty(), "a kill built by a macro body must be caught (got {v:?})");
}

/// R6: a match-arm pattern that rustfmt splits over lines is a read, not a
/// construction - both the leading alternative and a multi-line struct pattern.
#[test]
fn fixture_a_multi_line_arm_pattern_is_not_a_construction() {
    let src = "fn f(k: OpKind, e: Effect) {\n\
               \x20   match k {\n\
               \x20       OpKind::Unload\n\
               \x20       | OpKind::Evict => {}\n\
               \x20       _ => {}\n\
               \x20   }\n\
               \x20   match e {\n\
               \x20       Effect::Kill {\n\
               \x20           pid, ..\n\
               \x20       } => {}\n\
               \x20       _ => {}\n\
               \x20   }\n\
               \x20   if let Some(OpKind::Unload) = Some(k) {}\n\
               }\n";
    let v = scan_source("x.rs", src);
    assert!(v.is_empty(), "multi-line arm patterns must pass (got {v:?})");
}

/// R6 (the other side): a construction in an arm's BODY that a later arm's
/// `=>` follows over the lines is still caught.
#[test]
fn fixture_a_construction_in_an_arm_body_is_still_caught() {
    let src = "fn f(k: OpKind, p: &mut Vec<OpKind>) {\n\
               \x20   match k {\n\
               \x20       OpKind::Load => {\n\
               \x20           p.push(OpKind::Unload)\n\
               \x20       }\n\
               \x20       OpKind::Evict => {}\n\
               \x20       _ => {}\n\
               \x20   }\n\
               }\n";
    let v = scan_source("x.rs", src);
    assert!(
        v.iter().any(|v| v.line == 4),
        "the body's push must be caught (got {v:?})"
    );
}

/// R7: a let-else (and plain `let`) pattern reads the variant; a `let` with
/// no initialiser does not exempt what follows it.
#[test]
fn fixture_a_let_else_pattern_is_not_a_construction() {
    let ok = "fn f(e: Effect) {\n    let Effect::Kill { pid } = e else { return };\n    let _ = pid;\n}\n";
    let v = scan_source("x.rs", ok);
    assert!(v.is_empty(), "a let-else pattern must pass (got {v:?})");
    let bad = "fn f(p: &mut Vec<OpKind>) {\n    let x;\n    p.push(OpKind::Unload);\n    x = 1;\n}\n";
    let v = scan_source("x.rs", bad);
    assert!(
        v.iter().any(|v| v.line == 3),
        "a push after `let x;` must be caught (got {v:?})"
    );
}

/// Re-check of the R6 fix: a construction in an unbraced block-like arm body
/// (`if`, `match`, `for`) is not exempted by the next arm's `=>`.
#[test]
fn fixture_a_construction_before_a_block_body_is_caught() {
    for body in [
        "if let Some(op) = open(OpKind::Unload) {\n            go(op);\n        }",
        "match open(OpKind::Unload) {\n            _ => {}\n        }",
        "for x in [OpKind::Unload] {\n            go(x);\n        }",
    ] {
        let src = format!("fn f(ev: Ev) {{\n    match ev {{\n        Gone => {body}\n        _ => {{}}\n    }}\n}}\n");
        let v = scan_source("x.rs", &src);
        assert!(
            !v.is_empty(),
            "a construction before a block body must be caught:\n{src}(got {v:?})"
        );
    }
}
