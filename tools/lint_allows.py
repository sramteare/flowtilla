#!/usr/bin/env python3
"""Gate lint suppressions and unsafe code (plan §6 closing task C2, §7 item 14).

Extract every `#[allow(..)]` / `#![allow(..)]` / `#[expect(..)]` /
`#![expect(..)]` attribute in crates/**/*.rs (outer and inner, single- and
multi-line), split into (file, lint) pairs, and check every pair against the
permitted list in tools/lint-allows.toml. Also check every `unsafe` block /
fn / impl / trait / extern against the `[[unsafe]]` entries of that table.
`key = "value"` items inside a lint list (any key, e.g. `reason = "..."`)
are not lints: they are skipped, and a `reason` item's text is the pair's
reason (the trailing-comment fallback applies only when none is present).

FAILS on:
  - an (file, lint) pair no `[[allow]]` entry permits (names file and lint);
  - an `[[allow]]` entry that matches no attribute at all (stale entry);
  - an `unsafe` occurrence outside every `[[unsafe]]` path (there is none
    today: crates/ carries no unsafe code);
  - a suppression of the `unsafe_code` lint itself: reported, never allowed -
    the crate roots carry `#![forbid(unsafe_code)]`, which a local allow
    cannot override, so such an attribute only hides intent.

Comments and strings are blanked before scanning, so an attribute-shaped
snippet inside a comment or a string literal is not counted as an attribute
(doc-comment doctest snippets included), and the word `unsafe` in prose or
in `unsafe_code` lint names is not an `unsafe` occurrence.

Paths in the table are fnmatch globs relative to the repository root; `*`
crosses `/`, so `crates/*/tests/**` covers every file of every test dir - a
glob wider than one file is used for test directories only.

usage:
  tools/lint_allows.py                 # the gate (what check.sh runs)
  tools/lint_allows.py --list          # print every found pair (build the list)
  tools/lint_allows.py --self-test     # run the built-in lexer fixtures

stdlib only (tomllib needs python >= 3.11).
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import sys
import tomllib
from pathlib import Path

REPO_DEFAULT = Path(__file__).resolve().parent.parent
CONFIG_DEFAULT = REPO_DEFAULT / "tools" / "lint-allows.toml"

ATTR_RE = re.compile(r"#(!?)\[(allow|expect)\(")
LINT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z0-9_]+)*")
KEY_VALUE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\s*=")
ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "0": "\0"}
UNSAFE_RE = re.compile(r"\bunsafe\b")
CHAR_RE = re.compile(r"'(?:\\.|[^'\\])'")
RAW_RE = re.compile(r"(?:b?r|rb)(#+)\"")


def blanked(text: str) -> str:
    """The text with every comment, string, byte string, raw string and char
    literal blanked to spaces (newlines kept, every length preserved)."""
    out = list(text)
    n = len(text)

    def blank(a: int, b: int) -> None:
        for k in range(a, b):
            if out[k] != "\n":
                out[k] = " "

    i = 0
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            j = text.find("\n", i)
            j = n if j < 0 else j
            blank(i, j)
            i = j
        elif ch == "/" and nxt == "*":
            depth, j = 1, i + 2
            while j < n and depth:
                if text.startswith("/*", j):
                    depth += 1
                    j += 2
                elif text.startswith("*/", j):
                    depth -= 1
                    j += 2
                else:
                    j += 1
            blank(i, j)
            i = j
        elif (m := RAW_RE.match(text, i)) is not None:
            hashes = m.group(1)
            end = text.find('"' + hashes, m.end())
            j = n if end < 0 else end + 1 + len(hashes)
            blank(i, j)
            i = j
        elif ch == '"' or (ch == "b" and nxt == '"'):
            j = i + (2 if ch == "b" else 1)
            while j < n:
                if text[j] == "\\":
                    j += 2
                elif text[j] == '"':
                    j += 1
                    break
                else:
                    j += 1
            blank(i, j)
            i = j
        elif ch == "'" or (ch == "b" and nxt == "'"):
            base = i + (1 if ch == "b" else 0)
            m = CHAR_RE.match(text, base)
            if m is not None:
                blank(i, m.end())
                i = m.end()
            else:
                i += 1  # a lifetime: one char, the name is harmless
        else:
            i += 1
    return "".join(out)


def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def trailing_comment(text: str, close: int) -> str:
    """The `// ...` comment on the line where the attribute closes, if any."""
    eol = text.find("\n", close)
    eol = len(text) if eol < 0 else eol
    rest = text[close:eol]
    c = rest.find("//")
    return rest[c + 2 :].strip() if c >= 0 else ""


def line_at(text: str, pos: int) -> str:
    start = text.rfind("\n", 0, pos) + 1
    end = text.find("\n", pos)
    return text[start:] if end < 0 else text[start:end]


def string_value(text: str, i: int, rel: str, attr_start: int) -> str:
    """Contents of the string literal starting at text[i] (the value of a
    `key = value` item; whitespace, r/b prefixes and raw-string hashes are
    skipped, escapes unescaped). Read from the ORIGINAL text: the blanked
    copy has the literal blanked."""
    n = len(text)
    while i < n and text[i].isspace():
        i += 1
    begin = i
    raw = False
    while i < n and text[i] in "rb":
        raw = raw or text[i] == "r"
        i += 1
    hashes = 0
    while i < n and text[i] == "#":
        i += 1
        hashes += 1
    if i >= n or text[i] != '"':
        raise ValueError(f"{rel}: expected a string value at offset {begin} (attribute at {attr_start})")
    i += 1
    if raw or hashes:
        end = text.find('"' + "#" * hashes, i)
        if end < 0:
            raise ValueError(f"{rel}: unterminated string value at offset {begin} (attribute at {attr_start})")
        return text[i:end]
    chars = []
    while i < n:
        c = text[i]
        if c == "\\":
            chars.append(ESCAPES.get(text[i + 1], text[i + 1]) if i + 1 < n else "")
            i += 2
        elif c == '"':
            return "".join(chars)
        else:
            chars.append(c)
            i += 1
    raise ValueError(f"{rel}: unterminated string value at offset {begin} (attribute at {attr_start})")


def extract(text: str, rel: str):
    """Return (pairs, unsafes) for one file's text:
    pairs   = [{'file','line','kind','lint','reason'}...] one per (file, lint),
    unsafes = [{'file','line','unsafe','text'}...] one per `unsafe` token."""
    code = blanked(text)
    spans = []
    for m in ATTR_RE.finditer(code):
        depth, j = 1, m.end()
        while j < len(code) and depth:
            c = code[j]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            j += 1
        if depth != 0:
            raise ValueError(f"{rel}: unbalanced attribute at offset {m.start()}")
        spans.append((m, j - 1))
    pairs = []
    for m, close in spans:
        kind = m.group(2)
        lints = []
        kv_reason = None
        pos = m.end()
        for part in code[m.end() : close].split(","):
            # the part's first non-blank offset, for locating the value text
            head = pos + len(part) - len(part.lstrip())
            pos += len(part) + 1
            item = part.strip()
            if not item:
                continue
            if KEY_VALUE_RE.match(item) is not None:  # a `key = value` item, not a lint
                if item.split("=", 1)[0].strip() == "reason":
                    kv_reason = string_value(text, head + item.find("=") + 1, rel, m.start())
                continue
            if LINT_RE.fullmatch(item) is None:
                raise ValueError(f"{rel}: unexpected attribute item {item!r} at offset {m.start()}")
            lints.append(item)
        reason = trailing_comment(text, close) if kv_reason is None else kv_reason
        for lint in lints:
            pairs.append(
                {
                    "file": rel,
                    "line": line_of(text, m.start()),
                    "kind": kind,
                    "lint": lint,
                    "reason": reason,
                }
            )
    unsafes = [
        {"file": rel, "line": line_of(text, m.start()), "unsafe": True, "text": line_at(text, m.start())}
        for m in UNSAFE_RE.finditer(code)
    ]
    return pairs, unsafes


def iter_rs(root: Path):
    for p in sorted((root / "crates").rglob("*.rs")):
        if "target" in p.relative_to(root).parts:
            continue
        yield p


def scan_tree(root: Path):
    all_pairs, all_unsafes = [], []
    for p in iter_rs(root):
        rel = str(p.relative_to(root))
        pairs, unsafes = extract(p.read_text(encoding="utf-8"), rel)
        all_pairs.extend(pairs)
        all_unsafes.extend(unsafes)
    return all_pairs, all_unsafes


def load_config(cfg_path: Path):
    with open(cfg_path, "rb") as fh:
        cfg = tomllib.load(fh)
    allows = []
    for e in cfg.get("allow", []):
        for key in ("path", "lints", "reason"):
            if key not in e:
                raise ValueError(f"[[allow]] entry {e!r} lacks {key!r}")
        allows.append({"path": e["path"], "lints": set(e["lints"]), "reason": e["reason"], "used": set()})
    unsafes = []
    for e in cfg.get("unsafe", []):
        for key in ("path", "reason"):
            if key not in e:
                raise ValueError(f"[[unsafe]] entry {e!r} lacks {key!r}")
        unsafes.append({"path": e["path"], "reason": e["reason"], "used": False})
    return allows, unsafes


def gate(root: Path, cfg_path: Path) -> int:
    allows, unsafe_entries = load_config(cfg_path)
    pairs, unsafes = scan_tree(root)
    violations = []
    for pair in pairs:
        rel = pair["file"]
        if pair["lint"] == "unsafe_code":
            violations.append(
                f"UNSAFE_CODE SUPPRESSED: {rel}:{pair['line']} {pair['kind']}es `unsafe_code` - "
                "report it instead: the crate roots carry #![forbid(unsafe_code)] (plan C2)"
            )
            continue
        permit = [a for a in allows if fnmatch.fnmatch(rel, a["path"]) and pair["lint"] in a["lints"]]
        if not permit:
            violations.append(
                f"UNLISTED SUPPRESSION: {rel}:{pair['line']} {pair['kind']} carries `{pair['lint']}` - "
                "no tools/lint-allows.toml [[allow]] entry permits it"
            )
        else:
            permit[0]["used"].add(rel)
    for u in unsafes:
        cover = [e for e in unsafe_entries if fnmatch.fnmatch(u["file"], e["path"])]
        if not cover:
            violations.append(
                f"UNLISTED UNSAFE: {u['file']}:{u['line']} `{u['text'].strip()}` - no [[unsafe]] entry "
                "covers this path (crates/ carries no unsafe code; plan §7 keeps it out of router and API)"
            )
        else:
            cover[0]["used"] = True
    for a in allows:
        if not a["used"]:
            violations.append(
                f"STALE ENTRY: [[allow]] path = {a['path']!r} lints = {sorted(a['lints'])} - "
                f"no attribute matches it (reason: {a['reason']!r})"
            )
    for e in unsafe_entries:
        if not e["used"]:
            violations.append(f"STALE ENTRY: [[unsafe]] path = {e['path']!r} - no unsafe code matches it")
    for v in violations:
        print(v)
    if violations:
        print(f"{len(violations)} violation(s); {len(pairs)} (file, lint) pair(s) found")
        return 1
    print(f"{len(pairs)} (file, lint) pair(s), all permitted; no unsafe code outside [[unsafe]] entries")
    return 0


def list_all(root: Path) -> int:
    pairs, unsafes = scan_tree(root)
    for pair in pairs:
        print(f"{pair['file']}:{pair['line']}\t{pair['lint']}\t{pair['reason']}")
    for u in unsafes:
        print(f"{u['file']}:{u['line']}\tUNSAFE\t{u['text'].strip()}")
    return 0


# ------------------------------------------------------------- self-test ----

FIXTURES = [
    # an attribute inside a comment or a string is not an attribute
    ('// #![allow(clippy::x)]\nlet s = "#[allow(dead_code)]";\n/* #![expect(unused)] */\n', []),
    ("/// docs: `#![allow(clippy::z)]` is a snippet\n", []),
    # single-line, outer and inner, allow and expect
    ("#[allow(clippy::a)]\nfn f() {}\n", ["clippy::a"]),
    ("#![expect(unused)]\n", ["unused"]),
    # multi-line block
    ("#![allow(\n  clippy::doc_markdown,\n  clippy::unwrap_used,\n)]\n", ["clippy::doc_markdown", "clippy::unwrap_used"]),
    # quotes that must not confuse the lexer: char literals vs lifetimes
    ("fn f<'a>(c: char) -> &'a str { let q = '\\''; let b = '{'; let _ = (q, b, c); \"\\\"\" }", []),
    # an attribute AFTER a string containing `#[allow(` still counts once
    ('let s = "#![allow(fake::lint)]";\n#![allow(real::lint)]\n', ["real::lint"]),
    # raw string containing a fake attribute, real one after
    ('let r = r##" "#[allow(x)] "##;\n#[allow(ok::l2)] // after raw\n', ["ok::l2"]),
    # byte literals
    ("let a = b'\\\\'; let b = br\"raw'\";\n#![allow(b2)]\n", ["b2"]),
    # nested block comment
    ("/* outer /* #![allow(in::nested)] */ still comment */ #![allow(t)]\n", ["t"]),
]

UNSAFE_FIXTURES = [
    ("unsafe fn f() {}", 1),
    ("fn f() { unsafe { g() } }", 1),
    ("impl UnsafeThing for T {}", 0),
    ("#![forbid(unsafe_code)] // the word unsafe in a comment\n", 0),
    ('let s = "unsafe"; let lint = "unsafe_code";', 0),
    ('unsafe impl Send for T {}\nunsafe extern "C" {}\n', 2),
    ("fn is_unsafe_ok() {} let u = unsafe_ok();", 0),
]

REASON_FIXTURE = '#[allow(clippy::too_many_lines)] // the Python\'s one table\nfn f() {}\n'

# `reason = "..."` is a key-value item of the lint list: it must not become a
# pair, and its text is the pair reason (ahead of the trailing-comment fallback).
KV_REASON_FIXTURES = [
    # (a) one pair, reason from the key-value item
    ('#[expect(dead_code, reason = "x")]\n', [("dead_code", "x")]),
    # (b) multi-line list with the item between two lints: two pairs
    ('#![allow(\n  clippy::a,\n  reason = "y",\n  clippy::b,\n)]\n',
     [("clippy::a", "y"), ("clippy::b", "y")]),
    # (c) an attribute-shaped string inside the reason adds no pair
    ('#[allow(dead_code, reason = "see allow(clippy::foo) in the docs")]\n',
     [("dead_code", "see allow(clippy::foo) in the docs")]),
    # a trailing comment stays only when there is no reason = item
    ('#[allow(z)] // trailing\n', [("z", "trailing")]),
]


def self_test() -> int:
    bad = 0
    for text, want in FIXTURES:
        found = [p["lint"] for p in extract(text, "fixture.rs")[0]]
        if found != want:
            bad += 1
            print(f"SELF-TEST FAIL: {text!r}\n  want {want}\n  got  {found}")
    for text, want in UNSAFE_FIXTURES:
        got = len(extract(text, "fixture.rs")[1])
        if got != want:
            bad += 1
            print(f"SELF-TEST FAIL: unsafe in {text!r}: want {want}, got {got}")
    reason = extract(REASON_FIXTURE, "fixture.rs")[0][0]["reason"]
    if reason != "the Python's one table":
        bad += 1
        print(f"SELF-TEST FAIL: trailing reason: got {reason!r}")
    for text, want in KV_REASON_FIXTURES:
        try:
            got = [(p["lint"], p["reason"]) for p in extract(text, "fixture.rs")[0]]
        except ValueError as exc:
            bad += 1
            print(f"SELF-TEST FAIL: key-value reason in {text!r}: crashed: {exc}")
            continue
        if got != want:
            bad += 1
            print(f"SELF-TEST FAIL: key-value reason in {text!r}\n  want {want}\n  got  {got}")
    kind = extract("#![expect(a)]", "fixture.rs")[0][0]["kind"]
    if kind != "expect":
        bad += 1
        print(f"SELF-TEST FAIL: kind: got {kind!r}")
    if bad:
        print(f"{bad} self-test failure(s)")
        return 1
    print("self-test ok")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="gate lint suppressions and unsafe code (plan C2)")
    ap.add_argument("--root", type=Path, default=REPO_DEFAULT)
    ap.add_argument("--config", type=Path, default=CONFIG_DEFAULT)
    ap.add_argument("--list", action="store_true", help="print every found (file, lint) pair and exit")
    ap.add_argument("--self-test", action="store_true", help="run the built-in fixtures and exit")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.list:
        return list_all(args.root)
    return gate(args.root, args.config)


if __name__ == "__main__":
    sys.exit(main())
