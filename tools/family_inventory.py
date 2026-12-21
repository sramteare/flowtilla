#!/usr/bin/env python3
"""List every place production code dispatches on the model family.

Reads the family list from the `FAMILIES` array in
`crates/flowtilla-families/src/registry.rs` (resolving each entry's
static to its type name, with `NOT_PORTED` read from the same file),
falling back to `pub enum DialectKind` in
`crates/flowtilla-engine/src/basalt/pack/dialect.rs` for pre-T2.5
trees such as `--gate` revisions, which predate the registry.  Scans
every `crates/*/src/**/*.rs` file with a small Rust lexer (comments,
string literals, raw strings, char literals versus lifetimes are
skipped, so doc-comment mentions of `DialectKind::Qwen` are not
dispatch), splits `#[cfg(test)]` regions out into the Tests section,
and reports one row per dispatch point.  Also reports the shared
capabilities each family uses, the tests and tools per family, the
Basalt `dialect_for` diff, and, with `--gate`, whether the production
files a revision touched are covered by the inventory of that
revision's tree.

Standard library only.  No home-directory or absolute paths are written
into this file: the default root is the repo this script sits in and
the Basalt reference tree comes only from `--basalt` or `BASALT_REF`.

usage:
  family_inventory.py [--root DIR] [--basalt DIR] [--json] [--gate REV ...]

Exit 0 on success, 1 when a gate fails, 2 on a usage or input error.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

# Name aliases: a family key also matches these names.  `qwen4` is
# always tried before `qwen` (longest key first) so `qwen4_x` resolves
# to qwen4, never to qwen.
ALIASES = {
    "museglimmer": ("glimmer",),
    "deepseek41": ("deepseek",),
}

# Items that belong to a family without carrying its name.  Resolution
# order is (a) the module the item is imported from, (b) this dict,
# (c) family `?` (printed under Unresolved).  Extend only for items
# found in the tree, with a comment saying why.
KNOWN_ITEMS = {
    # `OutputParser` is the plain (Qwen) dialect's parser: it is the
    # parser `parse_seam` builds for `DialectKind::Qwen`.
    "OutputParser": "qwen",
    # The `MediaDialect` constants in `vision/prompt.rs` carry their
    # family in the name, but the dict keeps the mapping explicit.
    "QWEN": "qwen",
    "MUSEGLIMMER": "museglimmer",
}

# Items that live in a family module (qwen::dialect / qwen4::dialect) but
# are shared by every family: `Caps` is used by every family's CAPS and
# `EffortInput` is the effort type all render modules use, whatever
# family they belong to.  References to them get family `shared`, not
# the family of the module they happen to be defined in.
SHARED_ITEMS = {"Caps", "EffortInput"}

# Rust items mapped to the Python `Dialect` members they implement.
# Plain data so a reviewer can read it.  A key matches when it is the
# enclosing fn/impl/const/enum name, or appears as a `_`-separated word
# sequence in one of those names (so `qwen4_effort_hook` matches
# `effort` and `qwen4_forced_opening` matches `forced_opening`).
# `dialect_for` is the selector itself, not a `Dialect` member.
RUST_TO_PYTHON = {
    "video_pad": ("video_pad",),
    "video_max_tokens": ("video_max_tokens",),
    "DialectTexts": ("reasoning_close", "reasoning_wrap_up", "answer_lead", "call_newlines"),
    "ShapeDialect": ("stop_texts", "reasoning_ban", "forced_call_ends_reply", "nothink_lead"),
    "MediaDialect": ("image_pad", "image_start", "video_pad", "video_marker", "video_max_tokens"),
    "ShapeParser": ("parser",),
    "RenderTemplate": ("template",),
    "render_text": ("template",),
    "caps_json": ("caps",),
    "effort": ("effort_level",),
    "forced_opening": ("forced_opening",),
    "literal_tags": ("literal_tags",),
    "image_wrap": ("image_ids",),
    "dialect_for": ("(selector)",),
}

# `RenderTemplate::Jinja` is the plain chat-template render: the media
# lookup maps `Jinja(_)` to the `QWEN` media values, so it is the
# `qwen` family, not a family of its own.
RENDER_TEMPLATE_FAMILY = {"Jinja": "qwen"}

# Functions that take a dialect/template and answer family-specific
# behaviour.  A call site is a dispatch point in its own right: the
# caller does not switch on the family, but the call dispatches on it.
# `render_text` is not here: its family switch is inside `render.rs`,
# already listed as enum-match / enum-test rows.
DISPATCH_CALLS = ("dialect_for", "media_dialect")

# `pre` values in `bpe.rs` comparisons, mapped to the family whose
# pack uses them.  `joyai-llm` is the DeepSeek-V4.1 pack's pre
# (crates/flowtilla-models/tests/deepseek41_tokenizer.rs and the
# DeepSeek-V4.1 tokenizer corpus generator name it as such; the
# `bpe.rs` comments alone do not name a family).  `qwen35` is Qwen3.5,
# the plain Qwen family.
PRE_KEY_FAMILY = {
    "qwen4": "qwen4",
    "qwen35": "qwen",
    "museglimmer": "museglimmer",
    "joyai-llm": "deepseek41",
}

# Kinds that are dispatch points.  `family-ref` / `family-mod` are
# references, not dispatch; `family-module` is its own role.
DISPATCH_KINDS = frozenset((
    "enum-match", "enum-test", "enum-construct", "family-fn",
    "family-impl", "family-const", "dispatch-call",
    "pretokenizer-key", "string-key"))
REFERENCE_KINDS = frozenset(("family-ref", "family-mod"))
# Strongest first.
ROLE_ORDER = ("family-module", "dispatch", "reference", "shared")

DIALECT_RS = Path("crates/flowtilla-engine/src/basalt/pack/dialect.rs")
REGISTRY_RS = Path("crates/flowtilla-families/src/registry.rs")
RENDER_RS = Path("crates/flowtilla-engine/src/basalt/render.rs")
BPE_RS = Path("crates/flowtilla-models/src/bpe.rs")


class InputError(Exception):
    """A usage or input error: exit 2."""


# ---------------------------------------------------------------- lexer


class Token:
    __slots__ = ("kind", "text", "value", "line", "start", "end")

    def __init__(self, kind, text, value, line, start, end):
        self.kind = kind          # ident, number, string, char, punct
        self.text = text          # raw source text of the token
        self.value = value        # decoded value for string/char tokens
        self.line = line          # 1-based start line
        self.start = start        # char offset in source
        self.end = end

    def __repr__(self):
        return f"Token({self.kind}, {self.text!r}, line={self.line})"


_MULTI_PUNCT = ("..=", "<<=", ">>=", "::", "=>", "==", "!=", "<=", ">=",
                "&&", "||", "<<", ">>", "+=", "-=", "*=", "/=", "%=",
                "..", "->", "&=", "|=", "^=")
_IDENT_START = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")
_IDENT_CHAR = _IDENT_START | set("0123456789")


def _unescape(body):
    """Decode the escapes of a Rust string/char body (best effort)."""
    out = []
    i = 0
    while i < len(body):
        c = body[i]
        if c != "\\" or i + 1 >= len(body):
            out.append(c)
            i += 1
            continue
        nxt = body[i + 1]
        if nxt == "n":
            out.append("\n"); i += 2
        elif nxt == "t":
            out.append("\t"); i += 2
        elif nxt == "r":
            out.append("\r"); i += 2
        elif nxt == "0":
            out.append("\0"); i += 2
        elif nxt in "\\\"'":
            out.append(nxt); i += 2
        elif nxt == "x":
            try:
                out.append(chr(int(body[i + 2:i + 4], 16))); i += 4
            except ValueError:
                out.append(nxt); i += 2
        elif nxt == "u" and i + 2 < len(body) and body[i + 2] == "{":
            j = body.find("}", i + 3)
            if j == -1:
                out.append(nxt); i += 2
            else:
                try:
                    out.append(chr(int(body[i + 3:j], 16)))
                except ValueError:
                    out.append(body[i:i + 1])
                i = j + 1
        else:
            out.append(nxt); i += 2
    return "".join(out)


def tokenize(src):
    """Tokenize Rust source, dropping whitespace and comments.

    String literals, raw strings (any number of `#`), byte strings and
    char literals become single tokens; lifetimes (`'a`) become
    punct+ident, not chars.  Braces inside comments and strings
    therefore never affect brace matching.
    """
    toks = []
    n = len(src)
    i = 0
    line = 1

    def advance_to(j):
        nonlocal i, line
        line += src.count("\n", i, j)
        i = j

    while i < n:
        c = src[i]
        if c in " \t\r\n":
            advance_to(i + 1)
            continue
        start, tline = i, line
        if src.startswith("//", i):
            j = src.find("\n", i)
            advance_to(n if j == -1 else j)
            continue
        if src.startswith("/*", i):
            depth = 0
            j = i
            while j < n:
                if src.startswith("/*", j):
                    depth += 1; j += 2
                elif src.startswith("*/", j):
                    depth -= 1; j += 2
                    if depth == 0:
                        break
                else:
                    j += 1
            advance_to(j)
            continue
        if c == '"':
            j = i + 1
            while j < n:
                if src[j] == "\\":
                    j += 2
                elif src[j] == '"':
                    j += 1; break
                else:
                    j += 1
            toks.append(Token("string", src[start:j], _unescape(src[start + 1:max(start + 1, j - 1)]), tline, start, j))
            advance_to(j)
            continue
        if c == "b" and i + 1 < n and src[i + 1] == "r" and i + 2 < n \
                and (src[i + 2] == '"' or (src[i + 2] == "#" and '"' in src[i + 2:i + 11])):
            # Raw byte string `br"..."` / `br#"..."#`: no escapes.
            hashes = 0
            j = i + 2
            while j < n and src[j] == "#":
                hashes += 1; j += 1
            if j < n and src[j] == '"':
                closer = '"' + "#" * hashes
                k = src.find(closer, j + 1)
                end = n if k == -1 else k + len(closer)
                toks.append(Token("string", src[start:end], src[j + 1:n if k == -1 else k], tline, start, end))
                advance_to(end)
                continue
        if c == "b" and i + 1 < n and src[i + 1] == '"':
            j = i + 2
            while j < n:
                if src[j] == "\\":
                    j += 2
                elif src[j] == '"':
                    j += 1; break
                else:
                    j += 1
            toks.append(Token("string", src[start:j], _unescape(src[start + 2:max(start + 2, j - 1)]), tline, start, j))
            advance_to(j)
            continue
        if c == "r" and i + 1 < n and (src[i + 1] == '"' or (src[i + 1] == "#" and '"' in src[i + 1:i + 10])):
            hashes = 0
            j = i + 1
            while j < n and src[j] == "#":
                hashes += 1; j += 1
            if j < n and src[j] == '"':
                closer = '"' + "#" * hashes
                k = src.find(closer, j + 1)
                end = n if k == -1 else k + len(closer)
                toks.append(Token("string", src[start:end], src[j + 1:n if k == -1 else k], tline, start, end))
                advance_to(end)
                continue
        if c == "r" and i + 1 < n and src[i + 1] == "#" and i + 2 < n and src[i + 2] in _IDENT_START:
            j = i + 2
            while j < n and src[j] in _IDENT_CHAR:
                j += 1
            toks.append(Token("ident", src[start:j], None, tline, start, j))
            advance_to(j)
            continue
        if c == "'" or (c == "b" and i + 1 < n and src[i + 1] == "'"):
            base = i + (1 if c == "b" else 0)
            # Char literal: `'\n'`, `'\u{...}'`, `'a'`, `'{'`.  A lifetime
            # `'a` is an apostrophe followed by an ident not closed by `'`.
            if base + 1 < n and src[base + 1] == "\\":
                j = base + 2
                if j < n and src[j] == "u" and j + 1 < n and src[j + 1] == "{":
                    k = src.find("}", j + 2)
                    j = n if k == -1 else k + 1
                elif j < n and src[j] in "x":
                    j = min(n, j + 3)
                elif j < n:
                    j += 1
                if j < n and src[j] == "'":
                    toks.append(Token("char", src[start:j + 1], _unescape(src[base + 1:j]), tline, start, j + 1))
                    advance_to(j + 1)
                else:
                    toks.append(Token("punct", "'", None, tline, start, base))
                    advance_to(base + 1)
                continue
            if base + 2 < n and src[base + 2] == "'":
                toks.append(Token("char", src[start:base + 3], src[base + 1], tline, start, base + 3))
                advance_to(base + 3)
                continue
            toks.append(Token("punct", "'", None, tline, start, base))
            advance_to(base + 1)
            continue
        if c in _IDENT_START:
            j = i
            while j < n and src[j] in _IDENT_CHAR:
                j += 1
            toks.append(Token("ident", src[start:j], None, tline, start, j))
            advance_to(j)
            continue
        if c.isdigit():
            j = i
            while j < n and (src[j] in _IDENT_CHAR or (src[j] == "." and j + 1 < n and src[j + 1].isdigit())):
                j += 1
            toks.append(Token("number", src[start:j], None, tline, start, j))
            advance_to(j)
            continue
        matched = None
        for p in _MULTI_PUNCT:
            if src.startswith(p, i):
                matched = p; break
        if matched is None:
            matched = c
        toks.append(Token("punct", matched, None, tline, start, start + len(matched)))
        advance_to(start + len(matched))
    return toks


def _is(tok, text):
    return tok is not None and tok.text == text


def brace_end(toks, open_idx):
    """Index of the `}` matching the `{` at open_idx, or None."""
    depth = 0
    for j in range(open_idx, len(toks)):
        if toks[j].text == "{":
            depth += 1
        elif toks[j].text == "}":
            depth -= 1
            if depth == 0:
                return j
    return None


def _cfg_expr_is_test(inner):
    """True only for `test` or `all(test, ...)` (direct `test` argument)."""
    if len(inner) == 1 and inner[0].kind == "ident" and inner[0].text == "test":
        return True
    if len(inner) >= 4 and inner[0].kind == "ident" and inner[0].text == "all" \
            and _is(inner[1], "(") and _is(inner[-1], ")"):
        depth = 0
        for t in inner[2:-1]:
            if t.text == "(":
                depth += 1
            elif t.text == ")":
                depth -= 1
            elif depth == 0 and t.kind == "ident" and t.text == "test":
                return True
    return False


def _cfg_bracket_is_test(toks, bracket_idx):
    """(is_test, index_past_]) for `#[cfg(...)]` / `#![cfg(...)]` at `[`."""
    if bracket_idx + 2 >= len(toks):
        return None
    if not (_is(toks[bracket_idx], "[") and toks[bracket_idx + 1].kind == "ident"
            and toks[bracket_idx + 1].text == "cfg" and _is(toks[bracket_idx + 2], "(")):
        return None
    depth = 0
    for j in range(bracket_idx + 2, len(toks)):
        if toks[j].text == "(":
            depth += 1
        elif toks[j].text == ")":
            depth -= 1
            if depth == 0:
                if j + 1 < len(toks) and _is(toks[j + 1], "]"):
                    return _cfg_expr_is_test(toks[bracket_idx + 3:j]), j + 2
                return None
    return None


def _cfg_test_attr(toks, i):
    """If toks[i] starts a test `#[cfg(...)]`, return index past `]`, else None."""
    if i + 1 >= len(toks) or not _is(toks[i], "#") or not _is(toks[i + 1], "["):
        return None
    parsed = _cfg_bracket_is_test(toks, i + 1)
    if parsed is None:
        return None
    is_test, past = parsed
    return past if is_test else None


def find_test_regions(toks, file_path):
    """Return (regions, external_files).

    regions: list of (start_tok, end_tok) inclusive token ranges that
    belong to a `#[cfg(test)]` item.  external_files: `mod name;`
    declarations pointing at `name.rs` / `name/mod.rs` beside
    `file_path`, which are test files entirely.
    """
    # An inner `#![cfg(test)]` at the top makes the whole file test code.
    if len(toks) >= 3 and _is(toks[0], "#") and _is(toks[1], "!"):
        parsed = _cfg_bracket_is_test(toks, 2)
        if parsed is not None and parsed[0]:
            return [(0, len(toks) - 1)], []
    regions = []
    external = []
    i = 0
    while i < len(toks):
        past = _cfg_test_attr(toks, i)
        if past is None:
            i += 1
            continue
        j = past
        # Skip stacked attributes.
        while j + 1 < len(toks) and _is(toks[j], "#") and _is(toks[j + 1], "["):
            k = j + 2
            depth = 1
            while k < len(toks) and depth:
                if toks[k].text == "[":
                    depth += 1
                elif toks[k].text == "]":
                    depth -= 1
                k += 1
            j = k
        end = None
        # Skip `pub` / `pub(crate)` before `mod`.
        mod_idx = j
        if mod_idx < len(toks) and _is(toks[mod_idx], "pub"):
            mod_idx += 1
            if mod_idx + 2 < len(toks) and _is(toks[mod_idx], "("):
                mod_idx += 3  # `(` ident `)`
        if mod_idx < len(toks) and _is(toks[mod_idx], "mod") \
                and mod_idx + 1 < len(toks) and toks[mod_idx + 1].kind == "ident":
            name = toks[mod_idx + 1].text
            if mod_idx + 2 < len(toks) and _is(toks[mod_idx + 2], ";"):
                candidates = [file_path.parent / f"{name}.rs",
                              file_path.parent / name / "mod.rs"]
                if name == "tests" and file_path.stem not in ("mod", "lib", "main"):
                    # `mod tests;` in foo.rs is foo/tests.rs, not tests.rs
                    # beside foo.rs (beside it only for mod/lib/main).
                    candidates = [file_path.parent / file_path.stem / f"{name}.rs",
                                  file_path.parent / file_path.stem / name / "mod.rs"
                                  ] + candidates
                for cand in candidates:
                    if cand.is_file():
                        external.append(cand)
                        break
                end = mod_idx + 2
            elif mod_idx + 2 < len(toks) and _is(toks[mod_idx + 2], "{"):
                end = brace_end(toks, mod_idx + 2)
        if end is None:
            # fn / impl / struct / ...: the `}` matching the first `{`
            # at bracket depth 0, or a `;` at bracket depth 0 when no
            # `{` comes first.  `;` inside `[]`/`()` (e.g. `[u8; 4]`)
            # does not end the region.
            paren = brack = 0
            k = j
            while k < len(toks):
                t = toks[k]
                if t.text == "(":
                    paren += 1
                elif t.text == ")":
                    paren = max(0, paren - 1)
                elif t.text == "[":
                    brack += 1
                elif t.text == "]":
                    brack = max(0, brack - 1)
                elif paren == 0 and brack == 0 and t.text == "{":
                    end = brace_end(toks, k)
                    break
                elif paren == 0 and brack == 0 and t.text == ";":
                    end = k
                    break
                k += 1
            if end is None:
                end = j
        if end is None:
            end = j
        regions.append((i, end))
        i = end + 1
    return regions, external


def in_regions(regions, idx):
    return any(a <= idx <= b for a, b in regions)


# ------------------------------------------------------------- item spans


class Item:
    __slots__ = ("kind", "start", "end", "name", "trait", "type_name", "type_text")

    def __init__(self, kind, start, end, name, trait=None, type_name=None, type_text=None):
        self.kind = kind          # fn, impl, const, static
        self.start, self.end = start, end
        self.name = name
        self.trait = trait        # last segment of the trait path
        self.type_name = type_name
        self.type_text = type_text  # const/static type tokens joined


def find_items(toks):
    items = []
    for i, tok in enumerate(toks):
        if tok.kind == "ident" and tok.text == "fn" and i + 1 < len(toks) and toks[i + 1].kind == "ident":
            name = toks[i + 1].text
            # First `{`/`;` at bracket depth 0 (a `;` in `[u8; 4]` is not it).
            paren = brack = 0
            k = i + 2
            while k < len(toks):
                if toks[k].text == "(":
                    paren += 1
                elif toks[k].text == ")":
                    paren = max(0, paren - 1)
                elif toks[k].text == "[":
                    brack += 1
                elif toks[k].text == "]":
                    brack = max(0, brack - 1)
                elif paren == 0 and brack == 0 and toks[k].text in ("{", ";"):
                    break
                k += 1
            if k < len(toks) and _is(toks[k], "{"):
                end = brace_end(toks, k)
                if end is not None:
                    items.append(Item("fn", i, end, name))
            elif k < len(toks):
                items.append(Item("fn", i, k, name))
        elif tok.kind == "ident" and tok.text == "impl":
            j = i + 1
            if _is(toks[j], "!"):
                j += 1
            # Scan to `for` or `{` at angle depth 0.
            depth = 0
            for_idx = None
            k = j
            while k < len(toks) and not _is(toks[k], "{") and not _is(toks[k], ";"):
                if toks[k].text == "<":
                    depth += 1
                elif toks[k].text == ">":
                    depth -= 1
                elif toks[k].text == "for" and depth == 0 and toks[k].kind == "ident":
                    for_idx = k
                    break
                k += 1
            if k >= len(toks) or _is(toks[k], ";"):
                continue
            end = brace_end(toks, k)
            if end is None:
                continue
            if for_idx is not None:
                trait = toks[for_idx - 1].text if for_idx > j and toks[for_idx - 1].kind == "ident" else None
                type_name = toks[for_idx + 1].text if for_idx + 1 < len(toks) and toks[for_idx + 1].kind == "ident" else None
                # The type may be a path: take its last ident.
                m = for_idx + 1
                while m + 2 < len(toks) and _is(toks[m + 1], "::") and toks[m + 2].kind == "ident":
                    m += 2
                    type_name = toks[m].text
                items.append(Item("impl", i, end, type_name or "", trait=trait, type_name=type_name))
            else:
                type_name = toks[j].text if j < len(toks) and toks[j].kind == "ident" else ""
                m = j
                while m + 2 < len(toks) and _is(toks[m + 1], "::") and toks[m + 2].kind == "ident":
                    m += 2
                    type_name = toks[m].text
                items.append(Item("impl", i, end, type_name, type_name=type_name))
        elif tok.kind == "ident" and tok.text in ("const", "static") and i + 1 < len(toks) and toks[i + 1].kind == "ident" \
                and (i == 0 or toks[i - 1].text in ("}", ";", "{", "]", ")", "pub")):
            name = toks[i + 1].text
            type_text = None
            if _is(toks[i + 2], ":"):
                parts = []
                m = i + 3
                while m < len(toks) and not _is(toks[m], "="):
                    parts.append(toks[m].text)
                    m += 1
                type_text = "".join(parts)
            depth = 0
            m = i + 2
            while m < len(toks):
                if toks[m].text in ("{", "[", "("):
                    depth += 1
                elif toks[m].text in ("}", "]", ")"):
                    depth -= 1
                elif _is(toks[m], ";") and depth == 0:
                    break
                m += 1
            if m < len(toks):
                items.append(Item(tok.text, i, m, name, type_text=type_text))
    return items


def enclosing_item(items, idx):
    """Smallest item span containing token idx, or None."""
    best = None
    for it in items:
        if it.start <= idx <= it.end:
            if best is None or (it.end - it.start) < (best.end - best.start):
                best = it
    return best


def item_label(it):
    if it is None:
        return ""
    if it.kind == "fn":
        return f"fn {it.name}"
    if it.kind == "impl":
        if it.trait:
            return f"impl {it.trait} for {it.type_name}"
        return f"impl {it.type_name}"
    return f"{it.kind} {it.name}"


# ------------------------------------------------------------- use trees


def parse_use_tree(toks, i):
    """Parse the use-tree starting at token i (an ident, `crate`, `self`
    or `super`).  Return (entries, next_index) where entries is a list
    of (imported_name, path_segments)."""
    entries = []
    j = i
    segments = []
    while True:
        if toks[j].kind == "ident":
            segments.append(toks[j].text)
            j += 1
        else:
            break
        if _is(toks[j], "::") and _is(toks[j + 1], "{"):
            prefix = segments[:]
            j += 2
            while not _is(toks[j], "}"):
                if _is(toks[j], ";"):
                    break
                sub, j = parse_use_tree(toks, j)
                for name, path in sub:
                    entries.append((name, prefix + path))
                if _is(toks[j], ","):
                    j += 1
                    continue
                break
            if _is(toks[j], "}"):
                j += 1
            break
        if _is(toks[j], "::"):
            j += 1
            continue
        break
    if not entries and segments and j < len(toks) and _is(toks[j], "*"):
        entries.append(("*", segments))
        j += 1
    elif not entries and segments:
        if _is(toks[j], "as") and j + 1 < len(toks) and toks[j + 1].kind == "ident":
            entries.append((toks[j + 1].text, segments))
            j += 2
        elif segments[-1] == "self":
            entries.append((segments[-2] if len(segments) > 1 else segments[-1], segments[:-1]))
        else:
            entries.append((segments[-1], segments))
    return entries, j


class Imports(dict):
    """Imported name -> path segments, plus `.globs`: module paths of
    `use ...::*;` imports (any item used from such a module)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.globs = []


def collect_imports(toks, regions):
    """Map imported name -> path segments for `use` statements outside
    test regions."""
    imports = Imports()
    imports.globs = []
    i = 0
    while i < len(toks):
        if toks[i].kind == "ident" and toks[i].text == "use" and not in_regions(regions, i):
            entries, j = parse_use_tree(toks, i + 1)
            for name, path in entries:
                if name == "*":
                    imports.globs.append(path)
                else:
                    imports[name] = path
            i = max(j, i + 1)
        else:
            i += 1
    return imports


# ------------------------------------------------------------- families


def parse_enum_variants(toks, enum_name):
    """Variant names of `pub enum <enum_name>` in token stream, or None."""
    for i in range(len(toks) - 2):
        if (toks[i].kind == "ident" and toks[i].text == "enum"
                and toks[i + 1].kind == "ident" and toks[i + 1].text == enum_name
                and _is(toks[i + 2], "{")):
            end = brace_end(toks, i + 2)
            if end is None:
                return []
            variants = []
            depth = 1
            prev = "{"
            for k in range(i + 3, end):
                t = toks[k]
                if t.text == "{":
                    depth += 1
                elif t.text == "}":
                    depth -= 1
                elif depth == 1 and t.kind == "ident" and prev in ("{", ",", "}", "]"):
                    # `]` covers a variant after an attribute, e.g. `#[default] Qwen`.
                    variants.append(t.text)
                prev = t.text
            return variants
    return None


def family_keys(variants):
    return [v.lower() for v in variants]


def parse_families_array(toks):
    """Static names in `FAMILIES = &[&A, &B, ...]`, in order, or None."""
    for i, tok in enumerate(toks):
        if tok.kind == "ident" and tok.text == "FAMILIES":
            j = i + 1
            while j < len(toks) and not _is(toks[j], "="):
                j += 1
            k = j + 1
            while k < len(toks) and not _is(toks[k], "["):
                k += 1
            if k >= len(toks):
                return None
            names = []
            depth = 0
            for m in range(k, len(toks)):
                if _is(toks[m], "["):
                    depth += 1
                elif _is(toks[m], "]"):
                    depth -= 1
                    if depth == 0:
                        return names
                elif depth == 1 and toks[m].kind == "ident" and m > 0 and _is(toks[m - 1], "&"):
                    names.append(toks[m].text)
            return names
    return None


def _static_type_name(toks, static_name):
    """Type name of `static <static_name>: Type`, or None."""
    for i in range(len(toks) - 3):
        if toks[i].kind == "ident" and toks[i].text == "static" \
                and toks[i + 1].kind == "ident" and toks[i + 1].text == static_name \
                and _is(toks[i + 2], ":") and toks[i + 3].kind == "ident":
            return toks[i + 3].text
    return None


def registry_variants(root, toks):
    """Variant names for `FAMILIES` entries, in `FAMILIES` order.

    Each entry is a family static (`&DEEPSEEK41`); its variant is the
    type the static is declared with (`pub static DEEPSEEK41:
    DeepSeek41`), resolved through the registry's `use` imports.  An
    entry that cannot be resolved keeps its static name, whose
    lowercased form is still the family key.  None when `FAMILIES`
    is absent or empty.
    """
    names = parse_families_array(toks)
    if not names:
        return None
    imports = collect_imports(toks, [])
    variants = []
    for name in names:
        variant = None
        path = imports.get(name)
        if path and path[0] == "crate" and len(path) >= 3:
            base = Path(root) / "crates" / "flowtilla-families" / "src"
            d = base
            for seg in path[1:-1]:
                if (d / seg / "mod.rs").is_file():
                    d = d / seg
                elif (d / f"{seg}.rs").is_file():
                    d = d / f"{seg}.rs"
                    break
                else:
                    d = None
                    break
            else:
                cand = d / "mod.rs" if d is not None else None
                d = cand if cand is not None and cand.is_file() else None
            if d is not None and d.is_file():
                variant = _static_type_name(
                    tokenize(d.read_text(encoding="utf-8", errors="replace")), name)
        if variant is None:
            # Fallback: the static's file is under the families crate.
            src_dir = Path(root) / "crates" / "flowtilla-families" / "src"
            if src_dir.is_dir():
                for cand in sorted(src_dir.rglob("*.rs")):
                    variant = _static_type_name(
                        tokenize(cand.read_text(encoding="utf-8", errors="replace")), name)
                    if variant:
                        break
        variants.append(variant or name)
    return variants


def ordered_keys(keys):
    """Keys longest first (so qwen4 beats qwen), then stable."""
    return sorted(keys, key=len, reverse=True)


def match_word_family(words, keys, aliases):
    """Family for a `_`-separated word list (lowercased), longest first."""
    for key in ordered_keys(keys):
        if key in words:
            return key
        for alias in aliases.get(key, ()):
            if alias in words:
                return key
    return None


def family_for_segment(segment, keys):
    """Family of a module segment such as `qwen_dialect` or `gemma4`.

    Segments are lowercase snake_case; CamelCase variant names never
    count as module segments.
    """
    if segment != segment.lower():
        return None
    for key in ordered_keys(keys):
        if segment == key or segment.startswith(key + "_"):
            return key
    return None


def is_family_module_rel(rel, keys):
    """(family, kind) if rel is a family-module file, else (None, None)."""
    parts = rel.parts
    if len(parts) >= 4 and parts[0] == "crates" and parts[2] == "src":
        if parts[3:] and parts[-1].endswith(".rs"):
            stem = parts[-1][:-3]
            if parts[1] == "flowtilla-models" and len(parts) == 4:
                fam = family_for_segment(stem, keys) if "_" in stem else None
                if fam:
                    return fam, "family-module"
            if parts[1] == "flowtilla-engine" and parts[3:-1] == ("basalt", "render"):
                fam = family_for_segment(stem, keys)
                if fam:
                    return fam, "family-module"
            if (parts[1] == "flowtilla-families" and len(parts) == 5
                    and stem in ("dialect", "encoding", "completion", "images", "tools")):
                fam = family_for_segment(parts[3], keys)
                if fam:
                    return fam, "family-module"
    return None, None


def resolve_item_family(name, imports, keys, aliases):
    """(a) SHARED_ITEMS, (b) import module, (c) KNOWN_ITEMS, (d) None."""
    if name in SHARED_ITEMS:
        return "shared"
    path = imports.get(name)
    if path:
        for seg in path:
            fam = family_for_segment(seg, keys)
            if fam:
                return fam
    for glob in getattr(imports, "globs", ()):
        for seg in glob:
            fam = family_for_segment(seg, keys)
            if fam:
                return fam
    if name in KNOWN_ITEMS:
        fam = KNOWN_ITEMS[name]
        if fam in keys:
            return fam
    return None


# ------------------------------------------------------------- members


def _word_list_from_tokens(toks, a, b):
    words = []
    for t in toks[a:b + 1]:
        if t.kind == "ident":
            words.extend(t.text.lower().split("_"))
        elif t.kind == "string" and t.value:
            words.extend(re.findall(r"[a-z0-9]+", t.value.lower()))
    return words


def _contains_seq(words, seq):
    if not seq or len(seq) > len(words):
        return False
    return any(words[k:k + len(seq)] == seq for k in range(len(words) - len(seq) + 1))


def _dict_matches_seeds(candidates):
    """RUST_TO_PYTHON members for item-name candidates (word sequences)."""
    found = set()
    cand_words = [c.lower().split("_") for c in candidates if c]
    for key, members in RUST_TO_PYTHON.items():
        if key == "dialect_for":
            continue  # the selector, not a `Dialect` member
        if any(_contains_seq(w, key.lower().split("_")) for w in cand_words):
            found.update(members)
    return found


def _statement_bounds(toks, idx):
    """Token range of the statement containing idx.

    Stops at `;`/`{`/`}`/`=>`/`,` at bracket depth 0, so a struct
    literal field is its own statement, not the whole literal.
    """
    a = idx
    depth = 0
    while a > 0:
        prev = toks[a - 1].text
        if prev in (")", "]"):
            depth += 1
        elif prev in ("(", "["):
            if depth == 0:
                break
            depth -= 1
        elif depth == 0 and prev in (";", "{", "}", "=>", ","):
            break
        a -= 1
    b = idx
    depth = 0
    while b + 1 < len(toks):
        nxt = toks[b + 1].text
        if nxt in ("(", "["):
            depth += 1
        elif nxt in (")", "]"):
            if depth == 0:
                break
            depth -= 1
        elif depth == 0 and nxt in (";", "{", "}", "=>", ","):
            break
        b += 1
    return a, b


def _match_arm_bounds(toks, idx):
    """Token range of the match body whose `match` is at idx, or None."""
    k = idx + 1
    while k < len(toks) and not _is(toks[k], "{") and not _is(toks[k], ";"):
        k += 1
    if k >= len(toks) or not _is(toks[k], "{"):
        return None
    end = brace_end(toks, k)
    return (k, end) if end is not None else None


def compute_members(toks, item, dispatch_idx, kind, enum_name, python_members):
    """Members of the dispatch point's own region only.

    enum-match: its arms; enum-test/construct (and dispatch-call,
    pretokenizer-key, family-ref): its statement; family-fn/impl/const:
    the item's own span.  Python member names match only as whole
    identifiers or UPPER_CASE constants in that region; RUST_TO_PYTHON
    matches only whole identifiers in the region (RenderTemplate only
    as the matched enum `RenderTemplate::...`), plus word sequences in
    the item's own name for family-* / enum-match points.
    """
    if item is not None and getattr(item, "kind", None) == "mod":
        return []
    seeds = []
    if kind in ("family-fn", "family-impl", "family-const") and item is not None:
        if item.kind == "fn":
            seeds.append(item.name)
        elif item.kind == "impl":
            seeds.extend([item.trait, item.type_name])
        else:
            seeds.append(item.name)
        a, b = item.start, item.end
    elif kind == "enum-match":
        bounds = _match_arm_bounds(toks, dispatch_idx)
        if bounds is None:
            return []
        a, b = bounds
        if item is not None and item.kind == "fn":
            seeds.append(item.name)
        elif item is not None and item.kind == "impl":
            seeds.extend([item.trait, item.type_name])
    elif kind == "string-key" and item is not None and dispatch_idx == item.start:
        a, b = item.start, item.end
    elif kind == "string-key":
        a = dispatch_idx
        b = a
        while b + 1 < len(toks) and not _is(toks[b + 1], "=>"):
            b += 1
    else:
        a, b = _statement_bounds(toks, dispatch_idx)
    found = _dict_matches_seeds(seeds)
    # RUST_TO_PYTHON by whole identifier in the region.
    for k in range(a, b + 1):
        t = toks[k]
        if t.kind != "ident" or t.text not in RUST_TO_PYTHON or t.text == "dialect_for":
            continue
        if t.text == "RenderTemplate":
            if k + 1 <= b and _is(toks[k + 1], "::"):
                found.update(RUST_TO_PYTHON["RenderTemplate"])
            continue
        found.update(RUST_TO_PYTHON[t.text])
    if python_members:
        pm = set(python_members)
        for t in toks[a:b + 1]:
            if t.kind == "ident" and (t.text in pm or (t.text.isupper()
                                                       and t.text.lower() in pm)):
                found.add(t.text if t.text in pm else t.text.lower())
    return sorted(found)


# ------------------------------------------------------------- scanning


class Row:
    __slots__ = ("file", "line", "kind", "family", "item", "members", "arms")

    def __init__(self, file, line, kind, family, item, members, arms=None):
        self.file, self.line, self.kind = file, line, kind
        self.family, self.item, self.members, self.arms = family, item, members, arms


def _string_key_family(values, keys, arch_families, is_list):
    """Family for string literals in a const/static item or match arm.

    A family key or alias wins; an architecture name (from Python's
    or Rust's `dialect_for`) maps to its family, or to `all` for an
    architecture list.
    """
    values = [v for v in values if v]
    for key in ordered_keys(keys):
        if key in values or any(a in values for a in ALIASES.get(key, ())):
            return key
    if arch_families:
        for v in values:
            if v in arch_families:
                if is_list:
                    return "all"
                return arch_families[v] or v
    return None


def _claims_facts(root):
    """(arch_eq, variant_by_arch, qwen_archs) from families' `claims` fns.

    A named family claims with `arch == Some("x")`; the Qwen/Qwen4
    fallbacks claim a `match arch` set (`None | Some("qwen4exp" |
    "qwen35" | "qwen35moe")`), which is the registry-era `QWEN_ARCHS`.
    Test regions are excluded.
    """
    arch_eq = set()
    variant_by_arch = {}
    qwen_archs = []
    src_dir = Path(root) / "crates" / "flowtilla-families" / "src"
    if not src_dir.is_dir():
        return arch_eq, variant_by_arch, qwen_archs
    for path in sorted(src_dir.glob("*/engines/basalt.rs")):
        family_key = path.relative_to(src_dir).parts[0]
        toks = tokenize(path.read_text(encoding="utf-8", errors="replace"))
        regions, _ = find_test_regions(toks, path)
        for it in find_items(toks):
            if it.kind != "fn" or it.name != "claims" or in_regions(regions, it.start):
                continue
            for idx in range(it.start, it.end - 4):
                if in_regions(regions, idx):
                    continue
                if toks[idx].kind == "ident" and toks[idx].text == "arch" \
                        and _is(toks[idx + 1], "==") and toks[idx + 2].kind == "ident" \
                        and toks[idx + 2].text == "Some" and _is(toks[idx + 3], "(") \
                        and toks[idx + 4].kind == "string":
                    arch = toks[idx + 4].value or ""
                    arch_eq.add(arch)
                    variant_by_arch[arch] = family_key
                if family_key in ("qwen", "qwen4") and toks[idx].kind == "ident" \
                        and toks[idx].text == "Some" and _is(toks[idx + 1], "("):
                    depth = 0
                    for k in range(idx + 1, it.end + 1):
                        if _is(toks[k], "("):
                            depth += 1
                        elif _is(toks[k], ")"):
                            depth -= 1
                            if depth == 0:
                                break
                        elif toks[k].kind == "string" and toks[k].value \
                                and toks[k].value not in qwen_archs:
                            qwen_archs.append(toks[k].value)
    return arch_eq, variant_by_arch, qwen_archs


def _registry_selector_facts(root):
    """Selector facts from the registry, or None when it is absent.

    `NOT_PORTED` and the `if let Some(arch)` shape come from
    `registry.rs`; the architecture claims come from each family's
    `claims` fn (see `_claims_facts`).
    """
    path = Path(root) / REGISTRY_RS
    if not path.is_file():
        return None
    toks = tokenize(path.read_text(encoding="utf-8", errors="replace"))
    regions, _ = find_test_regions(toks, path)
    _arch_eq, not_ported, _qwen_archs = _rust_arch_tables(toks, regions)
    arch_eq, variant_by_arch, qwen_archs = _claims_facts(root)
    return {"arch_eq": arch_eq, "not_ported": not_ported,
            "qwen_archs": qwen_archs, "variant_by_arch": variant_by_arch,
            "has_if_let_some": _rust_has_if_let_some_arch(toks, regions)}


def _rust_dialect_for_arch_map(root):
    """arch -> family variant from Rust's selector.

    Registry era: `NOT_PORTED` from `registry.rs` (as None, a known
    architecture with no family), the Qwen/Qwen4 arch set from the
    `claims` fns (as `qwen`), and each named family's claimed arch
    (as its family key).  Pre-T2.5: the same facts from
    `dialect.rs`'s `NOT_PORTED` / `QWEN_ARCHS` tables and its
    `dialect_for` `arch ==` tests.  Test regions are excluded.
    """
    facts = _registry_selector_facts(root)
    if facts is not None:
        mapping = {}
        for arch in facts["not_ported"]:
            mapping.setdefault(arch, None)
        for arch in facts["qwen_archs"]:
            mapping.setdefault(arch, "qwen")
        mapping.update(facts["variant_by_arch"])
        return mapping
    mapping = {}
    path = Path(root) / DIALECT_RS
    if not path.is_file():
        return mapping
    toks = tokenize(path.read_text(encoding="utf-8", errors="replace"))
    regions, _ = find_test_regions(toks, path)
    # Tables first (so direct `arch ==` tests win below).
    _arch_eq, not_ported, qwen_archs = _rust_arch_tables(toks, regions)
    for arch in not_ported:
        mapping.setdefault(arch, None)
    for arch in qwen_archs:
        mapping.setdefault(arch, "qwen")
    items = find_items(toks)
    for it in items:
        if it.kind != "fn" or it.name != "dialect_for" or in_regions(regions, it.start):
            continue
        for idx in range(it.start, it.end - 2):
            if in_regions(regions, idx):
                continue
            if toks[idx].kind == "ident" and toks[idx].text == "arch" \
                    and _is(toks[idx + 1], "==") and toks[idx + 2].kind == "string":
                arch = toks[idx + 2].value or ""
                # Next `return Ok(DialectKind::V)` (a bare
                # `return DialectKind::V` is accepted too) after this test.
                for j in range(idx + 3, it.end):
                    if toks[j].kind == "ident" and toks[j].text == "return":
                        k = j + 1
                        if k + 1 < len(toks) and toks[k].kind == "ident" \
                                and toks[k].text == "Ok" and _is(toks[k + 1], "("):
                            k += 2
                        if k + 2 < len(toks) and toks[k].kind == "ident" \
                                and _is(toks[k + 1], "::") and toks[k + 2].kind == "ident":
                            mapping[arch] = toks[k + 2].text
                        break
                    if toks[j].kind == "ident" and toks[j].text == "if" and j > idx + 3:
                        break
    return mapping


def _git_describe(basalt_dir):
    try:
        proc = subprocess.run(["git", "-C", str(basalt_dir), "describe", "--tags"],
                              capture_output=True, text=True)
    except OSError:
        return None
    return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else None


def _rust_has_if_let_some_arch(toks, regions):
    """True when production `dialect_for` starts with `if let Some(arch)`."""
    for it in find_items(toks):
        if it.kind != "fn" or it.name != "dialect_for" or in_regions(regions, it.start):
            continue
        for j in range(it.start, max(it.start, it.end - 4)):
            if toks[j].kind == "ident" and toks[j].text == "if" \
                    and toks[j + 1].kind == "ident" and toks[j + 1].text == "let" \
                    and toks[j + 2].kind == "ident" and toks[j + 2].text == "Some" \
                    and _is(toks[j + 3], "(") and toks[j + 4].kind == "ident" \
                    and toks[j + 4].text == "arch":
                return True
    return False


def scan_file(root, path, rel, families, keys, variants, python_members, arch_families=None):
    """Dispatch rows, test-region line set and imports for one src file.

    Returns (rows, unresolved, test_lines, imports, test_region_tok_ranges).
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    toks = tokenize(text)
    regions, _external = find_test_regions(toks, path)
    items = find_items(toks)
    imports = collect_imports(toks, regions)

    fam, is_mod = is_family_module_rel(rel, keys)
    if is_mod:
        row = Row(rel.as_posix(), 1, "family-module", fam, f"mod {path.stem}",
                  _module_members(toks, python_members))
        return [row], [], set(), imports, regions

    rows = []
    unresolved = []

    def add(idx, kind, family, arms=None, enum_name=None):
        it = enclosing_item(items, idx)
        # For family-fn / family-const / family-impl the point *is* the
        # item; enclosing_item already returns it (smallest span).
        row = Row(rel.as_posix(), toks[idx].line, kind, family, item_label(it),
                  compute_members(toks, it, idx, kind, enum_name, python_members), arms)
        rows.append(row)
        if family == "?":
            name = enum_name or ""
            if kind == "family-impl" and it is not None:
                name = it.type_name or ""
            elif kind == "family-const" and it is not None:
                name = it.name
            elif kind.startswith("enum-"):
                name = toks[idx].text
            unresolved.append({"file": rel.as_posix(), "line": row.line,
                               "kind": kind, "name": name})
        return row

    # -- enum-match: one row per match whose arms name a variant.
    # Only arm *patterns* are consumed; arm bodies are scanned too, so
    # a family match nested in an arm is found as its own row.
    consumed = []  # token ranges of match arm patterns
    i = 0
    while i < len(toks):
        if toks[i].kind == "ident" and toks[i].text == "match" and not in_regions(regions, i) \
                and not in_regions(consumed, i):
            k = i + 1
            while k < len(toks) and not _is(toks[k], "{") and not _is(toks[k], ";"):
                k += 1
            if k < len(toks) and _is(toks[k], "{"):
                end = brace_end(toks, k)
                if end is not None:
                    has_variant, arms = _match_has_variants(toks, k, end, variants, items)
                    if has_variant:
                        consumed.extend(_match_pattern_ranges(toks, k, end))
                        add(i, "enum-match", "all", arms=arms)
        i += 1

    # -- enum-test / enum-construct
    for idx in range(len(toks) - 2):
        if in_regions(regions, idx) or in_regions(consumed, idx):
            continue
        fam = _variant_family(toks, idx, variants, items, keys)
        if fam is None:
            continue
        kind = "enum-test" if _in_test_context(toks, idx, regions) else "enum-construct"
        enum_name = toks[idx].text if toks[idx].kind == "ident" else None
        if fam == "?":
            add(idx, kind, "?", enum_name=enum_name)
        else:
            add(idx, kind, fam, enum_name=enum_name)

    # -- family-fn
    for it in items:
        if it.kind != "fn" or in_regions(regions, it.start):
            continue
        fam = match_word_family(it.name.lower().split("_"), keys, ALIASES)
        if fam:
            add(it.start, "family-fn", fam)

    # -- family-impl
    for it in items:
        if it.kind != "impl" or not it.trait or in_regions(regions, it.start):
            continue
        if it.trait == "ShapeParser":
            fam = resolve_item_family(it.type_name, imports, keys, ALIASES) or "?"
            add(it.start, "family-impl", fam)
        else:
            fam = resolve_item_family(it.type_name, imports, keys, ALIASES)
            if fam:
                add(it.start, "family-impl", fam)

    # -- family-const
    for it in items:
        if it.kind not in ("const", "static") or in_regions(regions, it.start):
            continue
        fam = match_word_family(it.name.lower().split("_"), keys, ALIASES)
        type_last = it.type_text.split("::")[-1].strip() if it.type_text else ""
        if fam:
            add(it.start, "family-const", fam)
        elif type_last == "MediaDialect":
            fam2 = resolve_item_family(it.name, imports, keys, ALIASES)
            add(it.start, "family-const", fam2 or "?")

    # -- string-key: const/static or match arm keyed only by a string
    # literal (family key, alias, or architecture name).
    for it in items:
        if it.kind not in ("const", "static") or in_regions(regions, it.start):
            continue
        _vals = [t.value for t in toks[it.start:it.end + 1]
                 if t.kind == "string" and t.value]
        if not _vals:
            continue
        _fam = _string_key_family(_vals, keys, arch_families,
                                  bool(it.type_text and "[" in it.type_text))
        if _fam:
            add(it.start, "string-key", _fam)
    for _mi in range(len(toks)):
        if not (toks[_mi].kind == "ident" and toks[_mi].text == "match"
                and not in_regions(regions, _mi)):
            continue
        _k = _mi + 1
        while _k < len(toks) and not _is(toks[_k], "{") and not _is(toks[_k], ";"):
            _k += 1
        if _k >= len(toks) or not _is(toks[_k], "{"):
            continue
        _end = brace_end(toks, _k)
        if _end is None:
            continue
        _brace = _paren = _brack = 0
        _pat_start = _k + 1
        _in_pat = True
        for _p in range(_k, _end + 1):
            _t = toks[_p]
            if _t.text == "{":
                _brace += 1
            elif _t.text == "}":
                _brace -= 1
            elif _t.text == "(":
                _paren += 1
            elif _t.text == ")":
                _paren -= 1
            elif _t.text == "[":
                _brack += 1
            elif _t.text == "]":
                _brack -= 1
            if _brace == 1 and _paren == 0 and _brack == 0:
                if _in_pat and _t.text == "=>":
                    _vals = [t.value for t in toks[_pat_start:_p]
                             if t.kind == "string" and t.value]
                    _fam = _string_key_family(_vals, keys, arch_families, False)
                    if _fam and _pat_start < len(toks) \
                            and not in_regions(regions, _pat_start):
                        add(_pat_start, "string-key", _fam)
                    _in_pat = False
                elif not _in_pat and _t.text == ",":
                    _pat_start = _p + 1
                    _in_pat = True

    # -- family-mod
    for idx in range(len(toks) - 2):
        if not (_is(toks[idx], "mod") and toks[idx + 1].kind == "ident"
                and toks[idx + 2].text in (";", "{") and not in_regions(regions, idx)):
            continue
        fam = family_for_segment(toks[idx + 1].text, keys)
        if fam:
            it = Item("mod", idx, idx, toks[idx + 1].text)
            rows.append(Row(rel.as_posix(), toks[idx].line, "family-mod", fam,
                            f"mod {toks[idx + 1].text}",
                            compute_members(toks, it, idx, "family-mod", None, python_members)))

    # -- family-ref
    for idx in range(len(toks)):
        if toks[idx].kind != "ident" or in_regions(regions, idx) or in_regions(consumed, idx):
            continue
        if _is(toks[idx - 1], "::") if idx > 0 else False:
            continue
        chain = _path_chain(toks, idx)
        if len(chain) < 2:
            continue
        if chain[-1] in SHARED_ITEMS:
            add(idx, "family-ref", "shared")
            continue
        for seg in chain[1:]:
            fam = family_for_segment(seg, keys)
            if fam:
                add(idx, "family-ref", fam)
                break

    # -- pretokenizer-key (bpe.rs only)
    if rel == BPE_RS:
        for idx in range(len(toks)):
            if in_regions(regions, idx):
                continue
            if toks[idx].kind == "ident" and toks[idx].text == "pre" and idx + 2 < len(toks) \
                    and toks[idx + 1].text in ("==", "!=") and toks[idx + 2].kind == "string":
                _pretokenizer_row(rows, toks, idx, idx + 2, items, keys, python_members, rel,
                                  arch_families, unresolved)
            elif toks[idx].kind == "string" and idx + 2 < len(toks) \
                    and toks[idx + 1].text in ("==", "!=") and toks[idx + 2].kind == "ident" \
                    and toks[idx + 2].text == "pre":
                _pretokenizer_row(rows, toks, idx, idx, items, keys, python_members, rel,
                                  arch_families, unresolved)

    # -- dispatch-call
    for idx, tok in enumerate(toks):
        if tok.kind == "ident" and tok.text in DISPATCH_CALLS \
                and idx + 1 < len(toks) and _is(toks[idx + 1], "(") \
                and not (_is(toks[idx - 1], "fn") if idx > 0 else False) \
                and not in_regions(regions, idx):
            add(idx, "dispatch-call", "all")

    test_lines = set()
    for a, b in regions:
        test_lines.update(range(toks[a].line, toks[b].line + 1)) if a < len(toks) and b < len(toks) else None
    return rows, unresolved, test_lines, imports, regions


def _module_members(toks, python_members):
    if not python_members:
        return []
    words = _word_list_from_tokens(toks, 0, len(toks) - 1)
    return sorted(m for m in python_members if _contains_seq(words, m.split("_")))


def _match_pattern_ranges(toks, open_idx, end):
    """Token ranges of the arm patterns of a match body (up to `=>`)."""
    ranges = []
    depth = 0
    in_pat = True
    pat_start = open_idx + 1
    pending = None
    for k in range(open_idx, end + 1):
        t = toks[k]
        if t.text == "{":
            depth += 1
            continue
        if t.text == "}":
            depth -= 1
            if depth == 1 and not in_pat:
                pending = k + 1
            continue
        if depth != 1:
            continue
        if in_pat and t.text == "=>":
            ranges.append((pat_start, k - 1))
            in_pat = False
            pending = None
        elif not in_pat and pending is not None:
            if t.text == ",":
                pat_start, in_pat, pending = k + 1, True, None
            else:
                pat_start, in_pat, pending = pending, True, None
        elif not in_pat and t.text == ",":
            pat_start, in_pat = k + 1, True
    return ranges


def _match_has_variants(toks, open_idx, end, variants, items):
    """(has_variant, arm_count) for the match body starting at open_idx."""
    has = False
    arms = 0
    depth = 0
    for k in range(open_idx, end + 1):
        t = toks[k]
        if t.text == "{":
            depth += 1
        elif t.text == "}":
            depth -= 1
        elif depth == 1 and t.text == "=>":
            arms += 1
        elif depth == 1 and k + 2 <= end and t.kind == "ident" \
                and _is(toks[k + 1], "::") and toks[k + 2].kind == "ident":
            if t.text in variants and toks[k + 2].text in variants[t.text]:
                has = True
            elif t.text == "Self" and toks[k + 2].text in _impl_enum_variants(toks, k, variants, items):
                has = True
    return has, arms


def _impl_enum_variants(toks, idx, variants, items):
    impls = [it for it in items
             if it.kind == "impl" and not it.trait and it.start <= idx <= it.end]
    if impls:
        it = min(impls, key=lambda it: it.end - it.start)
        if it.type_name in variants:
            return variants[it.type_name]
    return ()


def _variant_family(toks, idx, variants, items, keys):
    """Family for a `X::V` occurrence at idx, or None if not a variant
    occurrence.  Returns "?" when the variant has no family."""
    if not (toks[idx].kind == "ident" and _is(toks[idx + 1], "::")
            and idx + 2 < len(toks) and toks[idx + 2].kind == "ident"):
        return None
    head, variant = toks[idx].text, toks[idx + 2].text
    if head == "Self":
        allowed = _impl_enum_variants(toks, idx, variants, items)
        if variant not in allowed:
            return None
        fam = variant.lower()
        return fam if fam in keys else "?"
    if head in variants and variant in variants[head]:
        if head == "RenderTemplate" and variant in RENDER_TEMPLATE_FAMILY:
            return RENDER_TEMPLATE_FAMILY[variant]
        fam = variant.lower()
        return fam if fam in keys else "?"
    return None


def _in_test_context(toks, idx, regions):
    # Adjacent comparison.
    if idx > 0 and toks[idx - 1].text in ("==", "!="):
        return True
    if idx + 1 < len(toks) and toks[idx + 1].text in ("==", "!="):
        return True
    # Inside a `matches!(...)` macro call.
    for k in range(max(0, idx - 60), idx):
        if toks[k].kind == "ident" and toks[k].text == "matches" and _is(toks[k + 1], "!") \
                and _is(toks[k + 2], "("):
            end = _paren_end(toks, k + 2)
            if end is not None and idx < end:
                return True
    # In an `if` / `else if` condition: an `if` before idx with no
    # `{`, `}` or `;` between it and the occurrence.
    for k in range(idx - 1, max(-1, idx - 80), -1):
        if toks[k].text in ("{", "}", ";"):
            break
        if toks[k].kind == "ident" and toks[k].text == "if":
            return True
    return False


def _paren_end(toks, open_idx):
    depth = 0
    for j in range(open_idx, len(toks)):
        if toks[j].text == "(":
            depth += 1
        elif toks[j].text == ")":
            depth -= 1
            if depth == 0:
                return j
    return None


def _path_chain(toks, idx):
    chain = [toks[idx].text]
    j = idx
    while j + 2 < len(toks) and _is(toks[j + 1], "::") and toks[j + 2].kind == "ident":
        chain.append(toks[j + 2].text)
        j += 2
    return chain


def _pretokenizer_row(rows, toks, idx, lit_idx, items, keys, python_members, rel,
                        arch_families=None, unresolved=None):
    lit = toks[lit_idx].value or ""
    fam = PRE_KEY_FAMILY.get(lit)
    if not fam:
        for key in ordered_keys(keys):
            if lit == key or lit in ALIASES.get(key, ()):
                fam = key
                break
    if not fam and arch_families and lit in arch_families:
        fam = arch_families[lit]
    if not fam:
        # Unknown pre literals are reported, never silently dropped.
        if unresolved is not None:
            unresolved.append({"file": rel.as_posix(), "line": toks[idx].line,
                               "kind": "pretokenizer-key", "name": lit})
        return
    it = enclosing_item(items, idx)
    rows.append(Row(rel.as_posix(), toks[idx].line, "pretokenizer-key", fam,
                    item_label(it),
                    compute_members(toks, it, idx, "pretokenizer-key", None, python_members)))


# ------------------------------------------------------------- basalt


def parse_basalt_members(basalt_dir):
    """(members, dialect_for_branches) from Basalt's serve/models/__init__.py."""
    path = Path(basalt_dir) / "serve/models/__init__.py"
    if not path.is_file():
        raise InputError(f"Basalt reference not found: serve/models/__init__.py under {basalt_dir}")
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        raise InputError(f"cannot parse Basalt {path}: {exc}")
    members = set()
    branches = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Dialect":
            for sub in node.body:
                if isinstance(sub, ast.Assign):
                    for target in sub.targets:
                        if isinstance(target, ast.Name):
                            members.add(target.id)
                elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                    members.add(sub.target.id)
                elif isinstance(sub, ast.FunctionDef):
                    members.add(sub.name)
        elif isinstance(node, ast.FunctionDef) and node.name == "dialect_for":
            for sub in node.body:
                if not isinstance(sub, ast.If):
                    continue
                archs = _dialect_for_archs(sub.test)
                if not archs:
                    continue
                cls = None
                for ret in _returns_in(sub.body):
                    if isinstance(ret.value, ast.Call) and isinstance(ret.value.func, ast.Name):
                        cls = ret.value.func.id  # last return wins (default branch)
                branches.append({"archs": archs, "class": cls})
    return sorted(members), branches


def _dialect_for_archs(test):
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return []
    if not (isinstance(test.left, ast.Name) and test.left.id == "arch"):
        return []
    right = test.comparators[0]
    if isinstance(test.ops[0], ast.Eq) and isinstance(right, ast.Constant) and isinstance(right.value, str):
        return [right.value]
    if isinstance(test.ops[0], ast.In) and isinstance(right, (ast.Tuple, ast.List)):
        out = []
        for elt in right.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                out.append(elt.value)
            elif isinstance(elt, ast.Constant) and elt.value is None:
                out.append("None")
        return out
    return []


def _returns_in(stmts):
    for stmt in stmts:
        if isinstance(stmt, ast.Return):
            yield stmt
        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, ast.stmt):
                yield from _returns_in([child])


def _rust_arch_tables(toks, regions=None):
    """(arch_eq_set, not_ported_list, qwen_archs_list) from a selector file.

    Works for legacy `dialect.rs` (both tables) and `registry.rs`
    (`NOT_PORTED` only; the Qwen arch set lives in the `claims` fns).
    """
    arch_eq = set()
    tables = {}
    for i, tok in enumerate(toks):
        if regions and in_regions(regions, i):
            continue
        if tok.kind == "ident" and tok.text == "const" and i + 1 < len(toks) and toks[i + 1].kind == "ident":
            name = toks[i + 1].text
            if name in ("NOT_PORTED", "QWEN_ARCHS"):
                vals = []
                k = i + 2
                while k < len(toks) and not _is(toks[k], "="):
                    k += 1
                depth = 0
                while k < len(toks):
                    if toks[k].text in ("{", "[", "("):
                        depth += 1
                    elif toks[k].text in ("}", "]", ")"):
                        depth -= 1
                    elif _is(toks[k], ";") and depth == 0:
                        break
                    elif toks[k].kind == "string" and toks[k].value:
                        vals.append(toks[k].value)
                    k += 1
                tables[name] = vals
        if tok.kind == "ident" and tok.text == "arch" and _is(toks[i + 1], "==") \
                and i + 2 < len(toks) and toks[i + 2].kind == "string":
            arch_eq.add(toks[i + 2].value or "")
    return arch_eq, tables.get("NOT_PORTED", []), tables.get("QWEN_ARCHS", [])


def build_basalt_diff(basalt_dir, root):
    members, branches = parse_basalt_members(basalt_dir)
    if not branches:
        raise InputError(
            "basalt: no dialect_for branches parsed from serve/models/__init__.py")
    facts = _registry_selector_facts(root)
    if facts is not None:
        arch_eq, not_ported, qwen_archs = (
            facts["arch_eq"], facts["not_ported"], facts["qwen_archs"])
        variant_by_arch = facts["variant_by_arch"]
        has_if_let_some = facts["has_if_let_some"]
    else:
        dialect_path = root / DIALECT_RS
        if not dialect_path.is_file():
            raise InputError(f"missing {DIALECT_RS.as_posix()}")
        dialect_toks = tokenize(dialect_path.read_text(encoding="utf-8", errors="replace"))
        regions, _ = find_test_regions(dialect_toks, dialect_path)
        arch_eq, not_ported, qwen_archs = _rust_arch_tables(dialect_toks, regions)
        variant_by_arch = _rust_dialect_for_arch_map(root)
        has_if_let_some = _rust_has_if_let_some_arch(dialect_toks, regions)
    describe = _git_describe(basalt_dir)
    qwen_special = "ported (Qwen or Qwen4 by protocol or template)"
    rows = []
    python_archs = set()
    for branch in branches:
        for arch in branch["archs"]:
            python_archs.add(arch)
            if arch in ("qwen4exp", "qwen35", "qwen35moe") and arch in qwen_archs:
                status = qwen_special
            elif arch == "None" and has_if_let_some:
                status = qwen_special
            elif arch in variant_by_arch and variant_by_arch[arch]:
                rust_variant = variant_by_arch[arch]
                if branch.get("class") and rust_variant.lower() == branch["class"].lower():
                    status = "ported"
                else:
                    status = f"ported-wrong (python {branch.get('class') or ''}, rust {rust_variant})"
            elif arch in arch_eq:
                status = "ported"
            elif arch in not_ported:
                status = "not-ported"
            else:
                status = "missing"
            rows.append({"arch": arch, "python_class": branch["class"], "status": status})
    rust_only = sorted((arch_eq | set(not_ported) | set(qwen_archs)) - python_archs)
    arch_families = {}
    for branch in branches:
        for arch in branch["archs"]:
            if branch.get("class"):
                arch_families[arch] = branch["class"].lower()
    return {"members": members, "rows": rows, "rust_only": rust_only,
            "arch_families": arch_families,
            "describe": describe, "git_describe": describe}


# ------------------------------------------------------------- inventory


def _crate_map(root):
    """Crate name -> src dir, from crates/*/Cargo.toml `name =` lines."""
    mapping = {}
    crates_dir = root / "crates"
    if crates_dir.is_dir():
        for cargo in sorted(crates_dir.glob("*/Cargo.toml")):
            for line in cargo.read_text(encoding="utf-8", errors="replace").splitlines():
                m = re.match(r'\s*name\s*=\s*"([^"]+)"', line)
                if m:
                    # Rust paths spell the crate with underscores.
                    mapping[m.group(1).replace("-", "_")] = cargo.parent / "src"
                    break
    return mapping


def _module_dirs(src_root, current_file):
    """Directories of the module prefixes ending at current_file.

    dirs[0] is the crate src root; dirs[-1] is the directory holding
    the current module's children (the module's own directory when
    the module has one, else its parent directory).
    """
    rel = current_file.relative_to(src_root)
    mod_parts = list(rel.parts[:-1]) + ([] if rel.stem == "mod" else [rel.stem])
    dirs = [src_root]
    d = src_root
    for part in mod_parts[:-1]:
        d = d / part
        dirs.append(d)
    if mod_parts:
        child = d / mod_parts[-1]
        dirs.append(child if child.is_dir() else d)
    return dirs


def _walk_module(base, rest):
    """Walk module segments from `base`; return a file or None."""
    if not rest:
        cand = base / "mod.rs"
        return cand if cand.is_file() else None
    d = base
    for seg in rest:
        if (d / seg / "mod.rs").is_file():
            d = d / seg
        elif (d / f"{seg}.rs").is_file():
            return d / f"{seg}.rs"
        else:
            return None
    cand = d / "mod.rs"
    return cand if cand.is_file() else None


def _resolve_module_file(root, src_root, current_file, segments):
    """Resolve a `crate::` / `self::` / `super::` module path to a file."""
    if not segments:
        return None
    if segments[0] == "crate":
        return _walk_module(src_root, segments[1:])
    if segments[0] in ("self", "super"):
        dirs = _module_dirs(src_root, current_file)
        level = len(dirs) - 1
        rest = segments
        while rest and rest[0] in ("self", "super"):
            if rest[0] == "super":
                level = max(0, level - 1)
            rest = rest[1:]
        return _walk_module(dirs[level], rest)
    return None  # caller handles crate names separately


def _resolve_use_path(root, crate_map, current_file, path):
    """Resolve a use path (segments) to a file, trying longest module
    prefix first.  Returns a root-relative Path or None."""
    if not path:
        return None
    src_root = None
    for d in current_file.parents:
        if d.name == "src":
            src_root = d
            break
    if src_root is None:
        return None
    if path[0] in crate_map:
        d = crate_map[path[0]]
        for seg in path[1:]:
            if (d / seg / "mod.rs").is_file():
                d = d / seg
            elif (d / f"{seg}.rs").is_file():
                return Path(os.path.relpath(d / f"{seg}.rs", root))
            else:
                return None
        cand = d / "mod.rs"
        return Path(os.path.relpath(cand, root)) if cand.is_file() else None
    if path[0] in ("crate", "self", "super"):
        # Try prefixes from longest to shortest.
        for k in range(len(path), 0, -1):
            resolved = _resolve_module_file(root, src_root, current_file, path[:k])
            if resolved is not None:
                return Path(os.path.relpath(resolved, root))
    return None


def _shared_for_family(root, crate_map, module_files, fn_sources, keys):
    """Non-family modules used by family-module files and family fns.

    `module_files`: rel paths of whole family-module files (all their
    imports count).  `fn_sources`: (rel, fn name) pairs; only imports
    whose name appears inside the fn body, and qualified paths inside
    the body, count — a family fn in a large file (main.rs) does not
    make the file's whole import list a capability.
    """
    found = set()
    local = set(crate_map)
    crates_dir = root / "crates"
    if crates_dir.is_dir():
        local.update(d.name.replace("-", "_") for d in crates_dir.iterdir()
                     if d.is_dir())
    heads = ("crate", "self", "super") + tuple(sorted(local))
    for rel in module_files:
        path = root / rel
        if not path.is_file():
            continue
        toks = tokenize(path.read_text(encoding="utf-8", errors="replace"))
        regions, _ = find_test_regions(toks, path)
        imports = collect_imports(toks, regions)
        for p in imports.values():
            _add_shared(found, p, keys, local, rel)
        for i, tok in enumerate(toks):
            if tok.kind == "ident" and tok.text in heads \
                    and i + 1 < len(toks) and _is(toks[i + 1], "::") \
                    and not in_regions(regions, i):
                chain = _path_chain(toks, i)
                if len(chain) >= 2:
                    _add_shared(found, chain, keys, local, rel)
    for rel, fn_name in fn_sources:
        path = root / rel
        if not path.is_file():
            continue
        toks = tokenize(path.read_text(encoding="utf-8", errors="replace"))
        regions, _ = find_test_regions(toks, path)
        imports = collect_imports(toks, regions)
        items = find_items(toks)
        spans = [it for it in items if it.kind == "fn" and it.name == fn_name
                 and not in_regions(regions, it.start)]
        for it in spans:
            used = {t.text for t in toks[it.start:it.end + 1] if t.kind == "ident"}
            for name, p in imports.items():
                if name in used:
                    _add_shared(found, p, keys, local, rel)
            for i in range(it.start, it.end + 1):
                tok = toks[i]
                if tok.kind == "ident" and tok.text in heads \
                        and i + 1 < len(toks) and _is(toks[i + 1], "::"):
                    chain = _path_chain(toks, i)
                    if len(chain) >= 2:
                        _add_shared(found, chain, keys, local, rel)
    return sorted(found)


def _crate_name_for_rel(rel):
    parts = Path(rel).parts
    if len(parts) >= 3 and parts[0] == "crates":
        return parts[1].replace("-", "_")
    return None


def _module_prefix_segments(rel):
    parts = Path(rel).parts
    if len(parts) >= 4 and parts[0] == "crates" and parts[2] == "src":
        segs = list(parts[3:-1])
        if Path(rel).stem != "mod":
            segs.append(Path(rel).stem)
        return segs
    return []


def _resolve_shared_path(path, keys, local_crates, current_rel):
    """Full crate-qualified path for a use/qualified path, or None."""
    if not path or len(path) < 2:
        return None
    if path[0] == "crate":
        crate_name = _crate_name_for_rel(current_rel)
        if not crate_name or len(path) < 3:
            return None
        if any(family_for_segment(seg, keys) for seg in path[1:]):
            return None
        return "::".join([crate_name] + list(path[1:]))
    if path[0] in ("self", "super"):
        crate_name = _crate_name_for_rel(current_rel)
        if not crate_name:
            return None
        prefix = _module_prefix_segments(current_rel)
        rest = list(path)
        while rest and rest[0] in ("self", "super"):
            if rest[0] == "super" and prefix:
                prefix.pop()
            rest = rest[1:]
        if not rest or len(prefix) + len(rest) < 2:
            return None
        if any(family_for_segment(seg, keys) for seg in rest):
            return None
        return "::".join([crate_name] + prefix + rest)
    if path[0] in local_crates and len(path) >= 3:
        if any(family_for_segment(seg, keys) for seg in path[1:]):
            return None
        return "::".join(path)
    return None  # external crate (std, serde_json, ...)


def _add_shared(found, path, keys, local_crates, current_rel=None):
    resolved = _resolve_shared_path(path, keys, local_crates, current_rel)
    if resolved:
        found.add(resolved)


def build_inventory(root, basalt_dir=None):
    root = Path(root)
    registry_path = root / REGISTRY_RS
    dialect_path = root / DIALECT_RS
    if registry_path.is_file():
        variants = registry_variants(
            root, tokenize(registry_path.read_text(encoding="utf-8", errors="replace")))
        if not variants:
            raise InputError(f"FAMILIES not found in {REGISTRY_RS.as_posix()}")
    elif dialect_path.is_file():
        dialect_toks = tokenize(dialect_path.read_text(encoding="utf-8", errors="replace"))
        variants = parse_enum_variants(dialect_toks, "DialectKind")
        if not variants:
            raise InputError(f"pub enum DialectKind not found in {DIALECT_RS.as_posix()}")
    else:
        raise InputError(
            f"missing {REGISTRY_RS.as_posix()} and {DIALECT_RS.as_posix()}")
    keys = family_keys(variants)
    render_variants = []
    render_path = root / RENDER_RS
    if render_path.is_file():
        render_variants = parse_enum_variants(
            tokenize(render_path.read_text(encoding="utf-8", errors="replace")), "RenderTemplate") or []
    variant_map = {"DialectKind": variants}
    if render_variants:
        variant_map["RenderTemplate"] = render_variants

    python_members = None
    basalt = None
    arch_families = {k: (v.lower() if isinstance(v, str) else v)
                     for k, v in _rust_dialect_for_arch_map(root).items()}
    if basalt_dir is not None:
        basalt = build_basalt_diff(basalt_dir, root)
        python_members = basalt["members"]
        arch_families.update(basalt.get("arch_families", {}))

    src_files = []
    for crate_src in sorted((root / "crates").glob("*/src")):
        if crate_src.is_dir():
            src_files.extend(sorted(crate_src.rglob("*.rs")))
    src_files.sort(key=lambda p: p.relative_to(root).as_posix())

    # External test files (`#[cfg(test)] mod name;`) are test files
    # entirely: collect them first so they are never scanned as
    # production.
    external_test_files = set()
    for path in src_files:
        toks = tokenize(path.read_text(encoding="utf-8", errors="replace"))
        _regs, external = find_test_regions(toks, path)
        for ext in external:
            external_test_files.add(Path(os.path.relpath(ext, root)).as_posix())

    rows, unresolved = [], []
    test_lines_by_file = {}
    imports_by_file = {}
    family_fn_files = {}  # family -> set of rel paths
    for path in src_files:
        rel = path.relative_to(root)
        if rel.as_posix() in external_test_files:
            continue
        frows, funres, test_lines, imports, _regions = scan_file(
            root, path, rel, variants, keys, variant_map, python_members, arch_families)
        rows.extend(frows)
        unresolved.extend(funres)
        test_lines_by_file[rel.as_posix()] = test_lines
        imports_by_file[rel.as_posix()] = imports
        for r in frows:
            if r.kind == "family-fn":
                family_fn_files.setdefault(r.family, set()).add(
                    (rel, r.item[3:] if r.item.startswith("fn ") else r.item))

    # Family-module files per family (for shared capabilities).
    module_files = {}
    for path in src_files:
        rel = path.relative_to(root)
        fam, is_mod = is_family_module_rel(rel, keys)
        if is_mod:
            module_files.setdefault(fam, set()).add(rel)

    # Shared-capability files: local modules imported by family-module
    # files.  A family PR that changes shared code (jinja's generation
    # tags, parse's JSON writers) touches these, so they belong in the
    # production file list even though the file itself dispatches on
    # nothing.  This is a general import rule, not a file-name list.
    crate_map = _crate_map(root)
    shared_files = set()
    for fam, files in module_files.items():
        for rel in files:
            path = root / rel
            toks = tokenize(path.read_text(encoding="utf-8", errors="replace"))
            regions, _ = find_test_regions(toks, path)
            i = 0
            while i < len(toks):
                if toks[i].kind == "ident" and toks[i].text == "use" and not in_regions(regions, i):
                    entries, j = parse_use_tree(toks, i + 1)
                    for _name, p in entries:
                        resolved = _resolve_use_path(root, crate_map, path, p)
                        if resolved is not None and resolved.as_posix() not in (
                                f.as_posix() for f in files):
                            if is_family_module_rel(resolved, keys)[1] is None:
                                shared_files.add(resolved.as_posix())
                    i = max(j, i + 1)
                else:
                    i += 1

    dispatch_files = sorted({r.file for r in rows})
    _all_files = sorted(set(dispatch_files) | shared_files)
    _kinds_by_file = {}
    for _r in rows:
        _kinds_by_file.setdefault(_r.file, set()).add(_r.kind)
    production_files = []
    for _f in _all_files:
        if is_family_module_rel(Path(_f), keys)[1] is not None:
            _role = "family-module"
        elif _kinds_by_file.get(_f, set()) & DISPATCH_KINDS:
            _role = "dispatch"
        elif _kinds_by_file.get(_f, set()) & REFERENCE_KINDS:
            _role = "reference"
        else:
            _role = "shared"
        production_files.append({"file": _f, "role": _role})

    # Shared capabilities per family.
    shared = {}
    for key in keys:
        shared[key] = _shared_for_family(
            root, crate_map, sorted(module_files.get(key, set())),
            sorted(family_fn_files.get(key, set())), keys)

    # Tests, test data and tools per family.
    tests = {}
    for key in keys:
        tests[key] = {"test_files": [], "data_dirs": [], "tools": [],
                      "test_region_matches": 0}
    crates_dir = root / "crates"
    if crates_dir.is_dir():
        for crate_dir in sorted(crates_dir.iterdir()):
            if not crate_dir.is_dir():
                continue
            tests_root = crate_dir / "tests"
            if tests_root.is_dir():
                for f in sorted(tests_root.rglob("*.rs")):
                    key = _longest_family_match(f.name.lower(), keys)
                    if key:
                        tests[key]["test_files"].append(f.relative_to(root).as_posix())
                data_root = tests_root / "data"
                if data_root.is_dir():
                    for d in sorted(p for p in data_root.iterdir() if p.is_dir()):
                        key = _longest_family_match(d.name.lower(), keys)
                        if key:
                            tests[key]["data_dirs"].append(d.relative_to(root).as_posix())
    tools_dir = root / "tools"
    if tools_dir.is_dir():
        for f in sorted(tools_dir.iterdir()):
            if f.is_file():
                key = _longest_family_match(f.name.lower(), keys)
                if key:
                    tests[key]["tools"].append(f.relative_to(root).as_posix())

    # In-src test-region match counts (variant occurrences in test
    # regions and in external test files).
    counts = {key: 0 for key in keys}
    for path in src_files:
        rel = path.relative_to(root)
        toks = tokenize(path.read_text(encoding="utf-8", errors="replace"))
        regions, _ = find_test_regions(toks, path)
        items = find_items(toks)
        for idx in range(len(toks) - 2):
            if in_regions(regions, idx):
                fam = _variant_family(toks, idx, variant_map, items, keys)
                if fam in counts:
                    counts[fam] += 1
    for rel in sorted(external_test_files):
        path = root / rel
        if not path.is_file():
            continue
        toks = tokenize(path.read_text(encoding="utf-8", errors="replace"))
        items = find_items(toks)
        for idx in range(len(toks) - 2):
            fam = _variant_family(toks, idx, variant_map, items, keys)
            if fam in counts:
                counts[fam] += 1
    for key in keys:
        tests[key]["test_region_matches"] = counts[key]
        tests[key]["test_files"] = sorted(set(tests[key]["test_files"]))
        tests[key]["data_dirs"] = sorted(set(tests[key]["data_dirs"]))
        tests[key]["tools"] = sorted(set(tests[key]["tools"]))

    rows.sort(key=lambda r: (r.file, r.line, r.kind, r.family, r.item))
    deduped, seen = [], set()
    for r in rows:
        sig = (r.file, r.line, r.kind, r.family, r.item)
        if sig not in seen:
            seen.add(sig)
            deduped.append(r)
    unresolved.sort(key=lambda u: (u["file"], u["line"], u["kind"], u["name"]))

    def _row_dict(r):
        return {"file": r.file, "line": r.line, "kind": r.kind, "family": r.family,
                "item": r.item, "members": r.members,
                **({"arms": r.arms} if r.arms is not None else {})}

    return {
        "families": [{"variant": v, "key": v.lower(),
                      "aliases": list(ALIASES.get(v.lower(), ()))} for v in variants],
        "keys": keys,
        "dispatch": [_row_dict(r) for r in deduped if r.kind not in REFERENCE_KINDS],
        "references": [_row_dict(r) for r in deduped if r.kind in REFERENCE_KINDS],
        "production_files": production_files,
        "unresolved": unresolved,
        "shared": shared,
        "tests": tests,
        "basalt": basalt,
        "external_test_files": sorted(external_test_files),
        "test_lines_by_file": test_lines_by_file,
    }


def _longest_family_match(name_lower, keys):
    best = None
    for key in ordered_keys(keys):
        if key in name_lower or any(a in name_lower for a in ALIASES.get(key, ())):
            if best is None or len(key) > len(best):
                best = key
    return best


# ------------------------------------------------------------- gate


class GateUnknown(Exception):
    """A REV git cannot resolve: exit 2."""


def _git(root, args, capture=True):
    try:
        proc = subprocess.run(["git", *args], cwd=str(root), capture_output=capture, text=True)
    except OSError as exc:
        raise GateUnknown(f"git {' '.join(args)} failed: {exc}")
    return proc


def _is_test_path(rel, inventory):
    if "/tests/" in rel or rel.startswith("tests/") or Path(rel).name == "tests.rs":
        return True
    return rel in set(inventory.get("external_test_files", ()))


def _inventory_for_rev(root, sha, rev):
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.Popen(["git", "archive", sha, "crates"],
                                   cwd=str(root), stdout=subprocess.PIPE)
        try:
            tar = subprocess.run(["tar", "-x", "-C", tmp], stdin=archive.stdout)
        finally:
            if archive.stdout is not None:
                archive.stdout.close()
        archive.wait()
        if archive.returncode != 0 or tar.returncode != 0:
            raise GateUnknown(f"gate {rev}: cannot extract revision tree")
        return build_inventory(Path(tmp))


def _test_only_change(root, sha, rel, inventory, parent_inventory):
    """True when every added line lies in a test region of the REV tree
    and every removed line lies in a test region of the parent tree.

    Hunk headers give both old and new line numbers.  Only the
    `---`/`+++` file-header lines before the first hunk are skipped:
    after a hunk, `+++x` / `---x` are content lines (`++x` / `--x`).
    """
    proc = _git(root, ["diff", "-U0", f"{sha}^1", sha, "--", rel])
    if proc.returncode != 0:
        return False
    added, removed = [], []
    old_cur = new_cur = None
    seen_hunk = False
    for line in proc.stdout.splitlines():
        if line.startswith("@@ "):
            m = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,(\d+))? @@", line)
            if not m:
                return False
            old_cur, new_cur = int(m.group(1)), int(m.group(2))
            seen_hunk = True
        elif not seen_hunk:
            continue
        elif line.startswith("+"):
            added.append(new_cur); new_cur += 1
        elif line.startswith("-"):
            removed.append(old_cur); old_cur += 1
        elif line.startswith(" "):
            old_cur += 1; new_cur += 1
        elif line.startswith("\\"):
            pass
    if not added and not removed:
        return False
    test_lines = inventory.get("test_lines_by_file", {}).get(rel, set())
    if not all(n in test_lines for n in added):
        return False
    if removed:
        parent_lines = (parent_inventory or {}).get(
            "test_lines_by_file", {}).get(rel, set())
        if not all(n in parent_lines for n in removed):
            return False
    return bool(added or removed)


def run_gate(root, rev):
    """Return (results, ok).  results: list of {file, status}."""
    proc = _git(root, ["rev-parse", "--verify", f"{rev}^{{commit}}"])
    if proc.returncode != 0:
        raise GateUnknown(f"gate {rev}: unknown revision")
    sha = proc.stdout.strip()
    proc = _git(root, ["diff", "--name-only", f"{sha}^1", sha, "--", "crates/*/src/**"])
    if proc.returncode != 0:
        raise GateUnknown(f"gate {rev}: cannot diff against first parent")
    touched = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if not touched:
        return [], False, "no production file touched; wrong revision?"
    inventory = _inventory_for_rev(root, sha, rev)
    _prod = inventory["production_files"]
    production = {}
    for _entry in _prod:
        if isinstance(_entry, dict):
            production[_entry["file"]] = _entry.get("role")
        else:
            production[_entry] = None
    parent_inventory = None
    results = []
    ok = True
    for rel in touched:
        if _is_test_path(rel, inventory):
            results.append({"file": rel, "status": "test"})
        elif rel in production:
            results.append({"file": rel, "status": "OK",
                            "role": production[rel]})
        else:
            if parent_inventory is None:
                parent_inventory = _inventory_for_rev(root, f"{sha}^1", rev)
            if _test_only_change(root, sha, rel, inventory, parent_inventory):
                results.append({"file": rel, "status": "test"})
            else:
                results.append({"file": rel, "status": "MISSING"})
                ok = False
    return results, ok, None


# ------------------------------------------------------------- output


def render_markdown(inv, gates):
    out = ["# Family inventory", "", "## Families", ""]
    for fam in inv["families"]:
        suffix = ""
        if fam["aliases"]:
            suffix = ", alias: " + ", ".join(f"`{a}`" for a in fam["aliases"])
        out.append(f"- {fam['variant']} (`{fam['key']}`{suffix})")
    def _kind_counts(rows):
        counts = {}
        for _r in rows:
            counts[_r["kind"]] = counts.get(_r["kind"], 0) + 1
        return counts

    def _table(rows):
        out.append("| file | line | kind | family | item | arms | members |")
        out.append("| --- | --- | --- | --- | --- | --- | --- |")
        for d in rows:
            out.append(f"| {d['file']} | {d['line']} | {d['kind']} | {d['family']} | "
                       f"{d['item']} | {d.get('arms', '')} | {', '.join(d['members'])} |")

    out += ["", "## Production dispatch points", ""]
    for _kind in sorted(_kind_counts(inv["dispatch"])):
        out.append(f"- {_kind}: {_kind_counts(inv['dispatch'])[_kind]}")
    out.append("")
    _table(inv["dispatch"])
    out += ["", "## References", ""]
    for _kind in sorted(_kind_counts(inv.get("references", []))):
        out.append(f"- {_kind}: {_kind_counts(inv.get('references', []))[_kind]}")
    out.append("")
    _table(inv.get("references", []))
    out += ["", "## Production files", ""]
    for entry in inv["production_files"]:
        if isinstance(entry, dict):
            out.append(f"- {entry['file']} ({entry.get('role', '')})")
        else:
            out.append(f"- {entry}")
    out += ["", "## Unresolved", ""]
    if inv["unresolved"]:
        for u in inv["unresolved"]:
            out.append(f"- {u['file']}:{u['line']} {u['kind']} {u['name']}")
    else:
        out.append("None.")
    out += ["", "## Shared capabilities", ""]
    for key in inv["keys"]:
        out.append(f"### {key}")
        out.append("")
        if inv["shared"].get(key):
            for item in inv["shared"][key]:
                out.append(f"- {item}")
        else:
            out.append("None.")
        out.append("")
    out += ["## Tests and tools", ""]
    for key in inv["keys"]:
        t = inv["tests"].get(key, {})
        out.append(f"### {key}")
        out.append("")
        out.append("- test files: " + (", ".join(t.get("test_files", [])) or "none"))
        out.append("- test data: " + (", ".join(t.get("data_dirs", [])) or "none"))
        out.append("- tools: " + (", ".join(t.get("tools", [])) or "none"))
        out.append(f"- test-region matches: {t.get('test_region_matches', 0)}")
        out.append("")
    _describe = (inv["basalt"] or {}).get("describe") if inv.get("basalt") else None
    out += [f"## Basalt diff ({_describe})" if _describe else "## Basalt diff", ""]
    if inv["basalt"] is None:
        out.append("skipped: no --basalt and BASALT_REF unset")
    else:
        if _describe and _describe != "v0.10.0":
            out.append(f"warning: basalt describe is {_describe}, expected v0.10.0")
        out.append("| arch | python class | status |")
        out.append("| --- | --- | --- |")
        for row in inv["basalt"]["rows"]:
            out.append(f"| {row['arch']} | {row['python_class'] or ''} | {row['status']} |")
        out.append("")
        out.append("Rust architectures Python does not have: "
                   + (", ".join(inv["basalt"]["rust_only"]) or "none"))
    if gates is not None:
        out += ["", "## Gate", ""]
        for gate in gates:
            out.append(f"### {gate['rev']}")
            out.append("")
            if gate.get("note"):
                out.append(f"gate {gate['rev']}: {gate['note']}")
            for res in gate["results"]:
                if res["status"] == "OK" and res.get("role"):
                    out.append(f"- {res['file']}: OK ({res['role']})")
                else:
                    out.append(f"- {res['file']}: {res['status']}")
            _counts = {role: 0 for role in ROLE_ORDER}
            for res in gate["results"]:
                if res["status"] == "OK" and res.get("role") in _counts:
                    _counts[res["role"]] += 1
            out.append("")
            out.append("Role counts:")
            for role in ROLE_ORDER:
                out.append(f"- {role}: {_counts[role]}")
            out.append("")
    return "\n".join(out).rstrip() + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--root", default=None, help="repo tree to scan")
    parser.add_argument("--basalt", default=None, help="Basalt reference tree")
    parser.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    parser.add_argument("--gate", action="append", default=[], metavar="REV",
                        help="gate revision (repeatable)")
    args = parser.parse_args(argv)

    root = Path(args.root) if args.root else Path(__file__).resolve().parents[1]
    if not root.is_dir():
        print(f"error: --root is not a directory: {args.root}", file=sys.stderr)
        return 2
    basalt_dir = args.basalt or os.environ.get("BASALT_REF") or None
    if basalt_dir is not None and not (Path(basalt_dir) / "serve/models/__init__.py").is_file():
        print(f"error: --basalt does not contain serve/models/__init__.py: {basalt_dir}",
              file=sys.stderr)
        return 2
    try:
        inv = build_inventory(root, basalt_dir)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    gates = None
    exit_code = 0
    if args.gate:
        gates = []
        for rev in args.gate:
            try:
                results, ok, note = run_gate(root, rev)
            except GateUnknown as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
            except InputError as exc:
                print(f"error: gate {rev}: {exc}", file=sys.stderr)
                return 2
            _rc = {role: 0 for role in ROLE_ORDER}
            for _res in results:
                if _res["status"] == "OK" and _res.get("role") in _rc:
                    _rc[_res["role"]] += 1
            gates.append({"rev": rev, "results": results, "ok": ok, "note": note,
                          "role_counts": _rc})
            if not ok:
                exit_code = 1

    if args.json:
        payload = {
            "families": inv["families"],
            "dispatch": inv["dispatch"],
            "references": inv.get("references", []),
            "production_files": inv["production_files"],
            "unresolved": inv["unresolved"],
            "shared": inv["shared"],
            "tests": inv["tests"],
            "basalt": inv["basalt"],
            "gate": gates if gates is not None else [],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(render_markdown(inv, gates), end="")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
