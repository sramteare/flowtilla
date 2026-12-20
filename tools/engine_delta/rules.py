#!/usr/bin/env python3
"""The classification rules of the engine-delta tool (EU1).

Two questions are asked of every path in a Basalt `serve/` diff, and one of
every changed line:

  - which class does this path belong to? `RULES` below is an ordered list of
    (glob, class) tuples; the FIRST tuple whose glob matches the
    repo-relative path wins (`fnmatch`, so `*` also crosses `/`). The classes
    are the four the report has a section for: `ignored` (the count only, never
    a file list), `wire` (the engine protocol: move-aware, see
    engine_delta.py), `shared` (port soon) and `dialect` (a served model's
    file, or not).
  - which dialect does a `serve/models/` path name? `dialect_name` takes the
    file stem for `serve/models/qwen4.py` and the first directory below
    `serve/models/` for `serve/models/foo/bar.py`.
  - which wire words does a changed line carry? `file_wire_words` runs Python's
    own `tokenize` over a file's whole source and collects the STRING and
    FSTRING_MIDDLE tokens, so a comment never counts, a nested same-quote
    f-string does, and an f-string format spec is not a `:word`. A docstring (the
    first statement of a module, class or def, found with `ast`) is prose: the
    words inside it do not count, but a triple-quoted string that is data (an
    argument, an assignment) is not a docstring and its words do. `wire_words`
    is the same scan of one line, for the unit tests. A file that is not valid
    Python falls back to `fallback_wire_words`, the old hand scanner, and is
    reported as scanned without the tokenizer.

Nothing here touches git or the file system: every function is pure, so the
tests can exercise them without a tree.
"""

from __future__ import annotations

import ast
import io
import os
import re
import tokenize
from fnmatch import fnmatch

IGNORED = "ignored"
WIRE = "wire"
SHARED = "shared"
DIALECT = "dialect"

#: The ordered classification table; the first matching glob wins.
RULES = (
    ("serve/tests/*", IGNORED),
    ("serve/web/*", IGNORED),
    ("serve/engine/*", WIRE),
    ("serve/models/__init__.py", SHARED),
    ("serve/models/*", DIALECT),
    ("serve/*", SHARED),
)

MODEL_PREFIX = "serve/models/"

_UPPER_RE = re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b")
_COLON_WORD_RE = re.compile(r":([a-z_]+)")

_QUOTES = "\"'"
#: String-literal prefixes (f, r, b, u and their combinations) that may sit
#: in front of a quote.
_PREFIXES = frozenset(
    ("f", "r", "b", "u", "fr", "rf", "br", "rb", "fu", "uf", "fb", "bf")
)
#: FSTRING_MIDDLE exists from Python 3.12 on; -1 never matches a real type.
_FSTRING_MIDDLE = getattr(tokenize, "FSTRING_MIDDLE", -1)
#: The token types that carry literal text (not an f-string's braces/quotes).
_LITERAL_TOKENS = (tokenize.STRING, _FSTRING_MIDDLE)


def match(path):
    """The (glob, class) of the first rule matching `path`, or None.

    The glob is returned as well as the class so the report can count the
    ignored files per rule instead of per class.
    """
    for glob, klass in RULES:
        if fnmatch(path, glob):
            return glob, klass
    return None


def classify(path):
    """The class of a repo-relative serve/ path, or None when no rule matches.

    `path` is matched against RULES in order, so `serve/tests/test_x.py` is
    ignored and `serve/engine/process.py` is wire even though `serve/*` would
    have called it shared.
    """
    found = match(path)
    return found[1] if found else None


def dialect_name(path):
    """The dialect a serve/models/ path names, or None when it is not one.

    `serve/models/qwen4.py` names `qwen4`; `serve/models/foo/bar.py` names
    `foo` (the package below serve/models/), and the same for a non-.py file
    such as `serve/models/qwen4.jinja`.
    """
    if not path.startswith(MODEL_PREFIX):
        return None
    rest = path[len(MODEL_PREFIX) :]
    parts = rest.split("/")
    if len(parts) == 1:
        return os.path.splitext(parts[0])[0]
    return parts[0]


def _words_in_text(text):
    """The wire words inside one literal's text: upper-case tokens and `:word`.

    The upper-case rule is `\\b[A-Z][A-Z0-9_]{2,}\\b`. The `:word` rule needs the
    ':' at the start of the text, or after a space or a quote, then `[a-z_]+`;
    a ':' inside a word (or an f-string format spec, which tokenize keeps out of
    the literal text) is not a wire word.
    """
    words = set()
    words.update(found.group(0) for found in _UPPER_RE.finditer(text))
    for found in _COLON_WORD_RE.finditer(text):
        pos = found.start()
        if pos == 0 or text[pos - 1].isspace() or text[pos - 1] in _QUOTES:
            words.add(":" + found.group(1))
    return words


def _token_words(tok):
    """{physical line number: set of words} for one STRING/FSTRING_MIDDLE token.

    A token that spans several lines covers start..end; each word is attributed
    to the physical line it sits on, counted by the newlines before it in the
    token's own text (an escaped `\\n` is not a line break).
    """
    text = tok.string
    base = tok.start[0]
    out = {}

    def note(pos, word):
        line = base + text.count("\n", 0, pos)
        out.setdefault(line, set()).add(word)

    for found in _UPPER_RE.finditer(text):
        note(found.start(), found.group(0))
    for found in _COLON_WORD_RE.finditer(text):
        pos = found.start()
        if pos == 0 or text[pos - 1].isspace() or text[pos - 1] in _QUOTES:
            note(pos, ":" + found.group(1))
    return out


def _docstring_lines(text):
    """The set of physical lines covered by a docstring of `text`.

    A docstring is the first statement of a Module, ClassDef, FunctionDef or
    AsyncFunctionDef when it is an Expr of a str Constant (ast.get_docstring's
    own rule). Its line span is the Constant's lineno..end_lineno.
    """
    tree = ast.parse(text)
    lines = set()

    def doc_of(body):
        if not body:
            return None
        first = body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            return first.value
        return None

    def collect(node):
        doc = doc_of(getattr(node, "body", None) or [])
        if doc is not None:
            end = doc.end_lineno if doc.end_lineno else doc.lineno
            lines.update(range(doc.lineno, end + 1))

    collect(tree)
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            collect(node)
    return lines


def file_wire_words(text):
    """(words_by_line, fallback) for one file's whole source.

    `words_by_line` maps a 1-based physical line number to the set of wire words
    on it: every STRING and FSTRING_MIDDLE token of the file is scanned, each
    word attributed to the physical line it sits on, and the lines of a
    docstring carry none. `fallback` is True when tokenize or ast failed (the
    file is not valid Python at this revision) and the hand scanner was used
    instead; the caller then reports the file as scanned without the tokenizer.
    """
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
        doc_lines = _docstring_lines(text)
    except Exception:
        return _fallback_words_by_line(text), True
    words_by_line = {}
    for tok in tokens:
        if tok.type not in _LITERAL_TOKENS:
            continue
        for line, words in _token_words(tok).items():
            if line in doc_lines:
                continue
            words_by_line.setdefault(line, set()).update(words)
    return words_by_line, False


def wire_words(line):
    """The wire words a single line carries, for the unit tests.

    The line is tokenized on its own; on failure (it is not a complete literal
    by itself) the hand scanner takes over. See `file_wire_words` for the
    per-file scan the engine-delta tool actually uses.
    """
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(line).readline))
    except Exception:
        return fallback_wire_words(line)
    words = set()
    for tok in tokens:
        if tok.type not in _LITERAL_TOKENS:
            continue
        for line_words in _token_words(tok).values():
            words.update(line_words)
    return words


def fallback_wire_words(line):
    """The old hand scanner: every quoted run on the line is a literal.

    Used only when tokenize or ast fails on a file (it is not valid Python at
    this revision), so comments and docstrings are not told apart from code.
    """
    words = set()
    for literal in string_literals(line):
        words.update(_words_in_text(literal))
    return words


def _fallback_words_by_line(text):
    """{line number: words} from the hand scanner, one physical line at a time."""
    out = {}
    for number, line in enumerate(text.splitlines(), 1):
        words = fallback_wire_words(line)
        if words:
            out[number] = words
    return out


def string_literals(line):
    """The text of every string literal on one line, in the order it appears.

    The quote characters and the escape character are handled by hand rather
    than by a regex, so an f-string's braces and a `\\"` inside a literal are
    seen as they are. A quote with no closing quote (an apostrophe in a
    comment, say) yields no literal at all: reading the rest of the line as a
    literal would pull the comment's words into the wire-word scan. This is the
    scanner `fallback_wire_words` uses when a file will not tokenize.
    """
    literals = []
    i = 0
    n = len(line)
    while i < n:
        char = line[i]
        if char in _QUOTES:
            text, end = _read_string(line, i)
            if text is not None:
                literals.append(text)
            i = end
            continue
        if char.isalpha() or char == "_":
            j = i
            while j < n and (line[j].isalnum() or line[j] == "_"):
                j += 1
            if (
                line[i:j].lower() in _PREFIXES
                and j < n
                and line[j] in _QUOTES
            ):
                i = j
                continue
            i = j
            continue
        i += 1
    return literals


def _read_string(line, start):
    """Read the literal at line[start]; return (text or None, next index).

    A triple-quoted literal is read up to its closing triple quote. An
    unterminated single-quoted literal returns (None, len(line)), which drops
    the rest of the line from the wire-word scan.
    """
    quote = line[start]
    if line[start + 1 : start + 3] == quote * 2:
        close = line.find(quote * 3, start + 3)
        if close < 0:
            return None, len(line)
        return line[start + 3 : close], close + 3
    i = start + 1
    while i < len(line):
        char = line[i]
        if char == "\\":
            i += 2
            continue
        if char == quote:
            return line[start + 1 : i], i + 1
        i += 1
    return None, len(line)