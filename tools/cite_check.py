#!/usr/bin/env python3
"""Gate new and touched Rust citations of the Basalt Python reference.

New and touched Rust code cites Basalt Python by symbol, as
``serve/x.py::name`` or ``serve/x.py::Class.method`` (the same spec as
``tools/basalt-ref.toml``'s ``python`` keys and ``tools/engine_delta``),
not by line numbers: line numbers rot on every upstream release, so a
moved file must not break the trail. The existing line citations stay
until their line is touched.

usage:
  tools/cite_check.py [--base REF | --range A..B]
  tools/cite_check.py [--serve-list PATH] --write-serve-list
  tools/cite_check.py [--serve-list PATH] --check-serve-list

The diff is the one between the merge base with REF and the working
tree, for ``crates/**/*.rs`` only: committed, staged and unstaged
tracked changes plus untracked ``.rs`` files. REF defaults to
``$CITE_BASE`` when set, else the first of ``origin/integration/2026-12-21``,
``origin/main`` and ``main`` that resolves (the step_pytools base logic
in tools/check.sh). With ``--range A..B`` the diff is exactly
``git diff A B`` over ``crates/**/*.rs`` instead (for a merge commit M
use ``M^1..M``), and no base resolution or untracked files apply.
An ADDED line whose whitespace-normalised text (stripped, runs of
whitespace collapsed to one space) equals a REMOVED line anywhere in
the same diff is a pure move, not a touched line: pairing is
one-to-one, each added line consuming one matching removed occurrence,
and moved lines are not checked. After move matching, an ADDED line
whose whitespace-normalised text already exists anywhere in the base
tree's ``crates/**/*.rs`` (the merge base, or ``A`` for ``--range
A..B``) is a copy of existing text, not a new citation, and is not
checked either; only citation-bearing lines that survived move
matching are looked up in the base tree. The summary reports moved
and copied counts separately. Every other ADDED line (``+`` in the
unified diff, not context and not a removal) that mentions a ``serve/<path>.py`` and
carries a line-number citation for that file -- a number right after
the file token, optionally after a backtick, a colon, a space,
``line(s)`` or ``L`` (``serve/x.py:123``, ``serve/x.py:123-140``,
`` `serve/x.py` 123-140 ``, ``serve/x.py 123``, ``serve/x.py`, lines
12-30``, ``serve/x.py L123``) -- with no ``serve/x.py::Name`` form for
that same file on that line, is reported as
``<file>:<line>: cite serve/x.py::Symbol, not line numbers: <the line>``.
A bare ``<name>.py`` token -- one not preceded by ``/`` or a word
character, so ``serve/x.py`` keeps its own path and ``tools/foo.py`` or
``my_x.py`` are not bare -- whose file name matches a ``.py`` file under
the Basalt reference's ``serve/`` tree (the committed
``tools/basalt-serve-files.txt``, one ``serve/...`` path per line) is
flagged by the same line-number rules, unless the same line has
``<name>.py::Name`` or a ``serve/<path-ending-in-name>.py::Name`` form.
Its message uses the path from the list, all paths joined by `` or ``
when the name is ambiguous:
``<file>:<line>: cite serve/<path>.py::Symbol, not line numbers: <the line>``.
``--serve-list PATH`` or ``$CITE_SERVE_LIST`` overrides the list file
for tests. ``--write-serve-list`` (with ``$BASALT_REF`` set) rewrites
the list from ``$BASALT_REF/serve/**/*.py``, excluding ``__pycache__``
and ``serve/tests/``; ``--check-serve-list`` compares the file against
that regenerated content and exits 1 on a difference.
A line that only names a file, or uses ``::Symbol`` for that file,
passes. A changed line that keeps an old citation verbatim is still an
added line, so it is flagged: that is the "touched code" half of the
rule.

Exit 0 with a one-line summary when clean, 1 on a citation hit (or a
stale serve list under ``--check-serve-list``), 2 when no base resolves
(set ``--base`` or ``$CITE_BASE``), when ``$BASALT_REF`` is unset or
invalid under ``--write-serve-list``/``--check-serve-list``, or a git
command fails. stdlib only.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

DEFAULT_CANDIDATES = (
    "origin/integration/2026-12-21",
    "origin/main",
    "main",
)

# A serve/<path>.py token. The path may nest (serve/api/openai.py) and
# may be __init__.py.
SERVE_RE = re.compile(r"serve/[A-Za-z0-9_][A-Za-z0-9_./-]*\.py")

# The accepted form for one file: serve/<path>.py::Name or
# serve/<path>.py::Class.method (further dotted segments allowed).
SYMBOL_RE = re.compile(
    r"(serve/[A-Za-z0-9_][A-Za-z0-9_./-]*\.py)::"
    r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
)

# A line-number citation right after the file token: an optional closing
# backtick, optional spaces, an optional colon, optional spaces, an
# optional comma, optional spaces, then an optional `line(s)` word or
# `L`, then digits. Anything else after the token (a word, a paren, a
# quote) is not a line-number citation, so a number later on the line
# does not count.
LINE_SUFFIX_RE = re.compile(
    r"(?:`)?[ \t]*(?::)?[ \t]*,?[ \t]*"
    r"(?:(?i:lines?)[ \t]+|[Ll])?(\d+)"
)

# A bare <name>.py token: not preceded by `/`, a word character or `.`,
# so `serve/x.py` and `tools/x.py` keep their own path (or none) and
# `my_x.py` is matched as the whole name `my_x`, never as bare `x.py`.
BARE_RE = re.compile(r"(?<![\w/.\\-])([A-Za-z_][A-Za-z0-9_]*)\.py(?![\w])")

# The bare ::Name form: <name>.py::Name (dotted segments allowed).
BARE_SYMBOL_RE = re.compile(
    r"(?<![\w/.])([A-Za-z_][A-Za-z0-9_]*)\.py::"
    r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
)

DEFAULT_SERVE_LIST = Path(__file__).resolve().parent / "basalt-serve-files.txt"

# The committed list is for Basalt v0.10.0 @ a4cfc94f7; keep the header
# in the generated file so a stale pin is visible in the diff.
SERVE_LIST_HEADER = (
    "# Basalt serve/ Python files for tools/cite_check.py -- Basalt v0.10.0 @ a4cfc94f7",
    "# Regenerate: BASALT_REF=<the v0.10.0 checkout> python3 tools/cite_check.py --write-serve-list",
    "# Do not edit by hand; --check-serve-list compares against $BASALT_REF/serve/**/*.py.",
)


def resolve_serve_list_path(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    if os.environ.get("CITE_SERVE_LIST"):
        return Path(os.environ["CITE_SERVE_LIST"])
    return DEFAULT_SERVE_LIST


def load_serve_list(path: Path) -> dict[str, list[str]]:
    """Map file name (``x.py``) to ``serve/...`` paths in `path`, in list order.

    Comment (``#``) and blank lines are ignored. Duplicate entries are
    kept only once. A missing or unreadable file yields an empty
    mapping: ``serve/`` citations are still checked, bare names simply
    match nothing (e.g. a harness that copied only this script).
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    mapping: dict[str, list[str]] = {}
    for raw in text.splitlines():
        entry = raw.strip()
        if not entry or entry.startswith("#"):
            continue
        paths = mapping.setdefault(Path(entry).name, [])
        if entry not in paths:
            paths.append(entry)
    return mapping


def collect_serve_files(basalt_ref: Path) -> list[str] | None:
    """Sorted ``serve/**/*.py`` paths under `basalt_ref`, or None.

    Excludes every ``__pycache__`` directory and ``serve/tests/``.
    """
    serve = basalt_ref / "serve"
    if not serve.is_dir():
        return None
    paths: list[str] = []
    for candidate in sorted(serve.rglob("*.py")):
        if "__pycache__" in candidate.parts:
            continue
        rel = candidate.relative_to(basalt_ref).as_posix()
        if rel.startswith("serve/tests/"):
            continue
        paths.append(rel)
    return sorted(paths)


def serve_list_content(paths: list[str]) -> str:
    return "\n".join([*SERVE_LIST_HEADER, *sorted(paths)]) + "\n"


def _serve_offenders(line: str) -> list[str]:
    exempt = {m.group(1) for m in SYMBOL_RE.finditer(line)}
    offenders: list[str] = []
    for match in SERVE_RE.finditer(line):
        path = match.group(0)
        if path in exempt or path in offenders:
            continue
        if LINE_SUFFIX_RE.match(line, match.end()):
            offenders.append(path)
    return offenders


def offending_serve_paths(line: str) -> list[str]:
    """Serve files cited by line number on `line`, in order, deduped.

    A file with a ``::Name`` form anywhere on the line is exempt, even
    when the same line also carries a line-number citation for it.
    """
    return _serve_offenders(line)


def offending_citations(
    line: str, serve_by_name: dict[str, list[str]] | None = None
) -> list[str]:
    """``cite`` targets for line-number citations on `line`, in order.

    Each target is ``serve/<path>.py::Symbol``; an ambiguous bare name
    joins every list path the same way, separated by `` or ``. A
    ``serve/`` file with a ``::Name`` form anywhere on the line is
    exempt. A bare ``<name>.py`` is flagged by the same line-number
    rules when it is in `serve_by_name`, unless the line has a
    ``<name>.py::Name`` or a ``serve/<path-ending-in-name>.py::Name``
    form for that name.
    """
    targets = [f"{path}::Symbol" for path in _serve_offenders(line)]
    if not serve_by_name:
        return targets
    exempt_names = {f"{m.group(1)}.py" for m in BARE_SYMBOL_RE.finditer(line)}
    for match in SYMBOL_RE.finditer(line):
        exempt_names.add(Path(match.group(1)).name)
    reported: set[str] = set()
    for match in BARE_RE.finditer(line):
        name = f"{match.group(1)}.py"
        if name in reported or name not in serve_by_name or name in exempt_names:
            continue
        if LINE_SUFFIX_RE.match(line, match.end()):
            reported.add(name)
            targets.append(
                " or ".join(f"{path}::Symbol" for path in serve_by_name[name])
            )
    return targets


def run_git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True
    )


def repo_root() -> Path | None:
    proc = run_git(Path.cwd(), "rev-parse", "--show-toplevel")
    if proc.returncode != 0:
        return None
    return Path(proc.stdout.strip())


def resolve_base(root: Path, explicit: str | None) -> str | None:
    """The merge base with the chosen ref, or None when no ref resolves.

    --base wins verbatim, then $CITE_BASE, then the first default
    candidate that `git rev-parse --verify --quiet` resolves. The
    merge base must also succeed, else there is no usable base.
    """
    if explicit:
        candidates = (explicit,)
    elif os.environ.get("CITE_BASE"):
        candidates = (os.environ["CITE_BASE"],)
    else:
        candidates = DEFAULT_CANDIDATES
    for ref in candidates:
        proc = run_git(root, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
        if proc.returncode != 0:
            continue
        mb = run_git(root, "merge-base", ref, "HEAD")
        if mb.returncode != 0:
            continue
        return mb.stdout.strip()
    return None


def _normalize(line: str) -> str:
    """Strip and collapse runs of whitespace to one space."""
    return " ".join(line.split())


def _is_rs(path: str | None) -> bool:
    return bool(path) and path.startswith("crates/") and path.endswith(".rs")


def parse_diff(diff: str) -> tuple[list[tuple[str, int, str]], Counter[str]]:
    """(added lines, multiset of normalised removed lines) for a diff.

    Added entries are (path, new-file line number, content) for every
    ``+`` line in a hunk. Removed entries are the whitespace-normalised
    contents of every ``-`` line, counted per occurrence, from any
    ``crates/**/*.rs`` file. Context (`` ``) advances the new-file
    counter, removals do not; ``+++``/``---`` headers are never
    content. Files outside ``crates/`` and non-``.rs`` files are
    skipped (removals use the ``a/`` side, additions the ``b/`` side,
    so a deleted file still contributes its removed lines).
    """
    added: list[tuple[str, int, str]] = []
    removed: Counter[str] = Counter()
    added_current: str | None = None
    removed_current: str | None = None
    new_lineno = 0
    for raw in diff.splitlines():
        if raw.startswith("diff --git "):
            m = re.match(r"diff --git a/(\S+) b/(\S+)", raw)
            removed_current = m.group(1) if m else None
            added_current = None
            continue
        if raw.startswith("+++ "):
            target = raw[4:].strip()
            if target == "/dev/null":
                added_current = None
            elif target.startswith("b/"):
                added_current = target[2:]
            else:
                added_current = target
            continue
        if raw.startswith("@@ "):
            m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", raw)
            new_lineno = int(m.group(1)) if m else 0
            continue
        if raw.startswith("+") and not raw.startswith("+++"):
            if _is_rs(added_current):
                added.append((added_current, new_lineno, raw[1:]))  # type: ignore[arg-type]
                new_lineno += 1
        elif raw.startswith(" "):
            if _is_rs(added_current):
                new_lineno += 1
        elif raw.startswith("-") and not raw.startswith("---"):
            if _is_rs(removed_current):
                removed[_normalize(raw[1:])] += 1
        # `\ No newline at end of file` and other markers: no increment.
    return added, removed


def added_lines_from_diff(diff: str) -> list[tuple[str, int, str]]:
    return parse_diff(diff)[0]


def filter_moved(
    added: list[tuple[str, int, str]], removed: Counter[str]
) -> tuple[list[tuple[str, int, str]], int]:
    """Drop added lines that are pure moves; return (kept, moved count).

    One-to-one and deterministic, in added-line order: each added line
    consumes one matching removed occurrence if one remains.
    """
    remaining = Counter(removed)
    kept: list[tuple[str, int, str]] = []
    moved = 0
    for item in added:
        key = _normalize(item[2])
        if remaining.get(key, 0) > 0:
            remaining[key] -= 1
            moved += 1
        else:
            kept.append(item)
    return kept, moved


def _base_copied_texts(root: Path, base_ref: str, wanted: set[str]) -> set[str] | None:
    """Wanted normalised texts present in `base_ref`'s crates/**/*.rs.

    Reads base blobs via a single `git cat-file --batch`, stopping as
    soon as every wanted text is found. Returns None on git failure.
    """
    if not wanted:
        return set()
    proc = run_git(root, "ls-tree", "-r", "-z", base_ref, "--", "crates")
    if proc.returncode != 0:
        return None
    oids: list[str] = []
    for chunk in proc.stdout.split("\0"):
        meta, sep, path = chunk.partition("\t")
        if not sep:
            continue
        parts = meta.split()
        if len(parts) == 3 and parts[1] == "blob" and path.startswith("crates/") and path.endswith(".rs"):
            oids.append(parts[2])
    if not oids:
        return set()
    try:
        batch = subprocess.Popen(
            ["git", "-C", str(root), "cat-file", "--batch"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
    except OSError:
        return None
    found: set[str] = set()
    try:
        assert batch.stdin is not None and batch.stdout is not None
        for oid in oids:
            if len(found) == len(wanted):
                break
            batch.stdin.write(f"{oid}\n".encode())
            batch.stdin.flush()
            header = batch.stdout.readline()
            if not header:
                return None
            parts = header.decode("utf-8", errors="replace").split()
            if len(parts) != 3 or parts[0] != oid or parts[1] != "blob":
                return None
            try:
                size = int(parts[2])
            except ValueError:
                return None
            data = batch.stdout.read(size)
            if len(data) != size:
                return None
            batch.stdout.read(1)  # trailing newline after blob contents
            for raw_line in data.decode("utf-8", errors="replace").splitlines():
                norm = _normalize(raw_line)
                if norm in wanted and norm not in found:
                    found.add(norm)
                    if len(found) == len(wanted):
                        break
    except (OSError, ValueError):
        return None
    finally:
        if batch.poll() is None:
            batch.terminate()
    return found


def filter_copied(
    added: list[tuple[str, int, str]],
    root: Path,
    base_ref: str,
    serve_by_name: dict[str, list[str]] | None = None,
) -> tuple[list[tuple[str, int, str]], int] | None:
    """Drop added lines copied from the base tree; return (kept, copied).

    Only citation-bearing lines are looked up. A match is unlimited:
    every added occurrence of a base text is a copy, unlike the
    one-to-one move pairing. Returns None when a git command fails.
    """
    wanted = {
        _normalize(item[2]) for item in added if offending_citations(item[2], serve_by_name)
    }
    if not wanted:
        return added, 0
    found = _base_copied_texts(root, base_ref, wanted)
    if found is None:
        return None
    kept = [item for item in added if _normalize(item[2]) not in found]
    return kept, len(added) - len(kept)


def untracked_rs_lines(root: Path) -> list[tuple[str, int, str]]:
    """Every line of every untracked, non-ignored .rs file under crates/.

    Untracked files are not in `git diff`; each of their lines counts
    as added.
    """
    proc = run_git(root, "ls-files", "--others", "--exclude-standard", "-z")
    if proc.returncode != 0:
        return []
    results: list[tuple[str, int, str]] = []
    for chunk in proc.stdout.split("\0"):
        if not chunk or not chunk.startswith("crates/") or not chunk.endswith(".rs"):
            continue
        try:
            text = (root / chunk).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            results.append((chunk, lineno, line))
    return results


def _serve_list_mode(args: argparse.Namespace) -> int | None:
    """Handle --write-serve-list / --check-serve-list; None when unused."""
    if not (args.write_serve_list or args.check_serve_list):
        return None
    if args.base is not None or args.range is not None:
        print(
            "error: --write-serve-list/--check-serve-list cannot combine with --base/--range",
            file=sys.stderr,
        )
        return 2
    basalt = os.environ.get("BASALT_REF")
    if not basalt:
        print("error: $BASALT_REF is not set (needed for --write-serve-list/--check-serve-list)",
              file=sys.stderr)
        return 2
    root = Path(basalt)
    if not root.is_dir():
        print(f"error: $BASALT_REF is not a directory: {basalt}", file=sys.stderr)
        return 2
    paths = collect_serve_files(root)
    if paths is None:
        print(f"error: no serve/ directory under $BASALT_REF: {basalt}", file=sys.stderr)
        return 2
    target = resolve_serve_list_path(args.serve_list)
    content = serve_list_content(paths)
    if args.write_serve_list:
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write serve list {target}: {exc}", file=sys.stderr)
            return 2
        print(f"cite check: wrote {len(paths)} serve file(s) to {target}")
        return 0
    try:
        current = target.read_text(encoding="utf-8", errors="replace")
    except OSError:
        print(f"error: serve list missing: {target} (stale; run --write-serve-list)", file=sys.stderr)
        return 1
    if current != content:
        print(f"error: serve list is stale: {target} differs from $BASALT_REF/serve/**/*.py "
              "(run --write-serve-list)", file=sys.stderr)
        return 1
    print(f"cite check: serve list OK - {len(paths)} serve file(s) in {target}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cite_check.py",
        description="Flag line-number citations of serve/*.py (and bare Basalt filenames) "
                    "in added Rust lines.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--base", metavar="REF", default=None,
        help="ref to diff against via its merge base with HEAD "
             "(default: $CITE_BASE, else origin/integration/2026-12-21, "
             "origin/main, main)",
    )
    group.add_argument(
        "--range", metavar="A..B", default=None,
        help="check exactly `git diff A B` over crates/**/*.rs instead "
             "of merge-base..working tree (for a merge commit M use "
             "M^1..M)",
    )
    parser.add_argument(
        "--serve-list", metavar="PATH", default=None,
        help="serve file list for bare-name matching (default: "
             "$CITE_SERVE_LIST, else tools/basalt-serve-files.txt)",
    )
    list_group = parser.add_mutually_exclusive_group()
    list_group.add_argument(
        "--write-serve-list", action="store_true",
        help="rewrite the serve list from $BASALT_REF/serve/**/*.py and exit",
    )
    list_group.add_argument(
        "--check-serve-list", action="store_true",
        help="compare the serve list against $BASALT_REF/serve/**/*.py "
             "(exit 1 on a difference) and exit",
    )
    args = parser.parse_args(argv)

    serve_list_rc = _serve_list_mode(args)
    if serve_list_rc is not None:
        return serve_list_rc
    serve_by_name = load_serve_list(resolve_serve_list_path(args.serve_list))

    root = repo_root()
    if root is None:
        print(
            "error: not inside a git repository (git rev-parse --show-toplevel failed)",
            file=sys.stderr,
        )
        return 2

    if args.range is not None:
        parts = args.range.split("..")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            print(
                f"error: --range must be A..B, got: {args.range}",
                file=sys.stderr,
            )
            return 2
        start, end = parts
        for ref in (start, end):
            if run_git(root, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").returncode != 0:
                print(f"error: --range endpoint does not resolve: {ref}", file=sys.stderr)
                return 2
        diff = run_git(root, "-c", "core.quotePath=false", "diff", "--no-renames",
                       "--unified=3", start, end, "--", ":(glob)crates/**/*.rs")
        if diff.returncode != 0:
            print(f"error: git diff {start} {end} failed: {diff.stderr.strip()}", file=sys.stderr)
            return 2
        added, removed = parse_diff(diff.stdout)
        base_ref = start
        vs = args.range
    else:
        base = resolve_base(root, args.base)
        if base is None:
            shown = args.base or os.environ.get("CITE_BASE") or ", ".join(DEFAULT_CANDIDATES)
            print(
                f"error: no base ref resolves (tried: {shown}); "
                "set CITE_BASE to a ref, or pass --base REF",
                file=sys.stderr,
            )
            return 2
        diff = run_git(root, "-c", "core.quotePath=false", "diff", "--no-renames",
                       "--unified=3", base)
        if diff.returncode != 0:
            print(f"error: git diff {base} failed: {diff.stderr.strip()}", file=sys.stderr)
            return 2
        added, removed = parse_diff(diff.stdout)
        added = added + untracked_rs_lines(root)
        base_ref = base
        vs = base

    added, moved = filter_moved(added, removed)
    copied_result = filter_copied(added, root, base_ref, serve_by_name)
    if copied_result is None:
        print(f"error: git lookup of base tree {base_ref} failed", file=sys.stderr)
        return 2
    added, copied = copied_result
    hits = 0
    for path, lineno, line in added:
        for target in offending_citations(line, serve_by_name):
            print(f"{path}:{lineno}: cite {target}, not line numbers: {line.strip()}")
            hits += 1
    if hits:
        return 1
    print(
        f"cite check: OK - no line-number citations in {len(added) + moved + copied} added line(s) "
        f"({moved} moved line(s), {copied} copied line(s)) in crates/**/*.rs vs {vs}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
