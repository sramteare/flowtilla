#!/usr/bin/env python3
"""The drift tool (DL1 of docs/cutover/drift.md).

Lists the commits of a reference git checkout (a Python project with a serve/
tree) between two revisions, and checks that a markdown log names each of them,
so that a commit moving the API layer since the pin is never met by surprise in
the shadow.

usage:
  tools/drift/drift.py list  --ref-repo DIR --from REV --to REV [--other]
  tools/drift/drift.py check --ref-repo DIR --from REV --to REV --log FILE

--ref-repo DIR   the reference checkout, read-only: every git call is `git -C
                 DIR` and only ever reads. There is no default.
--from REV       the pin: the commits listed are those after it (REV..REV).
--to REV         the new tip of the reference.
--log FILE       (check) the markdown drift log to read.
--other          (list) print the commits that touch serve/ but no tracked path
                 instead of the tracked ones (below).

A commit is listed when it changes a tracked path (TRACKED below); the files
column shows the changed paths under those paths, sorted, comma separated. The
commits come from `git rev-list`, in git log order (newest first along the
history, not sorted by date), and every field of a commit is read on its own,
so a subject holding a separator character cannot desync the parse. A merge
commit is listed only when its own combined diff (`diff-tree --cc`) changes a
tracked path (a conflict resolution), never for the side commits it brings in,
which are listed on their own. No author name is printed. Every cell escapes a
`|` as `\\|` and shows a control character as `\\xNN`, so neither can break a
row.

With --other the rows are the commits that touch serve/ and no tracked path,
counted only over the serve/ paths outside serve/tests/ and serve/web/: a
commit whose only serve/ changes live in the tests or in the web UI is not
listed, and the files column shows its serve/ paths outside those two.

`check` exits 0 when every commit `list` (without --other) would print is named
in FILE, else 1 with one `missing: <hash> <date> <subject>` line per commit. A
commit is named when FILE holds a token matching \\b[0-9a-f]{7,40}\\b, upper or
lower case, that is a prefix of its full hash compared lowercased; a token of
six hex characters or fewer never counts.

FROM..TO holds nothing when FROM is not an ancestor of TO, or when both ends
name the same commit, and `check` would then pass without listing a commit, so
such a range is refused (exit 2). Every run also prints
`drift: N tracked commits in FROM..TO` to stderr.

Any git failure (a bad DIR, an unknown REV), an unreadable log or a bad
argument prints to stderr and exits 2. Nothing is ever written into DIR: a REV
that starts with `-` is refused before git runs, and the range itself is passed
to git after `--end-of-options`, so no revision can be read as an option.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

TRACKED = ("serve/api", "serve/frontend.py", "serve/models")
SERVE = "serve"
SERVE_UNTRACKED = ("serve/tests", "serve/web")
HASH_TOKEN = re.compile(r"\b[0-9a-f]{7,40}\b", re.IGNORECASE)
TABLE_HEAD = ("| commit | date | subject | files |", "| --- | --- | --- | --- |")
SHORT_HASH = 9


class DriftError(Exception):
    """A git failure or a bad argument: reported on stderr, exit status 2."""


def git(repo, *args):
    """Run a read-only git command in DIR (never a shell) and return stdout."""
    proc = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit status {proc.returncode}"
        raise DriftError(f"git -C {repo} {' '.join(args)}: {detail}")
    return proc.stdout


def covers(path, prefix):
    """True when path is prefix itself or lives under it."""
    return path == prefix or path.startswith(prefix + "/")


def any_covers(path, prefixes):
    """True when path is under one of prefixes."""
    return any(covers(path, prefix) for prefix in prefixes)


def commit_field(repo, rev, *args):
    """One field of one commit (`--format=%ad --date=short`, `--format=%s`),
    read as the whole stdout minus its single trailing newline: no separator can
    hide inside a value."""
    out = git(repo, "show", "-s", *args, "--end-of-options", rev)
    return out[:-1] if out.endswith("\n") else out


def commit_parents(repo, rev):
    """The parents of one commit (`rev-list --parents` prints the commit first;
    more than one parent makes it a merge)."""
    line = git(repo, "rev-list", "--parents", "-n", "1", "--end-of-options", rev)
    return line.split()[1:]


def commit_paths(repo, rev, merge):
    """The paths one commit changes, NUL-separated and unquoted. A merge is read
    with its combined diff (`--cc`), so only the paths its own resolution
    touches come back."""
    if merge:
        options = ("diff-tree", "-z", "-r", "--name-only", "--no-commit-id", "--cc")
    else:
        options = (
            "diff-tree", "-z", "-r", "--name-only", "--no-commit-id",
            "--root", "--no-renames",
        )
    out = git(repo, "-c", "core.quotePath=false", *options, "--end-of-options", rev)
    return [path for path in out.split("\0") if path]


def commits(repo, rev_from, rev_to):
    """One (full hash, author date, subject, changed paths) per commit of
    REV_FROM..REV_TO, in git log order.

    Nothing is packed into a single git record: `rev-list` gives the commits and
    every field is read on its own, so a subject holding a 0x1e or a 0x1f
    cannot desync the parse.
    """
    listed = git(repo, "rev-list", "--end-of-options", f"{rev_from}..{rev_to}")
    entries = []
    for rev in listed.split():
        merge = len(commit_parents(repo, rev)) > 1
        entries.append(
            (
                rev,
                commit_field(repo, rev, "--format=%ad", "--date=short"),
                commit_field(repo, rev, "--format=%s"),
                commit_paths(repo, rev, merge),
            )
        )
    return entries


def tracked_entries(entries):
    """The entries that change a tracked path, with those paths, sorted."""
    rows = []
    for full, date, subject, paths in entries:
        files = sorted(path for path in paths if any_covers(path, TRACKED))
        if files:
            rows.append((full, date, subject, files))
    return rows


def other_entries(entries):
    """The entries that touch serve/ and no tracked path, with their serve/
    paths outside serve/tests/ and serve/web/, sorted."""
    rows = []
    for full, date, subject, paths in entries:
        if any(any_covers(path, TRACKED) for path in paths):
            continue
        files = sorted(
            path
            for path in paths
            if covers(path, SERVE) and not any_covers(path, SERVE_UNTRACKED)
        )
        if files:
            rows.append((full, date, subject, files))
    return rows


def escape_cell(text):
    """A markdown table cell: a literal pipe would end the cell and a control
    character would break the row, so both are shown as escapes."""
    escaped = []
    for char in text:
        code = ord(char)
        if code < 0x20 or code == 0x7F:
            escaped.append(f"\\x{code:02x}")
        elif char == "|":
            escaped.append("\\|")
        else:
            escaped.append(char)
    return "".join(escaped)


def print_table(rows):
    """The markdown table: the header, then one row per commit. Every cell is
    escaped, so neither a pipe nor a control character can break a row."""
    for line in TABLE_HEAD:
        print(line)
    for full, date, subject, files in rows:
        cells = (
            full[:SHORT_HASH],
            date,
            escape_cell(subject),
            escape_cell(", ".join(files)),
        )
        print("| " + " | ".join(cells) + " |")


def read_log(path):
    """The text of the drift log; an unreadable file is a bad argument."""
    try:
        return Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DriftError(f"cannot read the log {path}: {exc}") from exc


def hash_tokens(text):
    """The hash tokens of a log, lowercased: a git hash is lowercase, and an
    uppercase token in the log names a commit just the same."""
    return {token.lower() for token in HASH_TOKEN.findall(text)}


def is_named(full, tokens):
    """True when one of the log's hash tokens is a prefix of the full hash."""
    return any(full.startswith(token) for token in tokens)


def require_plain_rev(rev, what):
    """Refuse a REV that starts with `-`: it would reach git as an option
    (`--from=--output=X` makes git log write a file into the reference), so it
    is rejected before any git call runs."""
    if rev.startswith("-"):
        raise DriftError(f"{what} must not start with '-': {rev}")


def resolve_rev(repo, rev):
    """The commit a REV names (`rev-parse --verify <rev>^{commit}`), so that two
    spellings of one commit compare equal; an unknown REV fails here."""
    return git(repo, "rev-parse", "--verify", "--end-of-options", f"{rev}^{{commit}}")


def require_distinct_commit(repo, rev_from, rev_to):
    """Refuse a range whose two ends name the same commit: FROM..TO is then
    empty, and `check` would pass without listing a single commit."""
    if resolve_rev(repo, rev_from) == resolve_rev(repo, rev_to):
        raise DriftError(f"empty range: {rev_from} and {rev_to} are the same commit")


def require_ancestor(repo, rev_from, rev_to):
    """Refuse a range whose FROM is not an ancestor of TO: FROM..TO would then
    hold nothing and `check` would pass without listing a single commit."""
    proc = subprocess.run(
        [
            "git", "-C", str(repo), "merge-base", "--is-ancestor",
            "--end-of-options", rev_from, rev_to,
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip()
        raise DriftError(
            f"{rev_from} is not an ancestor of {rev_to}"
            + (f": {detail}" if detail else "")
        )


def rows_and_entries(args):
    """The tracked rows of the range and every commit of it, once the range is
    checked; how many tracked commits the range holds goes to stderr."""
    require_plain_rev(args.rev_from, "--from")
    require_plain_rev(args.rev_to, "--to")
    require_distinct_commit(args.ref_repo, args.rev_from, args.rev_to)
    require_ancestor(args.ref_repo, args.rev_from, args.rev_to)
    entries = commits(args.ref_repo, args.rev_from, args.rev_to)
    rows = tracked_entries(entries)
    print(
        f"drift: {len(rows)} tracked commits in {args.rev_from}..{args.rev_to}",
        file=sys.stderr,
    )
    return rows, entries


def cmd_list(args):
    rows, entries = rows_and_entries(args)
    print_table(other_entries(entries) if args.other else rows)
    return 0


def cmd_check(args):
    rows, _entries = rows_and_entries(args)
    tokens = hash_tokens(read_log(args.log))
    missing = [row for row in rows if not is_named(row[0], tokens)]
    for full, date, subject, _files in missing:
        print(f"missing: {full[:SHORT_HASH]} {date} {subject}")
    return 1 if missing else 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="drift.py",
        description=(
            "List the reference commits that move the API layer since a pin, "
            "and check that a markdown log names them."
        ),
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    def add_reference(sp):
        sp.add_argument(
            "--ref-repo", required=True, metavar="DIR",
            help="the reference git checkout (read only)",
        )
        sp.add_argument(
            "--from", dest="rev_from", required=True, metavar="REV",
            help="the pin; the commits listed are the ones after it",
        )
        sp.add_argument(
            "--to", dest="rev_to", required=True, metavar="REV",
            help="the new tip of the reference",
        )

    listing = subcommands.add_parser(
        "list", help="print the commits as a markdown table"
    )
    add_reference(listing)
    listing.add_argument(
        "--other", action="store_true",
        help="list the serve/ commits that touch no tracked path instead",
    )
    listing.set_defaults(func=cmd_list)

    checking = subcommands.add_parser(
        "check", help="exit 0 when the log names every tracked commit"
    )
    add_reference(checking)
    checking.add_argument(
        "--log", required=True, metavar="FILE", help="the markdown drift log"
    )
    checking.set_defaults(func=cmd_check)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except DriftError as exc:
        print(f"drift: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
