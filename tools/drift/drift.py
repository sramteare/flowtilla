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
listing is `git log --no-merges`, newest first, so a merge commit is never
listed while the side commits it brings in are. No author name is printed.

With --other the rows are the commits that touch serve/ and no tracked path,
counted only over the serve/ paths outside serve/tests/ and serve/web/: a
commit whose only serve/ changes live in the tests or in the web UI is not
listed, and the files column shows its serve/ paths outside those two.

`check` exits 0 when every commit `list` (without --other) would print is named
in FILE, else 1 with one `missing: <hash> <date> <subject>` line per commit. A
commit is named when FILE holds a token matching \\b[0-9a-f]{7,40}\\b that is a
prefix of its full hash; a token of six hex characters or fewer never counts.

Any git failure (a bad DIR, an unknown REV), an unreadable log or a bad
argument prints to stderr and exits 2. Nothing is ever written into DIR.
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
HASH_TOKEN = re.compile(r"\b[0-9a-f]{7,40}\b")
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


def commits(repo, rev_from, rev_to):
    """One (full hash, author date, subject, changed paths) per commit of
    REV_FROM..REV_TO, newest first, merge commits left out."""
    out = git(
        repo,
        "log",
        "--no-merges",
        "--name-only",
        "--no-renames",
        "--no-color",
        "--date=short",
        "--format=%x1e%H%x1f%ad%x1f%s",
        f"{rev_from}..{rev_to}",
    )
    entries = []
    for record in out.split("\x1e"):
        record = record.strip("\n")
        if not record.strip():
            continue
        head, _, names = record.partition("\n")
        full, date, subject = head.split("\x1f")
        paths = [name.strip() for name in names.splitlines() if name.strip()]
        entries.append((full, date, subject, paths))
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
    """A markdown table cell: a literal pipe would end the cell early."""
    return text.replace("|", "\\|")


def print_table(rows):
    """The markdown table: the header, then one row per commit."""
    for line in TABLE_HEAD:
        print(line)
    for full, date, subject, files in rows:
        subject = escape_cell(subject)
        print(f"| {full[:SHORT_HASH]} | {date} | {subject} | {', '.join(files)} |")


def read_log(path):
    """The text of the drift log; an unreadable file is a bad argument."""
    try:
        return Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DriftError(f"cannot read the log {path}: {exc}") from exc


def is_named(full, tokens):
    """True when one of the log's hash tokens is a prefix of the full hash."""
    return any(full.startswith(token) for token in tokens)


def cmd_list(args):
    entries = commits(args.ref_repo, args.rev_from, args.rev_to)
    rows = other_entries(entries) if args.other else tracked_entries(entries)
    print_table(rows)
    return 0


def cmd_check(args):
    rows = tracked_entries(commits(args.ref_repo, args.rev_from, args.rev_to))
    tokens = set(HASH_TOKEN.findall(read_log(args.log)))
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
