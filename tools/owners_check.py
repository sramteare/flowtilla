#!/usr/bin/env python3
"""The file-ownership gate (plan §6 closing task C6, plan §8a G5).

Reads tools/owners.toml and fails (exit 1) when the branch's diff against its
merge base touches a file the task does not own.

usage:
  tools/owners_check.py --task <TASK_ID> [--base <rev>] [--repo <path>]
  tools/owners_check.py --self-test [--repo <path>]

--task <TASK_ID>   check the working tree against the table for that task.
                   `integrator` may touch everything (the integrator merges)
                   but must be an explicit human decision: it requires
                   FLOWTILLA_INTEGRATOR=1 in the environment.
--base <rev>       the base revision to diff against. Default: the merge base
                   of HEAD with the integration branch (see "The base" below).
--repo <path>      the repository to check (default: the working directory).
                   Added for the tests, which build throwaway repos under
                   logs/tmp/; a standalone run needs it not at all.
--self-test        validate tools/owners.toml itself: duplicate globs, unknown
                   keys, owners that are neither the `integrator` role nor a
                   task id in the docs/plan.md §6 tables. Exits 0/1.

The table that DECIDES ownership is the committed tools/owners.toml of the
BASE revision, read with the read-only `git show <base>:tools/owners.toml` -
never the branch's own working-tree copy, which a worker could edit to grant
itself any file. The working-tree copy is still validated (a broken or
duplicated table fails closed), and the integrator's landing flow validates
it with --self-test. So a change to tools/owners.toml is only ever judged by
the table as it stood at the base.

The files checked are the ones the branch changes against the base:
`git diff --name-only --no-renames <base>` (committed, staged and unstaged
tracked changes) plus everything `git status --porcelain --no-renames` adds
(untracked, non-ignored files and worktree edits). Both listings disable
rename detection (git enables it by default): a committed `git mv` of another
task's file otherwise lists only its destination, hiding the deletion of the
source, so a rename is treated as a delete plus an add and both paths are
checked. Python
bytecode caches are the one exception: a path under a `__pycache__` directory
or ending in `.pyc` is a compiled artifact, never hand-edited source, and the
gate skips it (the durable fix is a `.gitignore` entry, which the integrator
owns; without it, running the test suite would poison every worker's run).

Ownership rules
  - a file no entry matches: FAIL, "unowned file: add an owners.toml entry";
  - a file whose owner is <TASK_ID>: pass;
  - a file owned by "integrator": pass only for --task integrator, except the
    two documented exceptions below;
  - a file owned by another task: FAIL, naming the file, the owner and its why;
  - --task integrator passes everything (the integrator merges), unowned files
    included, but only when FLOWTILLA_INTEGRATOR=1 says a human chose that
    role: a branch named p1/integrator or a stale FLOWTILLA_TASK must not
    hand it out. An ambiguous table is a bug in the table and fails every
    task, the integrator included, until the entries are fixed.

Two entries with the identical glob are an error (the table is rejected, fail
closed, in every mode). Two entries that match a file with equal specificity
but different owners are an error too ("ambiguous"): neither can be said to win.

The specificity rule ("most specific glob wins"), precisely
  Each matching entry gets the key (w, -p, -n) where
    w = the number of wildcard characters in the glob ('*' and '?'; a '**'
        segment counts as two),
    p = the length of the literal prefix (the glob up to its first wildcard),
    n = the length of the whole glob.
  The entry with the smallest key wins: fewest wildcard characters first, then
  the longest literal prefix, then the longest glob. So in the current table
  `crates/flowtilla-router/src/schedule/fail.rs` (w=0, A5) beats
  `crates/flowtilla-router/src/**` (w=2, C1), which beats `crates/**` (w=2,
  integrator, same wildcard count but a shorter literal prefix). Ties on all
  three (e.g. `a/*` and `a/?`) with different owners are the "ambiguous" error
  above.

Glob semantics (matching is against the whole repo-relative path, anchored)
  - '*'  matches any run of characters within one path segment (never '/');
  - '?'  matches exactly one character within one segment;
  - '**' as a whole segment matches zero or more whole segments, bounded by
    '/': `a/**` is a itself plus everything under a/ (never a sibling named
    a_x or a file a_x.rs), `a/**/b` is b at any depth under a/, a/b included
    (never ax/b), `**/x` is x anywhere, and a lone `**` matches every path;
  - a pattern without wildcards matches its literal path.

The base
  Default: the merge base of HEAD with the integration branch. Phase 1
  integrates through `phase1` and only reaches `main` on the user's go
  (plan §7.10), so while `main` is older than `phase1` a worker's fork point is
  its merge base with `phase1`, not `main`'s (diffing against the stale `main`
  base would put every phase-1 file in every worker's diff). Both candidates
  are computed when both branches exist and the newer one (the descendant, when
  one is) is used; the run prints which base it chose and why. `--base` is used
  verbatim. After phase 1 merges to `main` the two coincide.

Exceptions (both exact paths, both documented here and in the report)
  - tools/owners.toml is owned by "integrator", but the gate task C6 must be
    able to extend the table while it builds the gate (the C6 brief lists the
    table both as integrator-only and as a file C6 may edit); only task C6 gets
    the exception, every other task is refused.
  - docs/followups.md is the request log every worker files into (plan §8a G5:
    "a worker ... files a request (a docs/followups.md row ...)"); any task may
    touch it, or the request workflow itself would fail the gate.

Exit codes: 0 = pass, 1 = fail (violations, a rejected table, an unresolvable
base). python3 >= 3.11 (tomllib), standard library only.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - python3 < 3.11
    sys.exit("owners_check: python3 >= 3.11 with tomllib is required")

INTEGRATOR = "integrator"
OWNERS_TABLE = "tools/owners.toml"
PLAN_MD = "docs/plan.md"
GATE_TASK = "C6"

# tools/owners.toml: integrator-only, except the gate task building the gate.
BOOTSTRAP_EXCEPTION = {OWNERS_TABLE: GATE_TASK}
# The request log every worker files into (plan §8a G5): open to every task.
OPEN_TO_ALL = frozenset({"docs/followups.md"})

ALLOWED_TOP_KEYS = frozenset({"version", "own"})
ALLOWED_OWN_KEYS = frozenset({"glob", "owner", "why"})

# A task id as it appears in the plan §6 tables: "0", "2a", "15d", "I-A",
# "M-B", "A1", "C6", "P0a", "LA1", "LB4", "LC5".
TASK_ID_RE = re.compile(
    r"^(?:[0-9]{1,2}[a-z]?|[A-Z]{1,3}-[A-Z0-9]{1,3}|[A-Z]{1,3}[0-9]{1,2}[a-z]?)$"
)

_WILD_RE = re.compile(r"[*?]")


class OwnersError(Exception):
    """The table (or the run) is rejected; .lines are the messages."""

    def __init__(self, lines):
        super().__init__("; ".join(lines))
        self.lines = list(lines)


def git(repo: str, *args: str) -> str:
    """Run a read-only git command in repo; return stdout. Raises on failure."""
    proc = subprocess.run(
        ["git", "-C", repo, *args],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise OwnersError(
            [f"git {' '.join(args)} failed (exit {proc.returncode}): {proc.stderr.strip()}"]
        )
    return proc.stdout


def has_ref(repo: str, ref: str) -> bool:
    proc = subprocess.run(
        ["git", "-C", repo, "rev-parse", "--verify", "--quiet", f"refs/heads/{ref}"],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


# --------------------------------------------------------------- globs ----


def wildcard_count(pat: str) -> int:
    return sum(1 for ch in pat if ch in "*?")


def literal_prefix(pat: str) -> str:
    m = _WILD_RE.search(pat)
    return pat[: m.start()] if m else pat


def specificity_key(pat: str):
    """Smaller key = more specific: fewest wildcard chars, then longest
    literal prefix, then longest glob (see the module docstring)."""
    return (wildcard_count(pat), -len(literal_prefix(pat)), -len(pat))


def compile_glob(pat: str) -> re.Pattern:
    """Translate an owners.toml glob to an anchored regex (docstring above).

    '**' is a whole-segment wildcard bounded by '/': a trailing 'a/**' is
    'a' plus everything under a/ - never a sibling named 'a_x' or 'a_x.rs'
    (the old '^a.*$' matched both); a middle 'a/**/b' is 'b' at any depth
    under a/, 'a/b' included (the old '^a(?:[^/]+/)*b$' skipped the '/' and
    matched 'ax/b' instead of 'a/b'); a leading '**/x' is 'x' anywhere.
    """
    parts = [p for p in pat.split("/") if p != ""]
    rx: list[str] = ["^"]
    prev: str | None = None  # what came before: None | "lit" | "star"
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        if part == "**":
            if last:
                # 'a/**' = 'a' itself plus anything below it; a lone '**'
                # matches every path.
                rx.append("(?:/.*)?" if prev == "lit" else ".*")
            elif prev == "lit":
                # the '/' the ** stands on, then zero or more whole segments
                rx.append("/(?:[^/]+/)*")
            else:  # '**' at the start or right after another '**'
                rx.append("(?:[^/]+/)*")
            prev = "star"
            continue
        if prev == "lit":
            rx.append("/")
        rx.append(
            "".join(
                "[^/]*" if ch == "*" else "[^/]" if ch == "?" else re.escape(ch)
                for ch in part
            )
        )
        prev = "lit"
    rx.append("$")
    return re.compile("".join(rx))


# ---------------------------------------------------------------- table ----


def parse_owners(raw: str, table_path: str) -> list[dict]:
    """Validate one tools/owners.toml text (from a file or from `git show`)
    and compile its entries. Raises OwnersError when the table is malformed
    or has duplicate globs (fail closed in every mode). table_path only
    labels the messages."""
    try:
        data = tomllib.loads(raw)
    except tomllib.TOMLDecodeError as exc:
        raise OwnersError([f"{table_path} is not valid TOML: {exc}"]) from exc

    errors: list[str] = []
    for key in sorted(data):
        if key not in ALLOWED_TOP_KEYS:
            errors.append(f"{table_path}: unknown top-level key '{key}'")

    entries: list[dict] = []
    own_list = data.get("own", [])
    if not isinstance(own_list, list):
        errors.append(f"{table_path}: 'own' must be an array of tables ([[own]])")
        own_list = []
    seen: dict[str, int] = {}
    for i, own in enumerate(own_list, start=1):
        where = f"{table_path}: [[own]] #{i}"
        if not isinstance(own, dict):
            errors.append(f"{where}: not a table")
            continue
        for key in sorted(set(own) - ALLOWED_OWN_KEYS):
            errors.append(f"{where}: unknown key '{key}'")
        for key in sorted(ALLOWED_OWN_KEYS - set(own)):
            errors.append(f"{where}: missing key '{key}'")
        for key in ("glob", "owner", "why"):
            value = own.get(key)
            if key in own and (not isinstance(value, str) or not value.strip()):
                errors.append(f"{where}: '{key}' must be a non-empty string")
        glob = own.get("glob")
        if isinstance(glob, str) and glob.strip():
            if glob in seen:
                errors.append(
                    f"{where}: duplicate glob '{glob}' "
                    f"(also [[own]] #{seen[glob]}): two entries with the "
                    "identical glob are an error"
                )
            else:
                seen[glob] = i
        entries.append(
            {
                "n": i,
                "glob": glob if isinstance(glob, str) else "",
                "owner": own.get("owner") if isinstance(own.get("owner"), str) else "",
                "why": own.get("why") if isinstance(own.get("why"), str) else "",
            }
        )

    if errors:
        raise OwnersError(errors)

    for entry in entries:
        entry["rx"] = compile_glob(entry["glob"])
        entry["key"] = specificity_key(entry["glob"])
    return entries


def load_owners(table_path: str) -> list[dict]:
    """Parse and validate the tools/owners.toml that exists at table_path."""
    try:
        with open(table_path, encoding="utf-8") as fh:
            raw = fh.read()
    except OSError as exc:
        raise OwnersError([f"cannot read {table_path}: {exc}"]) from exc
    return parse_owners(raw, table_path)


def load_owners_at_base(repo: str, base_rev: str) -> list[dict]:
    """The tools/owners.toml of the base commit, via the read-only
    `git show <base>:tools/owners.toml`. The diff check decides with THIS
    table, not with the branch's own (editable) copy - a worker must not be
    able to grant itself files by editing the table on its own branch."""
    return parse_owners(
        git(repo, "show", f"{base_rev}:{OWNERS_TABLE}"),
        f"{base_rev[:12]}:{OWNERS_TABLE}",
    )


def resolve(path: str, entries: list[dict]):
    """Return (best entry or None, tied entries with a different owner)."""
    matches = [e for e in entries if e["rx"].match(path)]
    if not matches:
        return None, []
    best = min(matches, key=lambda e: e["key"])
    tied = [
        e
        for e in matches
        if e["key"] == best["key"] and e["owner"] != best["owner"]
    ]
    return best, tied


def plan_task_ids(repo: str) -> set[str]:
    """The task ids in the docs/plan.md §6 tables (the first cell of every
    data row of every table between '## 6.' and the next '## ' heading)."""
    plan_path = os.path.join(repo, PLAN_MD)
    try:
        with open(plan_path, encoding="utf-8") as fh:
            text = fh.read()
    except OSError as exc:
        raise OwnersError([f"cannot read {PLAN_MD}: {exc}"]) from exc
    ids: set[str] = set()
    in_section = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            in_section = stripped.startswith("## 6.")
            continue
        if in_section and stripped.startswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if cells and TASK_ID_RE.match(cells[0]):
                ids.add(cells[0])
    if not ids:
        raise OwnersError(
            [f"{PLAN_MD}: no task ids found in the §6 tables; cannot validate owners"]
        )
    return ids


# ---------------------------------------------------------------- base ----


def resolve_base(repo: str, explicit: str | None) -> tuple[str, str]:
    """Return (rev, human note). --base verbatim; else the newer merge base of
    HEAD with the integration branches that exist (main, phase1)."""
    if explicit:
        proc = subprocess.run(
            ["git", "-C", repo, "rev-parse", "--verify", "--quiet", f"{explicit}^{{commit}}"],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            raise OwnersError([f"--base {explicit}: not a commit in this repository"])
        return proc.stdout.strip(), f"--base {explicit} (verbatim)"

    candidates: list[tuple[str, str]] = []
    for ref in ("main", "phase1"):
        if has_ref(repo, ref):
            try:
                mb = git(repo, "merge-base", ref, "HEAD").strip()
            except OwnersError as exc:
                raise OwnersError(
                    [f"git merge-base {ref} HEAD failed: {exc.lines[0]}"]
                ) from exc
            if mb:
                candidates.append((ref, mb))
    if not candidates:
        raise OwnersError(
            [
                "cannot resolve a base: neither branch 'main' nor branch "
                "'phase1' exists here (and HEAD must have a commit); pass --base <rev>"
            ]
        )
    if len(candidates) == 1:
        ref, rev = candidates[0]
        return rev, f"merge-base with {ref}"

    (ref_a, rev_a), (ref_b, rev_b) = candidates
    if rev_a == rev_b:
        return rev_a, f"merge-base with {ref_a} and {ref_b} (same commit)"
    a_is_ancestor = _is_ancestor(repo, rev_a, rev_b)
    if a_is_ancestor:
        newer = (ref_b, rev_b)
        older = (ref_a, rev_a)
    else:
        newer = (ref_a, rev_a)
        older = (ref_b, rev_b)
    return newer[1], (
        f"merge-base with {newer[0]}: {older[0]}'s merge-base {older[1][:12]} is "
        f"older, so the fork point from {newer[0]} is the base "
        "(phase 1 integrates through phase1 until it merges to main; plan §7.10)"
    )


def _is_ancestor(repo: str, maybe_ancestor: str, descendant: str) -> bool:
    proc = subprocess.run(
        ["git", "-C", repo, "merge-base", "--is-ancestor", maybe_ancestor, descendant],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


# ---------------------------------------------------------- changed files ----


def is_bytecode_cache(path: str) -> bool:
    """Python bytecode caches are compiled artifacts, never hand-edited
    source, so the ownership gate never checks them. The durable fix is a
    `.gitignore` entry (the integrator owns that file); until it lands,
    running the test suite would otherwise put .pyc files in every worker's
    diff."""
    parts = path.split("/")
    return "__pycache__" in parts or path.endswith(".pyc")


def changed_files(repo: str, base: str) -> list[str]:
    """Files the branch changes against base: tracked changes (committed,
    staged, unstaged) vs base, plus untracked non-ignored files and worktree
    edits from git status. Both listings run with --no-renames: git's default
    rename detection collapses a committed `git mv` into its destination
    alone, so the deleted source - possibly another task's file - would never
    be checked; disabled, a rename is a delete plus an add and both sides get
    an ownership check. Bytecode caches are skipped (is_bytecode_cache)."""
    files: set[str] = set()
    for chunk in git(repo, "diff", "--name-only", "--no-renames", "-z", base).split("\0"):
        if chunk:
            files.add(chunk)
    # -uall: untracked directories are listed file by file, not collapsed.
    records = git(repo, "status", "--porcelain", "-z", "-uall", "--no-renames").split("\0")
    i = 0
    while i < len(records):
        record = records[i]
        i += 1
        if not record:
            continue
        # porcelain v1 is fixed-width: two status characters, one space, path.
        # The first status character is a space for worktree-only changes, so
        # splitting on the first space would eat it; slice instead.
        status, path = record[:2], record[3:]
        if not path:
            continue
        files.add(path)
        if "R" in status or "C" in status:
            # Belt and braces: with --no-renames git reports a rename as a
            # separate delete plus add, so this normally does not trigger. If
            # some git version still emits R/C, -z puts the source in the
            # NEXT NUL record, and both sides get an ownership check.
            if i < len(records) and records[i]:
                files.add(records[i])
                i += 1
    return sorted(f for f in files if not is_bytecode_cache(f))


# ---------------------------------------------------------------- modes ----


def run_check(repo: str, task: str, base: str | None) -> int:
    if task == INTEGRATOR and os.environ.get("FLOWTILLA_INTEGRATOR") != "1":
        print(
            f"ERROR refusing --task {INTEGRATOR}: the integrator role must be an "
            "explicit human decision, set FLOWTILLA_INTEGRATOR=1 to run it; it is "
            "never a branch name or a task id picked up from the environment"
        )
        return 1

    try:
        base_rev, base_note = resolve_base(repo, base)
    except OwnersError as exc:
        for line in exc.lines:
            print(f"ERROR {line}")
        return 1

    # The working-tree table is validated too (the check.sh step also runs
    # --self-test on it): a broken or duplicated copy must fail closed even
    # though the decision table is the one at the base.
    worktree_table = os.path.join(repo, OWNERS_TABLE)
    try:
        load_owners(worktree_table)
    except OwnersError as exc:
        for line in exc.lines:
            print(f"ERROR {line}")
        print(f"FAIL: {worktree_table} is rejected; fix it before checking a branch")
        return 1

    # Ownership is decided with the table of the BASE commit: a branch cannot
    # grant itself files by editing tools/owners.toml (its edit is itself a
    # file the base table checks).
    try:
        entries = load_owners_at_base(repo, base_rev)
    except OwnersError as exc:
        for line in exc.lines:
            print(f"ERROR {line}")
        print(
            f"FAIL: cannot read {OWNERS_TABLE} at the base commit; the ownership "
            "table must exist there before a branch can be checked"
        )
        return 1

    try:
        files = changed_files(repo, base_rev)
    except OwnersError as exc:
        for line in exc.lines:
            print(f"ERROR {line}")
        return 1

    print(f"owners check: task {task}, repo {os.path.abspath(repo)}")
    print(f"base: {base_rev[:12]} ({base_note})")
    print(f"changed files vs base: {len(files)}")

    failures: list[str] = []
    for path in files:
        best, tied = resolve(path, entries)
        if best is None:
            if task == INTEGRATOR:
                print(f"  {path}: UNOWNED (the integrator may touch anything)")
                continue
            failures.append(f"FAIL {path}: unowned file: add an owners.toml entry")
            print(f"  {path}: UNOWNED")
            continue
        if tied:
            # an ambiguous table is a bug in the table: it fails every task,
            # the integrator included, until the entries are fixed.
            others = ", ".join(
                f"'{e['glob']}' ({e['owner']})" for e in [best] + tied
            )
            print(f"  {path}: AMBIGUOUS")
            failures.append(
                f"FAIL {path}: ambiguous ownership: equal-specificity entries "
                f"disagree: {others}"
            )
            continue
        owner = best["owner"]
        print(f"  {path}: {owner}")
        if task == INTEGRATOR or owner == task:
            continue
        if owner == INTEGRATOR:
            if BOOTSTRAP_EXCEPTION.get(path) == task:
                print(f"    (allowed: {path} is the gate table and {task} builds the gate)")
                continue
            if path in OPEN_TO_ALL:
                print("    (allowed: the request log is open to every task, plan §8a G5)")
                continue
            failures.append(
                f"FAIL {path}: owned by {INTEGRATOR} - only --task {INTEGRATOR} "
                "may touch it (why: " + best["why"] + ")"
            )
            continue
        failures.append(
            f"FAIL {path}: owned by {owner}, not by {task} (why: {best['why']})"
        )

    for line in failures:
        print(line)
    if failures:
        print(f"FAIL: {len(failures)} of {len(files)} changed file(s) are not owned by {task}")
        return 1
    print(f"PASS: all {len(files)} changed file(s) are owned by {task}")
    return 0


def run_self_test(repo: str) -> int:
    table = os.path.join(repo, OWNERS_TABLE)
    try:
        entries = load_owners(table)
        task_ids = plan_task_ids(repo)
    except OwnersError as exc:
        for line in exc.lines:
            print(f"ERROR {line}")
        return 1

    errors: list[str] = []
    for entry in entries:
        owner = entry["owner"]
        if owner == INTEGRATOR:
            continue
        if owner not in task_ids:
            errors.append(
                f"{table}: [[own]] #{entry['n']} glob '{entry['glob']}': owner "
                f"'{owner}' is neither the role '{INTEGRATOR}' nor a task id in "
                f"the {PLAN_MD} §6 tables"
            )
    for line in errors:
        print(f"ERROR {line}")
    if errors:
        print(f"FAIL self-test: {len(errors)} problem(s) in {table}")
        return 1
    print(
        f"PASS self-test: {table} has {len(entries)} entr(ies), no duplicate "
        f"globs, no unknown keys, every owner is '{INTEGRATOR}' or a {PLAN_MD} §6 task id"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="owners_check.py",
        description="The file-ownership gate over tools/owners.toml (plan §6 C6).",
        epilog="See the module docstring for the specificity rule, the glob "
        "semantics, the base rule and the two exceptions.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--task", metavar="TASK_ID", help="check the branch for this task")
    mode.add_argument("--self-test", action="store_true", help="validate tools/owners.toml itself")
    parser.add_argument("--base", metavar="REV", help="base revision (default: merge base with the integration branch)")
    parser.add_argument("--repo", metavar="PATH", default=".", help="repository to check (default: cwd)")
    args = parser.parse_args(argv)

    repo = os.path.abspath(args.repo)
    # .git is a directory in a normal checkout and a file in a linked
    # worktree; either means "a git repository".
    if not os.path.exists(os.path.join(repo, ".git")):
        print(f"ERROR {repo} is not a git repository (.git not found)")
        return 1
    if args.self_test:
        return run_self_test(repo)
    return run_check(repo, args.task, args.base)


if __name__ == "__main__":
    sys.exit(main())
