#!/usr/bin/env python3
"""Plant bugs in tools/owners_check.py, show the tests catching them, restore.

Plan §7.3: every new test is shown to fail on a deliberately broken version
(one script: mutate, run, restore, check md5). For each plant below: md5 the
checker, apply the mutation (its anchor must occur exactly once, else the plant
is refused), run the test suite, restore the checker and verify the md5 matches
the original. A plant counts as caught when the suite fails and at least one
test is named in the output.

Run from the repository root:

    python3 tools/tests/plant_owners_check.py

Exits 0 when every plant was caught and every restore matched, 1 otherwise.
The test repos the suite builds live under logs/tmp/ and are removed by the
tests themselves.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKER = ROOT / "tools" / "owners_check.py"

# (name, anchor that must occur exactly once, mutated text)
PLANTS = [
    (
        "invert-specificity-order",
        '    best = min(matches, key=lambda e: e["key"])',
        '    best = max(matches, key=lambda e: e["key"])',
    ),
    (
        "ignore-untracked-files",
        '    records = git(repo, "status", "--porcelain", "-z", "-uall", "--no-renames").split("\\0")',
        "    records = []",
    ),
    (
        # D-H1: git's default rename detection collapses a committed `git mv`
        # to its destination, hiding the deleted source.
        "diff-detects-renames",
        '    for chunk in git(repo, "diff", "--name-only", "--no-renames", "-z", base).split("\\0"):',
        '    for chunk in git(repo, "diff", "--name-only", "-z", base).split("\\0"):',
    ),
    (
        # D-H2: a trailing `**` without the '/' boundary matches siblings.
        "trailing-double-star-matches-siblings",
        '                rx.append("(?:/.*)?" if prev == "lit" else ".*")',
        '                rx.append(".*")',
    ),
    (
        # D-H2: a middle `**` without the '/' boundary skips a/b, matches ax/b.
        "middle-double-star-loses-slash-boundary",
        '                rx.append("/(?:[^/]+/)*")',
        '                rx.append("(?:[^/]+/)*")',
    ),
    (
        # D-M4: --task integrator must need FLOWTILLA_INTEGRATOR=1.
        "integrator-needs-no-env",
        '    if task == INTEGRATOR and os.environ.get("FLOWTILLA_INTEGRATOR") != "1":',
        "    if False:",
    ),
    (
        # D-M4: the decision table is the one at the base, not the worktree.
        "table-decided-from-worktree",
        "        entries = load_owners_at_base(repo, base_rev)",
        "        entries = load_owners(worktree_table)",
    ),
    (
        "integrator-files-pass-any-task",
        "        if task == INTEGRATOR or owner == task:",
        "        if owner == task or owner == INTEGRATOR:",
    ),
    (
        "integrator-not-exempt",
        "        if task == INTEGRATOR or owner == task:",
        "        if owner == task:",
    ),
    (
        "globs-never-match",
        '    matches = [e for e in entries if e["rx"].match(path)]',
        "    matches = []",
    ),
    (
        "no-duplicate-glob-check",
        "            if glob in seen:",
        "            if False:",
    ),
    (
        "no-ambiguity-check",
        "        if tied:",
        "        if False:",
    ),
    (
        "self-test-ignores-unknown-owners",
        "        if owner not in task_ids:",
        "        if False:",
    ),
    (
        "self-test-ignores-unknown-keys",
        "        for key in sorted(set(own) - ALLOWED_OWN_KEYS):",
        "        for key in []:",
    ),
    (
        "plan-task-ids-not-found",
        "            if cells and TASK_ID_RE.match(cells[0]):",
        "            if cells and False:",
    ),
    (
        "base-flag-ignored",
        "    if explicit:",
        "    if False:",
    ),
    (
        "no-base-error-falls-back-to-head",
        "    if not candidates:\n        raise OwnersError(",
        '    if not candidates:\n'
        '        return git(repo, "rev-parse", "HEAD").strip(), "planted: no integration branch"\n'
        "    if False:\n        raise OwnersError(",
    ),
]

# unittest failure lines look like "FAIL: test_name (module.Class.test_name)";
# the " (" is what keeps the checker's own "FAIL: 2 of 3 changed file(s)..."
# summary lines (echoed in assertion messages) out of the list.
FAIL_LINE = re.compile(r"^(?:FAIL|ERROR): (\w+) \(", re.MULTILINE)


def md5_of(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def run_suite() -> tuple[int, list[str]]:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tools/tests"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
    )
    output = proc.stdout + proc.stderr
    return proc.returncode, sorted(set(FAIL_LINE.findall(output)))


def main() -> int:
    original = CHECKER.read_bytes()
    original_md5 = hashlib.md5(original).hexdigest()
    print(f"checker: {CHECKER}")
    print(f"md5 before: {original_md5}")
    all_caught = True
    for name, anchor, mutated in PLANTS:
        text = original.decode("utf-8")
        count = text.count(anchor)
        if count != 1:
            print(f"PLANT {name}: anchor occurs {count} times, expected exactly 1 - refused")
            all_caught = False
            continue
        CHECKER.write_text(text.replace(anchor, mutated, 1), encoding="utf-8")
        try:
            rc, broken = run_suite()
        finally:
            CHECKER.write_bytes(original)
        restored = md5_of(CHECKER) == original_md5
        caught = rc != 0 and bool(broken) and restored
        all_caught = all_caught and caught
        names = ", ".join(broken) if broken else "NONE"
        print(f"PLANT {name}: suite exit {rc}; tests that failed: {names}")
        print(f"  md5 after restore: {md5_of(CHECKER)} ({'match' if restored else 'MISMATCH'})")
    print(f"md5 before: {original_md5}")
    print(f"md5 after:  {md5_of(CHECKER)}")
    if all_caught:
        print("ALL PLANTS CAUGHT: every plant failed the suite and every restore matched")
        return 0
    print("SOME PLANTS WERE NOT CAUGHT, OR A RESTORE DID NOT MATCH")
    return 1


if __name__ == "__main__":
    sys.exit(main())
