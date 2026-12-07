#!/usr/bin/env python3
"""Mutation plants for crates/flowtilla-models/src/parse.rs (LA5 run 5).

For each plant: read parse.rs and keep it in memory, replace one exact
string (it must occur exactly once), check it still compiles, run
`tools/check.sh --only test`, capture the exit code, write the original
back from memory, and print PLANT <name>: FAILED as expected (a test
failed, the plant is caught) or PLANT <name>: PASSED (bad) (it did not).
A plant that fails to compile prints PLANT <name>: BROKEN and the run
exits 1. Exit 1 if any plant passed.

Plants (from the run brief):
  (a) JsonPrefix treats an escaped quote as closing the string,
  (b) CodeTracker ignores the fence's closing line,
  (c) _backtick_runs counts one fewer,
  (d) restore does not restore the fence state.

Run from anywhere:
    python3 crates/flowtilla-models/tests/data/qwen4/plants_la5_parse_scanners.py

stdlib only. Never edits anything except parse.rs, and restores it even on
a keyboard interrupt.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
TARGET = REPO / "crates" / "flowtilla-models" / "src" / "parse.rs"

# name, list of (old bytes, new bytes). Each old string must occur exactly
# once in the pristine file.
PLANTS = [
    # (a) JsonPrefix treats an escaped quote as closing the string: the
    # plain-text scan stops only at a quote, so a backslash is plain text and
    # the quote behind it ends the string (escape and \u escapes break too).
    (
        "escaped_quote_closes_the_string",
        [(b"let j = text[i..].find(['\"', '\\\\']).map_or(n, |k| i + k);",
          b"let j = text[i..].find(['\"']).map_or(n, |k| i + k);")],
    ),
    # (b) CodeTracker ignores the fence's closing line: a line of at least
    # the opening run of fence characters never closes the fence.
    (
        "fence_closing_line_ignored",
        [(b"let closes = run >= self.fence.len() && py_strip(&s[run..]).is_empty();",
          b"let closes = run < self.fence.len() && py_strip(&s[run..]).is_empty();")],
    ),
    # (c) _backtick_runs counts one fewer: the first run of the line is
    # missed, so inline spans pair up one run late.
    (
        "backtick_runs_counts_one_fewer",
        [(b"                    runs += 1;\n                    in_run = true;",
          b"                    if runs > 0 { runs += 1; }\n                    in_run = true;")],
    ),
    # (d) restore does not restore the fence state: a look-ahead that tracked
    # into a fence line leaks the fence into the restored parser.
    (
        "restore_forgets_the_fence",
        [(b"        self.fence = snap.fence;",
          b"        let _ = snap.fence;")],
    ),
]


def compile_ok() -> bool:
    proc = subprocess.run(
        ["cargo", "check", "-p", "flowtilla-models", "--all-targets", "--quiet"],
        cwd=REPO,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode == 0


def run_tests() -> int:
    """The workspace tests through the repo gate, from the repo root."""
    proc = subprocess.run(
        ["tools/check.sh", "--only", "test"],
        cwd=REPO,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode


def main() -> int:
    original = TARGET.read_bytes()
    for name, pairs in PLANTS:
        for old, _new in pairs:
            count = original.count(old)
            if count != 1:
                print(f"PLANT {name}: NOT PLANTED (pattern occurs {count} times)",
                      file=sys.stderr)
                return 2
    bad = 0
    for name, pairs in PLANTS:
        mutated = original
        for old, new in pairs:
            mutated = mutated.replace(old, new, 1)
        try:
            TARGET.write_bytes(mutated)
            if not compile_ok():
                print(f"PLANT {name}: BROKEN")
                return 1
            rc = run_tests()
        finally:
            TARGET.write_bytes(original)
        if rc != 0:
            print(f"PLANT {name}: FAILED as expected")
        else:
            print(f"PLANT {name}: PASSED (bad)")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
