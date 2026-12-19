#!/usr/bin/env python3
"""Plant bugs in tools/precheck.sh, show the tests catching them, restore.

One plant per behaviour of the script (lane D pre-check, run 2): mutate the
script, run ONLY tools/tests/test_precheck_sh.py (the throwaway-repo rows;
no other test module runs), restore, verify the md5. For each plant below:
md5 the script, apply the mutation (its anchor must occur exactly once, else
the plant is refused), run the test module, restore and verify the md5
matches the original. A plant counts as caught when the module fails and at
least one test is named in the output.

The plants and the rows that catch them:
  1. the merge base replaced by REF itself -> the drift row fails (a commit
     on the base branch after the fork point would over-select the plan);
  2. the nextest count check removed -> the 0-tests row fails (a filter
     selecting nothing would pass as "nextest ran 1 tests");
  3. --plan running the steps -> the plan rows fail (logs/precheck/ would
     not stay absent under --plan);
  4. the exit code always 0 -> the failing-clippy and 0-tests rows fail
     (a FAIL summary would still exit 0);
  5. a failed step stopping the others -> the failing-clippy row fails (all
     four step names must still appear in the output).

Run from the repository root:

    python3 tools/tests/plant_precheck_sh.py

Exits 0 when every plant was caught and every restore matched, 1 otherwise.
The test repos and their CARGO_TARGET_DIRs live under logs/tmp/ and are
removed by the tests themselves.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKER = ROOT / "tools" / "precheck.sh"

# (name, anchor that must occur exactly once, mutated text)
PLANTS = [
    (
        # the merge base replaced by REF itself: upstream drift would enter
        # the plan (the drift row).
        "merge-base-replaced-by-ref",
        'BASE="${MB:-$BASE_REF}"',
        'BASE="$BASE_REF"',
    ),
    (
        # the nextest count check removed: a run that selected 0 tests would
        # pass as if it had run tests (the 0-tests row).
        "nextest-count-check-removed",
        '  COUNT="$(python3 tools/precheck_map.py --nextest-count "$LOG_DIR/nextest.log")"\n'
        "  count_rc=$?",
        "  COUNT=1\n  count_rc=0",
    ),
    (
        # --plan running the steps: the plan-only rows must leave
        # logs/precheck/ absent (every --plan row asserts it).
        "plan-runs-the-steps",
        '  echo "precheck: filter=${FILTER:-none}"; exit 0',
        '  echo "precheck: filter=${FILTER:-none}"',
    ),
    (
        # the exit code always 0: a FAIL summary would still exit 0 (the
        # failing-clippy and 0-tests rows assert rc 1).
        "exit-code-always-0",
        '  echo "precheck: FAIL ($FAILED)"; exit 1',
        '  echo "precheck: FAIL ($FAILED)"; exit 0',
    ),
    (
        # a failed step stopping the others: after a clippy failure the next
        # and doctest steps would never run (the clippy row asserts all four
        # step names appear).
        "failed-step-stops-the-others",
        '  echo "precheck: step clippy FAILED; see $LOG_DIR/clippy.log"; fail clippy',
        '  echo "precheck: step clippy FAILED; see $LOG_DIR/clippy.log"; fail clippy; exit 1',
    ),
]

# unittest failure lines look like "FAIL: test_name (module.Class.test_name)";
# the " (" is what keeps the runner's own summary lines out of the list.
FAIL_LINE = re.compile(r"^(?:FAIL|ERROR): (\w+) \(", re.MULTILINE)


def md5_of(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def run_suite() -> tuple[int, list[str]]:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tools/tests",
         "-p", "test_precheck_sh.py"],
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