#!/usr/bin/env python3
"""Plant: stop the check.sh `pytools` step from running any Python tool test.

One plant (lane D tooling). tools/check.sh is copied to a scratch file under
logs/, the line marked `# PLANT:pytools` - the discovery line every run of the
step goes through, tools/tests included - is replaced by `out="Ran 1 tests"`
(the indentation is kept and `bash -n` must still pass), so the run becomes a
pretend pass: one test ran and the exit status is 0. tools/tests/test_pytools_step.py
is run with PYTOOLS_CHECK_SH pointing at that copy. The real tools/check.sh is
never touched.

The baseline run (the repository's own check.sh) must exit 0 first, so a
failure below is the plant's, not the suite's.

The plant is caught when the planted run exits non-zero, the suite still runs
("Ran N tests" with N > 0) and the tests that fail include the three rows that
expect a FAIL: the failing test under tools/tests and the two tools/x/tests
rows. The PASS and SKIP rows must keep passing - they are what proves the plant
removed the test run rather than breaking the step's skip gate.

Run from the repository root:

    python3 tools/tests/plant_pytools_step.py

Exits 0 when the plant bit and the baseline was green, 1 otherwise.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECK_SH = ROOT / "tools" / "check.sh"
SCRATCH_DIR = ROOT / "logs" / "plant-pytools"
SCRATCH_SH = SCRATCH_DIR / "check.sh"
MARKER = "# PLANT:pytools"
BASH = shutil.which("bash") or "/bin/bash"

# The rows that must fail under the plant (they expect a FAIL) and the rows
# that must keep passing (they expect a SKIP or a PASS).
FAIL_CASES = (
    "test_failing_tool_test_fails_the_step",
    "test_subdir_failing_test_fails_the_step",
    "test_subdir_with_zero_tests_fails_the_step",
)
PASS_CASES = (
    "test_unchanged_tree_skips",
    "test_changed_tools_file_passes",
    "test_change_outside_tools_skips",
    "test_missing_base_runs_the_tests",
    "test_committed_tools_change_passes",
    "test_rename_out_of_tools_still_runs",
)

# unittest failure lines look like "FAIL: test_name (module.Class.test_name)";
# the " (" is what keeps the runner's own summary lines out of the list.
FAIL_LINE = re.compile(r"^(?:FAIL|ERROR): (\w+) \(", re.MULTILINE)
RAN_LINE = re.compile(r"^Ran (\d+) tests? in ", re.MULTILINE)


def run_suite(check_sh: Path | None) -> tuple[int, str]:
    """Run tools/tests/test_pytools_step.py; check_sh=None uses the
    repository's own tools/check.sh (the baseline)."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if check_sh is None:
        env.pop("PYTOOLS_CHECK_SH", None)
    else:
        env["PYTOOLS_CHECK_SH"] = str(check_sh)
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tools/tests",
         "-p", "test_pytools_step.py"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
    )
    return proc.returncode, proc.stdout + proc.stderr


def plant() -> Path | None:
    """The planted copy of check.sh, or None when the marker is not unique."""
    text = CHECK_SH.read_text(encoding="utf-8")
    lines = text.split("\n")
    hits = [i for i, line in enumerate(lines) if MARKER in line]
    if len(hits) != 1:
        print(f"plant refused: the marker {MARKER!r} occurs on {len(hits)} lines, "
              "expected exactly 1")
        return None
    index = hits[0]
    indent = lines[index][: len(lines[index]) - len(lines[index].lstrip())]
    lines[index] = indent + 'out="Ran 1 tests"'
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH_SH.write_text("\n".join(lines), encoding="utf-8")
    return SCRATCH_SH


def main() -> int:
    print(f"check.sh under test: {CHECK_SH}")
    base_rc, base_out = run_suite(None)
    print(f"baseline (unplanted): exit {base_rc}")
    if base_rc != 0:
        print(base_out)
        print("SURVIVED pytools: the baseline suite is not green, the plant proves nothing")
        return 1

    planted = plant()
    if planted is None:
        return 1
    syntax = subprocess.run(
        [BASH, "-n", str(planted)], capture_output=True, text=True
    )
    print(f"planted copy: {planted}")
    print(f"bash -n on the planted copy: exit {syntax.returncode}")
    if syntax.returncode != 0:
        print(syntax.stdout + syntax.stderr)
        print("SURVIVED pytools: the planted copy is not valid bash")
        return 1

    rc, out = run_suite(planted)
    ran = RAN_LINE.search(out)
    count = int(ran.group(1)) if ran else 0
    broken = sorted(set(FAIL_LINE.findall(out)))
    print(f"planted run: exit {rc}; Ran {count} tests; tests that failed: "
          f"{', '.join(broken) if broken else 'NONE'}")
    missing = [name for name in FAIL_CASES if name not in broken]
    leaked = [name for name in broken if name in PASS_CASES]
    if rc != 0 and count > 0 and not missing and not leaked:
        print("BITES pytools")
        return 0
    if rc == 0:
        print("the planted step still exited 0: the test run it lost went unnoticed")
    if count == 0:
        print("the planted run collected no tests: the suite itself did not run")
    if missing:
        print(f"rows that should have failed but passed: {', '.join(missing)}")
    if leaked:
        print(f"SKIP/PASS rows that failed (the plant broke more than the run): "
              f"{', '.join(leaked)}")
    print("SURVIVED pytools")
    return 1


if __name__ == "__main__":
    code = main()
    shutil.rmtree(SCRATCH_DIR, ignore_errors=True)
    sys.exit(code)
