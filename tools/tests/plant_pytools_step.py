#!/usr/bin/env python3
"""Plant: mutate the check.sh `pytools` step and prove the tests catch it.

A table of plants (lane D tooling). tools/check.sh is copied to a scratch file
under logs/, the one line carrying a `# PLANT:<name>` marker is rewritten (the
planted copy must still pass `bash -n`) and tools/tests/test_pytools_step.py is
run with PYTOOLS_CHECK_SH pointing at that copy. The real tools/check.sh is
never touched.

The baseline run (the repository's own check.sh) must exit 0 first, so a
failure below is the plant's, not the suite's. A plant is caught when the
planted run exits non-zero, the suite still runs ("Ran N tests" with N > 0),
the tests that fail include every row the plant must fail and none of the rows
it must keep passing. A marker that occurs zero or several times in check.sh
refuses the plant (exit 1): the mutation would not be the one described.

  - pytools: `# PLANT:pytools`, the discovery line every run of the step goes
    through, tools/tests included, becomes `out="Ran 1 tests"` (the
    indentation is kept): a pretend pass. Must fail the three rows that expect
    a FAIL; no PASS row may fail - they prove the plant removed the test run
    rather than breaking the step's skip gate.
  - quote: `# PLANT:quote`, the untracked-list line loses
    `-c core.quotePath=false `: git quotes non-ASCII paths, the tools/ prefix
    hides and the step skips. Must fail
    test_non_ascii_untracked_tools_path_runs.
  - quotediff: `# PLANT:quotediff`, the tracked-diff line loses the same flag.
    Must fail test_non_ascii_committed_tools_path_runs.
  - pipe: `# PLANT:pipe`, the here-string grep becomes
    `printf '%s\\n' "$changed" | grep -q '^tools/'`: with a change list over
    the 64 KiB pipe buffer, grep -q's early exit SIGPIPEs printf and pipefail
    turns that into a skip. Must fail
    test_large_change_list_with_early_match_runs.

Run from the repository root:

    python3 tools/tests/plant_pytools_step.py

Prints one `BITES <name>` or `SURVIVED <name> (...)` line per plant; exits 0
when every plant bit and the baseline was green, 1 otherwise.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections import namedtuple
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECK_SH = ROOT / "tools" / "check.sh"
SCRATCH_DIR = ROOT / "logs" / "plant-pytools"
BASH = shutil.which("bash") or "/bin/bash"

# The rows that must fail under the pytools plant (they expect a FAIL) and the
# rows that must keep passing under every plant (they expect a SKIP or a PASS).
FAIL_CASES = (
    "test_failing_tool_test_fails_the_step",
    "test_subdir_failing_test_fails_the_step",
    "test_subdir_with_zero_tests_fails_the_step",
    "test_fake_python3_fails_the_step",
    "test_test_file_directly_in_a_tools_dir_runs",
)
PASS_CASES = (
    "test_unchanged_tree_skips",
    "test_changed_tools_file_passes",
    "test_change_outside_tools_skips",
    "test_missing_base_runs_the_tests",
    "test_committed_tools_change_passes",
    "test_rename_out_of_tools_still_runs",
    "test_non_ascii_untracked_tools_path_runs",
    "test_non_ascii_committed_tools_path_runs",
    "test_large_change_list_with_early_match_runs",
    "test_git_failure_runs_the_tests",
)
ALL_CASES = FAIL_CASES + PASS_CASES

Plant = namedtuple("Plant", "name marker mutate must_fail must_pass")


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _drop_quote_flag(line: str) -> str:
    return line.replace("-c core.quotePath=false ", "")


def _to_pipe(line: str) -> str:
    return (
        _indent(line)
        + "if printf '%s\\n' \"$changed\" | grep -q '^tools/'; "
        "then grep_rc=0; else grep_rc=1; fi"
    )


DISCOVER_FAILS = (
    "test_subdir_failing_test_fails_the_step",
    "test_subdir_with_zero_tests_fails_the_step",
    "test_test_file_directly_in_a_tools_dir_runs",
)


def _no_discover(line: str) -> str:
    return _indent(line) + "done < <(true)"


def _old_empty_guard(line: str) -> str:
    return _indent(line) + 'if [ -n "$out" ] && { [ -z "$ran" ] || [ "$ran" -eq 0 ]; }; then'


def _others(except_name: str) -> tuple[str, ...]:
    return tuple(name for name in ALL_CASES if name != except_name)


PLANTS = (
    Plant(
        "pytools",
        "# PLANT:pytools",
        lambda line: _indent(line) + 'out="Ran 1 tests"',
        FAIL_CASES,
        PASS_CASES,
    ),
    Plant(
        "quote",
        "# PLANT:quote",
        _drop_quote_flag,
        ("test_non_ascii_untracked_tools_path_runs",),
        _others("test_non_ascii_untracked_tools_path_runs"),
    ),
    Plant(
        "quotediff",
        "# PLANT:quotediff",
        _drop_quote_flag,
        ("test_non_ascii_committed_tools_path_runs",),
        _others("test_non_ascii_committed_tools_path_runs"),
    ),
    Plant(
        "pipe",
        "# PLANT:pipe",
        _to_pipe,
        ("test_large_change_list_with_early_match_runs",),
        _others("test_large_change_list_with_early_match_runs"),
    ),
    Plant(
        "discover",
        "# PLANT:discover",
        _no_discover,
        DISCOVER_FAILS,
        tuple(name for name in ALL_CASES if name not in DISCOVER_FAILS),
    ),
    Plant(
        "emptyguard",
        "# PLANT:emptyguard",
        _old_empty_guard,
        ("test_fake_python3_fails_the_step",),
        _others("test_fake_python3_fails_the_step"),
    ),
)

# unittest failure lines look like "FAIL: test_name (module.Class.test_name)";
# the " (" is what keeps the runner's own summary lines out of the list.
FAIL_LINE = re.compile(r"^(?:FAIL|ERROR): (\w+) \(", re.MULTILINE)
RAN_LINE = re.compile(r"^Ran (\d+) tests? in ", re.MULTILINE)
VERBOSE_LINE = re.compile(r"^(\w+) \([^)]*\) \.\.\. (.*)$", re.MULTILINE)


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
         "-p", "test_pytools_step.py", "-v"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
    )
    return proc.returncode, proc.stdout + proc.stderr


def status_of(out: str) -> dict[str, str]:
    """Test name -> the status word of its `-v` line (`ok`, `FAIL`, `ERROR`, `skipped ...`)."""
    return {m.group(1): m.group(2).strip() for m in VERBOSE_LINE.finditer(out)}


def plant_copy(p: Plant, text: str) -> Path | None:
    """The planted copy of check.sh, or None when the marker is not unique.
    The trailing boundary keeps "# PLANT:quote" from also matching the
    "# PLANT:quotediff" line."""
    pat = re.compile(re.escape(p.marker) + r"(?![A-Za-z0-9_])")
    lines = text.split("\n")
    hits = [i for i, line in enumerate(lines) if pat.search(line)]
    if len(hits) != 1:
        print(f"plant refused: the marker {p.marker!r} occurs on {len(hits)} lines, "
              "expected exactly 1")
        return None
    index = hits[0]
    lines[index] = p.mutate(lines[index])
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    path = SCRATCH_DIR / f"check-{p.name}.sh"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run_plant(p: Plant, text: str) -> bool:
    """Plant p into a scratch copy and run the suite against it; True when the
    plant bit, False when it survived (the reason is printed)."""
    planted = plant_copy(p, text)
    if planted is None:
        print(f"SURVIVED {p.name} (the marker is not unique in check.sh)")
        return False
    syntax = subprocess.run(
        [BASH, "-n", str(planted)], capture_output=True, text=True
    )
    if syntax.returncode != 0:
        print(syntax.stdout + syntax.stderr)
        print(f"SURVIVED {p.name} (the planted copy is not valid bash)")
        return False
    rc, out = run_suite(planted)
    ran = RAN_LINE.search(out)
    count = int(ran.group(1)) if ran else 0
    broken = sorted(set(FAIL_LINE.findall(out)))
    print(f"{p.name}: planted copy {planted}; run exit {rc}; Ran {count} tests; "
          f"failed: {', '.join(broken) if broken else 'NONE'}")
    status = status_of(out)
    missing = [name for name in p.must_fail if name not in broken]
    leaked = [name for name in broken if name in p.must_pass]
    not_run = [name for name in p.must_pass if status.get(name) != "ok"]
    if rc != 0 and count > 0 and not missing and not leaked and not not_run:
        print(f"BITES {p.name}")
        return True
    if rc == 0:
        print("the planted step still exited 0: the mutation went unnoticed")
    if count == 0:
        print("the planted run collected no tests: the suite itself did not run")
    if missing:
        print(f"rows that should have failed but passed: {', '.join(missing)}")
    if leaked:
        print(f"PASS rows that failed (the plant broke more than it must): "
              f"{', '.join(leaked)}")
    if not_run:
        print(f"PASS rows that did not run ok: {', '.join(not_run)}")
    print(f"SURVIVED {p.name} (the plant went undetected)")
    return False


def main() -> int:
    print(f"check.sh under test: {CHECK_SH}")
    text = CHECK_SH.read_text(encoding="utf-8")
    base_rc, base_out = run_suite(None)
    print(f"baseline (unplanted): exit {base_rc}")
    if base_rc != 0:
        print(base_out)
        print("SURVIVED pytools (the baseline suite is not green, the plant "
              "proves nothing)")
        return 1
    base_status = status_of(base_out)
    base_bad = [name for name in ALL_CASES if base_status.get(name) != "ok"]
    if base_bad:
        print(f"SURVIVED baseline (rows that did not run ok: {', '.join(base_bad)})")
        return 1
    survived = 0
    for p in PLANTS:
        if not run_plant(p, text):
            survived += 1
    return 1 if survived else 0


if __name__ == "__main__":
    code = main()
    shutil.rmtree(SCRATCH_DIR, ignore_errors=True)
    sys.exit(code)