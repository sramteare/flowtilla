#!/usr/bin/env python3
"""Plant bugs in tools/canary/canary.sh, show the tests catching them.

For each marker name in PORTCHECK RAMFLOOR PID RERESERVE RELEASE CLEAR: copy
canary.sh into a temp dir with the line carrying `# PLANT:<name>` replaced by
`: planted` (the line's indentation kept), run `python3 -m unittest` on
test_canary.py with CANARY_SH pointing at the copy, and require a NON-zero
exit AND `Ran N tests` with N > 0 in the output. First run the unmodified
script and require exit 0 and N > 0. Print one line per plant (`BITES <name>`
or `SURVIVED <name>`); exit 1 if any survived or the baseline failed.

Run from anywhere:

    python3 tools/canary/tests/plant_canary.py
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CANARY_SH = HERE.parent / "canary.sh"
TESTS_DIR = HERE
MARKERS = ["portcheck", "ramfloor", "pid", "rereserve", "release", "clear"]
RAN_RE = re.compile(r"^Ran (\d+) tests?", re.MULTILINE)


def run_suite(canary_sh: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["CANARY_SH"] = str(canary_sh)
    return subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", str(TESTS_DIR), "-p", "test_*.py"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(TESTS_DIR),
    )


def planted_copy(name: str, dest_dir: Path) -> Path:
    text = CANARY_SH.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    hits = [i for i, ln in enumerate(lines) if f"# PLANT:{name}" in ln]
    if len(hits) != 1:
        raise SystemExit(f"marker PLANT:{name} occurs {len(hits)} times, need exactly 1")
    i = hits[0]
    indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
    lines[i] = f"{indent}: planted\n"
    dest = dest_dir / "canary.sh"
    dest.write_text("".join(lines), encoding="utf-8")
    dest.chmod(0o755)
    return dest


def ran_count(output: str) -> int:
    m = RAN_RE.search(output)
    return int(m.group(1)) if m else 0


def main() -> int:
    baseline = run_suite(CANARY_SH)
    baseline_out = baseline.stdout + baseline.stderr
    n = ran_count(baseline_out)
    if baseline.returncode != 0 or n <= 0:
        print(f"BASELINE FAILED (exit {baseline.returncode}, ran {n})")
        print(baseline_out[-2000:])
        return 1
    print(f"baseline ok (Ran {n} tests)")
    failed = False
    with tempfile.TemporaryDirectory(prefix="canary-plant-") as tmp:
        for name in MARKERS:
            copy = planted_copy(name, Path(tmp))
            proc = run_suite(copy)
            out = proc.stdout + proc.stderr
            n = ran_count(out)
            if proc.returncode != 0 and n > 0:
                print(f"BITES {name}")
            else:
                print(f"SURVIVED {name} (exit {proc.returncode}, ran {n})")
                failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())