#!/usr/bin/env python3
"""Plant bugs in tools/canary/canary.sh, show the tests catching them.

For each marker name in PORTCHECK RAMFLOOR PID RERESERVE RELEASE CLEAR: copy
canary.sh (with canary.json.in next to it) into a temp dir and turn the line
carrying `# PLANT:<name>` into a substitution that keeps the copy valid bash: `pid` drops the pid field from
the reserve body, `release` and `rereserve` assign 500 to the response code
so the call never succeeds, the others become `: planted`. Then run `bash -n`
on the copy and require it passes, run `python3 -m unittest` on test_canary.py
with CANARY_SH pointing at the copy, and require a NON-zero exit AND
`Ran N tests` with N > 0 AND a non-empty set of failed test names that is
smaller than N (a plant that fails every test is a crash). First run the
unmodified script and require exit 0 and N > 0. Print one line per plant
(`BITES <name> (failed: ...)` or `SURVIVED <name> (...)`); exit 1 if any
survived or the baseline failed.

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
MARKERS = [
    "portcheck",
    "ramfloor",
    "pid",
    "rereserve",
    "release",
    "clear",
    "cachedir",
    "reserved",
    "residents",
    "freevram",
    "rebodycard",
    "rebodypid",
    "startwait",
    "tokenizer",
    "pending",
    "releasing",
    "inflight",
    "jobs",
    "argswrite",
]
MARKER_OF = {"rebodycard": "rebody", "rebodypid": "rebody"}
# The test(s) each plant must make fail (a plant may fail more; these must be among them).
EXPECTED = {
    "portcheck": ("test_check_fails_when_port_busy",),
    "ramfloor": ("test_check_fails_ram_below_floor",),
    "pid": ("test_run_reserves_and_renders",),
    "rereserve": ("test_rereserve_after_router_restart",),
    "release": ("test_sigterm_releases",),
    "clear": ("test_waits_for_card_clear",),
    "cachedir": ("test_run_reserves_and_renders",),
    "reserved": ("test_unreserved_card_is_not_released",),
    "residents": ("test_residents_guard_alone",),
    "freevram": ("test_free_vram_guard_alone",),
    "rebodycard": ("test_rereserve_after_router_restart",),
    "rebodypid": ("test_rereserve_after_router_restart",),
    "startwait": ("test_start_default_runner_argv_and_no_wait",),
    "tokenizer": ("test_run_reserves_and_renders",),
    "pending": ("test_sigterm_during_reserve_releases",),
    "releasing": ("test_one_release_when_sigterm_arrives_mid_release",),
    "inflight": ("test_sigterm_mid_release_that_fails_exits_nonzero",),
    "jobs": ("test_sigterm_during_spawn_leaves_no_flowtilla",),
    "argswrite": (
        "test_supervisor_stores_full_args",
        "test_no_arg_restart_reuses_full_args",
    ),
}
RAN_RE = re.compile(r"^Ran (\d+) tests?", re.MULTILINE)
FAILED_RE = re.compile(r"^(?:FAIL|ERROR): (\S+)", re.MULTILINE)
PID_FIELD = r",\"pid\":$$"


def run_suite(canary_sh: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["CANARY_SH"] = str(canary_sh)
    start_sh = canary_sh.parent / "start.sh"
    if start_sh.exists():
        env["START_SH"] = str(start_sh)
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            str(TESTS_DIR),
            "-p",
            "test_*.py",
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(TESTS_DIR),
    )


def planted_copy(name: str, dest_dir: Path) -> Path:
    if name == "tokenizer":
        dest = dest_dir / "canary.sh"
        shutil.copyfile(CANARY_SH, dest)
        dest.chmod(0o755)
        template = (CANARY_SH.parent / "canary.json.in").read_text(encoding="utf-8")
        marker = '      "reasoning-effort": "high",\n'
        if template.count(marker) != 1:
            raise SystemExit(
                "the template must carry exactly one reasoning-effort line"
            )
        planted_template = template.replace(
            marker, marker + '      "tokenizer": "/nowhere",\n'
        )
        (dest_dir / "canary.json.in").write_text(planted_template, encoding="utf-8")
        return dest
    if name == "startwait":
        dest = dest_dir / "canary.sh"
        shutil.copyfile(CANARY_SH, dest)
        dest.chmod(0o755)
        shutil.copyfile(
            CANARY_SH.parent / "canary.json.in", dest_dir / "canary.json.in"
        )
        start = (CANARY_SH.parent / "start.sh").read_text(encoding="utf-8")
        old = "systemd-run --user --collect"
        if start.count(old) != 1:
            raise SystemExit(
                "the default runner line must carry exactly one systemd-run --user --collect"
            )
        planted = dest_dir / "start.sh"
        planted.write_text(
            start.replace(old, "systemd-run --user --wait --collect"), encoding="utf-8"
        )
        planted.chmod(0o755)
        return dest
    if name == "cachedir":
        dest = dest_dir / "canary.sh"
        shutil.copyfile(CANARY_SH, dest)
        dest.chmod(0o755)
        template = (
            (CANARY_SH.parent / "canary.json.in")
            .read_text(encoding="utf-8")
            .splitlines(keepends=True)
        )
        kept = [ln for ln in template if "conversation-cache-dir" not in ln]
        if len(kept) != len(template) - 1:
            raise SystemExit(
                "the template must carry exactly one conversation-cache-dir line"
            )
        (dest_dir / "canary.json.in").write_text("".join(kept), encoding="utf-8")
        return dest
    text = CANARY_SH.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    marker = MARKER_OF.get(name, name)
    hits = [i for i, ln in enumerate(lines) if f"# PLANT:{marker}" in ln]
    if len(hits) != 1:
        raise SystemExit(
            f"marker PLANT:{name} occurs {len(hits)} times, need exactly 1"
        )
    i = hits[0]
    line = lines[i]
    indent = line[: len(line) - len(line.lstrip())]
    if name == "reserved":
        lines[i] = f"{indent}: planted\n"
    elif name == "residents":
        lines[i] = f"{indent}others = []\n"
    elif name == "freevram":
        lines[i] = f"{indent}ok = True\n"
    elif name == "rebodycard":
        if "[$CARD]" not in line:
            raise SystemExit("the PLANT:rebody line has no card field")
        lines[i] = line.replace("[$CARD]", "[$((CARD+1))]", 1)
    elif name == "rebodypid":
        if PID_FIELD not in line:
            raise SystemExit("the PLANT:rebody line has no pid field to drop")
        lines[i] = line.replace(PID_FIELD, "", 1)
    elif name == "pid":
        if PID_FIELD not in line:
            raise SystemExit("the PLANT:pid line has no pid field to drop")
        lines[i] = line.replace(PID_FIELD, "", 1)
    elif name in ("release", "rereserve"):
        var = line.lstrip().split("=", 1)[0]
        if not var.isidentifier():
            raise SystemExit(
                f"cannot find the assignment target on the PLANT:{name} line"
            )
        lines[i] = f"{indent}{var}=500\n"
    elif name == "inflight":
        lines[i] = f"{indent}return 0\n"
    elif name == "argswrite":
        if '"${CANARY_ARGV[@]}"' not in line:
            raise SystemExit("the PLANT:argswrite line has no argv expansion to drop")
        lines[i] = line.replace('"${CANARY_ARGV[@]}"', "", 1)
    else:
        lines[i] = f"{indent}: planted\n"
    dest = dest_dir / "canary.sh"
    dest.write_text("".join(lines), encoding="utf-8")
    dest.chmod(0o755)
    shutil.copyfile(CANARY_SH.parent / "canary.json.in", dest_dir / "canary.json.in")
    return dest


def ran_count(output: str) -> int:
    m = RAN_RE.search(output)
    return int(m.group(1)) if m else 0


def failed_names(output: str) -> list[str]:
    return sorted(set(FAILED_RE.findall(output)))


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
            plant_dir = Path(tmp) / name
            plant_dir.mkdir()
            copy = planted_copy(name, plant_dir)
            syntax = subprocess.run(
                ["bash", "-n", str(copy)], capture_output=True, text=True
            )
            if syntax.returncode != 0:
                print(f"SURVIVED {name} (bash -n failed: {syntax.stderr.strip()})")
                failed = True
                continue
            proc = run_suite(copy)
            out = proc.stdout + proc.stderr
            n = ran_count(out)
            names = failed_names(out)
            if proc.returncode == 0:
                reason = "the suite passed"
            elif n <= 0:
                reason = f"ran {n} tests"
            elif not names:
                reason = "no failed test names in the output"
            elif len(names) >= n:
                reason = f"all {n} tests failed (crash)"
            elif [t for t in EXPECTED.get(name, ()) if t not in names]:
                reason = "the named tests did not fail: " + ", ".join(
                    t for t in EXPECTED.get(name, ()) if t not in names
                )
            else:
                reason = ""
            if reason:
                print(f"SURVIVED {name} ({reason})")
                failed = True
            else:
                print(f"BITES {name} (failed: {', '.join(names)})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
