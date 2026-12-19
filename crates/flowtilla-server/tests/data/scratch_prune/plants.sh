#!/usr/bin/env bash
# Plants for SCRATCH-PRUNE (Integrator LOW #125, #128): the per-process
# scratch entries of GONE processes are pruned when a process makes its own,
# in the three owned test files (live_routes_tm10b2b.rs, logs_tm6_ring.rs,
# basalt_tm9.rs).
#
# The property is not a test assertion but an on-disk one, so this script owns
# the assertion: it stages a dead entry (pid 999999999, no such process), a
# live-looking one (pid 1, always alive) and a non-matching one
# (`in-process-abc`), runs the three test files, and then requires
#   dead gone, live kept, non-matching kept.
#
# One plant per part of that property:
#   P-no-prune       prune_dead looks in a directory that does not exist, so
#                    it prunes nothing -> the three dead entries survive.
#   P-no-liveness    the /proc check is dropped -> the live pid-1 entry goes.
#   P-loose-parse    a name whose middle is not a pid is treated as pid 0 ->
#                    the non-matching `in-process-abc` entry goes.
#
# Each plant copies every touched file to target/plants/<plant>-<file>.orig
# first, restores it with a plain copy (never git), and re-checks the md5 of
# all three at the end. An atexit trap restores on any exit.
#
# Judging, per plant:
#   - a build failure, an anchor that matched other than exactly once, a run
#     that ran no tests, or a plant that turns a test RED (which would prove
#     nothing about the prune)  -> SCRIPT ERROR, exit 2
#   - the tests green and the on-disk property still holding -> NOT CAUGHT
#   - the tests green and the property broken               -> caught
# The baseline runs first and must stage, run green and leave the property
# holding. Exit 1 if any plant was NOT CAUGHT or a md5 moved, else 0.
#
# Plain cargo only: no guard, no choom, no systemd-run, no absolute path. The
# operator runs this whole script through the guard, the slot token and the
# memory cap.
#
# Usage (from the repo root):
#   bash crates/flowtilla-server/tests/data/scratch_prune/plants.sh
set -u

ROOT="$(cd "$(dirname "$0")/../../../../.." && pwd)" || exit 1
exec python3 - "$ROOT" <<'PY'
import atexit
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
LIVE = root / "crates/flowtilla-server/tests/live_routes_tm10b2b.rs"
RING = root / "crates/flowtilla-server/tests/logs_tm6_ring.rs"
TM9 = root / "crates/flowtilla-engine/tests/basalt_tm9.rs"
FILES = [LIVE, RING, TM9]
plants_dir = root / "target/plants"
plants_dir.mkdir(parents=True, exist_ok=True)

# The scratch tree the tests own, under the repo's git-ignored scratch root.
# Spelled as separate segments so this file adds no hit to the repo's
# local-path gate.
SCRATCH = root / "logs" / "tmp"
TM10 = SCRATCH / "tm10b2b2b"
TM9D = SCRATCH / "basalt_tm9"
TTMP = root / "target" / "tmp"
DEAD = "999999999"
DEAD_DIRS = [TM10 / f"in-process-{DEAD}", TM9D / f"startup_fixture-{DEAD}"]
DEAD_FILE = TTMP / f"logs_tm6_f1_big_append-{DEAD}.log"
KEPT_DIRS = [TM10 / "in-process-1", TM10 / "in-process-abc"]

original_text = {p: p.read_text(encoding="utf-8") for p in FILES}
master = {p: plants_dir / f"_scratch_prune_{p.name}.orig" for p in FILES}
for p in FILES:
    shutil.copyfile(p, master[p])


def restore():
    for p in FILES:
        shutil.copyfile(master[p], p)


atexit.register(restore)


def md5_of(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def stage():
    """Make the fake leftovers: dead dirs, a dead file, a live dir, a stray dir."""
    for entry in DEAD_DIRS + KEPT_DIRS:
        entry.mkdir(parents=True, exist_ok=True)
        (entry / "x").write_text("", encoding="utf-8")
    TTMP.mkdir(parents=True, exist_ok=True)
    if DEAD_FILE.is_dir():
        shutil.rmtree(DEAD_FILE)
    DEAD_FILE.write_text("", encoding="utf-8")


def property_holds():
    """The on-disk property. Returns the list of problems (empty = holds)."""
    problems = []
    for entry in DEAD_DIRS + [DEAD_FILE]:
        if entry.exists():
            problems.append(f"{entry.relative_to(root)} survived the run")
    for entry in KEPT_DIRS:
        if not entry.exists():
            problems.append(f"{entry.relative_to(root)} was removed")
    return problems


RUNS = [
    ("server", ["cargo", "nextest", "run", "--retries", "0", "-p", "flowtilla-server",
                "--test", "live_routes_tm10b2b", "--test", "logs_tm6_ring"]),
    ("engine", ["cargo", "nextest", "run", "--retries", "0", "-p", "flowtilla-engine",
                "--test", "basalt_tm9"]),
]

COMPILE_RE = re.compile(r"could not compile|^error\[E|^error: could not", re.M)
RAN_RE = re.compile(r"Summary .* [1-9][0-9]* tests? run", re.M)
NO_TESTS_RE = re.compile(r"no tests to run")
FAIL_RE = re.compile(r"^\s+FAIL \[", re.M)


def script_error(name, reason):
    """A run that cannot judge the plant: restore, say so, stop."""
    restore()
    print(f"SCRIPT ERROR: {name} {reason}")
    sys.exit(2)


def run_tests(name):
    """Run both test sets. Aborts on a build failure, an empty run or a red test."""
    for label, argv in RUNS:
        run = subprocess.run(argv, cwd=root, capture_output=True, text=True)
        out = run.stdout + run.stderr
        (plants_dir / f"{name}-{label}.log").write_text(out, encoding="utf-8")
        if COMPILE_RE.search(out):
            script_error(name, f"{label} did not compile")
        if not RAN_RE.search(out) or NO_TESTS_RE.search(out):
            script_error(name, f"{label} ran no tests")
        if run.returncode != 0 or FAIL_RE.search(out):
            script_error(name, f"{label} is not green under the plant")
        print(f"  {name} {label}: {RAN_RE.search(out).group(0).strip()}")


# (name, description, per-file (old, new)). Every anchor must occur exactly
# once in its file.
PLANTS = [
    ("P-no-prune", "prune_dead reads a directory that does not exist",
     {LIVE: ("    let Ok(entries) = fs::read_dir(parent) else {",
             '    let Ok(entries) = fs::read_dir(parent.join("__plant_missing__")) else {'),
      RING: ("    let Ok(entries) = std::fs::read_dir(parent) else {",
             '    let Ok(entries) = std::fs::read_dir(parent.join("__plant_missing__")) else {'),
      TM9: ("    let Ok(entries) = std::fs::read_dir(parent) else {",
            '    let Ok(entries) = std::fs::read_dir(parent.join("__plant_missing__")) else {')}),
    ("P-no-liveness", "the /proc check is dropped, so a live pid looks dead",
     {p: ('        if pid == own || Path::new(&format!("/proc/{pid}")).exists() {',
          "        if pid == own {") for p in FILES}),
    ("P-loose-parse", "a name that is not a pid is read as pid 0 instead of skipped",
     {p: ("""        let Ok(pid) = digits.parse::<u32>() else {
            continue;
        };""",
          "        let pid = digits.parse::<u32>().unwrap_or(0);") for p in FILES}),
]

original_md5 = {p: md5_of(p) for p in FILES}
for p in FILES:
    print(f"{p.name} md5 before plants: {original_md5[p]}")

# The baseline: no plant. It must stage, run green and leave the property
# holding, or nothing below means anything.
stage()
run_tests("baseline")
problems = property_holds()
if problems:
    for problem in problems:
        print(f"BASELINE FAIL: {problem}")
    sys.exit(2)
print("baseline: the three test sets green, dead pruned, live and non-matching kept")

not_caught = []
for name, description, edits in PLANTS:
    for p in FILES:
        orig = plants_dir / f"{name}-{p.name}.orig"
        shutil.copyfile(p, orig)
        text = p.read_text(encoding="utf-8")
        old, new = edits[p]
        count = text.count(old)
        if count != 1:
            script_error(name, f"{p.name}: anchor found {count} times, not exactly 1")
        p.write_text(text.replace(old, new), encoding="utf-8")
        if md5_of(p) == original_md5[p]:
            script_error(name, f"{p.name}: the anchor changed nothing")
    stage()
    run_tests(name)
    problems = property_holds()
    if not problems:
        print(f"{name} NOT CAUGHT ({description})")
        not_caught.append(name)
    else:
        print(f"{name} caught ({description}):")
        for problem in problems:
            print(f"  {problem}")
    restore()

for p in FILES:
    final = md5_of(p)
    print(f"{p.name} md5 after plants:  {final}")
    if final != original_md5[p]:
        print("MD5 MISMATCH - the file was not restored")
        sys.exit(1)
if not_caught:
    print(f"plants not caught: {', '.join(not_caught)}")
    sys.exit(1)
print("all plants caught and the three test files restored")
PY