#!/usr/bin/env bash
# Plants for the TM7 hardware-sampler tests (lane E).
#
# One plant per assertion the tests make: each breaks one piece of
# src/telemetry/hw.rs, runs `cargo nextest run --retries 0 -p flowtilla-server
# --test hw_tm7` (plain cargo - this script is run through the run guard, the
# test-slot token and the memory cap by the operator, never from inside), and
# must see a named test FAIL. Every plant copies the file to
# target/plants/<name>.orig first and restores it from that copy; the md5 of
# the file is checked at the end, and an atexit trap restores it on any exit.
# Git is never used to undo a plant.
#
# Judging (the one rule, applied to every plant by judge() below):
#   - build failed, or a replacement that changed nothing or matched other
#     than exactly once, or zero tests run, or a nonzero exit with no named
#     FAIL line  -> SCRIPT ERROR, exit 2 (never "caught")
#   - exit 0     -> "<plant> NOT CAUGHT"
#   - else       -> caught, printing the FAIL lines
# The baseline runs first and must run > 0 tests, all passing.
# Exit 1 if any plant was NOT CAUGHT, exit 0 if all were caught.
#
# Usage (from the repo root, through the guard + slot + cap):
#   bash crates/flowtilla-server/tests/data/hw_tm7/plants.sh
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
src = root / "crates/flowtilla-server/src/telemetry/hw.rs"
plants_dir = root / "target/plants"
plants_dir.mkdir(parents=True, exist_ok=True)

# The pristine text, kept so the atexit trap can restore on any exit.
original_text = src.read_text(encoding="utf-8")
master = plants_dir / "_master.orig"
shutil.copyfile(src, master)


def restore():
    src.write_text(original_text, encoding="utf-8")


atexit.register(restore)

# (name, description, old, new) - old must occur exactly once in the file.
PLANTS = [
    ("P-roll", "the history bound is 61, so the ring never rolls at 60",
     "pub const HISTORY: usize = 60;",
     "pub const HISTORY: usize = 61;"),
    ("P-r2", "_r2 rounds half away from zero (the naive (v*100).round()/100)",
     'format!("{x:.2}").parse::<f64>().unwrap_or(x)',
     "(x * 100.0).round() / 100.0"),
    ("P-none", "a card that could not be read reports 0 instead of None",
     "        .map(|g| CardStats {\n            index: Some(g.index),\n            ..Default::default()\n        })",
     "        .map(|g| CardStats {\n            index: Some(g.index),\n            util: Some(0),\n            ..Default::default()\n        })"),
    # settle_cards owns the delivered read's arms now; making its Unsupported
    # arm fatal is the same regression the recv_timeout branch's arm carried
    # before the two card-read matches were folded into the helper.
    ("P-nonvml", "an Err(Unsupported) card read kills the sampler instead of yielding no cards",
     "        Err(HwError::Unsupported) => Vec::new(),",
     '        Err(HwError::Unsupported) => panic!("planted: Unsupported is fatal"),'),
    # Run the card read inline on the sampler thread instead of on the helper:
    # spawn_read is then never called (a dead-code warning, not an error).
    ("P-thread", "the card read runs on the sampler thread, no helper",
     "match spawn_read(&hw, &indices) {",
     "match { let (tx, rx) = mpsc::channel(); let _ = tx.send(hw.card_stats(&indices)); Some(rx) } {"),
    ("P-deadline", "the sampler waits for the read without a deadline",
     "Some(rx) => match rx.recv_timeout(deadline) {",
     "Some(rx) => match rx.recv_timeout(Duration::from_secs(3600)) {"),
    ("P-second", "the outstanding-read guard is gone, so a second read starts",
     "} else if let Some(rx) = read_rx.take() {",
     "} else if let Some(rx) = read_rx.take().filter(|_| false) {"),
    ("P-order", "now emits disk_hist before disk_read_mb (the key order breaks)",
     "    now.insert(\"disk_read_mb\".to_owned(), disk_read_mb);\n"
     "    now.insert(\"disk_hist\".to_owned(), Value::Array(state.disk_ring.clone()));",
     "    now.insert(\"disk_hist\".to_owned(), Value::Array(state.disk_ring.clone()));\n"
     "    now.insert(\"disk_read_mb\".to_owned(), disk_read_mb);"),
    ("P-stop", "stop() drops the handle without joining, so the thread is detached",
     "let _ = join.join();",
     "let _ = join;"),
    # The static read back inline on the sampler thread, with no deadline: a
    # hung NVML blocks the sampler before its first tick, so stop() never
    # returns. The result is adopted as before, so only the deadline is gone.
    ("P-static", "card_static runs on the sampler thread, no deadline",
     "let mut static_rx: Option<mpsc::Receiver<Result<StaticInfo, HwError>>> = spawn_static_read(&hw, &indices);",
     "let mut static_rx: Option<mpsc::Receiver<Result<StaticInfo, HwError>>> = None;\n"
     "    static_arc = Arc::new(match hw.card_static(&indices) {\n"
     "        Ok(info) => info,\n"
     "        Err(HwError::Unsupported | HwError::Failed(_)) => static_fallback(&host_root),\n"
     "    });"),
    # A clone of the read's sender is leaked, so it outlives a panicking helper
    # thread: the sampler never sees Disconnected and the outstanding read
    # never clears.
    ("P-panic", "a clone of the read's sender is kept alive, so a panicking read is never seen as Disconnected",
     "let (result_tx, result_rx) = mpsc::channel();",
     "let (result_tx, result_rx) = mpsc::channel();\n    std::mem::forget(result_tx.clone());"),
    # The same for the static read: a clone of its sender is kept alive for the
    # loop, so a panicking card_static is never seen as Disconnected and every
    # tick waits out the deadline instead of reading cards.
    ("P-static-panic", "a clone of the static read's sender is kept alive, so a panicking static read is never seen as Disconnected",
     "let (static_tx, static_rx) = mpsc::channel();",
     "let (static_tx, static_rx) = mpsc::channel();\n    std::mem::forget(static_tx.clone());"),
    # The hub latches the static block from the first sample only, so a static
    # read that arrives after its deadline never reaches the view.
    ("P-latch", "the static block is latched from the first sample only",
     "if self.static_value.as_ref() != Some(&static_now) {",
     "if self.static_value.is_none() {"),
]

COMPILE_RE = re.compile(r"could not compile|^error\[E|^error: could not", re.M)
RAN_RE = re.compile(r"Summary .* [1-9][0-9]* tests? run", re.M)
NO_TESTS_RE = re.compile(r"no tests to run")
FAIL_RE = re.compile(r"^\s+FAIL \[", re.M)
FAIL_LINE_RE = re.compile(r"^\s+FAIL \[.*$", re.M)

not_caught = []


def md5_of(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def script_error(name, reason):
    """A run that cannot judge the plant: restore, say so, stop."""
    restore()
    print(f"SCRIPT ERROR: {name} {reason}")
    sys.exit(2)


def run_tests():
    run = subprocess.run(
        ["cargo", "nextest", "run", "--retries", "0",
         "-p", "flowtilla-server", "--test", "hw_tm7"],
        cwd=root, capture_output=True, text=True,
    )
    return run.returncode, run.stdout + run.stderr


def judge(name, log, code):
    """The one judging rule. Returns True when the plant was caught."""
    if COMPILE_RE.search(log):
        script_error(name, "did not compile")
    if not RAN_RE.search(log) or NO_TESTS_RE.search(log):
        script_error(name, "ran no tests")
    if code == 0:
        print(f"{name} NOT CAUGHT")
        not_caught.append(name)
        return False
    fails = FAIL_LINE_RE.findall(log)
    if not fails:
        script_error(name, "failed with no named test")
    print(f"{name} caught by:")
    for line in sorted(set(fails)):
        print(line)
    return True


original_md5 = md5_of(src)
print(f"hw.rs md5 before plants: {original_md5}")

# The baseline runs first: no plant, and it must run tests that all pass.
base_code, base_log = run_tests()
(plants_dir / "baseline.log").write_text(base_log, encoding="utf-8")
if COMPILE_RE.search(base_log):
    print("SCRIPT ERROR: baseline did not compile")
    sys.exit(2)
if not RAN_RE.search(base_log) or NO_TESTS_RE.search(base_log):
    print("SCRIPT ERROR: baseline ran no tests")
    sys.exit(2)
if base_code != 0 or FAIL_RE.search(base_log):
    print("SCRIPT ERROR: baseline is not green")
    sys.exit(2)
print(f"baseline: {RAN_RE.search(base_log).group(0).strip()}, no failures")

for name, description, old, new in PLANTS:
    orig = plants_dir / f"{name}.orig"
    shutil.copyfile(src, orig)
    text = src.read_text(encoding="utf-8")
    count = text.count(old)
    if count != 1:
        script_error(name, f"anchor found {count} times, not exactly 1")
    src.write_text(text.replace(old, new), encoding="utf-8")
    if md5_of(src) == original_md5:
        script_error(name, "anchor changed nothing (md5 unchanged)")
    code, log = run_tests()
    (plants_dir / f"{name}.log").write_text(log, encoding="utf-8")
    judge(name, log, code)
    shutil.copyfile(orig, src)  # restore from the copy, never from git

final_md5 = md5_of(src)
print(f"hw.rs md5 after plants:  {final_md5}")
if final_md5 != original_md5:
    print("MD5 MISMATCH - the file was not restored")
    sys.exit(1)
if not_caught:
    print(f"plants not caught: {', '.join(not_caught)}")
    sys.exit(1)
print("all plants caught and hw.rs restored")
PY