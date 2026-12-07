#!/usr/bin/env python3
"""Mutation plants for LA2 run 1 (briefs/la2-r1-probe.md step 5).

Each plant is one exact-string edit to the shipped Rust, chosen so a
fake-engine or hand-built case must notice it.  Per plant: keep the target
file's text in memory, apply the plant, run `tools/check.sh --only test` and
capture its exit code, write the original text back from memory (never from
git), and report.

A plant that PASSES (check.sh exits 0) is a hole in the test suite: the script
prints `PASSED (bad)` for it and exits 1.

usage: python3 crates/flowtilla-engine/tests/data/basalt_la2/plants_la2_probe.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
PROBE = ROOT / "crates/flowtilla-engine/src/basalt/probe.rs"

# (name, file, exact text to replace, replacement)
PLANTS = [
    # a. check_gpu accepts a gpu-mode with one card (vision.py:771-772).
    (
        "gpu-mode-accepted-with-one-card",
        PROBE,
        "if cards == Some(1) && !mode_text.is_empty() {",
        "if cards == Some(2) && !mode_text.is_empty() {",
    ),
    # b. engine_flags_of keeps every word, not only the `--` words
    # (config.py:44).
    (
        "flags-keep-value-words",
        PROBE,
        "        .filter(|word| word.starts_with(\"--\"))\n",
        "",
    ),
    # c. model_plan reads the FIRST stdout line instead of the last
    # (vision.py:62).
    ("plan-reads-first-stdout-line", PROBE, ".last()", ".into_iter().next()"),
    # d. the timeout is ignored: the run waits without a deadline
    # (config.py:41, vision.py:57).  It must fail by the tests' elapsed-time
    # assert (the fake sleeps 5 s, the assert says < 3 s), not by hanging.
    (
        "timeout-ignored",
        PROBE,
        "if Instant::now() >= deadline {",
        "if false && Instant::now() >= deadline {",
    ),
    # e. flag_refused matches "unknown argument" without the flag name
    # (vision.py:79).
    (
        "refused-without-the-flag-name",
        PROBE,
        ".is_some_and(|first| run.stderr.contains(&format!(\"unknown argument: {first}\")))",
        ".is_some_and(|_first| run.stderr.contains(\"unknown argument\"))",
    ),
    # f. the post-exit wait has no deadline: recv() waits for the reader
    # thread itself, which the fake's grandchild holds for its whole life.
    # It must fail by the grandchild test's elapsed-time assert (the fake's
    # sleep lasts 30 s, the assert says < 3 s), not by hanging the run.
    (
        "post-exit-read-without-deadline",
        PROBE,
        "pipe.recv_timeout(deadline.saturating_duration_since(Instant::now()))",
        "pipe.recv()",
    ),
]


def run_plant(name: str, path: Path, old: str, new: str) -> int:
    """Plant, run the tests, restore; the tests' exit code comes back."""
    text = path.read_text()
    count = text.count(old)
    if count != 1:
        sys.exit(f"plant {name}: pattern occurs {count} times in {path.name}, must be 1")
    path.write_text(text.replace(old, new))
    try:
        proc = subprocess.run(
            [str(ROOT / "tools/check.sh"), "--only", "test"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode
    finally:
        path.write_text(text)


def main() -> int:
    passed = 0
    for name, path, old, new in PLANTS:
        rc = run_plant(name, path, old, new)
        if rc == 0:
            print(f"PLANT {name}: PASSED (bad)")
            passed += 1
        else:
            print(f"PLANT {name}: FAILED as expected")
    return 1 if passed else 0


if __name__ == "__main__":
    sys.exit(main())
