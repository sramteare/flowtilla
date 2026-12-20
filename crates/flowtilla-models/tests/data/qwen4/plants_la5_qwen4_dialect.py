#!/usr/bin/env python3
"""Mutation plants for crates/flowtilla-families/src/qwen4/dialect.rs (LA5 run 7).

For each plant: read qwen4_dialect.rs and keep it in memory, replace one
exact string (it must occur exactly once), check it still compiles, run
`tools/check.sh --only test`, capture the exit code, write the original
back from memory, and print PLANT <name>: FAILED as expected (a test
failed, the plant is caught) or PLANT <name>: PASSED (bad) (it did not).
A plant that fails to compile prints PLANT <name>: BROKEN and the run
exits 1. Exit 1 if any plant passed.

Plants (from the run brief):
  (a) the escaped-form replacement is skipped,
  (b) the map keys are not converted,
  (c) trim_newlines = true,
  (d) feed returns the inner events without event_text,
  (e) medium maps to medium.

Run from anywhere:
    python3 crates/flowtilla-models/tests/data/qwen4/plants_la5_qwen4_dialect.py

stdlib only. Never edits anything except qwen4_dialect.rs, and restores it
even on a keyboard interrupt.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
TARGET = REPO / "crates" / "flowtilla-families" / "src" / "qwen4" / "dialect.rs"

# name, list of (old bytes, new bytes). Each old string must occur exactly
# once in the pristine file.
PLANTS = [
    # (a) the escaped-form replacement is skipped: the `\udb83\ude08` spelling
    # of a mark stays text, so the fn._as_text records and the sessions whose
    # text holds an escaped mark mismatch.
    (
        "escaped_form_skipped",
        [(b"if v.contains(escaped.as_str()) {", b"if false && v.contains(escaped.as_str()) {")],
    ),
    # (b) the map keys are not converted: fn._as_text#9's key with a mark in
    # it stays raw.
    (
        "map_keys_not_converted",
        [(b"out.insert(as_text_str(k), as_text(x));", b"out.insert(k.clone(), as_text(x));")],
    ),
    # (c) trim_newlines = true: the newlines after the thinking's end and a
    # call are dropped although the dialect takes the text as written, so the
    # Qwen4Parser sessions that hold them mismatch.
    (
        "trim_newlines_enabled",
        [(b"trim_newlines: false,", b"trim_newlines: true,")],
    ),
    # (d) feed returns the inner events without event_text: the reasoning
    # text that holds a call token keeps the mark instead of the tag's text.
    (
        "feed_without_event_text",
        [(b"self.inner.feed(delta, final_).into_iter().map(event_text).collect()",
          b"self.inner.feed(delta, final_)")],
    ),
    # (e) medium maps to medium: the encoder default mapping is lost, and
    # fn.effort_level#4 mismatches.
    (
        "medium_maps_to_medium",
        [(b'"high" | "medium" => "high",', b'"high" => "high", "medium" => "medium",')],
    ),
]


def compile_ok() -> bool:
    proc = subprocess.run(
        ["cargo", "check", "-p", "flowtilla-families", "--all-targets", "--quiet"],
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
