#!/usr/bin/env python3
"""Mutation plants for crates/flowtilla-engine/src/mock.rs (LA6 run 2).

For each plant: read mock.rs and keep it in memory, replace one exact string
(assert it occurs exactly once), run `tools/check.sh --only test`, write the
original back from memory, then read logs/check/test.log: the plant counts as
caught only when the named test FAILS; a compile failure prints BROKEN and
exits 1. Exit 1 if any plant passed.

Run from anywhere:
    python3 crates/flowtilla-engine/tests/data/mock_la6/plants_la6_mock.py

stdlib only. Never edits anything except mock.rs, and restores it even on a
keyboard interrupt.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
TARGET = REPO / "crates" / "flowtilla-engine" / "src" / "mock.rs"
LOG = REPO / "logs" / "check" / "test.log"

# name, old bytes, new bytes, the tests of which one must fail. Each old
# string must occur exactly once. The list is for a plant that breaks several
# tests: test runs are fail-fast, so the first broken test cancels the rest
# and only it can show up as FAIL.
PLANTS = [
    # (a) IM_END is not appended: the script ends without the end-of-turn ids,
    # so every test that asserts the trailing 257 breaks.
    (
        "im_end_not_appended",
        b"ids.extend_from_slice(&im_end);",
        b"if im_end.is_empty() { ids.extend_from_slice(&im_end); }",
        [
            "one_script_replays_it_then_im_end",
            "many_scripts_walk_then_repeat_the_last",
            "route_picks_the_script_and_out_of_range_sends_nothing",
            "scripts_tokenize_specials",
        ],
    ),
    # (b) turns are not advanced: every request gets the first script.
    (
        "turns_not_advanced",
        b"log.turns += 1;",
        b"log.turns += 0;",
        ["many_scripts_walk_then_repeat_the_last"],
    ),
    # (c) the semaphore has batch+1 permits: more than `batch` generate at once.
    (
        "semaphore_batch_plus_one",
        b"Semaphore::new(batch)",
        b"Semaphore::new(batch + 1)",
        ["batch_two_caps_concurrency_and_admits_fifo"],
    ),
    # (d) cancel is not checked between tokens: a cancelled stream keeps
    # sending. Both loop checks go: the pre-delay one and the send-boundary one.
    (
        "no_cancel_check_between_tokens",
        b"""        for &token in script.iter().take(max_new) {
            if state.cancelled() {
                return;
            }
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            // The send stands where Python's `yield` does: a cancel that lands
            // during the delay must stop the stream before the token goes out,
            // as it would before the generator's next step.
            if state.cancelled() {
                return;
            }
            if tx.send(token).await.is_err() {
                return;
            }
        }""",
        b"""        for &token in script.iter().take(max_new) {
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            if tx.send(token).await.is_err() {
                return;
            }
        }""",
        ["cancel_stops_the_stream"],
    ),
]


def run_step4() -> int:
    """The step-4 test command of the brief, from the repo root."""
    proc = subprocess.run(
        ["tools/check.sh", "--only", "test"],
        cwd=REPO,
        check=False,
    )
    return proc.returncode


def main() -> int:
    original = TARGET.read_bytes()
    bad = 0
    for name, old, new, test_names in PLANTS:
        count = original.count(old)
        if count != 1:
            print(f"PLANT {name}: NOT PLANTED (pattern occurs {count} times)",
                  file=sys.stderr)
            return 2
        try:
            TARGET.write_bytes(original.replace(old, new, 1))
            run_step4()
            log = LOG.read_text(errors="replace")
        finally:
            TARGET.write_bytes(original)
        if "could not compile" in log or "error[E" in log:
            print(f"PLANT {name}: BROKEN", file=sys.stderr)
            return 1
        tests = "|".join(re.escape(t) for t in test_names)
        if re.search(
            rf"FAIL \[.*mock_la6 (?:{tests})$",
            log,
            re.MULTILINE,
        ):
            print(f"PLANT {name}: FAILED as expected")
        else:
            print(f"PLANT {name}: PASSED (bad)")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
