#!/usr/bin/env python3
"""Mutation plants for crates/flowtilla-models/src/bpe.rs (LA5 run 1).

For each plant: read bpe.rs and keep it in memory, replace one exact string
(assert it occurs exactly once), run the step-4 command of the brief with
FLOWTILLA_QWEN4_PACK set, capture the exit code, write the original back from
memory, and print PLANT <name>: FAILED as expected (the corpus caught the
plant) or PLANT <name>: PASSED (bad) (it did not). Exit 1 if any plant passed.

Run from anywhere with the pack env var set:
    FLOWTILLA_QWEN4_PACK=... python3 crates/flowtilla-models/tests/data/qwen4/plants_la5_bpe.py

stdlib only. Never edits anything except bpe.rs, and restores it even on a
keyboard interrupt.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
TARGET = REPO / "crates" / "flowtilla-models" / "src" / "bpe.rs"

# name, old bytes, new bytes. Each old string must occur exactly once.
PLANTS = [
    # (a) the short-word _bpe picks the rightmost pair on ties.
    (
        "rightmost_pair_on_tie",
        b"rank < best_rank(best)",
        b"rank <= best_rank(best)",
    ),
    # (b) the ignore_merges whole-token lookup is skipped.
    (
        "ignore_merges_skipped",
        b"if self.ignore_merges {",
        b"if false {",
    ),
    # (c) the plain-span skip of special matches is removed.
    (
        "plain_span_skip_removed",
        b"span_starts[j] <= start",
        b"false",
    ),
    # (d) cuts are ignored: _encode_run encodes the whole run at once.
    (
        "cuts_ignored",
        b"Self::cut_start(cuts, a)..Self::cut_end(cuts, b)",
        b"0..0",
    ),
    # (e) type-3 literals match without parse_special.
    (
        "type3_without_parse_special",
        b"if parse_special {",
        b"if true {",
    ),
    # (f) bpe_heap's tie-break on position is inverted: on equal rank the
    # later position wins (the heap ordering key built in heap_key).
    (
        "heap_position_tie_inverted",
        b"Reverse((rank, pos, left, right))",
        b"Reverse((rank, usize::MAX - pos, left, right))",
    ),
    # (g) the BadOffset check on cuts is removed.
    (
        "cut_offset_check_removed",
        b"if !Self::offset_ok(text, c) {",
        b"if false {",
    ),
]


def run_step4() -> int:
    """The step-4 command of the brief, from the repo root."""
    proc = subprocess.run(
        ["tools/check.sh", "--only", "test"],
        cwd=REPO,
        check=False,
    )
    return proc.returncode


def main() -> int:
    if not os.environ.get("FLOWTILLA_QWEN4_PACK"):
        print("FLOWTILLA_QWEN4_PACK is not set; the corpus tests would skip, "
              "so a plant could never be caught.", file=sys.stderr)
        return 2
    original = TARGET.read_bytes()
    bad = 0
    for name, old, new in PLANTS:
        count = original.count(old)
        if count != 1:
            print(f"PLANT {name}: NOT PLANTED (pattern occurs {count} times)",
                  file=sys.stderr)
            return 2
        try:
            TARGET.write_bytes(original.replace(old, new, 1))
            rc = run_step4()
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
