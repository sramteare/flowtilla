#!/usr/bin/env python3
"""Mutation plants for crates/flowtilla-models/src/byte_tok.rs (LA6 run 1).

For each plant: read byte_tok.rs and keep it in memory, replace one exact
string (assert it occurs exactly once), run `tools/check.sh --only test`,
write the original back from memory, then read logs/check/test.log: the plant
counts as caught only when the named test FAILS; a compile failure prints
BROKEN and exits 1. Exit 1 if any plant passed.

Run from anywhere:
    python3 crates/flowtilla-models/tests/data/byte_tok_la6/plants_la6_byte_tok.py

stdlib only. Never edits anything except byte_tok.rs, and restores it even on
a keyboard interrupt.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
TARGET = REPO / "crates" / "flowtilla-models" / "src" / "byte_tok.rs"
LOG = REPO / "logs" / "check" / "test.log"

# name, old bytes, new bytes, the test that must fail. Each old string must
# occur exactly once.
PLANTS = [
    # (a) the plain-span check drops its inclusive start: a special starting
    # exactly at a span endpoint is no longer skipped.
    (
        "plain_span_start_exclusive",
        b"a <= i && i < b",
        b"a < i && i < b",
        "encode_plain_spans_are_byte_offsets",
    ),
    # (b) specials match without parse_special (the ALWAYS test replaced by
    # true): the parse_special=False path starts parsing specials.
    (
        "specials_without_parse_special",
        b"if parse_special {",
        b"if true {",
        "encode_plain_bytes_and_no_parse",
    ),
    # (c) decode maps id 256 to the second special (off-by-one into SPECIALS).
    (
        "decode_special_off_by_one",
        b"t - 256",
        b"t - 255",
        "decode_specials_and_mix",
    ),
    # (d) the BadOffset check on cuts is removed: a mid-char cut is accepted.
    (
        "cut_offset_check_removed",
        b"if !Self::offset_ok(text, c) {",
        b"if false {",
        "bad_offset_cut_mid_char_and_past_end",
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
    for name, old, new, test_name in PLANTS:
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
        if re.search(
            rf"FAIL \[.*byte_tok_la6 {re.escape(test_name)}$",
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
