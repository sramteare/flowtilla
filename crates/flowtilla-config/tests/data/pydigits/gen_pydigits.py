#!/usr/bin/env python3
"""The PYDIGITS golden: a real Python's own `str.isdigit()` and `int()` over
every code point and over hand-chosen strings.

Run it with a real Python (the reference venv's, per the repo rules):

    BASALT_REF=<tree> $BASALT_REF/.venv/bin/python -I gen_pydigits.py
    BASALT_REF=<tree> $BASALT_REF/.venv/bin/python -I gen_pydigits.py --check

`BASALT_REF` must name the reference tree; the script only needs a Python, but
it takes the tree the way every generator in this repo takes it and exits with
a message when the variable is unset. A plain run writes `golden.json` next to
this script and prints the module's two const tables; `--check` compares the
golden byte for byte and changes nothing.

`golden.json` carries:

  - `python_version`: `sys.version` as produced;
  - `isdigit_ranges`: sorted inclusive [start, end] code point ranges of the
    code points whose `chr(cp).isdigit()` is true;
  - `decimal_zero_cps`: the code points whose `int(chr(cp))` is 0 that start a
    run of ten; the generator asserts the next nine code points have values
    1..9, so every run is exactly ten;
  - `strings`: the hand-chosen cases below with Python's own `isdigit` and
    `int` (the exact integer as a decimal STRING, `null` where `int` raises).

The printed tables are decimal literals with `_` separators (the structural
test in `tests/pydigits.rs` parses them out of the module source) and are
pasted into
`crates/flowtilla-config/src/pydigits.rs` under their doc comments; never edit
the tables by hand.
"""

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden.json"

# The hand-chosen strings (at least 40): the empty string, ASCII digits, the
# lookalikes Python refuses (space, sign, underscore, letter, fraction,
# separator), the cross-script mixes, the Digit-but-not-Decimal characters,
# the u128 boundary values and numbers above it.
U128_MAX = 2**128 - 1
CASES = [
    "",
    "0",
    "00",
    "007",
    "12",
    "1 2",
    " 12",
    "1_0",
    "-5",
    "+5",
    "٣٤",
    "１２３",
    "1٣",
    "²",
    "①",
    "12²",
    "1234567890123456789012345678901234567890",
    "٠٠٠٠٠",
    str(U128_MAX),
    str(U128_MAX + 1),
    str(U128_MAX - 1),
    "٩" * 140,
    "9" * 38,
    "9" * 39,
    "0" * 40,
    "1",
    "٠",
    "٣٤٥",
    "１2",
    "٣4",
    "১২৩",
    "۱۲۳",
    "๑๒๓",
    "①②",
    "²³",
    "𝟏𝟐𝟑",
    "𝟘𝟟",
    "0٠",
    " ٣٤",
    "٣٤ ",
    "+٣٤",
    "1\t2",
    "1e5",
    "½",
    "٣٫٤",
    "5",
]


def require_ref():
    if not os.environ.get("BASALT_REF"):
        sys.exit("BASALT_REF must name the reference tree (the generator only needs a Python)")


def scan():
    """One pass over the plane: the isdigit ranges, the decimal zeros and the
    Digit-but-not-Decimal code points, each straight from Python."""
    ranges = []
    zeros = []
    ndd_cps = []
    start = None
    prev = None
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        char = chr(cp)
        is_digit = char.isdigit()
        value = None
        if is_digit:
            try:
                value = int(char)
            except ValueError:
                value = None
        if is_digit:
            if start is None:
                start = cp
            prev = cp
        elif start is not None:
            ranges.append([start, prev])
            start = None
        if value == 0:
            zeros.append(cp)
        if is_digit and value is None:
            ndd_cps.append(cp)
    if start is not None:
        ranges.append([start, prev])
    return ranges, zeros, ndd_cps


def check_runs(zeros):
    """Every decimal run is exactly ten: the next nine code points after a zero
    hold the values 1..9, and the run's own values are 0..9."""
    for zero in zeros:
        assert int(chr(zero)) == 0
        for step in range(1, 10):
            nxt = zero + step
            assert nxt < 0x110000 and not (0xD800 <= nxt <= 0xDFFF)
            assert int(chr(nxt)) == step, (hex(zero), step)


def ndd_ranges(ndd_cps):
    """The Digit-but-not-Decimal code points as sorted [start, end] ranges."""
    ranges = []
    for cp in ndd_cps:
        if ranges and cp == ranges[-1][1] + 1:
            ranges[-1][1] = cp
        else:
            ranges.append([cp, cp])
    return ranges


def case(s):
    """One string case with Python's own answers: `int` is the exact integer
    as a decimal string, `null` where `int` raises."""
    try:
        value = str(int(s))
    except ValueError:
        value = None
    return {"s": s, "isdigit": s.isdigit(), "int": value}


def build():
    ranges, zeros, ndd_cps = scan()
    check_runs(zeros)
    strings = [case(s) for s in CASES]
    assert len(strings) >= 40, "the case list must carry at least 40 strings"
    assert any(
        c["isdigit"] and c["int"] is not None and int(c["int"]) > U128_MAX for c in strings
    ), "the cases must carry a value above u128::MAX"
    assert any(
        c["isdigit"] and c["int"] is None for c in strings
    ), "the cases must carry a Digit-but-not-Decimal string"
    golden = {
        "python_version": sys.version,
        "isdigit_ranges": ranges,
        "decimal_zero_cps": zeros,
        "strings": strings,
    }
    text = json.dumps(golden, indent=2, ensure_ascii=False) + "\n"
    return text, zeros, ndd_ranges(ndd_cps)


def print_tables(zeros, ranges):
    """The module's two const tables: decimal literals with `_` separators
    (clippy's unreadable_literal wants them on the long code points), one
    entry per line."""
    header = (
        "// Generated by tests/data/pydigits/gen_pydigits.py from Python "
        + sys.version
        + "; paste under the doc comments, never hand-edit."
    )
    print(header)
    print("const DECIMAL_ZERO_CPS: [u32; %d] = [" % len(zeros))
    for zero in zeros:
        print("    %s," % format(zero, "_"))
    print("];")
    print()
    print("const DIGIT_NOT_DECIMAL_RANGES: [(u32, u32); %d] = [" % len(ranges))
    for start, end in ranges:
        print("    (%s, %s)," % (format(start, "_"), format(end, "_")))
    print("];")


def main():
    require_ref()
    text, zeros, ranges = build()
    if "--check" in sys.argv[1:]:
        current = GOLDEN.read_bytes()
        if current == text.encode("utf-8"):
            print("golden.json matches")
            return 0
        print("golden.json DIFFERS; regenerate with a plain run")
        return 1
    GOLDEN.write_text(text, encoding="utf-8")
    print_tables(zeros, ranges)
    return 0


if __name__ == "__main__":
    sys.exit(main())