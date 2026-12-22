#!/usr/bin/env python3
"""Emit Python format(x, ".9g") fixtures for the flowtilla-models crate."""

import argparse
import json
import math
import random
import struct
import sys
from pathlib import Path
import importlib.util as _pin_importlib
sys.dont_write_bytecode = True
_pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
_pin_mod = _pin_importlib.module_from_spec(_pin_spec)
_pin_spec.loader.exec_module(_pin_mod)
_pin_mod.require_pin(__file__)

OUT = (
    Path(__file__).resolve().parent.parent
    / "crates/flowtilla-models/tests/data/pyfmt_g9/cases.json"
)


def bits(x):
    return str(struct.unpack("<Q", struct.pack("<d", x))[0])


def row(x):
    return {"bits": bits(x), "value_repr": repr(x), "g9": format(x, ".9g")}


def hand_picked():
    return [
        -99.99999,
        -100.0,
        100.0,
        99.999999999,
        -0.0,
        0.0,
        1.0,
        5.0,
        -1.0,
        0.1,
        0.0001234567,
        1.234567e-5,
        1e-9,
        -1e-9,
        123456789.0,
        1234567890.0,
        1e20,
        -1e20,
        1.5,
        -0.000123456789,
        2.0**-1074,
        1.7976931348623157e308,
        float("inf"),
        float("-inf"),
        float("nan"),
    ]


def random_mantissas(rng, count):
    return [rng.uniform(-1000.0, 1000.0) for _ in range(count)]


def random_bits(rng, count):
    out = []
    while len(out) < count:
        x = struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]
        if math.isfinite(x):
            out.append(x)
    return out


def generate():
    rng = random.Random(1234)
    rows = [row(x) for x in hand_picked()]
    rows.extend(row(x) for x in random_mantissas(rng, 100))
    rows.extend(row(x) for x in random_bits(rng, 100))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = generate()
    text = json.dumps(rows, indent=2) + "\n"
    if args.check:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
            print(f"{OUT} is out of date", file=sys.stderr)
            return 1
        print(f"{OUT}: up to date ({len(rows)} rows)")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
