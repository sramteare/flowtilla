#!/usr/bin/env python3
"""Emit repr()/format(x, "g") fixtures for the basalt-pyfmt crate.

Usage:
    python3 -I tools/pyfmt_fixtures.py > crates/basalt-pyfmt/tests/fixtures.json

Each entry is {"bits": "<u64 bit pattern as decimal>", "repr": ..., "g": ...}.
"""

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

INF = math.inf
NAN = math.nan


def bits(x):
    return str(struct.unpack("<Q", struct.pack("<d", x))[0])


def row(x):
    return {"bits": bits(x), "repr": repr(x), "g": format(x, "g")}


def hand_picked():
    xs = [
        0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 2.5, 1.0 / 3.0, 0.1, 0.2 + 0.1,
        1e-4, 1e-5, 9.999999e-5, 1.0000001e-4, 1e15, 1e16,
        9999999999999998.0, 1.0000000000000002e16, 1e22, 5e-324,
        1.7976931348623157e308, INF, -INF, NAN,
        123456.5, 999999.5, 1234567.0, 12345678.0, 123456789.0,
        1234567890123456.0, 12345678901234567.0, 100000.0, 1000000.0,
        math.nextafter(1e-4, 0.0), math.nextafter(1e-4, INF),
        math.nextafter(1e16, 0.0), math.nextafter(1e16, INF),
        math.nextafter(1e6, 0.0), math.nextafter(1e6, INF),
        math.nextafter(0.0, INF), math.nextafter(1.0, 0.0),
        2.0 ** 53, 2.0 ** 53 + 2.0, 2.0 ** -53, 1e-300, 1e300,
        0.3, 0.7, 3.0, 30.0, 300.0, 3000.0, 30000.0, 300000.0,
    ]
    for k in range(-25, 26):
        xs.append(10.0 ** k)
    for k in (-25, -5, 5, 6, 15, 16, 22):
        xs.append(math.nextafter(10.0 ** k, INF))
        xs.append(math.nextafter(10.0 ** k, 0.0))
    return xs


def random_mantissas(rng, count):
    out = []
    for _ in range(count):
        exp = rng.randint(-300, 300)
        sign = rng.choice((1.0, -1.0))
        mag = rng.uniform(1e-3, 1e3)
        out.append(sign * mag * (10.0 ** exp))
    return out


def random_bits(rng, count):
    out = []
    for _ in range(count):
        out.append(struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0])
    return out


def main():
    rng = random.Random(1234)
    rows = [row(x) for x in hand_picked()]
    rows += [row(x) for x in random_mantissas(rng, 400)]
    rows += [row(x) for x in random_bits(rng, 60)]
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
