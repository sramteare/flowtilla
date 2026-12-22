#!/usr/bin/env python3
"""Golden fixtures: Basalt v0.10.0's restart seed of the request counter.

`ServiceCore.load_totals` sets `requests_done` from the saved totals file, and each finished request
does `requests_done += 1` (serve/service_finish.py, row id `r_{requests_done:04d}`) then
`_save_totals`. The real `load_totals` and `_save_totals` run here on a minimal stand-in object (the
attributes those two methods read); the two finishes do exactly service_finish.py's
`account.requests_done += 1` and `account.totals[key] += add`.

The Python reference tree comes from the environment: `$BASALT_REF` must name the Basalt v0.10.0 @
a4cfc94f7 checkout (the one with `.venv/bin/python`).

Usage:
    $BASALT_REF/.venv/bin/python -I tools/totals_seed_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file on disk (exit 1 naming the
differing file); regenerate, never edit by hand.
"""

import argparse
import json
import os
import shutil
import threading
import types
from pathlib import Path
import sys
import importlib.util as _pin_importlib
sys.dont_write_bytecode = True
_pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
_pin_mod = _pin_importlib.module_from_spec(_pin_spec)
_pin_spec.loader.exec_module(_pin_mod)
_pin_mod.require_pin(__file__)

REFERENCE = "BASALT_REF"
sys.path.insert(0, os.environ[REFERENCE])

from serve.service_core import ServiceCore  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-server/tests/data/totals_seed/cases.json"
SCRATCH = REPO / "logs/tmp/totals_seed_fixtures"
NOW = 1797900000
HEADER = {
    "source": "Basalt v0.10.0 @ a4cfc94f7, serve/service_core.py ServiceCore.load_totals / _save_totals, serve/service_finish.py",
    "command": "$BASALT_REF/.venv/bin/python -I tools/totals_seed_fixtures.py",
    "now": NOW,
}
ADDS = [
    {"prompt": 100, "reused": 0, "written": 5, "prompt_ms": 1.0, "decode_ms": 2.0},
    {"prompt": 300, "reused": 40, "written": 7, "prompt_ms": 0.5, "decode_ms": 4.25},
]
SAVED = [
    ("no_file", None),
    ("seven", {"since": 1765411200, "requests": 7, "prompt": 1000, "reused": 10, "written": 50,
               "prompt_ms": 1.5, "decode_ms": 2.5}),
    ("after_a_checkpoint", {"since": 1766331600, "requests": 2139, "prompt": 222201423, "reused": 9,
                            "written": 1819632, "prompt_ms": 10.0, "decode_ms": 7676320.0}),
    ("zero", {"since": 1765411200, "requests": 0, "prompt": 0, "reused": 0, "written": 0,
              "prompt_ms": 0.0, "decode_ms": 0.0}),
]


def stand_in(path):
    return types.SimpleNamespace(
        totals_path=str(path), status_lock=threading.Lock(), totals_since=float(NOW), requests_done=0,
        totals={"prompt": 0, "reused": 0, "written": 0, "prompt_ms": 0.0, "decode_ms": 0.0},
        cost_input_per_million=0.0, cost_output_per_million=0.0,
        cost_cache_write_per_million=None, cost_cache_hit_per_million=None, _totals_broken=False)


def run_case(name, saved):
    path = SCRATCH / f"{name}.totals.json"
    if saved is not None:
        path.write_text(json.dumps(saved))
    svc = stand_in(path)
    ServiceCore.load_totals(svc, None)
    loaded = svc.requests_done
    ids = []
    for add in ADDS:
        svc.requests_done += 1
        for key, value in add.items():
            svc.totals[key] += value
        ids.append(f"r_{svc.requests_done:04d}")
        ServiceCore._save_totals(svc)
    return {"name": name, "saved": saved, "loaded_requests_done": loaded, "adds": ADDS, "ids": ids,
            "file_after": json.loads(path.read_text())}


def build_cases():
    shutil.rmtree(SCRATCH, ignore_errors=True)
    SCRATCH.mkdir(parents=True)
    try:
        return [run_case(name, saved) for name, saved in SAVED]
    finally:
        shutil.rmtree(SCRATCH, ignore_errors=True)


def render(cases):
    return json.dumps({"header": HEADER, "cases": cases}, indent=1, sort_keys=True) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = render(build_cases())
    if args.check:
        if not OUT.exists() or OUT.read_text() != text:
            print(f"differs: {OUT.relative_to(REPO)}")
            sys.exit(1)
        print(f"match: {OUT.relative_to(REPO)}")
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(text)
        print(f"wrote {OUT.relative_to(REPO)}")
    sys.exit(0)


if __name__ == "__main__":
    main()
