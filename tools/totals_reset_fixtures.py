#!/usr/bin/env python3
"""Golden fixtures: Basalt v0.10.0's start-up totals reset (`--totals-reset`).

Per model, as serve/server.py runs it: `totals_path_of` (then `totals_path_for_model` with several
models), `totals_reset_file` when the switch is on (its start-up line when it moved a file), then
`ServiceCore.load_totals` on a minimal stand-in object. The real functions run on scratch files;
every path is recorded relative to the case's own directory.

The Python reference tree comes from the environment: `$BASALT_REF` must name the Basalt v0.10.0 @
a4cfc94f7 checkout (the one with `.venv/bin/python`).

Usage:
    $BASALT_REF/.venv/bin/python -I tools/totals_reset_fixtures.py [--check]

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
from serve.totals import totals_path_for_model, totals_path_of, totals_reset_file  # noqa: E402
from serve.util.console import tagged  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-server/tests/data/totals_reset/cases.json"
SCRATCH = REPO / "logs/tmp/totals_reset_fixtures"
NOW = 1797900000
HEADER = {
    "source": "Basalt v0.10.0 @ a4cfc94f7, serve/server.py start-up order over serve/totals.py totals_path_of / totals_path_for_model / totals_reset_file and serve/service_core.py ServiceCore.load_totals",
    "command": "$BASALT_REF/.venv/bin/python -I tools/totals_reset_fixtures.py",
    "now": NOW,
}
SAVED = {"since": 1765411200, "requests": 7, "prompt": 1000, "reused": 10, "written": 50,
         "prompt_ms": 1.5, "decode_ms": 2.5}
OLD_PREV = {"since": 1700000000, "requests": 99, "prompt": 5, "reused": 0, "written": 1,
            "prompt_ms": 0.5, "decode_ms": 0.5}
CASES = [
    ("saved_one_model", "", "conf/config.json", ["A"], True, {"conf/config.totals.json": SAVED}),
    ("no_file", "", "conf/config.json", ["A"], True, {}),
    ("old_prev_replaced", "", "conf/config.json", ["A"], True,
     {"conf/config.totals.json": SAVED, "conf/config.totals.prev.json": OLD_PREV}),
    ("named_without_suffix", "keep/lifetime", "conf/config.json", ["A"], True, {"keep/lifetime": SAVED}),
    ("several_models", "keep/lifetime.json", "conf/config.json", ["A", "B"], True, {"keep/lifetime.a.json": SAVED}),
    ("switch_off_keeps", "", "conf/config.json", ["A"], False, {"conf/config.totals.json": SAVED}),
]


def stand_in(path):
    return types.SimpleNamespace(
        totals_path=path, status_lock=threading.Lock(), totals_since=float(NOW), requests_done=0,
        totals={"prompt": 0, "reused": 0, "written": 0, "prompt_ms": 0.0, "decode_ms": 0.0},
        cost_input_per_million=0.0, cost_output_per_million=0.0,
        cost_cache_write_per_million=None, cost_cache_hit_per_million=None, _totals_broken=False)


def rel(case_dir, path):
    return None if path is None else os.path.relpath(str(path), str(case_dir))


def files_of(case_dir):
    found = {}
    for path in sorted(case_dir.rglob("*")):
        if path.is_file():
            found[rel(case_dir, path)] = json.loads(path.read_text())
    return found


def run_case(name, given, config, models, reset, files_before):
    case_dir = SCRATCH / name
    case_dir.mkdir(parents=True)
    for relative, content in files_before.items():
        target = case_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(content))
    given_arg = given if given.lower() in ("", "none", "off") else str(case_dir / given)
    config_arg = None if config is None else str(case_dir / config)
    multi = len(models) > 1
    results = {}
    for model in models:
        tp = totals_path_of(given_arg, config_arg)
        if tp and multi:
            tp = totals_path_for_model(tp, model)
        prev = None
        line = None
        text = None
        loaded = {"requests_done": 0, "since": NOW}
        if tp:
            if reset:
                prev = totals_reset_file(tp)
                if prev:
                    line = tagged("totals", f"reset {model}, previous saved to {prev}")
                    text = f"reset {model}, previous saved to {rel(case_dir, prev)}"
            svc = stand_in(tp)
            ServiceCore.load_totals(svc, None)
            loaded = {"requests_done": svc.requests_done, "since": svc.totals_since}
        results[model] = {"tp": rel(case_dir, tp), "prev": rel(case_dir, prev), "text": text,
                          "line_printed": line is not None, "loaded": loaded}
    return {"name": name, "given": given, "config": config, "models": models, "multi": multi,
            "reset": reset, "files_before": files_before, "results": results,
            "files_after": files_of(case_dir)}


def build_cases():
    shutil.rmtree(SCRATCH, ignore_errors=True)
    SCRATCH.mkdir(parents=True)
    try:
        return [run_case(*case) for case in CASES]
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
