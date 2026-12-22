#!/usr/bin/env python3
"""Golden fixtures: Basalt v0.10.0's totals path for each model.

`serve/server.py` takes `tp = totals_path_of(a.totals_file, a.config)` and, with several models,
`tp = totals_path_for_model(tp, s.model)`; the real `serve/totals.py` functions run here over the
cases, in that order. Paths are relative and recorded as Python returns them.

The Python reference tree comes from the environment: `$BASALT_REF` must name the Basalt v0.10.0 @
a4cfc94f7 checkout (the one with `.venv/bin/python`).

Usage:
    $BASALT_REF/.venv/bin/python -I tools/totals_path_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file on disk (exit 1 naming the
differing file); regenerate, never edit by hand.
"""

import argparse
import json
import os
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

from serve.totals import totals_path_for_model, totals_path_of  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-server/tests/data/totals_path/cases.json"
HEADER = {
    "source": "Basalt v0.10.0 @ a4cfc94f7, serve/totals.py totals_path_of / totals_path_for_model, as serve/server.py calls them",
    "command": "$BASALT_REF/.venv/bin/python -I tools/totals_path_fixtures.py",
}
CASES = [
    ("absent_one_model", "", "conf/config.json", ["A"]),
    ("absent_several", "", "conf/config.json", ["Qwen 3.8 FN", "nemochonk"]),
    ("none", "none", "conf/config.json", ["A", "B"]),
    ("off_any_case", "OFF", "conf/config.json", ["A"]),
    ("path_one_model", "keep/lifetime.json", "conf/config.json", ["A"]),
    ("path_several", "keep/lifetime.json", "conf/config.json", ["A", "B"]),
    ("path_without_suffix_several", "keep/lifetime", "conf/config.json", ["A", "B"]),
    ("no_config_no_file", "", None, ["A"]),
    ("path_without_config", "keep/lifetime.json", None, ["A"]),
]


def build_cases():
    cases = []
    for name, given, config, models in CASES:
        multi = len(models) > 1
        paths = {}
        for model in models:
            tp = totals_path_of(given, config)
            if tp and multi:
                tp = totals_path_for_model(tp, model)
            paths[model] = tp
        cases.append({"name": name, "given": given, "config": config, "models": models, "multi": multi,
                      "paths": paths})
    return cases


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
