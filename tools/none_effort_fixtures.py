#!/usr/bin/env python3
"""Golden fixtures: `serve.service_prompt.ServicePrompt.thinking_on` (Basalt v0.10.0).

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the basalt @ v0.10.0 checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one. The real function is called, never copied:
`serve/service_prompt.py::ServicePrompt.thinking_on`.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/none_effort_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file (exit 1 on a
difference); regenerate, never edit by hand.

Writes crates/flowtilla-engine/tests/data/none_effort/thinking_on.json:

    {"header": {generated_by, command, basalt_commit}, "rows": [...]}

A row is one `thinking_on` call:

    {"none_effort", "kwargs", "force", "thinking_on"}

`none_effort` is the stub dialect's flag, `kwargs` the dict passed through, `force` the
forced call's opening (None, "" or a non-empty string), and `thinking_on` the return.
Covering: both `none_effort` values, `enable_thinking` absent / True / False / None / 0
(only `False` is `is False`; the rest are on), and `force` None / "" / non-empty
(only a non-empty string bans the block when thinking is off).
"""

import argparse
import json
import os
import subprocess
import sys
import types
from pathlib import Path
import importlib.util as _pin_importlib
sys.dont_write_bytecode = True
_pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
_pin_mod = _pin_importlib.module_from_spec(_pin_spec)
_pin_spec.loader.exec_module(_pin_mod)
_pin_mod.require_pin(__file__)

REFERENCE = "BASALT_REF"
ROOT = Path(os.environ[REFERENCE])
sys.path.insert(0, str(ROOT))

from serve.service_prompt import ServicePrompt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-engine/tests/data/none_effort/thinking_on.json"
REL_SCRIPT = "tools/none_effort_fixtures.py"

KWARGS = [
    {},
    {"enable_thinking": True},
    {"enable_thinking": False},
    {"enable_thinking": None},
    {"enable_thinking": 0},
]
FORCES = [None, "", "[TOOL_CALLS]f[ARGS]"]


def rows() -> list:
    out = []
    for none_effort in (False, True):
        stub = types.SimpleNamespace(dialect=types.SimpleNamespace(none_effort=none_effort))
        for kwargs in KWARGS:
            for force in FORCES:
                out.append({
                    "none_effort": none_effort,
                    "kwargs": kwargs,
                    "force": force,
                    "thinking_on": ServicePrompt.thinking_on(stub, kwargs, force),
                })
    return out


def header() -> dict:
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return {
        "generated_by": REL_SCRIPT,
        "command": "$BASALT_REF/.venv/bin/python -I tools/none_effort_fixtures.py [--check]",
        "basalt_commit": commit,
    }


def render() -> str:
    return json.dumps(
        {
            "header": header(),
            "rows": rows(),
        },
        indent=1,
        sort_keys=True,
    ) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    text = render()

    if args.check:
        if OUT.read_bytes() != text.encode("utf-8"):
            print("DIFFERS: " + str(OUT))
            sys.exit(1)
        print("check ok: " + str(OUT))
        return

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} with {len(json.loads(text)['rows'])} rows")


if __name__ == "__main__":
    main()
