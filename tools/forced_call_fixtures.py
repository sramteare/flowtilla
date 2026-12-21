#!/usr/bin/env python3
"""Golden fixtures: each dialect's forced call, whole-request (basalt v0.10.0).

The Python reference tree comes from the environment and nowhere else: `$BASALT_REF` must name
the Basalt v0.10.0 checkout (the one with `.venv/bin/python`). There is no default path - the
tool refuses to guess one.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/forced_call_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file on disk (exit 1 on a
difference); regenerate, never edit by hand. Every value is read from Python
(`serve.tool_calls.forced_call` over each dialect's `forced_opening`), never typed: no
opening text appears in this file.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
import importlib.util as _pin_importlib
sys.dont_write_bytecode = True
_pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
_pin_mod = _pin_importlib.module_from_spec(_pin_spec)
_pin_spec.loader.exec_module(_pin_mod)
_pin_mod.require_pin(__file__)

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/forced_call_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the Basalt v0.10.0 checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/forced_call_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
sys.path.insert(0, str(ROOT))

from serve.models import dialect_for
from serve.models.qwen4 import QWEN4_PROTOCOL
from serve.tool_calls import forced_call

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-families/tests/data/forced_call_corpus.json"
REL_SCRIPT = "tools/forced_call_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/forced_call_fixtures.py"

# Family key -> the `dialect_for` call that yields its Python dialect.
DIALECTS = (
    ("deepseek41", dialect_for("deepseek41")),
    ("ernie55", dialect_for("ernie55")),
    ("gemma4", dialect_for("gemma4")),
    ("mistral5", dialect_for("mistral5")),
    ("museglimmer", dialect_for("museglimmer")),
    ("qwen", dialect_for(None)),
    ("qwen4", dialect_for("qwen4exp", None, QWEN4_PROTOCOL)),
)

CHOICES = [
    {"type": "function", "function": {"name": "get_weather"}},
    "required",
    "auto",
    "none",
]

TOOLS = [
    {
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {"location": {"type": "string"}},
            "required": ["location"],
        },
    },
    {
        "name": "get_time",
        "parameters": {
            "type": "object",
            "properties": {"timezone": {"type": "string"}},
            "required": ["timezone"],
        },
    },
]


def build_cases():
    cases = []
    for key, dialect in DIALECTS:
        for choice in CHOICES:
            _, force = forced_call(choice, TOOLS, dialect.forced_opening)
            cases.append({
                "family": key,
                "choice": choice,
                "tools": [tool["name"] for tool in TOOLS],
                "force": force,
            })
        _, force = forced_call("required", TOOLS[:1], dialect.forced_opening)
        cases.append({
            "family": key,
            "choice": "required",
            "tools": [TOOLS[0]["name"]],
            "force": force,
        })
    return cases


def header():
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return {"generated_by": REL_SCRIPT, "command": COMMAND, "basalt_commit": commit}


def dumps(obj):
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Golden fixtures: each dialect's forced call (basalt v0.10.0).")
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory, compare byte for byte with the file on disk")
    args = ap.parse_args()

    text = dumps({
        "header": header(),
        "cases": build_cases(),
    })
    if args.check:
        try:
            on_disk = OUT.read_text(encoding="utf-8")
        except OSError:
            sys.exit(f"--check: missing file {OUT}")
        if on_disk != text:
            sys.exit(f"--check: {OUT} differs from the regenerated fixtures")
        print("--check: file matches")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
