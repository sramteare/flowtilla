#!/usr/bin/env python3
"""Golden fixtures: `serve.service.Service.run` (Basalt v0.10.0).

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the basalt @ v0.10.0 checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one. The real function is called, never copied:
`serve/service.py::Service.run` (the thinking-off grammar guard, lines 57-64).

Usage:
    $BASALT_REF/.venv/bin/python -I tools/think_off_guard_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file (exit 1 on a
difference); regenerate, never edit by hand.

Writes crates/flowtilla-engine/tests/data/think_off_guard/guard.json:

    {"header": {generated_by, command, basalt_commit}, "rows": [...], "dialects": [...]}

A row is one guarded `Service.run` capture:

    {"thinking", "grammar_engine", "thinks_in_blocks", "grammar_bans_thinking",
     "tools", "has_tools", "sampling", "sampling_in", "sampling_out",
     "grammar_in", "grammar_out"}

`grammar_in` and `grammar_out` are the compact grammar values; `dialects` records each
reference dialect's two guard flags.
"""

import argparse
import copy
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

from serve.service import Service  # noqa: E402
from serve.api.grammar import REQUEST_KEY as GRAMMAR_KEY  # noqa: E402
from serve.models import Dialect  # noqa: E402
from serve.models.deepseek41 import DeepSeek41  # noqa: E402
from serve.models.ernie55 import Ernie55  # noqa: E402
from serve.models.gemma4 import Gemma4  # noqa: E402
from serve.models.glm5next import Glm5Next  # noqa: E402
from serve.models.hy4flash import Hy4Flash  # noqa: E402
from serve.models.inkling2 import Inkling2  # noqa: E402
from serve.models.mistral5 import Mistral5  # noqa: E402
from serve.models.museglimmer import MuseGlimmer  # noqa: E402
from serve.models.qwen import Qwen  # noqa: E402
from serve.models.qwen4 import Qwen4  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-engine/tests/data/think_off_guard/guard.json"
REL_SCRIPT = "tools/think_off_guard_fixtures.py"


class Captured(Exception):
    pass


def guarded(thinking, tools, sampling, grammar_engine, thinks_in_blocks, grammar_bans_thinking):
    """The sampling map Service.run hands on after its thinking-off grammar guard."""
    def with_defaults(s):
        raise Captured(s)
    stub = types.SimpleNamespace(
        grammar_engine=grammar_engine,
        dialect=types.SimpleNamespace(thinks_in_blocks=thinks_in_blocks, grammar_bans_thinking=grammar_bans_thinking),
        reasoning_budget=lambda s: None,
        with_defaults=with_defaults,
    )
    try:
        next(Service.run(stub, [1], thinking, tools, 16, copy.deepcopy(sampling), None))
    except Captured as c:
        return c.args[0]
    raise AssertionError("Service.run did not reach with_defaults")


TOOL = {"name": "f", "description": None, "parameters": {"type": "object"}}
TOOLS = [("none", None), ("empty", []), ("one", [TOOL])]
SAMPLINGS = [
    ("sampling_none", None),
    ("no_grammar", {"temperature": 0.5}),
    ("grammar_null", {GRAMMAR_KEY: None}),
    ("dict_schema", {"temperature": 0.5, GRAMMAR_KEY: {"kind": "json_schema", "schema": {"type": "object"}}}),
    ("dict_tools", {GRAMMAR_KEY: {"kind": "tools", "tools": [{"name": "f", "parameters": {"type": "object"}}], "tool_choice": "auto"}}),
    ("dict_think_true", {GRAMMAR_KEY: {"kind": "json_object", "think": True, "x": 1}}),
    ("dict_empty", {GRAMMAR_KEY: {}}),
    ("dict_unicode", {GRAMMAR_KEY: {"kind": "json_schema", "schema": {"enum": ["é中 x", "a\"b\\c\n"]}}}),
    ("string", {GRAMMAR_KEY: "root ::= x"}),
    ("list", {GRAMMAR_KEY: [1, 2]}),
]


def compact(value):
    if value is None:
        return None
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def rows() -> list:
    result = []
    for thinking in (False, True):
        for grammar_engine in (False, True):
            for thinks_in_blocks in (False, True):
                for grammar_bans_thinking in (False, True):
                    for tools_name, tools in TOOLS:
                        for sampling_name, sampling in SAMPLINGS:
                            out = guarded(thinking, tools, sampling, grammar_engine, thinks_in_blocks, grammar_bans_thinking)
                            result.append({
                                "thinking": thinking,
                                "grammar_engine": grammar_engine,
                                "thinks_in_blocks": thinks_in_blocks,
                                "grammar_bans_thinking": grammar_bans_thinking,
                                "tools": tools_name,
                                "has_tools": bool(tools),
                                "sampling": sampling_name,
                                "sampling_in": sampling,
                                "sampling_out": out,
                                "grammar_in": compact((sampling or {}).get(GRAMMAR_KEY)),
                                "grammar_out": compact((out or {}).get(GRAMMAR_KEY)),
                            })
    return result


def dialects() -> list:
    result = []
    for cls in (Dialect, DeepSeek41, Ernie55, Gemma4, Glm5Next, Hy4Flash, Inkling2, Mistral5, MuseGlimmer, Qwen, Qwen4):
        d = cls()
        result.append({
            "class": cls.__name__,
            "thinks_in_blocks": d.thinks_in_blocks,
            "grammar_bans_thinking": d.grammar_bans_thinking,
        })
    return result


def header() -> dict:
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return {
        "generated_by": REL_SCRIPT,
        "command": "$BASALT_REF/.venv/bin/python -I tools/think_off_guard_fixtures.py [--check]",
        "basalt_commit": commit,
    }


def render() -> str:
    return json.dumps(
        {
            "header": header(),
            "rows": rows(),
            "dialects": dialects(),
        },
        indent=1,
        sort_keys=False,
        ensure_ascii=False,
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
