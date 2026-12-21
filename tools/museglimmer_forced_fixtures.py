#!/usr/bin/env python3
"""Golden fixtures: MuseGlimmer forced calls after thinking (basalt v0.10.0).

The Python reference tree comes from the environment and nowhere else: `$BASALT_REF` must name
the Basalt v0.10.0 checkout (the one with `.venv/bin/python`). There is no default path - the
tool refuses to guess one. The Glimmer pack comes from `$GLIMMER_PACK`, also with no default.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/museglimmer_forced_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file on disk (exit 1 on a
difference); regenerate, never edit by hand. Every forced opening is read from Python
(`serve.tool_calls.forced_call` over MuseGlimmer's `forced_opening`), never typed.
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
        f"tools/museglimmer_forced_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the Basalt v0.10.0 checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/museglimmer_forced_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
sys.path.insert(0, str(ROOT))
sys.path.append(str(Path(__file__).resolve().parents[1]))

PACK_REFERENCE = "GLIMMER_PACK"
if not os.environ.get(PACK_REFERENCE):
    sys.exit(
        "tools/museglimmer_forced_fixtures.py needs the MuseGlimmer pack and GLIMMER_PACK is not set.\n"
        "Point it at a .basalt pack and run\n"
        f"    GLIMMER_PACK=<pack> {REFERENCE}/.venv/bin/python -I tools/museglimmer_forced_fixtures.py"
    )
PACK = Path(os.environ[PACK_REFERENCE])

import threading
from tools.model_file import ModelFile
from serve.server import tokenizer_of
from serve.service import Service
from serve.engine.mock import MockEngine
from serve.models.museglimmer import MuseGlimmer
from serve.tool_calls import forced_call

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-families/tests/data/museglimmer/forced_after_thinking.json"
REL_SCRIPT = "tools/museglimmer_forced_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/museglimmer_forced_fixtures.py"

SECTIONS = ("tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json", "tokenizer/tokenizer.json")
TOOLS = [{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
CHOICE = {"type": "function", "function": {"name": "get_weather"}}
PROMPT = "<|begin_of_text|><|start|>user<|message|>weather in Paris?<|eot|><|start|>assistant"
CALL = ' to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>'
BODY = '<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>'
SCRIPTS = (   # pass 1's script; a second pass (only after a forced opening) answers BODY
    ("self_then_call", ' to=self<|message|>Need get_weather.<|eom|><|start|>assistant' + CALL),
    ("self_then_user", ' to=self<|message|>Need get_weather.<|eom|><|start|>assistant to=user<|message|>Paris is sunny.<|eot|>'),
    ("self_then_bare", ' to=self<|message|>Need get_weather.<|eom|><|start|>assistant<|message|>Paris is sunny.<|eot|>'),
    ("self_ends_turn", ' to=self<|message|>Need get_weather.<|eot|>'),
)


def run_case(tok, dialect, force, name, script):
    eng = MockEngine(tok, [script, BODY])
    svc = Service(eng, tok, dialect.template("{{ '' }}"), dialect=dialect)
    prompt = tok.encode(PROMPT, parse_special=True)
    events, finish = [], None
    for kind, item in svc.run(prompt, True, TOOLS, 200, {}, threading.Event(), force=force):
        if kind == "event":
            events.append(item)
        elif kind == "done":
            finish = item["finish"]
    second = tok.decode(eng.requests[1][0][len(prompt):]) if len(eng.requests) > 1 else None
    return {"name": name, "pass1": script, "body": BODY, "events": merged(events),
            "finish": finish, "continuation": second}


def merged(events):
    result = []
    for item in events:
        if item.call is not None:
            result.append({
                "kind": item.kind,
                "name": item.call.name,
                "arguments": item.call.arguments,
            })
            continue
        if item.text is None:
            continue
        if result and result[-1]["kind"] == item.kind and "text" in result[-1]:
            result[-1]["text"] += item.text
        else:
            result.append({"kind": item.kind, "text": item.text})
    return result


def header():
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return {"generated_by": REL_SCRIPT, "command": COMMAND, "basalt_commit": commit}


def dumps(obj):
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Golden fixtures: MuseGlimmer forced calls after thinking (basalt v0.10.0).")
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory, compare byte for byte with the file on disk")
    args = ap.parse_args()

    tok = tokenizer_of({os.path.basename(s): ModelFile(PACK).read(s) for s in SECTIONS})
    dialect = MuseGlimmer()
    force = forced_call(CHOICE, TOOLS, dialect.forced_opening)[1]
    text = dumps({
        "header": {**header(), "glimmer_pack": PACK.name},
        "tools": TOOLS,
        "force": force,
        "cases": [run_case(tok, dialect, force, name, script) for name, script in SCRIPTS],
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
