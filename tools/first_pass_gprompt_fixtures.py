#!/usr/bin/env python3
"""Golden fixtures: first-pass grammar offset for `serve.service.Service.run` (Basalt v0.10.0).

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the basalt @ v0.10.0 checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one. The real functions are called, never copied:
`serve/service.py::Service.run` (the first-pass grammar offset `gprompt0`, lines 168-180)
and `serve/prompt.py::PromptText.resolve` at Basalt v0.10.0.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/first_pass_gprompt_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file (exit 1 on a
difference); regenerate, never edit by hand.

Writes crates/flowtilla-engine/tests/data/first_pass_gprompt/gprompt0.json:

    {"header": {generated_by, command, basalt_commit, opening, tokenizer}, "rows": [...]}

A row contains every case field (`name`, `kind`, `body`, `thinking`, `forced`, `grammar`,
`max_new`, `clip` for text, `ctx`, and `with_tail` for text), plus `prompt_len`, `tail_n`,
`engine_prompt`, `engine_prompt_len`, `engine_max_new`, `gprompt`, and `error`.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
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
from serve.prompt import PromptText  # noqa: E402
from serve.api.grammar import REQUEST_KEY as GRAMMAR_KEY, GPROMPT_KEY  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-engine/tests/data/first_pass_gprompt/gprompt0.json"
REL_SCRIPT = "tools/first_pass_gprompt_fixtures.py"
TOOL = {"name": "f", "description": None, "parameters": {"type": "object"}}
GRAMMAR = {"kind": "json_object"}
CTX = 4096


class Captured(Exception):
    pass


class FakeEngine:
    batch = 0
    last = None

    def __init__(self, max_context):
        self.max_context = max_context

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        raise Captured((ids, max_new, sampling))
        yield


def service(ctx):
    svc = Service(FakeEngine(ctx), ByteTokenizer(), ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
    svc.grammar_engine = False
    return svc


opening_service = service(CTX)
opening = opening_service.dialect.nothink_lead + opening_service.dialect.forced_opening("f")


CASES = [
    {"name": "ids_in_range", "kind": "ids", "body": "hello world", "thinking": False, "forced": True, "grammar": "dict", "max_new": 16, "ctx": CTX},
    {"name": "ids_no_grammar", "kind": "ids", "body": "hello world", "thinking": False, "forced": True, "grammar": "none", "max_new": 16, "ctx": CTX},
    {"name": "ids_grammar_string", "kind": "ids", "body": "hello world", "thinking": False, "forced": True, "grammar": "string", "max_new": 16, "ctx": CTX},
    {"name": "ids_not_forced", "kind": "ids", "body": "hello world", "thinking": False, "forced": False, "grammar": "dict", "max_new": 16, "ctx": CTX},
    {"name": "ids_thinking_on", "kind": "ids", "body": "hello world", "thinking": True, "forced": True, "grammar": "dict", "max_new": 16, "ctx": CTX},
    {"name": "ids_only_opening", "kind": "ids", "body": "", "thinking": False, "forced": True, "grammar": "dict", "max_new": 16, "ctx": CTX},
    {"name": "ids_shorter_than_opening", "kind": "ids", "body": "hello world", "thinking": False, "forced": True, "grammar": "dict", "max_new": 16, "ctx": CTX},
    {"name": "text_tail_in_range", "kind": "text", "body": "hello world", "thinking": False, "forced": True, "grammar": "dict", "max_new": 16, "clip": False, "ctx": CTX, "with_tail": True},
    {"name": "text_tail_clip", "kind": "text", "body": "hello world", "thinking": False, "forced": True, "grammar": "dict", "max_new": 100000, "clip": True, "ctx": CTX, "with_tail": True},
    {"name": "text_tail_overflow", "kind": "text", "body": "hello world", "thinking": False, "forced": True, "grammar": "dict", "max_new": 5000, "clip": False, "ctx": CTX, "with_tail": True},
    {"name": "text_tail_room_error", "kind": "text", "body": "hello world", "thinking": False, "forced": True, "grammar": "dict", "max_new": 16, "clip": True, "ctx": 20, "with_tail": True},
    {"name": "text_tail_only_opening", "kind": "text", "body": "", "thinking": False, "forced": True, "grammar": "dict", "max_new": 16, "clip": False, "ctx": CTX, "with_tail": True},
    {"name": "text_no_tail", "kind": "text", "body": "hello world", "thinking": False, "forced": True, "grammar": "dict", "max_new": 16, "clip": False, "ctx": CTX, "with_tail": False},
    {"name": "text_tail_no_grammar", "kind": "text", "body": "hello world", "thinking": False, "forced": True, "grammar": "none", "max_new": 16, "clip": False, "ctx": CTX, "with_tail": True},
]


def capture(case):
    svc = service(case["ctx"])
    tok = svc.tok
    force = svc.dialect.forced_opening("f") if case["forced"] else None

    if case["kind"] == "ids":
        if case["name"] == "ids_shorter_than_opening":
            prompt = tok.encode("ab", parse_special=True)
        else:
            prompt = tok.encode(case["body"] + opening, parse_special=True)
        prompt_len = len(prompt)
        tail_n = len(tok.encode(opening, parse_special=True))
    else:
        tail = opening if case["with_tail"] else ""
        prompt = PromptText(tok, case["body"] + tail, (), tail, clip=case["clip"])
        prompt.max_new = case["max_new"]
        separate = PromptText(tok, case["body"] + tail, (), tail, clip=case["clip"])
        separate.max_new = case["max_new"]
        prompt_len = len(separate.ids())
        tail_n = len(tok.encode(tail, parse_special=True))

    if case["grammar"] == "dict":
        sampling = {GRAMMAR_KEY: GRAMMAR}
    elif case["grammar"] == "string":
        sampling = {GRAMMAR_KEY: "root ::= x"}
    else:
        sampling = {}

    engine_prompt = None
    engine_prompt_len = None
    engine_max_new = None
    gprompt = None
    error = None
    try:
        list(svc.run(prompt, case["thinking"], [TOOL], case["max_new"], sampling, threading.Event(), force=force))
    except Captured as c:
        captured_prompt, engine_max_new, engine_sampling = c.args[0]
        if isinstance(captured_prompt, list):
            engine_prompt = "ids"
            engine_prompt_len = len(captured_prompt)
        elif isinstance(captured_prompt, PromptText):
            engine_prompt = "text"
        else:
            raise AssertionError("unexpected captured prompt type")
        gprompt = engine_sampling.get(GPROMPT_KEY)
    except ValueError as e:
        error = str(e)

    row = dict(case)
    row.update({
        "prompt_len": prompt_len,
        "tail_n": tail_n,
        "engine_prompt": engine_prompt,
        "engine_prompt_len": engine_prompt_len,
        "engine_max_new": engine_max_new,
        "gprompt": gprompt,
        "error": error,
    })
    return row


def header() -> dict:
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return {
        "generated_by": REL_SCRIPT,
        "command": "$BASALT_REF/.venv/bin/python -I tools/first_pass_gprompt_fixtures.py [--check]",
        "basalt_commit": commit,
        "opening": opening,
        "tokenizer": "serve.util.text.ByteTokenizer",
    }


def render() -> str:
    return json.dumps(
        {
            "header": header(),
            "rows": [capture(case) for case in CASES],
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
