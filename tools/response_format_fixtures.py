#!/usr/bin/env python3
"""Golden fixtures: the request's JSON response format into the prompt.

Each request goes through its API's own chat-shaped format translation, then
the Mistral 5 dialect's `format_kwargs` and the Mistral 5 template's
`render_spans`, and the base dialect's `format_kwargs` (which must be `{}`).
The schema's `properties` are deliberately not alphabetical, so key order
survives into the rendered prompt.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/response_format_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file on
disk (exit 1 on a difference); regenerate, never edit by hand.

Writes crates/flowtilla-families/tests/data/mistral5/response_format_corpus.json:

    {"header": {"generated_by", "command", "basalt_commit"}, "cases": [...]}

A case is {"name", "api", "request_format", "chat_format", "mistral5_kwargs",
"mistral5_prompt", "base_kwargs"}: `request_format` is the format as the
request's API takes it, `chat_format` the chat-shaped format the handler
hands `format_kwargs`.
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
ROOT = Path(os.environ[REFERENCE])
sys.path.insert(0, str(ROOT))

from serve.api.responses import text_format  # noqa: E402
from serve.api.structured import anthropic_format  # noqa: E402
from serve.models import dialect_for  # noqa: E402
from serve.models.mistral5 import Mistral5Template  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-families/tests/data/mistral5/response_format_corpus.json"
REL_SCRIPT = "tools/response_format_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/response_format_fixtures.py [--check]"

MESSAGES = [{"role": "user", "content": "Give me JSON."}]

# `properties` deliberately not alphabetical: key order matters.
SCHEMA = {
    "type": "object",
    "properties": {
        "b": {"type": "integer"},
        "a": {"type": "string"},
    },
    "required": ["b"],
}


def _case(name, api, request_format, chat_format):
    mistral5 = dialect_for("mistral5")
    kwargs = mistral5.format_kwargs(chat_format)
    prompt = Mistral5Template().render_spans(MESSAGES, None, **kwargs)[0]
    return {
        "name": name,
        "api": api,
        "request_format": request_format,
        "chat_format": chat_format,
        "mistral5_kwargs": kwargs,
        "mistral5_prompt": prompt,
        "base_kwargs": dialect_for("museglimmer").format_kwargs(chat_format),
    }


def build_cases():
    cases = []
    # Chat (`req.get("response_format")`).
    cases.append(_case(
        "chat_json_object", "chat",
        {"type": "json_object"},
        {"type": "json_object"},
    ))
    chat_schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "r",
            "schema": SCHEMA,
            "strict": True,
        },
    }
    cases.append(_case("chat_json_schema", "chat", chat_schema, chat_schema))
    cases.append(_case("chat_text", "chat", {"type": "text"}, {"type": "text"}))
    # Responses (`text_format(req)`).
    responses_schema = {
        "type": "json_schema",
        "name": "r",
        "schema": SCHEMA,
        "strict": True,
    }
    cases.append(_case(
        "responses_json_schema", "responses",
        responses_schema,
        text_format({"text": {"format": responses_schema}}),
    ))
    cases.append(_case(
        "responses_json_object", "responses",
        {"type": "json_object"},
        text_format({"text": {"format": {"type": "json_object"}}}),
    ))
    # Anthropic (`anthropic_format(req)`).
    anthropic_schema = {"type": "json_schema", "schema": SCHEMA}
    cases.append(_case(
        "anthropic_json_schema", "anthropic",
        anthropic_schema,
        anthropic_format({"output_config": {"format": anthropic_schema}}),
    ))
    return cases


def header():
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return {"generated_by": REL_SCRIPT, "command": COMMAND, "basalt_commit": commit}


def render() -> str:
    return json.dumps({"header": header(), "cases": build_cases()},
                      indent=1, ensure_ascii=False) + "\n"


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
    data = json.loads(text)
    print(f"wrote {OUT} with {len(data['cases'])} cases")


if __name__ == "__main__":
    main()
