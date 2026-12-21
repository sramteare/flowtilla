#!/usr/bin/env python3
"""Golden fixtures: `response_format` on the two text routes.

`POST /apply-template` (`serve/handler_raw.py::RawRoutes._apply_template`)
checks the request's `response_format` with `serve/api/structured.py::check_format`
and hands `dialect.format_kwargs` to the render; Anthropic's
`POST /v1/messages/count_tokens` (`serve/handler_raw.py::RawRoutes._count_tokens`)
does the same with `serve/api/structured.py::anthropic_format`. This records
both routes' refusals (in the handler's own order), the Mistral 5 prompts the
formats state, and the token counts of those prompts through the pack's
tokenizer.

The Python reference tree comes from the environment and nowhere else: `$BASALT_REF`
must name the Basalt v0.10.0 checkout (the one with `.venv/bin/python`). The
model pack is passed with `--pack` and is never copied into the repo (the
header stores only its base name and the sha256 of each `tokenizer/*` section).

Usage:
    $BASALT_REF/.venv/bin/python -I tools/text_route_format_fixtures.py --pack PACK [--check]

`--check` regenerates in memory and compares byte for byte with the file on
disk (exit 1 on a difference); regenerate, never edit by hand.

Writes crates/flowtilla-server/tests/data/text_route_format/corpus.json:

    {"header": {"generated_by", "command", "basalt_commit", "pack",
                "sections", "pre"},
     "refusals": [{"route", "name", "request", "error"}, ...],
     "prompts": [{"name", "route", "request", "response_format",
                  "prompt", "count"}, ...]}

A refusal's `request` is the whole body the route would see (the one user
message plus the format, the bad `tool_choice` or the bad `stop_sequences`
for the order rows), and `error` is the `ValueError` text Python raises first.
A prompt's `response_format` is the chat-shaped format the Rust
`render_format` reduction carries, `prompt` is
`Mistral5Template().render_spans` over `dialect_for("mistral5").format_kwargs`,
and `count` is `len(PromptText(tok, text, plain, cuts=cuts).ids())`.
"""

import argparse
import hashlib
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
sys.path.insert(0, str(ROOT / "tools"))

from tools.model_file import ModelFile  # noqa: E402
from serve.server import tokenizer_of  # noqa: E402
from serve.api.structured import anthropic_format, check_format  # noqa: E402
from serve.handler_raw import RawRoutes  # noqa: E402
from serve.models import dialect_for  # noqa: E402
from serve.models.mistral5 import Mistral5Template  # noqa: E402
from serve.prompt import PromptText  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-server/tests/data/text_route_format/corpus.json"
REL_SCRIPT = "tools/text_route_format_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/text_route_format_fixtures.py --pack PACK"

MESSAGES = [{"role": "user", "content": "Give me JSON."}]

# `properties` deliberately not alphabetical: key order matters.
SCHEMA = {
    "type": "object",
    "properties": {
        "b": {"type": "integer"},
        "a": {"type": "string"},
    },
}


def build_reference(pack):
    """The reference tokenizer, exactly as the brief specifies (Basalt v0.10.0)."""
    mf = ModelFile(pack)
    raw = {os.path.basename(s): mf.read(s) for s in mf.sections if s.startswith("tokenizer/")}
    tok = tokenizer_of(raw)
    pre = json.loads(raw["tokenizer.json"].decode("utf-8")).get("pre", "qwen35")
    return mf, raw, tok, pre


def header(mf, pack, pre):
    """The header: what generated this, how to regenerate it, and what the pack was."""
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return {
        "generated_by": REL_SCRIPT,
        "command": COMMAND,
        "basalt_commit": commit,
        "pack": os.path.basename(pack),
        "sections": {
            s: hashlib.sha256(mf.read(s)).hexdigest()
            for s in mf.sections if s.startswith("tokenizer/")
        },
        "pre": pre,
    }


def dumps(obj):
    # Insertion order, not sorted: the schema's key order is part of the
    # rendered prompt (Python's `json.dumps` keeps dict order).
    return json.dumps(obj, indent=1, ensure_ascii=False) + "\n"


def refuse(call):
    """The `str(e)` of the `ValueError` `call` raises; a non-refusal is a bug."""
    try:
        call()
    except ValueError as e:
        return str(e)
    raise AssertionError("the fixture was expected to refuse")


class _Reached(Exception):
    """The handler got past every request check to the render or the count."""


def _routes():
    """`RawRoutes` methods run on a stub: real request checks, the real Mistral 5 dialect and template;
    the render raises `_Reached` once the template accepted the kwargs."""
    def render_text(messages, tools, kwargs):
        Mistral5Template().render_spans(messages, tools, **kwargs)
        raise _Reached()

    def encode_prompt(messages, tools, kwargs, force=None):
        raise _Reached()

    svc = types.SimpleNamespace(
        dialect=dialect_for("mistral5"),
        anthropic_think_unasked=True,
        thinking_kwargs=lambda kw: kw,
        render_text=render_text,
        encode_prompt=encode_prompt,
    )
    return types.SimpleNamespace(svc=svc, _json=lambda status, body: None)


def handler_refuse(method, req):
    """The `str(e)` of the `ValueError` the real `RawRoutes` method raises for `req`."""
    try:
        method(_routes(), req)
    except _Reached:
        raise AssertionError(f"{method.__name__} was expected to refuse {req!r}")
    except ValueError as e:
        return str(e)
    raise AssertionError(f"{method.__name__} returned without a refusal")


def refusals():
    rows = []
    # `/apply-template`: `check_format(req.get("response_format"))`.
    for name, fmt in [
        ("apply_template_empty_object", {}),
        ("apply_template_type_number", {"type": 5}),
        ("apply_template_type_null", {"type": None}),
        ("apply_template_non_object", "x"),
        ("apply_template_bogus_type", {"type": "bogus"}),
        ("apply_template_json_schema_no_spec", {"type": "json_schema"}),
        ("apply_template_json_schema_no_name",
         {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}),
        ("apply_template_json_schema_strict_not_bool",
         {"type": "json_schema",
          "json_schema": {"name": "r", "schema": {"type": "object"}, "strict": "yes"}}),
        ("apply_template_json_schema_root_not_object",
         {"type": "json_schema",
          "json_schema": {"name": "r", "schema": {"type": "array"}}}),
        ("apply_template_json_schema_non_local_ref",
         {"type": "json_schema",
          "json_schema": {"name": "r",
                          "schema": {"type": "object",
                                     "properties": {"x": {"$ref": "http://example.com/s.json"}}}}}),
    ]:
        rows.append({
            "route": "apply-template",
            "name": name,
            "request": {"messages": MESSAGES, "response_format": fmt},
            "error": refuse(lambda fmt=fmt: check_format(fmt)),
        })
    # `/v1/messages/count_tokens`: `anthropic_format(req)`.
    for name, part in [
        ("count_tokens_json_object", {"output_config": {"format": {"type": "json_object"}}}),
        ("count_tokens_json_schema_no_schema", {"output_config": {"format": {"type": "json_schema"}}}),
        ("count_tokens_json_schema_root_not_object",
         {"output_config": {"format": {"type": "json_schema", "schema": {"type": "array"}}}}),
        ("count_tokens_output_format_bad_type", {"output_format": {"type": "bogus"}}),
    ]:
        rows.append({
            "route": "count_tokens",
            "name": name,
            "request": {"messages": MESSAGES, **part},
            "error": refuse(lambda part=part: anthropic_format(part)),
        })
    # Order: the real handler methods, so the first refusal wins.
    for name, method, req in [
        ("apply_template_order_tool_choice_before_format", RawRoutes._apply_template,
         {"messages": MESSAGES, "tool_choice": "required", "response_format": "x"}),
        ("apply_template_order_effort_before_format", RawRoutes._apply_template,
         {"messages": MESSAGES, "response_format": "x", "reasoning_effort": "bogus"}),
        ("apply_template_order_effort_before_tool_choice", RawRoutes._apply_template,
         {"messages": MESSAGES, "tool_choice": "required", "reasoning_effort": "bogus"}),
        ("apply_template_order_template_kwargs_before_format", RawRoutes._apply_template,
         {"messages": MESSAGES, "chat_template_kwargs": 5, "response_format": "x"}),
        ("count_tokens_order_stop_before_format", RawRoutes._count_tokens,
         {"messages": MESSAGES, "stop_sequences": [1],
          "output_config": {"format": {"type": "json_object"}}}),
        ("count_tokens_order_tool_choice_before_format", RawRoutes._count_tokens,
         {"messages": MESSAGES, "tool_choice": {"type": "any"},
          "output_config": {"format": {"type": "json_object"}}}),
    ]:
        rows.append({
            "route": "apply-template" if method is RawRoutes._apply_template else "count_tokens",
            "name": name,
            "request": req,
            "error": handler_refuse(method, req),
        })
    return rows


def rendered_format(chat_format):
    """The Rust `render_format` reduction: `type`, and for a schema the schema."""
    if chat_format.get("type") == "json_object":
        return {"type": "json_object"}
    if chat_format.get("type") == "json_schema":
        return {"type": "json_schema",
                "json_schema": {"schema": chat_format["json_schema"]["schema"]}}
    return None


def prompts(tok):
    """One prompt (and its token count) per good format on the two routes."""
    def row(name, route, request, chat_format):
        text, plain, cuts = Mistral5Template().render_spans(
            MESSAGES, None, **dialect_for("mistral5").format_kwargs(chat_format))
        return {
            "name": name,
            "route": route,
            "request": request,
            "response_format": rendered_format(chat_format),
            "prompt": text,
            "count": len(PromptText(tok, text, plain, cuts=cuts).ids()),
        }

    chat_schema = {"type": "json_schema",
                   "json_schema": {"name": "r", "schema": SCHEMA}}
    anthropic_schema = {"type": "json_schema", "schema": SCHEMA}
    return [
        row("apply_template_json_object", "apply-template",
            {"messages": MESSAGES, "response_format": {"type": "json_object"}},
            {"type": "json_object"}),
        row("apply_template_json_schema", "apply-template",
            {"messages": MESSAGES, "response_format": chat_schema},
            chat_schema),
        row("count_tokens_json_schema", "count_tokens",
            {"messages": MESSAGES, "output_config": {"format": anthropic_schema}},
            anthropic_format({"output_config": {"format": anthropic_schema}})),
    ]


def main():
    ap = argparse.ArgumentParser(
        description="Golden fixtures: response_format on the text routes "
                    "through the Python reference.")
    ap.add_argument("--pack", required=True, help="the .basalt pack file (read via ModelFile only)")
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory, compare byte for byte with the file on disk")
    args = ap.parse_args()

    mf, _raw, tok, pre = build_reference(args.pack)
    text = dumps({"header": header(mf, args.pack, pre),
                  "refusals": refusals(), "prompts": prompts(tok)})

    if args.check:
        try:
            on_disk = OUT.read_text(encoding="utf-8")
        except OSError:
            sys.exit(f"--check: missing file {OUT}")
        if on_disk != text:
            sys.exit(f"--check: {OUT} differs from the regenerated fixtures")
        print("--check: text_route_format/corpus.json matches")
        return 0

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    data = json.loads(text)
    print(f"wrote {OUT} with {len(data['refusals'])} refusals and "
          f"{len(data['prompts'])} prompts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
