#!/usr/bin/env python3
"""Golden fixtures: Basalt v0.10.0's open non-strict tool parameters.

The Python reference tree comes from the environment and nowhere else: `$BASALT_REF` must name the Basalt v0.10.0 @
a4cfc94f7 checkout (the one with `.venv/bin/python`). The real grammar, frontend, responses, and tool-call functions
run here; nothing is re-implemented. Outputs are recorded exactly as produced.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/grammar_open_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file on disk (exit 1 naming the differing
file); regenerate, never edit by hand.
"""

import argparse
import copy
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

from serve.api.grammar import grammar_spec  # noqa: E402
from serve.api.responses import allowed_tool_choice, request_tools  # noqa: E402
from serve.frontend import anthropic_to_messages, forced_call, openai_to_messages  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-api/tests/data/grammar_open/cases.json"
HEADER = {
    "source": "Basalt v0.10.0 @ a4cfc94f7, serve/api/grammar.py, serve/frontend.py, serve/api/responses.py, serve/tool_calls.py",
    "command": "$BASALT_REF/.venv/bin/python -I tools/grammar_open_fixtures.py",
}

_MISSING = object()
PARAMETERS = {"type": "object", "properties": {"a": {"type": "string"}}}


def function_tool(name="f", parameters=_MISSING, strict=_MISSING, wrapped=True):
    fn = {"name": name}
    if parameters is not _MISSING:
        fn["parameters"] = copy.deepcopy(parameters)
    if strict is not _MISSING:
        fn["strict"] = strict
    return {"type": "function", "function": fn} if wrapped else fn


def anthropic_tool(name="f", schema=_MISSING, strict=_MISSING):
    tool = {"name": name, "description": "fixture"}
    if schema is not _MISSING:
        tool["input_schema"] = copy.deepcopy(schema)
    if strict is not _MISSING:
        tool["strict"] = strict
    return tool


def responses_tool(name="f", parameters=_MISSING, strict=_MISSING):
    tool = {"type": "function", "name": name}
    if parameters is not _MISSING:
        tool["parameters"] = copy.deepcopy(parameters)
    if strict is not _MISSING:
        tool["strict"] = strict
    return tool


def request_for(route, tools):
    if route == "responses":
        return {
            "input": [{"type": "message", "role": "user", "content": "hello"}],
            "model": "m",
            "max_output_tokens": 32,
            "tools": tools,
        }
    return {
        "messages": [{"role": "user", "content": "hello"}],
        "model": "m",
        "max_tokens": 32,
        "tools": tools,
    }


def spec_for(route, request, grammar_on):
    req = copy.deepcopy(request)
    if route == "chat":
        _messages, tools, _kw = openai_to_messages(req)
        tools, _force = forced_call(req.get("tool_choice"), tools, None)
        return grammar_spec(grammar_on, tools, req.get("tool_choice"), req.get("tools"), req.get("response_format"))
    if route == "anthropic":
        _messages, tools, _kw = anthropic_to_messages(req, True)
        tools, _force = forced_call(req.get("tool_choice"), tools, None)
        return grammar_spec(grammar_on, tools, req.get("tool_choice"), req.get("tools"), None)
    tools, names, _skipped = request_tools(req)
    tools, choice = allowed_tool_choice(req.get("tool_choice"), tools, names)
    tools, _force = forced_call(choice, tools, None)
    return grammar_spec(grammar_on, tools, choice, req.get("tools"), None)


def add_case(cases, name, route, request, grammar_on=True):
    case = {
        "name": name,
        "route": route,
        "grammar_on": grammar_on,
        "request": copy.deepcopy(request),
    }
    try:
        case["spec"] = spec_for(route, request, grammar_on)
    except Exception as exc:
        case["error"] = f"{type(exc).__name__}: {exc}"
    cases.append(case)


def build_cases():
    cases = []
    add_case(cases, "chat_params_no_key", "chat", request_for("chat", [function_tool(parameters=PARAMETERS)]))
    add_case(cases, "chat_params_missing", "chat", request_for("chat", [function_tool()]))
    add_case(cases, "chat_params_empty", "chat", request_for("chat", [function_tool(parameters={})]))
    add_case(cases, "chat_params_closed", "chat", request_for("chat", [function_tool(parameters={
        "type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": False,
    })]))
    add_case(cases, "chat_params_open", "chat", request_for("chat", [function_tool(parameters={
        "type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": True,
    })]))
    strict_request = request_for("chat", [function_tool(parameters=PARAMETERS, strict=True)])
    add_case(cases, "chat_strict_true", "chat", strict_request)
    add_case(cases, "chat_strict_true_off", "chat", strict_request, grammar_on=False)
    add_case(cases, "chat_strict_false", "chat", request_for("chat", [function_tool(parameters=PARAMETERS, strict=False)]))
    add_case(cases, "chat_mixed", "chat", request_for("chat", [
        function_tool(name="strict", parameters=PARAMETERS, strict=True),
        function_tool(name="open", parameters=PARAMETERS),
    ]))
    add_case(cases, "chat_unwrapped", "chat", request_for("chat", [function_tool(parameters=PARAMETERS, wrapped=False)]))
    required_request = request_for("chat", [function_tool(parameters=PARAMETERS)])
    required_request["tool_choice"] = "required"
    add_case(cases, "chat_required", "chat", required_request)
    add_case(cases, "anthropic_input_schema", "anthropic", request_for("anthropic", [
        anthropic_tool(schema=PARAMETERS),
    ]))
    add_case(cases, "anthropic_no_schema", "anthropic", request_for("anthropic", [anthropic_tool()]))
    anthropic_strict_request = request_for("anthropic", [anthropic_tool(schema=PARAMETERS, strict=True)])
    add_case(cases, "anthropic_strict", "anthropic", anthropic_strict_request)
    add_case(cases, "anthropic_strict_off", "anthropic", anthropic_strict_request, grammar_on=False)
    add_case(cases, "responses_function", "responses", request_for("responses", [responses_tool(parameters=PARAMETERS)]))
    add_case(cases, "responses_no_params", "responses", request_for("responses", [responses_tool()]))
    add_case(cases, "responses_strict", "responses", request_for("responses", [responses_tool(parameters=PARAMETERS, strict=True)]))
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
