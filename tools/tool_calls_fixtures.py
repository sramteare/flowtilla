#!/usr/bin/env python3
"""Golden fixtures: Basalt v0.10.0's union-schema tool-parameter decoding.

The Python reference tree comes from the environment and nowhere else: `$BASALT_REF` must name the Basalt v0.10.0 @
a4cfc94f7 checkout (the one with `.venv/bin/python`). The real `serve.tool_calls` functions and
`serve.output_parser.OutputParser` run here; nothing is re-implemented. Outputs are recorded exactly as produced.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/tool_calls_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file on disk (exit 1 naming the differing
file); regenerate, never edit by hand.
"""

import argparse
import json
import os
import sys
from pathlib import Path

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(f"tools/tool_calls_fixtures.py needs {REFERENCE}: the Basalt v0.10.0 @ a4cfc94f7 checkout")
sys.path.insert(0, os.environ[REFERENCE])

from serve.output_parser import OutputParser  # noqa: E402
from serve.tool_calls import _decode_param, _may_reopen, _text_kinds, _tool_properties, parse_tool_call  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-models/tests/data/tool_calls_v010/cases.json"
HEADER = {
    "source": "Basalt v0.10.0 @ a4cfc94f7, serve/tool_calls.py, serve/output_parser.py",
    "command": "$BASALT_REF/.venv/bin/python -I tools/tool_calls_fixtures.py",
}

# --------------------------------------------------------------------------------------------- fixtures ----

NULLABLE = {"anyOf": [{"type": "string", "minLength": 1, "maxLength": 1000}, {"type": "null"}]}
TOOL = {"name": "write_note", "parameters": {"type": "object", "properties": {
    "path": NULLABLE,
    "one": {"oneOf": [{"type": "string"}, {"type": "null"}]},
    "only": {"anyOf": [{"type": "string"}]},
    "listed": {"type": ["string", "null"]},
    "plain": {"type": "string"},
    "mixed": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
    "count": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
    "n": {"type": "integer"},
    "free": {},
}}}

BARE = {"name": "log_visit", "parameters": {"type": "object", "properties": {
    "day": {"anyOf": [{"type": "number"}, {"type": "string"}]},
    "listed": {"type": ["number", "string"]},
    "nullable": {"anyOf": [{"type": "number"}, {"type": ["string", "null"]}]},
    "constrained": {"anyOf": [{"type": "number"}, {"type": "string", "maxLength": 4}]},
}}}

UNION = {"name": "automation", "parameters": {"type": "object", "properties": {},
    "oneOf": [{"$ref": "#/$defs/view"}, {"$ref": "#/$defs/write"}],
    "$defs": {
        "id": {"type": "string"},
        "view": {"type": "object", "properties": {"mode": {"type": "string", "enum": ["view"]},
                                                 "id": {"$ref": "#/$defs/id"}}},
        "write": {"oneOf": [{"$ref": "#/$defs/create"}]},
        "create": {"type": "object", "properties": {"mode": {"type": "string", "enum": ["create"]},
                                                   "name": {"type": "string"}, "every": {"type": "integer"}}},
    }}}

STRING_OBJECT = {"name": "Send", "parameters": {"type": "object", "properties": {"message": {"anyOf": [
    {"type": "string"}, {"oneOf": [
        {"type": "object", "properties": {"type": {"const": "stop"}}},
        {"$ref": "#/$defs/approve"}]}]}},
    "$defs": {"approve": {"type": "object", "properties": {"type": {"const": "approve"}}}}}}

MCP_MIXED = {"name": "mcp_tool", "parameters": {"type": "object", "properties": {},
    "oneOf": [
        {"type": "object", "properties": {"mode": {"type": "string", "enum": ["view"]},
                                          "count": {"type": "integer"},
                                          "opt": {"anyOf": [{"type": "string"}, {"type": "null"}]}}},
        {"type": "object", "properties": {"mode": {"type": "string", "enum": ["write"]},
                                          "count": {"type": "string"},
                                          "opt": {"type": "boolean"},
                                          "extra": {"type": "string"}}},
    ]}}

EDIT = {"name": "Edit", "parameters": {"type": "object", "properties": {
    "file_path": {"type": "string"}, "old_string": {"type": "string"},
    "new_string": {"type": "string"}, "replace_all": {"type": "boolean"},
    "count": {"type": "integer"}}}}

STATUS = {"name": "set_status", "parameters": {"type": "object", "properties": {
    "status": {"description": "Status", "anyOf": [
        {"type": "string", "enum": ["pending", "completed", "null"]},
        {"const": "deleted"}]}}}}

# -------------------------------------------------------------------------------------------- recorders ----


def param_case(name, schema, value):
    return {
        "name": name,
        "kind": "param",
        "schema": schema,
        "value": value,
        "text_kinds": list(_text_kinds(schema)),
        "decoded": _decode_param(value, schema),
        "may_reopen": _may_reopen(schema, value),
    }


def tool_case(name, tool):
    return {"name": name, "kind": "tool", "tool": tool, "props": _tool_properties(tool)}


def body_for(func, pairs):
    out = f"<function={func}>\n"
    for pname, value in pairs:
        out += f"<parameter={pname}>\n{value}\n</parameter>\n"
    return out + "</function>"


def call_case(name, tool, pairs, stream=False):
    body = body_for(tool["name"], pairs)
    row = {"name": name, "kind": "call", "tool": tool, "body": body, "props": _tool_properties(tool)}
    call = parse_tool_call(body, tool)
    row["parsed"] = {"name": call.name, "arguments": call.arguments}
    if stream:
        wire = "<tool_call>\n" + body + "\n</tool_call>"
        row["streaming"] = []
        for step in (1, 7, len(wire)):
            parser = OutputParser(thinking=False, tools=[tool], stream_tools=True)
            events = []
            for i in range(0, len(wire), step):
                events += parser.feed(wire[i:i + step])
            events += parser.finish()
            row["streaming"].append({
                "step": step,
                "streamed_text": "".join(e.text for e in events if e.kind == "tool_args"),
                "calls": [{"name": e.call.name, "arguments": e.call.arguments}
                          for e in events if e.kind == "tool_call"],
            })
    return row


def escaped_tool(ref, target_name):
    return {"name": "Send", "parameters": {
        "type": "object",
        "$defs": {ref: {"type": "integer"},
                  target_name: {"type": "object", "properties": {"ok": {"type": "integer"}}}},
        "properties": {"message": {"anyOf": [{"type": "string"}, {"$ref": "#/$defs/" + ref}]}}}}


# ------------------------------------------------------------------------------------------------- cases ----


def build_cases():
    cases = []
    # _text_kinds / _decode_param: plain shapes (serve/tests/test_tool_param_decode.py TOOL).
    for name, schema, value in [
        ("plain-string", {"type": "string"}, "notes/x.txt"),
        ("plain-string-null-word", {"type": "string"}, "null"),
        ("plain-string-number-word", {"type": "string"}, "123"),
        ("integer", {"type": "integer"}, "5"),
        ("integer-non-json", {"type": "integer"}, "abc"),
        ("boolean", {"type": "boolean"}, "true"),
        ("null-type", {"type": "null"}, "null"),
        ("no-schema", None, "5"),
        ("no-schema-object", None, '{"a": 1}'),
        ("non-dict-string-schema", "string", "x"),
        ("non-dict-number-schema", 5, "x"),
        ("non-dict-list-schema", [], "x"),
        ("type-list-string-null", {"type": ["string", "null"]}, "null"),
        ("type-list-string-null-text", {"type": ["string", "null"]}, "123"),
        ("type-list-number-string", {"type": ["number", "string"]}, "2026"),
        ("type-list-empty", {"type": []}, "5"),
        ("all-string-enum", {"enum": ["true", "false", "123", "null"]}, "null"),
        ("all-string-enum-text", {"enum": ["true", "false", "123", "null"]}, "123"),
        ("mixed-enum", {"enum": ["fast", 1, True]}, '"fast"'),
        ("mixed-enum-number", {"enum": ["fast", 1, True]}, "1"),
        ("mixed-enum-bool", {"enum": ["fast", 1, True]}, "true"),
        ("empty-enum", {"enum": []}, "5"),
        ("empty-enum-with-type", {"type": "string", "enum": []}, "null"),
        ("nullable-enum", {"type": ["string", "null"], "enum": ["fast", "slow", None]}, "null"),
        ("nullable-enum-text", {"type": ["string", "null"], "enum": ["fast", "slow", None]}, '"fast"'),
        ("free-schema", {}, "[1, 2]"),
        ("anyof-string-null", {"anyOf": [{"type": "string"}, {"type": "null"}]}, "null"),
        ("anyof-string-null-text", {"anyOf": [{"type": "string"}, {"type": "null"}]}, "123"),
        ("oneof-string-null", {"oneOf": [{"type": "string"}, {"type": "null"}]}, "null"),
        ("anyof-string-only", {"anyOf": [{"type": "string"}]}, "null"),
        ("allof-string", {"allOf": [{"type": "string"}]}, "5"),
        ("allof-string-null-two", {"allOf": [{"type": "string"}, {"type": "null"}]}, "5"),
        ("anyof-string-constrained", {"anyOf": [{"type": "string", "minLength": 1}, {"type": "null"}]}, "null"),
        ("anyof-string-integer", {"anyOf": [{"type": "string"}, {"type": "integer"}]}, "5"),
        ("anyof-integer-null", {"anyOf": [{"type": "integer"}, {"type": "null"}]}, "null"),
        ("anyof-branch-enum", {"anyOf": [{"type": "string", "enum": ["a"]}, {"type": "null"}]}, "a"),
        ("anyof-branch-missing-type", {"anyOf": [{"minLength": 1}, {"type": "null"}]}, "x"),
        ("anyof-branch-type-list", {"anyOf": [{"type": ["string", "null"]}]}, "null"),
        ("both-unions", {"anyOf": [{"type": "string"}], "oneOf": [{"type": "string"}]}, "x"),
        ("union-empty", {"anyOf": []}, "x"),
        ("nullable-with-const-key", {"type": "string", "const": "x"}, "x"),
    ]:
        cases.append(param_case(name, schema, value))

    # _is_string_choice_union via _text_kinds/_decode_param.
    for name, schema, value in [
        ("choice-oneof-const", {"oneOf": [{"const": "a"}, {"const": "b"}]}, "a"),
        ("choice-oneof-enum-const", {"oneOf": [{"enum": ["x", "y"]}, {"const": "z"}]}, "z"),
        ("choice-anyof-const", {"anyOf": [{"const": "a"}, {"const": "b"}]}, "b"),
        ("choice-anyof-duplicate", {"anyOf": [{"const": "a"}, {"const": "a"}]}, "a"),
        ("choice-oneof-duplicate", {"oneOf": [{"const": "a"}, {"const": "a"}]}, "a"),
        ("choice-oneof-enum-dup-across", {"oneOf": [{"const": "same"}, {"enum": ["same", "other"]}]}, "same"),
        ("choice-missing-type", {"oneOf": [{"enum": ["a"]}, {"const": "b"}]}, "a"),
        ("choice-title-desc", {"title": "T", "description": "D",
                               "oneOf": [{"title": "t", "description": "d", "const": "a"}]}, "a"),
        ("choice-branch-extra-key", {"anyOf": [{"const": "x", "pattern": "^y"}, {"const": "z"}]}, "x"),
        ("choice-branch-type-integer", {"anyOf": [{"type": "integer", "const": "x"}, {"const": "z"}]}, "x"),
        ("choice-branch-both", {"anyOf": [{"enum": ["a"], "const": "a"}, {"const": "b"}]}, "a"),
        ("choice-branch-neither", {"anyOf": [{"type": "string"}, {"const": "b"}]}, "a"),
        ("choice-enum-empty", {"oneOf": [{"enum": []}, {"const": "b"}]}, "b"),
        ("choice-const-empty", {"oneOf": [{"const": ""}, {"const": "b"}]}, "b"),
        ("choice-const-nonstring", {"anyOf": [{"const": 2}, {"const": "z"}]}, "z"),
        ("choice-const-lt", {"anyOf": [{"const": "a<b"}, {"const": "z"}]}, "a<b"),
        ("choice-const-control", {"anyOf": [{"const": "a\x01b"}, {"const": "z"}]}, "a\x01b"),
        ("choice-const-del", {"anyOf": [{"const": "a\x7fb"}, {"const": "z"}]}, "a\x7fb"),
        ("choice-schema-extra-key", {"oneOf": [{"const": "a"}], "properties": {}}, "a"),
        ("choice-empty-list", {"oneOf": []}, "a"),
        ("choice-status-schema", STATUS["parameters"]["properties"]["status"], "deleted"),
        ("choice-status-null-word", STATUS["parameters"]["properties"]["status"], "null"),
    ]:
        cases.append(param_case(name, schema, value))

    # _is_bare_type_union via _text_kinds/_decode_param (BARE, test_tool_param_decode.py:99-110).
    for name, schema, value in [
        ("bare-day-date", {"anyOf": [{"type": "number"}, {"type": "string"}]}, "2026-12-10"),
        ("bare-day-year", {"anyOf": [{"type": "number"}, {"type": "string"}]}, "2026"),
        ("bare-day-null-word", {"anyOf": [{"type": "number"}, {"type": "string"}]}, "null"),
        ("bare-day-float-word", {"anyOf": [{"type": "number"}, {"type": "string"}]}, "1.5"),
        ("bare-nullable-year", {"anyOf": [{"type": "number"}, {"type": ["string", "null"]}]}, "2026"),
        ("bare-nullable-null", {"anyOf": [{"type": "number"}, {"type": ["string", "null"]}]}, "null"),
        ("bare-oneof", {"oneOf": [{"type": "number"}, {"type": "string"}]}, "2026"),
        ("bare-no-string", {"anyOf": [{"type": "number"}, {"type": "integer"}]}, "5"),
        ("bare-constrained", {"anyOf": [{"type": "number"}, {"type": "string", "maxLength": 4}]}, "2026"),
        ("bare-constrained-quoted", {"anyOf": [{"type": "number"}, {"type": "string", "maxLength": 4}]}, '"2026-12-10"'),
        ("bare-branch-title", {"anyOf": [{"type": "number", "title": "n"}, {"type": "string"}]}, "2026"),
        ("bare-branch-empty-type-list", {"anyOf": [{"type": "number"}, {"type": []}]}, "5"),
        ("bare-branch-nonstr-type-list", {"anyOf": [{"type": "number"}, {"type": [1]}]}, "5"),
        ("bare-branch-missing-type", {"anyOf": [{"type": "number"}, {"title": "s"}]}, "5"),
        ("bare-schema-type-key", {"type": "object", "anyOf": [{"type": "number"}, {"type": "string"}]}, "2026"),
        ("bare-schema-allof-key", {"allOf": [{"type": "string"}], "anyOf": [{"type": "number"}, {"type": "string"}]}, "2026"),
        ("bare-single-branch", {"anyOf": [{"type": ["number", "string"]}]}, "2026"),
        ("bare-listed-type-list", {"type": ["number", "string"]}, "2026-12-10"),
    ]:
        cases.append(param_case(name, schema, value))

    # String-or-object unions (_string_object_union, _object_text_types) and _may_reopen.
    msg = STRING_OBJECT["parameters"]["properties"]["message"]
    for name, value in [
        ("so-object", '{"a": 1}'),
        ("so-true", "true"),
        ("so-number", "42"),
        ("so-array", "[1]"),
        ("so-null-word", "null"),
        ("so-open-brace", "{"),
        ("so-draft-brace", "{draft}"),
        ("so-sentence", "a plain sentence"),
        ("so-quoted-string", '"{text}"'),
        ("so-empty", ""),
        ("so-multiline", "a\n\n## b"),
        ("so-stop", '{"type": "stop"}'),
        ("so-approve", '{"type": "approve"}'),
        ("so-braces-text", "text with {braces}"),
        ("so-double-brace", "{{name}}"),
        ("so-leading-space-object", '  {"type": "stop"}'),
        ("so-empty-object", "{}"),
        ("so-spaces-object", '{ "type": "stop" }'),
    ]:
        cases.append(param_case(name, msg, value))
    # _may_reopen edges on the same union (decoded is recorded too).
    for name, value in [
        ("so-mayreopen-brace-space", "{ draft }"),
        ("so-mayreopen-brace-eof", "{\n"),
        ("so-mayreopen-quoted", '"hello"'),
        ("so-mayreopen-plain", "hello"),
    ]:
        cases.append(param_case(name, msg, value))
    for name, schema, value in [
        ("so-nested-anyof", {"anyOf": [{"type": "string"}, {"anyOf": [{"type": "object"}]}]}, "42"),
        ("so-nested-anyof-object", {"anyOf": [{"type": "string"}, {"anyOf": [{"type": "object"}]}]}, '{"a": 1}'),
        ("so-type-list", {"type": ["string", "object"]}, "42"),
        ("so-allof-object", {"anyOf": [{"type": "string"}, {"allOf": [{"type": "object"}]}]}, "42"),
        ("so-integer-branch", {"anyOf": [{"type": "string"}, {"type": "integer"}]}, "42"),
        ("so-object-only", {"type": "object"}, '{"a": 1}'),
        ("mayreopen-none-schema", None, '{"a": 1}'),
        ("mayreopen-string-object-value", {"type": "string"}, '{"a": 1}'),
        ("mayreopen-integer", {"type": "integer"}, "42"),
    ]:
        cases.append(param_case(name, schema, value))

    # _tool_properties.
    cases.append(tool_case("props-simple-tool", TOOL))
    cases.append(tool_case("props-union", UNION))
    cases.append(tool_case("props-string-object", STRING_OBJECT))
    cases.append(tool_case("props-mcp-mixed", MCP_MIXED))
    cases.append(tool_case("props-bare", BARE))
    cases.append(tool_case("props-none-tool", None))
    cases.append(tool_case("props-empty-tool", {}))
    cases.append(tool_case("props-no-parameters", {"name": "f"}))
    cases.append(tool_case("props-parameters-list", {"name": "f", "parameters": ["x"]}))
    cases.append(tool_case("props-parameters-string", {"name": "f", "parameters": "foo"}))
    cases.append(tool_case("props-parameters-null", {"name": "f", "parameters": None}))
    cases.append(tool_case("props-null-with-oneof", {"name": "f", "parameters": {
        "properties": None, "oneOf": UNION["parameters"]["oneOf"], "$defs": UNION["parameters"]["$defs"]}}))
    for bad in (["a"], "foo", 1, True):
        cases.append(tool_case(f"props-nondict-{type(bad).__name__}", {"name": "f", "parameters": {
            "type": "object", "properties": bad, "oneOf": [{"type": "object", "properties": {"x": {"type": "string"}}}]}}))
    for ref, target in (("a~1b", "a/b"), ("a~0b", "a~b"), ("a~01b", "a~1b")):
        cases.append(tool_case(f"props-escaped-ref-{ref}", escaped_tool(ref, target)))

    # parse_tool_call (and streaming for the representative ones).
    cases.append(call_case("parse-tool-two", TOOL, [("path", "notes/x.txt"), ("one", "42")], stream=True))
    cases.append(call_case("parse-tool-null", TOOL, [("path", "null")], stream=True))
    cases.append(call_case("parse-bare-day", BARE, [("day", "2026-12-10")], stream=True))
    cases.append(call_case("parse-bare-nullable-null", BARE, [("nullable", "null")], stream=True))
    cases.append(call_case("parse-bare-constrained", BARE, [("constrained", "2026")]))
    cases.append(call_case("parse-union-create", UNION, [("mode", "create"), ("name", "123"), ("every", "8")], stream=True))
    cases.append(call_case("parse-union-view", UNION, [("mode", "view"), ("id", "42")]))
    cases.append(call_case("parse-so-true", STRING_OBJECT, [("message", "true")], stream=True))
    cases.append(call_case("parse-so-object", STRING_OBJECT, [("message", '{"type": "stop"}')], stream=True))
    cases.append(call_case("parse-so-repeated-objects", STRING_OBJECT,
                           [("message", '{"type": "stop"}'), ("message", '{"type": "approve"}')], stream=True))
    cases.append(call_case("parse-so-repeated-draft", STRING_OBJECT,
                           [("message", "{draft}"), ("message", "second")], stream=True))
    cases.append(call_case("parse-so-repeated-brace", STRING_OBJECT,
                           [("message", "{"), ("message", "second")], stream=True))
    cases.append(call_case("parse-edit-repeated-nonstr", EDIT,
                           [("file_path", "/tmp/a.v"), ("old_string", "x"), ("new_string", "y"),
                            ("replace_all", "false"), ("replace_all", "false"),
                            ("count", "3"), ("count", "3")], stream=True))
    cases.append(call_case("parse-edit-repeated-string", EDIT,
                           [("new_string", "a"), ("new_string", "b")], stream=True))
    cases.append(call_case("parse-status", STATUS, [("status", "deleted")], stream=True))
    cases.append(call_case("parse-status-null-word", STATUS, [("status", "null")]))
    for ref, target in (("a~1b", "a/b"), ("a~0b", "a~b"), ("a~01b", "a~1b")):
        tool = escaped_tool(ref, target)
        cases.append(call_case(f"parse-escaped-{ref}-number", tool, [("message", "42")], stream=True))
        cases.append(call_case(f"parse-escaped-{ref}-object", tool, [("message", '{"ok": 1}')]))
    # Non-dict properties: _tool_properties returns {} so parse decodes as undeclared.
    cases.append(call_case("parse-nondict-properties", {"name": "f", "parameters": {
        "type": "object", "properties": ["a"]}}, [("x", "42")]))
    return cases


def render(cases):
    return json.dumps({**HEADER, "cases": cases}, indent=1, sort_keys=True) + "\n"


def main():
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = render(build_cases())
    if args.check:
        if not OUT.exists() or OUT.read_text() != text:
            print(f"differs: {OUT.relative_to(REPO)}")
            sys.exit(1)
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(text)
        print(f"wrote {OUT.relative_to(REPO)}")
    sys.exit(0)


if __name__ == "__main__":
    main()
