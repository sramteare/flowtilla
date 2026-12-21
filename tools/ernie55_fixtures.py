#!/usr/bin/env python3
"""Golden fixtures: the ERNIE 5.5 Flash (ernie55) dialect's render and parser.

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the Basalt v0.10.0 @ a4cfc94f7 checkout (the one with `.venv/bin/python`). There is no
default path - the tool refuses to guess one.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/ernie55_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file (exit 1 on a
difference); regenerate, never edit by hand.

Writes crates/flowtilla-families/tests/data/ernie55/goldens.json:

    {"header": {generated_by, command, basalt_commit, dialect},
     "renders": [{"name", "ok", "text" | "error", "message"}],
     "parsers": [{"name", "reasoning", "content", "calls", "streamed"}]}
     Each call records its `arguments` with non-finite floats and ints
     outside i64 tagged (`$py_float` / `$py_int`) and strings holding a
     lone surrogate tagged (`$py_str`, the lone surrogate spelled
     `\\uXXXX`), and its `arguments_json`, Python's exact `json.dumps`
     text with any lone surrogate spelled `\\uXXXX`. Each `streamed`
     text is likewise escaped: the file is UTF-8 and cannot hold a raw
     lone surrogate.

The render cases are conversations and kwargs through
`serve/models/ernie55.py::Ernie55Template.render`; the error cases record Python's exception
class and message. The parser cases are assistant text through
`serve/models/ernie55.py::Ernie55Parser.feed` and `serve/models/ernie55.py::Ernie55Parser.finish`
fed in pieces (the `cuts` of serve/tests/test_ernie55_dialect.py's `parse` helper), recorded
as the joined reasoning and content, the finished calls (name and arguments) and each call's
streamed `tool_args` text in `tool_start` order.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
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

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates" / "flowtilla-families" / "tests" / "data" / "ernie55" / "goldens.json"
REL_SCRIPT = "tools/ernie55_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/ernie55_fixtures.py"

from serve.models.ernie55 import (  # noqa: E402
    CALL, CALL_END, THINK, THINK_END, Ernie55Parser, Ernie55Template,
)

T = Ernie55Template()

TOOLS = [{
    "name": "calc",
    "parameters": {
        "type": "object",
        "properties": {
            "expr": {"type": "string"},
            "precision": {"type": "integer"},
            "verbose": {"type": "boolean"},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
    },
}]

WEATHER_TOOLS = [{
    "name": "get_weather",
    "description": "Weather lookup",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
    },
}]

# A tool with one integer, one number, one boolean and one string parameter:
# the typed keys of the Python-built-in cases below (and `unknown`, absent
# from its properties, is the untyped key).
WS_TOOLS = [{
    "name": "ws",
    "parameters": {
        "type": "object",
        "properties": {
            "count": {"type": "integer"},
            "ratio": {"type": "number"},
            "flag": {"type": "boolean"},
            "label": {"type": "string"},
        },
    },
}]

# (name, messages, kwargs)
RENDER_CASES = [
    ("simple_thinking_default", [{"role": "user", "content": "hi"}], {}),
    ("thinking_off", [{"role": "user", "content": "hi"}], {"enable_thinking": False}),
    ("thinking_zero_off", [{"role": "user", "content": "hi"}], {"enable_thinking": 0}),
    ("thinking_false_string_off", [{"role": "user", "content": "hi"}], {"enable_thinking": "false"}),
    ("system_and_effort_low", [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "2+2?"}], {"reasoning_effort": "low"}),
    ("system_and_effort_medium", [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "2+2?"}], {"reasoning_effort": "medium"}),
    ("system_and_effort_high", [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "2+2?"}], {"reasoning_effort": "high"}),
    ("effort_max_maps_high", [{"role": "user", "content": "hi"}], {"reasoning_effort": "max"}),
    ("effort_bogus", [{"role": "user", "content": "hi"}], {"reasoning_effort": "bogus"}),
    ("thinking_off_and_effort", [{"role": "user", "content": "hi"}], {"enable_thinking": False, "reasoning_effort": "low"}),
    ("empty_messages", [], {}),
    ("messages_not_a_list", "nope", {}),
    ("unsupported_role", [{"role": "developer", "content": "hi"}], {}),
    ("system_after_first", [{"role": "user", "content": "a"}, {"role": "system", "content": "b"}, {"role": "user", "content": "c"}], {}),
    ("assistant_thoughts_key", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "thoughts": "T1"},
    ], {}),
    ("assistant_reasoning_content", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "reasoning_content": "T1"},
    ], {}),
    ("assistant_inline_think", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": f"{THINK}inline{THINK_END}answer"},
    ], {}),
    ("assistant_inline_think_multiple", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": f"pre {THINK}one{THINK_END} mid {THINK}two{THINK_END} post"},
    ], {}),
    ("assistant_inline_think_no_close", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": f"{THINK}open ended"},
    ], {}),
    ("assistant_empty_reasoning", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "reasoning_content": "   "},
    ], {}),
    ("assistant_tool_calls_dict_args", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": {"a": 1, "b": "x"}}},
        ]},
    ], {}),
    ("assistant_tool_calls_string_args", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": '{"a": 1}'}},
        ]},
    ], {}),
    ("assistant_tool_calls_bare", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"name": "f", "arguments": {"a": True}},
        ]},
    ], {}),
    ("assistant_tool_calls_bad_args", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": "[1, 2]"}},
        ]},
    ], {}),
    ("assistant_tool_calls_unparsable_args", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": "not json"}},
        ]},
    ], {}),
    ("tool_first_message", [{"role": "tool", "content": "result"}], {}),
    ("consecutive_tools", [
        {"role": "user", "content": "q"},
        {"role": "tool", "content": "r1"},
        {"role": "tool", "content": "r2"},
    ], {}),
    ("tool_last_message", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
        {"role": "tool", "content": "r"},
    ], {}),
    ("content_parts", [{"role": "user", "content": [{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}]}], {}),
    ("content_none", [{"role": "user", "content": None}], {}),
    ("content_list_non_text", [{"role": "user", "content": [{"type": "image", "source": "x"}]}], {}),
    ("preserve_thinking_true", [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ans1", "reasoning_content": "THOUGHT-ONE"},
        {"role": "user", "content": "second"},
    ], {"preserve_thinking": True}),
    ("preserve_thinking_false", [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ans1", "reasoning_content": "THOUGHT-ONE"},
        {"role": "user", "content": "second"},
    ], {"preserve_thinking": False}),
    ("preserve_thinking_with_thinking_off", [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ans1", "reasoning_content": "THOUGHT-ONE"},
        {"role": "user", "content": "second"},
    ], {"enable_thinking": False, "preserve_thinking": True}),
    ("no_generation_prompt", [{"role": "user", "content": "hi"}], {"add_generation_prompt": False}),
    ("tools_bare", [{"role": "user", "content": "hi"}], {"tools": [{"name": "f", "parameters": {"type": "object"}}]}),
    ("tools_wrapped", [{"role": "user", "content": "hi"}], {"tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]}),
    ("tools_and_parallel_off", [{"role": "user", "content": "hi"}], {"tools": [{"name": "f"}], "parallel_tool_calls": False}),
    ("tools_empty_list", [{"role": "user", "content": "hi"}], {"tools": []}),
    ("tool_non_dict_skipped", [{"role": "user", "content": "hi"}], {"tools": ["not-a-dict", {"name": "f"}]}),
    ("sort_keys_false", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": {"z": 1, "a": 2}}},
        ]},
    ], {"sort_keys": False}),
    ("nested_values", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": {"obj": {"k": [1, "two", None, True]}, "n": 1.5}}},
        ]},
    ], {}),
    ("unicode_values", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": {"s": "héllo → 世界"}}},
        ]},
    ], {}),
    ("two_users_last_user_rule", [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "T1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2", "reasoning_content": "T2"},
    ], {}),
    ("assistant_with_calls_and_reasoning", [
        {"role": "user", "content": "Weather in Berlin and Munich?"},
        {"role": "assistant", "content": "Checking.", "reasoning_content": "call both cities", "tool_calls": [
            {"function": {"name": "get_weather", "arguments": {"city": "Berlin", "days": 2}}},
            {"function": {"name": "get_weather", "arguments": '{"city": "Munich", "days": 1}'}},
        ]},
        {"role": "tool", "content": "15C"},
        {"role": "tool", "content": "17C"},
    ], {"tools": WEATHER_TOOLS}),
    ("assistant_no_content_key", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": {}}}]},
    ], {}),
    ("assistant_content_missing_with_thoughts", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "thoughts": "only thoughts"},
    ], {}),
    # v0.10.0: test_empty_and_whitespace_string_tool_arguments - None, "", and
    # whitespace-only string arguments (and a missing arguments key) render as {}.
    ("test_empty_and_whitespace_string_tool_arguments_args_none", [
        {"role": "user", "content": "ping"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "ping", "arguments": None}},
        ]},
    ], {"enable_thinking": False}),
    ("test_empty_and_whitespace_string_tool_arguments_args_empty_string", [
        {"role": "user", "content": "ping"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "ping", "arguments": ""}},
        ]},
    ], {"enable_thinking": False}),
    ("test_empty_and_whitespace_string_tool_arguments_args_spaces", [
        {"role": "user", "content": "ping"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "ping", "arguments": "   "}},
        ]},
    ], {"enable_thinking": False}),
    ("test_empty_and_whitespace_string_tool_arguments_args_tab_newline_space", [
        {"role": "user", "content": "ping"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "ping", "arguments": "\t\n "}},
        ]},
    ], {"enable_thinking": False}),
    ("test_empty_and_whitespace_string_tool_arguments_args_missing", [
        {"role": "user", "content": "ping"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "ping"}},
        ]},
    ], {"enable_thinking": False}),
    # Python `str.strip()` with no argument: every `str.isspace()` character,
    # including U+001C-U+001F, U+0085, U+00A0 and U+3000, which Rust's `trim`
    # does not strip. Preserve-thinking is on in every case here.
    ("reasoning_only_1c_1f", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "reasoning_content": chr(0x1c) + chr(0x1f)},
    ], {"preserve_thinking": True}),
    ("reasoning_only_85", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "reasoning_content": chr(0x85)},
    ], {"preserve_thinking": True}),
    ("reasoning_only_3000", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "reasoning_content": chr(0x3000)},
    ], {"preserve_thinking": True}),
    ("reasoning_only_a0", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "reasoning_content": chr(0xa0)},
    ], {"preserve_thinking": True}),
    ("reasoning_padded_1c_1f", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "reasoning_content": " " + chr(0x1c) + " x " + chr(0x1f) + " "},
    ], {"preserve_thinking": True}),
    # `arguments.strip()` decides the empty string case; `json.loads` then
    # takes only " \t\n\r" as whitespace, so U+001F around `{}` is an error
    # while U+001C and U+2028 alone are blank.
    ("tool_args_string_1c", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": chr(0x1c)}},
        ]},
    ], {}),
    ("tool_args_string_2028", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": chr(0x2028)}},
        ]},
    ], {}),
    ("tool_args_string_1f_braces_1f", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": chr(0x1f) + "{}" + chr(0x1f)}},
        ]},
    ], {}),
    # `str(fn["name"])`: None, True, a number, a list and a dict are their
    # Python repr, not JSON.
    ("tool_name_none", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": None, "arguments": {}}},
        ]},
    ], {}),
    ("tool_name_true", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": True, "arguments": {}}},
        ]},
    ], {}),
    ("tool_name_3", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": 3, "arguments": {}}},
        ]},
    ], {}),
    ("tool_name_1_5", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": 1.5, "arguments": {}}},
        ]},
    ], {}),
    ("tool_name_list", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": [1, "a"], "arguments": {}}},
        ]},
    ], {}),
    ("tool_name_dict", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": {"k": 1}, "arguments": {}}},
        ]},
    ], {}),
    # `str(k)` for a dict (not string) argument: single-key cases, so the
    # `sorted(arguments)` order cannot hide a spelling difference. The
    # stored messages carry the key as its `str()` spelling (see
    # `_stored_messages`); the render is taken from the original key.
    ("tool_key_none", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": {None: "v"}}},
        ]},
    ], {}),
    ("tool_key_true", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": {True: "v"}}},
        ]},
    ], {}),
    ("tool_key_3", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": {3: "v"}}},
        ]},
    ], {}),
    ("tool_key_1_5", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": {1.5: "v"}}},
        ]},
    ], {}),
    # `str(item.get("text", ""))` for a content part.
    ("content_part_text_none", [{"role": "user", "content": [{"type": "text", "text": None}]}], {}),
    ("content_part_text_false", [{"role": "user", "content": [{"type": "text", "text": False}]}], {}),
    ("content_part_text_2", [{"role": "user", "content": [{"type": "text", "text": 2}]}], {}),
    # `body.strip("\n")` strips exactly newline characters from the joined
    # turns; the content's own leading/trailing newlines and CRLFs stay.
    ("body_content_newlines", [{"role": "user", "content": "\n\nq\n\n"}], {}),
    ("body_content_crlf", [{"role": "user", "content": "\r\nq\r\n"}], {}),
    # Python `json.loads` number semantics in string tool-call arguments:
    # non-finite constants, overflowing floats, `-0` (the int 0), big ints
    # and `1e20` (a float) render as Python's `json.dumps` spells them; a
    # string `"NaN"` stays quoted. The lone surrogate renders as the
    # surrogate itself in Python; the golden stores its escape spelling.
    ("render_args_nan", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": '{"x": NaN}'}},
        ]},
    ], {}),
    ("render_args_infinity_pair", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": '{"x": [Infinity, -Infinity]}'}},
        ]},
    ], {}),
    ("render_args_overflow", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": '{"x": 1e400}'}},
        ]},
    ], {}),
    ("render_args_neg_zero_int", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": '{"x": -0}'}},
        ]},
    ], {}),
    ("render_args_big_int", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": '{"x": 99999999999999999999}'}},
        ]},
    ], {}),
    ("render_args_float_1e20", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": '{"x": 1e20}'}},
        ]},
    ], {}),
    ("render_args_string_nan", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": '{"x": "NaN"}'}},
        ]},
    ], {}),
    ("render_args_lone_surrogate", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": '{"x": "\\ud800"}'}},
        ]},
    ], {}),
]


def _stored_messages(messages):
    """The messages as the goldens file can hold them.

    A tool call's argument keys as their `str()` spelling: serde_json object
    keys are strings, so a non-string Python key (None, True, 3, 1.5) cannot
    survive the file, while the render uses only `str(k)`, so the spelling is
    the render-relevant key. Nested argument values keep their keys:
    `json.dumps` in `_json` coerces them the same way the file does.
    """
    if not isinstance(messages, list):
        return messages
    stored = []
    for msg in messages:
        if not isinstance(msg, dict) or not isinstance(msg.get("tool_calls"), list):
            stored.append(msg)
            continue
        calls = []
        for call in msg["tool_calls"]:
            if not isinstance(call, dict):
                calls.append(call)
                continue
            fn = call.get("function") if isinstance(call.get("function"), dict) else call
            assert isinstance(fn, dict)
            if not isinstance(fn.get("arguments"), dict):
                calls.append(call)
                continue
            fn_stored = dict(fn, arguments={str(k): v for k, v in fn["arguments"].items()})
            calls.append(dict(call, function=fn_stored) if "function" in call else fn_stored)
        stored.append(dict(msg, tool_calls=calls))
    return stored


def _escape_lone_surrogates(text):
    """Lone surrogates as their `\\uXXXX` spelling.

    `json.dumps(..., ensure_ascii=False)` leaves a lone surrogate as a raw
    code point, which cannot be written as UTF-8 (and `serde_json` refuses
    the escape), so the golden stores the escape spelling. The goldens
    test's `RENDER_DEVIATIONS` handles the render case, and `_tagged_value`
    / `parse_case` use the same spelling for a parser argument, its
    `arguments_json` and its `streamed` text.
    """
    return "".join(f"\\u{ord(c):04x}" if 0xD800 <= ord(c) <= 0xDFFF else c for c in text)


def render_case(name, messages, kwargs):
    case = {"name": name, "messages": _stored_messages(messages), "kwargs": kwargs}
    try:
        out = T.render(messages, **kwargs)
        case["ok"] = True
        case["text"] = _escape_lone_surrogates(out)
    except Exception as e:  # noqa: BLE001
        case["ok"] = False
        case["error"] = type(e).__name__
        case["message"] = str(e)
    return case


def _tagged_value(value):
    """A decoded argument as the goldens file can hold it.

    A non-finite float becomes `{"$py_float": "NaN" | "Infinity" |
    "-Infinity"}` and an int outside i64 becomes `{"$py_int": "<digits>"}`,
    so a str `"NaN"` and a float NaN differ in the file. A `str` holding
    a code point in U+D800..U+DFFF becomes `{"$py_str": "<the text with
    each lone surrogate spelled `\\uXXXX`>"}` (see
    `_escape_lone_surrogates`): the file is UTF-8 and cannot hold a raw
    lone surrogate, while Python keeps it. The call's `arguments_json`
    (Python's exact `json.dumps` text, lone surrogates escaped the same
    way) is recorded alongside; the Rust final `serde_json::Value`
    cannot hold a tagged value, which the goldens test names as a
    deviation.
    """
    if isinstance(value, str) and any(0xD800 <= ord(c) <= 0xDFFF for c in value):
        return {"$py_str": _escape_lone_surrogates(value)}
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return {"$py_float": "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")}
    if isinstance(value, int) and not -(1 << 63) <= value < (1 << 63):
        return {"$py_int": str(value)}
    if isinstance(value, dict):
        return {k: _tagged_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_tagged_value(v) for v in value]
    return value


def parse_case(name, text, thinking=True, cuts=None, tools=None, stream_tools=True):
    p = Ernie55Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)
    cuts = cuts or []
    pieces, last = [], 0
    for c in cuts + [len(text)]:
        pieces.append(text[last:c])
        last = c
    events = []
    for piece in pieces:
        events += p.feed(piece)
    events += p.finish()
    reasoning = "".join(e.text for e in events if e.kind == "reasoning")
    content = "".join(e.text for e in events if e.kind == "content")
    calls = [
        {
            "name": e.call.name,
            "arguments": _tagged_value(e.call.arguments),
            "arguments_json": _escape_lone_surrogates(
                json.dumps(e.call.arguments, ensure_ascii=False)),
        }
        for e in events
        if e.kind == "tool_call"
    ]
    streamed, order = {}, []
    for e in events:
        if e.kind == "tool_start":
            streamed[e.call.id] = ""
            order.append(e.call.id)
        elif e.kind == "tool_args":
            streamed[e.call.id] += e.text
    return {
        "name": name,
        "text": text,
        "thinking": thinking,
        "cuts": cuts,
        "tools": tools,
        "stream_tools": stream_tools,
        "reasoning": reasoning,
        "content": content,
        "calls": calls,
        "streamed": [_escape_lone_surrogates(streamed[i]) for i in order],
    }


# (name, thinking, text, tools)
PARSER_CASES = [
    ("reasoning_and_content", True, f"step 1\nstep 2{THINK_END}The answer is 42.", None),
    ("no_thinking_mode", False, "Direct answer.", None),
    ("thinking_directly_into_call", True, f"need calc{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">x</parameter></invoke>\n{CALL_END}", TOOLS),
    ("non_call_block_falls_back_to_content", True, f"{THINK_END}{CALL}not an invoke", None),
    # The truncated value is the first three letters of "hello" (the Python
    # test's cut-off value), split across two literals so `typos` does not
    # read the cut-off fragment as a misspelling.
    ("truncated_call_closes_streamed_json", True, f'{THINK_END}{CALL}\n<invoke name="calc"><parameter name="expr">he' + 'l', TOOLS),
    ("call_no_parameters", True, f'{THINK_END}{CALL}\n<invoke name="calc"></invoke>\n{CALL_END}', TOOLS),
    ("call_whitespace_between", True, f'{THINK_END}{CALL}\n\n  <invoke name="calc"><parameter name="expr">1</parameter></invoke>   \n{CALL_END}', TOOLS),
    ("call_no_close_finish", True, f'{THINK_END}{CALL}\n<invoke name="calc"><parameter name="expr">1</parameter></invoke>\n', TOOLS),
    ("value_with_quotes", True, f'{THINK_END}{CALL}\n<invoke name="calc"><parameter name="expr">say "hi"</parameter></invoke>\n{CALL_END}', TOOLS),
    ("value_with_backslash", True, f'{THINK_END}{CALL}\n<invoke name="calc"><parameter name="expr">a\\\\b</parameter></invoke>\n{CALL_END}', TOOLS),
    ("value_newline", True, f'{THINK_END}{CALL}\n<invoke name="calc"><parameter name="expr">line1\nline2</parameter></invoke>\n{CALL_END}', TOOLS),
    ("unknown_param_no_schema", True, f'{THINK_END}{CALL}\n<invoke name="unknown"><parameter name="x">5</parameter></invoke>\n{CALL_END}', TOOLS),
    ("finish_in_reasoning", True, f"{THINK}still thinking", None),
    ("finish_in_content", True, f"{THINK_END}partial answer", None),
    ("finish_mid_invoke", True, f'{THINK_END}{CALL}\n<invoke name="calc"><parameter name="expr">1</parameter><par', TOOLS),
    ("empty_text", True, "", None),
    ("only_think_end", True, THINK_END, None),
    ("think_tags_only", True, f"{THINK}{THINK_END}", None),
    ("no_thinking_call", False, f'{CALL}\n<invoke name="calc"><parameter name="expr">7</parameter></invoke>\n{CALL_END}', TOOLS),
    ("no_tools_call_still_parses", False, f'{CALL}\n<invoke name="calc"><parameter name="expr">7</parameter></invoke>\n{CALL_END}', None),
]

# Cases fed at several split boundaries (the Python test's step loop).
SPLIT_CASES = [
    ("reopened_think_in_reasoning", True, f"{THINK}thought 1{THINK_END}part 1{THINK}thought 2{THINK_END}part 2{THINK_END}"),
    ("reopened_think_no_thinking", False, f"pre{THINK}hidden thought{THINK_END}post{THINK_END}"),
    ("stray_think_end_after_call", True, f"r1{THINK_END}c1{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></invoke>\n{CALL_END}{THINK}r2{THINK_END}c2"),
    ("malformed_call_then_think_no_thinking", False, f"{CALL}not-a-call{THINK}hidden{THINK_END}after"),
    ("malformed_invoke_then_think_no_thinking", False, f"{CALL}<invoke name=\"broken\"{THINK}hidden{THINK_END}after"),
]

# v0.10.0 parser cases, named after the Python test each mirrors. Each text is
# fed whole and at the existing SPLIT_CASES step cuts (1, 2, 3, 7); step 1000
# yields cuts=[] for every text here, so the whole-feed case is that pattern.
# (name, thinking, text, tools)
V010_CASES = [
    # test_missing_invoke_end_before_call_end_emits_call_and_trailing_content:
    # a `</tool_call>` inside an invoke closes it and trailing text is content.
    ("test_missing_invoke_end_before_call_end_emits_call_and_trailing_content_calc_expr",
     True, f'{THINK_END}{CALL}\n<invoke name="calc"><parameter name="expr">2+2</parameter>\n{CALL_END}Hello', TOOLS),
    ("test_missing_invoke_end_before_call_end_emits_call_and_trailing_content_ping_no_parameters",
     True, f'{THINK_END}{CALL}\n<invoke name="ping">\n{CALL_END}Hello', TOOLS),
    ("test_missing_invoke_end_before_call_end_emits_call_and_trailing_content_second_invoke_missing_end",
     True, f'{THINK_END}{CALL}\n<invoke name="calc"><parameter name="expr">1</parameter></invoke>\n'
           f'<invoke name="calc"><parameter name="expr">2</parameter>{CALL_END}Hello', TOOLS),
    # test_stray_or_malformed_text_inside_invoke_recovers_without_stall:
    # malformed parameter tags and unexpected text inside an invoke recover
    # (streamed JSON closed, no tool_call) instead of stalling.
    ("test_stray_or_malformed_text_inside_invoke_recovers_without_stall_stray_text",
     False, f'{CALL}\n<invoke name="calc"><parameter name="expr">1+1</parameter>oops stray text', TOOLS),
    ("test_stray_or_malformed_text_inside_invoke_recovers_without_stall_malformed_parameter_tag",
     False, f'{CALL}\n<invoke name="calc"><parameter bad="1">1</parameter>Hello after.', TOOLS),
    ("test_stray_or_malformed_text_inside_invoke_recovers_without_stall_extra_close_tag",
     False, f'{CALL}\n<invoke name="calc"><parameter name="expr">1</parameter></extra>Hello', TOOLS),
    ("test_stray_or_malformed_text_inside_invoke_recovers_without_stall_invalid_close_tag",
     False, f'{CALL}\n<invoke name="calc"><parameter name="expr">1</parameter></invalid>Hello', TOOLS),
    ("test_stray_or_malformed_text_inside_invoke_recovers_without_stall_impossible_tag",
     False, f'{CALL}\n<invoke name="calc"><parameter name="expr">1</parameter><impossible>Hello', TOOLS),
    ("test_stray_or_malformed_text_inside_invoke_recovers_without_stall_second_invoke_after_unclosed",
     False, f'{CALL}\n<invoke name="broken">\n<invoke name="calc"><parameter name="expr">2</parameter></invoke>\n{CALL_END}', TOOLS),
    # test_missing_call_end_after_invoke_does_not_leak_opener: a block with a
    # call followed by stray text, with no `</tool_call>`, keeps the call and
    # the stray text as content.
    ("test_missing_call_end_after_invoke_does_not_leak_opener_newline_answer",
     True, f'{THINK_END}{CALL}\n<invoke name="calc"><parameter name="expr">1</parameter></invoke>\nAnswer text', TOOLS),
    ("test_missing_call_end_after_invoke_does_not_leak_opener_direct_answer",
     True, f'{THINK_END}{CALL}\n<invoke name="calc"><parameter name="expr">1</parameter></invoke>Answer text', TOOLS),
    ("test_missing_call_end_after_invoke_does_not_leak_opener_eof_newline",
     True, f'{THINK_END}{CALL}\n<invoke name="calc"><parameter name="expr">1</parameter></invoke>\n', TOOLS),
    ("test_missing_call_end_after_invoke_does_not_leak_opener_think_after_invoke",
     True, f'{THINK_END}{CALL}\n<invoke name="calc"><parameter name="expr">1</parameter></invoke>\n'
           f'{THINK}more thought{THINK_END}Answer text', TOOLS),
    # test_uncalled_block_preserves_literal_text_and_resets_per_block: a
    # block with no call keeps its literal text, and the next block starts clean.
    ("test_uncalled_block_preserves_literal_text_and_resets_per_block_uncalled_block",
     True, f"{THINK_END}{CALL}not a call", None),
    ("test_uncalled_block_preserves_literal_text_and_resets_per_block_prose_opener_before_call",
     False, f'Use {CALL} to call tools.\n{CALL}\n<invoke name="calc"><parameter name="expr">1</parameter></invoke>\n{CALL_END}', TOOLS),
    ("test_uncalled_block_preserves_literal_text_and_resets_per_block_trailing_opener_after_call",
     False, f'{CALL}\n<invoke name="calc"><parameter name="expr">1</parameter></invoke>\n{CALL_END} see {CALL}<inv', TOOLS),
    # No named Python test: the v0.10.0 INVOKE_HEAD / `_head_prefix` change
    # (`[ \t]+` separator, `>` / newline excluded from the name).
    ("test_invoke_head_tab",
     False, f'{CALL}\n<invoke\tname="calc"><parameter name="expr">1</parameter></invoke>\n{CALL_END}', TOOLS),
    ("test_invoke_head_gt_in_name",
     False, f'{CALL}\n<invoke name="ca>lc"><parameter name="expr">1</parameter></invoke>\n{CALL_END}', TOOLS),
    ("test_invoke_head_newline_in_name",
     False, f'{CALL}\n<invoke name="ca\nlc"><parameter name="expr">1</parameter></invoke>\n{CALL_END}', TOOLS),
]

# Python-built-in cases: `lstrip()` with no argument before the four tags
# (every `str.isspace()` character, not only Rust's whitespace set),
# `_decode_param`'s `strip()` / `json.loads` for typed and untyped keys,
# and a text value carrying U+2028 and NUL. Each is fed whole and at the
# existing step cuts (1, 2, 3, 7) in `build()`.
W_CASES = []
for _label, _ws in [
    ("1c", chr(0x1c)), ("85", chr(0x85)), ("3000", chr(0x3000)),
    ("a0", chr(0xa0)), ("0b", chr(0x0b)), ("0c", chr(0x0c)),
]:
    W_CASES.append((
        f"ws_before_invoke_{_label}", True,
        f'{THINK_END}{CALL}{_ws}<invoke name="ws"><parameter name="count">1</parameter></invoke>\n{CALL_END}',
        WS_TOOLS))
    W_CASES.append((
        f"ws_before_parameter_{_label}", True,
        f'{THINK_END}{CALL}\n<invoke name="ws">{_ws}<parameter name="count">1</parameter></invoke>\n{CALL_END}',
        WS_TOOLS))
    W_CASES.append((
        f"ws_before_invoke_end_{_label}", True,
        f'{THINK_END}{CALL}\n<invoke name="ws"><parameter name="count">1</parameter>{_ws}</invoke>\n{CALL_END}',
        WS_TOOLS))
    W_CASES.append((
        f"ws_before_call_end_{_label}", True,
        f'{THINK_END}{CALL}\n<invoke name="ws"><parameter name="count">1</parameter></invoke>{_ws}{CALL_END}',
        WS_TOOLS))
for _key, _kind in [("count", "integer"), ("ratio", "number"), ("flag", "boolean"), ("unknown", "untyped")]:
    for _vlabel, _value in [
        ("space_null", " null "), ("1c_null", chr(0x1c) + "null" + chr(0x1c)),
        ("NaN", "NaN"), ("Infinity", "Infinity"), ("-Infinity", "-Infinity"),
    ]:
        W_CASES.append((
            f"decode_{_kind}_{_key}_{_vlabel}", True,
            f'{THINK_END}{CALL}\n<invoke name="ws"><parameter name="{_key}">{_value}</parameter></invoke>\n{CALL_END}',
            WS_TOOLS))
# Python `json.loads` number semantics in decoded parameters: non-finite
# constants nested in a value, an overflowing number, `-0` (the int 0)
# and `-0.0` (a float), a big int, and `"NaN"` as JSON text (a string, not
# a float) - for an untyped key and an integer-typed key.
for _key, _kind in [("unknown", "untyped"), ("count", "integer")]:
    for _vlabel, _value in [
        ("list_nan", "[NaN]"), ("object_infinity", '{"a": Infinity}'),
        ("overflow", "1e400"), ("neg_zero_int", "-0"), ("neg_zero_float", "-0.0"),
        ("big_int", "99999999999999999999"), ("string_nan", '"NaN"'),
    ]:
        W_CASES.append((
            f"decode_pyjson_{_kind}_{_key}_{_vlabel}", True,
            f'{THINK_END}{CALL}\n<invoke name="ws"><parameter name="{_key}">{_value}</parameter></invoke>\n{CALL_END}',
            WS_TOOLS))
# Python `json.loads` of `"\ud800"` (backslash-u as literal characters)
# decodes to a string holding a lone surrogate, which Python keeps; the
# Rust port cannot hold it in a `String` and falls back to the raw text.
W_CASES.append((
    "decode_pyjson_untyped_unknown_lone_surrogate", True,
    f'{THINK_END}{CALL}\n<invoke name="ws"><parameter name="unknown">"\\ud800"</parameter></invoke>\n{CALL_END}',
    WS_TOOLS))
_ws_special = "x" + chr(0x2028) + "y" + chr(0x00) + "z"
W_CASES.append((
    "value_2028_and_nul_label", True,
    f'{THINK_END}{CALL}\n<invoke name="ws"><parameter name="label">{_ws_special}</parameter></invoke>\n{CALL_END}',
    WS_TOOLS))
W_CASES.append((
    "value_2028_and_nul_unknown", True,
    f'{THINK_END}{CALL}\n<invoke name="ws"><parameter name="unknown">{_ws_special}</parameter></invoke>\n{CALL_END}',
    WS_TOOLS))

# The parallel-calls case at three split regimes (the Python test's cuts).
PARALLEL_TEXT = (
    f"let me compute{THINK_END}Running tools."
    f'{CALL}\n'
    f'<invoke name="calc"><parameter name="expr">123</parameter>'
    f'<parameter name="precision">4</parameter>'
    f'<parameter name="verbose">true</parameter>'
    f'<parameter name="tags">["a", "b"]</parameter></invoke>\n'
    f'<invoke name="calc"><parameter name="expr">2+2</parameter></invoke>\n'
    f'{CALL_END}'
)


def build():
    renders = [render_case(name, messages, kwargs) for name, messages, kwargs in RENDER_CASES]

    parsers = []
    for name, thinking, text, tools in PARSER_CASES:
        parsers.append(parse_case(name, text, thinking=thinking, tools=tools))
    for name, thinking, text in SPLIT_CASES:
        for step in (1, 2, 3, 7, 1000):
            cuts = list(range(step, len(text), step))
            parsers.append(parse_case(f"{name}_step{step}", text, thinking=thinking, cuts=cuts, tools=TOOLS))
    for name, thinking, text, tools in V010_CASES:
        parsers.append(parse_case(name, text, thinking=thinking, tools=tools))
        for step in (1, 2, 3, 7):
            cuts = list(range(step, len(text), step))
            parsers.append(parse_case(f"{name}_step{step}", text, thinking=thinking, cuts=cuts, tools=tools))
    for name, thinking, text, tools in W_CASES:
        parsers.append(parse_case(name, text, thinking=thinking, tools=tools))
        for step in (1, 2, 3, 7):
            cuts = list(range(step, len(text), step))
            parsers.append(parse_case(f"{name}_step{step}", text, thinking=thinking, cuts=cuts, tools=tools))
    rng = random.Random(42)
    for i, cuts in enumerate([[], list(range(1, len(PARALLEL_TEXT))), sorted(rng.sample(range(1, len(PARALLEL_TEXT)), 25))]):
        parsers.append(parse_case(f"parallel_calls_cuts{i}", PARALLEL_TEXT, thinking=True, cuts=cuts, tools=TOOLS))
    parsers.append(parse_case("parallel_calls_no_stream", PARALLEL_TEXT, thinking=True, tools=TOOLS, stream_tools=False))

    return {"renders": renders, "parsers": parsers}


def header():
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return {
        "generated_by": REL_SCRIPT,
        "command": COMMAND,
        "basalt_commit": commit,
        "dialect": "ernie55",
    }


def main():
    ap = argparse.ArgumentParser(
        description="Golden fixtures: the Python reference's parse/render output for ERNIE 5.5.")
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory, compare byte for byte with the file on disk")
    args = ap.parse_args()

    text = json.dumps({"header": header(), **build()}, ensure_ascii=False, indent=1) + "\n"
    path = OUT
    if args.check:
        try:
            on_disk = path.read_text(encoding="utf-8")
        except OSError:
            sys.exit(f"--check: missing file {path}")
        if on_disk != text:
            sys.exit(f"--check: {path} differs from the regenerated goldens")
        print("--check: goldens match")
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
