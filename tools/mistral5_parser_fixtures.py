#!/usr/bin/env python3
"""Golden fixtures: the Python reference's `Mistral5Parser` output (basalt v0.10.0).

The Python reference tree comes from the environment and nowhere else: `$BASALT_REF` must name
the Basalt v0.10.0 @ a4cfc94f7 checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/mistral5_parser_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file on disk (exit 1 on a
difference); regenerate, never edit by hand. Every text runs three ways - whole, one character
per delta, and deltas of three characters - and call-bearing texts also run with
`stream_tools=False`. The call id is not recorded (a fresh uuid4 per `ToolCall` in Python).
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

from serve.models.mistral5 import ARGS, CALL, EOS, THINK, THINK_END, Mistral5Parser

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-families/tests/data/mistral5/parser_corpus.json"
REL_SCRIPT = "tools/mistral5_parser_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/mistral5_parser_fixtures.py"
RUST_DIFFERS = {
    "nan_args": ("Python accepts NaN in json.loads, so the call is a tool_call with a nan; "
                 "serde_json rejects NaN, so Rust emits the content text instead"),
    "bigint_args": ("Python's json.loads keeps integers beyond 64 bits exact, so the call is a "
                    "tool_call with the exact integer; serde_json (without arbitrary_precision) "
                    "reads them as f64, so Rust's tool_call carries the f64"),
    "lone_surrogate_args": ("Python's json.loads accepts a lone \\u escape, so the call is a "
                            "tool_call; serde_json rejects a lone surrogate escape, so Rust "
                            "emits the content text instead"),
    "huge_float_args": ("Python's json.loads accepts 1e400 as inf, so the call is a tool_call "
                        "with inf; serde_json rejects numbers beyond f64, so Rust emits the "
                        "content text instead"),
    "deep_nesting_args": ("Python's json.loads accepts nesting beyond 128 levels, so the call is "
                          "a tool_call; serde_json stops at 128 levels, so Rust emits the "
                          "content text instead"),
    "neg_zero_args": ("Python's json.loads reads -0 as the integer 0, so the call is a "
                      "tool_call with 0; serde_json reads -0 as the float -0.0, so "
                      "Rust's tool_call carries -0.0"),
}


def _as_json(obj):
    """JSON-shaped: tuples as lists, everything else as it is (a NaN or inf float stays
    as it is, which `json.dumps` writes as the bare `NaN`/`Infinity` token Python's
    `json.loads` accepts; a lone surrogate stays as it is, written by `dumps` as its
    `\\uXXXX` escape)."""
    if isinstance(obj, (tuple, list)):
        return [_as_json(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _as_json(v) for k, v in obj.items()}
    return obj


def _rec_event(e):
    """An Event as recorded. ToolCall.id is left out: a fresh uuid4 per call, so recording
    it would make --check fail on every run."""
    return {"kind": e.kind, "text": e.text,
            "call": None if e.call is None else {"name": e.call.name, "arguments": _as_json(e.call.arguments)}}


def _run_case(name, text, deltas, stream_tools):
    p = Mistral5Parser(True, None, stream_tools)
    feeds = []
    for delta in deltas:
        feeds.append({"events": [_rec_event(e) for e in p.feed(delta)],
                      "state": p.state, "buf": p.buf})
    case = {"name": name, "stream_tools": stream_tools, "deltas": deltas,
            "feeds": feeds, "finish": [_rec_event(e) for e in p.finish()],
            "state_after_finish": p.state}
    for base, reason in RUST_DIFFERS.items():
        if name.startswith(base):
            case["rust_differs"] = reason
            break
    return case


# (name, text). Every non-ASCII or control character is an escape; the markers are the
# Python module's own constants, never retyped.
TEXTS = [
    ("plain_content", "Hello, world!"),
    ("leading_newlines", "\n\nHi"),
    ("only_newlines", "\n\n\n"),
    ("newlines_middle", "First line\nsecond\n\nthird"),
    ("think_answer", THINK + "reasoning here" + THINK_END + "answer"),
    ("think_empty", THINK + THINK_END + "x"),
    ("reasoning_never_closed", THINK + "still thinking"),
    ("think_after_content", "Some intro " + THINK + "hmm" + THINK_END + " done"),
    ("think_inside_reasoning", THINK + "a" + THINK + "b" + THINK_END + "ans"),
    ("stray_think_end", "Hello " + THINK_END + " world"),
    ("think_then_leading_newlines", THINK + "r" + THINK_END + "\n\nHi"),
    ("partial_think", "ans[TOO"),
    ("partial_think_end", "ans[/THI"),
    ("partial_eos", "ans</"),
    ("eos_partial_no_close", "ans</s"),
    ("eos_in_content", "Hello" + EOS + " world"),
    ("partial_call_marker", "ans[TOOL_C"),
    ("empty_text", ""),
    ("nonascii_content", "caf\u00e9 \u2014 \u6771\u4eac \U0001f642"),
    ("reasoning_nonascii", THINK + "r\u00e9sonnement \U0001f600" + THINK_END + "ok"),
    ("one_call", CALL + "get_weather" + ARGS + '{"city": "Paris"}'),
    ("two_calls", CALL + "get_weather" + ARGS + '{"city": "Paris"}'
     + CALL + "get_time" + ARGS + '{"city": "London"}'),
    ("call_after_reasoning", THINK + "think" + THINK_END + CALL + "f" + ARGS + '{"a": 1}'),
    ("content_then_call_lead", "Hi" + CALL + "f" + ARGS + '{"a": 1}'),
    ("lead_newlines_before_call", "\n\n" + CALL + "f" + ARGS + '{"a": 1}'),
    ("lead_trailing_newlines_before_call", "\nHi\n\n" + CALL + "f" + ARGS + '{"a": 1}'),
    ("after_content_trailing_newlines_before_call", "Hi there\n\n" + CALL + "f" + ARGS + '{"a": 1}'),
    ("name_spaces", CALL + "  get_weather  " + ARGS + '{"city": "Paris"}'),
    ("empty_args", CALL + "f" + ARGS),
    ("array_args", CALL + "f" + ARGS + "[]"),
    ("string_args", CALL + "f" + ARGS + '"x"'),
    ("invalid_json_args", CALL + "f" + ARGS + "{bad"),
    ("nan_args", CALL + "f" + ARGS + '{"a": NaN}'),
    ("bigint_args", CALL + "f" + ARGS + '{"a": 123456789012345678901234}'),
    ("lone_surrogate_args", CALL + "f" + ARGS + '{"a": "\\ud800"}'),
    ("huge_float_args", CALL + "f" + ARGS + '{"a": 1e400}'),
    ("deep_nesting_args", CALL + "f" + ARGS + '{"a": ' + "[" * 200 + "]" * 200 + "}"),
    ("neg_zero_args", CALL + "f" + ARGS + '{"a": -0}'),
    ("args_tool_calls_in_string", CALL + "f" + ARGS + '{"code": "[TOOL_CALLS]not_a_call", "x": 1}'
     + CALL + "g" + ARGS + '{"y": 2}'),
    ("args_tool_calls_in_string_only", CALL + "f" + ARGS + '{"code": "[TOOL_CALLS]"}'),
    ("escaped_quote_in_args", CALL + "f" + ARGS + '{"q": "a\\"b", "x": 1}'
     + CALL + "g" + ARGS + '{"y": 2}'),
    ("backslash_before_closing_quote", CALL + "f" + ARGS + '{"q": "a\\\\", "x": 1}'
     + CALL + "g" + ARGS + '{"y": 2}'),
    ("args_bracket_text", CALL + "f" + ARGS + '{"q": "[ARGS]"}'),
    ("call_args_multiline", CALL + "f" + ARGS + '{\n  "a": 1,\n  "b": [1, 2, 3]\n}'),
    ("call_no_args_marker", CALL + "abc"),
    ("call_alone", CALL),
    ("call_no_args_body", CALL + "f" + ARGS),
    ("empty_name_call", CALL + ARGS + '{"a": 1}'),
    ("whitespace_only_name", CALL + "   " + ARGS + "{}"),
    ("call_then_trailing_text", CALL + "f" + ARGS + '{"a": 1} trailing'),
    ("two_calls_second_bad", CALL + "f" + ARGS + '{"a": 1}' + CALL + "g" + ARGS + "{nope"),
    ("whitespace_name_args", CALL + "\t\r\x0b\x0c\x1c\x85\xa0\u2028get_weather\x1d\x1e\x1f "
     + ARGS + " \t{\"city\": \"Paris\"}\x0c\x85"),
    ("nonascii_name_args", CALL + "caf\u00e9_\u2600" + ARGS + '{"x": "h\u00e9llo \U0001f600"}'),
    ("forced_xml_reply", "<tool_call>\n<function=get_weather>\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</function>\n</tool_call>"),
    ("forced_opening_args", CALL + "get_weather" + ARGS + '{"city": "Paris"}'),
]


def build_cases():
    cases = []
    for name, text in TEXTS:
        stream_options = (True, False) if CALL in text else (True,)
        for suffix, deltas in (("", [text]),
                               ("/chars", list(text)),
                               ("/chunks3", [text[i:i + 3] for i in range(0, len(text), 3)])):
            for stream_tools in stream_options:
                case_name = name + suffix + ("" if stream_tools else "/nostream")
                cases.append(_run_case(case_name, text, deltas, stream_tools))
    return cases


def header():
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return {"generated_by": REL_SCRIPT, "command": COMMAND, "basalt_commit": commit}


def _escape_lone_surrogates(text):
    """A lone surrogate as its `\\uXXXX` escape, like `ensure_ascii` would write it.

    `json.dumps(..., ensure_ascii=False)` leaves a lone surrogate as a raw code
    point, which cannot be written as UTF-8. Recording it as the escape keeps
    the Python value visible in the corpus the way the bare `NaN`/`Infinity`
    tokens are: a form `serde_json` rejects, which the Rust test sanitizes
    before parsing the corpus.
    """
    return "".join("\\u%04x" % ord(c) if 0xD800 <= ord(c) <= 0xDFFF else c for c in text)


def dumps(obj):
    return _escape_lone_surrogates(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False)) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Golden fixtures: Mistral5Parser (basalt v0.10.0).")
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory, compare byte for byte with the file on disk")
    args = ap.parse_args()

    text = dumps({"header": header(), "cases": build_cases()})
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
