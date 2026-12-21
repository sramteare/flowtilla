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
]


def render_case(name, messages, kwargs):
    case = {"name": name, "messages": messages, "kwargs": kwargs}
    try:
        out = T.render(messages, **kwargs)
        case["ok"] = True
        case["text"] = out
    except Exception as e:  # noqa: BLE001
        case["ok"] = False
        case["error"] = type(e).__name__
        case["message"] = str(e)
    return case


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
    calls = [{"name": e.call.name, "arguments": e.call.arguments} for e in events if e.kind == "tool_call"]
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
        "streamed": [streamed[i] for i in order],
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
