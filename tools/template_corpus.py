#!/usr/bin/env python3
"""Generate the chat-template parity corpus for crates/basalt-models.

The reference tree is taken from the environment: `$BASALT_REF`, defaulting to
Basalt, tree basalt-slots-live.

Run with the reference's own venv so that jinja2 and the reference package are the ones the
Rust port has to match:

    $BASALT_REF/.venv/bin/python -I tools/template_corpus.py

It imports the Python reference's ChatTemplate (serve/frontend.py) and writes
crates/basalt-models/tests/fixtures/template_corpus.json: one entry per (template, case) with
the rendered string, or {"error": <message>} when the template refuses the messages.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_REF = os.environ.get("BASALT_REF")
if not _REF:
    print(f"usage: BASALT_REF=<Basalt checkout> python3 tools/{Path(__file__).name}", file=sys.stderr)
    sys.exit(2)
REPO = Path(_REF)
sys.path.insert(0, str(REPO))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "crates" / "basalt-models" / "tests" / "fixtures" / "template_corpus.json"

TEMPLATE_FILES = [REPO / "serve" / "chat_template.jinja"] + sorted(
    (REPO / "serve" / "tests" / "fixtures").glob("*.jinja")
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Return the weather for a city. Ünïcödé ✓",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "city name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit", "kelvin"]},
                    "lat": {"type": "number", "minimum": -90.0, "maximum": 90.0},
                    "scale": {"type": "number", "default": 1.0},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_code",
            "description": "Run python",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "timeout": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 100.0},
                },
                "required": ["code", "timeout"],
            },
        },
    },
]

ARGS_DICT = {
    "query": "café \"quoted\" <tag> & é",
    "temp": 0.1,
    "small": 1e-05,
    "one": 1.0,
    "hundred": 100.0,
    "nested": {"items": [1, 2.5, "x", None, True], "ratio": 0.1, "big": 1.0e10},
    "unicode": "日本語テキスト",
    "empty_list": [],
    "empty_map": {},
}

USER_MSG = {"role": "user", "content": "hi"}


def case(name, messages, tools=None, agp=True, kwargs=None):
    return {
        "case": name,
        "messages": messages,
        "tools": tools,
        "add_generation_prompt": agp,
        "kwargs": kwargs or {},
    }


CASES = [
    case("user_one_turn", [USER_MSG]),
    case("user_one_turn_no_agp", [USER_MSG], agp=False),
    case("user_empty_content", [{"role": "user", "content": ""}]),
    case("user_content_none", [{"role": "user", "content": None}]),
    case("user_unicode", [{"role": "user", "content": "héllo 世界 ✓ \"q\" 's' <b>&\nline2"}]),
    case("user_literal_special_token", [{"role": "user", "content": "say <|im_end|> please"}]),
    case("system_user", [{"role": "system", "content": "You are helpful."}, USER_MSG]),
    case("developer_user", [{"role": "developer", "content": "dev instructions"}, USER_MSG]),
    case("two_system_messages", [
        {"role": "system", "content": "first"},
        {"role": "system", "content": "second"},
        USER_MSG,
    ]),
    case("system_after_user", [USER_MSG, {"role": "system", "content": "late"}]),
    case("multi_turn", [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "1+1?"},
        {"role": "assistant", "content": "2"},
        {"role": "user", "content": "and 2+2?"},
    ]),
    case("multi_turn_no_agp", [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ], agp=False),
    case("assistant_reasoning_content", [
        {"role": "user", "content": "think"},
        {"role": "assistant", "content": "answer", "reasoning_content": "  the reasoning  "},
    ]),
    case("assistant_reasoning_content_empty", [
        {"role": "user", "content": "think"},
        {"role": "assistant", "content": "answer", "reasoning_content": ""},
    ]),
    case("assistant_reasoning_content_not_string", [
        {"role": "user", "content": "think"},
        {"role": "assistant", "content": "answer", "reasoning_content": {"a": 1}},
    ]),
    case("assistant_empty_content", [{"role": "assistant", "content": ""}]),
    case("tool_calls_dict_args", [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": ARGS_DICT}},
        ]},
    ]),
    case("tool_calls_dict_args_with_content", [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "Let me check.", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": ARGS_DICT}},
        ]},
    ]),
    case("tool_calls_multiple", [
        {"role": "user", "content": "two calls"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}},
            {"id": "c2", "type": "function", "function": {"name": "run_code", "arguments": {"code": "print(1)", "timeout": 1.0}}},
        ]},
    ]),
    case("tool_calls_json_string_empty", [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": ""}},
        ]},
    ]),
    case("tool_calls_json_string_nonempty", [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}},
        ]},
    ]),
    case("tool_calls_missing_name", [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"arguments": {"a": 1}}},
        ]},
    ]),
    case("tool_calls_args_list", [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": [1, 2]}},
        ]},
    ]),
    case("tool_result", [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "sunny 21.5"},
    ]),
    case("tool_result_consecutive", [
        {"role": "user", "content": "two tools"},
        {"role": "tool", "tool_call_id": "c1", "content": "first"},
        {"role": "tool", "tool_call_id": "c2", "content": "second"},
        {"role": "user", "content": "thanks"},
    ]),
    case("tool_result_last", [
        {"role": "user", "content": "x"},
        {"role": "tool", "tool_call_id": "c1", "content": "only tool"},
    ]),
    case("tool_response_in_user_content", [
        {"role": "user", "content": "x"},
        {"role": "user", "content": "<tool_response>\nsunny\n</tool_response>"},
    ]),
    case("content_list_text", [
        {"role": "user", "content": [{"type": "text", "text": "part one"}, {"type": "text", "text": "part two"}]},
    ]),
    case("content_list_image", [
        {"role": "user", "content": [
            {"type": "text", "text": "what is this?"},
            {"type": "image", "image": "data:..."},
        ]},
    ]),
    case("content_list_image_url", [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://x/y.png"}}]},
    ]),
    case("content_list_video", [
        {"role": "user", "content": [{"type": "video", "video": "data:..."}]},
    ]),
    case("content_list_mixed", [
        {"role": "user", "content": [
            {"type": "text", "text": "a"},
            {"type": "image", "image": "x"},
            {"type": "text", "text": "b"},
            {"type": "video", "video": "y"},
        ]},
    ]),
    case("content_list_system_image", [
        {"role": "system", "content": [{"type": "image", "image": "x"}]},
        USER_MSG,
    ]),
    case("content_list_unknown_item", [
        {"role": "user", "content": [{"type": "audio", "audio": "x"}]},
    ]),
    case("no_messages", []),
    case("unexpected_role", [{"role": "wizard", "content": "hi"}]),
    case("tools_given", [USER_MSG], tools=TOOLS),
    case("tools_given_no_agp", [USER_MSG], tools=TOOLS, agp=False),
    case("tools_given_with_system", [
        {"role": "system", "content": "use the tools"},
        USER_MSG,
    ], tools=TOOLS),
    case("tools_given_empty_list", [USER_MSG], tools=[]),
    case("kwargs_enable_thinking_false", [USER_MSG], kwargs={"enable_thinking": False}),
    case("kwargs_enable_thinking_true", [USER_MSG], kwargs={"enable_thinking": True}),
    case("kwargs_reasoning_effort_low", [USER_MSG], kwargs={"reasoning_effort": "low"}),
    case("kwargs_reasoning_effort_high", [USER_MSG], kwargs={"reasoning_effort": "high"}),
    case("kwargs_reasoning_effort_medium", [USER_MSG], kwargs={"reasoning_effort": "medium"}),
    case("kwargs_reasoning_effort_xhigh", [USER_MSG], kwargs={"reasoning_effort": "xhigh"}),
    case("kwargs_reasoning_effort_bogus", [USER_MSG], kwargs={"reasoning_effort": "bogus"}),
    case("kwargs_preserve_thinking_false", [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b", "reasoning_content": "r"},
    ], kwargs={"preserve_thinking": False}),
    case("kwargs_add_vision_id", [
        {"role": "user", "content": [{"type": "image", "image": "x"}, {"type": "video", "video": "y"}]},
    ], kwargs={"add_vision_id": True}),
    case("kwargs_extra_unknown", [USER_MSG], kwargs={"temperature": 0.7, "stop": ["\n"]}),
]


def render_or_error(template: ChatTemplate, c: dict):
    try:
        return template.render(
            messages=c["messages"],
            tools=c["tools"],
            add_generation_prompt=c["add_generation_prompt"],
            **c["kwargs"],
        )
    except BaseException as exc:  # noqa: BLE001 - the corpus records whatever the reference raises
        return {"error": str(exc)}


def main() -> int:
    cases_out = []
    per_template = {}
    sources = {}
    for path in TEMPLATE_FILES:
        name = path.name
        # the Rust test renders the very same source text, so the corpus stays self contained
        sources[name] = path.read_text(encoding="utf-8")
        template = ChatTemplate.from_file(path)
        n_ok = 0
        for c in CASES:
            expected = render_or_error(template, c)
            if not isinstance(expected, dict):
                n_ok += 1
            cases_out.append({
                "template": name,
                "case": c["case"],
                "messages": c["messages"],
                "tools": c["tools"],
                "add_generation_prompt": c["add_generation_prompt"],
                "kwargs": c["kwargs"],
                "expected": expected,
            })
        per_template[name] = (len(CASES), n_ok)

    anchor_messages = [USER_MSG]
    bundled = ChatTemplate.from_file(REPO / "serve" / "chat_template.jinja")
    anchor_rendered = bundled.render(messages=anchor_messages, tools=None, add_generation_prompt=True)
    anchor_len = len(ByteTokenizer().encode(anchor_rendered, parse_special=True))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "anchor": {
                    "template": "chat_template.jinja",
                    "messages": anchor_messages,
                    "tools": None,
                    "add_generation_prompt": True,
                    "kwargs": {},
                    "anchor_len": anchor_len,
                },
                "templates": sources,
                "cases": cases_out,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    for name, (total, ok) in per_template.items():
        print(f"{name}: {total} cases, {ok} rendered, {total - ok} errors")
    print(f"anchor_len: {anchor_len}")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())