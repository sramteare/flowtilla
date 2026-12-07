#!/usr/bin/env python3
"""Generate the chat-template golden corpus for the mock engine's minijinja port.

Renders ONLY BASALT's bundled serve/chat_template.jinja — the template the mock engine
renders with — through the Python reference's serve.frontend.ChatTemplate
(frontend.py:47-72: ImmutableSandboxedEnvironment, trim_blocks, lstrip_blocks, loopcontrols,
the {% generation %} tag, a json.dumps tojson and raise_exception). Never re-implements
the template's logic: every expected value is what the reference renders, and every
refusal is recorded as "error": "<class>: <message>".

It also writes chat_template.jinja beside this script: an exact byte copy of that BASALT
template, so the Rust test renders the very same source text. In --check mode it compares
the copy instead of writing.

Run:
  BASALT/.venv/bin/python -I \
      crates/flowtilla-models/tests/data/jinja_la6/gen_template_corpus.py \
      --basalt BASALT [--check]
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REL_SCRIPT = "crates/flowtilla-models/tests/data/jinja_la6/gen_template_corpus.py"
TEMPLATE_REL = os.path.join("serve", "chat_template.jinja")


def json_line(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"


def err_str(exc):
    return "%s: %s" % (type(exc).__name__, exc)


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
        "name": name,
        "messages": messages,
        "tools": tools,
        "kwargs": kwargs or {},
        "add_generation_prompt": agp,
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
    case("tool_calls_name_none", [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": None, "arguments": {"a": 1}}},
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
    case("content_list_system_video", [
        {"role": "system", "content": [{"type": "video", "video": "x"}]},
        USER_MSG,
    ]),
    case("content_list_unknown_item", [
        {"role": "user", "content": [{"type": "audio", "audio": "x"}]},
    ]),
    case("content_number", [
        {"role": "user", "content": 42},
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
    case("kwargs_reasoning_effort_none", [USER_MSG], kwargs={"reasoning_effort": None}),
    case("kwargs_reasoning_effort_bogus_thinking_off", [USER_MSG],
         kwargs={"enable_thinking": False, "reasoning_effort": "bogus"}),
    case("kwargs_preserve_thinking_false", [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b", "reasoning_content": "r"},
    ], kwargs={"preserve_thinking": False}),
    case("kwargs_preserve_thinking_true", [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b", "reasoning_content": "r"},
    ], kwargs={"preserve_thinking": True}),
    case("kwargs_add_vision_id", [
        {"role": "user", "content": [{"type": "image", "image": "x"}, {"type": "video", "video": "y"}]},
    ], kwargs={"add_vision_id": True}),
    case("kwargs_extra_unknown", [USER_MSG], kwargs={"temperature": 0.7, "stop": ["\n"]}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basalt", required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, args.basalt)
    import jinja2
    from serve.frontend import ChatTemplate

    template_path = os.path.join(args.basalt, TEMPLATE_REL)
    with open(template_path, "rb") as fh:
        template_bytes = fh.read()
    commit = subprocess.run(
        ["git", "-C", args.basalt, "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True).stdout.strip()

    template = ChatTemplate.from_file(template_path)
    cases_out = []
    n_errors = 0
    for c in CASES:
        line = {
            "name": c["name"],
            "messages": c["messages"],
            "tools": c["tools"],
            "kwargs": c["kwargs"],
            "add_generation_prompt": c["add_generation_prompt"],
        }
        try:
            rendered = template.render(
                messages=c["messages"],
                tools=c["tools"],
                add_generation_prompt=c["add_generation_prompt"],
                **c["kwargs"],
            )
        except BaseException as exc:  # noqa: BLE001 - the corpus records whatever the reference raises
            n_errors += 1
            line["error"] = err_str(exc)
        else:
            line["expected"] = rendered
        cases_out.append(line)

    header = {
        "generated_by": REL_SCRIPT,
        "command": "BASALT/.venv/bin/python -I " + REL_SCRIPT + " --basalt BASALT",
        "basalt_commit": commit,
        "template_source": TEMPLATE_REL.replace(os.sep, "/"),
        "template_sha256": hashlib.sha256(template_bytes).hexdigest(),
        "jinja2_version": jinja2.__version__,
        "n_cases": len(CASES),
        "n_errors": n_errors,
    }
    corpus = json_line({"header": header}) + "".join(json_line(c) for c in cases_out)

    outputs = {
        "chat_template.jinja": template_bytes,
        "template_corpus.jsonl": corpus.encode("utf-8"),
    }

    if args.check:
        bad = False
        for fn, want in outputs.items():
            with open(os.path.join(HERE, fn), "rb") as fh:
                if fh.read() != want:
                    bad = True
                    print("DIFFERS: " + fn)
        if bad:
            sys.exit(1)
        print("check ok: all files match")
    else:
        for fn, data in outputs.items():
            with open(os.path.join(HERE, fn), "wb") as fh:
                fh.write(data)
            print("%s: %d bytes" % (fn, len(data)))

    print("%d cases, %d rendered, %d errors" % (len(CASES), len(CASES) - n_errors, n_errors))


if __name__ == "__main__":
    main()
