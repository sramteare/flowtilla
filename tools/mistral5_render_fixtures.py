#!/usr/bin/env python3
"""Golden fixtures: Mistral5Template.render_spans (serve/models/mistral5.py).

The Python reference tree comes from the environment and nowhere else: `$BASALT_REF` must
name the Basalt v0.10.0 checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one. The real template is called, never copied.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/mistral5_render_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file on disk (exit 1
on a difference); regenerate, never edit by hand. Inputs (messages, tools, kwargs) are
key-sorted before they run, so the stored input is exactly the input rendered.

Writes crates/flowtilla-families/tests/data/mistral5/render_corpus.json:

    {"header": {"generated_by", "command", "basalt_commit"}, "cases": [...]}

A case is {"name", "messages", "tools", "kwargs", "prompt", "plain", "cuts"} on success
(`plain`/`cuts` in Python code-point offsets, as render_spans returns them) or
{"name", "messages", "tools", "kwargs", "error"} with `str(e)` of the ValueError raised.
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

from serve.models.mistral5 import Mistral5Template  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-families/tests/data/mistral5/render_corpus.json"
REL_SCRIPT = "tools/mistral5_render_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/mistral5_render_fixtures.py [--check]"


def _sorted(obj):
    """Key-sorted deep copy (None stays None): run the inputs in the key order the files store."""
    return json.loads(json.dumps(obj, sort_keys=True))


def _run_case(name, messages, tools, kwargs):
    messages = _sorted(messages)
    tools = _sorted(tools)
    kwargs = _sorted(kwargs)
    case = {"name": name, "messages": messages, "tools": tools, "kwargs": kwargs}
    try:
        prompt, plain, cuts = Mistral5Template().render_spans(messages, tools, **kwargs)
    except ValueError as exc:
        case["error"] = str(exc)
        return case
    case["prompt"] = prompt
    case["plain"] = [[a, b] for a, b in plain]
    case["cuts"] = list(cuts)
    return case


def _user(content):
    return {"role": "user", "content": content}


def _assistant(content=None, **extra):
    msg = {"role": "assistant", "content": content}
    msg.update(extra)
    return msg


def _text_part(text):
    return {"type": "text", "text": text}


def _image_part():
    return {"type": "image"}


def _call(name, arguments=None, wrapped=True):
    fn = {"name": name}
    if arguments is not None:
        fn["arguments"] = arguments
    return {"function": fn} if wrapped else fn


def build_cases():
    cases = []

    def add(name, messages, tools=None, kwargs=None):
        cases.append(_run_case(name, messages, tools, kwargs or {}))

    # Plain turns; the head is written only ahead of the first user turn.
    add("plain_user", [_user("Hello!")])
    add("system_user", [{"role": "system", "content": "You are terse."}, _user("Hello!")])
    add("system_only", [{"role": "system", "content": "Only system."}])
    add("assistant_only", [_assistant("Only answer.")])
    add("empty_messages", [])
    add("system_then_assistant_no_user",
        [{"role": "system", "content": "Sys."}, _assistant("Answer.")])

    # Efforts.
    add("effort_absent", [_user("Hi")])
    add("effort_low", [_user("Hi")], kwargs={"reasoning_effort": "low"})
    add("effort_high", [_user("Hi")], kwargs={"reasoning_effort": "high"})
    add("effort_max", [_user("Hi")], kwargs={"reasoning_effort": "max"})
    add("effort_empty", [_user("Hi")], kwargs={"reasoning_effort": ""})
    add("enable_thinking_false", [_user("Hi")], kwargs={"enable_thinking": False})
    add("enable_thinking_false_with_high", [_user("Hi")],
        kwargs={"enable_thinking": False, "reasoning_effort": "high"})
    add("enable_thinking_false_with_invalid", [_user("Hi")],
        kwargs={"enable_thinking": False, "reasoning_effort": "medium"})
    add("enable_thinking_true_with_low", [_user("Hi")],
        kwargs={"enable_thinking": True, "reasoning_effort": "low"})
    add("effort_invalid_medium", [_user("Hi")], kwargs={"reasoning_effort": "medium"})
    add("effort_invalid_none", [_user("Hi")], kwargs={"reasoning_effort": "none"})
    add("effort_invalid_xhigh", [_user("Hi")], kwargs={"reasoning_effort": "xhigh"})
    add("effort_invalid_LOW", [_user("Hi")], kwargs={"reasoning_effort": "LOW"})
    add("effort_invalid_nbsp", [_user("Hi")], kwargs={"reasoning_effort": "\u00a0"})

    # Tools.
    weather = {
        "name": "get_weather",
        "description": "Get \u00e9 weather </s> [INST] [TOOL_CALLS] now",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "temp": {"type": "number", "default": 1.5},
                "small": {"type": "number", "default": 1e-07},
                "big": {"type": "integer", "default": 12345678901234567890},
            },
            "required": ["city"],
        },
    }
    ping = {"name": "ping", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}}
    add("tools_absent", [_user("Hi")])
    add("tools_empty_list", [_user("Hi")], tools=[])
    add("tools_two_one_without_description", [_user("Weather?")], tools=[weather, ping])

    # json_schema in the settings.
    schema_object = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
    schema_anyof = {"anyOf": [{"type": "object"}, {"type": "array"}]}
    add("json_schema_object", [_user("Hi")], kwargs={"json_schema": schema_object})
    add("json_schema_null", [_user("Hi")], kwargs={"json_schema": None})
    add("json_schema_anyof", [_user("Hi")], kwargs={"json_schema": schema_anyof})
    add("json_schema_with_tools", [_user("Hi")], tools=[ping], kwargs={"json_schema": schema_object})

    # Consecutive messages of one role.
    add("consecutive_users", [_user("First"), _user("Second")])
    add("consecutive_assistants", [_user("Hi"), _assistant("One"), _assistant("Two")])
    add("consecutive_users_text_then_image", [_user("Look"), _user([_image_part()])])

    # Content shapes.
    add("content_text_parts_joined", [_user([_text_part("Hello "), _text_part(""), _text_part("world")])])
    add("content_unknown_part_with_text", [_user([{"type": "banana", "text": "kept"}, _text_part("!")])])
    add("content_none", [_user(None)])
    add("content_empty_string", [_user("")])
    add("system_content_text_parts", [{"role": "system", "content": [_text_part("Sys "), _text_part("text")]}])

    # Pictures.
    add("image_text_then_image_leads", [_user([_text_part("Before"), _image_part()])])
    add("image_then_text", [_user([_image_part(), _text_part("After")])])
    add("two_images", [_user([_image_part(), _image_part()])])
    add("text_image_text", [_user([_text_part("A"), _image_part(), _text_part("B")])])
    add("image_only_user", [_user([_image_part()])])
    add("two_consecutive_image_only_users", [_user([_image_part()]), _user([_image_part()])])
    add("image_in_tool_result",
        [_user("Weather?"), _assistant(None, tool_calls=[_call("get_weather", '{"city": "Paris"}')]),
         {"role": "tool", "content": [_text_part("done"), _image_part()]}])
    add("image_in_system", [{"role": "system", "content": [_text_part("Sys"), _image_part()]}, _user("Hi")])
    add("image_in_assistant_error",
        [_user("Hi"), _assistant([_text_part("x"), _image_part()])])

    # Reasoning.
    add("reasoning_kept_default",
        [_user("Is it warm?"), _assistant("It is warm.", reasoning_content="Let me check.")])
    add("reasoning_kept_explicit_true",
        [_user("Is it warm?"), _assistant("It is warm.", reasoning_content="Let me check.")],
        kwargs={"preserve_thinking": True})
    add("reasoning_preserve_false_before_and_after_last_user",
        [_user("First?"), _assistant("Early answer.", reasoning_content="early"),
         _user("Second?"), _assistant("Late answer.", reasoning_content="late")],
        kwargs={"preserve_thinking": False})
    add("reasoning_preserve_false_before_last_user_only",
        [_user("First?"), _assistant("Early answer.", reasoning_content="early"), _user("Second?")],
        kwargs={"preserve_thinking": False})
    add("reasoning_empty_content",
        [_user("Hi"), _assistant("", reasoning_content="thinking")])
    add("reasoning_empty_string",
        [_user("Hi"), _assistant("Answer.", reasoning_content="")])
    add("consecutive_assistants_reasoning_then_text",
        [_user("Hi"), _assistant("One", reasoning_content="r1"), _assistant("Two")])
    add("assistant_trailing_spaces_tabs_newlines",
        [_user("Hi"), _assistant("Answer  \t\n  ")])
    add("assistant_trailing_spaces_only", [_user("Hi"), _assistant("Hello   ")])

    # Tool calls.
    add("tool_call_string_arguments",
        [_user("Weather?"), _assistant(None, tool_calls=[_call("get_weather", '{"city": "Paris"}')])])
    add("tool_call_dict_arguments",
        [_user("Weather?"), _assistant(None, tool_calls=[_call("get_weather", {"city": "Paris", "days": 2})])])
    add("tool_call_nonjson_string_arguments",
        [_user("Weather?"), _assistant(None, tool_calls=[_call("get_weather", "not json at all")])])
    add("tool_call_empty_string_arguments",
        [_user("Weather?"), _assistant(None, tool_calls=[_call("get_weather", "")])])
    add("tool_call_missing_arguments",
        [_user("Weather?"), _assistant(None, tool_calls=[_call("ping")])])
    add("tool_call_nan_arguments",
        [_user("Weather?"), _assistant(None, tool_calls=[_call("get_weather", '{"a": NaN}')])])
    add("tool_call_bigint_arguments",
        [_user("Weather?"), _assistant(None, tool_calls=[_call("get_weather", '{"a": 123456789012345678901234567890, "b": -9223372036854775809}')]),
         _user("Thanks")])
    add("tool_call_neg_zero_arguments",
        [_user("Weather?"), _assistant(None, tool_calls=[_call("get_weather", '{"a": -0}')])])
    add("tool_call_without_function_wrapper",
        [_user("Hi"), _assistant(None, tool_calls=[_call("bare", '{"x": 1}', wrapped=False)])])
    add("tool_call_two_in_one_message",
        [_user("Hi"), _assistant(None, tool_calls=[_call("get_weather", '{"city": "Paris"}'),
                                                    _call("get_time", '{"city": "London"}')])])
    add("tool_calls_across_two_assistants",
        [_user("Hi"), _assistant(None, tool_calls=[_call("get_weather", '{"city": "Paris"}')]),
         _assistant(None, tool_calls=[_call("get_time", '{"city": "London"}')])])
    add("tool_calls_then_results_then_final_user",
        [_user("Weather and time?"),
         _assistant(None, tool_calls=[_call("get_weather", '{"city": "Paris"}'),
                                      _call("get_time", '{"city": "London"}')]),
         {"role": "tool", "content": "21\u00b0C and sunny"},
         {"role": "tool", "content": "14:32"},
         _user("Thanks")])

    # Unknown roles.
    add("unknown_role_developer", [{"role": "developer", "content": "Follow the style guide."}])
    add("missing_role", [{"content": "Hi"}])
    add("numeric_role", [{"role": 42, "content": "Hi"}])
    add("unknown_role_nbsp", [{"role": "\u00a0", "content": "x"}])
    add("unknown_role_e_acute", [{"role": "\u00e9", "content": "x"}])

    # Non-ASCII / control text: code-point offsets differ from byte offsets.
    add("control_text_user", [_user("\t\n\r\u000b\u000c\u001c\u001f\u0085\u00a0\u2028 x ")])
    add("emoji_and_combining_user", [_user("\U0001f600 e\u0301 caf\u00e9")])

    return cases


def header():
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return {"generated_by": REL_SCRIPT, "command": COMMAND, "basalt_commit": commit}


def render() -> str:
    return json.dumps({"header": header(), "cases": build_cases()},
                      indent=1, sort_keys=True, ensure_ascii=False) + "\n"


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
