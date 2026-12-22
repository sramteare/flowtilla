#!/usr/bin/env python3
"""Golden fixtures for the Basalt GLM-5-next Python parser and chat template."""

import argparse
import hashlib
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gemma4_fixtures import _as_json, _sorted, _no_lone_surrogates, _rec_event, _run_parser, dumps

from serve.models import dialect_for
from serve.service_prompt import ServicePrompt
from serve.util.text import ByteTokenizer
from serve.frontend import mark_think_literals, unmark_think_literals, openai_to_messages
import serve.models.glm5next as GLM

REPO = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = REPO / "crates/flowtilla-families/tests/data/glm5next/chat_template.jinja"
OUT_PARSER = REPO / "crates/flowtilla-families/tests/data/glm5next/parser_corpus.json"
OUT_RENDER = REPO / "crates/flowtilla-families/tests/data/glm5next/render_corpus.json"
REL_SCRIPT = "tools/glm5next_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/glm5next_fixtures.py"
TEMPLATE_SOURCE = "Basalt v0.10.0 serve/tests/fixtures/glm5next_chat_template.jinja (MIT)"

CONTROLS = ["<|endoftext|>", "[MASK]", "[gMASK]", "[sMASK]", "<sop>", "<eop>", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>", "<|begin_of_image|>", "<|end_of_image|>", "<|begin_of_video|>", "<|end_of_video|>", "<|begin_of_audio|>", "<|end_of_audio|>", "<|begin_of_transcription|>", "<|end_of_transcription|>", "<|code_prefix|>", "<|code_middle|>", "<|code_suffix|>", "<|begin_of_box|>", "<|end_of_box|>", "<|image|>", "<|video|>"]

PARSER_CONSTANTS = ("CALL", "CALL_END", "KEY", "KEY_END", "VALUE", "VALUE_END", "THINK", "THINK_END", "RESPONSE", "RESPONSE_END", "HOLD")
DIALECT_ATTRS = ("name", "stop_texts", "reasoning_close", "answer_lead", "call_newlines", "image_pad",
                 "image_start", "video_pad", "video_marker", "in_engine_vision", "vision_layers_key",
                 "caps", "reasoning_wrap_up", "reasoning_ban", "forced_call_ends_reply", "nothink_lead",
                 "video_max_tokens", "effort_turn", "marked_controls", "thinks_in_blocks",
                 "grammar_bans_thinking", "minimal_effort", "none_effort")

WEATHER = {"name": "get_weather", "description": "Get the weather of a city",
           "parameters": {"type": "object",
                          "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                          "required": ["city"]}}
TIME = {"name": "get_time", "description": "Get the time in a city",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}, "tz": {"type": "string"}},
                       "required": ["city"]}}
TYPED = {"name": "typed",
         "parameters": {"type": "object", "properties": {
             "n": {"type": "number"}, "i": {"type": "integer"}, "b": {"type": "boolean"},
             "o": {"type": "object"}, "a": {"type": "array"}, "s": {"type": "string"}}}}
TOOLS = [WEATHER, TIME, TYPED]
LOOSE_TOOL = {"name": "loose", "parameters": {"type": "object", "properties": {"x": {}}}}


def _openai_tool(fn):
    return {"type": "function", "function": fn}


def _request(messages, tools=None, **kwargs):
    request = {"messages": messages}
    if tools is not None:
        request["tools"] = [_openai_tool(t) for t in tools]
    request.update(kwargs)
    return request


def _run_render_case(sp, name, request):
    request = _sorted(request)
    case = {"name": name, "request": _as_json(request)}
    try:
        messages, tools, kw = openai_to_messages(request)
    except Exception as exc:
        case["error"] = {"stage": "openai_to_messages", "type": type(exc).__name__, "message": str(exc)}
    else:
        case["messages"] = _as_json(messages)
        case["tools"] = _as_json(tools)
        case["kw"] = _as_json(kw)
        kwargs_after = sp.thinking_kwargs(kw)
        case["kwargs_after"] = _as_json(kwargs_after)
        try:
            text, plain, cuts = sp.render_text(messages, tools, kwargs_after)
        except Exception as exc:
            case["error"] = {"stage": "render_text", "type": type(exc).__name__, "message": str(exc)}
            return case
        case["text"] = text
        case["plain"] = [[a, b] for a, b in plain]
        case["plain_bytes"] = [[len(text[:a].encode("utf-8")), len(text[:b].encode("utf-8"))]
                               for a, b in plain]
        case["cuts"] = list(cuts)
    return case


def build_reference():
    dialect = dialect_for("glm5next")
    assert type(dialect_for("glm5-next")) is type(dialect)
    source = TEMPLATE_PATH.read_text(encoding="utf-8")
    controls = list(CONTROLS)

    class SP(ServicePrompt):
        def __init__(self):
            self.dialect = dialect
            self.template = dialect.template(source)
            self.tok = ByteTokenizer()
            self.literals = dialect.literal_tags(controls)
            self.reasoning_effort = None
            self.effort_end = False
            self._effort_probe = None

    return dialect, source, controls, SP()


def header(source):
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return {
        "generated_by": REL_SCRIPT,
        "command": COMMAND,
        "basalt_commit": commit,
        "template_source": TEMPLATE_SOURCE,
        "template_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "controls_note": "control_literals(tok) of the GLM-5.3-Flash release vocabulary; tools/glm5next_tokenizer_fixtures.py asserts it",
    }


def main():
    ap = argparse.ArgumentParser(description="Golden fixtures for the GLM-5-next Python reference.")
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory, compare byte for byte with the files on disk")
    args = ap.parse_args()

    dialect, source, controls, sp = build_reference()
    hdr = header(source)
    parser_corpus = build_parser_corpus(dialect, controls)
    render_corpus = build_render_corpus(sp, dialect, source, controls)
    files = {
        str(OUT_PARSER): dumps({"header": hdr, **parser_corpus}),
        str(OUT_RENDER): dumps({"header": hdr, **render_corpus}),
    }

    if args.check:
        for path, text in files.items():
            try:
                on_disk = Path(path).read_text(encoding="utf-8")
            except OSError:
                sys.exit(f"--check: missing file {path}")
            if on_disk != text:
                sys.exit(f"--check: {path} differs from the regenerated fixtures")
        print("--check: all two files match")
        return 0

    for path, text in files.items():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text, encoding="utf-8")
        print(f"wrote {path}")
    return 0


def _arg(k, v):
    return GLM.KEY + k + GLM.KEY_END + GLM.VALUE + v + GLM.VALUE_END


def _call(name, *args):
    return GLM.CALL + name + "".join(args) + GLM.CALL_END


def _split(text, cuts):
    points = [0] + list(cuts) + [len(text)]
    return [text[a:b] for a, b in zip(points, points[1:])]


def build_parser_corpus(dialect, controls):
    constants = {n: _as_json(getattr(GLM, n)) for n in PARSER_CONSTANTS}
    dialect_attrs = {n: _as_json(getattr(dialect, n, None)) for n in DIALECT_ATTRS}

    effort_level = []
    for x in ["minimal", "low", "medium", "high", "max", "xhigh", "none", "foo", 0, 2048, 2049, 100000]:
        try:
            effort_level.append({"input": x, "output": dialect.effort_level(x)})
        except Exception as exc:
            effort_level.append({"input": x, "error": {"type": type(exc).__name__, "message": str(exc)}})

    kw_inputs = [{}, {"preserve_reasoning": True}, {"preserve_reasoning": False},
                 {"preserve_reasoning": True, "reasoning_effort": "low"},
                 {"clear_thinking": True}, {"enable_thinking": False}]
    template_kwargs = [{"input": kw, "output": _as_json(dialect.template_kwargs(kw))} for kw in kw_inputs]
    forced_opening = [{"input": n, "output": dialect.forced_opening(n)}
                      for n in (None, "", "get_weather", "ns.fn", 'a"b')]

    video_text = []
    for times, rows in [([0.0], 1), ([0.0, 2.5, 10.25], 3)]:
        video_text.append({"times": times, "rows": rows, "output": dialect.video_text(times, rows)})

    tags = dialect.literal_tags(controls)
    literal_tags = [[text, ord(mark)] for text, mark in tags.items()]

    weather_one = _call("get_weather", _arg("city", "Paris"))
    weather_two = _call("get_weather", _arg("city", "Rome"), _arg("days", "1"))
    typed_call = _call("typed", _arg("n", "1.5"), _arg("i", "42"), _arg("b", "true"),
                       _arg("o", '{"k": [1, 2]}'), _arg("a", '[1, "x"]'), _arg("s", "007"))
    typed_bad = _call("typed", _arg("i", "forty"))
    awkward = weather_one
    awkward_cuts = [
        awkward.index(GLM.CALL) + len("<tool_"),
        awkward.index(GLM.KEY) + len("<arg_"),
        awkward.index(GLM.KEY_END) + len(GLM.KEY_END),
        awkward.index(GLM.VALUE_END) + len("</arg_val"),
        awkward.rindex(GLM.CALL_END) + len("</tool_"),
    ]
    awkward_deltas = _split(awkward, awkward_cuts)
    cutoff_before_arg = GLM.CALL + "get_weather"
    cutoff_key = GLM.CALL + "get_weather" + GLM.KEY + "city"
    cutoff_value = GLM.CALL + "get_weather" + GLM.KEY + "city" + GLM.KEY_END + GLM.VALUE + "Par"
    cutoff_after_key = GLM.CALL + "get_weather" + GLM.KEY + "city" + GLM.KEY_END
    cutoff_after_value = GLM.CALL + "get_weather" + _arg("city", "Paris")
    cutoff_call_end = GLM.CALL + "get_weather" + _arg("city", "Paris") + GLM.CALL_END[:-3]
    forced_call_opening = dialect.forced_opening("get_weather")
    forced_call = forced_call_opening + "city" + GLM.KEY_END + GLM.VALUE + "Paris" + GLM.VALUE_END + GLM.CALL_END

    pcases = [
        ("plain_answer", ["Hello, world!"], False, None, True),
        ("plain_answer_chars", list("Hello, world!"), False, None, True),
        ("reasoning_then_answer", [GLM.THINK + "Let me think." + GLM.THINK_END + "Hello!"], True, None, True),
        ("reasoning_then_answer_chars", list(GLM.THINK + "Let me think." + GLM.THINK_END + "Hello!"), True, None, True),
        ("reasoning_close_split", [GLM.THINK + "Let me think.", GLM.THINK_END[:5], GLM.THINK_END[5:] + "Hello!"], True, None, True),
        ("leading_think_dropped", [GLM.THINK, "thought", GLM.THINK_END, "answer"], True, None, True),
        ("reasoning_cut_off", [GLM.THINK + "Partial thought"], True, None, True),
        ("reasoning_cut_off_chars", list(GLM.THINK + "Partial thought"), True, None, True),
        ("reasoning_partial_close", [GLM.THINK + "Partial thought " + GLM.THINK_END[:5]], True, None, True),
        ("answer_lead_and_trailing", ["\n\nAnswer\n\n"], False, None, True),
        ("answer_lead_and_trailing_chars", list("\n\nAnswer\n\n"), False, None, True),
        ("trailing_newlines_only", ["answer", "\n\n"], False, None, True),
        ("answer_then_think", ["Straight answer." + GLM.THINK + "afterthought" + GLM.THINK_END + "done"], False, None, True),
        ("answer_then_think_split", ["Straight answer.", GLM.THINK + "afterthought", GLM.THINK_END, "done"], False, None, True),
        ("thinking_off_leading_think", [GLM.THINK + "despite the switch" + GLM.THINK_END + "answer"], False, None, True),
        ("call_one_string", [weather_one], False, TOOLS, True),
        ("call_one_string_chars", list(weather_one), False, TOOLS, True),
        ("call_no_args", [_call("ping")], False, TOOLS, True),
        ("call_two_args", [weather_two], False, TOOLS, True),
        ("two_calls_one_delta", [weather_one + weather_two], False, TOOLS, True),
        ("two_calls_separate_deltas", [weather_one, weather_two], False, TOOLS, True),
        ("content_before_call", ["Sure.\n" + weather_one], False, TOOLS, True),
        ("content_before_call_newlines", ["Sure.\n\n" + weather_one], False, TOOLS, True),
        ("content_after_call", [weather_one + "done"], False, TOOLS, True),
        ("typed_args", [typed_call], False, TOOLS, True),
        ("typed_args_chars", list(typed_call), False, TOOLS, True),
        ("typed_bad_decode", [typed_bad], False, TOOLS, True),
        ("arg_surrounding_newlines", [_call("get_weather", _arg("city", "\nParis\n"))], False, TOOLS, True),
        ("value_less_than", [_call("get_weather", _arg("city", "a<b"))], False, TOOLS, True),
        ("call_unknown_tool", [_call("nope", _arg("x", "1"))], False, TOOLS, True),
        ("call_name_spaces", [_call("  get_weather  ", _arg("city", "Paris"))], False, TOOLS, True),
        ("call_split_awkward", awkward_deltas, False, TOOLS, True),
        ("call_split_awkward_chars", list(awkward), False, TOOLS, True),
        ("call_cut_off_before_first_arg", [cutoff_before_arg], False, TOOLS, True),
        ("call_cut_off_inside_name", [GLM.CALL + "get_wea"], False, TOOLS, True),
        ("call_cut_off_inside_key", [cutoff_key], False, TOOLS, True),
        ("call_cut_off_inside_value", [cutoff_value], False, TOOLS, True),
        ("call_cut_off_after_key_end", [cutoff_after_key], False, TOOLS, True),
        ("call_cut_off_after_complete_value", [cutoff_after_value], False, TOOLS, True),
        ("call_cut_off_inside_call_end", [cutoff_call_end], False, TOOLS, True),
        ("call_stream_tools_false", [weather_one], False, TOOLS, False),
        ("cutoff_stream_tools_false", [cutoff_after_value], False, TOOLS, False),
        ("thinking_call_after_close", [GLM.THINK + "reason" + GLM.THINK_END + weather_one], True, TOOLS, True),
        ("held_eos_prefix", ["answer<|endof"], False, None, True),
        ("held_eos_full", ["answer<|endoftext|>"], False, None, True),
        ("role_token_text", ["before <|user|> after"], False, None, True),
        ("role_token_text_chars", list("before <|user|> after"), False, None, True),
        ("response_markers_text", ["before <tool_response>after</tool_response>"], False, None, True),
        ("near_miss_markers", ["Answer: <arg_key > is not a marker"], False, None, True),
        ("partial_call_marker_at_end", ["answer <tool_"], False, None, True),
        ("reasoning_cut_off_held", [GLM.THINK + "Partial thought", GLM.THINK_END[:5]], True, None, True),
        ("reasoning_empty_delta", [""], True, None, True),
        ("content_empty_delta", [""], False, None, True),
        ("answer_then_think_open_only", ["answer" + GLM.THINK], False, None, True),
        ("answer_then_think_plain_remaining", ["answer" + GLM.THINK + "thought"], False, None, True),
        ("call_open_only", [GLM.CALL], False, TOOLS, True),
        ("call_cut_off_at_value_open", [GLM.CALL + "get_weather" + GLM.KEY + "city" + GLM.KEY_END + GLM.VALUE], False, TOOLS, True),
        ("call_empty_value", [_call("get_weather", _arg("city", ""))], False, TOOLS, True),
        ("value_less_than_cutoff", [GLM.CALL + "get_weather" + GLM.KEY + "city" + GLM.KEY_END + GLM.VALUE + "a<b"], False, TOOLS, True),
        ("value_partial_end_only", [GLM.CALL + "get_weather" + GLM.KEY + "city" + GLM.KEY_END + GLM.VALUE + "</arg_val"], False, TOOLS, True),
        ("partial_marker_only", ["<tool_"], False, None, True),
        ("cutoff_after_value_with_text", [cutoff_after_value + "trailing"], False, TOOLS, True),
        ("forced_opening_parse", [forced_call_opening, forced_call[len(forced_call_opening):]], False, TOOLS, True),
        ("empty_schema_property_stays_string", [_call("loose", _arg("x", "42"))], False, [LOOSE_TOOL], True),
    ]

    parser_cases = []
    for name, deltas, thinking, tools, st in pcases:
        tools = _sorted(tools)
        events, finish = _run_parser(dialect, deltas, thinking, tools, st)
        parser_cases.append({"name": name, "thinking": thinking, "tools": _as_json(tools),
                             "stream_tools": st, "deltas": deltas,
                             "events": [_rec_event(e) for e in events],
                             "finish": [_rec_event(e) for e in finish]})

    return {"constants": constants, "dialect": dialect_attrs, "effort_level": effort_level,
            "template_kwargs": template_kwargs, "forced_opening": forced_opening,
            "video_text": video_text, "literal_tags": literal_tags, "controls": controls,
            "parser": parser_cases}


WEATHER_FN = WEATHER
TIME_FN = TIME
PING_FN = {"name": "ping", "description": "Ping the server"}
FILTERED_TOOL = dict(WEATHER_FN)
FILTERED_TOOL["defer_loading"] = True
FILTERED_TOOL["strict"] = True
STRICT_TOOL = dict(WEATHER_FN)
STRICT_TOOL["defer_loading"] = False
STRICT_TOOL["strict"] = True


def _weather_call(call_id, city="Paris"):
    return {"id": call_id, "type": "function",
            "function": {"name": "get_weather", "arguments": json.dumps({"city": city})}}


def _time_call(call_id, city="London"):
    return {"id": call_id, "type": "function",
            "function": {"name": "get_time", "arguments": json.dumps({"city": city, "tz": "Europe/London"})}}


def _ping_call(call_id):
    return {"id": call_id, "type": "function", "function": {"name": "ping", "arguments": json.dumps({})}}


def build_render_corpus(sp, dialect, source, controls):
    user_only = [{"role": "user", "content": "Hello!"}]
    cases = []

    def add(name, messages, tools=None, **kwargs):
        cases.append(_run_render_case(sp, name, _request(messages, tools, **kwargs)))

    add("user_only", user_only)
    add("system_user", [{"role": "system", "content": "You are terse."}] + user_only)
    for level in ("low", "high", "medium"):
        add("reasoning_effort_" + level, user_only, reasoning_effort=level)
    for level in (1024, 4096):
        add("reasoning_effort_int_" + str(level), user_only, reasoning_effort=level)
    for level in ("minimal", "max"):
        add("reasoning_effort_" + level, user_only, reasoning_effort=level)
    add("thinking_off", user_only, chat_template_kwargs={"enable_thinking": False})
    add("tools_listed", user_only, [WEATHER_FN, TIME_FN, PING_FN])
    add("tools_no_parameters", user_only, [PING_FN])
    add("tools_filtered_keys", user_only, [FILTERED_TOOL])
    add("tools_strict_key_dropped", user_only, [STRICT_TOOL])
    reasoning_chat = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "reasoning_content": "first thought", "content": "a1"},
        {"role": "user", "content": "two"},
        {"role": "assistant", "reasoning_content": "second thought", "content": "a2"},
    ]
    add("multi_turn_reasoning_preserve_on", reasoning_chat,
        chat_template_kwargs={"preserve_reasoning": True})
    add("multi_turn_reasoning_preserve_off", reasoning_chat,
        chat_template_kwargs={"preserve_reasoning": False})

    assistant_call = [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "tool_calls": [_weather_call("call_1")]},
        {"role": "tool", "tool_call_id": "call_1", "content": "21°C and sunny"},
    ]
    add("assistant_tool_call_and_result", assistant_call)
    add("two_calls_two_results",
        [{"role": "user", "content": "Weather and time?"},
         {"role": "assistant", "tool_calls": [_weather_call("call_1"), _time_call("call_2")]},
         {"role": "tool", "tool_call_id": "call_2", "content": "14:32"},
         {"role": "tool", "tool_call_id": "call_1", "content": "21°C and sunny"}])
    add("tool_call_arguments_string",
        [{"role": "user", "content": "Weather in Paris?"},
         {"role": "assistant", "tool_calls": [
             {"id": "call_1", "type": "function",
              "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
         {"role": "tool", "tool_call_id": "call_1", "content": "21°C and sunny"}])
    add("tool_call_no_arguments",
        [{"role": "user", "content": "Ping?"},
         {"role": "assistant", "tool_calls": [_ping_call("call_1")]},
         {"role": "tool", "tool_call_id": "call_1", "content": "pong"}])
    add("tool_call_missing_arguments",
        [{"role": "user", "content": "Ping?"},
         {"role": "assistant", "tool_calls": [
             {"id": "call_1", "type": "function", "function": {"name": "ping"}}]},
         {"role": "tool", "tool_call_id": "call_1", "content": "pong"}])
    add("tool_call_arguments_unparsable",
        [{"role": "user", "content": "Weather in Paris?"},
         {"role": "assistant", "tool_calls": [
             {"id": "call_1", "type": "function",
              "function": {"name": "get_weather", "arguments": "{not json"}}]},
         {"role": "tool", "tool_call_id": "call_1", "content": "21°C and sunny"}])
    add("tool_call_no_id",
        [{"role": "user", "content": "Ping?"},
         {"role": "assistant", "tool_calls": [
             {"type": "function", "function": {"name": "ping", "arguments": "{}"}}]},
         {"role": "tool", "content": "pong"}])
    add("tool_call_duplicate_id",
        [{"role": "user", "content": "Weather and time?"},
         {"role": "assistant", "tool_calls": [_weather_call("call_1"), _time_call("call_1")]},
         {"role": "tool", "tool_call_id": "call_1", "content": "21°C and sunny"}])
    add("answer_after_tool_result",
        assistant_call + [{"role": "assistant", "content": "It is 21°C and sunny."}])

    continued_reply = [
        {"role": "user", "content": "Hello!"},
        {"role": "assistant", "content": "Answer so far."},
    ]
    add("final_assistant_continued_reply_thinking_on", continued_reply)
    add("final_assistant_continued_reply_thinking_off", continued_reply,
        chat_template_kwargs={"enable_thinking": False})

    add("image_part",
        [{"role": "user", "content": [
            {"type": "text", "text": "Look at this: "},
            {"type": "image", "source": "x"},
            {"type": "text", "text": " and tell me."}]}])
    add("video_part",
        [{"role": "user", "content": [
            {"type": "text", "text": "Watch: "},
            {"type": "video", "source": "x"}]}])
    add("image_video_audio_parts",
        [{"role": "user", "content": [
            {"type": "image", "source": "x"},
            {"type": "video", "source": "x"},
            {"type": "audio", "source": "x"}]}])
    add("literal_think_tags_user",
        [{"role": "user", "content": "user typed <think>x</think>"}])
    add("literal_controls_user",
        [{"role": "user", "content": "say <|user|> and [gMASK] and <think>"}])
    add("literal_think_tags_assistant_history",
        [{"role": "user", "content": "one"},
         {"role": "assistant", "content": "<think>old</think>answer"},
         {"role": "user", "content": "two"}])
    add("unicode_text", [{"role": "user", "content": "naïve café — 東京 🙂"}])
    add("empty_system", [{"role": "system", "content": ""}] + user_only)
    add("developer_message", [{"role": "developer", "content": "You are terse."}] + user_only)

    add("tool_reference",
        [{"role": "user", "content": "Weather?"},
         {"role": "assistant", "tool_calls": [_weather_call("call_1")]},
         {"role": "tool", "tool_call_id": "call_1",
          "content": [{"type": "tool_reference", "name": "get_weather"}]}],
        [WEATHER_FN])
    add("tool_reference_unsorted",
        [{"role": "user", "content": "Weather?"},
         {"role": "tool", "content": [{"type": "tool_reference", "name": "get_weather"}]}],
        [WEATHER_FN])
    add("tool_list_outputs",
        [{"role": "user", "content": "Weather and time?"},
         {"role": "assistant", "tool_calls": [_weather_call("call_1"), _time_call("call_2")]},
         {"role": "tool", "content": [
             {"type": "result", "tool_call_id": "call_2", "output": "14:32"},
             {"type": "result", "tool_call_id": "call_1",
              "output": [{"type": "text", "text": "21°C and sunny"}]}]}],
        [WEATHER_FN, TIME_FN])
    add("tool_list_output_reference",
        [{"role": "user", "content": "Weather?"},
         {"role": "assistant", "tool_calls": [_weather_call("call_1")]},
         {"role": "tool", "content": [
             {"type": "result", "tool_call_id": "call_1",
              "output": [{"type": "tool_reference", "name": "get_weather"}]}]}],
        [WEATHER_FN])
    add("tool_result_duplicate_id",
        [{"role": "user", "content": "Weather?"},
         {"role": "assistant", "tool_calls": [_weather_call("call_1")]},
         {"role": "tool", "tool_call_id": "call_1", "content": "first"},
         {"role": "tool", "tool_call_id": "call_1", "content": "second"}])
    add("tool_result_unknown_id",
        [{"role": "user", "content": "Weather?"},
         {"role": "assistant", "tool_calls": [_weather_call("call_1")]},
         {"role": "tool", "tool_call_id": "call_99", "content": "sunny"}])
    add("tool_result_no_id",
        [{"role": "user", "content": "Weather?"},
         {"role": "assistant", "tool_calls": [_weather_call("call_1")]},
         {"role": "tool", "content": "sunny"}])
    add("tool_result_text_parts",
        [{"role": "user", "content": "Weather in Paris?"},
         {"role": "assistant", "tool_calls": [_weather_call("call_1")]},
         {"role": "tool", "tool_call_id": "call_1", "content": [
             {"type": "text", "text": "21°C "},
             {"type": "text", "text": "and sunny"}]}])

    return {"controls": controls, "template": source, "cases": cases}


if __name__ == "__main__":
    sys.exit(main())
