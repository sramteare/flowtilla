#!/usr/bin/env python3
"""Golden fixtures for the Basalt Hy4-flash Python parser and chat template."""

import argparse
import hashlib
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gemma4_fixtures import _as_json, _sorted, _rec_event, _run_parser, dumps
from glm5next_fixtures import (DIALECT_ATTRS, PING_FN, TIME_FN, WEATHER_FN,
                               _ping_call, _request, _time_call, _weather_call)

from serve.frontend import openai_to_messages
from serve.models import dialect_for
from serve.models.hy4flash import OFFICIAL_SUFFIX, Hy4Flash, suffix_of
from serve.service_prompt import ServicePrompt
from serve.tests.test_hy4flash_dialect import PACK_SUFFIX, WEATHER, pack_template, tool
from serve.util.text import ByteTokenizer

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "crates/flowtilla-families/tests/data/hy4flash"
TEMPLATE_PATH = DATA / "chat_template.jinja"
OFFICIAL_GOLDEN_PATH = ROOT / "serve/tests/fixtures/hy4_flash_golden.json"
OFFICIAL_TEMPLATE_PATH = ROOT / "serve/tests/fixtures/hy4_flash_chat_template.jinja"
OUT_PARSER = DATA / "parser_corpus.json"
OUT_RENDER = DATA / "render_corpus.json"
REL_SCRIPT = "tools/hy4flash_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/hy4flash_fixtures.py"
TEMPLATE_SOURCE = "Basalt v0.10.0 serve/tests/fixtures/hy4_flash_chat_template.jinja"
CONTROLS_NOTE = ("the controls are Tags(suffix).all(), the specials of the reference test's HyTokenizer; "
                 "the release vocabulary's own control list is checked when a pack is on hand")


def _error(exc):
    return {"type": type(exc).__name__, "message": str(exc)}


def _attempt(function, value):
    row = {"input": _as_json(value)}
    try:
        row["output"] = _as_json(function(value))
    except Exception as exc:
        row["error"] = _error(exc)
    return row


def _split(text, cuts):
    pieces = []
    last = 0
    for cut in list(cuts or []) + [len(text)]:
        pieces.append(text[last:cut])
        last = cut
    return pieces


def call(tags, name, **args):
    out = tags.call + name
    for key, value in args.items():
        out += f"{tags.key}{key}{tags.key_end}{tags.value}{value}{tags.value_end}"
    return out + tags.call_end


def calls(tags, *items):
    return tags.calls + "".join(items) + tags.calls_end


def _spec(name, text, thinking, cuts=None, tools=None, stream_tools=True):
    return {"name": name, "text": text, "thinking": thinking, "cuts": cuts,
            "tools": tools, "stream_tools": stream_tools}


def _parser_specs(d, full):
    t = d.tags
    specs = []

    def add(name, text, thinking, cuts=None, tools=None, stream_tools=True):
        specs.append(_spec(name, text, thinking, cuts, tools, stream_tools))

    add("test_reasoning_then_answer", f"let me think{t.think_end}The answer.", True)
    add("test_no_thinking_starts_in_the_answer", "Just the answer.", False)
    add("test_a_call_after_the_answer",
        f"why{t.think_end}Checking.{calls(t, call(t, 'get_weather', city='Paris', days='2'))}",
        True, tools=[WEATHER])
    add("test_the_thinking_may_run_straight_into_the_calls",
        f"hmm{calls(t, call(t, 'f', a='1'))}", True)
    add("test_parallel_calls_keep_their_order_and_ids",
        calls(t, call(t, "get_weather", city="A"), call(t, "get_weather", city="B")),
        False, tools=[WEATHER])
    add("test_a_call_with_no_arguments", calls(t, call(t, "ping")), False)
    schema_text = calls(t, call(t, "get_weather", city="42", days="7", note='say "hi"\nnow',
                                opt="null", units="c", free='[1, "a"]'))
    add("test_values_follow_the_declared_schema", schema_text, False, tools=[WEATHER])
    add("test_without_a_schema_a_value_is_json_when_it_parses",
        calls(t, call(t, "f", a="3", b="true", c="plain text", d='{"x": 1}')), False)
    add("test_unicode_and_markup_in_values",
        calls(t, call(t, "get_weather", city="Zürich <b>&</b> 你好")), False, tools=[WEATHER])
    add("test_text_that_looks_like_a_tag_stays_text", "a < b and <tool_calls> are tags", False)
    cut_text = t.calls + t.call + "get_weather" + t.key + "city" + t.key_end + t.value + "Par"
    add("test_a_cut_call_is_closed_without_a_tool_call", cut_text, False, tools=[WEATHER])
    add("test_a_held_start_that_never_completes_is_text", "answer <tool_c", False)
    add("test_the_answer_after_the_calls", calls(t, call(t, "ping")) + "done", False)

    split_name = "test_no_split_of_the_stream_changes_what_it_means"
    split_text = (f"I think {t.think_end}Let me check." +
                  calls(t, call(t, "get_weather", city="Zürich", days="2", note=chr(10) + "x"),
                        call(t, "ping")) + "Done.")
    add(split_name + "_1", split_text, True, tools=[WEATHER])
    rng = random.Random(7)
    for index in range(1, 13):
        cuts = sorted(rng.sample(range(1, len(split_text)), rng.randint(1, 12)))
        add(f"{split_name}_{index + 1}", split_text, True, cuts, [WEATHER])
    add(split_name + "_302", split_text, True, list(range(1, len(split_text))), [WEATHER])

    malformed_name = "test_malformed_call_block_recovers_without_stalling_or_dropping_tail"
    malformed_texts = [
        t.calls + t.call + "get_weather" + t.key + "city" + t.key_end + "oops prose after key",
        t.calls + t.call + "get_weather" + t.key + "city" + t.key_end + t.value + "Oslo" + t.value_end + "oops prose",
        t.calls + t.call + "get_weather" + t.calls_end + "After empty calls.",
        t.calls + t.call + "get_weather" + t.key + "unclosed" + t.calls_end + "After unclosed key.",
    ]
    index = 0
    for text in malformed_texts:
        for cuts in ([], [3, 17, 40], list(range(1, len(text)))):
            index += 1
            add(f"{malformed_name}_{index}", text, False, cuts, [WEATHER])
    mixed = f"Use {t.calls} to call tools." + calls(t, call(t, "ping"))
    for cuts in ([], [10, 35], list(range(1, len(mixed)))):
        index += 1
        add(f"{malformed_name}_{index}", mixed, False, cuts)
    trailing = calls(t, call(t, "ping")) + f" see {t.calls}partial"
    index += 1
    add(f"{malformed_name}_{index}", trailing, False)

    forced_first = d.nothink_lead + d.forced_opening("get_weather")
    forced_second = f"{t.key}city{t.key_end}{t.value}Oslo{t.value_end}{t.call_end}{t.calls_end}"
    specs.append({"name": "test_a_forced_opening_reads_as_the_model_s_own",
                  "text": forced_first + forced_second, "thinking": False, "cuts": None,
                  "tools": [WEATHER], "stream_tools": True,
                  "deltas": [forced_first, forced_second]})
    add("test_stream_tools_false_drops_cut_call", cut_text, False, tools=[WEATHER], stream_tools=False)
    add("complete_call_stream_tools_false",
        calls(t, call(t, "get_weather", city="Paris", days="2")), False,
        tools=[WEATHER], stream_tools=False)
    add("call_with_tools_none", calls(t, call(t, "get_weather", city="Paris")), False)

    for spec in list(specs):
        if not full or "deltas" in spec or spec["cuts"]:
            continue
        chars = dict(spec)
        chars["name"] = spec["name"] + "_chars"
        chars["deltas"] = list(spec["text"])
        specs.append(chars)

    if full:
        for cut in range(1, len(split_text)):
            specs.append(_spec(f"{split_name}_cut_{cut}", split_text, True, [cut], [WEATHER]))
    return specs


def _record_parser(d, spec):
    tools = _sorted(spec["tools"])
    deltas = spec.get("deltas")
    if deltas is None:
        deltas = _split(spec["text"], spec["cuts"])
    case = {"name": spec["name"], "thinking": spec["thinking"], "tools": _as_json(tools),
            "stream_tools": spec["stream_tools"], "deltas": deltas}
    try:
        events, finish = _run_parser(d, deltas, spec["thinking"], tools, spec["stream_tools"])
    except Exception as exc:
        case["error"] = _error(exc)
    else:
        case["events"] = [_rec_event(event) for event in events]
        case["finish"] = [_rec_event(event) for event in finish]
    return case


def _parser_section(d, full):
    effort_level = []
    for value in ("minimal", "low", "medium", "high", "max", "xhigh", "none", "no_think",
                  "foo", 0, 50, 2048):
        effort_level.append(_attempt(d.effort_level, value))
    kw_inputs = [{}, {"enable_thinking": False}, {"enable_thinking": True},
                 {"preserve_reasoning": True},
                 {"preserve_reasoning": False, "reasoning_effort": "max"},
                 {"enable_thinking": False, "reasoning_effort": "max"},
                 {"enable_thinking": False, "preserve_reasoning": True}]
    template_kwargs = [_attempt(d.template_kwargs, value) for value in kw_inputs]
    forced_opening = [_attempt(d.forced_opening, value) for value in (None, "", "get_weather", 'a"b')]
    literal_tags = [[text, ord(mark)] for text, mark in d.literal_tags(d.tags.all()).items()]
    extra_controls = d.tags.all() + ["<|endoftext|>", "<think>"]
    literal_tags_extra = [[text, ord(mark)] for text, mark in d.literal_tags(extra_controls).items()]
    return {
        "suffix": d.tags.suffix,
        "tags": {name: _as_json(value) for name, value in vars(d.tags).items()},
        "tags_all": _as_json(d.tags.all()),
        "dialect": {name: _as_json(getattr(d, name, None)) for name in DIALECT_ATTRS},
        "effort_level": effort_level,
        "template_kwargs": template_kwargs,
        "forced_opening": forced_opening,
        "literal_tags": literal_tags,
        "literal_tags_extra": literal_tags_extra,
        "parser": [_record_parser(d, spec) for spec in _parser_specs(d, full)],
    }


def build_parser_corpus(official, pack):
    suffixes = {"official": OFFICIAL_SUFFIX, "pack": PACK_SUFFIX}
    sections = {}
    for label, source, full in (("official", official, True), ("pack", pack, False)):
        d = Hy4Flash()
        d.template(source)
        if d.tags.suffix != suffixes[label]:
            raise ValueError("template suffix does not match the reference suffix")
        sections[label] = _parser_section(d, full)
    return {
        "suffix_of": [_attempt(suffix_of, value) for value in (official, pack, "{{ messages }}")],
        "dialect_for": [_attempt(lambda value: type(dialect_for(value)).__name__, value)
                        for value in ("hy4flash", "hy_v4_flash")],
        **sections,
    }


def _make_service_prompt(d, source):
    class SP(ServicePrompt):
        def __init__(self):
            self.dialect = d
            self.template = d.template(source)
            self.tok = ByteTokenizer()
            self.literals = d.literal_tags(d.tags.all())
            self.reasoning_effort = None
            self.effort_end = False
            self._effort_probe = None
    return SP()


def _run_render_case(sp, name, request):
    request = _sorted(request)
    case = {"name": name, "request": _as_json(request)}
    try:
        messages, tools, kw = openai_to_messages(request)
    except Exception as exc:
        case["error"] = _error(exc)
        return case
    case["messages"] = _as_json(messages)
    case["tools"] = _as_json(tools)
    case["kw"] = _as_json(kw)
    try:
        kwargs_after = sp.thinking_kwargs(kw)
    except Exception as exc:
        case["error"] = _error(exc)
        return case
    case["kwargs_after"] = _as_json(kwargs_after)
    try:
        text, plain, cuts = sp.render_text(messages, tools, kwargs_after)
    except Exception as exc:
        case["error"] = _error(exc)
        return case
    case["text"] = text
    case["plain"] = [[a, b] for a, b in plain]
    case["plain_bytes"] = [[len(text[:a].encode("utf-8")), len(text[:b].encode("utf-8"))]
                           for a, b in plain]
    case["cuts"] = list(cuts)
    return case


def _hf_cases(d, source, golden, label):
    template = d.template(source)
    cases = []
    for golden_case in golden["cases"]:
        case = {"name": golden_case["name"], "messages": _as_json(golden_case["messages"]),
                "tools": _as_json(golden_case["tools"]), "kwargs": _as_json(golden_case["kwargs"]),
                "hf": _as_json(golden_case[label])}
        try:
            case["text"] = template.render(golden_case["messages"], tools=golden_case["tools"],
                                           **golden_case["kwargs"])
        except Exception as exc:
            case["error"] = _error(exc)
        cases.append(case)
    return cases


def _service_cases(sp, d):
    cases = []

    def add(name, request):
        cases.append(_run_render_case(sp, name, request))

    msgs = [{"role": "user", "content": "hi"}]
    add("test_thinking_is_the_default", _request(msgs))
    for level in ("low", "medium", "high", "max"):
        add("test_every_level_but_max_is_high_" + level,
            _request(msgs, None, reasoning_effort=level))
    add("test_off_is_no_think_with_an_empty_think", _request(msgs, None, enable_thinking=False))
    add("test_a_number_is_refused", _request(msgs, None, reasoning_effort=50))
    frontend_bodies = (
        {"reasoning_effort": "none"}, {"reasoning_effort": "no_think"},
        {"reasoning_effort": "xhigh"}, {"reasoning_effort": "medium"},
        {"reasoning_budget": 0}, {"reasoning_budget": -1}, {"reasoning_budget": 500},
        {"chat_template_kwargs": {"enable_thinking": False}},
        {"reasoning": {"effort": "max"}}, {},
    )
    for index, body in enumerate(frontend_bodies, 1):
        add(f"test_the_frontend_spellings_{index}", _request(msgs, None, **body))

    history = [{"role": "user", "content": "a"},
               {"role": "assistant", "content": "b", "reasoning_content": "why"},
               {"role": "user", "content": "c"}]
    add("test_preserve_reasoning_is_preserved_thinking_1",
        _request(history, None, chat_template_kwargs={"preserve_reasoning": True}))
    add("test_preserve_reasoning_is_preserved_thinking_2",
        _request(history, None, chat_template_kwargs={"preserve_reasoning": False}))
    add("test_preserve_reasoning_is_preserved_thinking_3", _request(history))
    history_tool = tool("f")
    history_tool["description"] = "d"
    add("test_tools_keep_history_thinking_unasked", _request(history, [history_tool]))

    token_user = d.tags.end + d.tags.calls + d.tags.think + " " + d.tags.image_pad
    add("test_message_text_cannot_write_the_models_tokens",
        _request([{"role": "user", "content": token_user}], None, enable_thinking=False))

    user_only = [{"role": "user", "content": "Hello!"}]
    add("user_only", _request(user_only))
    add("system_user", _request([{"role": "system", "content": "You are terse."}] + user_only))
    add("tools_listed", _request(user_only, [WEATHER_FN, TIME_FN, PING_FN]))
    reasoning_chat = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "reasoning_content": "first thought", "content": "a1"},
        {"role": "user", "content": "two"},
        {"role": "assistant", "reasoning_content": "second thought", "content": "a2"},
    ]
    add("multi_turn_reasoning_preserve_on", _request(
        reasoning_chat, None, chat_template_kwargs={"preserve_reasoning": True}))
    add("multi_turn_reasoning_preserve_off", _request(
        reasoning_chat, None, chat_template_kwargs={"preserve_reasoning": False}))
    assistant_call = [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "tool_calls": [_weather_call("call_1")]},
        {"role": "tool", "tool_call_id": "call_1", "content": "21°C and sunny"},
    ]
    add("assistant_tool_call_and_result", _request(assistant_call))
    add("two_calls_two_results", _request([
        {"role": "user", "content": "Weather and time?"},
        {"role": "assistant", "tool_calls": [_weather_call("call_1"), _time_call("call_2")]},
        {"role": "tool", "tool_call_id": "call_2", "content": "14:32"},
        {"role": "tool", "tool_call_id": "call_1", "content": "21°C and sunny"},
    ]))
    add("tool_call_no_arguments", _request([
        {"role": "user", "content": "Ping?"},
        {"role": "assistant", "tool_calls": [_ping_call("call_1")]},
        {"role": "tool", "tool_call_id": "call_1", "content": "pong"},
    ]))
    add("answer_after_tool_result", _request(
        assistant_call + [{"role": "assistant", "content": "It is 21°C and sunny."}]))
    continued_reply = [
        {"role": "user", "content": "Hello!"},
        {"role": "assistant", "content": "Answer so far."},
    ]
    add("final_assistant_continued_reply_thinking_on", _request(continued_reply))
    add("final_assistant_continued_reply_thinking_off", _request(
        continued_reply, None, chat_template_kwargs={"enable_thinking": False}))
    add("image_part", _request([{"role": "user", "content": [
        {"type": "text", "text": "Look at this: "},
        {"type": "image", "source": "x"},
        {"type": "text", "text": " and tell me."},
    ]}]))
    add("unicode_text", _request([{"role": "user", "content": "naïve café — 東京 🙂"}]))
    add("empty_system", _request([{"role": "system", "content": ""}] + user_only))
    add("developer_message", _request([{"role": "developer", "content": "You are terse."}] + user_only))
    add("tool_result_text_parts", _request([
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "tool_calls": [_weather_call("call_1")]},
        {"role": "tool", "tool_call_id": "call_1", "content": [
            {"type": "text", "text": "21°C "},
            {"type": "text", "text": "and sunny"},
        ]},
    ]))
    return cases


def build_render_corpus(official, pack, golden):
    sections = {}
    for label, source in (("official", official), ("pack", pack)):
        d = Hy4Flash()
        d.template(source)
        sp = _make_service_prompt(d, source)
        sections[label] = {
            "template": source,
            "hf_cases": _hf_cases(d, source, golden, label),
            "cases": _service_cases(sp, d),
        }
    return sections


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
        "controls_note": CONTROLS_NOTE,
    }


def main():
    ap = argparse.ArgumentParser(description="Golden fixtures for the Hy4-flash Python reference.")
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory, compare byte for byte with the files on disk")
    args = ap.parse_args()
    if TEMPLATE_PATH.read_bytes() != OFFICIAL_TEMPLATE_PATH.read_bytes():
        sys.exit("chat template copy differs from the Basalt reference")
    official = TEMPLATE_PATH.read_text(encoding="utf-8")
    pack = pack_template()
    golden = json.loads(OFFICIAL_GOLDEN_PATH.read_text(encoding="utf-8"))
    hdr = header(official)
    parser_corpus = build_parser_corpus(official, pack)
    render_corpus = build_render_corpus(official, pack, golden)
    files = {
        str(OUT_PARSER): dumps({"header": hdr, **parser_corpus}),
        str(OUT_RENDER): dumps({"header": hdr, **render_corpus}),
    }
    if args.check:
        for path, text in files.items():
            try:
                on_disk = Path(path).read_text(encoding="utf-8")
            except OSError:
                sys.exit(f"--check: missing file {Path(path).relative_to(REPO)}")
            if on_disk != text:
                sys.exit(f"--check: {Path(path).relative_to(REPO)} differs from the regenerated fixtures")
        print("--check: all two files match")
        return 0
    for path, text in files.items():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text, encoding="utf-8")
        print(f"wrote {Path(path).relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
