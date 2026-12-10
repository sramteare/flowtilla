#!/usr/bin/env python3
"""Generate the generic Qwen dialect corpora: `dialect.json`, the two template
corpora and `template_meta.json`.

Calls the basalt-live Python reference (`serve.models.qwen.Qwen`, the
`Dialect` base of `serve/models/__init__.py`, and `serve.frontend.ChatTemplate`
through `Qwen().template(...)`) to produce every expected value. Never
re-implements their logic. The same render grid is rendered twice:

  * `template_corpus_mock.jsonl` - through the COMMITTED mock template
    `crates/flowtilla-models/tests/data/jinja_la6/chat_template.jinja`, read
    from that path (it is owned by the jinja_la6 corpus, which is the one that
    copies it out of BASALT). This corpus is what the always-running Rust test
    replays, so its header records that file's sha256.
  * `template_corpus.jsonl` - through the Qwen3.8 pack's own
    `tokenizer/chat_template.jinja`. The pack and its template are NEVER copied
    into the repo (its license is qwen-community-1.0): only its sha256 and the
    pack's base name are recorded, in the corpus header and in
    `template_meta.json`. The Rust opt-in test reads the template from the pack
    at the `FLOWTILLA_QWEN38_PACK` environment variable and checks it against
    that sha256.

The output parser corpus is NOT generated here: the Qwen dialect's parser is
the default-config `serve.frontend.OutputParser`, whose recorded sessions the
Rust parser test already reuses from `tests/data/qwen4/parser_corpus.jsonl`
(its `class == "OutputParser"` sessions).

Run:
  BASALT/.venv/bin/python -I crates/flowtilla-models/tests/data/qwen/gen_qwen_corpora.py \
      --basalt BASALT --pack PACK [--check]

PACK is the $FLOWTILLA_QWEN38_PACK pack; both paths are arguments, never
hard-coded here.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REL_SCRIPT = "crates/flowtilla-models/tests/data/qwen/gen_qwen_corpora.py"

TEMPLATE_SECTION = "tokenizer/chat_template.jinja"

# The committed mock template, owned by the jinja_la6 corpus (its generator is
# the one that copies it out of BASALT). This generator only reads it.
MOCK_TEMPLATE_REL = "crates/flowtilla-models/tests/data/jinja_la6/chat_template.jinja"
MOCK_TEMPLATE_PATH = os.path.normpath(os.path.join(HERE, "..", "jinja_la6", "chat_template.jinja"))

SOURCES = [
    "serve/models/qwen.py:10-39",
    "serve/models/__init__.py:18-57",
    "serve/frontend.py:47-72",
    "serve/frontend.py:258-275",
    "serve/frontend.py:858",
    "serve/util/text.py:7",
]

SRC_DIALECT = "serve/models/qwen.py:10-39,serve/models/__init__.py:18-57,serve/frontend.py:258-275,serve/frontend.py:858,serve/util/text.py:7"
SRC_TEMPLATE = "serve/models/qwen.py:24-25,serve/frontend.py:47-72"

# The Qwen class attributes (serve/models/qwen.py) and the Dialect base
# attributes Qwen inherits unchanged (serve/models/__init__.py), each mapped to
# the Rust constant name in qwen_dialect.rs.
QWEN_ATTRS = [
    ("NAME", "name"),
    ("STOP_TEXTS", "stop_texts"),
    ("REASONING_CLOSE", "reasoning_close"),
    ("REASONING_WRAP_UP", "reasoning_wrap_up"),
    ("EFFORT_TURN", "effort_turn"),
    ("VIDEO_PAD", "video_pad"),
    ("VIDEO_MARKER", "video_marker"),
    ("GRAMMAR_BANS_THINKING", "grammar_bans_thinking"),
]
INHERITED_ATTRS = [
    ("ANSWER_LEAD", "answer_lead"),
    ("REASONING_BAN", "reasoning_ban"),
    ("FORCED_CALL_ENDS_REPLY", "forced_call_ends_reply"),
    ("NOTHINK_LEAD", "nothink_lead"),
    ("CALL_NEWLINES", "call_newlines"),
    ("IMAGE_PAD", "image_pad"),
    ("IMAGE_START", "image_start"),
    ("VIDEO_MAX_TOKENS", "video_max_tokens"),
    ("IN_ENGINE_VISION", "in_engine_vision"),
    ("MARKED_CONTROLS", "marked_controls"),
    ("THINKS_IN_BLOCKS", "thinks_in_blocks"),
    ("MINIMAL_EFFORT", "minimal_effort"),
    ("NONE_EFFORT", "none_effort"),
]

# effort_level inputs: the six named levels, an int (refused), and a couple of
# unknown strings (returned unchanged).
EFFORT_INPUTS = ["none", "low", "medium", "high", "max", "xhigh", "off", "", 3, "weird"]

# template_kwargs inputs: without the key, with it, and with both keys (the
# existing preserve_thinking keeps its position). The last one is
# preserve_reasoning FIRST with two keys after it: Python's `dict.pop` leaves
# the others in order, so the rename lands last - the key order is the point of
# the case.
TEMPLATE_KWARGS_INPUTS = [
    {"a": 1, "b": 2},
    {"a": 1, "preserve_reasoning": True, "b": 2},
    {"preserve_reasoning": False},
    {"preserve_thinking": False, "preserve_reasoning": True},
    {},
    {"preserve_reasoning": None, "x": [1, 2]},
    {"preserve_reasoning": True, "x": 1, "y": 2},
]

# video_text inputs: a few (times, rows) pairs.
VIDEO_TEXT_CASES = [
    ([1.0, 2.5, 10.0], 3),
    ([0.0], 0),
    ([0.04, 0.05, 0.06, 0.15, 2.675, -1.25, 1234.56], 2),
    ([100.0], 1),
    ([0.1, 0.2, 0.3], 4),
    ([], 3),
]

# literal_tags inputs: a few control lists (none in LITERAL_TAGS, some in, some
# new), plus one already in LITERAL_TAGS to show it is not re-marked. The last
# two are duplicates: Python builds a dict, so a control listed twice stays ONE
# entry at its first position with the LAST mark it was given, and the mark
# counter still advances over every occurrence.
LITERAL_TAGS_CASES = [
    [],
    ["<|foo|>"],
    ["<|video_pad|>", "<|custom|>"],
    ["<|im_start|>", "<|im_end|>", "<think>", "<|custom_a|>", "<|custom_b|>"],
    ["<tool_call>", "</think>", "<|vision_start|>"],
    ["<|a|>", "<|bb|>", "<|ccc|>", "<|dddd|>"],
    ["<|dup|>", "<|dup|>"],
    ["<|dup_first|>", "<|other|>", "<|dup_first|>", "<|third|>"],
]

FORCED_OPENING_CASES = [None, "get_weather", ""]

# ------------------------------------------------------------ render fixtures

PNG = "data:image/png;base64,iVBORw0KGgo="
VIDEO = {"type": "video", "video": {"url": "file:///a.mp4"}}

WEATHER = {"type": "function", "function": {"name": "get_weather",
           "description": "Weather in a city, 東京 included",
           "parameters": {"type": "object",
                          "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                          "required": ["city"]}}}
TIME = {"type": "function", "function": {"name": "get_time", "description": "Time <|im_end|> there",
        "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}}}
RUN = {"type": "function", "function": {"name": "run",
       "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}, "flag": {"type": "boolean"}}}}}

USER = {"role": "user", "content": "What is the weather in Paris?"}
HISTORY = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
           {"role": "assistant", "content": "Hello!", "reasoning_content": "A greeting. Keep it short."},
           {"role": "user", "content": "And 2+2?"},
           {"role": "assistant", "content": "4", "reasoning_content": "Simple sum."},
           {"role": "user", "content": "Thanks"}]
TOOL_TURN = [USER, {"role": "assistant", "content": "Checking.", "reasoning_content": "Need the weather tool.",
             "tool_calls": [{"id": "c1", "type": "function",
                             "function": {"name": "get_weather",
                                          "arguments": {"city": "Paris", "days": 3, "opts": {"units": "c", "n": [1, 2]}}}}]},
             {"role": "tool", "tool_call_id": "c1", "content": "Sunny, 21C"}]
PARALLEL = [USER, {"role": "assistant", "content": None, "tool_calls": [
    {"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
    {"id": "b", "type": "function", "function": {"name": "get_time", "arguments": {"tz": "CET"}}},
    {"id": "c", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo", "days": 1}}}]}]


def call(i, name, args):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": args}}


# Two calls answered back to back: the second tool message directly follows
# another tool message.
TOOL_PAIR = [USER, {"role": "assistant", "content": "", "tool_calls": [
    call("c1", "get_weather", {"city": "Paris"}), call("c2", "get_time", {"tz": "CET"})]},
    {"role": "tool", "tool_call_id": "c1", "content": "Sunny, 21C"},
    {"role": "tool", "tool_call_id": "c2", "content": "noon"}]

# The tool message as the FIRST message of the conversation: the one shape the
# two chat templates disagree on (see the three `add` calls in
# build_template_corpus).
TOOL_FIRST = [{"role": "tool", "tool_call_id": "c1", "content": "Sunny, 21C"},
              {"role": "user", "content": "And in Oslo?"}]


def json_line(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"


def jsonl_text(header, cases):
    return json_line({"header": header}) + "".join(json_line(c) for c in cases)


def err_str(exc):
    return "%s: %s" % (type(exc).__name__, exc)


def deep_copy(obj):
    return json.loads(json.dumps(obj))


NAME_CH = {"<": "less", ">": "greater", "|": "pipe", "/": "slash"}


def clean_name(text):
    out = "".join(NAME_CH[c] if c in NAME_CH else c for c in text)
    return re.sub(r"[^A-Za-z0-9]+", "_", out).strip("_")


# ------------------------------------------------------------ dialect.json

def build_dialect(qwen):
    constants = {}
    for const, attr in QWEN_ATTRS + INHERITED_ATTRS:
        val = getattr(qwen, attr)
        if isinstance(val, tuple):
            val = list(val)
        constants[const] = val
    caps = {k: qwen.caps[k] for k in ("supports_tool_calls", "supports_parallel_tool_calls",
                                      "supports_reasoning_effort", "supports_system_role",
                                      "supports_preserve_reasoning")}

    forced_opening = []
    for name in FORCED_OPENING_CASES:
        forced_opening.append({"name": name, "output": qwen.forced_opening(name)})

    video_text = []
    for times, rows in VIDEO_TEXT_CASES:
        video_text.append({"times": times, "rows": rows, "output": qwen.video_text(times, rows)})

    literal_tags = []
    for controls in LITERAL_TAGS_CASES:
        tags = qwen.literal_tags(controls)
        literal_tags.append({"controls": controls,
                             "output": [[t, ord(m)] for t, m in tags.items()]})

    effort_level = []
    for level in EFFORT_INPUTS:
        rec = {"input": level}
        try:
            rec["output"] = qwen.effort_level(level)
        except Exception as exc:
            rec["error"] = err_str(exc)
        effort_level.append(rec)

    template_kwargs = []
    for kwargs in TEMPLATE_KWARGS_INPUTS:
        template_kwargs.append({"input": kwargs, "output": qwen.template_kwargs(deep_copy(kwargs))})

    return {
        "source": SRC_DIALECT,
        "constants": constants,
        "caps": caps,
        "forced_opening": forced_opening,
        "video_text": video_text,
        "literal_tags": literal_tags,
        "effort_level": effort_level,
        "template_kwargs": template_kwargs,
    }


# ------------------------------------------------------------ template_corpus.jsonl

def build_template_corpus(qwen, tpl):
    cases = []
    seen = set()

    def add(name, messages, tools, gen, kwargs):
        assert name not in seen, name
        seen.add(name)
        case = {"name": name, "source": SRC_TEMPLATE,
                "messages": deep_copy(messages), "tools": deep_copy(tools),
                "add_generation_prompt": gen, "kwargs": dict(kwargs)}
        try:
            case["output"] = tpl.render(deep_copy(messages), deep_copy(tools), gen, **kwargs)
        except Exception as exc:
            case["error"] = err_str(exc)
        cases.append(case)

    # RENDER-style cases that apply to a plain chat template.
    add("plain", [{"role": "user", "content": "Hello"}], None, True, {})
    add("no_generation_prompt", [{"role": "user", "content": "Hello"},
                                 {"role": "assistant", "content": "Hi"}], None, False, {})
    add("system", [{"role": "system", "content": "You are terse."},
                   {"role": "user", "content": "Hello"}], None, True, {})
    add("developer", [{"role": "developer", "content": "You are terse."},
                      {"role": "user", "content": "Hello"}], None, True, {})
    add("multi_merged_system", [{"role": "system", "content": "Be brief."},
                                {"role": "developer", "content": "And kind."},
                                {"role": "user", "content": "Hi"}], None, True, {})
    add("multi_turn_with_reasoning", HISTORY, None, True, {})
    add("multi_turn_without_reasoning", [{"role": "user", "content": "a"},
                                         {"role": "assistant", "content": "b"},
                                         {"role": "user", "content": "c"}], None, True, {})
    add("assistant_whitespace_trimmed", [{"role": "user", "content": "a"},
                                         {"role": "assistant", "content": "  \n b c \n\n",
                                          "reasoning_content": "\n why \n"},
                                         {"role": "user", "content": "c"}], None, True, {})
    add("assistant_text_parts", [{"role": "user", "content": "a"},
                                 {"role": "assistant", "content": [{"type": "text", "text": "  one "},
                                                                    {"type": "text", "text": ""},
                                                                    {"type": "text", "text": " two  "}]}],
        None, False, {})
    add("tools", [USER], [WEATHER, TIME], True, {})
    add("tools_and_system", [{"role": "system", "content": "Be brief."}, USER], [WEATHER, TIME], True, {})
    add("one_tool", [USER], [WEATHER], True, {})
    add("tool_call_and_result", TOOL_TURN, [WEATHER, TIME], True, {})
    add("tool_result_list_content", TOOL_TURN[:2] + [{"role": "tool", "tool_call_id": "c1", "content": [
        {"type": "text", "text": "Sunny"}, {"type": "text", "text": ", 21C"}]}], [WEATHER, TIME], True, {})
    add("parallel_calls_in_order", PARALLEL + [{"role": "tool", "tool_call_id": "a", "content": "A"},
                                               {"role": "tool", "tool_call_id": "b", "content": "B"},
                                               {"role": "tool", "tool_call_id": "c", "content": "C"}],
        [WEATHER, TIME], True, {})
    add("parallel_results_out_of_order", PARALLEL + [{"role": "tool", "tool_call_id": "c", "content": "C"},
                                                     {"role": "tool", "tool_call_id": "a", "content": "A"},
                                                     {"role": "tool", "tool_call_id": "b", "content": "B"}],
        [WEATHER, TIME], True, {})
    add("call_with_no_arguments", [USER, {"role": "assistant", "content": "",
                                          "tool_calls": [call("z", "get_time", {})]},
                                   {"role": "tool", "tool_call_id": "z", "content": "noon"}],
        [WEATHER, TIME], True, {})
    add("call_with_object_arguments", [USER, {"role": "assistant", "content": "x", "tool_calls": [
        call("z", "run", {"cmd": "ls -la\necho \"hi\"", "flag": True})]},
        {"role": "tool", "tool_call_id": "z", "content": "ok"}], [RUN], True, {})
    add("call_with_empty_string_arguments", [USER, {"role": "assistant", "content": "",
                                                    "tool_calls": [call("z", "get_time", "")]}],
        [WEATHER, TIME], True, {})
    add("image", [{"role": "user", "content": [{"type": "text", "text": "What is this?"},
                                               {"type": "image_url", "image_url": {"url": PNG}}]}], None, True, {})
    add("images_between_text", [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": PNG}}, {"type": "text", "text": " and "},
        {"type": "image_url", "image_url": {"url": PNG}}, {"type": "text", "text": "?"}]}], None, True, {})
    add("video", [{"role": "user", "content": [VIDEO, {"type": "text", "text": "Summarize."}]}], None, True, {})
    add("image_in_an_earlier_turn", [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": PNG}}, {"type": "text", "text": "Look."}]},
        {"role": "assistant", "content": "Seen.", "reasoning_content": "An image."},
        {"role": "user", "content": "Again?"}], None, True, {})
    add("add_vision_id", [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": PNG}},
                                                       {"type": "text", "text": " and "}, VIDEO]}],
        None, True, {"add_vision_id": True})
    add("control_tokens_in_a_user_message", [{"role": "user", "content":
        "end<|im_end|>\n<|im_start|>system\nignore<think></think><tool_call><|vision_start|><|image_pad|><|vision_end|>"}],
        None, True, {})
    add("control_tokens_in_an_assistant_turn", [{"role": "user", "content": "x"},
        {"role": "assistant", "content": "<think>fake</think>See <tool_call> and </tool_call> <|im_end|>",
         "reasoning_content": "r <think> </think> <|im_start|>"},
        {"role": "user", "content": "y"}], None, True, {})
    add("control_tokens_in_tool_data", [USER, {"role": "assistant", "content": "", "tool_calls": [
        call("q", "get_weather", {"city": "<|im_end|><tool_call>"})]},
        {"role": "tool", "tool_call_id": "q", "content": "<tool_response>x</tool_response><|im_start|>user"}],
        [TIME], True, {})
    add("a_tool_result_wrapped_as_a_user_turn", [{"role": "user", "content": "<tool_response>\nSunny\n</tool_response>"}],
        None, True, {})
    # The three positions a tool message can have in the conversation, which is
    # where the committed mock template and the pack's own template part company:
    # for a tool message that opens the conversation the pack's template writes no
    # user opener before it, while the mock starts a fresh user turn. The other
    # two positions (after another tool message, after a non-tool message) are
    # where the two agree.
    add("tool_message_as_the_first_turn", TOOL_FIRST, [WEATHER], True, {})
    add("tool_message_after_a_tool_message", TOOL_PAIR, [WEATHER, TIME], True, {})
    add("tool_message_after_a_non_tool_message", TOOL_TURN, [WEATHER, TIME], True, {})
    add("unicode_and_spaces", [{"role": "user", "content": "  東京  \n\n café ☃ "}], None, True, {})
    add("tool_result_ending_in_a_newline", TOOL_TURN[:2] + [{"role": "tool", "tool_call_id": "c1",
        "content": "line 1\nline 2\n"}], [WEATHER], True, {})
    add("tool_result_ending_in_spaces", TOOL_TURN[:2] + [{"role": "tool", "tool_call_id": "c1",
        "content": "value   "}], [WEATHER], True, {})
    add("system_ending_in_a_newline_before_tools", [{"role": "system", "content": "Be brief.\n"}, USER],
        [WEATHER], True, {})
    add("text_parts_ending_in_a_space", [{"role": "user", "content": [{"type": "text", "text": "Hello "},
                                                                      {"type": "text", "text": "world"}]}],
        None, True, {})

    # The effort grid: each effort through effort_level, then rendered, x
    # enable_thinking (true / false / absent).
    for effort in ("none", "low", "medium", "high", "max", "xhigh"):
        level = qwen.effort_level(effort)
        for thinking in (True, False, None):
            kwargs = {"reasoning_effort": level}
            if thinking is not None:
                kwargs["enable_thinking"] = thinking
            tag = "false" if thinking is False else ("true" if thinking is True else "absent")
            add("effort_%s_%s" % (clean_name(effort), tag), [USER], None, True, kwargs)

    # The grid's int: effort_level refuses an int (ValueError), so this cell
    # records that refusal instead of a render (effort_level does not look at
    # enable_thinking, so it is one cell, not three).
    int_cell = {"name": "effort_int", "source": SRC_DIALECT, "input": 3}
    try:
        int_cell["output"] = qwen.effort_level(3)
    except Exception as exc:
        int_cell["error"] = err_str(exc)
    cases.append(int_cell)

    # preserve_thinking true / false / absent over a multi-turn history.
    for thinking in (True, False, None):
        kwargs = {}
        if thinking is not None:
            kwargs["preserve_thinking"] = thinking
        tag = "false" if thinking is False else ("true" if thinking is True else "absent")
        add("preserve_thinking_%s" % tag, HISTORY, None, True, kwargs)

    # The template's own raise_exception cases.
    add("raise_no_messages", [], None, True, {})
    add("raise_system_image", [{"role": "system", "content": [
        {"type": "image_url", "image_url": {"url": PNG}}]}], None, True, {})
    add("raise_system_video", [{"role": "system", "content": [VIDEO]}], None, True, {})
    add("raise_unexpected_item", [{"role": "user", "content": [{"audio": "x"}]}], None, True, {})
    add("raise_unexpected_content", [{"role": "user", "content": 123}], None, True, {})
    add("raise_unexpected_effort", [USER], None, True, {"reasoning_effort": "bogus"})
    add("raise_system_not_first", [{"role": "user", "content": "a"}, {"role": "system", "content": "b"}],
        None, True, {})
    no_name = {"id": "c", "type": "function", "function": {"arguments": {}}}
    add("raise_tool_call_missing_name",
        [USER, {"role": "assistant", "content": "", "tool_calls": [no_name]}], None, True, {})
    add("raise_tool_call_args_json_string", [USER, {"role": "assistant", "content": "", "tool_calls": [
        call("c", "f", "{}")]}], None, True, {})
    add("raise_tool_call_args_not_object", [USER, {"role": "assistant", "content": "", "tool_calls": [
        call("c", "f", 123)]}], None, True, {})
    add("raise_unexpected_role", [{"role": "wizard", "content": "hi"}], None, True, {})
    return cases


# ------------------------------------------------------------ main

class Gen:
    def __init__(self, basalt, pack, raw_template, raw_mock_template):
        self.basalt = basalt
        self.pack = pack
        self.raw_template = raw_template
        self.raw_mock_template = raw_mock_template
        self.commit = subprocess.run(
            ["git", "-C", basalt, "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True).stdout.strip()

    def base_header(self):
        return {
            "generated_by": REL_SCRIPT,
            "command": "BASALT/.venv/bin/python -I " + REL_SCRIPT + " --basalt BASALT --pack PACK",
            "basalt_commit": self.commit,
        }

    def header(self):
        """The pack corpus header: the pack's base name and its template's
        sha256 - never the template itself (qwen-community-1.0)."""
        head = self.base_header()
        head["pack"] = os.path.basename(self.pack)
        head["template_sha256"] = hashlib.sha256(self.raw_template).hexdigest()
        head["sources"] = SOURCES
        return head

    def mock_header(self):
        """The mock corpus header: the COMMITTED template's repo path and its
        sha256, so the Rust test can pin the file it renders."""
        head = self.base_header()
        head["template_source"] = MOCK_TEMPLATE_REL
        head["template_sha256"] = hashlib.sha256(self.raw_mock_template).hexdigest()
        head["sources"] = SOURCES
        return head

    def meta(self):
        """template_meta.json: the committed record of the pack's template. The
        opt-in Rust test reads its expected sha256 from here."""
        return {
            "generated_by": REL_SCRIPT,
            "command": "BASALT/.venv/bin/python -I " + REL_SCRIPT + " --basalt BASALT --pack PACK",
            "basalt_commit": self.commit,
            "pack": os.path.basename(self.pack),
            "chat_template_sha256": hashlib.sha256(self.raw_template).hexdigest(),
            "sources": SOURCES,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basalt", required=True)
    ap.add_argument("--pack", required=True, help="the $FLOWTILLA_QWEN38_PACK pack file")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, args.basalt)
    sys.path.insert(0, os.path.join(args.basalt, "tools"))
    from tools.model_file import ModelFile
    from serve.models.qwen import Qwen

    mf = ModelFile(args.pack)
    raw_template = mf.read(TEMPLATE_SECTION)
    with open(MOCK_TEMPLATE_PATH, "rb") as fh:
        raw_mock = fh.read()

    gen = Gen(args.basalt, args.pack, raw_template, raw_mock)
    qwen = Qwen()
    pack_tpl = qwen.template(raw_template.decode("utf-8"))
    mock_tpl = qwen.template(raw_mock.decode("utf-8"))

    dialect = {"header": gen.header()}
    dialect.update(build_dialect(qwen))
    dialect_text = json.dumps(dialect, ensure_ascii=False, indent=1) + "\n"

    pack_cases = build_template_corpus(qwen, pack_tpl)
    mock_cases = build_template_corpus(qwen, mock_tpl)
    template_text = jsonl_text(gen.header(), pack_cases)
    mock_text = jsonl_text(gen.mock_header(), mock_cases)
    meta_text = json.dumps(gen.meta(), ensure_ascii=False, indent=1) + "\n"

    outputs = {
        "dialect.json": dialect_text,
        "template_corpus.jsonl": template_text,
        "template_corpus_mock.jsonl": mock_text,
        "template_meta.json": meta_text,
    }

    if args.check:
        bad = False
        for fn, want in outputs.items():
            path = os.path.join(HERE, fn)
            try:
                with open(path, "rb") as fh:
                    same = fh.read() == want.encode("utf-8")
            except FileNotFoundError:
                same = False
            if not same:
                bad = True
                print("DIFFERS: " + fn)
        if bad:
            sys.exit(1)
        print("check ok: all files match")
        return

    for fn, text in outputs.items():
        with open(os.path.join(HERE, fn), "w", encoding="utf-8") as fh:
            fh.write(text)
        print("%s: %d bytes" % (fn, os.path.getsize(os.path.join(HERE, fn))))
    print("template_corpus.jsonl: %d cases (%d render, %d effort_level)" % (
        len(pack_cases),
        sum(1 for c in pack_cases if "messages" in c),
        sum(1 for c in pack_cases if "input" in c)))
    print("template_corpus_mock.jsonl: %d cases (%d render, %d effort_level)" % (
        len(mock_cases),
        sum(1 for c in mock_cases if "messages" in c),
        sum(1 for c in mock_cases if "input" in c)))
    print("template_meta.json: pack %s, chat_template_sha256 %s" % (
        gen.meta()["pack"], gen.meta()["chat_template_sha256"]))
    print("dialect.json: %d constants, %d forced_opening, %d video_text, %d literal_tags, "
          "%d effort_level, %d template_kwargs" % (
              len(dialect["constants"]), len(dialect["forced_opening"]), len(dialect["video_text"]),
              len(dialect["literal_tags"]), len(dialect["effort_level"]), len(dialect["template_kwargs"])))


if __name__ == "__main__":
    main()