#!/usr/bin/env python3
"""Golden fixtures for the Basalt Inkling 2 Python dialect and chat template."""

import argparse
import copy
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
import serve.models.inkling2 as INK
from serve.tests.support import merged
from serve.tests.test_inkling2_dialect import OFFERED, InkTokenizer
from serve.tests.test_inkling2_vision import PNG
import serve.tests.test_inkling2_calls as CALLS
from serve.models.inkling2 import HEADER, THINK, TEXT, TOOL_JSON, END
from glm5next_fixtures import build_render_corpus as glm_render_corpus, _run_render_case, _request, WEATHER_FN, TIME_FN, PING_FN, _weather_call, _time_call

REPO = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = REPO / "crates/flowtilla-families/tests/data/inkling2/chat_template.jinja"
OUT_DIALECT = REPO / "crates/flowtilla-families/tests/data/inkling2/dialect_corpus.json"
OUT_RENDER = REPO / "crates/flowtilla-families/tests/data/inkling2/render_corpus.json"
OUT_PARSER = REPO / "crates/flowtilla-families/tests/data/inkling2/parser_corpus.json"
OUT_VISION = REPO / "crates/flowtilla-families/tests/data/inkling2/vision_corpus.json"
REL_SCRIPT = "tools/inkling2_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/inkling2_fixtures.py"
TEMPLATE_SOURCE = "Basalt v0.10.0 serve/tests/fixtures/inkling2_chat_template.jinja (MIT)"

CONTROLS = list(INK.OWN_TOKENS)

DIALECT_ATTRS = ("name", "stop_texts", "reasoning_close", "answer_lead", "call_newlines", "image_pad",
                 "image_start", "video_pad", "video_marker", "in_engine_vision", "vision_layers_key",
                 "caps", "reasoning_wrap_up", "reasoning_ban", "forced_call_ends_reply", "nothink_lead",
                 "video_max_tokens", "effort_turn", "marked_controls", "thinks_in_blocks",
                 "grammar_bans_thinking", "minimal_effort", "none_effort")


def build_reference(tokenizer=ByteTokenizer):
    dialect = dialect_for("inkling2")
    reference_template = ROOT / "serve/tests/fixtures/inkling2_chat_template.jinja"
    if not TEMPLATE_PATH.exists() or TEMPLATE_PATH.read_bytes() != reference_template.read_bytes():
        sys.exit("template copy differs from the Basalt reference")
    source = TEMPLATE_PATH.read_text(encoding="utf-8")
    controls = list(CONTROLS)

    class SP(ServicePrompt):
        def __init__(self):
            self.dialect = dialect
            self.template = dialect.template(source)
            self.tok = tokenizer()
            self.literals = dialect.literal_tags(CONTROLS)
            self.reasoning_effort = None
            self.effort_end = False
            self._effort_probe = None

    return dialect, source, controls, SP()


def build_vision_corpus(sp):
    url = "data:image/png;base64," + PNG
    cases = []
    one_picture = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "What is this?"},
    ]}]
    two_pictures = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "and"},
        {"type": "image_url", "image_url": {"url": url + "AA"}},
    ]}]

    def add(name, messages, counts):
        case = _run_render_case(sp, name, _request(messages))
        ids = sp.tok.encode(case["text"], parse_special=True, plain=case["plain"], cuts=case["cuts"])
        case["counts"] = counts
        case["ids"] = ids
        try:
            case["expanded"] = sp._expand_images(ids, counts)
        except Exception as exc:
            case["error"] = {"type": type(exc).__name__, "message": str(exc)}
        cases.append(case)

    add("one_picture", one_picture, [6])
    add("two_pictures", two_pictures, [6, 9])
    add("text_spells_pad", [{"role": "user", "content": [
        {"type": "text", "text": "the template writes " + INK.IMAGE + INK.IMAGE_PAD + INK.END + " per picture"},
        {"type": "image_url", "image_url": {"url": url}},
    ]}], [6])
    add("tool_result_picture", [
        {"role": "user", "content": "Look"},
        {"role": "assistant", "tool_calls": [_weather_call("call_1")]},
        {"role": "tool", "tool_call_id": "call_1", "content": [
            {"type": "image_url", "image_url": {"url": url}},
        ]},
    ], [3])
    add("too_many_counts", one_picture, [6, 9])
    add("too_few_counts", two_pictures, [6])
    return {"specials": list(INK.OWN_TOKENS), "cases": cases}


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
        "controls_note": "stand-in: OWN_TOKENS of serve/models/inkling2.py; the release vocabulary is not downloaded",
    }


def _capture(fn, inputs):
    rows = []
    for value in inputs:
        try:
            result = fn(value)
        except Exception as exc:
            rows.append({"input": _as_json(value), "error": {"type": type(exc).__name__, "message": str(exc)}})
        else:
            rows.append({"input": _as_json(value), "result": _as_json(result)})
    return rows


def build_dialect_corpus(dialect, controls):
    constant_names = ("HEADER", "THINK", "TEXT", "TOOL_ERROR", "TOOL_TEXT", "TOOL_JSON", "END", "END_TURN",
                      "IMAGE", "IMAGE_PAD", "OWN_TOKENS", "MARK0", "MAX_EFFORT")
    effort_inputs = ["minimal", "low", "medium", "high", "max", "xhigh", "none", "bogus",
                     0, 1, 50, 99, 100, 101, 2048]
    template_kwargs_inputs = [
        {},
        {"enable_thinking": False},
        {"enable_thinking": True},
        {"preserve_reasoning": True},
        {"enable_thinking": False, "reasoning_effort": "high", "preserve_reasoning": False},
        {"reasoning_effort": 0.5},
    ]
    forced_opening_inputs = [None, "", "get_weather", "ns.fn", 'a"b', "東京"]
    return {
        "constants": {n: _as_json(getattr(INK, n)) for n in constant_names},
        "dialect": {n: _as_json(getattr(dialect, n, None)) for n in DIALECT_ATTRS},
        "effort_level": _capture(dialect.effort_level, effort_inputs),
        "template_kwargs": _capture(dialect.template_kwargs, template_kwargs_inputs),
        "forced_opening": _capture(dialect.forced_opening, forced_opening_inputs),
        "literal_tags": [[text, ord(mark)] for text, mark in dialect.literal_tags(controls).items()],
        "literal_tags_empty": [[text, ord(mark)] for text, mark in dialect.literal_tags([]).items()],
    }


def _without_id(call):
    call = dict(call)
    call.pop("id", None)
    return call


def build_render_corpus(sp, dialect, source, controls):
    glm_cases = glm_render_corpus(sp, dialect, source, CONTROLS)["cases"]
    ink_cases = []
    user_only = [{"role": "user", "content": "Hello!"}]

    def add(name, messages, tools=None, **kwargs):
        ink_cases.append(_run_render_case(sp, name, _request(messages, tools, **kwargs)))

    add("effort_int_50", user_only, reasoning_effort=50)
    add("effort_int_100", user_only, reasoning_effort=100)
    add("effort_str_50", user_only, reasoning_effort="50")
    add("effort_int_101", user_only, reasoning_effort=101)
    add("effort_none", user_only, reasoning_effort="none")
    add("effort_xhigh", user_only, reasoning_effort="xhigh")
    add("reasoning_budget_0", user_only, reasoning_budget=0)
    add("reasoning_budget_neg", user_only, reasoning_budget=-1)

    add("two_calls_results_no_ids", [
        {"role": "user", "content": "Weather and time?"},
        {"role": "assistant", "tool_calls": [
            _without_id(_weather_call("call_1")),
            _without_id(_time_call("call_2")),
        ]},
        {"role": "tool", "content": "21°C and sunny"},
        {"role": "tool", "content": "14:32"},
    ])
    add("reasoning_and_call", [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "reasoning_content": "need weather", "tool_calls": [_weather_call("call_1")]},
        {"role": "tool", "tool_call_id": "call_1", "content": "21°C and sunny"},
    ])
    add("assistant_name_matches_call", [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "name": "get_weather", "tool_calls": [_weather_call("call_1")]},
        {"role": "tool", "tool_call_id": "call_1", "content": "21°C and sunny"},
    ])
    add("assistant_name_mismatch", [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "name": "get_time", "tool_calls": [_weather_call("call_1")]},
        {"role": "tool", "tool_call_id": "call_1", "content": "21°C and sunny"},
    ])

    sorted_call = _weather_call("call_1")
    sorted_call["function"] = dict(sorted_call["function"])
    sorted_call["function"]["arguments"] = '{"z": 1, "a": {"b": "é", "y": [1, 2]}, "M": true}'
    add("call_args_sorted", [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "tool_calls": [sorted_call]},
        {"role": "tool", "tool_call_id": "call_1", "content": "21°C and sunny"},
    ])
    add("audio_part", [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": "", "format": "wav"}},
    ]}])
    add("image_in_tool_result", [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "tool_calls": [_weather_call("call_1")]},
        {"role": "tool", "tool_call_id": "call_1", "content": [
            {"type": "image_url", "image_url": {"url": "data:,x"}},
        ]},
    ])
    add("literal_own_tokens_user", [{"role": "user", "content":
        "say <|message_model|> and <|end_message|> and <|content_thinking|>"}])

    golden_path = ROOT / "serve/tests/fixtures/inkling2_golden.json"
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    official = []
    for name, case in golden.items():
        text = dialect.template(source).render(case["messages"], tools=case["tools"], **case["kwargs"])
        assert text == case["text"]
        official.append({
            "name": _as_json(name),
            "messages": _as_json(case["messages"]),
            "tools": _as_json(case["tools"]),
            "kwargs": _as_json(case["kwargs"]),
            "text": _as_json(text),
        })

    return {"controls": CONTROLS, "template": source, "cases": glm_cases + ink_cases, "official": official}


def _parser_cases():
    D = (None, 1, 2, 3, 7, 13)
    W = CALLS.WIDTHS
    nl = chr(10)
    bs = chr(92)
    cases = []
    stalls = []

    def add(name, text, tools=OFFERED, widths=D):
        cases.append((name, text, tools, widths))

    add("reasoning_then_text", HEADER + THINK + "Let me see." + END + HEADER + TEXT + "Four." + END)

    def search_call(q):
        return HEADER + "search" + TOOL_JSON + '{"name":"search","args":{"q":"' + q + '"}}' + END

    add("calls_after_the_text", HEADER + THINK + "Search twice." + END + HEADER + TEXT + "On it." + END +
        search_call("one") + search_call("two"))
    add("every_split", HEADER + THINK + "a<b" + END + HEADER + TEXT + "x <|end y" + END + HEADER +
        "get_weather" + TOOL_JSON + '{"name":"get_weather","args":{"city":"Paris","n":[1,2]}}' + END)
    add("text_outside_a_block", "plain words")
    add("cut_off_call", HEADER + "search" + TOOL_JSON + '{"name":"search","args":{"q":"o')

    head = HEADER + "f" + TOOL_JSON + '{"name":"f","args":'
    cuts = (
        '{"s": "hel',
        '{"s": "hello", ',
        '{"n": 42, ',
        '{"s": "a", "n": tr',
        '{"s": "a", "k',
        '{"s": "a", "k":',
        '{"s": "a' + bs,
        '{"s": "' + bs + 'u00e',
        '{"l": [1, 2',
        '{"o": {"p": [{"q": null}',
        '{"n": 4',
        ' ',
        '',
    )
    for k, cut in enumerate(cuts):
        add(f"cut_off_call_json_{k}", head + cut, widths=(None, 1, 3))

    whole = HEADER + "f" + TOOL_JSON + '{"name":"f","args": {"a": [1, "x' + bs + '"y"], "b": {"c": true}} }' + END
    add("whole_call_args_alone", whole, widths=(None, 1, 2, 5))

    call = "get_weather" + TOOL_JSON + '{"name":"get_weather","args":{"city":"Paris"}}'
    without_tools = (
        HEADER + THINK + "Look it up." + END + HEADER + call + END,
        HEADER + TEXT + "On it." + END + HEADER + call + END,
        HEADER + call[len("get_weather"):] + END,
        call[len("get_weather"):],
        HEADER + call[:-12],
    )
    for k, reply in enumerate(without_tools):
        add(f"without_tools_{k}_none", reply, tools=None)
        add(f"without_tools_{k}_empty", reply, tools=[])

    disabled_call = "  f  " + TOOL_JSON + '{"name":"f","args":{"example":"' + HEADER + THINK + '"}}'
    for k, tail in enumerate((END + HEADER + TEXT + "after" + END, "", END[:3])):
        add(f"disabled_native_{k}", HEADER + THINK + "before" + END + HEADER + disabled_call + tail,
            tools=[], widths=(None, 1, 3, 13))

    zero_args = (
        HEADER + "get_time" + TOOL_JSON + '{"name":"get_time"}' + END,
        HEADER + "get_weather" + TOOL_JSON + '{"name":"get_weather","args" : {"city":"NYC"}}' + END,
    )
    for k, reply in enumerate(zero_args):
        add(f"zero_arg_{k}", reply, widths=(None, 1, 3, 7))

    add("header_no_name", HEADER + CALLS.ENVELOPE + END, tools=CALLS.TOOLS, widths=W)
    add("header_no_name_no_end", HEADER + CALLS.ENVELOPE, tools=CALLS.TOOLS, widths=W)
    for k, reply in enumerate((CALLS.ENVELOPE + END, CALLS.ENVELOPE)):
        add(f"bare_marker_{k}", reply, tools=CALLS.TOOLS, widths=W)
    stray_ends = (
        HEADER + TEXT + "On it." + END + HEADER + CALLS.ENVELOPE + END,
        END + HEADER + CALLS.ENVELOPE + END,
        "Sure." + CALLS.ENVELOPE + END,
    )
    for k, reply in enumerate(stray_ends):
        add(f"stray_end_{k}", reply, tools=CALLS.TOOLS, widths=W)

    named = HEADER + "edit_file" + TOOL_JSON + '{"name":"edit_file","args":{"path":"a"}}' + END
    block_left_open = []
    for opened in (TEXT + "On it.", THINK + "Edit it."):
        block_left_open.extend((HEADER + opened + named, HEADER + opened + HEADER + CALLS.ENVELOPE + END))
    for k, reply in enumerate(block_left_open):
        add(f"block_left_open_{k}", reply, tools=CALLS.TOOLS, widths=W)

    call_block = HEADER + "edit_file" + CALLS.ENVELOPE + END
    name_states = (HEADER + "Plain text." + END + call_block, HEADER + "Plain text." + call_block)
    for k, reply in enumerate(name_states):
        add(f"name_state_{k}", reply, tools=CALLS.TOOLS, widths=W)

    marker_bodies = ('{"args":{"q":"one"}}', '{"nam', "not json")
    k = 0
    for body in marker_bodies:
        for end in (END, ""):
            add(f"marker_names_nothing_{k}", TOOL_JSON + body + end, tools=CALLS.TOOLS, widths=W)
            k += 1

    cut_off_args = (
        HEADER + "edit_file" + TOOL_JSON + '{"name":"edit_file","args":{"path":"a',
        CALLS.ENVELOPE[:-9],
    )
    for k, reply in enumerate(cut_off_args):
        add(f"cut_off_args_{k}", reply, tools=CALLS.TOOLS, widths=W)

    def blocks(body):
        return HEADER + TEXT + body + END

    for formname, body in CALLS.Xml.FORMS.items():
        form_replies = (blocks(body), HEADER + body + END, body, blocks(body).replace(END, ""))
        for k, reply in enumerate(form_replies):
            add(f"xml_form_{formname.replace(' ', '_')}_{k}", reply, tools=CALLS.TOOLS, widths=W)

    body = CALLS.wrapped(CALLS.invoke())
    around = (
        "I'll edit it." + nl + nl + body,
        "I'll edit it. " + body + nl + nl + "Done.",
        body + nl + "Done.",
    )
    for k, reply in enumerate(around):
        add(f"text_around_{k}", blocks(reply), tools=CALLS.TOOLS, widths=W)

    second = CALLS.invoke({"path": "b.py", "old_string": "1", "new_string": "2"})
    parallel = (
        CALLS.wrapped(CALLS.invoke() + second),
        CALLS.invoke() + second,
        CALLS.wrapped(CALLS.invoke()) + CALLS.wrapped(second),
    )
    for k, body in enumerate(parallel):
        add(f"parallel_{k}", blocks(body), tools=CALLS.TOOLS, widths=W)

    typed = ('<invoke name="edit_file"><parameter name="path">a.py</parameter><parameter name="count">3</parameter>'
             '<parameter name="note" string="true">7</parameter><parameter name="flag" string="false">true</parameter></invoke>')
    add("typed_parameters", typed, tools=CALLS.TOOLS, widths=W)
    close_args = {"path": "a.xml", "old_string": "<a>1</parameter>" + nl + "more", "new_string": "x</invoke> y"}
    add("close_inside_value", CALLS.wrapped(CALLS.invoke(close_args)), tools=CALLS.TOOLS, widths=W)

    talk = (
        'Use <invoke name="edit_file"> to call it.',
        "Wrap calls in <tool_call> and <function_calls> tags.",
        "```xml" + nl + CALLS.wrapped(CALLS.invoke()) + nl + "```" + nl + "like that.",
        "Write `" + CALLS.invoke() + "` for a call.",
        "~~~" + nl + CALLS.invoke() + nl + "~~~",
        CALLS.invoke().replace("edit_file", "rm_rf"),
        CALLS.invoke()[:-len("</invoke>")],
        CALLS.wrapped(CALLS.invoke())[:30],
        '<invoke name="edit_file">no parameters here, just prose',
        "<tool_call>not a call</tool_call>",
    )
    for k, text in enumerate(talk):
        add(f"talk_{k}", blocks(text), tools=CALLS.TOOLS, widths=W)

    xml_without = blocks(CALLS.wrapped(CALLS.invoke()))
    add("xml_without_tools_none", xml_without, tools=None, widths=(7,))
    add("xml_without_tools_empty", xml_without, tools=[], widths=(7,))
    add("reasoning_never_call", HEADER + THINK + CALLS.wrapped(CALLS.invoke()) + END,
        tools=CALLS.TOOLS, widths=(5,))
    add("call_then_native", blocks(CALLS.wrapped(CALLS.invoke())) + HEADER + "edit_file" + TOOL_JSON +
        '{"name":"edit_file","args":{"path":"z"}}' + END, tools=CALLS.TOOLS, widths=W)

    def json_body(key="arguments"):
        return json.dumps({"name": "edit_file", key: CALLS.ARGS}, separators=(",", ":"))

    for key in ("arguments", "args"):
        body = json_body(key)
        replies = (body, "<tool_call>" + nl + body + nl + "</tool_call>", "On it." + nl + nl + body)
        for k, reply in enumerate(replies):
            add(f"json_call_{key}_{k}", reply, tools=CALLS.TOOLS, widths=W)

    add("json_in_block", HEADER + TEXT + json_body() + END, tools=CALLS.TOOLS, widths=W)
    functions_dot = "<functions.edit_file>" + "".join(
        f'<parameter name="{k}" string="true">{v}</parameter>' for k, v in CALLS.ARGS.items()) + "</functions.edit_file>"
    add("functions_dot", functions_dot, tools=CALLS.TOOLS, widths=W)
    not_calls = (
        json_body("args").replace('"edit_file"', '"other_tool"'),
        json.dumps(CALLS.ARGS, separators=(",", ":")),
        'The args are {"path": "a"} so we go.',
    )
    for k, text in enumerate(not_calls):
        add(f"not_a_call_{k}", text, tools=CALLS.TOOLS, widths=W)
    add("json_cut_off", '{"name":"edit_file","arguments":{"path":"a', tools=CALLS.TOOLS, widths=(None,))
    add("rename_header_vs_json", HEADER + "header" + TOOL_JSON + '{"name":"json","args":{}}' + END,
        tools=[{"name": "header"}, {"name": "json"}], widths=(None, 1, 3))
    add("tool_error_block", HEADER + INK.TOOL_ERROR + "oops" + END, tools=[{"name": "header"}], widths=(None, 1, 3))
    add("tool_text_block", HEADER + INK.TOOL_TEXT + "text" + END, tools=[{"name": "header"}], widths=(None, 1, 3))
    add("flush_before_reasoning", HEADER + TEXT + "Look: {" + END + HEADER + THINK + "more" + END,
        tools=CALLS.TOOLS, widths=(None, 1, 3))
    add("flush_before_native", HEADER + TEXT + "Sure.  " + END + HEADER + "edit_file" + TOOL_JSON +
        '{"name":"edit_file","args":{"path":"a"}}' + END, tools=CALLS.TOOLS, widths=(None, 1, 3))
    add("flush_partial_opener", HEADER + TEXT + "See <tool_" + END + HEADER + THINK + "x" + END,
        tools=CALLS.TOOLS, widths=(None, 1, 3))

    opener_pairs = (
        ("<tool_call>", " tags in prose without angle brackets"),
        ("<function_calls>", " in prose without angle brackets"),
        ('<invoke name="edit_file">', " is how you invoke it"),
    )
    for k, (opener, follow) in enumerate(opener_pairs):
        stalls.append((f"stall_{k}", [HEADER + TEXT + "Use " + opener] + list(follow), CALLS.TOOLS))
    zero_body = '<invoke name="edit_file"></invoke>'
    stalls.append(("stall_zero_arg", [HEADER + TEXT + zero_body, " Done now."], CALLS.TOOLS))
    return cases, stalls


def _run_inkling_layer(layer, name, text, tools, width, stream_tools, explicit_deltas=None):
    if layer == "blocks":
        parser = INK._Blocks(thinking=True, tools=tools, stream_tools=stream_tools)
    else:
        parser = INK.Inkling2Parser(thinking=True, tools=tools, stream_tools=stream_tools)
    if explicit_deltas is None:
        deltas = [text] if width is None else [text[i:i + width] for i in range(0, len(text), width)]
    else:
        deltas = explicit_deltas
    events = []
    per_delta = []
    for delta in deltas:
        returned = parser.feed(delta)
        per_delta.append([_rec_event(e) for e in returned])
        events.extend(copy.deepcopy(returned))
    returned = parser.finish()
    per_delta.append([_rec_event(e) for e in returned])
    events.extend(copy.deepcopy(returned))
    row = {
        "name": name,
        "width": width,
        "stream_tools": stream_tools,
        "tools": _as_json(tools),
        "merged": _as_json([list(x) for x in merged(events)]),
        "starts": [e.call.name for e in events if e.kind == "tool_start"],
    }
    if explicit_deltas is not None or width is None or width == 3:
        row["deltas"] = deltas
        row["per_delta"] = per_delta
    return row


def build_parser_corpus():
    cases, stalls = _parser_cases()
    rows = {"blocks": [], "parser": []}
    for name, text, tools, widths in cases:
        for width in widths:
            for stream_tools in (True, False):
                for layer in ("blocks", "parser"):
                    rows[layer].append(_run_inkling_layer(layer, name, text, tools, width, stream_tools))
    stall_rows = {"blocks": [], "parser": []}
    for name, deltas, tools in stalls:
        for layer in ("blocks", "parser"):
            stall_rows[layer].append(_run_inkling_layer(layer, name, None, tools, None, True, deltas))
    return {"blocks": rows["blocks"], "parser": rows["parser"],
            "stall": {"blocks": stall_rows["blocks"], "parser": stall_rows["parser"]}}


def main():
    ap = argparse.ArgumentParser(description="Golden fixtures for the Inkling 2 Python reference.")
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory, compare byte for byte with the files on disk")
    args = ap.parse_args()

    dialect, source, controls, sp = build_reference()
    hdr = header(source)
    dialect_corpus = build_dialect_corpus(dialect, controls)
    render_corpus = build_render_corpus(sp, dialect, source, controls)
    parser_corpus = build_parser_corpus()
    vision_sp = build_reference(InkTokenizer)[3]
    vision_corpus = build_vision_corpus(vision_sp)
    files = {
        str(OUT_DIALECT): dumps({"header": hdr, **dialect_corpus}),
        str(OUT_RENDER): dumps({"header": hdr, **render_corpus}),
        str(OUT_PARSER): dumps({"header": hdr, **parser_corpus}),
        str(OUT_VISION): dumps({"header": hdr, **vision_corpus}),
    }

    if args.check:
        for path, text in files.items():
            try:
                on_disk = Path(path).read_text(encoding="utf-8")
            except OSError:
                sys.exit(f"--check: missing file {path}")
            if on_disk != text:
                sys.exit(f"--check: {path} differs from the regenerated fixtures")
        print("--check: all four files match")
        return 0

    for path, text in files.items():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text, encoding="utf-8")
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
