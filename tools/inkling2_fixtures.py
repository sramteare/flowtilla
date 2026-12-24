#!/usr/bin/env python3
"""Golden fixtures for the Basalt Inkling 2 Python dialect and chat template."""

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
import serve.models.inkling2 as INK
from glm5next_fixtures import build_render_corpus as glm_render_corpus, _run_render_case, _request, WEATHER_FN, TIME_FN, PING_FN, _weather_call, _time_call

REPO = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = REPO / "crates/flowtilla-families/tests/data/inkling2/chat_template.jinja"
OUT_DIALECT = REPO / "crates/flowtilla-families/tests/data/inkling2/dialect_corpus.json"
OUT_RENDER = REPO / "crates/flowtilla-families/tests/data/inkling2/render_corpus.json"
REL_SCRIPT = "tools/inkling2_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/inkling2_fixtures.py"
TEMPLATE_SOURCE = "Basalt v0.10.0 serve/tests/fixtures/inkling2_chat_template.jinja (MIT)"

CONTROLS = list(INK.OWN_TOKENS)

DIALECT_ATTRS = ("name", "stop_texts", "reasoning_close", "answer_lead", "call_newlines", "image_pad",
                 "image_start", "video_pad", "video_marker", "in_engine_vision", "vision_layers_key",
                 "caps", "reasoning_wrap_up", "reasoning_ban", "forced_call_ends_reply", "nothink_lead",
                 "video_max_tokens", "effort_turn", "marked_controls", "thinks_in_blocks",
                 "grammar_bans_thinking", "minimal_effort", "none_effort")


def build_reference():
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
            self.tok = ByteTokenizer()
            self.literals = dialect.literal_tags(CONTROLS)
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
    sorted_call["function"]["arguments"] = '{"z": 1, "a": {"y": [1, 2], "b": "é"}, "M": true}'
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


def main():
    ap = argparse.ArgumentParser(description="Golden fixtures for the Inkling 2 Python reference.")
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory, compare byte for byte with the files on disk")
    args = ap.parse_args()

    dialect, source, controls, sp = build_reference()
    hdr = header(source)
    dialect_corpus = build_dialect_corpus(dialect, controls)
    render_corpus = build_render_corpus(sp, dialect, source, controls)
    files = {
        str(OUT_DIALECT): dumps({"header": hdr, **dialect_corpus}),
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


if __name__ == "__main__":
    sys.exit(main())
