#!/usr/bin/env python3
"""Golden fixtures: the Python reference's parse/render/tokenize output for Muse Glimmer (P0).

The Python reference tree comes from the environment and nowhere else: `$BASALT_REF` must name
the Basalt v0.10.0 @ a4cfc94f7 checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one. The model pack is passed with `--pack` and is never copied
into the repo (the header stores only its base name and the sha256 of each `tokenizer/*` section).

Usage:
    $BASALT_REF/.venv/bin/python -I tools/museglimmer_fixtures.py --pack PACK [--check]

`--check` regenerates in memory and compares byte for byte with the files on disk (exit 1 naming
the differing file); regenerate, never edit by hand. Inputs (messages, tools, kwargs) are key-sorted
before they run, so the stored input is exactly the input rendered.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/museglimmer_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the Basalt v0.10.0 @ a4cfc94f7 checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/museglimmer_fixtures.py --pack PACK"
    )
ROOT = Path(os.environ[REFERENCE])
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from tools.model_file import ModelFile
from serve.server import tokenizer_of
from serve.models import dialect_for
from serve.service_prompt import ServicePrompt
from serve.util.text import control_literals
import serve.models.museglimmer as MG

REPO = Path(__file__).resolve().parents[1]
OUT_PARSER = REPO / "crates/flowtilla-models/tests/data/museglimmer/parser_corpus.json"
OUT_RENDER = REPO / "crates/flowtilla-engine/tests/data/museglimmer/render_corpus.json"
OUT_TOKENIZER = REPO / "crates/flowtilla-models/tests/data/museglimmer/tokenizer_corpus.json"
REL_SCRIPT = "tools/museglimmer_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/museglimmer_fixtures.py --pack PACK"


def build_reference(pack):
    """The reference objects, exactly as the brief specifies (Basalt v0.10.0)."""
    mf = ModelFile(pack)
    raw = {os.path.basename(s): mf.read(s) for s in mf.sections if s.startswith("tokenizer/")}
    tok = tokenizer_of(raw)
    dialect = dialect_for("museglimmer")          # MG.MuseGlimmer
    controls = control_literals(tok)

    class SP(ServicePrompt):                      # the Service's prompt path, nothing else
        def __init__(self):
            self.dialect = dialect
            self.template = dialect.template(raw["chat_template.jinja"].decode("utf-8"))
            self.tok = tok
            self.literals = dialect.literal_tags(controls)
            self.reasoning_effort = None
            self.effort_end = False
            self._effort_probe = None
    sp = SP()
    return mf, raw, tok, dialect, controls, sp


def header(mf, pack):
    """The shared header: what generated this, how to regenerate it, and what the pack was."""
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return {
        "generated_by": REL_SCRIPT,
        "command": COMMAND,
        "basalt_commit": commit,
        "pack": os.path.basename(pack),
        "sections_sha256": {
            s: hashlib.sha256(mf.read(s)).hexdigest()
            for s in mf.sections if s.startswith("tokenizer/")
        },
    }


def dumps(obj):
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main():
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    ap = argparse.ArgumentParser(
        description="Golden fixtures: the Python reference's parse/render/tokenize output "
                    "for Muse Glimmer (P0).")
    ap.add_argument("--pack", required=True, help="the .basalt pack file (read via ModelFile only)")
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory, compare byte for byte with the files on disk")
    args = ap.parse_args()
    pack = args.pack

    mf, raw, tok, dialect, controls, sp = build_reference(pack)
    hdr = header(mf, pack)

    parser_corpus = build_parser_corpus(mf, raw, tok, dialect, controls, sp)
    render_corpus = build_render_corpus(mf, raw, tok, dialect, controls, sp)
    case1 = next(c for c in render_corpus["cases"] if c["name"] == "user_only")
    if "text" not in case1:
        sys.exit("render corpus case 1 (user_only) raised; the tokenizer corpus needs its text")
    tokenizer_corpus = build_tokenizer_corpus(mf, raw, tok, dialect, controls, sp, case1["text"])

    files = {
        str(OUT_PARSER): dumps({"header": hdr, **parser_corpus}),
        str(OUT_RENDER): dumps({"header": hdr, **render_corpus}),
        str(OUT_TOKENIZER): dumps({"header": hdr, **tokenizer_corpus}),
    }

    if args.check:
        for path, text in files.items():
            try:
                on_disk = Path(path).read_text(encoding="utf-8")
            except OSError:
                sys.exit(f"--check: missing file {path}")
            if on_disk != text:
                sys.exit(f"--check: {path} differs from the regenerated fixtures")
        print("--check: all three files match")
        return 0

    for path, text in files.items():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text, encoding="utf-8")
        print(f"wrote {path}")
    return 0


# --- Step 1: parser_corpus.json -------------------------------------------------------------

PARSER_CONSTANTS = ("BOS", "START", "MESSAGE", "EOM", "EOT", "END_TEXT", "ROLE", "CALLS", "CALLS_END",
                    "INVOKE_END", "PARAM_END", "IMAGE_PAD", "VIDEO_PAD", "IMAGE_START", "IMAGE_END",
                    "VID_START", "VID_END", "VID_SEP", "OWN_TOKENS", "MARK0", "EFFORTS")
DIALECT_ATTRS = ("name", "stop_texts", "reasoning_close", "answer_lead", "call_newlines", "image_pad",
                 "image_start", "video_pad", "video_marker", "in_engine_vision", "vision_layers_key",
                 "caps", "reasoning_wrap_up", "reasoning_ban", "forced_call_ends_reply", "nothink_lead",
                 "video_max_tokens", "effort_turn", "marked_controls", "thinks_in_blocks",
                 "grammar_bans_thinking", "minimal_effort", "none_effort")

WEATHER = {"name": "get_weather",
           "parameters": {"type": "object",
                          "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                          "required": ["city"]}}
TYPED = {"name": "typed",
         "parameters": {"type": "object",
                        "properties": {"count": {"type": "integer"}, "meta": {"type": "object"}}}}
QUOTE = {"name": "quote",
         "parameters": {"type": "object", "properties": {'say "hi"': {"type": "string"}}}}
NOTE = {"name": "note",
        "parameters": {"type": "object", "properties": {"note": {"type": "string"}}}}


def _as_json(obj):
    """JSON-shaped: tuples as lists, everything else as it is."""
    if isinstance(obj, (tuple, list)):
        return [_as_json(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _as_json(v) for k, v in obj.items()}
    return obj


def _sorted(obj):
    """Key-sorted deep copy (None stays None): run the inputs in the key order the files store."""
    return json.loads(json.dumps(obj, sort_keys=True))


def _rec_event(e):
    """An Event as recorded. ToolCall.id is left out: a fresh uuid4 per call, so recording it
    would make --check fail on every run (the brief's record spec has the same fields)."""
    return {"kind": e.kind, "text": e.text,
            "call": None if e.call is None else {"name": e.call.name, "arguments": _as_json(e.call.arguments)}}


def _run_parser(dialect, deltas, thinking, tools, stream_tools):
    tools = _sorted(tools)
    p = dialect.parser(thinking, tools, stream_tools)
    events = []
    for delta in deltas:
        events += p.feed(delta)
    return events, p.finish()


def _calls_body(name, params):
    s = '<atem:function_calls>\n<atem:invoke name="%s">\n' % name
    for k, v in params:
        s += '<atem:parameter name="%s">%s</atem:parameter>\n' % (k, v)
    return s + '</atem:invoke>\n</atem:function_calls>'


def build_parser_corpus(mf, raw, tok, dialect, controls, sp):
    constants = {}
    for n in PARSER_CONSTANTS:
        constants[n] = _as_json(getattr(MG, n))
    for n in DIALECT_ATTRS:
        constants[n] = _as_json(getattr(dialect, n))

    effort_inputs = ["low", "medium", "high", "xhigh", "max", "none", "minimal", "foo", "",
                     0, 8, 19, 20, 21, 100, 144, 145, 300, 384, 385, 512, 10000]
    effort_level = [{"input": x, "output": dialect.effort_level(x)} for x in effort_inputs]

    kw_inputs = [{}, {"enable_thinking": True}, {"enable_thinking": False},
                 {"enable_thinking": False, "reasoning_effort": "high"},
                 {"reasoning_effort": "medium"}, {"preserve_reasoning": True},
                 {"preserve_reasoning": False, "enable_thinking": False}]
    template_kwargs = [{"input": kw, "output": _as_json(dialect.template_kwargs(kw))} for kw in kw_inputs]

    forced_opening = [{"input": n, "output": dialect.forced_opening(n)}
                      for n in (None, "get_weather", "ns.fn", 'a"b')]

    video_inputs = [([0.0], 1), ([0.0, 1.0], 3), ([0.25, 2.5, 10.04], 2), ([], 4)]
    video_text = [{"input": {"times": t, "rows": r}, "output": dialect.video_text(t, r)}
                  for t, r in video_inputs]

    tags = dialect.literal_tags(controls)
    literal_tags = [[text, ord(mark)] for text, mark in tags.items()]

    pcases = [
        ("string_param", {"get_weather": WEATHER},
         _calls_body("get_weather", [("city", "Paris")])),
        ("int_and_object_params", {"typed": TYPED},
         _calls_body("typed", [("count", "42"), ("meta", '{"a": [1, 2]}')])),
        ("entities_in_name_and_value", {"quote": QUOTE},
         _calls_body("quote", [("say &quot;hi&quot;", "a &amp; b &lt; c")])),
        ("entities_in_invoke_and_param_names", {},
         _calls_body("a&amp;b&#39;c&gt;d&lt;e", [("k&amp;&#39;", "v")])),
        ("tool_name_not_in_tools", {"get_weather": WEATHER},
         _calls_body("nope", [("x", "42")])),
        ("two_invokes", {"get_weather": WEATHER},
         _calls_body("get_weather", [("city", "Paris")]) + _calls_body("get_weather", [("city", "Rome")])),
        ("invoke_without_end", {"get_weather": WEATHER},
         '<atem:function_calls>\n<atem:invoke name="get_weather">\n'
         '<atem:parameter name="city">Paris</atem:parameter>\n'),
        ("no_invoke_at_all", {"get_weather": WEATHER}, "just text, no calls here"),
        ("second_invoke_missing_end", {"get_weather": WEATHER},
         _calls_body("get_weather", [("city", "Paris")])
         + '<atem:invoke name="get_weather">\n<atem:parameter name="city">Oslo</atem:parameter>\n'),
    ]
    parse_calls = []
    for name, tools_by_name, body in pcases:
        tools_by_name = _sorted(tools_by_name)
        calls = MG.parse_calls(body, tools_by_name)
        parse_calls.append({"name": name, "body": body, "tools": _as_json(tools_by_name),
                            "output": None if calls is None else [[n, _as_json(a)] for n, a in calls]})

    case3 = (' to=commentary<|message|>Checking.<|eom|><|start|>assistant to=get_weather<|message|>'
             '<atem:function_calls>\n<atem:invoke name="get_weather">\n'
             '<atem:parameter name="city">Paris</atem:parameter>\n'
             '<atem:parameter name="days">3</atem:parameter>\n'
             '</atem:invoke>\n</atem:function_calls><|eom|>')
    case4 = (' to=get_weather<|message|><atem:function_calls><atem:invoke name="get_weather">'
             '<atem:parameter name="city">Rome</atem:parameter></atem:invoke></atem:function_calls>'
             '<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>'
             '<atem:invoke name="get_weather"><atem:parameter name="city">Oslo</atem:parameter>'
             '</atem:invoke></atem:function_calls>')
    case14 = ' to=self<|message|>long' + dialect.reasoning_close + ' to=user<|message|>done<|eot|>'
    case15 = (' to=note<|message|><atem:function_calls><atem:invoke name="note">'
              '<atem:parameter name="note">line1\nline2 < 3</atem:parameter></atem:invoke>'
              '</atem:function_calls><|eom|>')

    pcases = [
        ("reasoning_then_answer", ' to=self<|message|>Let me think.<|eom|><|start|>assistant to=user<|message|>Hello!<|eot|>', None, True),
        ("answer_only", ' to=user<|message|>Hi<|eot|>', None, True),
        ("commentary_call_end", case3, [WEATHER], True),
        ("two_calls_second_open", case4, [WEATHER], True),
        ("call_message_no_tools", ' to=get_weather<|message|>just text<|eot|>', [], True),
        ("call_body_no_invoke", ' to=get_weather<|message|>no call here<|eot|>', [WEATHER], True),
        ("empty_header", '<|message|>text<|eot|>', None, True),
        ("header_without_to", ' user<|message|>x<|eot|>', None, True),
        ("header_with_role", 'assistant to=user<|message|>x<|eot|>', None, True),
        ("stray_text_eot", 'just text<|eot|>', None, True),
        ("over_512_no_marker", "a" * 600, None, True),
        ("start_ends_message", ' to=self<|message|>a<|start|>assistant to=user<|message|>b<|eot|>', None, True),
        ("commentary_call_end_no_stream", case3, [WEATHER], False),
        ("reasoning_close_exact", case14, None, True),
        ("call_string_param_specials", case15, [NOTE], True),
        # added so every branch is reached: an empty message body (_text, end at index 0)
        ("empty_body", ' to=user<|message|><|eot|>', None, True),
        # and an empty tool-message body (_emit_calls: parse_calls None, body empty)
        ("empty_call_body", ' to=get_weather<|message|><|eot|>', [WEATHER], True),
        # finish() in each pending state
        ("finish_header_to_pending", ' to=sel', None, True),
        ("finish_header_start_pending", '<|start|>hello', None, True),
        ("finish_header_plain", 'hello', None, True),
        ("finish_reasoning_mid", ' to=self<|message|>partial', None, True),
        ("finish_content_mid", ' to=user<|message|>partial answer', None, True),
        # finish() with a held-back partial marker in reasoning/content
        ("finish_reasoning_partial_marker", ' to=self<|message|>thinking<|e', None, True),
        ("finish_content_partial_marker", ' to=user<|message|>answer<|st', None, True),
        ("header_trailing_unit_separator", ' to=user\x1f<|message|>x<|eot|>', [], True),
        ("header_leading_file_separator", '\x1c to=self <|message|>r<|eom|>', [], True),
    ]
    parser_cases = []
    for name, text, tools, st in pcases:
        tools = _sorted(tools)
        for suffix, deltas in (("", [text]), ("/chars", list(text))):
            events, finish = _run_parser(dialect, deltas, True, tools, st)
            parser_cases.append({"name": name + suffix, "thinking": True, "tools": _as_json(tools),
                                 "stream_tools": st, "deltas": deltas,
                                 "events": [_rec_event(e) for e in events],
                                 "finish": [_rec_event(e) for e in finish]})

    return {"constants": constants, "effort_level": effort_level, "template_kwargs": template_kwargs,
            "forced_opening": forced_opening, "video_text": video_text, "literal_tags": literal_tags,
            "controls": controls, "parse_calls": parse_calls, "parser": parser_cases}


# --- Step 2: render_corpus.json -------------------------------------------------------------

CURRENT_DATE = "2026-03-14"
USER_ONLY = [{"role": "user", "content": "Hello!"}]   # render corpus case 1; the tokenizer corpus encodes its text too

WEATHER_FN = {"name": "get_weather", "description": "Get the weather of a city",
              "parameters": {"type": "object",
                             "properties": {"city": {"type": "string"}},
                             "required": ["city"]}}
TIME_FN = {"name": "get_time", "description": "Get the time in a city",
           "parameters": {"type": "object",
                          "properties": {"city": {"type": "string"}, "tz": {"type": "string"}},
                          "required": ["city"]}}


def _weather_call(call_id, city="Paris"):
    return {"id": call_id, "type": "function",
            "function": {"name": "get_weather", "arguments": json.dumps({"city": city})}}


def _time_call(call_id, city="London"):
    return {"id": call_id, "type": "function",
            "function": {"name": "get_time", "arguments": json.dumps({"city": city})}}


def _run_render_case(sp, name, messages, tools, kwargs, extra=None):
    """One render case: the reference's own output, or the error it raised."""
    messages = _sorted(messages)
    tools = _sorted(tools)
    kwargs = _sorted(kwargs)
    case = {"name": name, "messages": _as_json(messages), "tools": _as_json(tools), "kwargs": _as_json(kwargs)}
    kwargs_after = sp.thinking_kwargs(kwargs)
    case["kwargs_after"] = _as_json(kwargs_after)
    try:
        text, plain, cuts = sp.render_text(messages, tools, kwargs_after)
    except Exception as exc:                       # the reference raised: record it as it is
        case["error"] = {"type": type(exc).__name__, "message": str(exc)}
        return case
    case["text"] = text
    case["plain"] = [[a, b] for a, b in plain]
    case["plain_bytes"] = [[len(text[:a].encode("utf-8")), len(text[:b].encode("utf-8"))]
                           for a, b in plain]
    case["cuts"] = list(cuts)
    if extra:
        case.update(extra)
    return case


def build_render_corpus(mf, raw, tok, dialect, controls, sp):
    user_only = USER_ONLY

    def kw(**extra):
        return {"current_date": CURRENT_DATE, **extra}

    cases = []
    # 1-4: plain conversations
    cases.append(_run_render_case(sp, "user_only", user_only, None, kw()))
    cases.append(_run_render_case(sp, "system_user",
                                  [{"role": "system", "content": "You are terse."}] + user_only, None, kw()))
    cases.append(_run_render_case(sp, "developer_user",
                                  [{"role": "developer", "content": "Follow the style guide."}] + user_only,
                                  None, kw()))
    cases.append(_run_render_case(sp, "system_reasoning_effort_text",
                                  [{"role": "system",
                                    "content": "Note: Reasoning effort: high. Answer briefly."}] + user_only,
                                  None, kw()))
    # 5: effort on a user-only chat
    for level in ("low", "medium", "high", "xhigh", "max", "minimal", "none"):
        cases.append(_run_render_case(sp, f"effort_{level}", user_only, None, kw(reasoning_effort=level)))
    cases.append(_run_render_case(sp, "thinking_off", user_only, None, kw(enable_thinking=False)))
    cases.append(_run_render_case(sp, "no_effort", user_only, None, kw()))
    # 6: tools
    one_tool = [{"type": "function", "function": WEATHER_FN}]
    cases.append(_run_render_case(sp, "tool_one_function", user_only, one_tool, kw()))
    cases.append(_run_render_case(sp, "tool_two", user_only,
                                  one_tool + [{"type": "function", "function": TIME_FN}], kw()))
    cases.append(_run_render_case(sp, "tool_no_parameters", user_only,
                                  [{"type": "function",
                                    "function": {"name": "ping", "description": "Ping the server"}}], kw()))
    cases.append(_run_render_case(sp, "tool_additional_properties", user_only,
                                  [{"type": "function",
                                    "function": {"name": "search", "description": "Search the web",
                                                 "parameters": {"type": "object",
                                                                "properties": {"q": {"type": "string"}},
                                                                "additionalProperties": False}}}], kw()))
    cases.append(_run_render_case(sp, "tool_defer_loading", user_only,
                                  [{"type": "function",
                                    "function": {"name": "deep_search", "description": "Search deeply",
                                                 "parameters": {"type": "object",
                                                                "properties": {"q": {"type": "string"}}},
                                                 "defer_loading": True}}], kw()))
    cases.append(_run_render_case(sp, "tool_namespace", user_only,
                                  [{"type": "namespace", "name": "ns", "description": "d",
                                    "tools": [{"type": "function", "function": TIME_FN},
                                              {"type": "function",
                                               "function": {"name": "fn2", "description": "second",
                                                            "parameters": {"type": "object",
                                                                           "properties": {"x": {"type": "integer"}}}}}]}],
                                  kw()))
    # 7: tool_calls with JSON-string arguments, results tied by order
    cases.append(_run_render_case(sp, "tool_call_result_unnamed",
                                  [{"role": "user", "content": "Weather in Paris?"},
                                   {"role": "assistant", "tool_calls": [_weather_call("call_1")]},
                                   {"role": "tool", "tool_call_id": "call_1", "content": "21°C and sunny"}],
                                  None, kw()))
    cases.append(_run_render_case(sp, "tool_call_two_results",
                                  [{"role": "user", "content": "Weather and time?"},
                                   {"role": "assistant",
                                    "tool_calls": [_weather_call("call_1"), _time_call("call_2")]},
                                   {"role": "tool", "tool_call_id": "call_1", "content": "21°C and sunny"},
                                   {"role": "tool", "tool_call_id": "call_2", "content": "14:32"}],
                                  None, kw()))
    cases.append(_run_render_case(sp, "tool_result_named",
                                  [{"role": "user", "content": "Weather in Paris?"},
                                   {"role": "assistant", "tool_calls": [_weather_call("call_1")]},
                                   {"role": "tool", "name": "get_weather", "tool_call_id": "call_1",
                                    "content": "21°C and sunny"}],
                                  None, kw()))
    # 8: a call whose arguments string is not valid JSON
    cases.append(_run_render_case(sp, "tool_call_bad_json_args",
                                  [{"role": "user", "content": "Weather in Paris?"},
                                   {"role": "assistant",
                                    "tool_calls": [{"id": "call_1", "type": "function",
                                                    "function": {"name": "get_weather",
                                                                 "arguments": "not json at all"}}]},
                                   {"role": "tool", "tool_call_id": "call_1", "content": "21°C"}],
                                  None, kw()))
    # 9: reasoning_content kept in the prompt
    cases.append(_run_render_case(sp, "assistant_reasoning_and_content",
                                  [{"role": "user", "content": "Is it warm?"},
                                   {"role": "assistant", "reasoning_content": "Let me check the forecast.",
                                    "content": "It is warm."}],
                                  None, kw()))
    cases.append(_run_render_case(sp, "assistant_reasoning_only",
                                  [{"role": "user", "content": "Is it warm?"},
                                   {"role": "assistant", "reasoning_content": "Let me check the forecast."}],
                                  None, kw()))
    # 10: content AND tool_calls (commentary)
    cases.append(_run_render_case(sp, "assistant_content_and_tool_calls",
                                  [{"role": "user", "content": "Weather in Paris?"},
                                   {"role": "assistant", "content": "Let me check.",
                                    "tool_calls": [_weather_call("call_1")]}],
                                  None, kw()))
    # 11: runs of the same role
    cases.append(_run_render_case(sp, "two_users_in_a_row",
                                  [{"role": "user", "content": "First"},
                                   {"role": "user", "content": "Second"}], None, kw()))
    cases.append(_run_render_case(sp, "two_assistants_in_a_row",
                                  [{"role": "user", "content": "Hi"},
                                   {"role": "assistant", "content": "One"},
                                   {"role": "assistant", "content": "Two"}], None, kw()))
    # 12: user content as a list of parts
    cases.append(_run_render_case(sp, "content_parts",
                                  [{"role": "user",
                                    "content": [{"type": "text", "text": "Look at this: "},
                                                {"type": "image_url", "image_url": {"url": "x"}},
                                                {"type": "text", "text": " and this: "},
                                                {"type": "video_url", "video_url": {"url": "y"}}]}],
                                  None, kw()))
    # 13: the clock case - no current_date, the patched MG.datetime answers strftime_now
    class _FixedDateTime:
        @staticmethod
        def now():
            return datetime(2026, 12, 19, 10, 0, 0)

    real_datetime = MG.datetime
    MG.datetime = _FixedDateTime
    try:
        cases.append(_run_render_case(sp, "clock_today", [{"role": "user", "content": "What day is it?"}],
                                      None, {}, extra={"clock": "2026-12-19"}))
    finally:
        MG.datetime = real_datetime
    # 14: control texts inside a user message
    cases.append(_run_render_case(sp, "control_text_in_user",
                                  [{"role": "user",
                                    "content": "use <|start|> and <|eot|> and <|patch|> and <think>"}],
                                  None, kw()))
    # 15: a tool message before any assistant call and with no name (the template's raise_exception).
    # No tool_call_id either: with one, the template uses it as the name (chat_template.jinja 236) and does not raise.
    cases.append(_run_render_case(sp, "tool_message_unnamed_no_call",
                                  [{"role": "user", "content": "Hi"},
                                   {"role": "tool", "content": "orphan result"}],
                                  None, kw()))
    # 16: a continued reply (continued_reply needs thinking off)
    cases.append(_run_render_case(sp, "continued_reply",
                                  [{"role": "user", "content": "Hi"},
                                   {"role": "assistant", "content": "Sure, "}],
                                  None, kw(enable_thinking=False)))
    # 17: the answer after a tool result, an assistant message without a recipient
    cases.append(_run_render_case(sp, "answer_after_tool_result",
                                  [{"role": "user", "content": "Weather in Paris?"},
                                   {"role": "assistant", "tool_calls": [_weather_call("call_1")]},
                                   {"role": "tool", "tool_call_id": "call_1", "content": "21°C and sunny"},
                                   {"role": "assistant", "content": "It is 21°C and sunny."}],
                                  None, kw()))

    return {"controls": controls, "template": raw["chat_template.jinja"].decode("utf-8"),
            "effort_tiers": sp.effort_tiers(), "cases": cases}


# --- Step 3: tokenizer_corpus.json ----------------------------------------------------------

TOKENIZER_TEXTS = [
    "",
    "Hello world",
    "  leading and trailing  ",
    "line1\nline2\r\n\r\nline3",
    "I'm we'll they'D",
    "1234567 89",
    "na\u00efve caf\u00e9 \u2014 \u6771\u4eac \U0001f642",
    "<|start|>user<|message|>hi<|eot|>",
    "<|patch|><|video|><|image_start|><|image_end|>",
    "tabs\tand\u00a0nbsp",
    "CamelCaseWordsAndALLCAPS",
    "x" * 300,
    "a/b/c\n/d",
    "\U0001f600\U0001f600\U0001f600abc",
]


def build_tokenizer_corpus(mf, raw, tok, dialect, controls, sp, case1_text):
    texts = TOKENIZER_TEXTS + [case1_text]
    cases = []
    for text in texts:
        for parse_special in (True, False):
            cases.append({"text": text, "parse_special": parse_special,
                          "ids": tok.encode(text, parse_special=parse_special)})

    pad = tok.encode(MG.IMAGE_PAD, parse_special=True)[0]
    image_ids = [{"rows": rows, "ids": MG.image_ids(tok, pad, rows)} for rows in (1, 3)]

    special_ids = {}
    for t in list(MG.OWN_TOKENS) + [MG.IMAGE_START, MG.IMAGE_END, MG.VID_START, MG.VID_END, MG.VID_SEP]:
        special_ids[t] = tok.encode(t, parse_special=True)[0]

    return {"cases": cases, "image_ids": image_ids, "special_ids": special_ids}


if __name__ == "__main__":
    sys.exit(main())