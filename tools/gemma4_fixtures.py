#!/usr/bin/env python3
"""Golden fixtures: the Python reference's parse/render output for Gemma 4.

The Python reference tree comes from the environment and nowhere else: `$BASALT_REF` must name
the Basalt v0.10.0 @ a4cfc94f7 checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one. There is no Gemma 4 pack on this machine, so the chat
template is the copy checked in at
`crates/flowtilla-models/tests/data/gemma4/chat_template.jinja` (read from the repo, never from
any other location) and there is no tokenizer: `controls` are the dialect's own tokens
(`list(Gemma4.OWN_TOKENS)`), and `serve.util.text.ByteTokenizer` stands in only where the
prompt path wants a tokenizer object. The render corpus records text only.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/gemma4_fixtures.py [--check]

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
from pathlib import Path

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/gemma4_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the Basalt v0.10.0 @ a4cfc94f7 checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/gemma4_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
sys.path.insert(0, str(ROOT))

from serve.models import dialect_for
from serve.service_prompt import ServicePrompt
from serve.util.text import ByteTokenizer
from serve.frontend import mark_think_literals, unmark_think_literals
import serve.models.gemma4 as G4

REPO = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = REPO / "crates/flowtilla-models/tests/data/gemma4/chat_template.jinja"
OUT_PARSER = REPO / "crates/flowtilla-models/tests/data/gemma4/parser_corpus.json"
OUT_RENDER = REPO / "crates/flowtilla-engine/tests/data/gemma4/render_corpus.json"
REL_SCRIPT = "tools/gemma4_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/gemma4_fixtures.py"
TEMPLATE_SOURCE = "llama.cpp models/templates/google-gemma-4-31B-it.jinja (llama.cpp commit 3fc65063d, MIT)"


def build_reference():
    """The reference objects: the dialect, the checked-in template and the prompt helper.

    The `SP` class mirrors the Glimmer script's: a `ServicePrompt` carrying the dialect, its
    template and the dialect's literal tags over the dialect's own tokens (no pack, so no
    tokenizer-derived controls). `render_text` is not used for the render cases - it always
    renders with `add_generation_prompt=True` and applies `continued_reply`, neither of which
    the Rust `gemma4::render` arm does - so the cases go through `SP.template_args` (the
    server's `minimal_off` + `effort_level` + `template_kwargs`) and then the `_Renderer`,
    with `mark_think_literals` / `unmark_think_literals` around the render exactly as
    `ServicePrompt.render_text`'s non-segmented branch does, and `add_generation_prompt`
    passed through. Every corpus case avoids a trailing assistant text turn, so
    `continued_reply` would not fire on any of them.
    """
    dialect = dialect_for("gemma4")          # G4.Gemma4
    source = TEMPLATE_PATH.read_text(encoding="utf-8")
    controls = list(G4.OWN_TOKENS)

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
        description="Golden fixtures: the Python reference's parse/render output for Gemma 4.")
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


# --- Step 1: parser_corpus.json -------------------------------------------------------------

PARSER_CONSTANTS = ("BOS", "CHANNEL", "THOUGHT", "HEAD", "CLOSE", "CALL", "CALL_END", "QUOTE",
                    "END_TURN", "EOS", "RESPONSE", "IMAGE", "IMAGE_PAD", "IMAGE_END", "OWN_TOKENS", "MARK0")
# The same attributes the Glimmer script lists in DIALECT_ATTRS, read off Gemma4 (and the
# Dialect base it inherits from).
DIALECT_ATTRS = ("name", "stop_texts", "reasoning_close", "answer_lead", "call_newlines", "image_pad",
                 "image_start", "video_pad", "video_marker", "in_engine_vision", "vision_layers_key",
                 "caps", "reasoning_wrap_up", "reasoning_ban", "forced_call_ends_reply", "nothink_lead",
                 "video_max_tokens", "effort_turn", "marked_controls", "thinks_in_blocks",
                 "grammar_bans_thinking", "minimal_effort", "none_effort")

WEATHER = {"name": "get_weather", "description": "Get the weather of a city",
           "parameters": {"type": "object",
                          "properties": {"city": {"type": "string"}},
                          "required": ["city"]}}
TIME = {"name": "get_time", "description": "Get the time in a city",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}, "tz": {"type": "string"}},
                       "required": ["city"]}}
TOOLS = [WEATHER, TIME]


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


def _no_lone_surrogates(obj):
    """Lone surrogates recorded as U+FFFD.

    Python's `json` decoder returns a lone surrogate as a code point, but
    JSON/UTF-8 cannot hold one: `json.dumps(..., ensure_ascii=False)` leaves
    it as a raw surrogate code point (not an escape), which cannot be written
    as UTF-8, and `serde_json` refuses a lone `\\uXXXX` escape. The Rust
    port maps a lone surrogate to U+FFFD (`gemma4_dialect::json_str`), so the
    corpus records U+FFFD, the form the Rust side produces and can compare.
    """
    if isinstance(obj, str):
        return "".join("\ufffd" if 0xD800 <= ord(c) <= 0xDFFF else c for c in obj)
    if isinstance(obj, dict):
        return {_no_lone_surrogates(k): _no_lone_surrogates(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_no_lone_surrogates(x) for x in obj]
    return obj


def _rec_event(e):
    """An Event as recorded. ToolCall.id is left out: a fresh uuid4 per call, so recording it
    would make --check fail on every run."""
    return _no_lone_surrogates({"kind": e.kind, "text": e.text,
                                "call": None if e.call is None else {"name": e.call.name,
                                                                     "arguments": _as_json(e.call.arguments)}})


def _run_parser(dialect, deltas, thinking, tools, stream_tools):
    tools = _sorted(tools)
    p = dialect.parser(thinking, tools, stream_tools)
    events = []
    for delta in deltas:
        events += p.feed(delta)
    return events, p.finish()


def _q(text):
    return f'<|"|>{text}<|"|>'


def _call(name, body):
    return f"<|tool_call>call:{name}{{{body}}}<tool_call|>"


def build_parser_corpus(dialect, controls):
    constants = {n: _as_json(getattr(G4, n)) for n in PARSER_CONSTANTS}
    dialect_attrs = {n: _as_json(getattr(dialect, n)) for n in DIALECT_ATTRS}

    effort_level = []
    for x in ["low", "medium", "high", "xhigh", "max", "none", "minimal", "foo", 5]:
        try:
            effort_level.append({"input": x, "output": dialect.effort_level(x)})
        except Exception as exc:
            effort_level.append({"input": x, "error": {"type": type(exc).__name__, "message": str(exc)}})

    kw_inputs = [{}, {"enable_thinking": True}, {"enable_thinking": False},
                 {"reasoning_effort": "high"}, {"preserve_reasoning": True},
                 {"preserve_reasoning": False, "enable_thinking": False},
                 {"bos_token": "<existing>"}]
    template_kwargs = [{"input": kw, "output": _as_json(dialect.template_kwargs(kw))} for kw in kw_inputs]

    forced_opening = [{"input": n, "output": dialect.forced_opening(n)}
                      for n in (None, "get_weather", "ns.fn", 'a"b')]

    tags = dialect.literal_tags(controls)
    literal_tags = [[text, ord(mark)] for text, mark in tags.items()]

    mixed = _call("get_weather",
                  f"city:{_q('Paris')},days:3,flag:true,extra:null,"
                  f"tags:[1,{_q('x')},true],meta:{{note:{_q('hi')},count:2}}")
    weather_one = _call("get_weather", f"city:{_q('Paris')},days:3")
    weather_two = _call("get_weather", f"city:{_q('Rome')},days:1")
    # JSON-quoted call values: the escapes are built as `"\\" + "u00e9"` (and
    # so on), so the Python source itself never decodes them - the delta the
    # parser sees holds a real backslash followed by `u...`.
    _bs = "\\"
    _json_escaped_quote = _call("get_weather", f'city:"a{_bs}"b"')
    _json_unicode_escape = _call("get_weather", f'city:"{_bs}u00e9"')
    _json_surrogate_pair = _call("get_weather", f'city:"{_bs}ud83d{_bs}ude00"')
    # The same surrogate pair, split in the middle of the second escape.
    _json_surrogate_pair_split = [
        G4.CALL + f'call:get_weather{{city:"{_bs}ud83d{_bs}ude',
        '00"}' + G4.CALL_END,
    ]
    # A lone high surrogate followed by a surrogate pair (U+10000): Python's
    # decoder returns the lone surrogate and then the pair.
    _json_lone_then_pair = _call("get_weather", f'city:"{_bs}ud800{_bs}ud800{_bs}udc00"')
    _json_invalid_escape = _call("get_weather", f'city:"a{_bs}qb"')
    # (name, deltas, thinking, tools, stream_tools)
    pcases = [
        # plain answer, thinking off; and the same answer fed one character at a time
        ("plain_answer", ["Hello, world!"], False, None, True),
        ("plain_answer_chars", list("Hello, world!"), False, None, True),
        # thinking then answer, whole and split inside the HEAD opening
        ("thinking_then_answer", [f"<|channel>thought\nLet me think.<channel|>Hello!"], True, None, True),
        ("thinking_head_split", ["<|channe", "l>thought\nLet me think.<channel|>Hello!"], True, None, True),
        ("thinking_off", ["Hello!"], False, None, True),
        ("thinking_off_channel_thought", ["answer<|channel>thought\nmore thinking<channel|>done"], False, None, True),
        ("channel_other_name_is_text", ["a<|channel>other"], False, None, True),
        # reasoning cut off: no CLOSE, then finish() flushes what is held
        ("reasoning_cut_off", ["<|channel>thought\nPartial thought"], True, None, True),
        ("partial_close_at_end", ["<|channel>thought\nthinking <chan"], True, None, True),
        ("partial_marker_at_end", ["answer <|channe"], False, None, True),
        # one call with a string, a number, true, null, a nested list and a nested object
        ("call_mixed_types", [mixed], False, TOOLS, True),
        ("call_mixed_types_chars", list(mixed), False, TOOLS, True),
        ("call_float_and_negative", [_call("get_weather", "temp:-1.5e3,ratio:2.5")], False, TOOLS, True),
        ("call_false_value", [_call("get_weather", "ok:false")], False, TOOLS, True),
        ("call_no_args", ["<|tool_call>call:get_weather<tool_call|>"], False, TOOLS, True),
        ("call_empty_args", [_call("get_weather", "")], False, TOOLS, True),
        ("call_string_with_space", [_call("get_weather", f"city:{_q('New York')}")], False, TOOLS, True),
        # two calls
        ("two_calls", [weather_one + weather_two], False, TOOLS, True),
        ("two_calls_separate_deltas", [weather_one, weather_two], False, TOOLS, True),
        # a quoted key (QUOTE-wrapped)
        ("call_quoted_key", [_call("get_weather", f"{_q('my key')}:1")], False, TOOLS, True),
        # one call split at every awkward point: inside <|tool_call>, between key and
        # colon, and inside <|"|>
        ("call_split_awkward",
         ["<|tool_", "call>call:get_weather{city", ":<|\"", "|>Paris<|\"|>", ",days:3}<tool_call|>"],
         False, TOOLS, True),
        # a call cut off in a string: finish() closes it into valid JSON
        ("call_cut_off_in_string", [f"<|tool_call>call:get_weather{{city:{_q('Par')[:-len('<|\"|>')]}"],
         False, TOOLS, True),
        ("call_cut_off_in_key", ["<|tool_call>call:get_weather{city"], False, TOOLS, True),
        ("call_cut_off_after_value", [f"<|tool_call>call:get_weather{{city:{_q('Paris')}"],
         False, TOOLS, True),
        # a malformed call: skipped to <tool_call|>
        ("malformed_call", ["<|tool_call>call:get_weather{oops}<tool_call|>after"], False, TOOLS, True),
        ("malformed_value", ["<|tool_call>call:get_weather{city:truely}<tool_call|>after"], False, TOOLS, True),
        ("not_a_call_is_text", ["<|tool_call>not a call"], False, TOOLS, True),
        # stream_tools false: no tool_start / tool_args, only the finished call
        ("call_stream_tools_false", [weather_one], False, TOOLS, False),
        # an unknown tool name: the parser does not check names against tools
        ("call_unknown_tool", [_call("nope", "x:1")], False, TOOLS, True),
        # content after calls, and <|tool_response> after calls
        ("content_after_call", [weather_one + "done"], False, TOOLS, True),
        ("tool_response_after_call", [weather_one + "<|tool_response>"], False, TOOLS, True),
        ("content_before_call", ["Hello " + weather_one], False, TOOLS, True),
        # probes of Python-only _value / _thought_opening branches
        ("call_json_quoted_string_value", ['<|tool_call>call:get_weather{city:"Paris"}<tool_call|>',
                                           ], False, TOOLS, True),
        ("call_nested_json_quoted_key", ['<|tool_call>call:get_weather{meta:{"k":1}}<tool_call|>',
                                         ], False, TOOLS, True),
        ("call_malformed_spaced_key", [_call("get_weather", "{ note : 1 }")], False, TOOLS, True),
        ("call_space_after_value", [_call("get_weather", f"city:{_q('Paris')} ,days:2")], False, TOOLS, True),
        ("call_nested_space_key", [_call("get_weather", "meta:{ note : 1 }")], False, TOOLS, True),
        # JSON-string escape branches in _json_str: an escaped quote, a
        # `\u00e9` escape, a surrogate pair, the pair split in the middle of
        # the second escape, a lone surrogate then a pair, an invalid
        # escape, and a JSON value fed one character per delta.
        ("call_json_escaped_quote", [_json_escaped_quote], False, TOOLS, True),
        ("call_json_unicode_escape", [_json_unicode_escape], False, TOOLS, True),
        ("call_json_surrogate_pair", [_json_surrogate_pair], False, TOOLS, True),
        ("call_json_surrogate_pair_split", _json_surrogate_pair_split, False, TOOLS, True),
        ("call_json_lone_surrogate_then_pair", [_json_lone_then_pair], False, TOOLS, True),
        ("call_json_invalid_escape", [_json_invalid_escape], False, TOOLS, True),
        ("call_json_value_per_char", list(_json_unicode_escape), False, TOOLS, True),
        ("thought_without_newline_then_close", ["<|channel>thought<channel|>done"], True, None, True),
        ("thought_without_newline_then_call",
         ["<|channel>thought<|tool_call>call:get_weather{city:" + _q("Paris") + "}<tool_call|>"], True, TOOLS, True),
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
            "literal_tags": literal_tags, "controls": controls, "parser": parser_cases}


# --- Step 2: render_corpus.json -------------------------------------------------------------

WEATHER_FN = {"name": "get_weather", "description": "Get the weather of a city",
              "parameters": {"type": "object",
                             "properties": {"city": {"type": "string"}},
                             "required": ["city"]}}
TIME_FN = {"name": "get_time", "description": "Get the time in a city",
           "parameters": {"type": "object",
                          "properties": {"city": {"type": "string"}, "tz": {"type": "string"}},
                          "required": ["city"]}}
PING_FN = {"name": "ping", "description": "Ping the server"}


def _weather_call(call_id, city="Paris"):
    return {"id": call_id, "type": "function",
            "function": {"name": "get_weather", "arguments": {"city": city}}}


def _time_call(call_id, city="London"):
    return {"id": call_id, "type": "function",
            "function": {"name": "get_time", "arguments": {"city": city, "tz": "Europe/London"}}}


def _run_render_case(sp, name, messages, tools, kwargs, add_generation_prompt=True):
    """One render case: the reference's own output, or the error it raised.

    The render goes through `sp.template_args` (the server's path) and then the
    `_Renderer`, with `mark_think_literals` / `unmark_think_literals` around it as
    `ServicePrompt.render_text` does for a non-segmented template, and the case's
    `add_generation_prompt` passed through. Only the final text (or the error) is
    recorded.
    """
    messages = _sorted(messages)
    tools = _sorted(tools)
    kwargs = _sorted(kwargs)
    case = {"name": name, "messages": _as_json(messages), "tools": _as_json(tools),
            "kwargs": _as_json(kwargs), "add_generation_prompt": add_generation_prompt}
    try:
        kwargs_after = sp.template_args(kwargs)
    except Exception as exc:
        case["error"] = {"type": type(exc).__name__, "message": str(exc)}
        return case
    case["kwargs_after"] = _as_json(kwargs_after)
    marked, marked_tools, changed = mark_think_literals(messages, tools, sp.literals)
    try:
        prompt = sp.template.render(marked, tools=marked_tools,
                                    add_generation_prompt=add_generation_prompt, **kwargs_after)
    except Exception as exc:
        case["error"] = {"type": type(exc).__name__, "message": str(exc)}
        return case
    if changed:
        prompt, _plain = unmark_think_literals(prompt, sp.literals)
    case["text"] = prompt
    return case


def build_render_corpus(sp, dialect, source, controls):
    user_only = [{"role": "user", "content": "Hello!"}]
    cases = []
    cases.append(_run_render_case(sp, "user_only", user_only, None, {}))
    cases.append(_run_render_case(sp, "system_user",
                                  [{"role": "system", "content": "You are terse."}] + user_only, None, {}))
    cases.append(_run_render_case(sp, "developer_user",
                                  [{"role": "developer", "content": "Follow the style guide."}] + user_only,
                                  None, {}))
    cases.append(_run_render_case(sp, "thinking_off", user_only, None, {"enable_thinking": False}))
    cases.append(_run_render_case(sp, "system_tools_thinking_off",
                                  [{"role": "system", "content": "You are terse."}] + user_only,
                                  [WEATHER_FN], {"enable_thinking": False}))
    # multi-turn with assistant reasoning, preserve on and off: the reasoning of the
    # assistant turn after the last user renders (it carries tool_calls); the template
    # has no preserve_thinking switch, so both render the same text.
    reasoning_chat = [
        {"role": "user", "content": "Is it warm?"},
        {"role": "assistant", "reasoning_content": "Check the forecast.", "content": "It is warm."},
        {"role": "user", "content": "And in Paris?"},
        {"role": "assistant", "reasoning_content": "Need the weather tool.",
         "tool_calls": [_weather_call("call_1")]},
        {"role": "tool", "tool_call_id": "call_1", "content": "21°C and sunny"},
    ]
    cases.append(_run_render_case(sp, "multi_turn_reasoning_preserve_on",
                                  reasoning_chat, None, {"preserve_reasoning": True}))
    cases.append(_run_render_case(sp, "multi_turn_reasoning_preserve_off",
                                  reasoning_chat, None, {"preserve_reasoning": False}))
    cases.append(_run_render_case(sp, "tools_listed", user_only, [WEATHER_FN, TIME_FN], {}))
    cases.append(_run_render_case(sp, "tools_no_parameters", user_only, [PING_FN], {}))
    # an assistant tool call and its result
    cases.append(_run_render_case(sp, "assistant_tool_call_and_result",
                                  [{"role": "user", "content": "Weather in Paris?"},
                                   {"role": "assistant", "tool_calls": [_weather_call("call_1")]},
                                   {"role": "tool", "tool_call_id": "call_1",
                                    "content": "21°C and sunny"}],
                                  None, {}))
    # two calls and two results out of order
    cases.append(_run_render_case(sp, "two_calls_two_results_out_of_order",
                                  [{"role": "user", "content": "Weather and time?"},
                                   {"role": "assistant",
                                    "tool_calls": [_weather_call("call_1"), _time_call("call_2")]},
                                   {"role": "tool", "tool_call_id": "call_2", "content": "14:32"},
                                   {"role": "tool", "tool_call_id": "call_1",
                                    "content": "21°C and sunny"}],
                                  None, {}))
    # a result whose call has no id (neither side names one: the _Renderer makes call_0)
    cases.append(_run_render_case(sp, "result_call_no_id",
                                  [{"role": "user", "content": "Weather in Paris?"},
                                   {"role": "assistant",
                                    "tool_calls": [{"type": "function",
                                                    "function": {"name": "get_weather",
                                                                 "arguments": {"city": "Paris"}}}]},
                                   {"role": "tool", "content": "21°C and sunny"}],
                                  None, {}))
    cases.append(_run_render_case(sp, "result_id_call_no_id",
                                  [{"role": "user", "content": "Weather in Paris?"},
                                   {"role": "assistant",
                                    "tool_calls": [{"type": "function",
                                                    "function": {"name": "get_weather",
                                                                 "arguments": {"city": "Paris"}}}]},
                                   {"role": "tool", "tool_call_id": "call_99",
                                    "content": "21°C and sunny"}],
                                  None, {}))
    # an image part
    cases.append(_run_render_case(sp, "image_part",
                                  [{"role": "user",
                                    "content": [{"type": "text", "text": "Look at this: "},
                                                {"type": "image", "source": "x"},
                                                {"type": "text", "text": " and tell me."}]}],
                                  None, {}))
    # a user message containing own-token literals: literal tags marking
    cases.append(_run_render_case(sp, "literal_tags_user",
                                  [{"role": "user",
                                    "content": "use <turn|> and <|channel> and <|think|> here"}],
                                  None, {}))
    cases.append(_run_render_case(sp, "empty_system",
                                  [{"role": "system", "content": ""}] + user_only, None, {}))
    cases.append(_run_render_case(sp, "unicode_text",
                                  [{"role": "user", "content": "naïve café — 東京 🙂"}], None, {}))
    # the answer after a tool result
    cases.append(_run_render_case(sp, "answer_after_tool_result",
                                  [{"role": "user", "content": "Weather in Paris?"},
                                   {"role": "assistant", "tool_calls": [_weather_call("call_1")]},
                                   {"role": "tool", "tool_call_id": "call_1",
                                    "content": "21°C and sunny"},
                                   {"role": "assistant", "content": "It is 21°C and sunny."}],
                                  None, {}))
    # arguments as a JSON string, as a client sends them
    cases.append(_run_render_case(sp, "tool_call_arguments_string",
                                  [{"role": "user", "content": "Weather in Paris?"},
                                   {"role": "assistant",
                                    "tool_calls": [{"id": "call_1", "type": "function",
                                                    "function": {"name": "get_weather",
                                                                 "arguments": '{"city": "Paris"}'}}]},
                                   {"role": "tool", "tool_call_id": "call_1",
                                    "content": "21°C and sunny"}],
                                  None, {}))
    # a call with no arguments, and its result
    cases.append(_run_render_case(sp, "tool_call_no_arguments",
                                  [{"role": "user", "content": "Ping?"},
                                   {"role": "assistant",
                                    "tool_calls": [{"id": "call_1", "type": "function",
                                                    "function": {"name": "ping", "arguments": {}}}]},
                                   {"role": "tool", "tool_call_id": "call_1", "content": "pong"}],
                                  None, {}))
    # reasoning_effort is dropped by the dialect; the thinking switch stays on
    cases.append(_run_render_case(sp, "user_only_reasoning_effort", user_only, None,
                                  {"reasoning_effort": "high"}))

    return {"controls": controls, "template": source, "cases": cases}


if __name__ == "__main__":
    sys.exit(main())
