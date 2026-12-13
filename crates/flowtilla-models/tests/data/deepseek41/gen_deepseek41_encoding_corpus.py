#!/usr/bin/env python3
"""Generate the DeepSeek-V4.1 ENCODER golden corpus (MF2 round G1).

Calls the basalt-live Python reference - serve.models.deepseek41_encoding and
serve.models.deepseek41.DeepseekTemplate - to produce every expected value. It never
re-implements their logic and never hand-writes a result: each recorded "result" is the
return value of calling the real function, and each recorded "error" is the exception's
type name and exact message. Only the reference's PUBLIC entry points are called; private
helpers (_split_tool_name, _process_image_blocks, _read_until_stop, ...) are exercised
indirectly through the public functions that call them, never directly.

The reference tree is given only on the command line (--basalt DIR) or via $BASALT_REF;
there is no default path. Run it with the reference's own venv:

    DIR/.venv/bin/python -I gen_deepseek41_encoding_corpus.py --basalt DIR [--check]

(--basalt may be omitted when BASALT_REF is set; the script exits with a message when
neither is provided.)

Output: encoding_corpus.jsonl - a header line (counts per group + the basalt commit) then
one line per case, {"id", "fn", "args", "result"} or {"id", "fn", "args", "error"}.
Deterministic: no clocks, no random ids, sorted dict keys (sort_keys=True,
ensure_ascii=False), one trailing newline. --check regenerates in memory and compares byte
for byte with the file on disk, naming the first differing id (exit 1 on any difference).
"""

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_NAME = "encoding_corpus.jsonl"
REL_SCRIPT = "crates/flowtilla-models/tests/data/deepseek41/gen_deepseek41_encoding_corpus.py"
REFERENCE = "BASALT_REF"

SOURCES = [
    "serve/models/deepseek41_encoding.py:78-956",
    "serve/models/deepseek41.py:34-60",
]

GROUPS = ("encode", "images", "helpers", "template", "grid")


# ---------------------------------------------------------------- recording

class Corpus:
    """Collects cases, dedupes identical (fn, args), keeps deterministic ids."""

    def __init__(self):
        self.rows = []          # list of (group, entry)
        self._seen = set()
        self._seq = 0

    def add(self, group, name, fn, args, call):
        key = (fn, json.dumps(args, sort_keys=True, ensure_ascii=False))
        if key in self._seen:
            return None
        self._seen.add(key)
        self._seq += 1
        cid = "%s-%03d-%s" % (group, self._seq, name)
        try:
            result = call()
            entry = {"id": cid, "fn": fn, "args": args, "result": result}
        except Exception as exc:                       # noqa: BLE001 - recorded, not swallowed
            entry = {"id": cid, "fn": fn, "args": args,
                     "error": {"type": type(exc).__name__, "message": str(exc)}}
        self.rows.append((group, entry))
        return entry

    def counts(self):
        out = {g: 0 for g in GROUPS}
        errors = 0
        for group, entry in self.rows:
            out[group] += 1
            if "error" in entry:
                errors += 1
        return out, errors


# ---------------------------------------------------------------- shared fixtures

def tool_fn(name, description, parameters):
    """An OpenAI function definition (the inner dict the template wrapper wraps)."""
    return {"name": name, "description": description, "parameters": parameters}


WEATHER_FN = tool_fn("get_weather", "Get the weather for a city",
                     {"type": "object",
                      "properties": {"city": {"type": "string"}},
                      "required": ["city"]})
POP_FN = tool_fn("get_population", "Get the population of a city",
                 {"type": "object",
                  "properties": {"city": {"type": "string"}, "year": {"type": "integer"}},
                  "required": ["city"]})


def wrap(fns):
    """The OpenAI tool list the DeepseekTemplate wrapper builds (deepseek41.py:48)."""
    return [{"type": "function", "function": f} for f in fns]


def openai_call(cid, name, arguments):
    return {"id": cid, "type": "function",
            "function": {"name": name, "arguments": arguments}}


def msg(role, content, **extra):
    return dict({"role": role, "content": content}, **extra)


def text_part(text):
    return {"type": "text", "text": text}


# DSML tag text, built from the encoder's own constants so the source stays ASCII-safe.
# These are filled in by build() once the reference module is imported; empty strings keep
# the static types string-typed (the builders below only run after build() has set them).
DSML = ""  # set in build() once the module is imported


def dsml_param(name, is_str, value):
    tag = DSML + PARAM_NAME
    return '<%s name="%s" string="%s">%s</%s>' % (tag, name, is_str, value, tag)


def dsml_invoke(name, params_xml):
    tag = DSML + INVOKE_NAME
    return '<%s name="%s">\n%s\n</%s>' % (tag, name, params_xml, tag)


def dsml_calls(invoke_list):
    tag = DSML + CALLS_NAME
    return "<%s>\n%s\n</%s>" % (tag, "\n".join(invoke_list), tag)


PARAM_NAME = INVOKE_NAME = CALLS_NAME = ""  # set in build()


def one_call_text():
    return dsml_calls([dsml_invoke("get_weather",
                                   dsml_param("city", "true", "Paris"))])


def two_call_text():
    return dsml_calls([
        dsml_invoke("get_weather", dsml_param("city", "true", "Paris")),
        dsml_invoke("get_population",
                    dsml_param("city", "true", "Lyon") + "\n" +
                    dsml_param("year", "false", "2024")),
    ])


# ---------------------------------------------------------------- group 1: encode_messages

def build_encode(enc, corpus):
    user = msg("user", "1+1? digits only")
    plain = [user]

    # 1a. the effort x mode x drop_thinking grid on a plain user message
    efforts = [None, "low", "high", "max", 1, 50, 100]
    for mode in ("thinking", "chat"):
        for effort in efforts:
            for drop in (True, False):
                corpus.add(
                    "encode", "grid_%s_%s_drop%d" % (mode, effort, drop),
                    "encode_messages",
                    {"messages": plain, "thinking_mode": mode,
                     "drop_thinking": drop, "reasoning_effort": effort},
                    lambda m=plain, md=mode, dr=drop, ef=effort:
                    enc.encode_messages(m, thinking_mode=md, drop_thinking=dr,
                                        reasoning_effort=ef))

    # 1b. invalid reasoning efforts (recorded errors)
    for effort in (0, 101, "bogus"):
        corpus.add(
            "encode", "effort_bad_%s" % effort, "encode_messages",
            {"messages": plain, "thinking_mode": "thinking", "reasoning_effort": effort},
            lambda m=plain, ef=effort: enc.encode_messages(m, thinking_mode="thinking",
                                                           reasoning_effort=ef))

    # 1c. with / without a system message
    sysmsg = msg("system", "You are terse.")
    corpus.add("encode", "with_system_thinking", "encode_messages",
               {"messages": [sysmsg, user], "thinking_mode": "thinking"},
               lambda: enc.encode_messages([dict(sysmsg), dict(user)], thinking_mode="thinking"))
    corpus.add("encode", "with_system_chat", "encode_messages",
               {"messages": [sysmsg, user], "thinking_mode": "chat"},
               lambda: enc.encode_messages([dict(sysmsg), dict(user)], thinking_mode="chat"))
    corpus.add("encode", "without_system_thinking", "encode_messages",
               {"messages": plain, "thinking_mode": "thinking"},
               lambda: enc.encode_messages([dict(user)], thinking_mode="thinking"))

    # 1d. tools none / one / several (wrapped, in the system message)
    corpus.add("encode", "tools_none", "encode_messages",
               {"messages": [dict(sysmsg), dict(user)], "thinking_mode": "thinking"},
               lambda: enc.encode_messages([dict(sysmsg), dict(user)], thinking_mode="thinking"))
    sys_one = msg("system", "You are terse.", tools=wrap([WEATHER_FN]))
    corpus.add("encode", "tools_one", "encode_messages",
               {"messages": [sys_one, user], "thinking_mode": "thinking"},
               lambda: enc.encode_messages([dict(sys_one), dict(user)], thinking_mode="thinking"))
    sys_several = msg("system", "You are terse.", tools=wrap([WEATHER_FN, POP_FN]))
    corpus.add("encode", "tools_several", "encode_messages",
               {"messages": [sys_several, user], "thinking_mode": "thinking"},
               lambda: enc.encode_messages([dict(sys_several), dict(user)],
                                           thinking_mode="thinking"))
    # tools without a system message: the template would insert one; encode_messages does not
    corpus.add("encode", "tools_no_system", "encode_messages",
               {"messages": [msg("user", "weather?", tools=wrap([WEATHER_FN]))],
                "thinking_mode": "thinking"},
               lambda: enc.encode_messages(
                   [msg("user", "weather?", tools=wrap([WEATHER_FN]))], thinking_mode="thinking"))

    # 1e. multi-turn, several tool results deliberately out of call order
    multi = [
        msg("user", "weather in Paris and Lyon?"),
        msg("assistant", "", tool_calls=[openai_call("c1", "get_weather", '{"city": "Paris"}'),
                                         openai_call("c2", "get_population",
                                                     '{"city": "Lyon", "year": 2024}')]),
        msg("tool", "21C, sun", tool_call_id="c2"),          # out of order on purpose
        msg("tool", "17C, clear", tool_call_id="c1"),
        msg("tool", "2.1M", tool_call_id="c2"),
        msg("user", "thanks"),
    ]
    corpus.add("encode", "multiturn_tool_results_out_of_order", "encode_messages",
               {"messages": multi, "thinking_mode": "thinking"},
               lambda: enc.encode_messages(_copy(multi), thinking_mode="thinking"))
    corpus.add("encode", "multiturn_tool_results_out_of_order_chat", "encode_messages",
               {"messages": multi, "thinking_mode": "chat"},
               lambda: enc.encode_messages(_copy(multi), thinking_mode="chat"))

    # 1f. assistant reasoning_content in an earlier turn
    reasoning_turn = [
        msg("user", "q1"),
        msg("assistant", "A1", reasoning_content="hmm let me think"),
        msg("user", "q2"),
    ]
    for drop in (True, False):
        corpus.add("encode", "reasoning_content_drop%d" % drop, "encode_messages",
                   {"messages": reasoning_turn, "thinking_mode": "thinking",
                    "drop_thinking": drop},
                   lambda m=reasoning_turn, dr=drop: enc.encode_messages(
                       _copy(m), thinking_mode="thinking", drop_thinking=dr))

    # 1g. an assistant message last (prefix of a generation)
    assistant_last = [msg("user", "q"), msg("assistant", "A", reasoning_content="r")]
    corpus.add("encode", "assistant_last_thinking", "encode_messages",
               {"messages": assistant_last, "thinking_mode": "thinking"},
               lambda: enc.encode_messages(_copy(assistant_last), thinking_mode="thinking"))
    corpus.add("encode", "assistant_last_chat", "encode_messages",
               {"messages": assistant_last, "thinking_mode": "chat"},
               lambda: enc.encode_messages(_copy(assistant_last), thinking_mode="chat"))

    # 1h. content as a list of text parts
    parts = [msg("user", [text_part("Be brief."), text_part(" Then answer.")])]
    corpus.add("encode", "content_text_parts", "encode_messages",
               {"messages": parts, "thinking_mode": "thinking"},
               lambda: enc.encode_messages(_copy(parts), thinking_mode="thinking"))

    # 1i. a mid-conversation system message
    mid_system = [msg("system", "S0"), msg("user", "u1"),
                  msg("system", "S1"), msg("user", "u2")]
    corpus.add("encode", "mid_system", "encode_messages",
               {"messages": mid_system, "thinking_mode": "thinking"},
               lambda: enc.encode_messages(_copy(mid_system), thinking_mode="thinking"))

    # 1j. context + add_default_bos_token variations
    corpus.add("encode", "with_context", "encode_messages",
               {"messages": [msg("user", "u")], "context": [msg("system", "ctx")],
                "thinking_mode": "thinking"},
               lambda: enc.encode_messages([msg("user", "u")], context=[msg("system", "ctx")],
                                           thinking_mode="thinking"))
    corpus.add("encode", "no_default_bos", "encode_messages",
               {"messages": plain, "thinking_mode": "chat", "add_default_bos_token": False},
               lambda: enc.encode_messages(_copy(plain), thinking_mode="chat",
                                           add_default_bos_token=False))

    # 1k. error paths
    corpus.add("encode", "err_unknown_role", "encode_messages",
               {"messages": [msg("wizard", "hi")], "thinking_mode": "chat"},
               lambda: enc.encode_messages([msg("wizard", "hi")], thinking_mode="chat"))
    corpus.add("encode", "err_empty_messages", "encode_messages",
               {"messages": [], "thinking_mode": "chat"},
               lambda: enc.encode_messages([], thinking_mode="chat"))
    corpus.add("encode", "err_toolcall_missing_arguments", "encode_messages",
               {"messages": [msg("user", "q"),
                             msg("assistant", "", tool_calls=[
                                 {"id": "c1", "type": "function",
                                  "function": {"name": "get_weather"}}])],
                "thinking_mode": "chat"},
               lambda: enc.encode_messages(
                   [msg("user", "q"),
                    msg("assistant", "", tool_calls=[
                        {"id": "c1", "type": "function",
                         "function": {"name": "get_weather"}}])], thinking_mode="chat"))
    corpus.add("encode", "err_toolcall_missing_name", "encode_messages",
               {"messages": [msg("user", "q"),
                             msg("assistant", "", tool_calls=[
                                 {"id": "c1", "type": "function",
                                  "function": {"arguments": "{}"}}])],
                "thinking_mode": "chat"},
               lambda: enc.encode_messages(
                   [msg("user", "q"),
                    msg("assistant", "", tool_calls=[
                        {"id": "c1", "type": "function",
                         "function": {"arguments": "{}"}}])], thinking_mode="chat"))
    corpus.add("encode", "err_bad_thinking_mode", "encode_messages",
               {"messages": plain, "thinking_mode": "yolo"},
               lambda: enc.encode_messages(_copy(plain), thinking_mode="yolo"))


def _copy(obj):
    return json.loads(json.dumps(obj))


# ---------------------------------------------------------------- group 2: images

def build_images(enc, corpus):
    one = [msg("user", [text_part("what is this?"),
                        {"type": "image_url", "image_url": {"url": "/a.png"}}])]
    corpus.add("images", "one_image", "process_image_messages", {"messages": one},
               lambda: enc.process_image_messages(_copy(one)))

    several = [msg("user", [{"type": "image_url", "image_url": {"url": "/a.png"}},
                            text_part("and"),
                            {"type": "image_url", "image_url": {"url": "/b.png"}},
                            {"type": "image_url", "image_url": {"url": "/c.png"}}])]
    corpus.add("images", "several_images", "process_image_messages", {"messages": several},
               lambda: enc.process_image_messages(_copy(several)))

    # an image inside a tool result's content list
    tool_img = [msg("user", [{"type": "tool_result", "tool_use_id": "c1", "content": [
        text_part("17C,"), {"type": "image_url", "image_url": {"url": "/sky.png"}}]}])]
    corpus.add("images", "image_in_tool_result", "process_image_messages", {"messages": tool_img},
               lambda: enc.process_image_messages(_copy(tool_img)))

    # a message whose content is a plain string carrying the image placeholder: refused
    corpus.add("images", "err_sp_token_in_content", "process_image_messages",
               {"messages": [msg("user", "look <｜deepseek_image｜> here")]},
               lambda: enc.process_image_messages(
                   [msg("user", "look <｜deepseek_image｜> here")]))
    # the placeholder inside reasoning_content: refused
    corpus.add("images", "err_sp_token_in_reasoning", "process_image_messages",
               {"messages": [msg("assistant", "A", reasoning_content="<｜deepseek_image｜>")]},
               lambda: enc.process_image_messages(
                   [msg("assistant", "A", reasoning_content="<｜deepseek_image｜>")]))
    # an image block with no usable source: refused
    corpus.add("images", "err_image_no_source", "process_image_messages",
               {"messages": [msg("user", [{"type": "image_url", "image_url": {}}])]},
               lambda: enc.process_image_messages(
                   [msg("user", [{"type": "image_url", "image_url": {}}])]))
    # the image placeholder inside a text block: refused
    corpus.add("images", "err_placeholder_in_text_block", "process_image_messages",
               {"messages": [msg("user", [text_part("here <｜deepseek_image｜> there")])]},
               lambda: enc.process_image_messages(
                   [msg("user", [text_part("here <｜deepseek_image｜> there")])]))

    # encode_messages with return_multi_modal_data still false (text placeholder only)
    corpus.add("images", "encode_one_image_text_only", "encode_messages",
               {"messages": one, "thinking_mode": "thinking",
                "return_multi_modal_data": False},
               lambda: enc.encode_messages(_copy(one), thinking_mode="thinking",
                                           return_multi_modal_data=False))


# ---------------------------------------------------------------- group 3: helpers

def build_helpers(enc, corpus):
    # to_json
    for name, value in [("dict", {"a": 1, "b": [1, 2]}), ("string", "héllo"),
                        ("list", [1, "x", None]), ("number", 3.5)]:
        corpus.add("helpers", "to_json_" + name, "to_json", {"value": value},
                   lambda v=value: enc.to_json(v))

    # tools_from_openai_format
    corpus.add("helpers", "tools_from_one", "tools_from_openai_format",
               {"tools": wrap([WEATHER_FN])},
               lambda: enc.tools_from_openai_format(wrap([WEATHER_FN])))
    corpus.add("helpers", "tools_from_several", "tools_from_openai_format",
               {"tools": wrap([WEATHER_FN, POP_FN])},
               lambda: enc.tools_from_openai_format(wrap([WEATHER_FN, POP_FN])))
    corpus.add("helpers", "tools_from_namespaced", "tools_from_openai_format",
               {"tools": [{"type": "function", "function": dict(WEATHER_FN, namespace="home")}]},
               lambda: enc.tools_from_openai_format(
                   [{"type": "function", "function": dict(WEATHER_FN, namespace="home")}]))
    corpus.add("helpers", "err_tools_from_bad_name", "tools_from_openai_format",
               {"tools": [{"type": "function", "function": dict(WEATHER_FN, name="a::b::c")}]},
               lambda: enc.tools_from_openai_format(
                   [{"type": "function", "function": dict(WEATHER_FN, name="a::b::c")}]))

    # tool_calls_from_openai_format / tool_calls_to_openai_format
    one_call = [openai_call("c1", "get_weather", '{"city": "Paris"}')]
    corpus.add("helpers", "tc_from_one", "tool_calls_from_openai_format",
               {"tool_calls": one_call},
               lambda: enc.tool_calls_from_openai_format(_copy(one_call)))
    corpus.add("helpers", "tc_from_two", "tool_calls_from_openai_format",
               {"tool_calls": [openai_call("c1", "get_weather", '{"city": "Paris"}'),
                               openai_call("c2", "get_population", '{"city": "Lyon"}')]},
               lambda: enc.tool_calls_from_openai_format(
                   [openai_call("c1", "get_weather", '{"city": "Paris"}'),
                    openai_call("c2", "get_population", '{"city": "Lyon"}')]))
    corpus.add("helpers", "tc_to_one", "tool_calls_to_openai_format",
               {"tool_calls": [{"name": "get_weather", "arguments": '{"city": "Paris"}'}]},
               lambda: enc.tool_calls_to_openai_format(
                   [{"name": "get_weather", "arguments": '{"city": "Paris"}'}]))
    corpus.add("helpers", "tc_to_two", "tool_calls_to_openai_format",
               {"tool_calls": [{"name": "get_weather", "arguments": "{}"},
                               {"name": "get_population", "arguments": "{}",
                                "namespace": "home"}]},
               lambda: enc.tool_calls_to_openai_format(
                   [{"name": "get_weather", "arguments": "{}"},
                    {"name": "get_population", "arguments": "{}", "namespace": "home"}]))

    # merge_tool_messages / sort_tool_results_by_call_order
    merge_in = [msg("user", "hi"),
                msg("tool", "r1", tool_call_id="c1"),
                msg("tool", "r2", tool_call_id="c2")]
    corpus.add("helpers", "merge_tool_messages", "merge_tool_messages",
               {"messages": merge_in},
               lambda: enc.merge_tool_messages(_copy(merge_in)))
    sort_in = [
        msg("assistant", "", tool_calls=[openai_call("c1", "get_weather", "{}"),
                                         openai_call("c2", "get_population", "{}")]),
        msg("user", [{"type": "tool_result", "tool_use_id": "c2", "content": "r2"},
                     {"type": "text", "text": "mid"},
                     {"type": "tool_result", "tool_use_id": "c1", "content": "r1"}]),
    ]
    corpus.add("helpers", "sort_tool_results_by_call_order", "sort_tool_results_by_call_order",
               {"messages": sort_in},
               lambda: enc.sort_tool_results_by_call_order(_copy(sort_in)))

    # render_tools
    corpus.add("helpers", "render_tools_one", "render_tools",
               {"tools": [WEATHER_FN]},
               lambda: enc.render_tools([_copy(WEATHER_FN)]))
    corpus.add("helpers", "render_tools_several", "render_tools",
               {"tools": [WEATHER_FN, POP_FN]},
               lambda: enc.render_tools([_copy(WEATHER_FN), _copy(POP_FN)]))

    # render_reasoning_effort: every effort and mode
    for mode in ("thinking", "chat"):
        for effort in (None, "low", "high", "max", 1, 50, 100):
            corpus.add("helpers", "effort_%s_%s" % (mode, effort), "render_reasoning_effort",
                       {"index": 0, "thinking_mode": mode, "effort": effort},
                       lambda md=mode, ef=effort: enc.render_reasoning_effort(0, md, ef))
    corpus.add("helpers", "effort_index1_thinking_low", "render_reasoning_effort",
               {"index": 1, "thinking_mode": "thinking", "effort": "low"},
               lambda: enc.render_reasoning_effort(1, "thinking", "low"))
    for effort in (0, 101, "bogus"):
        corpus.add("helpers", "effort_bad_%s" % effort, "render_reasoning_effort",
                   {"index": 0, "thinking_mode": "thinking", "effort": effort},
                   lambda ef=effort: enc.render_reasoning_effort(0, "thinking", ef))

    # encode_arguments_to_dsml
    corpus.add("helpers", "encode_args_str_and_num", "encode_arguments_to_dsml",
               {"tool_call": {"name": "get_weather",
                              "arguments": {"city": "Paris", "n": 3, "ok": True}}},
               lambda: enc.encode_arguments_to_dsml(
                   {"name": "get_weather", "arguments": {"city": "Paris", "n": 3, "ok": True}}))
    corpus.add("helpers", "encode_args_json_string", "encode_arguments_to_dsml",
               {"tool_call": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
               lambda: enc.encode_arguments_to_dsml(
                   {"name": "get_weather", "arguments": '{"city": "Paris"}'}))
    corpus.add("helpers", "encode_args_not_json", "encode_arguments_to_dsml",
               {"tool_call": {"name": "get_weather", "arguments": "not json {{"}},
               lambda: enc.encode_arguments_to_dsml(
                   {"name": "get_weather", "arguments": "not json {{"}))
    corpus.add("helpers", "encode_args_empty", "encode_arguments_to_dsml",
               {"tool_call": {"name": "get_weather", "arguments": {}}},
               lambda: enc.encode_arguments_to_dsml({"name": "get_weather", "arguments": {}}))

    # parse_tool_calls (index, text): valid blocks, several invokes, malformed text
    one = one_call_text()
    corpus.add("helpers", "parse_tool_calls_one", "parse_tool_calls",
               {"index": one.find(">"), "text": one},
               lambda: enc.parse_tool_calls(one.find(">"), one))
    two = two_call_text()
    corpus.add("helpers", "parse_tool_calls_two", "parse_tool_calls",
               {"index": two.find(">"), "text": two},
               lambda: enc.parse_tool_calls(two.find(">"), two))
    corpus.add("helpers", "err_parse_tool_calls_malformed", "parse_tool_calls",
               {"index": 0, "text": "garbage with no tokens"},
               lambda: enc.parse_tool_calls(0, "garbage with no tokens"))
    corpus.add("helpers", "parse_tool_calls_truncated_invoke", "parse_tool_calls",
               {"index": 0, "text": ">\n<｜DSML｜ invoke name=\"f\">\n"},
               lambda: enc.parse_tool_calls(0, ">\n<｜DSML｜ invoke name=\"f\">\n"))
    corpus.add("helpers", "err_parse_tool_calls_missing_stop", "parse_tool_calls",
               {"index": 0, "text": ">\n"},
               lambda: enc.parse_tool_calls(0, ">\n"))

    # parse_message_from_completion_text (thinking and chat; reasoning only, answer, calls, truncated)
    eos = enc.eos_token
    calls = one_call_text()
    corpus.add("helpers", "parse_msg_thinking_calls", "parse_message_from_completion_text",
               {"text": "hmm</think>It is 17C.\n\n" + calls + eos, "thinking_mode": "thinking"},
               lambda: enc.parse_message_from_completion_text(
                   "hmm</think>It is 17C.\n\n" + calls + eos, "thinking"))
    corpus.add("helpers", "parse_msg_thinking_reasoning_only", "parse_message_from_completion_text",
               {"text": "hmm</think>" + eos, "thinking_mode": "thinking"},
               lambda: enc.parse_message_from_completion_text("hmm</think>" + eos, "thinking"))
    corpus.add("helpers", "parse_msg_thinking_answer", "parse_message_from_completion_text",
               {"text": "Sure.</think>" + eos, "thinking_mode": "thinking"},
               lambda: enc.parse_message_from_completion_text("Sure.</think>" + eos, "thinking"))
    corpus.add("helpers", "parse_msg_chat_answer", "parse_message_from_completion_text",
               {"text": "Sure." + eos, "thinking_mode": "chat"},
               lambda: enc.parse_message_from_completion_text("Sure." + eos, "chat"))
    corpus.add("helpers", "parse_msg_chat_calls", "parse_message_from_completion_text",
               {"text": "Sure.\n\n" + calls + eos, "thinking_mode": "chat"},
               lambda: enc.parse_message_from_completion_text("Sure.\n\n" + calls + eos, "chat"))
    corpus.add("helpers", "err_parse_msg_truncated", "parse_message_from_completion_text",
               {"text": "hmm</think>partial", "thinking_mode": "thinking"},
               lambda: enc.parse_message_from_completion_text("hmm</think>partial", "thinking"))

    # decode_dsml_to_arguments
    corpus.add("helpers", "decode_dsml_string", "decode_dsml_to_arguments",
               {"tool_name": "get_weather", "tool_args": {"city": ["Paris", "true"]}},
               lambda: enc.decode_dsml_to_arguments("get_weather", {"city": ["Paris", "true"]}))
    corpus.add("helpers", "decode_dsml_mixed", "decode_dsml_to_arguments",
               {"tool_name": "get_population",
                "tool_args": {"city": ["Lyon", "true"], "year": ["2024", "false"]}},
               lambda: enc.decode_dsml_to_arguments(
                   "get_population", {"city": ["Lyon", "true"], "year": ["2024", "false"]}))

    # parse_tagged_text
    corpus.add("helpers", "tagged_text_image", "parse_tagged_text",
               {"text": "look <image>/a.png</image> end"},
               lambda: enc.parse_tagged_text("look <image>/a.png</image> end"))
    corpus.add("helpers", "tagged_text_none", "parse_tagged_text",
               {"text": "no image here"},
               lambda: enc.parse_tagged_text("no image here"))
    corpus.add("helpers", "err_tagged_text_malformed", "parse_tagged_text",
               {"text": "open <image> with no close"},
               lambda: enc.parse_tagged_text("open <image> with no close"))
    corpus.add("helpers", "err_tagged_text_empty_path", "parse_tagged_text",
               {"text": "x <image></image> y"},
               lambda: enc.parse_tagged_text("x <image></image> y"))

    # find_last_user_index
    corpus.add("helpers", "find_last_user_basic", "find_last_user_index",
               {"messages": [msg("system", "s"), msg("user", "u")]},
               lambda: enc.find_last_user_index([msg("system", "s"), msg("user", "u")]))
    corpus.add("helpers", "find_last_user_mid_system", "find_last_user_index",
               {"messages": [msg("user", "u"), msg("system", "s"), msg("user", "u2")]},
               lambda: enc.find_last_user_index(
                   [msg("user", "u"), msg("system", "s"), msg("user", "u2")]))
    corpus.add("helpers", "find_last_user_tool_only", "find_last_user_index",
               {"messages": [msg("user", "u"),
                             msg("user", [{"type": "tool_result", "tool_use_id": "c1",
                                           "content": "r"}])]},
               lambda: enc.find_last_user_index(
                   [msg("user", "u"),
                    msg("user", [{"type": "tool_result", "tool_use_id": "c1", "content": "r"}])]))

    # render_message (direct): a few representative indices / modes / errors
    rm_msgs = [msg("system", "S"), msg("user", "u"),
               msg("assistant", "A", reasoning_content="r")]
    corpus.add("helpers", "render_message_user", "render_message",
               {"index": 1, "messages": rm_msgs, "thinking_mode": "thinking",
                "drop_thinking": True, "reasoning_effort": None},
               lambda: enc.render_message(1, _copy(rm_msgs), "thinking"))
    corpus.add("helpers", "render_message_assistant", "render_message",
               {"index": 2, "messages": rm_msgs, "thinking_mode": "thinking",
                "drop_thinking": False, "reasoning_effort": None},
               lambda: enc.render_message(2, _copy(rm_msgs), "thinking", drop_thinking=False))
    corpus.add("helpers", "err_render_message_tool_role", "render_message",
               {"index": 0, "messages": [msg("tool", "r", tool_call_id="c1")],
                "thinking_mode": "chat"},
               lambda: enc.render_message(0, [msg("tool", "r", tool_call_id="c1")], "chat"))
    corpus.add("helpers", "err_render_message_index_oob", "render_message",
               {"index": 9, "messages": rm_msgs, "thinking_mode": "chat"},
               lambda: enc.render_message(9, _copy(rm_msgs), "chat"))
    corpus.add("helpers", "err_render_message_bad_mode", "render_message",
               {"index": 0, "messages": [msg("user", "u")], "thinking_mode": "yolo"},
               lambda: enc.render_message(0, [msg("user", "u")], "yolo"))


# ---------------------------------------------------------------- group 4: DeepseekTemplate.render

def build_template(enc, corpus, template_cls, efforts):
    user = msg("user", "1+1? digits only")

    # tools folded into an existing first system message
    corpus.add("template", "tools_into_system", "DeepseekTemplate.render",
               {"messages": [msg("system", "You are terse."), user],
                "tools": [WEATHER_FN], "add_generation_prompt": True,
                "enable_thinking": True, "reasoning_effort": None, "drop_thinking": True},
               lambda: template_cls().render([msg("system", "You are terse."), dict(user)],
                                             tools=[_copy(WEATHER_FN)]))
    # tools with no system message: an empty one is inserted
    corpus.add("template", "tools_insert_system", "DeepseekTemplate.render",
               {"messages": [user], "tools": [WEATHER_FN, POP_FN],
                "add_generation_prompt": True, "enable_thinking": True,
                "reasoning_effort": None, "drop_thinking": True},
               lambda: template_cls().render([dict(user)],
                                             tools=[_copy(WEATHER_FN), _copy(POP_FN)]))

    # enable_thinking None / true / false
    for label, val in [("none", None), ("true", True), ("false", False)]:
        corpus.add("template", "enable_thinking_" + label, "DeepseekTemplate.render",
                   {"messages": [user], "enable_thinking": val},
                   lambda v=val: template_cls().render([dict(user)], enable_thinking=v))

    # every EFFORTS key and an int
    for key in sorted(efforts):
        corpus.add("template", "effort_" + key, "DeepseekTemplate.render",
                   {"messages": [user], "enable_thinking": True, "reasoning_effort": key},
                   lambda k=key: template_cls().render([dict(user)], enable_thinking=True,
                                                       reasoning_effort=k))
    for val in (50, 0, 101):
        corpus.add("template", "effort_int_%d" % val, "DeepseekTemplate.render",
                   {"messages": [user], "enable_thinking": True, "reasoning_effort": val},
                   lambda v=val: template_cls().render([dict(user)], enable_thinking=True,
                                                       reasoning_effort=v))

    # add_generation_prompt true/false with the last role user, tool, system, assistant
    tails = {
        "user": [msg("user", "q")],
        "tool": [msg("user", "weather?"),
                 msg("assistant", "", tool_calls=[openai_call("c1", "get_weather", "{}")]),
                 msg("tool", "17C", tool_call_id="c1")],
        "system": [msg("system", "S"), msg("user", "q")],
        "assistant": [msg("user", "q"), msg("assistant", "A")],
    }
    for role, messages in tails.items():
        for agp in (True, False):
            corpus.add("template", "addgen_%s_%s" % (role, agp), "DeepseekTemplate.render",
                       {"messages": messages, "add_generation_prompt": agp,
                        "enable_thinking": True},
                       lambda m=messages, a=agp: template_cls().render(_copy(m),
                                                                       add_generation_prompt=a,
                                                                       enable_thinking=True))

    # drop_thinking both ways
    for drop in (True, False):
        corpus.add("template", "drop_thinking_%s" % drop, "DeepseekTemplate.render",
                   {"messages": [msg("user", "q1"),
                                 msg("assistant", "A1", reasoning_content="hmm"),
                                 msg("user", "q2")],
                    "enable_thinking": True, "drop_thinking": drop},
                   lambda m=None, d=drop: template_cls().render(
                       [msg("user", "q1"), msg("assistant", "A1", reasoning_content="hmm"),
                        msg("user", "q2")], enable_thinking=True, drop_thinking=d))

    # an effort the encoder refuses reaches the encoder through the template (error case)
    corpus.add("template", "err_effort_minimal", "DeepseekTemplate.render",
               {"messages": [user], "enable_thinking": True, "reasoning_effort": "minimal"},
               lambda: template_cls().render([dict(user)], enable_thinking=True,
                                             reasoning_effort="minimal"))


# ---------------------------------------------------------------- group 5: conversation grid

# Conversation SHAPES for the grid group (MF2 round G1b): each a plain function returning
# a fresh messages list. They exist to drive every branch of render_message,
# _drop_thinking_messages, merge_tool_messages and sort_tool_results_by_call_order
# (basalt @ 0db0a4faa serve/models/deepseek41_encoding.py 187-274, 587-774).


def _with_tools(messages, fns):
    """Fold tool definitions into the system message the way DeepseekTemplate.render does
    (basalt @ 0db0a4faa serve/models/deepseek41.py 45-50): onto the first message when it
    is a system message, otherwise into a new empty-content system message inserted first.
    Empty fns leaves the roles untouched (a fresh shallow copy is still returned)."""
    msgs = [dict(m) for m in messages]
    if not fns:
        return msgs
    wrapped = wrap(fns)
    if msgs and msgs[0].get("role") == "system":
        msgs[0]["tools"] = wrapped
    else:
        msgs.insert(0, msg("system", "", tools=wrapped))
    return msgs


def _shape_s1():
    """S1: a single user message."""
    return [msg("user", "1+1? digits only")]


def _shape_s2():
    """S2: system then user."""
    return [msg("system", "You are terse."), msg("user", "1+1? digits only")]


def _shape_s3():
    """S3: user, assistant answer, user."""
    return [msg("user", "q1"), msg("assistant", "A1"), msg("user", "q2")]


def _shape_s4():
    """S4: user, assistant with reasoning_content and answer, user."""
    return [msg("user", "q1"),
            msg("assistant", "A1", reasoning_content="hmm let me think"),
            msg("user", "q2")]


def _shape_s5():
    """S5: user, assistant with tool_calls and no content, one tool result, assistant answer."""
    return [msg("user", "weather in Paris?"),
            {"role": "assistant",
             "tool_calls": [openai_call("c1", "get_weather", '{"city": "Paris"}')]},
            msg("tool", "17C, sun", tool_call_id="c1"),
            msg("assistant", "It is 17C in Paris.")]


def _shape_s6():
    """S6: two tool calls answered by two tool messages in CALL order, then user."""
    return [msg("user", "weather in Paris and Lyon?"),
            msg("assistant", "", tool_calls=[
                openai_call("c1", "get_weather", '{"city": "Paris"}'),
                openai_call("c2", "get_population", '{"city": "Lyon", "year": 2024}')]),
            msg("tool", "17C, sun", tool_call_id="c1"),
            msg("tool", "2.1M", tool_call_id="c2"),
            msg("user", "thanks")]


def _shape_s7():
    """S7: like S6 but the two tool messages arrive in REVERSED order
    (sort_tool_results_by_call_order puts them back into call order)."""
    return [msg("user", "weather in Paris and Lyon?"),
            msg("assistant", "", tool_calls=[
                openai_call("c1", "get_weather", '{"city": "Paris"}'),
                openai_call("c2", "get_population", '{"city": "Lyon", "year": 2024}')]),
            msg("tool", "2.1M", tool_call_id="c2"),
            msg("tool", "17C, sun", tool_call_id="c1"),
            msg("user", "thanks")]


def _shape_s8():
    """S8: two consecutive tool messages for ONE call id, then another call id
    (merge_tool_messages concatenates them into one user message)."""
    return [msg("user", "weather in Paris and Lyon?"),
            msg("assistant", "", tool_calls=[
                openai_call("c1", "get_weather", '{"city": "Paris"}'),
                openai_call("c2", "get_population", '{"city": "Lyon", "year": 2024}')]),
            msg("tool", "17C partly", tool_call_id="c1"),
            msg("tool", "then sun", tool_call_id="c1"),
            msg("tool", "2.1M", tool_call_id="c2"),
            msg("user", "thanks")]


def _shape_s9():
    """S9: assistant(reasoning + tool_calls), tool, assistant(reasoning + answer), user."""
    return [msg("assistant", "", reasoning_content="hmm let me think",
                tool_calls=[openai_call("c1", "get_weather", '{"city": "Paris"}')]),
            msg("tool", "17C, sun", tool_call_id="c1"),
            msg("assistant", "It is 17C in Paris.", reasoning_content="now answer"),
            msg("user", "thanks")]


def _shape_s10():
    """S10: a role the encoder does not know. render_message raises 'Unknown role';
    _drop_thinking_messages silently drops it before the last user message."""
    return [msg("user", "q1"), msg("developer", "You are terse."), msg("user", "q2")]


def _shape_s11a():
    """S11 with reasoning: an assistant message last (a generation prefix)."""
    return [msg("user", "q"), msg("assistant", "A", reasoning_content="r")]


def _shape_s11b():
    """S11 without reasoning: an assistant message last (a generation prefix)."""
    return [msg("user", "q"), msg("assistant", "A")]


def _shape_s12():
    """S12: content as a list of text parts in the user, assistant and tool messages
    (process_image_messages normalises them into content_blocks before rendering)."""
    return [msg("user", [text_part("Be brief."), text_part(" Then answer.")]),
            msg("assistant", [text_part("Checking.")],
                tool_calls=[openai_call("c1", "get_weather", '{"city": "Paris"}')]),
            msg("tool", [text_part("17C, sun")], tool_call_id="c1"),
            msg("user", "thanks")]


def _shape_s13():
    """S13: tool results whose content is empty, a JSON string, or an empty list
    (the empty list takes render_message 648-655 with zero iterations)."""
    return [msg("user", "weather and population?"),
            msg("assistant", "", tool_calls=[
                openai_call("c1", "get_weather", '{"city": "Paris"}'),
                openai_call("c2", "get_population", '{"city": "Lyon"}'),
                openai_call("c3", "get_weather", '{"city": "Lyon"}')]),
            msg("tool", "", tool_call_id="c1"),
            msg("tool", '{"t": 21}', tool_call_id="c2"),
            msg("tool", [], tool_call_id="c3"),
            msg("user", "thanks")]


def _shape_s14():
    """S14: tool_calls whose arguments are a JSON string (c1) and an already-parsed
    dict (c2) - tool_calls_from_openai_format passes both through untouched."""
    return [msg("user", "weather in Paris and Lyon?"),
            msg("assistant", "", tool_calls=[
                openai_call("c1", "get_weather", '{"city": "Paris"}'),
                openai_call("c2", "get_population", {"city": "Lyon", "year": 2024})]),
            msg("tool", "17C, sun", tool_call_id="c1"),
            msg("tool", "2.1M", tool_call_id="c2"),
            msg("user", "thanks")]


def _shape_s15():
    """S15: the conversation ends on a tool result - the last user is not the last
    message (find_last_user_index skips tool-result-only user messages)."""
    return [msg("user", "weather in Paris?"),
            msg("assistant", "", tool_calls=[
                openai_call("c1", "get_weather", '{"city": "Paris"}')]),
            msg("tool", "17C, sun", tool_call_id="c1")]


def _shape_s16():
    """S16: internal content_blocks inputs - a user message already carrying
    content_blocks (text, an unsupported block type, and a tool_result whose content
    list holds an unsupported block) plus a tool message carrying content_blocks and
    no content key (merge_tool_messages 203/220, render_message 654, 658, basalt @
    0db0a4faa serve/models/deepseek41_encoding.py). No plain-content message is in
    the shape, so the content_blocks-present branches are provable per case."""
    return [{"role": "user", "content_blocks": [
                text_part("mid text"),
                {"type": "audio"},
                {"type": "tool_result", "tool_use_id": "c1",
                 "content": [text_part("nested"), {"type": "audio"}]}]},
            {"role": "tool", "tool_call_id": "c9",
             "content_blocks": [text_part("tool blocks")]}]


def _shape_s17():
    """S17: a system message with a response_format schema
    (render_message 632-633, basalt @ 0db0a4faa serve/models/deepseek41_encoding.py)."""
    return [msg("system", "You are terse.",
                response_format={"type": "object",
                                 "properties": {"answer": {"type": "string"}},
                                 "required": ["answer"]}),
            msg("user", "1+1? digits only")]


def _shape_s18():
    """S18: a latest_reminder message in the middle of the conversation
    (render_message 663-664, basalt @ 0db0a4faa serve/models/deepseek41_encoding.py)."""
    return [msg("user", "q1"),
            msg("latest_reminder", "Remember: be brief."),
            msg("user", "q2")]


def _shape_s19a():
    """S19 with a non-action task: an assistant message with task="query" last
    (render_message 721/727-729, basalt @ 0db0a4faa serve/models/deepseek41_encoding.py)."""
    return [msg("user", "Classify this text."),
            msg("assistant", "It is a query.", task="query")]


def _shape_s19b():
    """S19 with an action task: an assistant message with task="action" followed by an
    assistant with reasoning - the previous message's task suppresses the thinking
    (render_message 693/695, 727-734, basalt @ 0db0a4faa
    serve/models/deepseek41_encoding.py)."""
    return [msg("assistant", "", task="action"),
            msg("assistant", "A1", reasoning_content="hmm let me think"),
            msg("user", "thanks")]


# No invalid-task shape (task="bogus"): the reference's error message embeds
# list(VALID_TASKS), a set whose iteration order varies per process under hash
# randomization (verified: three runs give three orderings), so that case cannot
# be recorded deterministically (basalt @ 0db0a4faa
# serve/models/deepseek41_encoding.py 724).


def _shape_s20():
    """S20: an assistant message with wo_eos (no trailing eos) last
    (render_message 701-706, basalt @ 0db0a4faa serve/models/deepseek41_encoding.py)."""
    return [msg("user", "q"), msg("assistant", "A", wo_eos=True)]


def _shape_s21():
    """S21: tool_calls without ids - sort_tool_results_by_call_order records no order
    (249 false) and leaves the tool_result blocks unsorted even with several of them
    (254 false), basalt @ 0db0a4faa serve/models/deepseek41_encoding.py."""
    return [msg("user", "weather and population?"),
            msg("assistant", "", tool_calls=[
                {"type": "function",
                 "function": {"name": "get_weather", "arguments": "{}"}},
                {"type": "function",
                 "function": {"name": "get_population", "arguments": "{}"}}]),
            msg("tool", "17C, sun", tool_call_id="t1"),
            msg("tool", "2.1M", tool_call_id="t2"),
            msg("user", "thanks")]


GRID_SHAPES = [
    ("S1", _shape_s1),
    ("S2", _shape_s2),
    ("S3", _shape_s3),
    ("S4", _shape_s4),
    ("S5", _shape_s5),
    ("S6", _shape_s6),
    ("S7", _shape_s7),
    ("S8", _shape_s8),
    ("S9", _shape_s9),
    ("S10", _shape_s10),
    ("S11a", _shape_s11a),
    ("S11b", _shape_s11b),
    ("S12", _shape_s12),
    ("S13", _shape_s13),
    ("S14", _shape_s14),
    ("S15", _shape_s15),
    ("S16", _shape_s16),
    ("S17", _shape_s17),
    ("S18", _shape_s18),
    ("S19a", _shape_s19a),
    ("S19b", _shape_s19b),
    ("S20", _shape_s20),
    ("S21", _shape_s21),
]

GRID_EFFORTS = (None, "high", 30)
GRID_TOOLS = (("none", None), ("one", [WEATHER_FN]), ("two", [WEATHER_FN, POP_FN]))


def grid_cases(enc, corpus, template_cls):
    """Group 5 (G1b): cross every conversation shape with the encoder's switches.

    thinking_mode (thinking, chat) x drop_thinking (true, false) x reasoning_effort
    (None, "high", 30) x tools (none, one function, two functions folded into the system
    message the way DeepseekTemplate.render does). Each combination records
    encode_messages. DeepseekTemplate.render (add_generation_prompt=True, same messages)
    is recorded too unless its result equals the encode_messages result: with
    add_generation_prompt and no tools argument the template is exactly encode_messages
    with the enable_thinking / EFFORTS mapping applied (basalt @ 0db0a4faa
    serve/models/deepseek41.py 42-59), so one case stands for both. Error cases are
    recorded the same way as in the other groups (type + exact message).
    """
    for shape_id, shape in GRID_SHAPES:
        for tools_label, fns in GRID_TOOLS:
            base = _with_tools(shape(), fns)
            for mode in ("thinking", "chat"):
                enable = mode == "thinking"
                for drop in (True, False):
                    for effort in GRID_EFFORTS:
                        name = "%s_%s_drop%d_e%s_t%s" % (
                            shape_id, mode, drop, effort, tools_label)
                        entry = corpus.add(
                            "grid", name + "_encode", "encode_messages",
                            {"messages": base, "thinking_mode": mode,
                             "drop_thinking": drop, "reasoning_effort": effort},
                            lambda m=base, md=mode, dr=drop, ef=effort:
                            enc.encode_messages(_copy(m), thinking_mode=md,
                                                drop_thinking=dr, reasoning_effort=ef))
                        if entry is None or "error" in entry:
                            # Deduplicated against an earlier case, or an error case:
                            # render re-runs the same encode_messages, so a second
                            # recording (of either kind) would add nothing.
                            continue
                        rendered = template_cls().render(
                            _copy(base), add_generation_prompt=True, enable_thinking=enable,
                            reasoning_effort=effort, drop_thinking=drop)
                        if rendered != entry["result"]:
                            corpus.add(
                                "grid", name + "_render", "DeepseekTemplate.render",
                                {"messages": base, "add_generation_prompt": True,
                                 "enable_thinking": enable, "reasoning_effort": effort,
                                 "drop_thinking": drop},
                                lambda m=base, e=enable, ef=effort, dr=drop:
                                template_cls().render(
                                    _copy(m), add_generation_prompt=True, enable_thinking=e,
                                    reasoning_effort=ef, drop_thinking=dr))


# ---------------------------------------------------------------- assembly

def build(enc, template_cls, efforts):
    global DSML, PARAM_NAME, INVOKE_NAME, CALLS_NAME
    DSML = enc.dsml_token
    PARAM_NAME = enc.tool_parameter_tag_name
    INVOKE_NAME = enc.tool_call_tag_name
    CALLS_NAME = enc.tool_calls_block_name

    corpus = Corpus()
    build_encode(enc, corpus)
    build_images(enc, corpus)
    build_helpers(enc, corpus)
    build_template(enc, corpus, template_cls, efforts)
    grid_cases(enc, corpus, template_cls)
    return corpus


def serialize(corpus, commit):
    counts, errors = corpus.counts()
    header = {
        "generated_by": REL_SCRIPT,
        "command": "DIR/.venv/bin/python -I " + REL_SCRIPT + " --basalt DIR [--check]",
        "basalt_commit": commit,
        "sources": SOURCES,
        "groups": counts,
        "errors": errors,
        "schema": {"ok": ["id", "fn", "args", "result"],
                   "error": ["id", "fn", "args", "error"],
                   "error_shape": {"type": "exception type name",
                                   "message": "exact message"}},
    }
    lines = [json.dumps({"header": header}, sort_keys=True, ensure_ascii=False)]
    for _group, entry in corpus.rows:
        lines.append(json.dumps(entry, sort_keys=True, ensure_ascii=False))
    return "".join(line + "\n" for line in lines), header


def line_id(line):
    try:
        return json.loads(line).get("id", "header")
    except Exception:                              # noqa: BLE001
        return "<unparsable>"


def resolve_basalt(cli):
    base = cli or os.environ.get(REFERENCE)
    if not base:
        sys.exit(
            "gen_deepseek41_encoding_corpus.py needs the Python reference tree.\n"
            "Pass --basalt DIR or set %s to the basalt @ 0db0a4faa checkout "
            "(the one with .venv/bin/python)." % REFERENCE)
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basalt", default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    basalt = resolve_basalt(args.basalt)

    sys.path.insert(0, basalt)
    import serve.models.deepseek41_encoding as enc
    from serve.models.deepseek41 import DeepseekTemplate, EFFORTS

    commit = subprocess.run(["git", "-C", basalt, "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()

    corpus = build(enc, DeepseekTemplate, EFFORTS)
    text, header = serialize(corpus, commit)

    out_path = os.path.join(HERE, OUT_NAME)
    if args.check:
        if not os.path.exists(out_path):
            print("MISSING: %s (run without --check to generate it)" % OUT_NAME)
            sys.exit(1)
        with open(out_path, "rb") as fh:
            disk = fh.read()
        want = text.encode("utf-8")
        if disk == want:
            print("check ok: %s matches (%d bytes, %d lines)"
                  % (OUT_NAME, len(want), text.count("\n")))
            return
        disk_lines = disk.decode("utf-8").split("\n")
        want_lines = want.decode("utf-8").split("\n")
        for i in range(max(len(disk_lines), len(want_lines))):
            d = disk_lines[i] if i < len(disk_lines) else "<absent>"
            w = want_lines[i] if i < len(want_lines) else "<absent>"
            if d != w:
                print("DIFFERS at line %d: id=%s" % (i + 1, line_id(w)))
                sys.exit(1)
        sys.exit(1)

    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)
    counts, errors = corpus.counts()
    print("%s: %d bytes, %d cases" % (OUT_NAME, os.path.getsize(out_path), len(corpus.rows)))
    print("groups: %s" % json.dumps(counts, sort_keys=True))
    print("errors: %d" % errors)


if __name__ == "__main__":
    main()