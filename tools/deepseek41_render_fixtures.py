#!/usr/bin/env python3
"""Golden fixtures: Python's chat render for the DeepSeek-V4.1 (deepseek41) dialect (lane E, G2).

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the basalt @ 0db0a4faa checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one. The model pack is passed with `--pack` and never copied
into the repo (the header stores its base name, the tokenizer sections' hashes and the chat
template's hash).

Usage:
    $BASALT_REF/.venv/bin/python -I tools/deepseek41_render_fixtures.py --pack PACK [--check]

`--check` regenerates in memory and compares byte for byte with the file (exit 1 on a
difference); regenerate, never edit by hand.

Writes crates/flowtilla-engine/tests/data/basalt_deepseek41/render_corpus.json:

    {"header": {generated_by, command, basalt_commit, pack, tokenizer_sha256, template_sha256,
                dialect}, "cases": [...]}

One case per request in crates/flowtilla-api/tests/data/anthropic/request/translate.json and
crates/flowtilla-api/tests/data/responses/request/translate.json (their request dicts), plus
the inline OpenAI chat cases below. Each case records what Python does with the request:
first the route's translation, as the LD fixtures record it -

    openai      `openai_to_messages(req)` (basalt @ 0db0a4faa, serve/frontend.py 678-748),
                `forced_call(req["tool_choice"], tools, dialect.forced_opening)` (1014-1038),
                `_checked_max_tokens(req, "max_completion_tokens", "max_tokens")`
                (serve/handler.py 1089-1099, the `_openai` steps to `prepare`)
    responses   `responses_api.check_request` (serve/api/responses.py 369-388), `input_messages`
                (161-275), `request_tools` (277-344), `forced_call` the same way,
                `template_kwargs` (401-406), `req.get("max_output_tokens") or 0`
                (serve/handler.py 1243-1296, the `_responses_prepare` steps to `prepare`)
    anthropic   `anthropic_to_messages(req, svc.anthropic_think_unasked)` (serve/frontend.py
                774-838; the default True, serve/service.py 279), `forced_call` the same way,
                `_checked_max_tokens(req, "max_tokens")`
                (serve/handler.py 1591-1594, the `_anthropic` steps to `prepare`)

then `Service.prepare`'s TEXT path for the deepseek41 dialect (serve/service.py 1472-1505):
`thinking_kwargs` (1397-1405), `render_text` (1368-1381 - DeepseekTemplate.render,
serve/models/deepseek41.py, over DeepSeek's own encoder serve/models/deepseek41_encoding.py),
`tail`: the dialect's no-think lead text (`nothink_lead = CALLS_GAP`) plus the forced opening
when thinking is off (serve/service.py 1491), an unset max_new settled to `ctx - CTX_SLACK`
(serve/prompt.py 13: CTX_SLACK = 8) and
`clip = unset or fit_max_tokens` (1497-1502) - over the pack's tokenizer
(`serve.server.tokenizer_of`, serve/server.py 354-366, of the pack's tokenizer sections; DeepSeek's
`tokenizer.ggml.pre` is `joyai-llm`), the deepseek41 dialect and template (serve/models/deepseek41.py
237-269: `DeepSeek41.template` hands back a `DeepseekTemplate` and ignores the pack's Jinja source),
a `Service` with `vision=None` and
`fit_max_tokens=False`, and a stand-in engine whose `takes_text` is on and whose `max_context`
is 262144 - the smallest engine that keeps `_prepare` on the text path (serve/service.py
1522, 1492-1496).

Record per case: "name" (route + "-" + the input case's name), "request",
"request_wire" (`json.dumps(req)`: the request body exactly as Python received it, default
separators and no key sorting - the key order the client sent it with, which `request` loses
because the file's outer `json.dumps` sorts keys; a string, so the outer sort leaves its inside
alone), for tests that post the case byte for byte, "route" (openai|anthropic|responses),
"text" (body+tail), "body", "tail", "plain" and "cuts"
as `PromptText.byte_spans()` / `byte_cuts()` give them - UTF-8 byte offsets (serve/prompt.py
79-95), "clip", "max_new" (as prepare settles it), "ids" (`PromptText.ids()`), "header_words"
(`PromptText.header_words()`), "nbytes" (the text's UTF-8 length) and "thinking"
(`Service.thinking_on`, serve/service.py 1383-1389; DeepSeek41's `effort_level` is the identity, so
a level reaches the encoder as it came, and its `template_kwargs` turns `preserve_reasoning` into
the encoder's `drop_thinking`). A case Python refuses records {"refused": "<the exception text>"}
instead: the routes and prepare all raise ValueError (or the ValueError subclass
`ResponsesError` / `TemplateRequestError` / `ImageRefused`), the first refusal is the case's,
as in the LD fixtures' `step`.

The `Service` is built the way serve/server.py 494-499 builds it: the pack's `meta` (JSON) and
`tokenizer/chat_template.jinja` sections are read with ModelFile next to the tokenizer sections,
`arch` and `chat_protocol` come from meta's `gguf_kv` (serve/engine/modelfile.py 110-111),
`dialect_for(arch, template, protocol)` picks the dialect (asserted here to be `deepseek41`) and
`Service` is handed `dialect.template(template)`.

What is stubbed, and why: the engine (nothing runs; only `takes_text` and `max_context` are
read on the text path) and `vision=None` - a Service without `--vision` refuses an image or
video request before rendering (serve/service.py 1441-1458, 1507-1515), so every request the
LD corpora built around image/video/document sources lands as a `refused` case here. The
handler checks between the translation and prepare (`checked_sampling`, grammar, logprobs,
stop) are not the translation and not run: the fixture records what the route gives `prepare`
and what `prepare` renders.

Inline OpenAI cases: roles (system + user, a `developer` message + user, user only, a system
message NOT first, an empty-string system content); content (two text parts in one user message,
unicode + emoji, a multi-turn history); tools (WEATHER with tool_choice auto, required and NAMED;
one call and its result; TWO parallel calls and their two results in order; a tool result whose
content is a list of text parts; tools WITH a system message and tools WITHOUT one, where the
template inserts the system message); thinking (`enable_thinking: false`, `reasoning_effort`
none / minimal / low / medium / high / max, and the ints 50, 0 and 101 - DeepSeek's encoder takes
1-100, and the corpus records what Python does with the others); an earlier assistant turn's
`reasoning_content` with `chat_template_kwargs.preserve_reasoning` true, false and absent
(serve/frontend.py 743); literals (the think tags, the DSML token's text, DeepSeek's BOS and EOS
texts, and a tool call whose arguments hold the DSML token text - each must give NON-EMPTY `plain`
spans); a forced call with thinking off (the case whose tail is `nothink_lead` plus the opening);
`max_tokens` 64, none, and a `stop` list.

Then the server's default effort: the same three requests (no effort and no switch, its own
`reasoning_effort: "medium"`, `enable_thinking: false`) against a Service whose `reasoning_effort`
the server set to "low" and one set to "max" (serve/service.py 276, 1397-1403: the default applies
only when the request names no effort and no thinking switch).
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/deepseek41_render_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the basalt @ 0db0a4faa checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/deepseek41_render_fixtures.py --pack PACK"
    )
ROOT = Path(os.environ[REFERENCE])
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import serve.api.responses as responses_api
from serve.frontend import anthropic_to_messages, forced_call, openai_to_messages
from serve.handler import _checked_max_tokens
from serve.models import chat_protocol, dialect_for
from serve.server import tokenizer_of
from serve.service import Service
from tools.model_file import ModelFile

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-engine/tests/data/basalt_deepseek41/render_corpus.json"
REL_SCRIPT = "tools/deepseek41_render_fixtures.py"

SECTIONS = ("tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json",
            "tokenizer/tokenizer.json")   # what serve/server.py 354-366 `tokenizer_of` reads
META = "meta"                            # the pack's metadata JSON (serve/engine/modelfile.py 101)
TEMPLATE = "tokenizer/chat_template.jinja"   # the pack's exported chat template (serve/server.py 494)
MAX_CONTEXT = 262144                      # the stand-in engine's context


class TextEngine:
    """The smallest engine that keeps `Service._prepare` on the text path: `takes_text` is what
    it reads (serve/service.py 1522) and `max_context` is the ctx of `_prepare_text` (1492)."""

    takes_text = True
    max_context = MAX_CONTEXT


def make_service(pack):
    mf = ModelFile(pack)
    raw = {s: mf.read(s) for s in SECTIONS + (META, TEMPLATE)}
    return make_service_from_raw(pack, raw)


# ---------------------------------------------------------------- the routes

def route_openai(svc, req):
    """The `_openai` steps to `prepare` (serve/handler.py 1089-1099)."""
    messages, tools, kwargs = openai_to_messages(req)
    tools, force = forced_call(req.get("tool_choice"), tools, svc.dialect.forced_opening)
    return messages, tools, kwargs, force, _checked_max_tokens(req, "max_completion_tokens", "max_tokens")


def route_responses(svc, req):
    """The `_responses_prepare` steps to `prepare` (serve/handler.py 1243-1296)."""
    responses_api.check_request(req)
    messages = responses_api.input_messages(req)
    tools, _names, _skipped = responses_api.request_tools(req)
    tools, force = forced_call(req.get("tool_choice"), tools, svc.dialect.forced_opening)
    kwargs = responses_api.template_kwargs(req)
    return messages, tools, kwargs, force, req.get("max_output_tokens") or 0


def route_anthropic(svc, req):
    """The `_anthropic` steps to `prepare` (serve/handler.py 1591-1594); `think_unasked` is the
    server's own `anthropic_think_unasked` (serve/service.py 279: True by default)."""
    messages, tools, kwargs = anthropic_to_messages(req, svc.anthropic_think_unasked)
    tools, force = forced_call(req.get("tool_choice"), tools, svc.dialect.forced_opening)
    return messages, tools, kwargs, force, _checked_max_tokens(req, "max_tokens")


ROUTES = {"openai": route_openai, "responses": route_responses, "anthropic": route_anthropic}


# ---------------------------------------------------------------- the cases

def case(svc, route: str, name: str, req: dict) -> dict:
    """One request as the corpus records it: the route's translation, then prepare's TEXT path."""
    out = {"name": name, "route": route, "request": req, "request_wire": json.dumps(req)}
    try:
        messages, tools, kwargs, force, max_new = ROUTES[route](svc, deepcopy(req))
        prompt, thinking, max_new = svc.prepare(deepcopy(messages), deepcopy(tools),
                                                dict(kwargs), max_new, force=force)
    except ValueError as exc:                       # every refusal this path raises is one
        out["refused"] = str(exc)
        return out
    out.update({"text": prompt.text, "body": prompt.body, "tail": prompt.tail,
                "plain": [list(span) for span in prompt.byte_spans()],
                "cuts": list(prompt.byte_cuts()),
                "clip": bool(prompt.clip), "max_new": max_new, "ids": prompt.ids(),
                "header_words": prompt.header_words(),
                "nbytes": len(prompt.text.encode("utf-8")), "thinking": bool(thinking)})
    return out


WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "the weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
ONE_USER = {"model": "basalt", "messages": [{"role": "user", "content": "1+1? digits only"}]}
HISTORY = {"model": "basalt",
           "messages": [{"role": "system", "content": "You are terse."},
                        {"role": "user", "content": "weather in Paris?"},
                        {"role": "assistant", "content": "", "tool_calls": [
                            {"id": "c1", "type": "function", "function": {
                                "name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
                        {"role": "tool", "tool_call_id": "c1", "content": "17C, clear"},
                        {"role": "user", "content": "thanks"}],
           "tools": [WEATHER]}
NAMED = {"type": "function", "function": {"name": "get_weather"}}


def openai_cases():
    """The inline OpenAI chat cases (their names get the route's prefix in corpus())."""
    def req(base, **extra):
        return {**deepcopy(base), **extra}

    def msg(role, content, **extra):
        return {"role": role, "content": content, **extra}

    def msg_text(text):
        return {"type": "text", "text": text}

    def turn(cid, city):                       # one assistant call of a tool turn
        return {"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {
                "name": "get_weather", "arguments": json.dumps({"city": city})}}]}

    return [
        # roles
        ("role_system_user", {"model": "basalt", "messages": [
            msg("system", "You are terse."), msg("user", "1+1? digits only")]}),
        ("role_developer_user", {"model": "basalt", "messages": [
            msg("developer", "You are terse."), msg("user", "1+1? digits only")]}),
        ("role_user_only", deepcopy(ONE_USER)),
        ("role_system_not_first", {"model": "basalt", "messages": [
            msg("user", "1+1?"), msg("system", "You are terse."), msg("user", "digits only")]}),
        ("role_system_empty_string", {"model": "basalt", "messages": [
            msg("system", ""), msg("user", "1+1? digits only")]}),
        # content
        ("content_two_text_parts", {"model": "basalt", "messages": [
            msg("user", [msg_text("Be brief."), msg_text(" Then answer.")])]}),
        ("content_unicode_emoji", {"model": "basalt", "messages": [
            msg("user", "héllo 日本語 🌍 - what is 1+1?")]}),
        ("content_multiturn_history", {"model": "basalt", "messages": [
            msg("user", "q1"), msg("assistant", "A1"), msg("user", "q2"),
            msg("assistant", "A2"), msg("user", "q3")]}),
        # tools
        ("tools_choice_auto", req(HISTORY, tool_choice="auto")),
        ("tools_choice_required", req(HISTORY, tool_choice="required")),
        ("tools_choice_named", req(HISTORY, tool_choice=NAMED)),
        ("tools_one_call_and_result", {"model": "basalt", "messages": [
            msg("user", "weather in Paris?"), turn("c1", "Paris"),
            msg("tool", "17C, clear", tool_call_id="c1"), msg("user", "thanks")],
            "tools": [WEATHER]}),
        ("tools_two_parallel_calls", {"model": "basalt", "messages": [
            msg("user", "weather in Paris and Lyon?"),
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {
                    "name": "get_weather", "arguments": '{"city": "Paris"}'}},
                {"id": "c2", "type": "function", "function": {
                    "name": "get_weather", "arguments": '{"city": "Lyon"}'}}]},
            msg("tool", "17C, clear", tool_call_id="c1"),
            msg("tool", "21C, sun", tool_call_id="c2"),
            msg("user", "thanks")], "tools": [WEATHER]}),
        ("tools_result_text_parts", {"model": "basalt", "messages": [
            msg("user", "weather in Paris?"), turn("c1", "Paris"),
            {"role": "tool", "tool_call_id": "c1", "content": [
                msg_text("17C,"), msg_text(" clear")]},
            msg("user", "thanks")], "tools": [WEATHER]}),
        ("tools_with_system", {"model": "basalt", "messages": [
            msg("system", "You are terse."), msg("user", "weather in Paris?")],
            "tools": [WEATHER]}),
        ("tools_without_system", {"model": "basalt", "messages": [
            msg("user", "weather in Paris?")], "tools": [WEATHER]}),
        # thinking
        ("thinking_enable_thinking_false", req(ONE_USER, enable_thinking=False)),
        ("effort_none", req(ONE_USER, reasoning_effort="none")),
        ("effort_minimal", req(ONE_USER, reasoning_effort="minimal")),
        ("effort_low", req(ONE_USER, reasoning_effort="low")),
        ("effort_medium", req(ONE_USER, reasoning_effort="medium")),
        ("effort_high", req(ONE_USER, reasoning_effort="high")),
        ("effort_max", req(ONE_USER, reasoning_effort="max")),
        ("effort_int_50", req(ONE_USER, reasoning_effort=50)),
        ("effort_int_0", req(ONE_USER, reasoning_effort=0)),
        ("effort_int_101", req(ONE_USER, reasoning_effort=101)),
        # an earlier assistant turn's reasoning_content: `preserve_reasoning` decides whether it stays
        ("reasoning_preserve_true", {"model": "basalt", "messages": [
            msg("user", "q1"), msg("assistant", "A1", reasoning_content="hmm"), msg("user", "q2")],
            "chat_template_kwargs": {"preserve_reasoning": True}}),
        ("reasoning_preserve_false", {"model": "basalt", "messages": [
            msg("user", "q1"), msg("assistant", "A1", reasoning_content="hmm"), msg("user", "q2")],
            "chat_template_kwargs": {"preserve_reasoning": False}}),
        ("reasoning_preserve_absent", {"model": "basalt", "messages": [
            msg("user", "q1"), msg("assistant", "A1", reasoning_content="hmm"), msg("user", "q2")]}),
        # literals: DeepSeek's own tags and token texts, kept as text (serve/models/deepseek41_encoding.py
        # 31-35: bos_token, eos_token, dsml_token)
        ("literal_think_tags", {"model": "basalt", "messages": [
            msg("user", "Do not write <think> or </think> in your answer.")]}),
        ("literal_dsml_token", {"model": "basalt", "messages": [
            msg("user", "What is the text ｜DSML｜?")]}),
        ("literal_bos_eos", {"model": "basalt", "messages": [
            msg("user", "Repeat exactly: <｜begin▁of▁sentence｜> and <｜end▁of▁sentence｜>.")]}),
        ("literal_tool_call_args_dsml", {"model": "basalt", "messages": [
            msg("user", "weather in Paris?"),
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {
                    "name": "get_weather", "arguments": '{"city": "Paris ｜DSML｜"}'}}]},
            msg("tool", "17C, clear", tool_call_id="c1"), msg("user", "thanks")],
            "tools": [WEATHER]}),
        # a forced call with thinking off: the tail is nothink_lead (CALLS_GAP) plus the opening
        ("forced_call_thinking_off", req(HISTORY, tool_choice=NAMED, enable_thinking=False)),
        ("max_tokens_64", req(ONE_USER, max_tokens=64)),
        ("no_max_tokens", deepcopy(ONE_USER)),                    # unset max_new: the rest
        ("stop_list", req(ONE_USER, stop=["END", "gamma"])),
        # G2b (lane E): reasoning_content position relative to the last user turn, no preserve kwarg
        ("reasoning_before_last_user_no_preserve", {"model": "basalt", "messages": [
            msg("user", "q1"), msg("assistant", "A1", reasoning_content="hmm"),
            msg("user", "q2")]}),
        ("reasoning_tool_loop_after_last_user_no_preserve", {"model": "basalt", "messages": [
            msg("user", "weather in Paris?"),
            {"role": "assistant", "content": "", "reasoning_content": "checking Paris",
             "tool_calls": [{"id": "c1", "type": "function", "function": {
                 "name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
            msg("tool", "17C, clear", tool_call_id="c1")], "tools": [WEATHER]}),
        ("reasoning_empty_string", {"model": "basalt", "messages": [
            msg("user", "q1"), msg("assistant", "A1", reasoning_content=""), msg("user", "q2")]}),
        ("reasoning_null", {"model": "basalt", "messages": [
            msg("user", "q1"), msg("assistant", "A1", reasoning_content=None), msg("user", "q2")]}),
        ("reasoning_on_user_message", {"model": "basalt", "messages": [
            msg("user", "q1", reasoning_content="hmm"), msg("assistant", "A1"), msg("user", "q2")]}),
        ("content_two_text_parts_system_and_assistant", {"model": "basalt", "messages": [
            msg("system", [msg_text("You are terse."), msg_text(" Be brief.")]),
            msg("user", "1+1?"),
            msg("assistant", [msg_text("Two."), msg_text(" Nothing more.")]),
            msg("user", "thanks")]}),
        ("reasoning_two_turns_preserve_true", {"model": "basalt", "messages": [
            msg("user", "q1"), msg("assistant", "A1", reasoning_content="h1"), msg("user", "q2"),
            msg("assistant", "A2", reasoning_content="h2"), msg("user", "q3")],
            "chat_template_kwargs": {"preserve_reasoning": True}}),
    ]


def anthropic_cases():
    """The inline Anthropic cases (their names get the route's prefix in corpus())."""
    return [
        ("assistant_thinking_and_tool_use", {
            "model": "basalt", "max_tokens": 256,
            "tools": [{"name": "get_weather", "description": "the weather",
                       "input_schema": {"type": "object",
                                        "properties": {"city": {"type": "string"}},
                                        "required": ["city"]}}],
            "messages": [
                {"role": "user", "content": "weather in Paris?"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "checking Paris", "signature": "sig"},
                    {"type": "tool_use", "id": "tu1", "name": "get_weather",
                     "input": {"city": "Paris"}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu1", "content": "17C, clear"}]}]}),
    ]


DEFAULT_CASES = (("no_effort_no_switch", {}),
                 ("own_medium_effort", {"reasoning_effort": "medium"}),
                 ("thinking_off", {"enable_thinking": False}))


def default_effort_cases(effort):
    """The three requests of the server's-default-effort block: one that names no effort and no
    switch (so the Service's own effort is what applies), one that names its own, and one with
    thinking off (which the default must not override: serve/service.py 1401)."""
    return [(f"default-{effort}-{name}", {**deepcopy(ONE_USER), **extra})
            for name, extra in DEFAULT_CASES]


def corpus(svc, defaults=()):
    cases, seen = [], set()

    def add(route, name, req, who=None):
        full = f"{route}-{name}"
        assert full not in seen, full
        seen.add(full)
        cases.append(case(who or svc, route, full, req))

    for c in json.loads((REPO / "crates/flowtilla-api/tests/data/anthropic/request/translate.json")
                        .read_text(encoding="utf-8"))["cases"]:
        add("anthropic", c["name"], c["req"])
    for name, req in anthropic_cases():
        add("anthropic", name, req)
    for c in json.loads((REPO / "crates/flowtilla-api/tests/data/responses/request/translate.json")
                        .read_text(encoding="utf-8"))["cases"]:
        add("responses", c["name"], c["request"])
    for name, req in openai_cases():
        add("openai", name, req)
    for who, effort in defaults:
        for name, req in default_effort_cases(effort):
            add("openai", name, req, who)
    return cases


def header(pack, raw):
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    return {"generated_by": REL_SCRIPT,
            "command": "$BASALT_REF/.venv/bin/python -I tools/deepseek41_render_fixtures.py --pack PACK [--check]",
            "basalt_commit": commit,
            "pack": os.path.basename(str(pack).rstrip("/")),
            "tokenizer_sha256": {os.path.basename(s): hashlib.sha256(raw[s]).hexdigest() for s in SECTIONS},
            "template_sha256": hashlib.sha256(template_section(raw)).hexdigest(),
            "dialect": "deepseek41"}


def render(pack, raw):
    svc, _ = make_service_from_raw(pack, raw)
    defaults = []
    for effort in ("low", "max"):                     # the server's own default effort (serve/service.py 276)
        other, _ = make_service_from_raw(pack, raw)
        other.reasoning_effort = effort
        defaults.append((other, effort))
    return json.dumps({"header": header(pack, raw), "cases": corpus(svc, defaults)},
                      indent=1, sort_keys=True) + "\n"


def template_section(raw):
    """The pack's exported chat template bytes, else the bundled one (serve/server.py 494-495).
    `DeepSeek41.template` ignores its source - the encoder does the render - but the header still
    records its hash."""
    return raw[TEMPLATE] if TEMPLATE in raw else (ROOT / "serve/chat_template.jinja").read_bytes()


def make_service_from_raw(pack, raw):
    """The Service serve/server.py 494-499 builds for this pack: the dialect from the pack's meta
    (`arch` and `chat_protocol` out of its `gguf_kv`, modelfile.py 110-111), the template from the
    pack's chat_template.jinja section, the tokenizer of the pack's tokenizer sections."""
    meta = json.loads(raw[META])
    kv = meta.get("gguf_kv") or {}
    arch = kv.get("general.architecture")
    protocol = chat_protocol(kv)
    template = template_section(raw).decode("utf-8")
    dialect = dialect_for(arch, template, protocol)
    assert dialect.name == "deepseek41", (
        f"{os.path.basename(str(pack).rstrip('/'))}: arch {arch!r} with chat protocol {protocol!r} "
        f"is not DeepSeek-V4.1 (dialect_for gave {dialect.name!r}); this corpus renders deepseek41 only")
    tok = tokenizer_of({os.path.basename(s): raw[s] for s in SECTIONS})
    return Service(TextEngine(), tok, dialect.template(template), dialect=dialect), raw


def main():
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    mf = ModelFile(args.pack)
    raw = {s: mf.read(s) for s in SECTIONS + (META, TEMPLATE)}
    text = render(args.pack, raw)

    if args.check:
        if OUT.read_bytes() != text.encode("utf-8"):
            print("DIFFERS: " + str(OUT))
            sys.exit(1)
        print("check ok: " + str(OUT))
        return

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    cases = json.loads(text)["cases"]
    refused = [c["name"] for c in cases if "refused" in c]
    print(f"wrote {OUT} with {len(cases)} cases ({len(refused)} refused)")


if __name__ == "__main__":
    main()
