#!/usr/bin/env python3
"""Golden fixtures: Python's chat render for the LD/LC request corpora (lane E, LE4a).

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the basalt @ 0db0a4faa checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one. The model pack is passed with `--pack` and never copied
into the repo (the header stores its base name and the tokenizer sections' hashes).

Usage:
    $BASALT_REF/.venv/bin/python -I tools/le4_fixtures.py --pack PACK [--check]

`--check` regenerates in memory and compares byte for byte with the file (exit 1 on a
difference); regenerate, never edit by hand.

Writes crates/flowtilla-engine/tests/data/basalt_le4/render_corpus.json:

    {"header": {generated_by, command, basalt_commit, pack, tokenizer_sha256}, "cases": [...]}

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

then `Service.prepare`'s TEXT path for the Qwen4 dialect (serve/service.py 1472-1505):
`thinking_kwargs` (1397-1405), `render_text` (1368-1381 - Qwen4Template.render_spans,
serve/models/qwen4.py 33-58), `tail`: the dialect's no-think lead text plus the forced opening
when thinking is off (serve/service.py 1491), an unset max_new settled to `ctx - CTX_SLACK`
(serve/prompt.py 13: CTX_SLACK = 8) and
`clip = unset or fit_max_tokens` (1497-1502) - over the pack's tokenizer
(`serve.server.tokenizer_of`, serve/server.py 354-366, of the pack's tokenizer sections), the
Qwen4 dialect and template (serve/models/qwen4.py 109-131), a `Service` with `vision=None` and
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
(`Service.thinking_on`, serve/service.py 1383-1389; Qwen4 has no `none_effort` level of its
own, so an off ask is off). A case Python refuses records {"refused": "<the exception text>"}
instead: the routes and prepare all raise ValueError (or the ValueError subclass
`ResponsesError` / `TemplateRequestError` / `ImageRefused`), the first refusal is the case's,
as in the LD fixtures' `step`.

What is stubbed, and why: the engine (nothing runs; only `takes_text` and `max_context` are
read on the text path) and `vision=None` - a Service without `--vision` refuses an image or
video request before rendering (serve/service.py 1441-1458, 1507-1515), so every request the
LD corpora built around image/video/document sources lands as a `refused` case here. The
handler checks between the translation and prepare (`checked_sampling`, grammar, logprobs,
stop) are not the translation and not run: the fixture records what the route gives `prepare`
and what `prepare` renders.

Inline OpenAI cases: a system/user/assistant-with-a-call/tool history with tools; tool_choice
auto, named and required; thinking off through `enable_thinking: false` and through
`reasoning_effort` none / low / high; a thinking-off forced call (the case whose tail is the
opening); a `max_tokens` and an unset one; a `stop` list.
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
        f"tools/le4_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the basalt @ 0db0a4faa checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/le4_fixtures.py --pack PACK"
    )
ROOT = Path(os.environ[REFERENCE])
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import serve.api.responses as responses_api
from serve.frontend import anthropic_to_messages, forced_call, openai_to_messages
from serve.handler import _checked_max_tokens
from serve.models.qwen4 import Qwen4
from serve.server import tokenizer_of
from serve.service import Service
from tools.model_file import ModelFile

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-engine/tests/data/basalt_le4/render_corpus.json"
REL_SCRIPT = "tools/le4_fixtures.py"

SECTIONS = ("tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json",
            "tokenizer/tokenizer.json")   # what serve/server.py 354-366 `tokenizer_of` reads
MAX_CONTEXT = 262144                      # the stand-in engine's context


class TextEngine:
    """The smallest engine that keeps `Service._prepare` on the text path: `takes_text` is what
    it reads (serve/service.py 1522) and `max_context` is the ctx of `_prepare_text` (1492)."""

    takes_text = True
    max_context = MAX_CONTEXT


def make_service(pack):
    mf = ModelFile(pack)
    tok = tokenizer_of({os.path.basename(s): mf.read(s) for s in SECTIONS})
    dialect = Qwen4()
    return Service(TextEngine(), tok, dialect.template(""), dialect=dialect), {s: mf.read(s) for s in SECTIONS}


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

    return [
        ("plain_user_no_max", deepcopy(ONE_USER)),                     # unset max_new: the rest
        ("history_with_tool_turn", deepcopy(HISTORY)),
        ("tool_choice_auto", req(HISTORY, tool_choice="auto")),
        ("tool_choice_named", req(HISTORY, tool_choice=NAMED)),
        ("tool_choice_required", req(HISTORY, tool_choice="required")),
        ("thinking_off_enable_thinking", req(ONE_USER, enable_thinking=False)),
        ("thinking_off_forced_call", req(HISTORY, tool_choice=NAMED, enable_thinking=False)),
        ("effort_none", req(ONE_USER, reasoning_effort="none")),
        ("effort_low", req(ONE_USER, reasoning_effort="low")),
        ("effort_high", req(ONE_USER, reasoning_effort="high")),
        ("effort_int", req(ONE_USER, reasoning_effort=7)),   # a number: Python's int, which Qwen4 refuses (qwen4.py 131-132)
        # effort_kwargs (serve/frontend.py 115-127): `or` drops a number 0; key = str(value).strip().lower();
        # a digit run 1..100 is an int (the dialect refuses it, qwen4.py 131-132); any other value not in EFFORT
        # is effort_kwargs' own refusal with the value's repr
        ("effort_zero_number", req(ONE_USER, reasoning_effort=0)),
        ("effort_zero_string", req(ONE_USER, reasoning_effort="0")),
        ("effort_101_number", req(ONE_USER, reasoning_effort=101)),
        ("effort_101_string", req(ONE_USER, reasoning_effort="101")),
        ("effort_100_number", req(ONE_USER, reasoning_effort=100)),
        ("effort_padded_high", req(ONE_USER, reasoning_effort="  HIGH ")),
        ("effort_padded_digits", req(ONE_USER, reasoning_effort=" 50 ")),
        ("effort_leading_zeros", req(ONE_USER, reasoning_effort="007")),
        ("effort_plus_sign", req(ONE_USER, reasoning_effort="+5")),
        ("max_tokens_64", req(ONE_USER, max_tokens=64)),
        ("stop_list", req(ONE_USER, stop=["END", "gamma"])),
        # a user turn of two text parts: the Qwen4 encoder renders each part as its own segment
        ("content_text_parts", {"model": "basalt", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Be brief."}, {"type": "text", "text": " Then answer."}]}]}),
        # an earlier assistant turn's reasoning_content: Python keeps it (serve/frontend.py 690-695)
        ("assistant_reasoning_content", {"model": "basalt", "messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "A1", "reasoning_content": "hmm"},
            {"role": "user", "content": "q2"}]}),
        # an empty reasoning_content renders exactly like none (checked on the reference)
        ("assistant_reasoning_content_empty", {"model": "basalt", "messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "A1", "reasoning_content": ""},
            {"role": "user", "content": "q2"}]}),
        # a system turn of two text parts: two segments, touching plain spans
        ("system_text_parts", {"model": "basalt", "messages": [
            {"role": "system", "content": [
                {"type": "text", "text": "Be brief."}, {"type": "text", "text": " Then answer."}]},
            {"role": "user", "content": "u"}]}),
        # an assistant turn of two text parts
        ("assistant_text_parts", {"model": "basalt", "messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": [{"type": "text", "text": "A"}, {"type": "text", "text": "1"}]},
            {"role": "user", "content": "q2"}]}),
        # a user turn's reasoning_content: Python keeps it on any role (serve/frontend.py 690-695)
        ("user_reasoning_content", {"model": "basalt", "messages": [
            {"role": "user", "content": "q1", "reasoning_content": "mine"}]}),
        # chat_template_kwargs.preserve_reasoning (serve/frontend.py 155-161, 743)
        ("preserve_reasoning_false", {"model": "basalt", "chat_template_kwargs": {"preserve_reasoning": False}, "messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "A1", "reasoning_content": "hmm"},
            {"role": "user", "content": "q2"}]}),
        ("preserve_reasoning_true", {"model": "basalt", "chat_template_kwargs": {"preserve_reasoning": True}, "messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "A1", "reasoning_content": "hmm"},
            {"role": "user", "content": "q2"}]}),
        ("preserve_reasoning_not_a_bool", {"model": "basalt", "chat_template_kwargs": {"preserve_reasoning": "yes"}, "messages": [
            {"role": "user", "content": "q1"}]}),
        ("preserve_reasoning_false_tool_loop", {"model": "basalt", "chat_template_kwargs": {"preserve_reasoning": False}, "tools": [WEATHER], "messages": [
            {"role": "user", "content": "weather in Paris?"},
            {"role": "assistant", "content": "", "reasoning_content": "checking", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "17C, clear"}]}),
    ]


def corpus(svc):
    cases, seen = [], set()

    def add(route, name, req):
        full = f"{route}-{name}"
        assert full not in seen, full
        seen.add(full)
        cases.append(case(svc, route, full, req))

    for c in json.loads((REPO / "crates/flowtilla-api/tests/data/anthropic/request/translate.json")
                        .read_text(encoding="utf-8"))["cases"]:
        add("anthropic", c["name"], c["req"])
    for c in json.loads((REPO / "crates/flowtilla-api/tests/data/responses/request/translate.json")
                        .read_text(encoding="utf-8"))["cases"]:
        add("responses", c["name"], c["request"])
    for name, req in openai_cases():
        add("openai", name, req)
    return cases


def header(pack, raw):
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    return {"generated_by": REL_SCRIPT,
            "command": "$BASALT_REF/.venv/bin/python -I tools/le4_fixtures.py --pack PACK [--check]",
            "basalt_commit": commit,
            "pack": os.path.basename(str(pack).rstrip("/")),
            "tokenizer_sha256": {os.path.basename(s): hashlib.sha256(raw[s]).hexdigest() for s in SECTIONS}}


def render(pack, raw):
    svc, _ = make_service_from_raw(pack, raw)
    return json.dumps({"header": header(pack, raw), "cases": corpus(svc)}, indent=1, sort_keys=True) + "\n"


def make_service_from_raw(pack, raw):
    tok = tokenizer_of({os.path.basename(s): raw[s] for s in SECTIONS})
    dialect = Qwen4()
    return Service(TextEngine(), tok, dialect.template(""), dialect=dialect), raw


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
    raw = {s: mf.read(s) for s in SECTIONS}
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
