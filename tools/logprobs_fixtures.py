#!/usr/bin/env python3
"""Golden fixtures for logprobs end to end (lane P3-logprobs).

The Python reference tree is taken from the environment: `$BASALT_REF`, which must be set (no default - a wrong
tree would quietly write wrong goldens).

Usage:
    export BASALT_REF=/path/to/basalt
    $BASALT_REF/.venv/bin/python -I tools/logprobs_fixtures.py [--check]

Writes, every value the Python's own output:

  crates/flowtilla-engine/tests/data/logprobs/channels.json
      {"entries": [...], "traces": [...]}
      `entries`: `serve.api.logprobs.entry(tok, t)` for a fake tokenizer: `vocab` maps an id to its bytes (as a list
      of ints); `with_bytes` true is a tokenizer that has `token_bytes`, false one that only decodes
      (`decode(errors="replace")`). Each case is (id, lp, alts) and `expected` is `json.dumps(entry)`.
      `parts`: `logprobs_part(content, reasoning, tools)` (logprobs.py 66-73) over `entry()` dicts, `tools` keyed
      by the call index as a string; `expected` is its json.dumps.
      `traces`: `serve.api.logprobs.Channels` fed token by token as `Service.run` feeds it (service.py 2017-2021,
      2231-2233, 2370-2374): each step is {"entry": <token text or null>, "state0", "state1", "events":
      [[kind, text], ...]} and `out` is what `Channels.token` returned, as [[channel, token, index], ...]; the
      trace ends with `stop_hit` (service.py 2371-2372 clears `pending` first) and `Channels.finish(finish_events)`
      whose return is `finish_out`. The entry dicts are `lp(text)` (logprob -0.5, bytes of the text, no
      alternatives): `Channels` reads only `entry["token"]`.

  crates/flowtilla-engine/tests/data/logprobs/service.json
      The REAL `Service.run` (ByteTokenizer, serve/chat_template.jinja: the Qwen dialect the Rust sink tests use,
      crates/flowtilla-engine/tests/data/shaping_le1/sink_units.rs) over a mock engine that yields each scripted id
      as a `logprobs.Token` carrying the P line `(-0.25, [((t + j) % 256, -0.25 - 2 * j) for j in range(top)])`
      (j = 0 is the pick itself), or as a plain int for the indices in `plain` (process.py's `token()` for a P line
      that names another id) and for every id when the request asks no logprobs. A case is {"name", "script",
      "ids" (the scripted ids, the end token last), "thinking", "max_new", "sampling", "tools" (null or the LA7
      tools), "stream_tools", "plain", "top", "items"}: `items` is every `logprobs` and `event` item Service.run
      yielded, in order, each tagged with `k`, the index of the engine token it came with (null: after the
      engine's last token, the finish), as {"k", "kind": "logprobs", "channel", "index", "entry": <json.dumps>}
      or {"k", "kind": "event", "event": <kind>, "text"}; then `done` (finish and completion_tokens).

  crates/flowtilla-server/tests/data/logprobs/chat.json
      `serve.api.openai.openai_chunks` over a scripted `Service.run`, then `openai_collect` of those chunks.

  crates/flowtilla-api/tests/data/logprobs/anthropic.json
      `serve.api.anthropic.anthropic_events`, then `anthropic_collect`.

  crates/flowtilla-api/tests/data/logprobs/responses.json
      `serve.api.responses.Assembler` (`logprob` + `feed` + `finish`), then `collect`.

A writer case scripts its run as `tokens`, one entry per generated token, each {"lp": [[channel, index, entry],
...], "steps": [...]}: the token's ("logprobs", ...) items first, then its events, as Service.run yields them
(service.py 2017-2025). `steps` use the LD4 vocabulary (tools/ld4_fixtures.py): ["reasoning", text, null],
["content", text, null], ["tool_start", "", {"id", "name"}], ["tool_args", text, {"id"}],
["tool_call", "", {"id", "name", "arguments"}]. Within one token the steps come reasoning, content, then tools,
the order the Rust `Delta` joins them in. `deltas` is the same run as the Rust engine `Delta`s, one per token:
`content`, `reasoning`, `tool_calls` as LD4 builds them, plus `lp`: the token's entries, each
{"channel": "reasoning"|"content"|"tool", "index": <call index or null>, "entry": <entry>}. The last token may be
the finish's (`final: true`): Channels.finish's entries ride the `SinkEnd` delta.
The outputs are the Python's `json.dumps(x, ensure_ascii=False)` texts.
"""

import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace
import importlib.util as _pin_importlib
sys.dont_write_bytecode = True
_pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
_pin_mod = _pin_importlib.module_from_spec(_pin_spec)
_pin_spec.loader.exec_module(_pin_mod)
_pin_mod.require_pin(__file__)

ROOT = Path(os.environ["BASALT_REF"])
sys.path.insert(0, str(ROOT))

from serve.api import logprobs                              # noqa: E402
from serve.api import responses as responses_api            # noqa: E402
from serve.api.anthropic import anthropic_collect, anthropic_events   # noqa: E402
from serve.api.openai import openai_chunks, openai_collect  # noqa: E402
from serve.frontend import Event, ToolCall                  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
OUT_CHANNELS = HERE / "crates/flowtilla-engine/tests/data/logprobs/channels.json"
OUT_CHAT = HERE / "crates/flowtilla-server/tests/data/logprobs/chat.json"
OUT_ANTHROPIC = HERE / "crates/flowtilla-api/tests/data/logprobs/anthropic.json"
OUT_RESPONSES = HERE / "crates/flowtilla-api/tests/data/logprobs/responses.json"
OUT_SERVICE = HERE / "crates/flowtilla-engine/tests/data/logprobs/service.json"


def dumps(x) -> str:
    return json.dumps(x, ensure_ascii=False)


# ------------------------------------------------------------------------------------------------ entry
VOCAB = {
    1: b"Hi", 2: b" there", 3: b"\n\n", 4: "é".encode(), 5: b"\xe2\x82", 6: b"\xac", 7: b"<think>",
    8: b"</think>", 9: b"\xff", 10: "日本".encode(), 11: b"", 12: b"\"q\"\\",
}


class BytesTok:
    def token_bytes(self, tid):
        return VOCAB[tid]


class DecodeTok:
    def decode(self, ids):
        return b"".join(VOCAB[i] for i in ids).decode("utf-8", errors="replace")


ENTRY_CASES = [
    (1, -0.5, []),
    (2, -0.0, [(2, -0.0), (1, -3.25)]),
    (3, -1.5e-05, [(3, -1.5e-05), (4, -12.345678901234567), (5, -100.0)]),
    (4, -2.0, [(4, -2.0)]),
    (5, -0.693147, [(6, -1e-10), (9, -1e+16)]),
    (6, -7.0, []),
    (9, -0.1, [(9, -0.1), (10, -0.2), (11, -0.30000000000000004)]),
    (10, -1e-07, [(12, -5e-324)]),
    (12, -1.0, [(7, -1.0), (8, -2.5)]),
    (11, 0.0, []),
]


def parts() -> list:
    """`logprobs_part` (logprobs.py 66-73) over entries made by `entry()`: `content`, `reasoning` and `tools`
    ({index: [entries]}, keys as strings) as given, `expected` its json.dumps."""
    tok = BytesTok()

    def mk(tid, lp, alts=()):
        t = logprobs.Token(tid)
        t.lp = (lp, list(alts))
        return logprobs.entry(tok, t)

    a, b, c = mk(1, -0.5, [(1, -0.5), (2, -1.5e-05)]), mk(4, -0.0), mk(12, -12.345678901234567, [(9, -1e+16)])
    cases = [([], [], {}), ([a], [], {}), ([a, b], [c], {}), ([], [], {1: [b], 0: [a, c]}), ([c], [a], {2: [b]})]
    return [{"content": co, "reasoning": re, "tools": {str(k): v for k, v in to.items()},
             "expected": dumps(logprobs.logprobs_part(co, re, to))} for co, re, to in cases]


def entries() -> list:
    out = []
    for with_bytes, tok in ((True, BytesTok()), (False, DecodeTok())):
        for tid, lp, alts in ENTRY_CASES:
            t = logprobs.Token(tid)
            t.lp = (lp, alts)
            out.append({"with_bytes": with_bytes, "id": tid, "lp": lp, "alts": [list(a) for a in alts],
                        "expected": dumps(logprobs.entry(tok, t))})
    return out


# ------------------------------------------------------------------------------------------------ Channels
def lp(token, value=-0.5):
    return {"token": token, "logprob": value, "bytes": list(token.encode()), "top_logprobs": []}


def ev(kind, text=""):
    if kind in ("tool_start", "tool_args", "tool_call"):
        return Event(kind, text, ToolCall("f", {}, "c"))
    return Event(kind, text)


def trace(name, thinking, steps, finish_events=(), stop_hit=False) -> dict:
    """Run Channels over `steps` [(entry text or None, state0, state1, [(kind, text), ...]), ...]."""
    c = logprobs.Channels(thinking)
    out_steps = []
    for entry, s0, s1, evs in steps:
        got = c.token(None if entry is None else lp(entry), s0, s1, [ev(k, t) for k, t in evs])
        out_steps.append({"entry": entry, "state0": s0, "state1": s1, "events": [list(e) for e in evs],
                          "out": [[ch, e["token"], i] for ch, e, i in got]})
    if stop_hit:
        c.pending.clear()
    fin = c.finish([ev(k, t) for k, t in finish_events])
    return {"name": name, "thinking": thinking, "steps": out_steps, "stop_hit": stop_hit,
            "finish_events": [list(e) for e in finish_events],
            "finish_out": [[ch, e["token"], i] for ch, e, i in fin]}


R, C, K, B, H = "reasoning", "content", "call", "between", "header"
L = "literal_call"

HAND_TRACES = [
    trace("thinking_answer_and_held_tokens", True, [
        ("Let", R, R, [("reasoning", "Let")]), ("</th", R, R, []), ("ink>", R, C, []), ("\n\n", C, C, []),
        ("Hi", C, C, [("content", "Hi")])]),
    trace("held_reasoning_text_goes_with_the_close", True, [
        ("\n", R, R, []), ("</think>", R, C, [("reasoning", "\n")])]),
    trace("calls_and_their_markup", False, [
        ("\n\n", C, C, []), ("<calls>", C, K, []), ("<invoke read>", K, K, [("tool_start", "")]),
        ("</invoke>", K, K, [("tool_call", "")]), ("<invoke bash>", K, K, []), ("</invoke>", K, K, [("tool_call", "")]),
        ("</calls>", K, C, [])]),
    trace("written_by_the_server", True, [("hm", R, R, []), (None, R, C, [("reasoning", "hm")])]),
    trace("finish_after_unclosed_tool_start", False, [
        ("<call", K, K, [("tool_start", "")]), ("arg", K, K, [])]),
    trace("finish_second_call_cut_off", False, [
        ("<a", K, K, [("tool_start", "")]), ("/>", K, K, [("tool_call", "")]), ("<b", K, K, [("tool_start", "")]),
        ("tail", K, K, [])]),
    trace("blocks_dialect_frames", True, [
        ("<|message_model|>", B, B, []), ("<|content_thinking|>", B, R, []), ("hm", R, R, [("reasoning", "hm")]),
        ("<|end_message|>", R, B, []), ("<|message_model|>", B, B, []), ("<|content_text|>", B, C, []),
        ("ok", C, C, [("content", "ok")]), ("<|end_", C, C, []), ("message|>", C, B, [])]),
    trace("between_frame_then_text", False, [
        ("name", B, B, []), ("x", B, B, [("content", "x")]), ("y", B, C, [("content", "y")])]),
    trace("content_close_drops_split_tag", False, [
        ("Hi", C, C, [("content", "Hi")]), (" ", C, C, []), ("<|end", C, C, []), ("_message|>", C, B, [])]),
    trace("content_close_keeps_text_before_tag", False, [
        ("a", C, C, [("content", "a")]), (" ", C, C, []), ("x<", C, C, []), ("|end|>", C, B, [])]),
    trace("content_close_with_tag_entry", False, [
        ("a", C, C, [("content", "a")]), ("b", C, C, []), ("<end>", C, B, [])]),
    trace("stop_hit_clears_pending", False, [
        ("Hi", C, C, [("content", "Hi")]), ("ST", C, C, [])], stop_hit=True),
    trace("finish_events_flush", True, [
        ("think", R, R, [("reasoning", "think")]), ("</think>", R, C, []), (" ", C, C, []), ("tail", C, C, [])],
        finish_events=[("content", "tail")]),
    trace("finish_with_frame", False, [("hdr", B, B, [])], finish_events=[("content", "z")]),
    trace("finish_no_events_content", False, [("a", C, C, [("content", "a")]), ("b", C, C, [])]),
    trace("header_state", False, [
        ("<|start|>", H, H, []), ("assistant", H, H, []), ("<|message|>", H, C, []), ("Hi", C, C, [("content", "Hi")])]),
    trace("thinking_blank_strip_only_first_answer", True, [
        ("x", R, R, [("reasoning", "x")]), ("</think>", R, C, []), ("\n", C, C, []), (" ", C, C, []),
        ("A", C, C, [("content", "A")]), (" ", C, C, []), ("B", C, C, [("content", " B")])]),
    trace("no_thinking_keeps_leading_blank", False, [("\n", C, C, []), ("A", C, C, [("content", "A")])]),
    trace("multiple_shows_first_kind_wins", True, [
        ("x", R, R, []), ("y", R, C, [("reasoning", "x"), ("content", "y")])]),
    trace("tool_call_counts_after_flush", False, [
        ("<c1>", K, K, [("tool_call", ""), ("tool_call", "")]), ("<c3>", K, K, [("tool_start", "")])]),
    trace("empty_text_events_do_not_show", False, [
        ("a", C, C, [("content", "")]), ("b", C, C, [("content", "ab")])]),
    trace("tool_args_with_text_shows", False, [
        ("<s>", K, K, [("tool_start", "")]), ("{", K, K, [("tool_args", "{")]), ("}", K, K, [("tool_args", "}")]),
        ("</s>", K, K, [("tool_call", "")]), ("\n", K, C, [])]),
    trace("literal_call_close_drops_split_tag", False, [
        ("x", L, L, [("content", "x")]), (" ", L, L, []), ("<|end", L, L, []), ("_message|>", L, B, [])]),
]

FUZZ_ENTRIES = ["a", "Hi", " ", "\n\n", "<", "</th", "ink>", "<|end_message|>", "<|content_text|>",
                "<|content_thinking|>", "<|message_model|>", "<|content_model_end_sampling|>", "x<y", "<b>", None]
FUZZ_STATES = [R, C, K, B, H]
FUZZ_EVENTS = [("reasoning", "r"), ("reasoning", ""), ("content", "c"), ("content", ""), ("tool_start", ""),
               ("tool_args", "{"), ("tool_args", ""), ("tool_call", "")]


def fuzz_traces(n: int) -> list:
    rng = random.Random(20261224)
    out = []
    for k in range(n):
        thinking = rng.random() < 0.5
        state = rng.choice(FUZZ_STATES)
        steps = []
        for _ in range(rng.randint(1, 14)):
            nxt = state if rng.random() < 0.6 else rng.choice(FUZZ_STATES)
            evs = [rng.choice(FUZZ_EVENTS) for _ in range(rng.choice((0, 0, 0, 1, 1, 2)))]
            steps.append((rng.choice(FUZZ_ENTRIES), state, nxt, evs))
            state = nxt
        fin = [rng.choice(FUZZ_EVENTS) for _ in range(rng.choice((0, 0, 1, 2)))]
        out.append(trace(f"fuzz_{k:03d}", thinking, steps, fin, stop_hit=rng.random() < 0.15))
    return out


# ------------------------------------------------------------------------------------------------ Service.run
LA7_TOOLS = [
    {"type": "function", "function": {"name": "search", "description": "search the web",
                                      "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "done", "parameters": {"type": "object", "properties": {}}}},
]
GT = ">"
CALL = "<tool_call>\n<function=search>\n<parameter=q>\n2+2\n</parameter" + GT + "\n</function" + GT + "\n</tool_call" + GT

SERVICE_CASES = [
    {"name": "plain_top3", "script": "ok, done.", "thinking": False, "max_new": 64, "sampling": {}, "top": 3},
    {"name": "not_asked", "script": "ok, done.", "thinking": False, "max_new": 64, "sampling": {}, "top": None},
    {"name": "thinking_then_answer", "script": "hmm, ok\n</think>\n\nok, done.", "thinking": True, "max_new": 64,
     "sampling": {}, "top": 0},
    {"name": "stop_string", "script": "ok, done.", "thinking": False, "max_new": 64, "sampling": {"stop": [" done"]},
     "top": 0},
    {"name": "plain_mismatched_lines", "script": "ok, done.", "thinking": False, "max_new": 64, "sampling": {},
     "top": 1, "plain": [1, 4]},
    {"name": "cut_by_max_new", "script": "hmm, a long thought here", "thinking": True, "max_new": 6, "sampling": {},
     "top": 0},
    {"name": "tool_call_streamed", "script": "Let me check.\n" + CALL, "thinking": False, "max_new": 128,
     "sampling": {}, "top": 0, "tools": True, "stream_tools": True},
    {"name": "tool_call_whole", "script": CALL, "thinking": False, "max_new": 128, "sampling": {}, "top": 2,
     "tools": True, "stream_tools": False},
    {"name": "multibyte_answer", "script": "café 日本", "thinking": False, "max_new": 64, "sampling": {}, "top": 1},
]


def service_goldens() -> dict:
    from serve.engine.mock import MockEngine
    from serve.frontend import ChatTemplate
    from serve.service import Service
    from serve.util.text import ByteTokenizer

    class LpEngine(MockEngine):
        def __init__(self, tok, script, plain):
            super().__init__(tok, script)
            self.plain, self.k = set(plain), None

        def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
            top = (sampling or {}).get(logprobs.REQUEST_KEY)
            for i, t in enumerate(self.script[:max_new]):
                self.k = i
                if top is None or i in self.plain:
                    yield t
                    continue
                tk = logprobs.Token(t)
                tk.lp = (-0.25, [((t + j) % 256, -0.25 - 2 * j) for j in range(top)])
                yield tk
            self.k = None

    tok = ByteTokenizer()
    tmpl = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
    out = []
    for case in SERVICE_CASES:
        engine = LpEngine(tok, case["script"], case.get("plain", []))
        svc = Service(engine, tok, tmpl)
        sampling = dict(case["sampling"])
        if case["top"] is not None:
            sampling[logprobs.REQUEST_KEY] = case["top"]
        tools = list(LA7_TOOLS) if case.get("tools") else None
        items, done = [], None
        for kind, x in svc.run(tok.encode("hi"), case["thinking"], tools, case["max_new"], sampling,
                               __import__("threading").Event(), stream_tools=case.get("stream_tools", True)):
            if kind == "logprobs":
                ch, e, i = x
                items.append({"k": engine.k, "kind": "logprobs", "channel": ch, "index": i, "entry": dumps(e)})
            elif kind == "event":
                items.append({"k": engine.k, "kind": "event", "event": x.kind, "text": x.text})
            elif kind == "done":
                done = {"finish": x["finish"], "completion_tokens": x["completion_tokens"]}
        out.append({"name": case["name"], "script": case["script"], "ids": list(engine.script),
                    "thinking": case["thinking"], "max_new": case["max_new"], "sampling": case["sampling"],
                    "tools": tools is not None, "stream_tools": case.get("stream_tools", True),
                    "plain": case.get("plain", []), "top": case["top"], "items": items, "done": done})
    return {"cases": out}


# ------------------------------------------------------------------------------------------------ writers
def step_events(steps):
    evs = []
    for s in steps:
        kind, text, call = s
        if kind in ("reasoning", "content"):
            evs.append(Event(kind, text))
        elif kind == "tool_start":
            evs.append(Event("tool_start", "", ToolCall(call["name"], {}, call["id"])))
        elif kind == "tool_args":
            evs.append(Event("tool_args", text, ToolCall("", {}, call["id"])))
        elif kind == "tool_call":
            evs.append(Event("tool_call", "", ToolCall(call["name"], call["arguments"], call["id"])))
        else:
            raise AssertionError(kind)
    return evs


def deltas_of(tokens):
    """The Rust Delta per token (LD4's mapping, joined per token), with the token's entries as `lp`."""
    out, announced = [], {}
    for tok in tokens:
        d = {"content": "", "reasoning": "", "tool_calls": [],
             "lp": [{"channel": ch, "index": i, "entry": e} for ch, i, e in tok["lp"]]}
        for kind, text, call in tok["steps"]:
            if kind == "reasoning":
                d["reasoning"] += text
            elif kind == "content":
                d["content"] += text
            elif kind == "tool_start":
                announced[call["id"]] = len(announced)
                d["tool_calls"].append({"index": announced[call["id"]], "id": call["id"], "name": call["name"],
                                        "arguments": ""})
            elif kind == "tool_args":
                d["tool_calls"].append({"index": announced[call["id"]], "id": None, "name": None, "arguments": text})
            elif kind == "tool_call" and call["id"] not in announced:
                announced[call["id"]] = len(announced)
                d["tool_calls"].append({"index": announced[call["id"]], "id": call["id"], "name": call["name"],
                                        "arguments": dumps(call["arguments"])})
        if tok.get("final"):
            d["final"] = True
        out.append(d)
    return out


class ScriptedService:
    model = "basalt"

    def __init__(self, tokens, done):
        self.tokens, self.done = tokens, done

    def prompt_progress(self, _n):
        return None

    def run(self, *a, **kw):
        for tok in self.tokens:
            for ch, i, e in tok["lp"]:
                yield "logprobs", (ch, e, i)
            for e in step_events(tok["steps"]):
                yield "event", e
        yield "done", dict(self.done)


def E(text, value=-0.5, top=()):
    """An entry as logprobs.entry writes it (the writers never look inside)."""
    return {"token": text, "logprob": value, "bytes": list(text.encode()),
            "top_logprobs": [{"token": t, "logprob": v, "bytes": list(t.encode())} for t, v in top]}


READ = {"id": "call_a", "name": "read", "arguments": {"path": "x"}}
BASH = {"id": "call_b", "name": "bash", "arguments": {"cmd": "ls"}}

WRITER_CASES = [
    {"name": "answer_only", "thinking": False, "done": {"finish": "stop", "completion_tokens": 2},
     "tokens": [{"lp": [["content", None, E("Hi", -0.25, [("Hi", -0.25), ("Hey", -1.5e-05)])]],
                 "steps": [["content", "Hi", None]]},
                {"lp": [["content", None, E(" thére", -2.0)]], "steps": [["content", " thére", None]]}]},
    {"name": "think_answer_two_calls", "thinking": True, "done": {"finish": "stop", "completion_tokens": 6},
     "tokens": [{"lp": [["reasoning", None, E("hm")]], "steps": [["reasoning", "hm", None]]},
                {"lp": [["content", None, E("Hi")]], "steps": [["content", "Hi", None]]},
                {"lp": [["tool", 0, E("<call")]], "steps": []},
                {"lp": [["tool", 0, E(">", -2.0)]], "steps": [["tool_call", "", READ]]},
                {"lp": [["tool", 1, E("<call")]], "steps": [["tool_call", "", BASH]]}]},
    {"name": "held_tokens_then_text", "thinking": False, "done": {"finish": "stop", "completion_tokens": 3},
     "tokens": [{"lp": [], "steps": []},
                {"lp": [["content", None, E("a")], ["content", None, E("b")]], "steps": [["content", "ab", None]]},
                {"lp": [], "steps": [["content", "c", None]]}]},
    {"name": "residual_at_finish", "thinking": True, "done": {"finish": "length", "completion_tokens": 4},
     "tokens": [{"lp": [["reasoning", None, E("r1")]], "steps": [["reasoning", "r1", None]]},
                {"lp": [["content", None, E("c1")]], "steps": [["content", "c1", None]]},
                {"lp": [["reasoning", None, E("r2")], ["content", None, E("c2")]], "steps": [], "final": True}]},
    {"name": "streamed_call", "thinking": False, "stream": True, "done": {"finish": "stop", "completion_tokens": 5},
     "tokens": [{"lp": [["tool", 0, E("<s>")]], "steps": [["tool_start", "", {"id": "call_a", "name": "read"}]]},
                {"lp": [["tool", 0, E("{")]], "steps": [["tool_args", "{\"path\": \"x\"}", {"id": "call_a"}]]},
                {"lp": [["tool", 0, E("}")]], "steps": [["tool_call", "", READ]]},
                {"lp": [["tool", 0, E("</s>")]], "steps": [], "final": True}]},
    {"name": "reasoning_then_content_same_token", "thinking": True,
     "done": {"finish": "stop", "completion_tokens": 2},
     "tokens": [{"lp": [["reasoning", None, E("x")]], "steps": [["reasoning", "x", None], ["content", "y", None]]},
                {"lp": [["content", None, E("z")]], "steps": [["content", "z", None]]}]},
    {"name": "no_tokens", "thinking": False, "done": {"finish": "stop", "completion_tokens": 0}, "tokens": []},
]


def chat_case(case, want):
    req = {"stream": case.get("stream", False)}
    if want:
        req[logprobs.REQUEST_KEY] = 0
    svc = ScriptedService(case["tokens"], case["done"])
    chunks = list(openai_chunks(svc, req, [1, 2, 3], case["thinking"], [], 64, None,
                                live=SimpleNamespace(id="chatcmpl-test")))
    chunks = [c for c in chunks if c is not None]
    for c in chunks:
        c["created"] = 0
    return {"chunks": [dumps(c) for c in chunks], "collect": dumps(openai_collect(chunks))}


def anthropic_case(case, want):
    req = {"stream": case.get("stream", False)}
    if want:
        req[logprobs.REQUEST_KEY] = 0
    svc = ScriptedService(case["tokens"], case["done"])
    evs = [e for e in anthropic_events(svc, req, [1, 2, 3], case["thinking"], [], 64, None,
                                       live=SimpleNamespace(id="msg_test")) if e is not None]
    return {"events": [[n, dumps(e)] for n, e in evs], "collect": dumps(anthropic_collect(iter(evs)))}


class Clock:
    now = 1700000000

    def time(self):
        return self.now


COUNTER = [0]


def next_id(prefix):
    ident = f"{prefix}_{COUNTER[0]:032x}"
    COUNTER[0] += 1
    return ident


def responses_case(case, want):
    responses_api.time = Clock()
    responses_api.new_id = next_id
    COUNTER[0] = 0
    req = {"input": "hi", "model": "basalt"}
    if want:
        req[logprobs.REQUEST_KEY] = 0
        req["include"] = ["message.output_text.logprobs"]
    asm = responses_api.Assembler(req, "basalt", 3, {}, False, rid="resp_test")
    out = asm.start()
    for tok in case["tokens"]:
        for ch, i, e in tok["lp"]:
            asm.logprob(ch, e, i)
        for e in step_events(tok["steps"]):
            out += asm.feed(e)
    out += asm.finish(dict(case["done"]))
    return {"request": req, "events": [[e["type"], dumps(e)] for e in out],
            "collect": dumps(responses_api.collect(out))}


def writer_goldens(run) -> dict:
    cases = []
    for case in WRITER_CASES:
        for want in (True, False):
            if not want and case["name"] not in ("answer_only", "think_answer_two_calls"):
                continue
            if not want:                                   # Service.run yields no logprobs items then (1743)
                case = {**case, "tokens": [{**tok, "lp": []} for tok in case["tokens"]]}
            cases.append({"name": case["name"] + ("" if want else "_off"), "want_lp": want,
                          "thinking": case["thinking"], "stream": case.get("stream", False),
                          "tokens": case["tokens"], "deltas": deltas_of(case["tokens"]), "done": case["done"],
                          **run(case, want)})
    return {"cases": cases}


def main() -> int:
    check = "--check" in sys.argv[1:]
    outputs = {
        OUT_CHANNELS: {"entries": entries(), "parts": parts(), "traces": HAND_TRACES + fuzz_traces(150)},
        OUT_SERVICE: service_goldens(),
        OUT_CHAT: writer_goldens(chat_case),
        OUT_ANTHROPIC: writer_goldens(anthropic_case),
        OUT_RESPONSES: writer_goldens(responses_case),
    }
    bad = 0
    for path, data in outputs.items():
        indent = None if path == OUT_CHANNELS else 1          # the traces: one compact line
        text = json.dumps(data, ensure_ascii=False, indent=indent) + "\n"
        if check:
            if not path.exists() or path.read_text() != text:
                print(f"stale: {path.relative_to(HERE)}", file=sys.stderr)
                bad = 1
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"wrote {path.relative_to(HERE)}")
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
