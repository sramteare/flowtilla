#!/usr/bin/env python3
# Generates the TM5 monitor goldens by driving the REAL `serve.monitor.Monitor`
# of the reference tree with a stub service and a scripted clock/uuid, and
# recording every call sequence and every snapshot/detail/gather/clear result
# exactly as the Python produces it.
#
# The reference tree is taken ONLY from the environment variable BASALT_REF
# (no default path):
#   BASALT_REF=/path/to/basalt@0db0a4faa python3 -I tests/data/monitor_tm5/gen.py
#
# Python: basalt @ 0db0a4faa serve/monitor.py (Monitor.begin/clear/finish/_eat/
# _call/json/_replied_calls/summary/detail/snapshot, module clear/gather) with
# time.time / time.perf_counter / uuid.uuid4 patched to scripted values.

import json
import os
import sys
import threading

REF = os.environ.get("BASALT_REF")
if not REF:
    sys.exit(
        "BASALT_REF is not set: point it at the basalt reference tree (commit 0db0a4faa), e.g.\n"
        "  BASALT_REF=/path/to/basalt python3 -I tests/data/monitor_tm5/gen.py"
    )
sys.path.insert(0, REF)

from serve import monitor  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cases")

CHARS = monitor.CHARS
RECORDS = monitor.RECORDS

CLOCK = {"unix": 0.0, "counter": 0.0}
UUID_HEX = ["0" * 32]  # type: ignore[var-annotated]


class _ClockTime:  # stand-in for the `time` module
    @staticmethod
    def time():
        return CLOCK["unix"]

    @staticmethod
    def perf_counter():
        return CLOCK["counter"]


class _ScriptedUuid:
    @staticmethod
    def uuid4():
        return type("_Fake", (), {"hex": UUID_HEX[0]})()


monitor.time = _ClockTime
monitor.uuid = _ScriptedUuid


class Svc:
    def __init__(self, name):
        self.status_lock = threading.Lock()
        self.model = name
        self.live_reqs = {}
        self.last_timings = None
        self.monitor = monitor.Monitor(self)


class Run:
    """One golden case: the ops (as replayable data) and the recorded results."""

    def __init__(self, name, models):
        self.name = name
        self.models = models
        self.svcs = [Svc(m) for m in models]
        self.records = {}
        self.ops = []
        self.results = {}
        self.results_text = {}
        self.traces = {}
        self.rust_differs = None

    def _mon(self, m):
        return self.svcs[m].monitor

    def _trace(self, m, rid):
        """Point the monitor at this request's own trace, the way the real server
        does with one thread (and so one `Monitor.trace`) per request
        (`serve/monitor.py` 89). `begin` sets `.record` and `finish` clears it; the
        generator never touches `.record` itself."""
        trace = self.traces.get((m, rid))
        if trace is None:
            trace = self.traces[(m, rid)] = threading.local()
        self._mon(m).trace = trace
        return trace

    def begin(self, m, rid, path, req, unix, counter):
        CLOCK["unix"] = unix
        CLOCK["counter"] = counter
        UUID_HEX[0] = (rid + "0" * 32)[:32]
        self._trace(m, rid)
        rec = self._mon(m).begin(path, req)
        assert rec["id"] == rid, (rec["id"], rid)
        self.records[rid] = rec
        self.ops.append({"op": "begin", "m": m, "id": rid, "path": path,
                         "unix": unix, "counter": counter, "req": req})

    def eat(self, m, rid, api, item, counter, raw=False):
        CLOCK["counter"] = counter
        self._trace(m, rid)
        py_item = tuple(item) if (api == "anthropic" and not raw and isinstance(item, list)) else item
        # The public `capture` records each item as it yields it (`serve/monitor.py`
        # 149-163) and is a no-op once `finish` cleared this request's record; it is
        # a generator, so it must be iterated for the recording to happen.
        for _ in self._mon(m).capture([py_item], api):
            pass
        op = {"op": "eat", "m": m, "id": rid, "api": api, "counter": counter, "item": item}
        if raw:
            op["raw"] = True
        self.ops.append(op)

    def reply(self, m, rid, code, obj):
        self._trace(m, rid)
        self._mon(m).json(code, obj)
        self.ops.append({"op": "reply", "m": m, "id": rid, "code": code, "obj": obj})

    def finish(self, m, rid, unix, counter, last_timings):
        CLOCK["unix"] = unix
        CLOCK["counter"] = counter
        self.svcs[m].last_timings = last_timings
        self._trace(m, rid)
        self._mon(m).finish()
        self.ops.append({"op": "finish", "m": m, "id": rid, "unix": unix,
                         "counter": counter, "last_timings": last_timings})

    def live(self, m, count):
        self.svcs[m].live_reqs = {("l%d" % i): True for i in range(count)}
        self.ops.append({"op": "live", "m": m, "count": count})

    def snapshot(self, m, rid, as_key):
        value = self._mon(m).snapshot(rid)
        self._record(as_key, value)
        self.ops.append({"op": "snapshot", "m": m, "id": rid, "as": as_key})

    def gather(self, ms, rid, as_key):
        value = monitor.gather([self.svcs[i] for i in ms], rid)
        self._record(as_key, value)
        self.ops.append({"op": "gather", "models": ms, "id": rid, "as": as_key})

    def clear_one(self, m, as_key):
        value = self._mon(m).clear()
        self._record(as_key, value)
        self.ops.append({"op": "clear-one", "m": m, "as": as_key})

    def clear_all(self, ms, as_key):
        value = monitor.clear([self.svcs[i] for i in ms])
        self._record(as_key, value)
        self.ops.append({"op": "clear", "models": ms, "as": as_key})

    def _record(self, key, value):
        assert key not in self.results, key
        text = json.dumps(value, ensure_ascii=False)
        self.results_text[key] = text
        self.results[key] = json.loads(text)

    def emit(self):
        doc = {"name": self.name, "models": self.models, "ops": self.ops,
               "results": self.results, "results_text": self.results_text}
        if self.rust_differs is not None:
            # A case whose input the Rust side cannot carry losslessly: the golden
            # still records exactly what Python produced, and the test asserts the
            # difference lands in `keys` and nowhere else.
            doc["rust_differs"] = self.rust_differs
        path = os.path.join(OUT_DIR, self.name + ".json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(doc, handle, ensure_ascii=False, indent=1)
            handle.write("\n")
        return path


def oc(delta=None, usage=None, timings=None, choices="default"):
    """One `OpenAI` chunk: `choices=None` drops the key, `"default"` gives `[{}]`."""
    item = {}
    item["choices"] = [{}] if choices == "default" else choices
    if delta is not None:
        item["choices"][0]["delta"] = delta
    if usage is not None:
        item["usage"] = usage
    if timings is not None:
        item["timings"] = timings
    return item


def tool_call(index, call_id, name, arguments, index_present=True):
    part = {}
    if index_present:
        part["index"] = index
    if call_id is not None:
        part["id"] = call_id
    fn = {}
    if name is not None:
        fn["name"] = name
    if arguments is not None:
        fn["arguments"] = arguments
    if fn:
        part["function"] = fn
    return part


def ac(name, data):
    return [name, data]


# --------------------------------------------------------------------------- 01
def case_openai_stream_tools():
    run = Run("01-openai-stream-tools", ["model-a"])
    run.live(0, 1)
    run.begin(0, "s00000000001", "/v1/chat/completions", {
        "model": "gpt-ish", "stream": True,
        "messages": [{"role": "user", "content": "hi é\n"}],
        "tools": [{"type": "function", "function": {
            "name": "get_weather", "description": "d",
            "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "c"}},
                           "required": ["city"]}}}],
        "response_format": {"type": "json_schema"},
        "temperature": 0.75, "user": None, "top_p": 1,
    }, 1000.25, 10.0)
    run.eat(0, "s00000000001", "openai", oc({"role": "assistant"}), 10.0)
    run.eat(0, "s00000000001", "openai", oc({"content": "Hel"}), 10.125)
    run.eat(0, "s00000000001", "openai", oc({"content": "lo", "reasoning_content": "th"}), 10.25)
    run.eat(0, "s00000000001", "openai", oc({"tool_calls": [tool_call(0, "call_a", "fetch", '{"q')]}), 10.375)
    run.eat(0, "s00000000001", "openai", oc({"tool_calls": [tool_call(0, None, None, ': 1}')]}), 10.5)
    run.eat(0, "s00000000001", "openai", oc({"tool_calls": [tool_call(1, "call_b", "more", "{}")]}), 10.625)
    run.eat(0, "s00000000001", "openai", oc({"tool_calls": [tool_call(0, None, None, "bad", index_present=False)]}), 10.75)
    run.eat(0, "s00000000001", "openai", oc({"tool_calls": [tool_call(None, "n0", "nn", None)]}), 10.875)
    run.eat(0, "s00000000001", "openai", oc(usage={"prompt_tokens": 4, "completion_tokens": 6},
                                           timings={"generated": 8, "decode_ms": 100.0}), 11.0)
    run.eat(0, "s00000000001", "openai", {}, 11.125)
    run.eat(0, "s00000000001", "openai", {"choices": [{"delta": {"content": "DROPPED", "tool_calls": [5]}}]}, 11.25)
    run.eat(0, "s00000000001", "openai", oc(timings={"generated": 4, "decode_ms": 50.0}), 11.375)
    run.snapshot(0, None, "mid")
    run.snapshot(0, "s00000000001", "mid_detail")
    run.reply(0, "s00000000001", 200, {
        "id": "chatcmpl-1",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "done",
                                             "tool_calls": [{"id": "call_x", "function": {"name": "ignored", "arguments": "{}"}}]},
                     "finish_reason": "stop"}],
        "usage": {"total_tokens": 10},
        "timings": {"predicted_per_second": 9.9},
    })
    run.snapshot(0, None, "after_reply")
    run.finish(0, "s00000000001", 1001.5, 11.5, {"generated": 100, "decode_ms": 200.0})
    run.finish(0, "s00000000001", 1001.75, 11.625, None)
    run.reply(0, "zzzzzzzzzzzz", 200, {"nope": True})
    run.finish(0, "zzzzzzzzzzzz", 1001.75, 11.75, None)
    run.eat(0, "zzzzzzzzzzzz", "openai", oc({"content": "ghost"}), 11.875)
    run.snapshot(0, None, "done")
    run.snapshot(0, "s00000000001", "done_detail")
    run.snapshot(0, "nope00000000", "not_found")
    return run


# --------------------------------------------------------------------------- 02
def case_anthropic_stream():
    run = Run("02-anthropic-stream", ["model-a"])
    run.begin(0, "a00000000001", "/v1/messages", {"stream": True, "max_tokens": 64,
                                                  "messages": [{"role": "user", "content": "paris?"}]},
              2000.5, 20.0)
    run.live(0, 1)
    run.eat(0, "a00000000001", "anthropic", "just-a-string", 20.0, raw=True)
    run.eat(0, "a00000000001", "anthropic", ac("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}), 20.0)
    run.eat(0, "a00000000001", "anthropic", ac("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "Hey"}}), 20.125)
    run.eat(0, "a00000000001", "anthropic", ac("content_block_delta", {"index": 0, "delta": {"type": "thinking_delta", "thinking": "um"}}), 20.2)
    run.eat(0, "a00000000001", "anthropic", ac("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": None}}), 20.22)
    run.eat(0, "a00000000001", "anthropic", ac("content_block_start", {"index": 1, "content_block": {"type": "tool_use", "id": "tu_1", "name": "lookup"}}), 20.25)
    run.eat(0, "a00000000001", "anthropic", ac("content_block_delta", {"index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"loc'}}), 20.3)
    run.eat(0, "a00000000001", "anthropic", ac("content_block_delta", {"index": 1, "delta": {"type": "input_json_delta", "partial_json": 'ation":"Paris"}'}}), 20.35)
    run.eat(0, "a00000000001", "anthropic", {"type": "x"}, 20.36, raw=True)
    run.eat(0, "a00000000001", "anthropic", ac("content_block_delta", {"index": 0, "delta": "not-a-dict"}), 20.37)
    run.eat(0, "a00000000001", "anthropic", ac("message_delta", {"usage": {"output_tokens": 7}}), 20.5)
    run.eat(0, "a00000000001", "anthropic", ac("message_delta", {}), 20.6)
    run.snapshot(0, None, "mid")
    run.reply(0, "a00000000001", 200, {
        "id": "msg_1", "type": "message", "role": "assistant",
        "content": [{"type": "text", "text": "Hey"},
                    {"type": "tool_use", "id": "tu_1", "name": "lookup", "input": {"location": "Paris"}}],
        "usage": {"input_tokens": 5, "output_tokens": 12},
    })
    run.finish(0, "a00000000001", 2001.0, 20.75, {"generated": 3, "decode_ms": 25.0})
    run.snapshot(0, None, "done")
    run.snapshot(0, "a00000000001", "done_detail")
    return run


# --------------------------------------------------------------------------- 03
def case_responses_stream():
    run = Run("03-responses-stream", ["model-a"])
    run.begin(0, "r00000000001", "/v1/responses", {"model": "resp-1", "stream": True, "input": "go"},
              3000.75, 30.0)
    run.eat(0, "r00000000001", "responses", {"type": "response.created", "response": {"id": "resp_1"}}, 30.0)
    run.eat(0, "r00000000001", "responses", {"type": "response.output_text.delta", "delta": "Hel"}, 30.125)
    run.eat(0, "r00000000001", "responses", {"type": "response.output_text.delta", "delta": None}, 30.2)
    run.eat(0, "r00000000001", "responses", {"type": "response.reasoning_text.delta", "delta": "hm"}, 30.25)
    run.eat(0, "r00000000001", "responses", {"type": "response.output_item.added", "output_index": 0,
                                             "item": {"type": "function_call", "id": "ite_1", "call_id": "call_9", "name": "tool_x"}}, 30.375)
    run.eat(0, "r00000000001", "responses", {"type": "response.function_call_arguments.delta", "output_index": 0, "delta": '{"a"'}, 30.4)
    run.eat(0, "r00000000001", "responses", {"type": "response.function_call_arguments.delta", "item_id": "ite_1", "delta": ': 1}'}, 30.45)
    run.eat(0, "r00000000001", "responses", {"type": "response.output_item.added",
                                             "item": {"type": "function_call", "id": "ite_2", "name": "tool_y", "arguments": '{"b": 2}'}}, 30.5)
    run.eat(0, "r00000000001", "responses", {"type": "response.output_item.done",
                                             "item": {"type": "function_call", "id": "ite_2", "call_id": "call_8", "name": "tool_y", "arguments": '{"b": 22}'}}, 30.625)
    run.eat(0, "r00000000001", "responses", {"type": "response.output_item.done", "item": {"type": "message"}}, 30.65)
    run.eat(0, "r00000000001", "responses", {"type": "response.output_item.done", "output_index": 0,
                                             "item": {"type": "function_call", "id": "ite_1", "call_id": "call_9", "name": "tool_x", "arguments": '{"a": 12}'}}, 30.7)
    run.eat(0, "r00000000001", "responses", {"type": "response.completed",
                                             "response": {"id": "resp_1", "usage": {"input_tokens": 3, "output_tokens": 4}}}, 30.75)
    run.eat(0, "r00000000001", "responses", {"type": "response.incomplete"}, 30.8)
    run.snapshot(0, None, "mid")
    run.finish(0, "r00000000001", 3001.25, 30.875, None)
    run.snapshot(0, None, "done")
    run.snapshot(0, "r00000000001", "done_detail")
    return run


# --------------------------------------------------------------------------- 04
def case_json_reply_tools():
    run = Run("04-json-reply-tools", ["model-b"])
    run.begin(0, "j00000000001", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "go"}]},
              4000.5, 40.0)
    run.reply(0, "j00000000001", 200, {
        "id": "chatcmpl-z",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "function": {"name": "f1", "arguments": '{"x": 1}'}},
            {"function": {"arguments": {"y": 2}}},
            {"id": None, "function": None},
        ]}}],
        "content": [{"type": "tool_use", "id": "tu2", "name": "f2", "input": {"z": [1, "two"]}},
                    {"type": "text", "text": "ignored"}],
        "output": [{"type": "function_call", "call_id": "o1", "name": "f3", "arguments": '{"w": 3}'},
                   {"type": "function_call", "id": "o2", "name": "f4", "arguments": {"v": 4}}],
        "usage": {"prompt_tokens": 1},
        "timings": {"generated": 3, "decode_ms": 25.0},
    })
    run.snapshot(0, None, "after_reply")
    run.finish(0, "j00000000001", 4001.25, 40.25, {"generated": 9, "decode_ms": 40.0})
    run.snapshot(0, None, "done")
    run.snapshot(0, "j00000000001", "done_detail")
    return run


# --------------------------------------------------------------------------- 05
def case_error_reply():
    run = Run("05-error-reply", ["model-a"])
    run.begin(0, "e00000000001", "/v1/chat/completions", {"model": "m", "messages": []}, 5000.25, 50.0)
    run.reply(0, "e00000000001", 400, {"error": {"message": "context too long", "type": "invalid_request_error"}})
    run.snapshot(0, "e00000000001", "e1")
    run.finish(0, "e00000000001", 5000.5, 50.5, None)
    run.snapshot(0, "e00000000001", "e1f")

    run.begin(0, "e00000000002", "/v1/chat/completions", {"model": "m"}, 5001.25, 51.0)
    run.reply(0, "e00000000002", 404, {"error": "gone"})
    run.snapshot(0, "e00000000002", "e2")

    run.begin(0, "e00000000003", "/v1/chat/completions", {"model": "m"}, 5002.25, 52.0)
    run.reply(0, "e00000000003", 400, {})
    run.finish(0, "e00000000003", 5002.5, 52.25, None)
    run.snapshot(0, "e00000000003", "e3f")

    run.begin(0, "e00000000004", "/v1/chat/completions", {"model": "m"}, 5003.25, 53.0)
    run.reply(0, "e00000000004", 400, {"error": {}})
    run.snapshot(0, "e00000000004", "e4")

    run.begin(0, "e00000000005", "/v1/chat/completions", {"model": "m"}, 5004.25, 54.0)
    run.reply(0, "e00000000005", 500, {"error": {"message": "", "type": "server_error"}})
    run.snapshot(0, "e00000000005", "e5")

    run.begin(0, "e00000000006", "/v1/chat/completions", {"model": "m"}, 5005.25, 55.0)
    run.reply(0, "e00000000006", 400, {"error": ["bad", {"k": 1}]})
    run.snapshot(0, "e00000000006", "e6")

    run.begin(0, "e00000000007", "/v1/chat/completions", {"model": "m"}, 5006.25, 56.0)
    run.reply(0, "e00000000007", 400, "plain string body")
    run.finish(0, "e00000000007", 5006.5, 56.25, None)
    run.snapshot(0, "e00000000007", "e7f")

    run.begin(0, "e00000000008", "/v1/chat/completions", {"model": "m"}, 5007.25, 57.0)
    run.reply(0, "e00000000008", 200, {"error": {"message": "x"}, "ok": True})
    run.snapshot(0, "e00000000008", "e8")
    return run


# --------------------------------------------------------------------------- 06
def case_char_limits():
    run = Run("06-char-limits", ["model-a"])
    run.begin(0, "c00000000001", "/v1/chat/completions", {"model": "m", "p": "é" * (CHARS + 128)},
              6000.25, 60.0)
    run.snapshot(0, "c00000000001", "c1_detail")

    base = json.dumps({"model": "m", "p": ""}, ensure_ascii=False, indent=2)
    fill_len = CHARS - len(base)
    assert len(json.dumps({"model": "m", "p": "a" * fill_len}, ensure_ascii=False, indent=2)) == CHARS
    run.begin(0, "c00000000002", "/v1/chat/completions", {"model": "m", "p": "a" * fill_len},
              6001.25, 61.0)
    run.snapshot(0, "c00000000002", "c2_detail")

    run.begin(0, "c00000000003", "/v1/chat/completions", {"model": "m", "p": "a" * (fill_len + 1)},
              6002.25, 62.0)
    run.snapshot(0, "c00000000003", "c3_detail")

    run.begin(0, "c00000000004", "/v1/chat/completions", {"model": "m", "stream": True},
              6003.25, 63.0)
    run.eat(0, "c00000000004", "openai", oc({"tool_calls": [tool_call(0, "big", "sink", "q" * (CHARS + 8))]}), 63.1)
    run.eat(0, "c00000000004", "openai", oc({"tool_calls": [tool_call(0, None, None, "more")]}), 63.2)
    run.snapshot(0, "c00000000004", "c4_detail")
    run.snapshot(0, None, "summary")
    return run


# --------------------------------------------------------------------------- 07
def case_tools_params():
    run = Run("07-tools-params", ["model-a"])
    tools = []
    props = {("p%d" % i): {"type": "string", "description": "d%d" % i} for i in range(70)}
    props = dict(props)  # type: ignore[assignment]
    props["p7"] = {"type": ["string", "null"]}
    props["p8"] = {"anyOf": [{"type": "integer"}, {"type": "string"}]}
    props["p9"] = {"anyOf": [{}]}
    props["p10"] = {"enum": [1, 2]}
    props["p11"] = {"type": "array", "items": {"type": "number"}}
    props["p12"] = {"type": "array", "items": {}}
    props["p13"] = "not-a-dict"
    props["p14"] = {"anyOf": "not-a-list"}
    props["p15"] = {"description": True}
    props["p16"] = {"description": 5}
    props["p17"] = {"description": 0}
    props["p18"] = {"description": {"a": 1}}
    props["p19"] = {"description": [1, 2]}
    tools.append({"type": "function", "function": {
        "name": "t0",
        "description": "  multi\n\tline  " + "β" * 300,
        "parameters": {"type": "object", "properties": props, "required": ["p0", "p2"]}}})
    tools.append({"type": "function", "function": {"name": "t1", "description": "x" * 238 + "\n\ny"}})
    tools.append({"type": "function", "function": {"name": "t2", "description": "x" * 238 + "\n\nyy"}})
    tools.append({"type": "function", "function": {"name": "t3", "description": "z" * 241}})
    tools.append({"name": "t4", "description": "bare",
                  "input_schema": {"type": "object", "properties": {"x": {"type": "boolean"}}, "required": ["x"]}})
    tools.append({"name": "t5", "parameters": {"properties": "not-dict", "required": "p0"}})
    tools.append({"name": "t5b", "parameters": {"properties": {"a": {}}, "required": "p0"}})
    tools.append({"description": "no name"})
    tools.append("just-a-string")
    tools.append({"type": "function", "function": {"name": 42, "description": None}})
    tools.append({"type": "mytype"})
    for i in range(11, 130):
        tools.append({"type": "function", "function": {"name": "t%d" % i}})
    assert len(tools) == 130, len(tools)
    run.begin(0, "t00000000001", "/v1/chat/completions",
              {"model": "m", "tools": tools, "response_format": {"type": "json_schema"}}, 7000.25, 70.0)
    run.begin(0, "t00000000002", "/v1/chat/completions", {"model": "m", "response_format": "text"},
              7001.25, 71.0)
    run.begin(0, "t00000000003", "/v1/chat/completions", {"model": "m", "response_format": {"foo": 1}},
              7002.25, 72.0)
    run.begin(0, "t00000000004", "/v1/chat/completions", {"model": "m"}, 7003.25, 73.0)
    run.snapshot(0, "t00000000001", "t1_detail")
    run.snapshot(0, None, "summary")
    return run


# --------------------------------------------------------------------------- 08
def case_tool_calls_cap():
    run = Run("08-tool-calls-cap", ["model-a"])
    run.begin(0, "o00000000001", "/v1/chat/completions", {"model": "m", "stream": True}, 8000.25, 80.0)
    for i in range(70):
        run.eat(0, "o00000000001", "openai",
                oc({"tool_calls": [tool_call(i, "c%d" % i, "f%d" % i, "a")]}), 80.0 + 0.01 * i)
    run.eat(0, "o00000000001", "openai", oc({"tool_calls": [tool_call(65, "late", None, "z")]}), 81.0)
    run.eat(0, "o00000000001", "openai", oc({"tool_calls": [tool_call(63, None, None, "!")]}), 81.1)
    run.snapshot(0, "o00000000001", "detail")
    run.snapshot(0, None, "summary")
    return run


# --------------------------------------------------------------------------- 09
def case_ring_cap():
    run = Run("09-ring-cap", ["model-a"])
    for i in range(1, 106):
        rid = "k%011d" % i
        run.begin(0, rid, "/v1/chat/completions", {"model": "m"}, 1000.25 + 0.25 * i, 100.0 + i)
        run.finish(0, rid, 1000.25 + 0.25 * i + 0.125, 100.5 + i, None)
    run.snapshot(0, None, "cap")
    for i in range(1, 4):
        run.begin(0, "u0000000000%d" % i, "/v1/chat/completions", {"model": "m"}, 1100.25 * i, 200.0 + i)
    run.finish(0, "u00000000001", 1100.5, 201.5, None)
    run.finish(0, "u00000000002", 2200.5, 202.5, None)
    run.begin(0, "u00000000004", "/v1/chat/completions", {"model": "m"}, 4400.25, 204.0)
    run.finish(0, "u00000000001", 1100.75, 201.75, None)
    run.finish(0, "k00000000007", 1002.0, 107.5, None)
    run.finish(0, "u00000000003", 3300.5, 203.5, None)
    run.finish(0, "u00000000004", 4400.5, 204.5, None)
    run.snapshot(0, None, "cap2")
    run.snapshot(0, "k00000000003", "dropped_detail")
    return run


# --------------------------------------------------------------------------- 10
def case_clear_in_flight():
    run = Run("10-clear-in-flight", ["model-a"])
    run.begin(0, "x00000000001", "/v1/chat/completions", {"model": "m"}, 1200.25, 300.0)
    run.begin(0, "x00000000002", "/v1/chat/completions", {"model": "m"}, 1200.5, 300.5)
    run.begin(0, "x00000000003", "/v1/chat/completions", {"model": "m"}, 1200.75, 301.0)
    run.reply(0, "x00000000002", 200, {"ok": True})
    run.finish(0, "x00000000002", 1200.875, 301.25, None)
    run.live(0, 2)
    run.snapshot(0, None, "before")
    run.clear_one(0, "c1")
    run.snapshot(0, None, "after_clear")
    run.gather([0], None, "g")
    run.clear_one(0, "c2")
    run.reply(0, "x00000000001", 200, {"ok": True})
    run.finish(0, "x00000000001", 1201.25, 301.75, None)
    run.snapshot(0, None, "mid2")
    run.finish(0, "x00000000001", 1201.5, 302.0, None)
    run.snapshot(0, None, "mid3")
    run.finish(0, "x00000000003", 1201.75, 302.5, None)
    run.snapshot(0, None, "empty")
    run.live(0, 0)
    run.snapshot(0, None, "empty0")
    run.clear_one(0, "c3")
    run.clear_all([0], "c4")
    return run


# --------------------------------------------------------------------------- 11
def case_gather_two():
    run = Run("11-gather-two", ["model-a", "model-b"])
    run.begin(0, "ga0000000001", "/v1/chat/completions", {"model": "model-a"}, 1000.5, 400.0)
    run.begin(0, "ga0000000002", "/v1/chat/completions", {"model": "model-a"}, 1002.5, 401.0)
    run.begin(1, "gb0000000001", "/v1/chat/completions", {"model": "model-b"}, 1001.0, 500.0)
    run.begin(1, "gb0000000002", "/v1/chat/completions", {"model": "model-b"}, 1002.5, 501.0)
    run.finish(0, "ga0000000001", 1000.75, 400.5, None)
    run.finish(0, "ga0000000002", 1002.75, 401.5, None)
    run.finish(1, "gb0000000001", 1001.25, 500.5, None)
    run.finish(1, "gb0000000002", 1002.75, 501.5, None)
    run.live(0, 1)
    run.live(1, 2)
    run.gather([0, 1], None, "g_all")
    run.gather([0, 1], "gb0000000001", "g_one")
    run.gather([0, 1], "ga0000000001", "g_a1")
    run.gather([0, 1], "nope00000000", "g_none")
    run.gather([1], None, "g_b")
    run.snapshot(1, "ga0000000001", "s_wrong_model")
    run.snapshot(0, None, "s_a")
    return run


# --------------------------------------------------------------------------- 12
def case_ops_on_unknown():
    run = Run("12-ops-on-unknown", ["model-a"])
    run.reply(0, "never0000000", 200, {"x": 1})
    run.finish(0, "never0000000", 9000.25, 900.0, {"a": 1})
    run.eat(0, "never0000000", "openai", oc({"content": "nope"}), 900.5)
    run.snapshot(0, None, "empty")
    run.snapshot(0, "never0000000", "none")
    run.clear_one(0, "c")
    run.gather([0], None, "g")
    return run


# --------------------------------------------------------------------------- 13
def case_finish_then_ops():
    run = Run("13-finish-then-ops", ["model-a"])
    run.begin(0, "f00000000001", "/v1/chat/completions", {"model": "m", "stream": True},
              13000.25, 600.0)
    run.eat(0, "f00000000001", "openai", oc({"content": "Hel"}), 600.125)
    run.reply(0, "f00000000001", 200, {"id": "chatcmpl-f", "choices": []})
    run.finish(0, "f00000000001", 13001.5, 601.5, {"generated": 5, "decode_ms": 50.0})
    run.snapshot(0, "f00000000001", "after_finish")
    # Once `finish` ran, this request's record is closed: a reply, a chunk and a
    # second finish all do nothing. Python keeps each request's record on its own
    # thread's `trace`, and `finish` sets it back to None (serve/monitor.py 127-147),
    # so `capture` (150-153) and `json` (251-253) find nothing to record.
    run.reply(0, "f00000000001", 500, {"error": {"message": "late"}})
    run.eat(0, "f00000000001", "openai", oc({"content": "late"}), 602.0)
    run.finish(0, "f00000000001", 13002.5, 603.0, None)
    run.snapshot(0, "f00000000001", "final")
    return run


# --------------------------------------------------------------------------- 14
def case_reply_truncation_clears():
    """`json` assigns `response_truncated = cut` on every reply
    (`serve/monitor.py` 268), so a short reply after a long one clears it."""
    run = Run("14-reply-truncation-clears", ["model-a"])
    run.begin(0, "t00000000001", "/v1/chat/completions", {"model": "m"}, 14000.0, 700.0)
    run.reply(0, "t00000000001", 200, {"blob": "x" * (CHARS + 64)})
    run.snapshot(0, None, "after_long")
    run.reply(0, "t00000000001", 200, {"ok": True})
    run.snapshot(0, None, "after_short")
    run.reply(0, "t00000000001", 200, {"blob": "y" * (CHARS * 2)})
    run.snapshot(0, None, "after_long_again")
    return run


# --------------------------------------------------------------------------- 15
def case_float_reprs_and_timings():
    """Three Python formatting rules the ring has to share:
    - `str()` of a float is its `repr` (`1e+16`, `1e-05`), and `repr` of a
      container escapes the non-printables (`\\x85`, `\\xa0`, `\\u2028`)
      (`serve/monitor.py` 27-31, 268-271);
    - `finish` keeps a `timings` that is not empty even when it is not a dict,
      because it tests `if not record["timings"]` (`serve/monitor.py` 143-147)."""
    run = Run("15-float-reprs-and-timings", ["model-a"])
    run.begin(0, "e00000000001", "/v1/chat/completions", {"model": "m", "stream": True},
              15000.0, 800.0)
    run.eat(0, "e00000000001", "openai", oc({"content": "hi"}, timings="fast"), 800.5)
    run.finish(0, "e00000000001", 15001.0, 801.0, {"generated": 5, "decode_ms": 50.0})
    run.snapshot(0, "e00000000001", "timings_kept")
    run.begin(0, "e00000000002", "/v1/chat/completions", {
        "model": "m",
        "tools": [{"type": "function", "function": {
            "name": "f", "description": 1e16,
            "parameters": {"properties": {
                "p": {"type": "string", "description": {"d": "\x85\xa0\u2028", "e": 1e-5}},
                "q": {"type": "number", "description": [1e16, "\xa0"]},
            }},
        }}],
    }, 15100.0, 900.0)
    run.snapshot(0, "e00000000002", "tools")
    run.begin(0, "e00000000003", "/v1/chat/completions", {"model": "m"}, 15200.0, 950.0)
    run.reply(0, "e00000000003", 400, {"error": 1e16})
    run.snapshot(0, "e00000000003", "error")
    return run


# --------------------------------------------------------------------------- 16
def case_big_int_input():
    """A request integer above u64: Python's `json.dumps` keeps it exact
    (`serve/monitor.py` 93-95). serde_json without `arbitrary_precision` reads
    it as an f64, so the Rust `input` cannot match: a recorded difference."""
    run = Run("16-big-int-input", ["model-a"])
    run.rust_differs = {
        "reason": "serde_json (no `arbitrary_precision` feature) parses 2**70 as the "
                  "f64 1.1805916207174113e30, so `input` carries that float's repr "
                  "instead of Python's exact 22 digits",
        # The exact field: every other field of the case is still compared.
        "keys": ["detail.input"],
    }
    run.begin(0, "g00000000001", "/v1/chat/completions", {"model": "m", "n": 2 ** 70},
              16000.0, 1000.0)
    run.snapshot(0, "g00000000001", "detail")
    return run


# --------------------------------------------------------------------------- 17
def case_float_slot_index():
    """Python uses the slot as a dict key as it is given
    (`serve/monitor.py` 168 `record["_slots"].get(slot)`, the index taken
    verbatim at 196/207/210 and `output_index` at 221/223/226): 1.0 == 1 and
    hashes to the slot 1 opened, a non-integral float is its own slot, and a
    float index never drops the chunk's rest (text, usage)."""
    run = Run("17-float-slot-index", ["model-a"])
    run.begin(0, "fl0000000001", "/v1/chat/completions", {"model": "m", "stream": True},
              17000.0, 100.0)
    # index 1.0 opens slot 1 with content and a call in the same chunk.
    run.eat(0, "fl0000000001", "openai",
            oc({"content": "Hel", "tool_calls": [tool_call(1.0, "call_f", "fetch", '{"q')]}), 100.125)
    # the integer index 1 folds into the slot 1.0 opened.
    run.eat(0, "fl0000000001", "openai", oc({"tool_calls": [tool_call(1, None, None, ': 1}')]}), 100.25)
    # a non-integral float is its own slot: a second call beside the first.
    run.eat(0, "fl0000000001", "openai", oc({"tool_calls": [tool_call(1.5, "call_h", "half", "{}")]}), 100.375)
    # a float index chunk still carries its usage through.
    run.eat(0, "fl0000000001", "openai",
            oc({"tool_calls": [tool_call(2.0, None, None, "!")]}, usage={"prompt_tokens": 2}), 100.5)
    run.snapshot(0, "fl0000000001", "detail")
    # anthropic: the content_block_start index 1.0 and the input_json_delta
    # indexes 1.0 and 1 are one slot.
    run.begin(0, "fl0000000002", "/v1/messages", {"model": "m", "stream": True}, 17010.0, 110.0)
    run.eat(0, "fl0000000002", "anthropic",
            ac("content_block_start", {"index": 1.0, "content_block": {"type": "tool_use", "id": "tu_f", "name": "lookup"}}),
            110.125)
    run.eat(0, "fl0000000002", "anthropic",
            ac("content_block_delta", {"index": 1.0, "delta": {"type": "input_json_delta", "partial_json": '{"a"'}}),
            110.25)
    run.eat(0, "fl0000000002", "anthropic",
            ac("content_block_delta", {"index": 1, "delta": {"type": "input_json_delta", "partial_json": ': 1}'}}),
            110.375)
    run.snapshot(0, "fl0000000002", "anthropic_detail")
    # responses: output_index 2.0, 2.0, 2 and 2.0 are one slot; the done
    # event's whole arguments replace the folded ones.
    run.begin(0, "fl0000000003", "/v1/responses", {"model": "r", "stream": True}, 17020.0, 120.0)
    run.eat(0, "fl0000000003", "responses",
            {"type": "response.output_item.added", "output_index": 2.0,
             "item": {"type": "function_call", "id": "ite_f", "call_id": "call_f", "name": "tool_f"}}, 120.125)
    run.eat(0, "fl0000000003", "responses",
            {"type": "response.function_call_arguments.delta", "output_index": 2.0, "delta": '{"a"'}, 120.25)
    run.eat(0, "fl0000000003", "responses",
            {"type": "response.function_call_arguments.delta", "output_index": 2, "delta": ': 1}'}, 120.375)
    run.eat(0, "fl0000000003", "responses",
            {"type": "response.output_item.done", "output_index": 2.0,
             "item": {"type": "function_call", "id": "ite_f", "call_id": "call_f", "name": "tool_f",
                      "arguments": '{"a": 1}'}}, 120.5)
    run.snapshot(0, "fl0000000003", "responses_detail")
    return run


# --------------------------------------------------------------------------- 18
def case_usage_timings_verbatim():
    """A streamed `usage`/`timings` that is not an object is copied verbatim
    when truthy (`serve/monitor.py` 193 takes the value as given, 241-244:
    `if usage: record["usage"] = usage` - no isinstance), while a reply's is
    copied only when it is a dict (275-278)."""
    run = Run("18-usage-timings-verbatim", ["model-a"])
    run.begin(0, "v00000000001", "/v1/chat/completions", {"model": "m", "stream": True},
              18000.0, 200.0)
    run.eat(0, "v00000000001", "openai", oc({"content": "hi"}, usage="fast", timings=[1, 2]), 200.125)
    run.snapshot(0, "v00000000001", "after_stream")
    # a reply whose usage/timings are not dicts: not copied, the streamed
    # values survive.
    run.reply(0, "v00000000001", 200, {"ok": True, "usage": "reply-fast", "timings": 7})
    run.snapshot(0, "v00000000001", "after_reply")
    # a reply whose usage/timings are dicts: copied.
    run.reply(0, "v00000000001", 200, {"ok": True, "usage": {"total_tokens": 3},
                                       "timings": {"generated": 2, "decode_ms": 25.0}})
    run.snapshot(0, "v00000000001", "after_dict_reply")
    run.finish(0, "v00000000001", 18001.0, 201.0, {"generated": 9, "decode_ms": 90.0})
    run.snapshot(0, "v00000000001", "done")
    return run


# --------------------------------------------------------------------------- 19
def case_predicted_per_second_edges():
    """`detail` adds `predicted_per_second` only when `timings` lacks it and
    both figures are numbers with a truthy `decode_ms`
    (`serve/monitor.py` 305-308, `and decode_ms:`): a zero rate is a recorded
    0.0, a zero `decode_ms` records nothing, and a rate already there is kept."""
    run = Run("19-predicted-per-second-edges", ["model-a"])
    run.begin(0, "p00000000001", "/v1/chat/completions", {"model": "m"}, 19000.0, 300.0)
    run.finish(0, "p00000000001", 19001.0, 301.0, {"generated": 0, "decode_ms": 500.0})
    run.snapshot(0, "p00000000001", "zero_rate")
    run.begin(0, "p00000000002", "/v1/chat/completions", {"model": "m"}, 19010.0, 310.0)
    run.finish(0, "p00000000002", 19011.0, 311.0, {"generated": 5, "decode_ms": 0})
    run.snapshot(0, "p00000000002", "zero_decode_ms")
    run.begin(0, "p00000000003", "/v1/chat/completions", {"model": "m", "stream": True}, 19020.0, 320.0)
    run.eat(0, "p00000000003", "openai", oc({"content": "x"}, timings={"generated": 0, "decode_ms": 250.0}), 320.125)
    run.finish(0, "p00000000003", 19021.0, 321.0, None)
    run.snapshot(0, "p00000000003", "streamed_zero_rate")
    run.begin(0, "p00000000004", "/v1/chat/completions", {"model": "m", "stream": True}, 19030.0, 330.0)
    run.eat(0, "p00000000004", "openai",
            oc({"content": "x"}, timings={"generated": 4, "decode_ms": 100.0, "predicted_per_second": 9.9}),
            330.125)
    run.finish(0, "p00000000004", 19031.0, 331.0, {"generated": 100, "decode_ms": 10.0})
    run.snapshot(0, "p00000000004", "rate_kept")
    return run


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for maker in (case_openai_stream_tools, case_anthropic_stream, case_responses_stream,
                  case_json_reply_tools, case_error_reply, case_char_limits, case_tools_params,
                  case_tool_calls_cap, case_ring_cap, case_clear_in_flight, case_gather_two,
                  case_ops_on_unknown, case_finish_then_ops, case_reply_truncation_clears,
                  case_float_reprs_and_timings, case_big_int_input, case_float_slot_index,
                  case_usage_timings_verbatim, case_predicted_per_second_edges):
        run = maker()
        path = run.emit()
        print("%s: %d ops, %d results -> %s" % (run.name, len(run.ops), len(run.results), path))


if __name__ == "__main__":
    main()
