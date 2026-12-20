#!/usr/bin/env python3
"""Golden fixtures for the Responses output Assembler (lane D, LD4).

The Python reference tree is taken from the environment: `$BASALT_REF`, which must be set (no
default - a wrong tree would quietly write wrong goldens).

Usage:
    export BASALT_REF=/path/to/basalt
    $BASALT_REF/.venv/bin/python -I tools/ld4_fixtures.py

Writes crates/flowtilla-api/tests/data/responses/events/cases.json:

    {"cases": [{"name": <str>, ..., "events": [[<type>, <data text>], ...], "snapshot": <str>}, ...]}

`events` is what the real `serve.api.responses.Assembler` emits for a scripted run, each entry the event's `type` and
its `json.dumps(e, ensure_ascii=False)` text - the bytes the SSE `data:` line carries. `snapshot` is `collect(events)`,
the non-streamed answer. Both are the Python's own output, never written by hand here.

The run is deterministic: `new_id` is patched to `prefix_` plus a counter as 32 lowercase hex digits restarting at 0
for every case (the sequence `id_source` in crates/flowtilla-api/tests/responses_ld4_assembler.rs gives), and `time`
is replaced by a clock the case sets, so `created_at` and `completed_at` are the case's own numbers.

A case's `steps` describe what the engine can send, never what would make the two
sides agree: where IR-5's proxy and the Python part ways, the case stays as the
engine would have sent it and is marked `"rust_differs"` (`two_calls_then_length`
is that run - the model finishes the JSON object and hits the cap before the
call's closing tag, so the engine never closes the call).

A case scripts its run as `steps`, one entry per engine step:
    ["reasoning", <text>, null]                       a thinking delta
    ["content", <text>, null]                         an answer delta
    ["tool_start", "", {"id", "name"}]                a call the engine announced
    ["tool_args", <text>, {"id"}]                     a piece of a call's arguments
    ["tool_call", "", {"id", "name", "arguments"}]    a whole call, streamed or not
    ["idle"]                                          the route's 15 s keep-alive: `in_progress()`

`steps` go to the Python `Assembler` as `serve.frontend.Event`s. `deltas` is the same run as the engine `Delta`s the
Rust `Assembler` is fed: `reasoning` and `content` carry their text, `tool_start` carries the call's index with an id,
a name and no arguments, `tool_args` carries the index with the piece, and a `tool_call` carries the whole call as
JSON text only when no `tool_start` announced it - a streamed call's arguments already arrived as `tool_args`, and the
Python's own `tool_call` branch adds nothing then for a function tool. `idle_after` names the `deltas` indices after
which the run calls `in_progress()`.

The logprobs paths of the Python (`want_lp`, `logprob`, `lps*`) are left out of the port; the `output_text` part still
carries `"logprobs": []` because the Python writes it unconditionally.
"""

import base64
import json
import os
import sys
from pathlib import Path

if "BASALT_REF" not in os.environ:
    raise SystemExit(
        "BASALT_REF is not set: it names the Python reference tree to run the real Assembler in.\n"
        "    export BASALT_REF=/path/to/basalt\n"
        "    $BASALT_REF/.venv/bin/python -I tools/ld4_fixtures.py"
    )
ROOT = Path(os.environ["BASALT_REF"])
sys.path.insert(0, str(ROOT))

from serve.api import responses as responses_api          # noqa: E402
from serve.frontend import Event, ToolCall                # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "crates/flowtilla-api/tests/data/responses/events/cases.json"

MODEL = "basalt"


class Clock:
    """`time` as the Assembler sees it: `time.time()` is whatever the case set."""

    def __init__(self) -> None:
        self.now = 0

    def time(self) -> float:
        return self.now


CLOCK = Clock()
responses_api.time = CLOCK

COUNTER = 0


def next_id(prefix: str) -> str:
    """`new_id` patched: `prefix_` plus the run's counter as 32 lowercase hex digits."""
    global COUNTER
    ident = f"{prefix}_{COUNTER:032x}"
    COUNTER += 1
    return ident


def scripted(steps: list) -> tuple[list, list, list]:
    """-> (the Python `Event`s, the engine `Delta`s, the `deltas` indices an `idle` step follows)."""
    events, deltas, idle_after = [], [], []
    announced: dict[str, int] = {}
    for step in steps:
        kind = step[0]
        if kind == "idle":
            if deltas:
                idle_after.append(len(deltas) - 1)
            continue
        if kind in ("reasoning", "content"):
            _, text, _ = step
            events.append(Event(kind, text))
            deltas.append({"content": "" if kind == "reasoning" else text,
                           "reasoning": text if kind == "reasoning" else "",
                           "tool_calls": []})
            continue
        _, text, call = step
        if kind == "tool_start":
            index = len(announced)
            announced[call["id"]] = index
            events.append(Event("tool_start", "", ToolCall(call["name"], {}, call["id"])))
            deltas.append({"content": "", "reasoning": "",
                           "tool_calls": [{"index": index, "id": call["id"], "name": call["name"], "arguments": ""}]})
        elif kind == "tool_args":
            events.append(Event("tool_args", text, ToolCall("", {}, call["id"])))
            deltas.append({"content": "", "reasoning": "",
                           "tool_calls": [{"index": announced[call["id"]], "id": None, "name": None,
                                           "arguments": text}]})
        elif kind == "tool_call":
            events.append(Event("tool_call", "", ToolCall(call["name"], call["arguments"], call["id"])))
            if call["id"] not in announced:                # a call the engine did not stream
                index = len(announced)
                announced[call["id"]] = index
                deltas.append({"content": "", "reasoning": "",
                               "tool_calls": [{"index": index, "id": call["id"], "name": call["name"],
                                               "arguments": json.dumps(call["arguments"], ensure_ascii=False)}]})
        else:
            raise AssertionError(f"unknown step {kind!r}")
    return events, deltas, idle_after


def finish_reason(steps: list, done: dict) -> str:
    """The Rust `FinishReason` the route hands `Assembler::finish` for this run.

    This stands in for the engine, which reports no per-call "closed" mark
    (IR-5): it reads the run's steps for the calls the parser closed and pairs
    that with the `DONE` word.

    The words it mirrors are the Python's own. `serve/api/responses.py:601`
    reads `done.get("finish") == "length"` for the cap and `:628-631` treats
    every other word as completed; `:602-604` marks a call still open at the end
    incomplete, and a call is closed at its `tool_call` event (`:569-584`) - so
    "every call was closed by a tool_call event" is the run's own record of the
    parser having finished them. The engine's word for that is `ToolCalls`,
    whose own doc in `crates/flowtilla-engine/src/generate.rs` cites
    `serve/api/openai.py:150`, the same test the OpenAI layer uses.
    """
    if done["finish"] == "length":
        return "Length"
    if done["finish"] == "cancel":
        return "Cancel"
    opened = {s[2]["id"] for s in steps if s[0] in ("tool_start", "tool_call")}
    closed = {s[2]["id"] for s in steps if s[0] == "tool_call"}
    if done["finish"] == "stop" and opened and opened == closed:
        return "ToolCalls"                               # every call was closed by a tool_call event
    return "Stop"


def run(index: int, case: dict) -> dict:
    """One golden: run the Python `Assembler` over the case and record what it wrote."""
    global COUNTER
    steps, done = case["steps"], case["done"]
    events_in, deltas, idle_after = scripted(steps)
    COUNTER = 0
    responses_api.new_id = next_id
    CLOCK.now = case["created_at"]
    asm = responses_api.Assembler(case["request"], case["model"], case["prompt_tokens"], case["names"],
                                  case["encrypted"], rid=case["id"])
    out = list(asm.start())
    for at, ev in enumerate(events_in):
        out += asm.feed(ev)
        if at in idle_after:
            out.append(asm.in_progress())
    if case["failed"] is not None:
        out.append(asm.failed(case["failed"]["message"], case["failed"]["code"]))
    else:
        CLOCK.now = case["completed_at"]
        out += asm.finish(done)

    events = [[e["type"], json.dumps(e, ensure_ascii=False)] for e in out]
    snapshot = json.dumps(responses_api.collect(out), ensure_ascii=False)
    assert snapshot == json.dumps(asm.snapshot(), ensure_ascii=False), f"{case['name']}: collect() != snapshot()"
    return {
        "name": case["name"],
        "why": case["why"],
        "model": case["model"],
        "id": case["id"],
        "created_at": case["created_at"],
        "completed_at": case["completed_at"],
        "prompt_tokens": case["prompt_tokens"],
        "encrypted": case["encrypted"],
        "names": case["names"],
        "request": case["request"],
        "steps": steps,
        "deltas": deltas,
        "idle_after": idle_after,
        "finish": finish_reason(steps, done),
        "done": done,
        "usage": {"prompt_tokens": done.get("prompt_tokens", case["prompt_tokens"]),
                  "completion_tokens": done.get("completion_tokens", 0),
                  "cached_tokens": done.get("reused") or 0},
        "reasoning_tokens": done.get("reasoning_tokens", 0),
        "failed": case["failed"],
        "rust_differs": case["rust_differs"],
        "events": events,
        "snapshot": snapshot,
    }


def case(name: str, why: str, request: dict, steps: list, done: dict, **kw) -> dict:
    return {"name": name, "why": why, "model": MODEL, "prompt_tokens": kw.get("prompt_tokens", 4),
            "rust_differs": kw.get("differs"),
            "encrypted": kw.get("encrypted", False), "names": kw.get("names") or {}, "request": request,
            "steps": steps, "done": done, "failed": kw.get("failed"),
            "created_at": kw.get("created_at", 1700000000), "completed_at": kw.get("completed_at", 1700000009)}


TEXT = {"input": "hi", "model": MODEL, "stream": False}
STOP = {"finish": "stop", "completion_tokens": 7, "prompt_tokens": 4, "reused": 0, "reasoning_tokens": 0}
WEATHER = {"get_weather": [None, "get_weather", "function"]}
PATCH = {"apply_patch": [None, "apply_patch", "custom"]}
PATCH_SHORT = {"ap": [None, "ap", "custom"]}
PARIS = {"city": "Paris"}
REASONING = {"finish": "stop", "completion_tokens": 12, "prompt_tokens": 4, "reused": 0, "reasoning_tokens": 3}
WHOLE = {"finish": "stop", "completion_tokens": 20, "prompt_tokens": 4, "reused": 0, "reasoning_tokens": 0}
LENGTH = {"finish": "length", "completion_tokens": 20, "prompt_tokens": 4, "reused": 0, "reasoning_tokens": 0}
CANCEL = {"finish": "cancel", "completion_tokens": 20, "prompt_tokens": 4, "reused": 0, "reasoning_tokens": 0}
DIED = {"message": "the engine died mid-generation", "code": "server_error"}
CUSTOM_IR5 = "IR-5 custom calls: free-text input, no proxy"

# A whole function call: announced, its arguments streamed, then the parser's
# `tool_call` event closing it - the run Python's Assembler sees.
WHOLE_CALL = [["tool_start", "", {"id": "call_w", "name": "get_weather"}],
              ["tool_args", '{"city": "Paris"}', {"id": "call_w"}],
              ["tool_call", "", {"id": "call_w", "name": "get_weather", "arguments": PARIS}]]
# The same for a custom tool, whose input the `tool_call` event carries.
WHOLE_CUSTOM = [["tool_start", "", {"id": "call_x", "name": "ap"}],
                ["tool_args", '{"input": "x"}', {"id": "call_x"}],
                ["tool_call", "", {"id": "call_x", "name": "ap", "arguments": {"input": "x"}}]]

CASES = [
    case("text_only", "one answer delta and a stop end: the first golden the Rust test compares",
         TEXT, [["content", "The file says before.", None]], dict(STOP)),
    case("reasoning_then_text", "a thinking item, then a message item",
         TEXT, [["reasoning", "Read it.\n", None], ["content", "The file says before.", None]], dict(REASONING)),
    case("reasoning_text_reasoning", "a third step's reasoning opens a new reasoning item after the message closed",
         TEXT, [["reasoning", "First thought.\n", None], ["content", "The answer.", None],
                ["reasoning", "And a second thought.", None]],
         {"finish": "stop", "completion_tokens": 15, "prompt_tokens": 4, "reused": 0, "reasoning_tokens": 8}),
    case("function_call_streamed", "a call the engine streamed: tool_start, argument pieces, then the whole call",
         TEXT, [["tool_start", "", {"id": "call_a", "name": "get_weather"}],
                ["tool_args", '{"ci', {"id": "call_a"}],
                ["tool_args", 'ty": "Paris"}', {"id": "call_a"}],
                ["tool_call", "", {"id": "call_a", "name": "get_weather", "arguments": PARIS}]],
         {"finish": "stop", "completion_tokens": 20, "prompt_tokens": 4, "reused": 0, "reasoning_tokens": 0},
         names=WEATHER),
    case("function_call_not_streamed", "a call that arrived whole: only the tool_call event",
         TEXT, [["tool_call", "", {"id": "call_b", "name": "get_weather", "arguments": PARIS}]],
         {"finish": "stop", "completion_tokens": 20, "prompt_tokens": 4, "reused": 0, "reasoning_tokens": 0},
         names=WEATHER),
    case("two_calls", "two calls in one reply: the second's tool_start closes the first",
         TEXT, [["tool_start", "", {"id": "call_a", "name": "get_weather"}],
                ["tool_args", '{"city": "Paris"}', {"id": "call_a"}],
                ["tool_call", "", {"id": "call_a", "name": "get_weather", "arguments": PARIS}],
                ["tool_start", "", {"id": "call_b", "name": "get_time"}],
                ["tool_args", '{"tz": "UTC"}', {"id": "call_b"}],
                ["tool_call", "", {"id": "call_b", "name": "get_time", "arguments": {"tz": "UTC"}}]],
         {"finish": "stop", "completion_tokens": 30, "prompt_tokens": 4, "reused": 0, "reasoning_tokens": 0},
         names={"get_weather": [None, "get_weather", "function"], "get_time": [None, "get_time", "function"]}),
    case("namespaced_function", "a call under a namespace: the item carries `namespace` and the bare name",
         TEXT, [["tool_call", "", {"id": "call_c", "name": "weather.get", "arguments": PARIS}]],
         {"finish": "stop", "completion_tokens": 20, "prompt_tokens": 4, "reused": 0, "reasoning_tokens": 0},
         names={"weather.get": ["weather", "get", "function"]}),
    case("custom_tool", "a custom tool: its input goes out whole at the close, not as argument pieces",
         TEXT, [["tool_call", "", {"id": "call_d", "name": "apply_patch", "arguments": {"input": "***\n"}}]],
         {"finish": "stop", "completion_tokens": 25, "prompt_tokens": 4, "reused": 0, "reasoning_tokens": 0},
         names={"apply_patch": [None, "apply_patch", "custom"]}),
    case("call_cut_at_end", "a call the reply ended inside: its item is incomplete, the response still completed",
         TEXT, [["tool_start", "", {"id": "call_e", "name": "get_weather"}],
                ["tool_args", '{"ci', {"id": "call_e"}]], dict(STOP), names=WEATHER),
    case("finish_length", "the token cap ran out: response.incomplete with max_output_tokens",
         TEXT, [["reasoning", "Read it.", None], ["content", "The file", None]],
         {"finish": "length", "completion_tokens": 5, "prompt_tokens": 4, "reused": 0, "reasoning_tokens": 2}),
    case("encrypted", "include reasoning.encrypted_content: the reasoning item carries the replay string",
         TEXT, [["reasoning", "Read it.\n", None], ["content", "The file says before.", None]], dict(REASONING),
         encrypted=True),
    case("cached_above_prompt", "a cached count above the prompt is clamped to the prompt",
         TEXT, [["content", "Hi.", None]],
         {"finish": "stop", "completion_tokens": 3, "prompt_tokens": 4, "reused": 9, "reasoning_tokens": 0}),
    case("failed_mid_reasoning", "the engine died with the reasoning item open: response.failed, the item incomplete",
         TEXT, [["reasoning", "Read it.\n", None]], dict(STOP),
         failed={"message": "the engine died mid-generation", "code": "server_error"}),
    case("in_progress_between_events", "the route's 15 s keep-alive between two answer deltas",
         TEXT, [["content", "The file", None], ["idle"], ["content", " says before.", None]], dict(STOP)),
    case("echo_request_fields", "the request's own fields come back as they were sent, and the hardcoded ones do not",
         {"model": MODEL, "input": "hi", "stream": False, "instructions": "Answer briefly.",
          "max_output_tokens": 128, "temperature": 0.7, "top_p": 0.9, "tool_choice": "required",
          "parallel_tool_calls": False, "top_logprobs": 3, "metadata": {"lane": "D", "ticket": 42},
          "text": {"format": {"type": "json_schema", "name": "answer", "schema": {"type": "object"}}},
          "tools": [{"type": "function", "function": {"name": "get_weather",
                                                      "parameters": {"type": "object", "properties": {}}}}],
          "reasoning": {"effort": "low", "summary": "detailed"},
          # not echoed: the response hardcodes store, truncation, user, background and previous_response_id
          "store": True, "truncation": "auto", "user": "u-1", "background": True,
          "previous_response_id": "resp_prev"},
         [["content", "ok", None]], dict(STOP)),
    case("custom_tool_streamed_compact",
         "a custom tool streamed in compact argument pieces: its input is the arguments re-dumped Python-style",
         TEXT, [["tool_start", "", {"id": "call_f", "name": "apply_patch"}],
                ["tool_args", '{"x"', {"id": "call_f"}],
                ["tool_args", ":1}", {"id": "call_f"}],
                ["tool_call", "", {"id": "call_f", "name": "apply_patch", "arguments": {"x": 1}}]],
         {"finish": "stop", "completion_tokens": 25, "prompt_tokens": 4, "reused": 0, "reasoning_tokens": 0},
         names=PATCH),
    case("custom_tool_input_string",
         "a custom tool whose arguments carry an `input` string: that string is its input",
         TEXT, [["tool_start", "", {"id": "call_g", "name": "apply_patch"}],
                ["tool_args", '{"input":"text"}', {"id": "call_g"}],
                ["tool_call", "", {"id": "call_g", "name": "apply_patch", "arguments": {"input": "text"}}]],
         {"finish": "stop", "completion_tokens": 25, "prompt_tokens": 4, "reused": 0, "reasoning_tokens": 0},
         names=PATCH),
    case("custom_tool_cut",
         "a custom tool the reply ended inside: its input stays empty and no input delta is sent",
         TEXT, [["tool_start", "", {"id": "call_h", "name": "apply_patch"}],
                ["tool_args", '{"x": 1}', {"id": "call_h"}]],
         dict(STOP), names=PATCH),
    # The model can finish the JSON object and hit the cap before the call's closing
    # tag, so the engine never closes the call: this is the run IR-5's proxy gets wrong.
    case("two_calls_then_length",
         "two calls and then the token cap, the second's arguments a whole object: Python waits for the "
         "tool_call event and closes it incomplete, the proxy reads the arguments and closes it completed",
         TEXT, [["tool_start", "", {"id": "call_a", "name": "get_weather"}],
                ["tool_args", '{"city": "Paris"}', {"id": "call_a"}],
                ["tool_call", "", {"id": "call_a", "name": "get_weather", "arguments": PARIS}],
                ["tool_start", "", {"id": "call_b", "name": "get_weather"}],
                ["tool_args", '{"city": "Rome"}', {"id": "call_b"}]],
         {"finish": "length", "completion_tokens": 30, "prompt_tokens": 4, "reused": 0, "reasoning_tokens": 0},
         names=WEATHER,
         differs="IR-5 the proxy takes parsing arguments as whole; Python waits for the tool_call event"),
    case("two_calls_cut_mid_object_then_length",
         "two calls and then the token cap, the second cut mid-object: both read it as cut",
         TEXT, [["tool_start", "", {"id": "call_a", "name": "get_weather"}],
                ["tool_args", '{"city": "Paris"}', {"id": "call_a"}],
                ["tool_call", "", {"id": "call_a", "name": "get_weather", "arguments": PARIS}],
                ["tool_start", "", {"id": "call_b", "name": "get_weather"}],
                ["tool_args", '{"city": "Rom', {"id": "call_b"}]],
         dict(LENGTH), names=WEATHER),
    case("custom_call_then_text",
         "a custom call followed by answer text: the call closes whole, so its input went out before the message",
         TEXT, [["tool_call", "", {"id": "c1", "name": "ap", "arguments": {"input": "x"}}],
                ["content", "ok", None]],
         dict(STOP), names=PATCH_SHORT),
    case("custom_call_then_reasoning",
         "a custom call followed by thinking: the call closes whole just the same",
         TEXT, [["tool_call", "", {"id": "c1", "name": "ap", "arguments": {"input": "x"}}],
                ["reasoning", "hm.", None]],
         dict(STOP), names=PATCH_SHORT),
    # --- IR-5: what the proxy decides, and what it cannot -------------------
    case("whole_call_then_length",
         "a whole last call and then the cap: Python closed the item completed at its tool_call event, "
         "so only the response is incomplete",
         TEXT, list(WHOLE_CALL), dict(LENGTH), names=WEATHER),
    case("whole_call_then_cancel",
         "a whole call and then a cancel done: the Assembler's own answer, which is the completed path "
         "(only length is incomplete, serve/api/responses.py:601)",
         TEXT, list(WHOLE_CALL), dict(CANCEL), names=WEATHER),
    case("text_then_cancel",
         "answer text and then a cancel done: the message closes completed and the response completes",
         TEXT, [["content", "The file says before.", None]], dict(CANCEL)),
    case("whole_call_then_failed",
         "a whole call and then the engine died: Python's tool_call event had closed the item, so "
         "response.failed follows the call's own done events",
         TEXT, list(WHOLE_CALL), dict(WHOLE), names=WEATHER, failed=DIED),
    case("whole_call_idle_then_text",
         "a whole call, the route's 15 s keep-alive, then answer text",
         TEXT, [*WHOLE_CALL, ["idle"], ["content", "ok", None]], dict(WHOLE), names=WEATHER,
         differs="IR-5 the proxy cannot move WHEN Rust learns of it: Python closed the call at its "
                 "tool_call event, so the keep-alive shows it completed; Rust still holds it open until "
                 "the text opens"),
    case("whole_custom_call_then_length",
         "a whole custom call and then the cap",
         TEXT, list(WHOLE_CUSTOM), dict(LENGTH), names=PATCH_SHORT, differs=CUSTOM_IR5),
    case("whole_custom_call_then_failed",
         "a whole custom call and then the engine died",
         TEXT, list(WHOLE_CUSTOM), dict(WHOLE), names=PATCH_SHORT, failed=DIED, differs=CUSTOM_IR5),
    case("whole_custom_call_then_cancel",
         "a whole custom call and then a cancel done",
         TEXT, list(WHOLE_CUSTOM), dict(CANCEL), names=PATCH_SHORT, differs=CUSTOM_IR5),
    case("empty_namespace_omitted",
         "a tool whose namespace is the empty string: Python writes `namespace` only when truthy "
         "(serve/api/responses.py:594-595)",
         TEXT, [["tool_call", "", {"id": "call_n", "name": "ns.f", "arguments": PARIS}]],
         dict(WHOLE), names={"ns.f": ["", "f", "function"]}),
    # Parsing arguments are not proof the engine closed the call: the model can finish
    # the JSON object and stop before the closing tag. Both of these runs have no
    # `tool_call` step, so Python leaves the item incomplete and the proxy does not.
    case("parsing_call_without_tool_call_then_stop",
         "a call whose arguments are a whole JSON object and whose closing tag never came: Python waits "
         "for the tool_call event and closes it incomplete, the proxy reads the arguments and closes it "
         "completed",
         TEXT, [["tool_start", "", {"id": "call_e", "name": "get_weather"}],
                ["tool_args", '{"city": "Paris"}', {"id": "call_e"}]],
         dict(STOP), names=WEATHER,
         differs="IR-5 the proxy takes parsing arguments as whole; Python waits for the tool_call event"),
    case("parsing_call_without_tool_call_then_failed",
         "the same call and then the engine died: Python only marks the item incomplete and sends "
         "response.failed (serve/api/responses.py:634-642), the proxy closes the call completed first",
          TEXT, [["tool_start", "", {"id": "call_e", "name": "get_weather"}],
                 ["tool_args", '{"city": "Paris"}', {"id": "call_e"}]],
          dict(STOP), names=WEATHER, failed=DIED,
          differs="IR-5 the proxy takes parsing arguments as whole; Python waits for the tool_call event"),
    # A custom call whose streamed text Python never reads: only function_call items
    # take tool_args (serve/api/responses.py:556-568) and a custom call's input is
    # set only at its tool_call event (:579-583), so with no such event the item
    # closes with an empty input - where the proxy carries the streamed text.
    case("custom_call_streamed_then_text_without_tool_call",
         "a custom call streamed and then answer text, with no tool_call event: Python closes the item "
         "with an empty input, the proxy carries the streamed text into it",
         TEXT, [["tool_start", "", {"id": "call_x", "name": "ap"}],
                ["tool_args", '{"input": "the patch"}', {"id": "call_x"}],
                ["content", "ok", None]],
         dict(STOP), names=PATCH_SHORT, differs=CUSTOM_IR5),
    # A1 was a false alarm: Python's close() marks ANY open item completed when the
    # next item opens (serve/api/responses.py:474-479, called with the default
    # status at :545 and :554), and only finish closes incomplete (:604). A cut
    # function call followed by text therefore closes completed on both sides.
    case("cut_function_call_then_text",
         "a function call cut mid-arguments and then answer text: Python's close() marks the open item "
         "completed whatever its text (serve/api/responses.py:474-479, called with the default at :545 and "
         ":554) and only finish closes incomplete (:604), so the Rust matches with no mark",
         TEXT, [["tool_start", "", {"id": "call_c", "name": "get_weather"}],
                ["tool_args", '{"city": "Par', {"id": "call_c"}],
                ["content", "ok", None]],
         dict(STOP), names=WEATHER),
]


def main() -> int:
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    for index, case in enumerate(CASES):
        case["id"] = f"resp_{index:032x}"
    built = [run(index, case) for index, case in enumerate(CASES)]
    # The encrypted case's replay string is checked here so the golden cannot drift from base64's alphabet.
    encrypted = next(c for c in built if c["name"] == "encrypted")
    enc = next(e for e in encrypted["events"] if e[0] == "response.output_item.done")
    item = json.loads(enc[1])["item"]
    assert item["encrypted_content"] == responses_api.ENCRYPTED_PREFIX + base64.b64encode(
        json.dumps({"text": "Read it.\n"}, ensure_ascii=False).encode("utf-8")).decode("ascii")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"cases": built}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{OUT}: {len(built)} cases, {sum(len(c['events']) for c in built)} events")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())