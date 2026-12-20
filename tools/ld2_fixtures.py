#!/usr/bin/env python3
"""Golden fixtures for the Anthropic stream events and the collected message (lane D, LD2).

The Python reference tree is read from `$BASALT_REF`, which must be set: there is no default path here.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/ld2_fixtures.py

Writes crates/flowtilla-api/tests/data/anthropic/events/cases.json:

    {"cases": [{"name": ..., "model": ..., "ids": [...], "events": [...], "done": {...},
                "rust_reason": ..., "frames": [[name, data text], ...], "collected": text}, ...], ...}

A case is a scripted reply and what basalt makes of it. The stub service is an object with `.model` and a `.run(...)`
generator yielding the scripted `("event", Event)` and then the final `("done", {...})`; `ids` is a plain list, so
`tokens_known` is true and `anthropic_events` opens with its `message_start` before the first event, as a prompt the
engine has counted does. The real `anthropic_events` writes `frames` and the real `anthropic_collect` writes
`collected`, so every case is a golden on both paths: the stream's frames and the body of the same reply not streamed.
Every case is recorded with `req["stream"]` true, and false gives the same: the flag only reaches `Service.run`'s
`stream_tools` (basalt @ 0db0a4faa serve/api/anthropic.py 47), which this stub ignores - it scripts its events.

`events` is the script as the Rust test turns it into engine `Delta`s: one event per delta, `tool_start` opening the
call's block (its `arguments` are never sent by a `tool_start`), `tool_args` feeding the pieces, and a `tool_call`
either whole - with `arguments_json`, the compact text of its arguments as a real engine's `ToolCallDelta` carries
them, the model's own characters standing as they are - or swallowed, when a `tool_start` already streamed that id.

`done` is the engine's end as `Service.run` yields it: the keys `anthropic_events` reads. `timings` is the engine's
two figures (`prompt_ms`, `generate_ms`), the shape `crates/flowtilla-api/src/openai/response.rs` writes and the
engine's `Timings` carries; basalt passes whatever the engine's DONE line gave it straight through.

`rust_reason` is the engine's `FinishReason` the `done`'s finish word is - `stop` -> `Stop`, `length` -> `Length`,
`cancel` -> `Cancel`, `error` -> `Error` - and nothing else. It is deliberately not derived from the stream's
`stop_reason`: getting from the finish word and the reply's calls to that word is what `events.rs`'s `stop_reason`
has to do, and the golden frames are where the two are compared.
"""

import copy
import json
from dataclasses import dataclass
import os
import sys
from pathlib import Path
from types import SimpleNamespace

if "BASALT_REF" not in os.environ:
    sys.exit(
        "BASALT_REF is not set: this generator reads the Python reference tree from it.\n"
        "  BASALT_REF=/path/to/basalt $BASALT_REF/.venv/bin/python -I tools/ld2_fixtures.py"
    )
ROOT = Path(os.environ["BASALT_REF"])
sys.path.insert(0, str(ROOT))

from serve.api.anthropic import anthropic_collect, anthropic_events
from serve.frontend import Event, ToolCall
from serve.handler import make_handler
from serve.router import Router
from serve.service import request_timings


@dataclass
class Scripted(Event):
    """A scripted event, and the index the engine's chunk for it would have carried: `None` when the chunk carries
    none, which the engine then defaults to 0 (`crates/flowtilla-engine/src/openai_child/stream.rs` `as_u32`)."""

    index: int | None = None

OUT = Path(__file__).resolve().parents[1] / "crates/flowtilla-api/tests/data/anthropic/events/cases.json"

MODEL = "stub-model"
MSG_ID = "msg_" + "f" * 24                       # the stub's `live.id`: `"msg_" + uuid4().hex[:24]`, 28 characters
IDS = [7, 11, 13, 17, 19, 23, 29, 31, 37, 41]    # a prompt of ten tokens, counted, so `tokens_known` is true
REQ = {"stream": True}
THINKING, TOOLS, MAX_NEW = True, [], 256

# The bodies a failure after the stream's headers went out is answered with: an error object, and one that is not.
ERROR_BODIES = [
    ("error-an-object", {"error": {"type": "server_error", "message": "the model cannot wake: café — 你好"}}),
    ("error-not-an-object", {"error": "boom"}),
]


class Wfile:
    """The stream's write end: what `_stream_error` writes, kept as it wrote it."""

    def __init__(self):
        self.written = []

    def write(self, data):
        self.written.append(data)


# The engine's DONE figures a request's timings are reduced from (`serve/service.py` 2707 `request_timings`):
# `predicted_ms` 34.0 is a whole number written as a float, which is what pins the formatter.
TIMED_LAST = {"prompt_ms": 12.5, "decode_ms": 34.0, "reused": 0, "generated": 12}

# Cases the Rust side cannot match, and why. The test that pins this list names them, so a case cannot quietly drop
# out of the comparisons.
WHOLE_CALL = "whole-call partial_json is the engine's raw text (Python re-dumps it)"
RUST_DIFFERS = {
    "timings-present": "IR-7 timings shape (Rust Timings has prompt_ms and generate_ms only)",
    "tool-whole": WHOLE_CALL,
    "tool-whole-non-ascii": WHOLE_CALL,
}


class Stub:
    """The service `anthropic_events` drives: the scripted events, then the done."""

    model = MODEL

    def __init__(self, events, done):
        self.events, self.done = events, done

    def run(self, ids, thinking, tools, max_new, req, cancel, force=None, session=None, live=None,
            pin_session=False, stream_tools=False):
        for event in self.events:
            yield "event", event
        yield "done", self.done


def ev(kind, text="", call=None, index=None):
    return Scripted(kind, text, call, index)


def call(cid, name, arguments):
    return ToolCall(name=name, arguments=arguments, id=cid)


def done_timed(completion):
    """An end as `Service.run` yields it with the engine's timings: `timings` is `request_timings`' own dict and
    `reused` its `cache_n` (`serve/service.py` 2379-2381)."""
    timings = request_timings(len(IDS), completion, TIMED_LAST)
    return done(completion=completion, reused=timings["cache_n"], timings=timings)


def done(finish="stop", completion=5, reused=0, timings=None, stop_sequence=None):
    """An end as `Service.run` yields it: the keys `anthropic_events` reads."""
    out = {"finish": finish, "completion_tokens": completion, "reused": reused, "timings": timings}
    if stop_sequence is not None:
        out["stop_sequence"] = stop_sequence
    return out


CASES = [
    # One block of text, in two pieces.
    ("text-only", [ev("content", "Hello"), ev("content", ", world")], done()),
    # A thinking block, then the text block: two blocks, one switch.
    ("thinking-then-text", [ev("reasoning", "Let me think"), ev("content", "Paris")], done(completion=8)),
    # Each switch opens a new block, so the thinking comes back as a third one.
    ("thinking-text-thinking",
     [ev("reasoning", "first"), ev("content", "the answer"), ev("reasoning", "wait, again")], done(completion=11)),
    # One call streamed: the block opens on the `tool_start`, the pieces ride `tool_args`, and the closing
    # `tool_call` is swallowed (its id was streamed) - the end is the stream's `tool_use`.
    ("tool-streamed",
     [ev("tool_start", call=call("call_a", "get_weather", {})),
      ev("tool_args", '{"city": "Par'),
      ev("tool_args", 'is"}'),
      ev("tool_call", call=call("call_a", "get_weather", {"city": "Paris"}))], done(completion=12)),
    # Two calls: every call gets a block of its own, so the second closes the first's.
    ("tool-two-calls",
     [ev("tool_start", call=call("call_a", "get_weather", {})),
      ev("tool_args", '{"city": "Paris"}'),
      ev("tool_call", call=call("call_a", "get_weather", {"city": "Paris"})),
      ev("tool_start", call=call("call_b", "get_time", {})),
      ev("tool_args", '{"zone": "CET"}'),
      ev("tool_call", call=call("call_b", "get_time", {"zone": "CET"}))], done(completion=20)),
    # A call the output ended inside: opened, fed, never closed - the end is `end_turn` and the block is dropped.
    ("tool-cut",
     [ev("tool_start", call=call("call_a", "get_weather", {})), ev("tool_args", '{"city": "Par')],
     done(completion=9)),
    # A whole call the engine never streamed: one block, one `input_json_delta` holding all of it.
    ("tool-whole", [ev("tool_call", call=call("call_b", "get_time", {"zone": "CET"}))], done(completion=6)),
    # The same, with an argument no ASCII escape stands for: the engine's raw text keeps the character as the model
    # wrote it, and basalt re-dumps the call's arguments with spaces between them, so the frames differ and the case
    # carries `tool-whole`'s mark. The collected body is the same either way - both sides parse the text and dump the
    # value - so the body is still compared.
    ("tool-whole-non-ascii",
     [ev("tool_call", call=call("call_g", "get_weather", {"city": "Z\u00fcrich"}))], done(completion=8)),
    # A call announced and never fed: the output ended inside the call markup before any argument
    # (`serve/frontend.py` 1959-1961 leaves an announced call unfinished, with no `tool_call`). The block
    # collects with the empty input it was opened with.
    ("tool-open", [ev("tool_start", call=call("call_d", "get_weather", {}))], done(completion=7)),
    # A call whose input holds three keys in no sorted order, fed as pieces: the
    # collected `input` keeps the order of the JSON text they made.
    ("tool-input-order",
     [ev("tool_start", call=call("call_e", "get_weather", {})),
      ev("tool_args", '{"zone": "CET", "alpha": 1,'),
      ev("tool_args", ' "city": "Paris"}'),
      ev("tool_call", call=call("call_e", "get_weather", {"zone": "CET", "alpha": 1, "city": "Paris"}))],
     done(completion=16)),
    # A call whose input holds every JSON shape the pieces can parse into - an
    # object holding an array, a number, a bool, a null and a nested object of
    # its own - so the collected `input` is written key order for key order.
    ("tool-input-kinds",
     [ev("tool_start", call=call("call_f", "run", {})),
      ev("tool_args", '{"tags": ["a", "b"], "n": 1, "ok": true, "none": null,'),
      ev("tool_args", ' "nested": {"z": 1, "a": [2]}, "s": "x\u00e9"}'),
      ev("tool_call", call=call("call_f", "run",
                                {"tags": ["a", "b"], "n": 1, "ok": True, "none": None,
                                 "nested": {"z": 1, "a": [2]}, "s": "x\u00e9"}))],
     done(completion=18)),
    # Two calls the engine numbers with one index: a chunk that carries no `index` defaults to 0
    # (`crates/flowtilla-engine/src/openai_child/stream.rs` `as_u32`), so both calls arrive at index 0 and only
    # their ids tell them apart - which is what basalt keys on (`serve/api/anthropic.py` 63-65 and 71-82).
    ("tool-same-index",
     [ev("tool_start", call=call("call_c1", "f", {}), index=0),
      ev("tool_args", '{"x": 1}'),
      ev("tool_start", call=call("call_c2", "g", {}), index=0),
      ev("tool_args", '{"y": 2}'),
      ev("tool_call", call=call("call_c1", "f", {"x": 1}), index=0),
      ev("tool_call", call=call("call_c2", "g", {"y": 2}), index=0)], done(completion=13)),
    # Text, then a call: the text block closes before the `tool_use` one opens.
    ("text-then-tool",
     [ev("content", "Sure, "),
      ev("tool_start", call=call("call_c", "get_weather", {})),
      ev("tool_args", '{"city": "Paris"}'),
      ev("tool_call", call=call("call_c", "get_weather", {"city": "Paris"}))], done(completion=14)),
    # The cap: `max_tokens`, and the text block still closes.
    ("finish-length", [ev("content", "an answer that ran out")], done(finish="length", completion=64)),
    # A cancel and an engine error: the Python's `.get(x["finish"], "end_turn")` answers `end_turn` for both.
    ("finish-cancel", [ev("content", "half")], done(finish="cancel", completion=0)),
    ("finish-error", [ev("content", "half")], done(finish="error", completion=0)),
    # A cached prompt: the reused part leaves `input_tokens` for `cache_read_input_tokens`.
    ("cached-prompt", [ev("content", "Hello")], done(reused=3)),
    # More cached than the prompt: the cache serves at most the prompt, so `input_tokens` is 0.
    ("cached-over-prompt", [ev("content", "Hello")], done(reused=50)),
    # The engine's timings ride `message_delta` and the collected body, as `request_timings` built them - nine keys
    # in llama.cpp's names, passed through unchanged; absent in the next case. Rust's `Timings` carries two of them,
    # so this case is marked in RUST_DIFFERS.
    ("timings-present", [ev("content", "Hello")], done_timed(12)),
    ("timings-absent", [ev("content", "Hello")], done(completion=4)),
    # A stop string the engine hit: `stop_sequence`, with the string itself.
    ("stop-sequence", [ev("content", "Hello")], done(completion=4, stop_sequence="\n\nHuman:")),
    # Events with no text write nothing at all: the reply is the start, the end and the stop.
    ("empty-text-events", [ev("content", ""), ev("reasoning", "")], done(completion=0)),
]


def script(events):
    """The scripted events as the golden records them: the kind, the text, the call and - for a whole call - the JSON
    text of its arguments as a real engine sends it, compact and with the model's own characters standing as they are,
    which is what the engine's `ToolCallDelta.arguments` carries."""
    rows = []
    for event in events:
        row = {"kind": event.kind, "text": event.text,
               "call": None if event.call is None
               else {"id": event.call.id, "name": event.call.name, "arguments": event.call.arguments}}
        if event.kind in ("tool_start", "tool_call"):
            row["index"] = event.index
        if event.kind == "tool_call" and event.call is not None:
            # The engine sends the model's raw text: compact, and the characters the model wrote standing as they
            # are, with no `\u` escape. Basalt re-dumps the call's arguments instead, with the default separators
            # (`serve/api/anthropic.py` 91-92), so the two differ and the case is marked.
            row["arguments_json"] = json.dumps(event.call.arguments, separators=(",", ":"), ensure_ascii=False)
        rows.append(row)
    return rows


# The engine's `FinishReason` for a `done`'s finish word: what the engine reports, not what the stream answers.
REASON = {"stop": "Stop", "length": "Length", "cancel": "Cancel", "error": "Error"}


def run_case(name, events, end):
    svc = Stub(events, end)
    frames = list(anthropic_events(svc, REQ, IDS, THINKING, TOOLS, MAX_NEW, None, live=SimpleNamespace(id=MSG_ID)))
    # The frames' text first: `anthropic_collect` writes into the events it is given.
    dumped = [[kind, json.dumps(event, ensure_ascii=False)] for kind, event in frames]
    collected = json.dumps(anthropic_collect(copy.deepcopy(frames)), ensure_ascii=False)
    assert end["finish"] in REASON, f"the case ends on a finish word this table does not map: {end['finish']!r}"
    out = {"name": name, "model": MODEL, "ids": IDS, "events": script(events), "done": end,
           "rust_reason": REASON[end["finish"]], "frames": dumped, "collected": collected}
    if name in RUST_DIFFERS:
        out["rust_differs"] = RUST_DIFFERS[name]
    return out


def error_frames() -> list:
    """The bytes the real `_stream_error` writes for a failure after the stream's headers went out
    (`serve/handler.py` 418-429, called at 438): the handler's own method on a stub with a fake wfile, not a copy of
    it. The route frames the frame as `event: <name>`, `data: <text>` and a blank line."""
    handler = make_handler(Router([], shared=SimpleNamespace()))
    rows = []
    for name, body in ERROR_BODIES:
        stub = SimpleNamespace(path="/v1/messages", wfile=Wfile())
        handler._stream_error(stub, body)
        assert len(stub.wfile.written) == 1, f"{name}: the handler wrote {len(stub.wfile.written)} frames"
        rows.append({"name": name, "obj": body, "written": stub.wfile.written[0].decode()})
    return rows


def main() -> int:
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    cases = [run_case(*case) for case in CASES]
    names = [case["name"] for case in cases]
    assert len(set(names)) == len(names), f"two cases share a name: {names}"
    assert len(cases) >= 15, f"only {len(cases)} cases"
    doc = {"cases": cases, "error_frames": error_frames(),
           "note": "Generated by tools/ld2_fixtures.py from the reference; never edit it by hand. `frames` are the "
                   "stream's events as [name, json.dumps(event, ensure_ascii=False)] text, `collected` the body "
                   "`anthropic_collect` folds from the same frames, dumped the same way. A case carrying "
                   "`rust_differs` is one the Rust side cannot match, and the reason it carries is why.",
           "source": "tools/ld2_fixtures.py"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({key: doc[key] for key in sorted(doc)}, indent=1) + "\n", encoding="utf-8")
    print(f"{OUT}: {len(cases)} cases ({', '.join(names)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())