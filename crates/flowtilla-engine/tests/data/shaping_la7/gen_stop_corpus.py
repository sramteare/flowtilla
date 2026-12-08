#!/usr/bin/env python3
"""Record the stop-string corpus for `flowtilla-engine`'s `shaping::stops`.

The LA7 run 4 ports BASALT's stop strings: the `StopMatcher` of
serve/util/text.py (T108-140) and the `cut` closure of `Service.run` in
serve/service.py (S1751-1764), with the held tail released after the last
batch (S2377-2378). This script RECORDS the corpus from the Python itself.
The matcher sessions import the REAL `serve.util.text.StopMatcher`; the
generator never re-implements it. The `cut` closure is a closure inside
`Service.run` and cannot be imported, so the cut sessions run its body copied
from S1751-1764 AS IS (see `cut_closure`, which names the lines).

Two kinds of session are recorded:

- matcher sessions (about 300, one fixed RNG seed): 1-4 stops drawn from a
  pool and 1-4 texts built from a pool. The pools hold overlapping stops
  ("ab"/"abc"/"bc", and "é" is a prefix of "é中😀"), Unicode (é, 中, 😀 and a
  stop made of them), repeated characters ("aaa" against the stop "aab") and
  newline stops. Each text is chunked at random cut points BY CHARS, 1-char
  chunks included. A session records its stops, its chunks, every push's
  output, then the flush output and the final hit.
- cut sessions: event lists mixing content/reasoning/tool_call (a tool_call
  with a name and arguments), fed in batches, recording the output events.
  Empty "stops" means no matcher at all (stop_strings returned [], T89-105):
  `cut` passes the events through.

The tool_call's id is not recorded: it is a random uuid and Python compares
calls by name and arguments. A session's recorded `flush` is the raw
`StopMatcher.flush()` at the session end; `finish_stops` (S2377-2378) emits
exactly that text when `hit` is null and the text is not empty, nothing
otherwise.

Usage:
    BASALT/.venv/bin/python -I \
        crates/flowtilla-engine/tests/data/shaping_la7/gen_stop_corpus.py \
        --basalt BASALT [--check]

--check regenerates in memory and compares byte for byte with the file on
disk; it exits 1 on any difference. Generation is deterministic: one fixed
seed, nothing sorted, one RNG stream consumed in a fixed order.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REL_SCRIPT = "crates/flowtilla-engine/tests/data/shaping_la7/gen_stop_corpus.py"
OUT_FILE = "stop_corpus.jsonl"
RNG_SEED = 20261207
N_MATCH = 300
N_CUT = 120

FORMAT_TEXT = (
    "line 1 is {\"header\": {...}}; then one session per line. A matcher session is "
    "{\"kind\": \"match\", \"stops\": [...], \"chunks\": [...], \"pushes\": [...], \"flush\": str, "
    "\"hit\": null | str}: push every chunk in order, each push's output is the aligned entry of "
    "\"pushes\", then flush is \"flush\" and the final self.hit is \"hit\"; finish_stops (S2377-2378) "
    "emits \"flush\" as content exactly when \"hit\" is null and \"flush\" is not empty, nothing "
    "otherwise. A cut session is {\"kind\": \"cut\", \"stops\": [...], \"batches\": [[ev, ...], ...], "
    "\"outs\": [[ev, ...], ...]}: one matcher for the whole session (none when \"stops\" is empty), "
    "cut every batch in order, the output is the aligned entry of \"outs\". An event is "
    "{\"kind\": \"content\" | \"reasoning\" | \"tool_call\", \"text\": str}, plus \"name\": str and "
    "\"arguments\": object when the kind is \"tool_call\"; the call's id is left out (random uuid, "
    "excluded from equality). Texts and events count CHARS."
)

STOP_POOL = ["ab", "abc", "bc", "aab", "é", "中", "😀", "é中😀", "\n", "\n\n", "</s>", "ba"]

# A stop that is a prefix of another: drawn as a pair for a share of the
# sessions, so the earliest-index tie between two stops is recorded often.
PREFIX_PAIRS = [("ab", "abc"), ("é", "é中😀"), ("\n", "\n\n")]

FRAGMENT_POOL = [
    "a", "ab", "abc", "bc", "b", "c", "aaa", "aab", "x", "hello ",
    "é", " é", "é中", "中", "😀", "é中😀", "é中😀x",
    "\n", "\n\n", "ab\nc", "</s>", "<", "s>", "</s>tail",
]

TOOL_NAMES = ["get_weather", "run_code", "lookup"]
ARG_POOL = ["a", "abc", "é中", "\n", "😀", "hello"]


def json_line(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"


def jsonl_text(header, cases):
    return json_line({"header": header}) + "".join(json_line(c) for c in cases)


def cut_closure(stops):
    """`Service.run`'s `cut` closure from serve/service.py S1751-1764: the body
    copied AS IS (it is a closure over the run's matcher and cannot be imported)."""

    def cut(evs):
        """The events with the answer text cut at a stop string."""
        if stops is None:
            return evs
        out = []
        for ev in evs:
            if stops.hit is not None:
                break                               # nothing after the stop string
            if ev.kind == "content":
                text = stops.push(ev.text or "")
                if text:
                    out.append(Event("content", text))
                continue
            held = stops.flush()                    # a stop string does not span a tool call or thinking
            if held:
                out.append(Event("content", held))
            out.append(ev)
        return out

    return cut


def draw_stops(rng):
    """1-4 stops: a prefix pair plus 0-2 pool picks for a share of the
    sessions (the tie rule needs two stops that start at the same index),
    plain pool picks otherwise."""
    if rng.random() < 0.2:
        return list(rng.choice(PREFIX_PAIRS)) + [rng.choice(STOP_POOL) for _ in range(rng.randint(0, 2))]
    return [rng.choice(STOP_POOL) for _ in range(rng.randint(1, 4))]


def build_text(rng):
    return "".join(rng.choice(FRAGMENT_POOL) for _ in range(rng.randint(1, 4)))


def chunk_chars(text, rng):
    """Split the text at random cut points by chars; 1-char cuts included."""
    chars = list(text)
    out, pos = [], 0
    while pos < len(chars):
        step = rng.choice([1, 1, 2, 3, 4, 5])
        out.append("".join(chars[pos:pos + step]))
        pos += step
    return out


def match_sessions(matcher_cls, rng):
    """(a) matcher sessions: every push's output, the flush and the final hit."""
    sessions = []
    for _ in range(N_MATCH):
        stops = draw_stops(rng)
        texts = [build_text(rng) for _ in range(rng.randint(1, 4))]
        chunks = []
        for t in texts:
            chunks.extend(chunk_chars(t, rng))
        m = matcher_cls(stops)
        pushes = [m.push(c) for c in chunks]
        sessions.append({
            "kind": "match",
            "stops": stops,
            "chunks": chunks,
            "pushes": pushes,
            "flush": m.flush(),
            "hit": m.hit,
        })
    return sessions


def make_event(rng):
    kind = rng.choice(["content", "content", "content", "reasoning", "tool_call"])
    if kind == "tool_call":
        return Event("tool_call", rng.choice(ARG_POOL),
                     ToolCall(rng.choice(TOOL_NAMES), {"query": rng.choice(ARG_POOL)}))
    return Event(kind, build_text(rng))


def cut_sessions(rng):
    """(b) cut sessions: event batches fed to the copied `cut`, outputs recorded."""
    sessions = []
    for _ in range(N_CUT):
        stops = [] if rng.random() < 0.15 else draw_stops(rng)
        matcher = StopMatcher(stops) if stops else None
        cut = cut_closure(matcher)
        batches, outs = [], []
        for _ in range(rng.randint(1, 3)):
            n = rng.randint(0 if rng.random() < 0.15 else 1, 4)
            batch = [make_event(rng) for _ in range(n)]
            batches.append(batch)
            outs.append(cut(batch))
        sessions.append({"kind": "cut", "stops": stops, "batches": batches, "outs": outs})
    return sessions


def ev_rec(e):
    """A Python `Event` as a record; the tool_call id is left out (random uuid)."""
    rec = {"kind": e.kind, "text": e.text}
    if e.call is not None:
        rec["name"] = e.call.name
        rec["arguments"] = e.call.arguments
    return rec


def session_records(match, cut):
    out = []
    for s in match:
        out.append(dict(s))
    for s in cut:
        out.append({
            "kind": "cut",
            "stops": s["stops"],
            "batches": [[ev_rec(e) for e in b] for b in s["batches"]],
            "outs": [[ev_rec(e) for e in b] for b in s["outs"]],
        })
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="gen_stop_corpus.py",
                                 description="record the stop-string golden corpus from BASALT")
    ap.add_argument("--basalt", required=True)
    ap.add_argument("--check", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    global Event, ToolCall, StopMatcher
    args = parse_args(argv)
    sys.dont_write_bytecode = True
    basalt = os.path.abspath(args.basalt)
    sys.path.insert(0, basalt)
    from serve.frontend import Event, ToolCall
    from serve.util.text import StopMatcher

    rng = random.Random(RNG_SEED)
    match = match_sessions(StopMatcher, rng)
    cut = cut_sessions(rng)

    commit = subprocess.run(["git", "-C", basalt, "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    header = {
        "generated_by": REL_SCRIPT,
        "command": "BASALT/.venv/bin/python -I " + REL_SCRIPT + " --basalt BASALT",
        "basalt_commit": commit,
        "sources": ["serve/util/text.py:86-140 (stop_strings, StopMatcher)",
                    "serve/service.py:1751-1764 (cut)",
                    "serve/service.py:2377-2378 (the held tail after the last cut)"],
        "rng_seed": RNG_SEED,
        "match_sessions": len(match),
        "cut_sessions": len(cut),
        "format": FORMAT_TEXT,
    }
    text = jsonl_text(header, session_records(match, cut))

    if args.check:
        p = os.path.join(HERE, OUT_FILE)
        try:
            with open(p, "rb") as fh:
                same = fh.read() == text.encode("utf-8")
        except FileNotFoundError:
            same = False
        if not same:
            print("DIFFERS: " + OUT_FILE)
            return 1
        print("check ok: all files match")
    else:
        with open(os.path.join(HERE, OUT_FILE), "w", encoding="utf-8") as fh:
            fh.write(text)
        print("wrote " + OUT_FILE)
    pushes = sum(len(s["pushes"]) for s in match)
    print("matcher sessions: %d, pushes: %d" % (len(match), pushes))
    print("cut sessions: %d, batches: %d, out events: %d"
          % (len(cut), sum(len(s["batches"]) for s in cut), sum(len(o) for s in cut for o in s["outs"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
