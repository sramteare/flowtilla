#!/usr/bin/env python3
"""Record the close-plan corpus for `flowtilla-engine`'s `shaping::close`.

The LA7 run 6 ports the close-plan block of `Service.run` in
serve/service.py (S2161-2222): what the server writes when a thinking pass
ends. The block is inline in `Service.run` and cannot be imported, so
`close_plan` below copies it from S2161-2222 AS IS (its four `break`s become
returns of the recorded outcome; the comment in the function names the
lines). The grid runs it with the REAL `serve.util.text.ByteTokenizer` and
the REAL dialect objects `serve.models.qwen.Qwen`, `serve.models.qwen4.Qwen4`
and `serve.models.inkling2.Inkling2` (the last for `thinks_in_blocks=True`).

One case is one call: a dialect, a `PassEnd` branch, the live forced-call
text, `max_new`/`n` and the `wrap_up_fits` answer, and the recorded outcome
("write" with extra/close_n/closed_early, "stop", or "length"). The grid
covers every branch; looped/asked for the wrap; force none/a call text;
max_new - n in {0, 1, 2, 5, 40, 500}; wrap_up_fits true/false; several
CallOpen tails (trailing newlines, newlines not at the tail, a multi-byte
char before the tail newlines) and two quoted markers (a tokenizer special
that must stay text under parse_special=False, and a multi-byte char). A
CallOpen never records force none: S2216-2218 reads the forced text as a
string there, so Python raises `TypeError` without one.

Usage:
    BASALT/.venv/bin/python -I \
        crates/flowtilla-engine/tests/data/shaping_la7/gen_close_corpus.py \
        --basalt BASALT [--check]

--check regenerates in memory and compares byte for byte with the file on
disk; it exits 1 on any difference. Generation is deterministic: a fixed
grid, nothing drawn.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REL_SCRIPT = "crates/flowtilla-engine/tests/data/shaping_la7/gen_close_corpus.py"
OUT_FILE = "close_corpus.jsonl"

MAX_NEW = 1000
ROOMS = [0, 1, 2, 5, 40, 500]
FORCE = "<|im_start|><tool_call>"              # a forced call opener, with a tokenizer special
NO_FORCE = None
MARKERS = ["<|im_end|>", "é"]                      # the special stays text under parse_special=False
TAILS = ["", "x", "x\n", "x\n\n\n", "é\n", "\n\nx"]  # trailing newlines, none at the tail, multi-byte before them

FORMAT_TEXT = (
    "line 1 is {\"header\": {...}}; then one case per line. A case is {\"kind\": \"close\", "
    "\"dialect\": \"qwen\" | \"qwen4\" | \"inkling2\", \"end\": \"ended_thinking\" | \"wrap\" | "
    "\"resumed\" | \"quoted\" | \"call_open\", \"force\": null | str, \"max_new\": int, \"n\": int, "
    "\"wrap_up_fits\": bool, \"outcome\": \"write\" | \"stop\" | \"length\"}, on \"write\" also "
    "\"extra\": [ids], \"close_n\": int and \"closed_early\": bool, on \"wrap\" also \"looped\": bool "
    "and \"asked\": bool, on \"quoted\" also \"marker\": str, on \"call_open\" also \"tail\": str and "
    "\"parser_in_content\": bool. \"dialect\" keys the header's \"dialects\" record for the dialect's "
    "texts; the tokenizer is serve.util.text.ByteTokenizer. Replay: plan_close(end, texts, force, "
    "ByteTokenizer, max_new, n, wrap_up_fits) must equal the outcome: \"write\" = "
    "CloseOutcome::Write{extra, close_n, closed_early}, \"stop\" = Stop, \"length\" = Length. A "
    "call_open case always forces a call (Python reads the forced text as a string at S2216-2218, so "
    "a call_open without one raises)."
)


class _Service:
    """The three attributes of `Service` the copied block reads, plus the one
    method it calls: `self.dialect`, `self.tok`, `self.wrap_up_fits(max_new)`
    answering the recorded bool."""

    def __init__(self, dialect, tok, fits):
        self.dialect = dialect
        self.tok = tok
        self.fits = fits

    def wrap_up_fits(self, max_new):
        return self.fits


class _Parser:
    """The parser state the block reads (S2213)."""

    def __init__(self, state):
        self.state = state


def close_plan(self, parser, ended_thinking, wrap, looped, asked, resumed, quoted, marker, tail,
               force, max_new, n):
    """serve/service.py S2161-2222 copied AS IS from `Service.run` (the flags
    of S2140-2156 are the arguments). The four `break`s return the recorded
    outcome; `finish`, `extra`, `close_n` and `closed_early` are exactly what
    the Python leaves for the loop. S2160's `forced_here` and the
    `budget = None` of S2177 belong to other concerns and are not copied; the
    prints are silenced by the caller, so the loop variables only they read
    get fixed values."""
    thinking_n, run_n, reopened, thought = 7, 3, False, 11    # read by the prints only
    finish = "length"     # what the loop holds on entry to the block
    closed_early = False  # the run's flag: this pass ends the thinking early?
    close_n = 0                                                   # S2161
    if ended_thinking:                                            # S2162
        closed_early = True                                       # S2163
        if self.dialect.thinks_in_blocks and force:               # S2164
            close_ids = self.tok.encode(self.dialect.reasoning_close, parse_special=True)
            close_n = len(close_ids)                              # S2166
            extra = close_ids + self.tok.encode(force, parse_special=True)
        else:
            extra = self.tok.encode(self.dialect.reasoning_close + (force or self.dialect.answer_lead),
                                    parse_special=True)           # S2169
        force = None                                              # S2171: the caller resets it too
        if max_new - n - len(extra) < 1:                          # S2172
            finish = "stop"                                       # S2173
            return {"outcome": "stop"}                            # was: break
        print("[server] the model ended while thinking, closing it for an answer", flush=True)
    elif wrap:                                                    # S2176
        close = self.dialect.reasoning_close if looped or asked else \
            (self.dialect.reasoning_wrap_up or self.dialect.reasoning_close)   # S2178-2179

        def closing(text):                                        # S2180-2184
            if self.dialect.thinks_in_blocks and force:
                ids = self.tok.encode(text, parse_special=True)
                return ids, len(ids), ids + self.tok.encode(force, parse_special=True)
            return [], 0, self.tok.encode(text + (force or self.dialect.answer_lead), parse_special=True)

        close_ids, close_n, extra = closing(close)                # S2185
        if close != self.dialect.reasoning_close and (
                max_new - n - len(extra) < 1 or not self.wrap_up_fits(max_new)):
            # the wrap-up must not cost the answer its room: a small cap closes the thinking plainly
            close_ids, close_n, extra = closing(self.dialect.reasoning_close)   # S2189
        force = None                                              # S2190: the caller resets it too
        if max_new - n - len(extra) < 1:                          # S2191
            return {"outcome": "length"}                          # was: break, finish stays "length"
        if asked:
            print(f"[server] answer now: closing the thinking after {thinking_n} tokens", flush=True)
        elif looped:
            print(f"[server] thinking repeated one token {run_n} times, ending it", flush=True)
        elif reopened:
            print(f"[server] thinking reopened after {thinking_n} tokens with no answer or call, "
                  f"closing it and forcing a call", flush=True)
        else:
            print(f"[server] thinking budget reached ({thought} tokens), wrapping up", flush=True)
    elif resumed:                                                 # S2201-2202
        extra = []
    elif quoted:                                                  # S2203
        # the marker as text, so the prompt does not hand the model its own turn-end token
        extra = self.tok.encode(marker, parse_special=False)      # S2205
        if max_new - n - len(extra) < 1:                          # S2206
            finish = "stop"                                       # S2207
            return {"outcome": "stop"}                            # was: break
        print(f"[server] the answer ended inside a quote, continuing after {marker}", flush=True)
    else:                                                         # S2210 (opens)
        # the thinking closed itself: the call opens after the blank line the template puts
        # before a call (or after closing an open block on a block-structured dialect)
        if self.dialect.thinks_in_blocks and parser.state == "content":   # S2213
            close_ids = self.tok.encode(self.dialect.reasoning_close, parse_special=True)
            close_n = len(close_ids)                              # S2215
            extra = close_ids + self.tok.encode(force, parse_special=True)
        else:
            text = "\n" * max(0, self.dialect.call_newlines - (len(tail) - len(tail.rstrip("\n")))) + force
            extra = self.tok.encode(text, parse_special=True)     # S2216-2219
        force = None                                              # S2220: the caller resets it too
        if max_new - n - len(extra) < 1:                          # S2221
            return {"outcome": "length"}                          # was: break, finish stays "length"
    return {"outcome": "write", "extra": extra, "close_n": close_n, "closed_early": closed_early}


def dialect_texts(d):
    """The five attributes the plan reads, as the header records them."""
    return {
        "reasoning_close": d.reasoning_close,
        "reasoning_wrap_up": d.reasoning_wrap_up,
        "answer_lead": d.answer_lead,
        "call_newlines": d.call_newlines,
        "thinks_in_blocks": d.thinks_in_blocks,
    }


def case(dialect, end, force, room, fits, **kw):
    rec = {"kind": "close", "dialect": dialect, "end": end, "force": force,
           "max_new": MAX_NEW, "n": MAX_NEW - room, "wrap_up_fits": fits}
    rec.update(kw)
    return rec


def grid(dialects, tok, out):
    """One case per grid point, run through the copied block with the real
    tokenizer and dialect objects; the outcome is recorded onto the case."""
    for name, dialect in dialects:
        for room in ROOMS:
            for fits in (True, False):
                for force in (NO_FORCE, FORCE):
                    e = close_plan(_Service(dialect, tok, fits), _Parser("reasoning"),
                                   True, False, False, False, False, False, "", "", force, MAX_NEW,
                                   MAX_NEW - room)
                    out.append(case(name, "ended_thinking", force, room, fits) | e)
                    for looped in (False, True):
                        for asked in (False, True):
                            e = close_plan(_Service(dialect, tok, fits), _Parser("reasoning"),
                                           False, True, looped, asked, False, False, "", "", force,
                                           MAX_NEW, MAX_NEW - room)
                            out.append(case(name, "wrap", force, room, fits,
                                            looped=looped, asked=asked) | e)
                    e = close_plan(_Service(dialect, tok, fits), _Parser("reasoning"),
                                   False, False, False, False, True, False, "", "", force, MAX_NEW,
                                   MAX_NEW - room)
                    out.append(case(name, "resumed", force, room, fits) | e)
                    for marker in MARKERS:
                        e = close_plan(_Service(dialect, tok, fits), _Parser("content"),
                                       False, False, False, False, False, True, marker, "", force,
                                       MAX_NEW, MAX_NEW - room)
                        out.append(case(name, "quoted", force, room, fits, marker=marker) | e)
                # S2216-2218 read `force` as a string: a call_open without a
                # forced call is not a state Python's loop can reach, so this
                # grid point never draws the force.
                for parser_in_content in (False, True):
                    for tail in TAILS:
                        e = close_plan(_Service(dialect, tok, fits),
                                       _Parser("content" if parser_in_content else "between"),
                                       False, False, False, False, False, False, "", tail,
                                       FORCE, MAX_NEW, MAX_NEW - room)
                        out.append(case(name, "call_open", FORCE, room, fits,
                                        tail=tail, parser_in_content=parser_in_content) | e)


def json_line(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="gen_close_corpus.py",
                                 description="record the close-plan golden corpus from BASALT")
    ap.add_argument("--basalt", required=True)
    ap.add_argument("--check", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    sys.dont_write_bytecode = True
    basalt = os.path.abspath(args.basalt)
    sys.path.insert(0, basalt)
    from serve.models.inkling2 import Inkling2
    from serve.models.qwen import Qwen
    from serve.models.qwen4 import Qwen4
    from serve.util.text import ByteTokenizer

    dialects = [("qwen", Qwen()), ("qwen4", Qwen4()), ("inkling2", Inkling2())]
    tok = ByteTokenizer()
    cases = []
    with contextlib.redirect_stdout(io.StringIO()):        # the copied block prints its log lines
        grid(dialects, tok, cases)

    commit = subprocess.run(["git", "-C", basalt, "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    header = {
        "generated_by": REL_SCRIPT,
        "command": "BASALT/.venv/bin/python -I " + REL_SCRIPT + " --basalt BASALT",
        "basalt_commit": commit,
        "sources": ["serve/service.py:2161-2222 (the close plan of the run loop)",
                    "serve/models/__init__.py:20-35 (the Dialect attributes the plan reads)",
                    "serve/models/qwen.py:13-14 (the Qwen close and wrap-up)",
                    "serve/models/qwen4.py:113-114 (the Qwen4 close and wrap-up)",
                    "serve/models/inkling2.py:603-611 (the block-structured dialect)",
                    "serve/util/text.py:10-33 (ByteTokenizer)"],
        "dialects": {name: dialect_texts(d) for name, d in dialects},
        "tokenizer": "serve.util.text.ByteTokenizer",
        "cases": len(cases),
        "outcomes": {k: sum(1 for c in cases if c["outcome"] == k) for k in ("write", "stop", "length")},
        "format": FORMAT_TEXT,
    }
    text = json_line({"header": header}) + "".join(json_line(c) for c in cases)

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
    print("cases: %d (write %d, stop %d, length %d)"
          % (len(cases), header["outcomes"]["write"], header["outcomes"]["stop"],
             header["outcomes"]["length"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
