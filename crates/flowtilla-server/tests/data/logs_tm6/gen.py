#!/usr/bin/env python3
"""Generate the TM6 goldens: the real `LogBuffer` / `LevelReader` of
basalt @ 0db0a4faa `serve/util/logbuf.py` and `serve/util/loglevel.py` run
with `time.time` patched (each `add()` takes one whole-second tick) and a
fixed `instance_id`; the output is recorded exactly as Python produced it.

Run:  BASALT_REF=<basalt reference tree> python3 -I gen.py
"""
import json
import os
import sys

REF = os.environ.get("BASALT_REF")
if not REF:
    sys.exit("BASALT_REF is not set: point it at the basalt reference tree")
sys.path.insert(0, REF)

import serve.util.logbuf as logbuf_mod  # noqa: E402
from serve.util.logbuf import ANSI, LogBuffer  # noqa: E402
from serve.util.loglevel import LevelReader, engine_line, server_level, unstamp  # noqa: E402

# serve/service.py 77-78 verbatim (`LOG_FIRST_LINES = 300`, `LOG_MAX_LINES = 500`);
# `serve.service` itself is not imported: it pulls the whole server in.
LOG_FIRST_LINES = 300
LOG_MAX_LINES = 500

INSTANCE = "0123456789abcdef0123456789abcdef"
OTHER = "ffffffffffffffffffffffffffffffff"

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden.json")


class Clock:
    """The stand-in for the `time` module of serve/util/logbuf.py: every
    `LogBuffer.add()` call takes one second-tick (1001.0, 1002.0, ...)."""

    def __init__(self):
        self.t = 1000.0
        self.last = None

    def time(self):
        self.last = self.t
        self.t += 1.0
        return self.last

    def sleep(self, _s):
        raise AssertionError("the generator must not sleep")


CLOCK = Clock()
logbuf_mod.time = CLOCK       # serve/util/logbuf.py 35: `now = round(time.time(), 3)`


def replay(buf, adds):
    """`buf.add(src, text)` for every pair, recording what one add() consumed."""
    script = []
    for src, text in adds:
        buf.add(src, text)
        script.append({"src": src, "text": text, "t": CLOCK.last})
    return script


def snapshot_case(buf, after, limit, instance=None):
    return {"args": {"after": after, "limit": limit, "instance": instance},
            "result": buf.snapshot(after, limit, instance)}


def since_case(buf, after, limit):
    lines, last = buf.since(after, limit)
    return {"args": {"after": after, "limit": limit},
            "result": {"lines": lines, "last": last}}


# ---------------------------------------------------------------- the mixed buffer

MIXED = [
    ("srv", "[server] warning: disk low"),
    ("srv", "[server] error  y"),
    ("srv", "[server] plain info"),
    ("srv", "[server] warningx y"),
    ("srv", "[server] [server] doubled"),
    ("eng", "basalt: error: bad token"),
    ("eng", "basalt-load qwen: warning: slow load"),
    ("eng", "basalt warning: legacy"),
    ("eng", "12-24 23:59:59 basalt: error: stamped late"),
    ("py", "\n".join([
        "Traceback (most recent call last):",
        '  File "x.py", line 3, in run',
        "    do_it()",
        "ValueError: boom",
        "The above exception was the direct cause of the following exception:",
        "Traceback (most recent call last):",
        "  again()",
        "RuntimeError: done",
    ])),
    ("srv", "\x1b[31m[server] warning: \x1b[mred alert\x1b[0m"),
    ("srv", "\x1b]0;title\x07[server] error: osc-bell"),
    ("srv", "line-a\r\nline-b\rline-c\x0bline-d\x0cline-e\x1cline-f\x1dline-g\x1e"
            "line-h\x85line-i\u2028line-j\u2029line-k"),
    ("srv", "padded \t\u00a0\u3000\u001f"),
    ("srv", "\n   \n\t\n\x0c\nreal\n"),
    ("srv", "x" * 2500),
    ("srv", "\u00e9" * 2500),
    ("eng", "a" * 2500 + "basalt: error: late"),
    ("tb", "Traceback (most recent call last):\n  frame()\n\nValueError: after blank"),
    ("srv", "[server] warning  block style"),
    ("eng", "driver noise not an engine line"),
]

mixed = LogBuffer()
mixed.instance_id = INSTANCE
mixed_adds = replay(mixed, MIXED)
MIXED_LAST = mixed.last
MID = 3

# ---------------------------------------------------------------- the overflow buffer

OVERFLOW = [("eng", f"line {i}") for i in range(1, 2101)]
ovf = LogBuffer()
ovf.instance_id = INSTANCE
ovf_adds = replay(ovf, OVERFLOW)
OVF_LAST = ovf.last                      # 2100; the ring keeps ids 101..2100

# ---------------------------------------------------------------- /api/logs query matrix

def api_logs_parse(query_string):
    """serve/handler.py 1035-1044, copied verbatim (the `number()` of `_logs` is
    a closure inside the request handler and cannot be called alone); only
    `shared.logs.since` is added to also record the answer."""
    query = parse_qs(urlsplit("http://h/p?" + query_string).query)

    def number(name, default):
        try:
            return max(0, int(query.get(name, [default])[0]))
        except ValueError:
            return default
    after = number("after", None) if "after" in query else None
    limit = min(number("limit", LOG_FIRST_LINES), LOG_MAX_LINES) if after is None else \
        min(number("limit", LOG_MAX_LINES), LOG_MAX_LINES)
    lines, last = mixed.since(after or 0, limit)
    body = {"lines": lines, "last": last}
    # handler.py 439 `_json` writes `json.dumps(obj, ensure_ascii=False)` with
    # the default separators (", ", ": "); these are the answer's exact bytes.
    return {"query": query_string, "after": after, "limit": limit,
            "result": body, "bytes": json.dumps(body, ensure_ascii=False)}


from urllib.parse import parse_qs, urlsplit  # noqa: E402

AFTERS = [None, "-3", "abc", "5"]
LIMITS = [None, "0", "1000", "abc"]
api_logs = []
for a in AFTERS:
    for l in LIMITS:
        parts = []
        if a is not None:
            parts.append(f"after={a}")
        if l is not None:
            parts.append(f"limit={l}")
        api_logs.append(api_logs_parse("&".join(parts)))

# ---------------------------------------------------------------- ANSI cases

ANSI_CASES = [
    "\x1b[31mred\x1b[0m",
    "\x1b[1;32;40mok\x1b[m",
    "\x1b[?25h",
    "\x1b[1 q",
    "\x1b[0@f",
    "\x1bMbold-off",
    "\x1b\\standalone-st",
    "\x1b",
    "\x1b[",
    "\x1b[31",
    "\x1b[31;",
    "\x1b]0;title\x07after",
    "\x1b]0;title\x1b\\after",
    "\x1b]0;untouched",
    "\x1b]0;\x1b[31m",
    "a\x1bb\x1bc",
    "\x1b_2;msg\x1b\\",
    "\x1bP1;2qdata\x1b\\",
    "\x1b[38;2;255;0;0mrgb",
    "\x1b[999999mbig",
    "\x1b]8;;http://e\x07link\x1b]8;;\x07",
    "\x1b[2J\x1b[Hclear",
    "\x1b[1m\x1b[4mboth\x1b[24m\x1b[22m",
    "none here",
    "\x1b[?1049h",
    "\x1b[1000;2000;3000;4000mmany",
    "\x1b[!pcompat",
    "\x1b[>c",
    "tail\x1b",
    "\x1b8restore",
]
ansi = [{"in": s, "out": ANSI.sub("", s)} for s in ANSI_CASES]

# ---------------------------------------------------------------- LevelReader cases

LEVEL_CASES = {
    "engine": [
        "basalt: plain",
        "basalt: warning: w",
        "basalt: error: e",
        "basalt-load qwen: warning: slow",
        "basalt-generate deep area: error: boom",
        "basalt warning: legacy w",
        "basalt error: legacy e",
        "driver: not engine",
        "Basalt: error: caps",
        "basalt:warning: nospace",
        "basalt: warning:y",
        "basalt: ",
    ],
    "server": [
        "[server] plain",
        "[server] warning: w",
        "[server] error: e",
        "[server] warning  block",
        "[server] error  block",
        "[server] warningx y",
        "[server] error y",
    ],
    "traceback": [
        "Traceback (most recent call last):",
        '  File "x.py", line 3, in run',
        "    do_it()",
        "ValueError: boom",
        "plain after",
        "Traceback (most recent call last):",
        "  x",
        "",
        "Still in block?",
        "KeyError: k",
        "after block",
    ],
    "chained": [
        "Traceback (most recent call last):",
        "  a",
        "ValueError: first",
        "The above exception was the direct cause of the following exception:",
        "  indented after chained",
    ],
    "chained-during": [
        "Traceback (most recent call last):",
        "  a",
        "TypeError: t",
        "During handling of the above exception, another exception occurred:",
        "Traceback (most recent call last):",
        "  b",
        "ValueError: v",
    ],
    "stamped": [
        "12-24 23:59:59 basalt: error: late",
        "01-01 00:00:00 [server] warning: s",
        "12-24 23:59:5 basalt: plain",
    ],
}
levels = []
for case, seq in LEVEL_CASES.items():
    reader = LevelReader()
    levels.append({"case": case, "seq": seq, "lvls": [reader.read(x) for x in seq]})

# ---------------------------------------------------------------- direct helpers

DIRECT_UNSTAMP = [
    "12-24 23:59:59 stamped",
    "plain",
    "12-24 23:59:59 ",
    "12-24 23:59:59x y",
    "1-2-24 23:59:59 x",
    "99-99 99:99:99 ok",
    "12-24 23:59:59 a b c",
]
DIRECT_ENGINE = [
    "basalt generate: warning: y",
    "basalt",
    "basalt:",
    "basalt generate",
    "basalt-aB: x",
    "basalt-: x",
    "basalt2: x",
    "basalt-x-y: w",
    "basalt -x: y",
    "basalt: warning: ",
    "basalt: warning:no space",
]
DIRECT_SERVER = [
    "[server] plain",
    "[server] warning: w",
    "[server] error  e",
    "[server] warning  b",
    "[server] warningx y",
    "[server]error: nope",
    "[server] ",
    "[server]",
    "[server] error: e2: f",
    "[server] error :x",
]

# ---------------------------------------------------------------- the golden

cases = {}
for l in (0, 1, 300, 500):
    cases[f"ovf_since_a0_l{l}"] = since_case(ovf, 0, l)
    cases[f"ovf_since_a1100_l{l}"] = since_case(ovf, 1100, l)
    cases[f"ovf_since_a2100_l{l}"] = since_case(ovf, 2100, l)
    cases[f"ovf_since_a2105_l{l}"] = since_case(ovf, 2105, l)
    cases[f"ovf_snap_none_l{l}"] = snapshot_case(ovf, None, l, None)
    cases[f"ovf_snap_a0_l{l}"] = snapshot_case(ovf, 0, l, None)
    cases[f"ovf_snap_a99_l{l}"] = snapshot_case(ovf, 99, l, None)
    cases[f"ovf_snap_a100_l{l}"] = snapshot_case(ovf, 100, l, None)
    cases[f"ovf_snap_a1100_l{l}"] = snapshot_case(ovf, 1100, l, None)
    cases[f"ovf_snap_a2100_l{l}"] = snapshot_case(ovf, 2100, l, None)
    cases[f"ovf_snap_a2105_l{l}"] = snapshot_case(ovf, 2105, l, None)
    cases[f"ovf_snap_other_l{l}"] = snapshot_case(ovf, 5, l, OTHER)
cases["ovf_snap_none_l2100"] = snapshot_case(ovf, None, 2100, None)
cases["mixed_snap_none_l500"] = snapshot_case(mixed, None, 500, None)
cases["mixed_snap_a0_l300"] = snapshot_case(mixed, 0, 300, None)
cases["mixed_snap_a3_l500"] = snapshot_case(mixed, MID, 500, None)
cases["mixed_snap_past_l500"] = snapshot_case(mixed, MIXED_LAST + 5, 500, None)
cases["mixed_snap_other_l300"] = snapshot_case(mixed, 0, 300, OTHER)

# The exact bytes one SSE frame's data carries: api/logs.py 30 writes
# `json.dumps(data, ensure_ascii=False)` (the default separators ", " and ": ")
# for the snapshot. Pinned on the mixed ring's whole-page first frame
# (after=None, limit=500, no instance), the frame a fresh client gets first.
cases["mixed_snap_none_l500"]["bytes"] = json.dumps(
    cases["mixed_snap_none_l500"]["result"], ensure_ascii=False
)

golden = {
    "instance_id": INSTANCE,
    "other_instance": OTHER,
    "mixed_last": MIXED_LAST,
    "ovf_last": OVF_LAST,
    "adds": {"mixed": mixed_adds, "overflow": ovf_adds},
    "cases": cases,
    "api_logs": api_logs,
    "ansi": ansi,
    "levels": levels,
    "direct": {
        "unstamp": [{"in": x, "out": unstamp(x)} for x in DIRECT_UNSTAMP],
        "engine_line": [{"in": x,
                         "out": (list(engine_line(x)) if engine_line(x) is not None else None)}
                        for x in DIRECT_ENGINE],
        "server_level": [{"in": x, "out": server_level(x)} for x in DIRECT_SERVER],
    },
}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(golden, f, indent=1)
    f.write("\n")

print(f"wrote {OUT}")
print(f"mixed last id {MIXED_LAST}, overflow last id {OVF_LAST}, "
      f"api_logs cases {len(api_logs)}, ansi cases {len(ansi)}, "
      f"level cases {len(levels)}, file size {os.path.getsize(OUT)}")
