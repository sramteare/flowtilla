#!/usr/bin/env python3
"""TM8 goldens: the history row, recorded from the real Python (lane F, TM8).

The history row is the dict literal inside `Service.run`'s request `finally`
(`basalt @ 0db0a4faa serve/service.py 2325-2336`); it cannot be called alone,
so this script reads `serve/service.py` from the tree `BASALT_REF` names, finds
the `self.history.append({` statement by text, and `exec`s THAT source -
unchanged - with scripted locals into a fake `self.history`, and records the
rows exactly as Python produced them (never filtered, mapped or invented).

There are two `self.history.append({` statements in the file: the one this
task cites (2325-2336, the messages/chat path, whose `duration_s` is
`round(now_done - started, 1)`) and the completions path's (2597-2608, whose
`duration_s` calls `time.time()` inline, which cannot be scripted as a local).
The script picks the cited one by its `now_done - started` text and asserts it
is found exactly once, printing the line numbers of every occurrence.

The requests view (`hist[::-1][:REQUESTS_SHOWN]`, `serve/service.py` 1246,
`REQUESTS_SHOWN` at 79) is recorded over 520 appended rows.

The trailing-Done case's `last` is built the way the reference builds it: the
script `exec`s the unchanged source of `ProcessEngine._parse_done`
(`serve/engine/process.py` 750-769) and calls it with a scripted DONE line.

Run it with the reference tree from the environment - no default, no home:

    BASALT_REF=/path/to/basalt-live-main python3 -I gen.py

The goldens land next to this script (`goldens.json`).
"""

import json
import os
import re
import sys
import textwrap

# --- the reference tree: the env var only, no default path -------------------

ref = os.environ.get("BASALT_REF")
if not ref:
    sys.exit("BASALT_REF is not set: point it at the basalt tree (commit 0db0a4faa)")

service_path = os.path.join(ref, "serve", "service.py")
with open(service_path, encoding="utf-8") as handle:
    source = handle.read()
lines = source.splitlines()

# --- the append statement, found by text -------------------------------------

starts = [i for i, line in enumerate(lines) if "self.history.append({" in line]
if not starts:
    sys.exit("no `self.history.append({` statement in serve/service.py")


def statement(start: int) -> tuple[str, int, int]:
    """The source of the statement beginning at `start`, by bracket balance.

    Returns (source, first line number 1-based, last line number 1-based). The
    f-string's braces are balanced, so a plain count over the characters is
    exact for this statement. The source comes back dedented - `exec` needs
    the fragment at column 0 - and nothing else about it moves: the code is
    the reference's, unchanged.
    """
    depth = 0
    text = []
    for index in range(start, len(lines)):
        line = lines[index]
        text.append(line)
        depth += sum(1 for char in line if char in "({[")
        depth -= sum(1 for char in line if char in ")}]")
        if depth == 0:
            return textwrap.dedent("\n".join(text)), start + 1, index + 1
    sys.exit(f"the `self.history.append({{` at line {start + 1} never closes")


statements = [statement(start) for start in starts]
for text, first, last in statements:
    print(f"serve/service.py:{first}-{last}: self.history.append(")

# The cited row (serve/service.py 2325-2336) is the one whose `duration_s` is
# `round(now_done - started, 1)`; the completions twin calls `time.time()`
# inline and cannot take a scripted `now_done`.
cited = [item for item in statements if "now_done - started" in item[0]]
if len(cited) != 1:
    sys.exit(f"expected exactly one cited append statement, found {len(cited)}")
append_source, append_first, append_last = cited[0]
print(f"the cited statement: serve/service.py:{append_first}-{append_last}")

# --- prompt_tokens_seen, found by text (serve/service.py 2650-2655) -----------

defs = [i for i, line in enumerate(lines) if line.startswith("def prompt_tokens_seen(")]
if len(defs) != 1:
    sys.exit(f"expected exactly one `def prompt_tokens_seen(`, found {len(defs)}")
start = defs[0]
stop = start + 1
while stop < len(lines):
    line = lines[stop]
    if line and not line[0].isspace():
        break
    stop += 1
seen_source = textwrap.dedent("\n".join(lines[start:stop]))
print(f"the function: serve/service.py:{start + 1}-{stop}")
seen_namespace: dict = {}
exec(compile(seen_source, "serve/service.py", "exec"), seen_namespace)
prompt_tokens_seen = seen_namespace["prompt_tokens_seen"]

# --- _parse_done, found by text in serve/engine/process.py --------------------

# The trailing-Done case's `last` must be the very dict the reference's engine
# parser builds from a DONE line (`basalt @ 0db0a4faa serve/engine/process.py`
# 750-769): the request's `finally` stores `self.engine.last` into `last`
# (`serve/service.py` 2284-2286) without touching its shape. The script reads
# that method's source from the tree, `exec`s it UNCHANGED and calls it with a
# scripted DONE line and a bare `self` - the way the reference's own tests call
# it (`serve/tests/test_server.py` 1519, 2191) - so the dict is Python's, never
# a literal this script invented.

engine_path = os.path.join(ref, "serve", "engine", "process.py")
with open(engine_path, encoding="utf-8") as handle:
    engine_source = handle.read()
engine_lines = engine_source.splitlines()

done_defs = [i for i, line in enumerate(engine_lines) if line.strip().startswith("def _parse_done(")]
if len(done_defs) != 1:
    sys.exit(f"expected exactly one `def _parse_done(` in serve/engine/process.py, found {len(done_defs)}")
done_start = done_defs[0]
done_indent = len(engine_lines[done_start]) - len(engine_lines[done_start].lstrip())
done_stop = done_start + 1
while done_stop < len(engine_lines):
    line = engine_lines[done_stop]
    if line and (len(line) - len(line.lstrip())) <= done_indent:
        break
    done_stop += 1
parse_done_source = textwrap.dedent("\n".join(engine_lines[done_start:done_stop]))
print(f"the method: serve/engine/process.py:{done_start + 1}-{done_stop}")

# The method's one module-level read is the `REQUEST_LINES` echo flag
# (serve/engine/process.py 190); the script takes its real value from the file.
request_lines_match = re.search(r"^REQUEST_LINES = (True|False)", engine_source, re.MULTILINE)
if not request_lines_match:
    sys.exit("no REQUEST_LINES in serve/engine/process.py")
parse_done_namespace: dict = {"REQUEST_LINES": request_lines_match.group(1) == "True"}
exec(compile(parse_done_source, "serve/engine/process.py", "exec"), parse_done_namespace)


class FakeEngine:
    """Stands in for the `self` `_parse_done` sets `last` and `read_ms` on."""

    last: dict = {}
    read_ms: float = 0.0


# The trailing DONE of the disconnect case, parsed by the reference itself:
# generated 5 over a prompt of 10 with reused 3, prompt_ms 40.0, decode_ms
# 50.0, drafts 4 offered / 2 accepted (`DONE generated prompt_tokens
# prompt_ms decode_ms finish drafts_accepted drafts_offered reused ...`,
# serve/engine/process.py 750-760).
fake_engine = FakeEngine()
parse_done_namespace["_parse_done"](fake_engine, "DONE 5 10 40.0 50.0 stop 2 4 3")
trailing_done = dict(fake_engine.last)
print(f"the reference's DONE dict for the trailing case: {trailing_done}")

# The DONE of the stop-string case: the engine counted 7 generated over a
# prompt of 9 with reused 0, prompt_ms 30.0 and decode_ms 70.0, while the loop
# emitted only 3 tokens before the stop string ended the reply - the row's
# `output_tokens` is `n`, the loop's own count (serve/service.py 2224, 2329),
# and the engine's 7 reaches only `decode_tok_s` (2330-2331). Parsed by the
# reference itself, exactly as above.
fewer_engine = FakeEngine()
parse_done_namespace["_parse_done"](fewer_engine, "DONE 7 9 30.0 70.0 stop 0 0 0")
fewer_emitted_done = dict(fewer_engine.last)
print(f"the reference's DONE dict for the fewer-emitted case: {fewer_emitted_done}")

# --- REQUESTS_SHOWN, read from the file (serve/service.py 79) ----------------

shown_match = re.search(r"^REQUESTS_SHOWN = (\d+)", source, re.MULTILINE)
if not shown_match:
    sys.exit("no REQUESTS_SHOWN in serve/service.py")
requests_shown = int(shown_match.group(1))
print(f"REQUESTS_SHOWN = {requests_shown} (serve/service.py 79)")

# --- the fake the statement runs against -------------------------------------


class FakeAccounting:
    """Stands in for `self.accounting`: the row reads `requests_done`."""

    requests_done = 0


class FakeService:
    """Stands in for `self`: the row reads `self.history` and `_slot_of`."""

    def __init__(self):
        self.history = []
        self.accounting = FakeAccounting()

    def _slot_of(self, st):
        return st.get("slot")


# --- the cases: scripted locals, the row Python produces ---------------------

# (name, path, slot, started, now_done, finish, seen, n, last, hit_rate,
#  pcie_share, ssd_share, ttft, dl)
CASES = [
    # A whole reply: the row every figure filled.
    (
        "normal_stop",
        "/v1/chat/completions",
        2,
        1_700_000_000.0,
        1_700_000_001.3,
        "stop",
        11,
        7,
        {
            "reused": 3,
            "prompt_ms": 40.0,
            "generated": 9,
            "decode_ms": 80.0,
            "drafts_offered": 4,
            "drafts_accepted": 2,
        },
        0.5,
        0.25,
        0.75,
        0.1,
        3.5,
    ),
    # The cap ended it: no cache, no drafts, no first-token surprise.
    (
        "length",
        "/v1/chat/completions",
        1,
        1_700_000_000.0,
        1_700_000_003.0,
        "length",
        512,
        2048,
        {
            "reused": None,
            "prompt_ms": None,
            "generated": 2048,
            "decode_ms": 5000.0,
            "drafts_offered": None,
            "drafts_accepted": None,
        },
        None,
        None,
        None,
        0.25,
        None,
    ),
    # No first token ever arrived: `ttft_s` is None (serve/service.py 2314).
    (
        "no_first_token",
        "/v1/completions",
        None,
        1_700_000_000.0,
        1_700_000_000.5,
        "stop",
        4,
        2,
        {
            "reused": 0,
            "prompt_ms": 1.5,
            "generated": 2,
            "decode_ms": 10.0,
            "drafts_offered": None,
            "drafts_accepted": None,
        },
        None,
        None,
        None,
        None,
        None,
    ),
    # The engine counted nothing generated: `decode_tok_s` is None.
    (
        "generated_zero",
        "/v1/chat/completions",
        0,
        1_700_000_000.0,
        1_700_000_001.0,
        "stop",
        8,
        5,
        {
            "reused": None,
            "prompt_ms": None,
            "generated": 0,
            "decode_ms": 80.0,
            "drafts_offered": None,
            "drafts_accepted": None,
        },
        None,
        None,
        None,
        0.05,
        None,
    ),
    # No decode measured: `decode_ms` 0.0 is falsy, `decode_tok_s` is None.
    (
        "decode_ms_zero",
        "/v1/chat/completions",
        0,
        1_700_000_000.0,
        1_700_000_001.0,
        "stop",
        8,
        5,
        {
            "reused": None,
            "prompt_ms": None,
            "generated": 9,
            "decode_ms": 0.0,
            "drafts_offered": None,
            "drafts_accepted": None,
        },
        None,
        None,
        None,
        0.05,
        None,
    ),
    # Nothing written (`n` 0): the `n and` guard keeps `decode_tok_s` None
    # even where the engine counted generated tokens over a decode.
    (
        "n_zero",
        "/v1/chat/completions",
        0,
        1_700_000_000.0,
        1_700_000_001.0,
        "stop",
        8,
        0,
        {
            "reused": None,
            "prompt_ms": None,
            "generated": 9,
            "decode_ms": 80.0,
            "drafts_offered": None,
            "drafts_accepted": None,
        },
        None,
        None,
        None,
        0.05,
        None,
    ),
    # The first-token edge: 0.125 s rounds (banker's) to 0.12 at 2 places.
    (
        "ttft_xx5",
        "/v1/chat/completions",
        3,
        1_700_000_000.0,
        1_700_000_002.0,
        "stop",
        12,
        6,
        {
            "reused": None,
            "prompt_ms": None,
            "generated": 6,
            "decode_ms": 60.0,
            "drafts_offered": None,
            "drafts_accepted": None,
        },
        None,
        None,
        None,
        0.125,
        None,
    ),
    # The duration edge: 1.25 s rounds (banker's) to 1.2 at 1 place.
    (
        "duration_x5",
        "/v1/chat/completions",
        3,
        1_700_000_000.0,
        1_700_000_001.25,
        "stop",
        12,
        6,
        {
            "reused": None,
            "prompt_ms": None,
            "generated": 6,
            "decode_ms": 60.0,
            "drafts_offered": None,
            "drafts_accepted": None,
        },
        None,
        None,
        None,
        0.2,
        None,
    ),
    # The ttft edge Python's round tips the other way on: 2.675 s is
    # 2.674999... in binary, so round(2.675, 2) is 2.67, not 2.68.
    (
        "ttft_2675",
        "/v1/chat/completions",
        3,
        1_700_000_000.0,
        1_700_000_004.0,
        "stop",
        12,
        6,
        {
            "reused": None,
            "prompt_ms": None,
            "generated": 6,
            "decode_ms": 60.0,
            "drafts_offered": None,
            "drafts_accepted": None,
        },
        None,
        None,
        None,
        2.675,
        None,
    ),
    # Large values: big counts, a big clock, near-tie decimals.
    (
        "large_values",
        "/v1/messages",
        7,
        1_000_000_000_000.0,
        1_000_000_000_123.45,
        "stop",
        100_000,
        50_000,
        {
            "reused": 4096,
            "prompt_ms": 1234.5,
            "generated": 50_000,
            "decode_ms": 123_456.789,
            "drafts_offered": 100,
            "drafts_accepted": 50,
        },
        0.123,
        0.456,
        0.789,
        9876.545,
        12.345,
    ),
    # The request ended with NO `DONE` line: the request's `finally` takes
    # `last = {}` (serve/service.py 2285-2289 - `last` is the empty dict when
    # no DONE arrived) and Python's own finish word (2275-2280: the client's
    # `GeneratorExit` names it "disconnect", the engine's failure "error").
    # `seen` is the reference's own `prompt_tokens_seen(len(ids), {})`: with
    # an empty `last` the cancel-mid-read min cannot fire, so it answers the
    # prompt's own count (2302, 2650-2655). The row's `reused`, `prompt_ms`
    # and `decode_tok_s` all read `last` and stay None (2329-2331).
    # Three tokens had gone out: `n` 3.
    (
        "no_done_disconnect",
        "/v1/chat/completions",
        2,
        1_700_000_000.0,
        1_700_000_001.5,
        "disconnect",
        prompt_tokens_seen(13, {}),
        3,
        {},
        None,
        None,
        None,
        0.25,
        None,
    ),
    # The engine failed the request before any token: `n` 0, finish "error".
    (
        "no_done_error",
        "/v1/chat/completions",
        1,
        1_700_000_000.0,
        1_700_000_000.75,
        "error",
        prompt_tokens_seen(6, {}),
        0,
        {},
        None,
        None,
        None,
        None,
        None,
    ),
    # The trailing-Done ending: the client disconnected (the `GeneratorExit`
    # keeps finish "disconnect", `serve/service.py` 2280) and the loop stopped
    # reading, yet a DONE arrived after and the request's `finally` took it as
    # `last` (2284-2286) - the dict above, parsed by the reference's own
    # `_parse_done` (serve/engine/process.py 750-769). Two tokens had gone
    # out: `n` 2, and the row's `output_tokens` is Python's `n` (2329) - NOT
    # the DONE's generated 5, which only the `decode_tok_s` divides
    # (2330-2331): the delivered count and the engine's count differ. `seen`
    # is the reference's own `prompt_tokens_seen(10, last)` (2302,
    # 2650-2655): a "stop" DONE shows no cancel mid-read, so all 10.
    (
        "trailing_done_disconnect",
        "/v1/chat/completions",
        2,
        1_700_000_000.0,
        1_700_000_002.0,
        "disconnect",
        prompt_tokens_seen(10, trailing_done),
        2,
        trailing_done,
        None,
        None,
        None,
        0.5,
        None,
    ),
    # A plain "stop" whose emitted count is below the engine's: the DONE (the
    # dict above, parsed by the reference's own `_parse_done`,
    # serve/engine/process.py 750-769) counted 7 generated, but the loop
    # emitted 3 tokens - `n += 1` per emitted token (serve/service.py 2224) -
    # because the stop string ended the reply. The row's `output_tokens` is
    # Python's `n`, so 3 (2329), while the `decode_tok_s` divides the DONE's
    # generated 7 (2330-2331): the two counts differ with no disconnect and no
    # error. `seen` is the reference's own `prompt_tokens_seen(9, last)` (2302,
    # 2650-2655): a "stop" DONE shows no cancel mid-read, so all 9.
    (
        "done_stop_fewer_emitted",
        "/v1/chat/completions",
        4,
        1_700_000_000.0,
        1_700_000_001.0,
        "stop",
        prompt_tokens_seen(9, fewer_emitted_done),
        3,
        fewer_emitted_done,
        None,
        None,
        None,
        0.3,
        None,
    ),
]


def run_case(fake: FakeService, case) -> dict:
    """One scripted request: exec the cited source, return the row appended."""
    name, path, slot, started, now_done, finish, seen, n, last, hit_rate, pcie_share, ssd_share, ttft, dl = case
    fake.accounting.requests_done += 1
    namespace = {
        "self": fake,
        "account": fake.accounting,
        "path": path,
        "st": {"slot": slot},
        "started": started,
        "now_done": now_done,
        "finish": finish,
        "seen": seen,
        "last": last,
        "n": n,
        "hit_rate": hit_rate,
        "pcie_share": pcie_share,
        "ssd_share": ssd_share,
        "ttft": ttft,
        "dl": dl,
    }
    exec(compile(append_source, "serve/service.py", "exec"), namespace)
    row = fake.history[-1]
    return {
        "name": name,
        "locals": {
            "requests_done": fake.accounting.requests_done,
            "path": path,
            "slot": slot,
            "started": started,
            "now_done": now_done,
            "finish": finish,
            "seen": seen,
            "n": n,
            "last": last,
            "hit_rate": hit_rate,
            "pcie_share": pcie_share,
            "ssd_share": ssd_share,
            "ttft": ttft,
            "dl": dl,
        },
        "row": row,
    }


fake = FakeService()
cases = [run_case(fake, case) for case in CASES]
print(f"recorded {len(cases)} cases; history holds {len(fake.history)} rows")

# --- the requests view over 520 appended rows --------------------------------

# 520 finished requests, newest last in `history` as Python appends them; the
# view (`hist[::-1][:REQUESTS_SHOWN]`, serve/service.py 1246) is the newest
# `REQUESTS_SHOWN` of them, newest first. The ten newest carry their locals so
# the Rust side can rebuild their rows and compare.
view_fake = FakeService()
view_cases = []
for index in range(1, 521):
    view_cases.append(
        run_case(
            view_fake,
            (
                f"row_{index}",
                "/v1/chat/completions" if index % 2 else "/v1/completions",
                index % 4,
                1_700_000_000.0 + index,
                1_700_000_000.0 + index + 0.5 + index / 1000.0,
                "stop" if index % 3 else "length",
                index * 2,
                index,
                {
                    "reused": index % 3,
                    "prompt_ms": float(index),
                    "generated": index,
                    "decode_ms": float(index * 7),
                    "drafts_offered": None,
                    "drafts_accepted": None,
                },
                round(index / 1000.0, 3) if index % 5 else None,
                None,
                None,
                index / 1000.0,
                round(index / 7.0, 2),
            ),
        )
    )
assert len(view_fake.history) == 520, len(view_fake.history)
# The view (`hist[::-1][:REQUESTS_SHOWN]`, serve/service.py 1246): the newest
# `requests_shown` appended rows, newest first. Each shown row keeps its
# scripted locals, so the Rust side rebuilds exactly these and compares.
shown = view_cases[::-1][:requests_shown]
assert len(shown) == requests_shown, len(shown)
assert [case["row"] for case in shown] == view_fake.history[::-1][:requests_shown]
print(f"the requests view: {len(shown)} rows over 520 appended, newest first")

# --- the prompt_tokens_seen cases: the Python's own answers --------------------

# Each case calls the reference's `prompt_tokens_seen` - a public module-level
# function (`serve/service.py` 2650-2655) - with a scripted prompt count and
# DONE line, and records its answer exactly.
SEEN_CASES = [
    # (name, prompt_tokens, last)
    ("whole_reply", 100, {"finish": "stop", "reused": 3, "prompt_read": 5}),
    ("cancel_without_read", 100, {"finish": "cancel", "reused": 3}),
    ("cancel_read_none", 100, {"finish": "cancel", "prompt_read": None, "reused": 3}),
    ("cancel_mid_read", 100, {"finish": "cancel", "reused": 3, "prompt_read": 5}),
    ("cancel_read_over_prompt", 100, {"finish": "cancel", "reused": 0, "prompt_read": 200}),
    ("cancel_no_reused_key", 3, {"finish": "cancel", "prompt_read": 5}),
    ("cancel_read_zero", 9, {"finish": "cancel", "reused": 7, "prompt_read": 0}),
    ("error_with_read", 100, {"finish": "error", "reused": 3, "prompt_read": 5}),
]
seen_cases = [
    {
        "name": name,
        "prompt_tokens": prompt_tokens,
        "last": last,
        "result": prompt_tokens_seen(prompt_tokens, last),
    }
    for name, prompt_tokens, last in SEEN_CASES
]
print(f"recorded {len(seen_cases)} prompt_tokens_seen cases")

# --- the differences the Rust side cannot carry --------------------------------

# Where the Rust record differs from the Python's row for the same request,
# with the reason. The goldens carry them so the difference is recorded, never
# silently fixed; the report carries the questions.
rust_differs = [
    {
        "item": "reused",
        "reason": (
            "RESOLVED (integrator, 2026-12-11): the route now stores the Done's own reused "
            "count, 0 included (records::figures_of_done), the way Python stores "
            "last.get(\"reused\") - a basalt DONE always carries the count. What the route "
            "cannot represent is a DONE without one (Usage.cached_tokens is a plain u32); "
            "the scripted locals whose reused is null keep their row's None through the "
            "golden harness's inline None, as Python's last = {} does."
        ),
    },
    {
        "item": "prompt_tokens without a Done",
        "reason": (
            "With no DONE line Python's row carries len(ids) - the prompt's token count, which "
            "Python tokenized in-process. The route learns the same count from the engine's "
            "Counted event, and NO production engine sends one: the basalt adapter and "
            "openai_child never do (only the fake and the test's Scripted do), so every real "
            "engine's no-Done record reads 0, not the fake's default alone. GenEvent::Done "
            "also carries no prompt_read, so the cancel-mid-read min cannot fire until an "
            "engine surfaces it."
        ),
    },
]

# --- the goldens --------------------------------------------------------------

goldens = {
    "source": "serve/service.py",
    "append_statement": [append_first, append_last],
    "requests_shown": requests_shown,
    "cases": cases,
    "requests_view": {"appended": 520, "shown": shown},
    "prompt_tokens_seen": {"cases": seen_cases},
    "rust_differs": rust_differs,
}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "goldens.json")
with open(out, "w", encoding="utf-8") as handle:
    json.dump(goldens, handle, indent=1)
    handle.write("\n")
print(f"wrote {out}")
