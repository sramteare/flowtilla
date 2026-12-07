#!/usr/bin/env python3
"""Record the golden corpus for the Rust port of BASALT's output parser.

The next LA5 run ports BASALT's serve/frontend.py output parser (Event,
ToolCall, the call and parameter scanners, JsonPrefix, CodeTracker,
OutputParser) and the Qwen4 dialect (serve/models/qwen4.py). This script
RECORDS the corpus from the Python itself: it inserts BASALT into sys.path,
monkeypatches serve.frontend.OutputParser.__init__/.feed/.finish and
serve.models.qwen4.Qwen4Parser.feed/.finish to record every parser session,
and runs BASALT's own parser test modules in process with unittest (the
runner's stream is an io.StringIO). A call is recorded at the OUTERMOST
feed/finish of the instance, with the events the caller receives: for a
Qwen4Parser that is after its `_event_text`. finish()'s internal
`feed("", final=True)` is kept during recording as a shape-only stub (so the
dedup and the cut-pattern trimming see the same call shapes as before) and
dropped from the files: a session's calls are exactly the calls the caller
made.

A session whose class is OutputParser or Qwen4Parser goes to
parser_corpus.jsonl; sessions of the other dialects go to
parser_corpus_other.jsonl for a later run. A failing reference test module
stops the generator with exit 1 (its recordings would not be golden). A test
module that writes files in BASALT is skipped, named in the report, and its
recordings discarded.

After the reference modules the generator adds a synthetic section
(synthetic_sessions()): texts no test feeds, recorded through the same
patched classes so the format is identical and the dedup and the input cap
treat them the same. The non-ASCII cases (synthetic.nonascii.<case>) mix
2-, 3- and 4-byte characters and are fed in cuts of 1, 3 and 7 CHARACTERS
then finished, for both classes (the Qwen4 texts spell the marked tags as
the Detokenizer's marks), so the byte/code-point conversions get checked.
The py-space cases (synthetic.pyspace.<case>) feed texts holding the
U+001C-U+001F characters Python's str.strip() and regex whitespace class
count as whitespace but Rust's do not, in cuts of 1 and 3 characters, for
both classes. The header records the case counts.

In the files a session's calls are arrays: a feed is ["f", delta, final,
events], a finish is ["x", events], a buffer assignment (the parser.buf
setter) is ["b", value]; the events are the ones the caller of that outermost
call received. An event is [kind, text], or
[kind, text, name, arguments] when it has a call. The call's id is left out:
it is a random uuid. A session whose concatenated feed deltas exceed 8000
characters is dropped, named in the header's dropped_over_8000_chars with its
input size.

Usage:
    BASALT/.venv/bin/python -I \
        crates/flowtilla-models/tests/data/qwen4/gen_parser_corpus.py \
        --basalt BASALT [--check]

--check regenerates in memory and compares byte for byte with the files on
disk; it exits 1 on any difference. Generation is deterministic: tests run in
loader order, nothing ordered is sorted, and each module gets a fixed random
seed before it is imported and run.
"""

from __future__ import annotations

import argparse
import copy
import glob
import importlib
import inspect
import io
import json
import os
import random
import shutil
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REL_SCRIPT = "crates/flowtilla-models/tests/data/qwen4/gen_parser_corpus.py"
MAIN_CLASSES = ("OutputParser", "Qwen4Parser")
SOURCES = ["serve/frontend.py:842-1982", "serve/models/qwen4.py:18-142"]
RNG_SEED = 20261207

NAMED = [
    "test_qwen4_dialect",
    "test_call_in_thinking",
    "test_content_fences",
    "test_tool_param_decode",
    "test_marker_in_a_quote",
    "test_quoted_call_values",
    "test_stray_backtick",
    "test_quoted_think_end",
]

EFFORT_INPUTS = ["max", "xhigh", "high", "medium", "low", "none", "off", "", 3]

CUT_PATTERNS_N = 3
N2_MODULES_TARGET = frozenset({"test_quoted_call_values", "test_content_fences"})
N2_MODULES = N2_MODULES_TARGET
DEDUP_TEXT = ("per input (class, init args, concatenated deltas, final positions): at most N cut patterns, "
              "the first, the one-character one when present, then others in recording order")

INPUT_CHAR_CAP = 8000
FORMAT_TEXT = ('a session line is {"name", "class", "thinking", "tools", "stream_tools", "calls"}; '
               'calls is a list of arrays: a feed is ["f", delta, final, events], a finish is '
               '["x", events], a buffer assignment (the parser.buf setter) is ["b", value]; '
               'a call is recorded at the outermost feed/finish of the instance and its events are '
               'the ones the caller receives (for a Qwen4Parser, after _event_text); finish()\'s '
               'internal feed("", final=True) is not a separate record; '
               'an event is [kind, text], or [kind, text, name, arguments] '
               'when it has a call')

SESSIONS: list[dict] = []      # one entry per parser instance, in creation order
CURRENT: list = [None]         # the test a session was created in (set by NameResult / import)


def json_line(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"


def jsonl_text(header, cases):
    return json_line({"header": header}) + "".join(json_line(c) for c in cases)


def err_str(exc):
    return "%s: %s" % (type(exc).__name__, exc)


# ---------------------------------------------------------------- recording

def event_rec(e):
    """An Event as a record, snapshotted now: the Qwen4 dialect rewrites its events in place afterwards."""
    return {"kind": e.kind, "text": e.text,
            "call": None if e.call is None else
            {"name": e.call.name, "arguments": copy.deepcopy(e.call.arguments)}}


def patch_parser(frontend, qwen4_cls):
    cls = frontend.OutputParser
    orig_init, orig_feed, orig_finish = cls.__init__, cls.feed, cls.finish
    sig = inspect.signature(orig_init)

    def __init__(self, *args, **kw):
        orig_init(self, *args, **kw)
        bound = sig.bind(self, *args, **kw)
        bound.apply_defaults()
        SESSIONS.append({
            "cls": type(self).__name__,
            "thinking": bound.arguments["thinking"],
            "tools": bound.arguments["tools"],
            "stream_tools": bound.arguments["stream_tools"],
            "calls": [],
            "test": CURRENT[0] or "unknown",
        })
        self._la5_rec = SESSIONS[-1]
        self._la5_depth = 0

    def feed_on(orig, base_frame):
        """Wrap one class's feed with the per-instance depth counter: record
        only when the call returns to depth 0, the outermost one, with the
        events the caller receives (for a Qwen4Parser, after _event_text).
        A base frame nested inside the base finish is the inner
        feed("", final=True) Python's finish() makes itself: leave it as a
        shape-only stub (no events, "inner"), recorded exactly when the old
        generator recorded it, so the dedup key and the cut-pattern trimming
        see the call shapes they saw before; compact_session drops it."""

        def feed(self, delta, *, final=False):
            depth = getattr(self, "_la5_depth", 0) + 1
            self._la5_depth = depth
            prev = getattr(self, "_la5_in_method", False)
            self._la5_in_method = True
            try:
                events = orig(self, delta, final=final)
            finally:
                self._la5_depth = depth - 1
                self._la5_in_method = prev
            rec = getattr(self, "_la5_rec", None)
            if rec is not None:
                if base_frame and depth > 1 and getattr(self, "_la5_in_finish", 0) > 0:
                    rec["calls"].append({"op": "feed", "delta": delta, "final": final,
                                         "inner": True, "events": []})
                elif depth == 1:
                    rec["calls"].append({"op": "feed", "delta": delta, "final": final,
                                         "events": [event_rec(e) for e in events]})
            return events

        return feed

    def finish_on(orig, base_frame):
        """Wrap one class's finish: record only at the outermost call. The
        base frame marks the inner feed its body makes (feed_on stubs it)."""

        def finish(self):
            depth = getattr(self, "_la5_depth", 0) + 1
            self._la5_depth = depth
            prev = getattr(self, "_la5_in_method", False)
            self._la5_in_method = True
            if base_frame:
                self._la5_in_finish = getattr(self, "_la5_in_finish", 0) + 1
            try:
                events = orig(self)
            finally:
                if base_frame:
                    self._la5_in_finish -= 1
                self._la5_depth = depth - 1
                self._la5_in_method = prev
            rec = getattr(self, "_la5_rec", None)
            if rec is not None and depth == 1:
                rec["calls"].append({"op": "finish", "events": [event_rec(e) for e in events]})
            return events

        return finish

    orig_buf = cls.buf      # the property object

    def buf_set(self, value):
        orig_buf.fset(self, value)
        # Only assignments the test makes outside the parser's own methods:
        # an assignment inside feed()/finish() is replayed by the parser's
        # own code and would not fit back between the recorded calls.
        rec = getattr(self, "_la5_rec", None)
        if rec is not None and not getattr(self, "_la5_in_method", False):
            rec["calls"].append({"op": "setbuf", "value": value})

    cls.__init__, cls.feed, cls.finish = __init__, feed_on(orig_feed, True), finish_on(orig_finish, True)
    cls.buf = property(orig_buf.fget, buf_set)
    qwen4_cls.feed, qwen4_cls.finish = feed_on(qwen4_cls.feed, False), finish_on(qwen4_cls.finish, False)


# ---------------------------------------------------------------- running the reference tests

def test_short_name(test):
    parts = test.id().split(".")
    if len(parts) >= 3:
        return parts[-3] + "." + parts[-1]
    return ".".join(parts[-2:]) if len(parts) >= 2 else str(test)


class NameResult(unittest.TextTestResult):
    def startTest(self, test):
        CURRENT[0] = test_short_name(test)
        super().startTest(test)


def run_module(name):
    """Import and run one reference test module. Test output goes to the console untouched: the tests get the real
    stdout/stderr (serve.server enables faulthandler on stderr, which needs a fileno); only the runner's own
    stream is an io.StringIO."""
    random.seed(RNG_SEED)
    CURRENT[0] = name + ".import"
    try:
        module = importlib.import_module("serve.tests." + name)
    except Exception as e:
        CURRENT[0] = None
        return {"module": name, "skipped": "import failed: " + err_str(e)}, []
    suite = unittest.defaultTestLoader.loadTestsFromModule(module)
    res = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0, resultclass=NameResult).run(suite)
    CURRENT[0] = None
    st = {"module": name, "tests": res.testsRun, "failures": len(res.failures), "errors": len(res.errors)}
    return st, [(str(t), tb) for t, tb in res.failures + res.errors]


def git_status(basalt):
    return subprocess.run(["git", "-C", basalt, "status", "--porcelain"],
                          capture_output=True, text=True, check=True).stdout.splitlines()


def clean_basalt(basalt, entries):
    """Delete the untracked files a test module left in BASALT, so BASALT stays as found."""
    gone = []
    for line in entries:
        if not line.startswith("?? "):
            continue
        rel = line[3:]
        p = os.path.join(basalt, rel)
        if os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)
        elif os.path.exists(p):
            os.remove(p)
        gone.append(rel)
    return gone


# ---------------------------------------------------------------- pure function records

def fn_records(qwen4mod):
    recs = []
    q4 = qwen4mod.Qwen4()
    for k, level in enumerate(EFFORT_INPUTS, 1):
        rec = {"name": "fn.effort_level#%d" % k, "fn": "effort_level", "input": level}
        try:
            rec["output"] = q4.effort_level(level)
        except Exception as e:
            rec["error"] = err_str(e)
        recs.append(rec)

    marks = qwen4mod.MARK
    esc = lambda m: json.dumps(m)[1:-1]
    inputs = []
    for tag in marks:                                  # each mark, and each mark's JSON-escaped form
        m = marks[tag]
        inputs.append("the mark " + m + " stands for " + tag)
        inputs.append("the escaped mark " + esc(m) + " in text")
    inputs.append({"k" + marks["<tool_call>"]: [esc(marks["</think>"]), marks["</tool_call>"]]})
    inputs.append([marks["<think>"], esc(marks["</tool_call>"]), {"deep": [marks["</think>"]]}])
    for k, v in enumerate(inputs, 1):
        recs.append({"name": "fn._as_text#%d" % k, "fn": "_as_text", "input": v,
                     "output": qwen4mod._as_text(v)})
    return recs


# ---------------------------------------------------------------- synthetic sessions

NONASCII_CUTS = (1, 3, 7)
PYSPACE_CUTS = (1, 3)
TOOL_STR = {"name": "w", "parameters": {"properties": {"p": {"type": "string"}}}}
TOOL_OBJ = {"name": "w", "parameters": {"properties": {"p": {"type": "object"}}}}


def _qwen4_marks(mark, text):
    """The text with every marked tag spelled as the mark the Detokenizer
    hands the Qwen4 parser."""
    for tag in ("<think>", "</think>", "<tool_call>", "</tool_call>"):
        text = text.replace(tag, mark[tag])
    return text


def _nonascii_cases():
    """The non-ASCII cases: (case, text, thinking, tools, stream_tools), each
    text mixing e-acute (2 bytes), a CJK character (3 bytes) and an astral
    emoji (4 bytes). The texts use the base tags; a Qwen4 run spells them
    as the marks."""
    string_call = ('中前 é\n<tool_call>\n<function=w>\n<parameter=p>\nval é中😀 line 中'
                   '\n</parameter>\n</function>\n</tool_call>\nafter 😀')
    raw_call = ('<tool_call>\n<function=w>\n<parameter=p>\n{"k": "é中😀"}\n</parameter>'
                '\n</function>\n</tool_call>\ntail é')
    return [
        ("reasoning_content", "thinking é中😀\nmid 中</think>\nanswer 中😀 é", True, None, False),
        ("string_param.stream", string_call, False, [TOOL_STR], True),
        ("string_param.nostream", string_call, False, [TOOL_STR], False),
        ("raw_param", raw_call, False, [TOOL_OBJ], True),
        ("quoted_think", 'he said "é中</think>😀" and 中</think>\nanswer é', True, None, False),
        ("fenced_call", "intro é中\n```\né中😀 <tool_call> quoted 中\n```\nafter 😀\n"
                        "<tool_call>\n<function=w>\n</function>\n</tool_call>\ndone é", False, None, False),
        ("quote_before_call", 'say é中😀"\n<tool_call>\n<function=w>\n</function>\n</tool_call>\nend é',
         False, None, False),
    ]


def _pyspace_cases():
    """The py-space cases: (case, text, thinking, tools, stream_tools), each
    text holding U+001C-U+001F characters, which Python's argument-less
    str.strip/lstrip/rstrip and a str regex \\s count as whitespace (as does
    str.isspace) but Rust's trim set does not. The texts use the base tags;
    a Qwen4 run spells them as the marks."""
    return [
        # U+001C between the call opener and the function tag: the
        # lstrip()ed rest opens the call in Python, not in Rust's trim set.
        ("fs_between_tags",
         '<tool_call>\x1c<function=w>\n</function>\n</tool_call>\ntail é',
         False, None, False),
        # U+001F padding a parameter name and the function close: the
        # stripped name and the lstrip()ed candidate rest decide the end.
        ("us_name_and_func_end",
         '<tool_call>\n<function=w>\n<parameter=\x1fp\x1f>\nv\n</parameter'
         '>\n\x1f</function>\x1e\n</tool_call>\ntail é',
         False, [TOOL_STR], True),
        # A U+001D answer line before a bare fence line: its lstrip()ed form
        # and first-character isspace() decide whether the fence closes.
        ("gs_before_fence",
         'think é\n```\nthinking 中\n</think>\n\x1dé中\n```\n<tool_call>'
         '\n<function=w>\n</function>\n</tool_call>\ntail é',
         True, None, False),
        # A quoted mention inside a string parameter value whose U+001E a
        # regex \s matches: it decides the quoted-open count of the
        # following </parameter=.
        ("rs_mention",
         'plan\n<tool_call>\n<function=w>\n<parameter=p>\nsee '
         '"<function=w>\x1e<parameter=" é中\n</parameter >\n</function>'
         '\n</tool_call>\n后 中</think>\nanswer 😀',
         True, [TOOL_STR], True),
    ]


def synthetic_sessions(mark, frontend, qwen4_cls):
    """Record the synthetic sessions through the patched classes: each case
    is one full text fed in cuts of the group's CHARACTERS, then finished,
    for both classes. Returns the number of (case, class) inputs."""
    classes = {"OutputParser": frontend.OutputParser, "Qwen4Parser": qwen4_cls}
    groups = (("nonascii", _nonascii_cases(), NONASCII_CUTS),
              ("pyspace", _pyspace_cases(), PYSPACE_CUTS))
    n_inputs = 0
    for group, cases, cuts in groups:
        for case, text, thinking, tools, stream in cases:
            for kind in ("OutputParser", "Qwen4Parser"):
                fed = _qwen4_marks(mark, text) if kind == "Qwen4Parser" else text
                chars = list(fed)
                CURRENT[0] = "synthetic." + group + "." + case
                for cut in cuts:
                    parser = classes[kind](thinking=thinking, tools=tools, stream_tools=stream)
                    for i in range(0, len(chars), cut):
                        parser.feed("".join(chars[i:i + cut]))
                    parser.finish()
                n_inputs += 1
    CURRENT[0] = None
    return n_inputs


# ---------------------------------------------------------------- sessions out

def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=repr)


def feed_deltas(s):
    """The concatenation of a session's feed deltas, and the offsets in that text where a final flag was raised."""
    text = ""
    finals = []
    for c in s["calls"]:
        if c["op"] != "feed":
            continue
        text += c["delta"]
        if c.get("final"):
            finals.append(len(text))
    return text, finals


def input_key(s):
    """Everything about a session except how its input was cut into feed deltas."""
    text, finals = feed_deltas(s)
    return canonical_json([s["cls"], s["thinking"], s["tools"], s["stream_tools"], text, finals])


def cut_pattern(s):
    return tuple(len(c["delta"]) for c in s["calls"] if c["op"] == "feed")


def is_one_char(pattern):
    return bool(pattern) and all(n <= 1 for n in pattern) and any(n == 1 for n in pattern)


def n_cut_patterns(module):
    return 2 if module in N2_MODULES else CUT_PATTERNS_N


def trim_group(group, n):
    """Indices to keep from one input's sessions (recording order): the first, the one-character pattern when
    present, then further distinct cut patterns until n distinct patterns are kept."""
    keep = {0}
    patterns = [cut_pattern(group[0])]
    for i, s in enumerate(group):
        if is_one_char(cut_pattern(s)):
            p = cut_pattern(s)
            if p not in patterns:
                keep.add(i)
                patterns.append(p)
            break
    for i, s in enumerate(group):
        if len(patterns) >= n:
            break
        p = cut_pattern(s)
        if i in keep or p in patterns:
            continue
        keep.add(i)
        patterns.append(p)
    return keep


def session_records():
    survivors = []
    seen = set()
    for s in SESSIONS:
        key = json.dumps([s["cls"], s["thinking"], s["tools"], s["stream_tools"],
                          [[c["op"], c.get("delta"), c.get("final")] for c in s["calls"]]],
                         default=repr)
        if key in seen:
            continue
        seen.add(key)
        survivors.append(s)

    before_main = sum(1 for s in survivors if s["cls"] in MAIN_CLASSES)
    before_other = len(survivors) - before_main

    groups = {}
    for s in survivors:
        groups.setdefault((s["test"].split(".")[0], input_key(s)), []).append(s)
    keep_idx = set()
    for (mod, _key), group in groups.items():
        for i in trim_group(group, n_cut_patterns(mod)):
            keep_idx.add(id(group[i]))

    counts, main, other = {}, [], []
    for s in survivors:
        if id(s) not in keep_idx:
            continue
        counts[s["test"]] = counts.get(s["test"], 0) + 1
        rec = {"name": "%s#%d" % (s["test"], counts[s["test"]]), "class": s["cls"],
               "thinking": s["thinking"], "tools": s["tools"], "stream_tools": s["stream_tools"],
               "calls": s["calls"]}
        (main if s["cls"] in MAIN_CLASSES else other).append(rec)
    return main, other, before_main, before_other


def compact_event(e):
    if e["call"] is None:
        return [e["kind"], e["text"]]
    return [e["kind"], e["text"], e["call"]["name"], e["call"]["arguments"]]


def compact_call(c):
    if c["op"] == "feed":
        return ["f", c["delta"], c["final"], [compact_event(e) for e in c["events"]]]
    if c["op"] == "setbuf":
        return ["b", c["value"]]
    return ["x", [compact_event(e) for e in c["events"]]]


def compact_session(s):
    out = dict(s)
    # The stub of finish()'s inner feed shaped the dedup and the trimming but
    # is not a call the caller made: it never reaches the file.
    out["calls"] = [compact_call(c) for c in s["calls"] if not c.get("inner")]
    return out


def apply_cap(sessions):
    """Drop the sessions whose concatenated feed deltas exceed INPUT_CHAR_CAP: (kept, dropped), dropped naming
    every dropped session with its input size."""
    kept, dropped = [], []
    for s in sessions:
        n = len(feed_deltas(s)[0])
        if n > INPUT_CHAR_CAP:
            dropped.append({"name": s["name"], "input_chars": n})
        else:
            kept.append(s)
    return kept, dropped


# ---------------------------------------------------------------- main

def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="gen_parser_corpus.py",
                                 description="record the output parser golden corpus from BASALT")
    ap.add_argument("--basalt", required=True)
    ap.add_argument("--check", action="store_true")
    return ap.parse_args(argv)


def clean_pycache(root):
    n = 0
    for dirpath, dirnames, _files in os.walk(root):
        for d in list(dirnames):
            if d == "__pycache__":
                shutil.rmtree(os.path.join(dirpath, d), ignore_errors=True)
                n += 1
    return n


def main(argv=None):
    args = parse_args(argv)
    sys.dont_write_bytecode = True
    basalt = os.path.abspath(args.basalt)
    sys.path.insert(0, basalt)
    from serve import frontend
    from serve.models import qwen4 as qwen4mod
    patch_parser(frontend, qwen4mod.Qwen4Parser)

    mods = list(NAMED)
    for path in sorted(glob.glob(os.path.join(basalt, "serve", "tests", "test_*.py"))):
        name = os.path.basename(path)[:-3]
        if name in mods:
            continue
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
        if ".parser(" in src or "OutputParser(" in src:
            mods.append(name)

    commit = subprocess.run(["git", "-C", basalt, "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    base_header = {
        "generated_by": REL_SCRIPT,
        "command": "BASALT/.venv/bin/python -I " + REL_SCRIPT + " --basalt BASALT",
        "basalt_commit": commit,
        "sources": SOURCES,
    }

    baseline = git_status(basalt)
    stats, skipped = [], []
    for name in mods:
        n0 = len(SESSIONS)
        st, tbs = run_module(name)
        fresh = sorted(set(git_status(basalt)) - set(baseline))
        if fresh:
            gone = clean_basalt(basalt, fresh)
            del SESSIONS[n0:]
            st = {"module": name, "skipped": "wrote files in BASALT (removed): " + ", ".join(gone)}
        if not st.get("skipped") and (st["failures"] or st["errors"]):
            print("FAILING reference test module: %s (%d failures, %d errors)"
                  % (name, st["failures"], st["errors"]))
            for t, tb in tbs:
                print(t)
                print(tb)
            return 1
        (skipped if st.get("skipped") else stats).append(st)
        print("%s: %s" % (name, st.get("skipped") if st.get("skipped")
                          else "%d tests, %d failures, %d errors" % (st["tests"], st["failures"], st["errors"])))

    synthetic_inputs = synthetic_sessions(qwen4mod.MARK, frontend, qwen4mod.Qwen4Parser)

    main_sessions, other_sessions, main_before, other_before = session_records()
    main_sessions, main_dropped = apply_cap(main_sessions)
    other_sessions, other_dropped = apply_cap(other_sessions)

    def cut_patterns_per_module(sessions):
        mods = {s["name"].split(".")[0] for s in sessions}
        return {m: n_cut_patterns(m) for m in sorted(mods)}

    header = dict(base_header)
    header["modules"] = stats
    header["skipped_modules"] = skipped
    header["other_sessions_file"] = "parser_corpus_other.jsonl"
    header["dedup"] = DEDUP_TEXT
    header["format"] = FORMAT_TEXT
    header["input_char_cap"] = INPUT_CHAR_CAP
    header["dropped_over_8000_chars"] = main_dropped
    header["cut_patterns_per_module"] = cut_patterns_per_module(main_sessions)
    header["synthetic_cases"] = synthetic_inputs
    header["sessions_before"] = main_before
    header["sessions_after"] = len(main_sessions)
    header["note"] = ("sessions of parser classes other than OutputParser and Qwen4Parser are recorded in "
                      "parser_corpus_other.jsonl for a later run; a call's id is left out: it is a random uuid")
    other_header = dict(base_header)
    other_header["dedup"] = DEDUP_TEXT
    other_header["format"] = FORMAT_TEXT
    other_header["input_char_cap"] = INPUT_CHAR_CAP
    other_header["dropped_over_8000_chars"] = other_dropped
    other_header["cut_patterns_per_module"] = cut_patterns_per_module(other_sessions)
    other_header["sessions_before"] = other_before
    other_header["sessions_after"] = len(other_sessions)
    other_header["note"] = ("parser sessions of classes other than OutputParser and Qwen4Parser, recorded for a "
                            "later run; the Rust port covers OutputParser and Qwen4Parser only")
    outputs = {
        "parser_corpus.jsonl": jsonl_text(header,
                                          [compact_session(s) for s in main_sessions] + fn_records(qwen4mod)),
        "parser_corpus_other.jsonl": jsonl_text(other_header,
                                                [compact_session(s) for s in other_sessions]),
    }

    if args.check:
        bad = False
        for fn, want in outputs.items():
            p = os.path.join(HERE, fn)
            try:
                with open(p, "rb") as fh:
                    same = fh.read() == want.encode("utf-8")
            except FileNotFoundError:
                same = False
            if not same:
                bad = True
                print("DIFFERS: " + fn)
        if bad:
            return 1
        print("check ok: all files match")
        clean_pycache(os.getcwd())
        return 0

    for fn, text in outputs.items():
        with open(os.path.join(HERE, fn), "w", encoding="utf-8") as fh:
            fh.write(text)
        print("%s: %d bytes" % (fn, os.path.getsize(os.path.join(HERE, fn))))

    per_class, per_module = {}, {}
    for s in main_sessions + other_sessions:
        per_class[s["class"]] = per_class.get(s["class"], 0) + 1
    for s in main_sessions:
        mod = s["name"].split(".")[0]
        per_module[mod] = per_module.get(mod, 0) + 1
    print("sessions per class: " + json.dumps(per_class, sort_keys=True))
    print("sessions per test module (parser_corpus.jsonl): " + json.dumps(per_module, sort_keys=True))
    print("stream_tools on: %d" % sum(1 for s in main_sessions if s["stream_tools"]))
    print("with tools: %d" % sum(1 for s in main_sessions if s["tools"]))
    print("feed calls with final=true: %d"
          % sum(1 for s in main_sessions for c in s["calls"] if c["op"] == "feed" and c["final"]))
    for fn in outputs:
        with open(os.path.join(HERE, fn), encoding="utf-8") as fh:
            print("%s: %d lines" % (fn, sum(1 for _ in fh)))
    print("removed %d __pycache__ dirs from the worktree" % clean_pycache(os.getcwd()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
