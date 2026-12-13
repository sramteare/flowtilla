#!/usr/bin/env python3
"""Record the golden corpora for the Rust port of BASALT's DeepSeek-V4.1 dialect.

The MF2 G2 run ports BASALT's DeepseekParser (serve/models/deepseek41.py) and the DeepSeek41 dialect.
This script RECORDS the two corpora from the Python itself: it inserts BASALT into sys.path, monkeypatches
serve.models.deepseek41.DeepseekParser.__init__/.feed/.finish and the .buf setter to record every parser
session, and runs BASALT's own dialect and context test modules in process with unittest (the runner's
stream is an io.StringIO). A call is recorded at the OUTERMOST feed/finish of the instance, with the
events the caller receives; after every recorded call a state record follows holding parser.state, so the
Rust side can compare the state after each call. DeepseekParser.feed takes no final flag: the recorded
final is always false. DeepseekParser has no ends_in_a_quote: frontend.ends_in_a_quote reads
parser.line, which this parser never sets, so only state is recorded.

A failing reference test module stops the generator with exit 1 (its recordings would not be golden). A
test module that writes files in BASALT is skipped, named in the header, and its recordings discarded.

After the reference modules the generator adds a synthetic section (synthetic_sessions()): texts no test
feeds, recorded through the same patched class in the same format, each fed in cuts of 1, 3 and 7
CHARACTERS then finished: reasoning then answer; reasoning ending in a call block (no close tag); a call
block with several invokes; string and JSON (string="false") parameters; a parameter value holding quotes,
newlines and angle brackets; malformed heads (bad invoke or parameter tag); unterminated call blocks at
finish; thinking off (starts in content); tools given vs none; stream_tools true vs false; non-ASCII text
mixing 2-, 3- and 4-byte characters. The header records the case counts.

In the files a session's calls are arrays: a feed is ["f", delta, final, events], a finish is ["x",
events], a buffer assignment (the parser.buf setter) is ["b", value], a state record is ["s", {"state":
...}]; an event is [kind, text], or [kind, text, name, arguments] when it has a call. The call's id is
left out: it is a random uuid. A session whose concatenated feed deltas exceed 8000 characters is
dropped, named in the header's dropped_over_8000_chars with its input size. Sessions are deduped per
input and trimmed to at most 3 cut patterns per input (the first, the one-character one when present,
then others in recording order), as in the qwen4 recorder.

dialect.json holds one object: the module constants of serve/models/deepseek41.py, the class attributes
of DeepSeek41, and the results of effort_level, template_kwargs, forced_opening and literal_tags over the
listed inputs — all produced by calling the real module and class (serve.models.deepseek41.DeepSeek41()),
never typed by hand. sort_keys, ensure_ascii=False, one trailing newline.

ORDER. serve/models/deepseek41.py:267-269 returns dict(sorted(tags.items(), key=lambda t: -len(t[0]))):
the longest tag first, ties in the dict's insertion order, and the tokenizer matches literal tags in that
order, so the order is part of the answer. sort_keys would write a dict alphabetical, so every
literal_tags output is recorded as list(result.items()) — an ORDERED LIST of [tag, mark] pairs. The pairs
list IS the dict's order, item for item: nothing filtered, mapped or reordered. check_dialect_order()
asserts that on every generation and on --check (a list of [tag, mark] pairs, lengths non-increasing, and
at least one record whose two equal-length controls come out in the controls' order, not alphabetical).
The other recorded dicts are plain mappings whose order carries no meaning and stay dicts:
constants.EFFORTS is read by key (an effort name maps to its value or None) and class_attributes.caps is
tested by key (a capability flag), so neither is order-bearing and neither is checked.

The literal_tags inputs include a TIE set — two controls of equal length (INVOKE_START and CALLS_START,
14 characters) plus one longer (EOS, 19) — because Python's sort is stable and the tied pair's recorded
order is the reverse of alphabetical: that is the only input that tells a stable order from a lost one.

Usage:
    BASALT/.venv/bin/python -I \
        crates/flowtilla-models/tests/data/deepseek41/gen_deepseek41_parser_corpus.py \
        --basalt BASALT [--check]

--check regenerates in memory and compares byte for byte with the files on disk; it exits 1 on the first
difference, naming it. Generation is deterministic: fixed random seeds, no clocks; tests run in loader
order and nothing ordered is sorted.
"""

from __future__ import annotations

import argparse
import copy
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
REL_SCRIPT = "crates/flowtilla-models/tests/data/deepseek41/gen_deepseek41_parser_corpus.py"
PARSER_CLASS = "DeepseekParser"
SOURCES = ["serve/models/deepseek41.py:1-273"]
RNG_SEED = 20261212

MODULES = ["test_deepseek41_dialect", "test_deepseek_context"]

CUTS = (1, 3, 7)
CUT_PATTERNS_N = 3
INPUT_CHAR_CAP = 8000

DEDUP_TEXT = ("per input (class, init args, concatenated deltas, final positions): at most N cut patterns, "
              "the first, the one-character one when present, then others in recording order")

FORMAT_TEXT = ('a session line is {"name", "class", "thinking", "tools", "stream_tools", "calls"}; '
               'calls is a list of arrays: a feed is ["f", delta, final, events] (final is always false: '
               'DeepseekParser.feed takes no final flag), a finish is ["x", events], a buffer assignment '
               '(the parser.buf setter) is ["b", value], and an ["s", {"state": ...}] record follows every '
               'recorded call holding parser.state after it (DeepseekParser has no ends_in_a_quote: '
               'frontend.ends_in_a_quote reads parser.line, which this parser never sets); '
               'a call is recorded at the outermost feed/finish of the instance and its events are the '
               'ones the caller receives; an event is [kind, text], or [kind, text, name, arguments] when '
               'it has a call; the call id is left out: it is a random uuid')

NOTE_TEXT = ('every recorded session is a DeepseekParser session: the two listed reference modules plus '
             'the synthetic section; a call id is left out: it is a random uuid')

# dialect.json inputs; the outputs come from the real module and class, never from hand.
EFFORT_INPUTS = [None, "low", "medium", "high", "max", 1, 50, 100, "x"]
TEMPLATE_INPUTS = [{}, {"preserve_reasoning": True}, {"preserve_reasoning": False},
                   {"preserve_reasoning": True, "enable_thinking": False}]
OPENING_NAMES = [None, "", "get_weather", 'we"ather']
# control token sets as serve/util/text.py's control_literals hands them to frontend.literal_tags:
# one set whose tags are already LITERAL_TAGS, one whose tags are not (new control marks), and a TIE set:
# two controls of EQUAL length (INVOKE_START and CALLS_START, 14 characters each) plus one longer
# (EOS, 19). Python's sort is stable, so the tied pair comes out in the controls' order — invoke before
# calls — which is the reverse of alphabetical, the one thing that tells a stable order from a lost one.
LITERAL_CONTROLS = [[], ["<think>", "</think>"], ["<｜DSML｜ calls>", "<｜begin▁of▁sentence｜>"],
                    ["<｜DSML｜ invoke", "<｜DSML｜ calls>", "<｜end▁of▁sentence｜>"]]

CONSTANT_NAMES = ["EOS", "THINK_END", "CALLS_START", "CALLS_END", "INVOKE_START", "INVOKE_END", "PARAM_START",
                  "PARAM_END", "CALLS_GAP", "DSML_MARK", "EFFORTS", "INVOKE_PREFIX", "PARAM_PREFIX"]
ATTRIBUTE_NAMES = ["name", "caps", "in_engine_vision", "image_pad", "image_start", "stop_texts",
                   "reasoning_close", "forced_call_ends_reply", "nothink_lead"]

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
    """An Event as a record, snapshotted now: the parser streams its arguments into the same ToolCall."""
    return {"kind": e.kind, "text": e.text,
            "call": None if e.call is None else
            {"name": e.call.name, "arguments": copy.deepcopy(e.call.arguments)}}


def patch_parser(cls):
    """Wrap __init__/feed/finish and the buf attribute so every session is recorded with the calls its
    caller makes and the state after each. DeepseekParser.feed has no final flag; buf is a plain instance
    attribute, turned into a property here so an assignment outside the parser's own methods is recorded
    (an assignment inside feed()/finish() is replayed by the parser's own code and would not fit back
    between the recorded calls)."""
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

    def feed(self, delta):
        depth = getattr(self, "_la5_depth", 0) + 1
        self._la5_depth = depth
        prev = getattr(self, "_la5_in_method", False)
        self._la5_in_method = True
        try:
            events = orig_feed(self, delta)
        finally:
            self._la5_depth = depth - 1
            self._la5_in_method = prev
        rec = getattr(self, "_la5_rec", None)
        if rec is not None and depth == 1:
            rec["calls"].append({"op": "feed", "delta": delta, "final": False,
                                 "events": [event_rec(e) for e in events]})
            rec["calls"].append({"op": "state", "state": self.state})
        return events

    def finish(self):
        depth = getattr(self, "_la5_depth", 0) + 1
        self._la5_depth = depth
        prev = getattr(self, "_la5_in_method", False)
        self._la5_in_method = True
        try:
            events = orig_finish(self)
        finally:
            self._la5_depth = depth - 1
            self._la5_in_method = prev
        rec = getattr(self, "_la5_rec", None)
        if rec is not None and depth == 1:
            rec["calls"].append({"op": "finish", "events": [event_rec(e) for e in events]})
            rec["calls"].append({"op": "state", "state": self.state})
        return events

    def buf_get(self):
        return self.__dict__["_la5_buf"]

    def buf_set(self, value):
        self.__dict__["_la5_buf"] = value
        rec = getattr(self, "_la5_rec", None)
        if rec is not None and not getattr(self, "_la5_in_method", False):
            rec["calls"].append({"op": "setbuf", "value": value})

    cls.__init__, cls.feed, cls.finish = __init__, feed, finish
    cls.buf = property(buf_get, buf_set)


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
    """Import and run one reference test module. Test output goes to the console untouched: the tests get
    the real stdout/stderr (serve.server enables faulthandler on stderr, which needs a fileno); only the
    runner's own stream is an io.StringIO."""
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


def git_head(basalt):
    return subprocess.run(["git", "-C", basalt, "log", "-1", "--format=%H"],
                          capture_output=True, text=True, check=True).stdout.strip()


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


# ---------------------------------------------------------------- synthetic sessions

CALLS = "<｜DSML｜ calls>\n"
CALLS_END = "</｜DSML｜ calls>"
TOOL = {"name": "w", "parameters": {"properties": {"p": {"type": "string"}}}}


def invoke(name, **params):
    """One invoke element as the encoder writes it; a parameter is (value, is_string) or a plain string."""
    out = f'<｜DSML｜ invoke name="{name}">\n'
    for k, v in params.items():
        value, is_str = v if isinstance(v, tuple) else (v, True)
        out += f'<｜DSML｜ parameter name="{k}" string="{"true" if is_str else "false"}">{value}' \
               f'</｜DSML｜ parameter>\n'
    return out + "</｜DSML｜ invoke>\n"


def synthetic_cases():
    """(case, text, thinking, tools, stream_tools) for the texts no reference test feeds. Each is fed in
    cuts of 1, 3 and 7 CHARACTERS, then finished."""
    return [
        ("reasoning_then_answer", "I'm\nthinking</think>\nHello, world!", True, None, True),
        ("think_end_at_start", "</think>answer", True, None, True),
        ("reasoning_into_calls", "Let me check\n\n" + CALLS
         + invoke("get_time", city="Tokyo") + CALLS_END, True, None, True),
        ("calls_without_reasoning", CALLS + invoke("get_time", city="Tokyo") + CALLS_END, True, None, True),
        ("multi_invoke", CALLS + invoke("get_time", city="Paris")
         + invoke("get_weather", city="Paris", days=("3", False)) + CALLS_END, False, None, True),
        ("string_and_json_params", CALLS + invoke("f", s=("text", True), j=('{"k": [1, 2]}', False),
                                                  bad=("not json", False)) + CALLS_END, False, None, True),
        ("quoted_param_value", CALLS + invoke("write", body=('line1\n  <b>"x"</b> \\ tab\t'
                                                             '</｜DSML｜ invoke text\nend', True)) + CALLS_END,
         False, None, True),
        ("malformed_param_tag", CALLS + '<｜DSML｜ invoke name="f">\n'
         '<｜DSML｜ parameter name="x">1</｜DSML｜ parameter>\nHello after.', False, None, True),
        ("malformed_invoke_recovery", CALLS + '<｜DSML｜ invoke name="broken">\n'
         + invoke("good", x="1") + CALLS_END, False, None, True),
        ("malformed_then_close", CALLS + '<｜DSML｜ invoke name="f">\n' + CALLS_END + "After calls.",
         False, None, True),
        ("opener_is_text", "Use <｜DSML｜ calls> to call tools.", False, None, True),
        ("garbage_after_invoke", CALLS + invoke("f", x="1") + "Done.", False, None, True),
        ("unterminated_value_string", CALLS + '<｜DSML｜ invoke name="f">\n'
         '<｜DSML｜ parameter name="s" string="true">abc', False, None, True),
        ("unterminated_value_json", CALLS + '<｜DSML｜ invoke name="f">\n'
         '<｜DSML｜ parameter name="s" string="false">{"k": [1, ', False, None, True),
        ("unterminated_invoke_open", CALLS + '<｜DSML｜ invoke name="f">\n', False, None, True),
        ("unfinished_header_at_finish", "hello <｜DSML｜ ca", False, None, True),
        ("partial_invoke_head_at_finish", CALLS + '<｜DSML｜ invoke name=', False, None, True),
        ("finish_after_invoke_closed", CALLS + '<｜DSML｜ invoke name="f"></｜DSML｜ invoke>',
         False, None, True),
        ("thinking_off", "Hello,\nworld!", False, None, True),
        ("reasoning_only", "Just thinking, no tags here.", True, None, True),
        ("tools_given", CALLS + invoke("w", p="1") + CALLS_END, False, [TOOL], True),
        ("stream_tools_true", CALLS + invoke("f", s="ab", n=("1", False)) + CALLS_END, False, None, True),
        ("stream_tools_false", CALLS + invoke("f", s="ab", n=("1", False)) + CALLS_END, False, None, False),
        ("nonascii_reasoning", "reasoning é中😀\nmid 中</think>\nanswer é中😀", True, None, True),
        ("nonascii_call", CALLS + invoke("w", p="val é中😀\nline 中") + CALLS_END, False, None, True),
        ("nonascii_partial_think_end", "thinking é中😀</thin", True, None, True),
    ]


def synthetic_sessions():
    """Record the synthetic sessions through the patched class: each case is one full text fed in cuts of
    1, 3 and 7 CHARACTERS, then finished. Returns the number of recorded sessions."""
    from serve.models import deepseek41 as d41mod
    n = 0
    for case, text, thinking, tools, stream in synthetic_cases():
        CURRENT[0] = "synthetic." + case
        for cut in CUTS:
            parser = d41mod.DeepseekParser(thinking=thinking, tools=tools, stream_tools=stream)
            chars = list(text)
            for i in range(0, len(chars), cut):
                parser.feed("".join(chars[i:i + cut]))
            parser.finish()
            n += 1
    CURRENT[0] = None
    return n


# ---------------------------------------------------------------- sessions out

def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=repr)


def feed_deltas(s):
    """The concatenation of a session's feed deltas, and the offsets in that text where a final flag was
    raised."""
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


def trim_group(group, n):
    """Indices to keep from one input's sessions (recording order): the first, the one-character pattern
    when present, then further distinct cut patterns until n distinct patterns are kept."""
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
    """The kept sessions after the dedup and the cut-pattern trim: (records, survivors_before_trim)."""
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

    groups = {}
    for s in survivors:
        groups.setdefault((s["test"].split(".")[0], input_key(s)), []).append(s)
    keep_idx = set()
    for (_mod, _key), group in groups.items():
        for i in trim_group(group, CUT_PATTERNS_N):
            keep_idx.add(id(group[i]))

    counts, kept = {}, []
    for s in survivors:
        if id(s) not in keep_idx:
            continue
        counts[s["test"]] = counts.get(s["test"], 0) + 1
        rec = {"name": "%s#%d" % (s["test"], counts[s["test"]]), "class": s["cls"],
               "thinking": s["thinking"], "tools": s["tools"], "stream_tools": s["stream_tools"],
               "calls": s["calls"]}
        kept.append(rec)
    return kept, len(survivors)


def apply_cap(sessions):
    """Drop the sessions whose concatenated feed deltas exceed INPUT_CHAR_CAP: (kept, dropped), dropped
    naming every dropped session with its input size."""
    kept, dropped = [], []
    for s in sessions:
        n = len(feed_deltas(s)[0])
        if n > INPUT_CHAR_CAP:
            dropped.append({"name": s["name"], "input_chars": n})
        else:
            kept.append(s)
    return kept, dropped


def compact_event(e):
    if e["call"] is None:
        return [e["kind"], e["text"]]
    return [e["kind"], e["text"], e["call"]["name"], e["call"]["arguments"]]


def compact_call(c):
    if c["op"] == "feed":
        return ["f", c["delta"], c["final"], [compact_event(e) for e in c["events"]]]
    if c["op"] == "setbuf":
        return ["b", c["value"]]
    if c["op"] == "state":
        return ["s", {"state": c["state"]}]
    return ["x", [compact_event(e) for e in c["events"]]]


def compact_session(s):
    out = {k: s[k] for k in ("name", "class", "thinking", "tools", "stream_tools")}
    out["calls"] = [compact_call(c) for c in s["calls"]]
    return out


# ---------------------------------------------------------------- dialect.json

def io_records(fn_name, fn, inputs, transform=None):
    recs = []
    for k, v in enumerate(inputs, 1):
        rec = {"name": "dialect.%s#%d" % (fn_name, k), "fn": fn_name, "input": v}
        try:
            out = fn(v)
            rec["output"] = transform(out) if transform is not None else out
        except Exception as e:
            rec["error"] = err_str(e)
        recs.append(rec)
    return recs


def literal_tags_pairs(result):
    """The transform for the literal_tags outputs: list(result.items()), the dict's ORDER item for item,
    as [tag, mark] pairs.

    serve/models/deepseek41.py:267-269 returns dict(sorted(tags.items(), key=lambda t: -len(t[0]))), so
    the key order is longest-tag-first with ties in the dict's insertion order, and the tokenizer matches
    literal tags in that order: the order is part of the answer. dialect.json is dumped with sort_keys,
    which would write a dict alphabetical, so the pairs are recorded as a LIST (lists keep their order).
    The pairs list IS the dict's order — nothing is filtered, mapped or reordered.
    """
    return list(result.items())


def dialect_records(d41mod):
    """One object: the module constants, the DeepSeek41 class attributes, and the four dialect methods
    over their listed inputs — every value produced by the real module and class."""
    cls = d41mod.DeepSeek41
    d = cls()
    return {
        "constants": {k: getattr(d41mod, k) for k in CONSTANT_NAMES},
        "class_attributes": {k: getattr(cls, k) for k in ATTRIBUTE_NAMES},
        "effort_level": io_records("effort_level", d.effort_level, EFFORT_INPUTS),
        "template_kwargs": io_records("template_kwargs", d.template_kwargs, TEMPLATE_INPUTS),
        "forced_opening": io_records("forced_opening", d.forced_opening, OPENING_NAMES),
        "literal_tags": io_records("literal_tags", d.literal_tags, LITERAL_CONTROLS,
                                   transform=literal_tags_pairs),
    }


def check_dialect_order(records):
    """The assertions dialect.json must satisfy about ORDER, run on every generation and on --check.

    serve/models/deepseek41.py:267-269 returns dict(sorted(tags.items(), key=lambda t: -len(t[0]))):
    the longest tag first, ties in the dict's insertion order, and the tokenizer matches literal tags in
    that order — so the order IS part of the answer. dialect.json is dumped with sort_keys=True, which
    would write a dict output alphabetical and lose it; the literal_tags outputs are therefore recorded as
    list(result.items()), a list of [tag, mark] pairs, and lists keep their order under sort_keys.

    Three assertions, one plant each (plants.sh):
      A. every literal_tags output is a non-empty list of [tag, mark] string pairs, no tag twice;
      B. the tags' lengths are non-increasing (the longest tag comes first);
      C. at least one record shows a TIE — two controls of equal length — and the tied pair comes out in
         the CONTROLS' order, not alphabetical: Python's sort is stable, and the tie case is the only
         thing that tells a stable order from an alphabetical one.

    The other recorded dicts are plain mappings whose order carries no meaning — constants.EFFORTS is
    read by key and class_attributes.caps is tested by key — so they stay dicts and are not checked.
    """
    problems = []
    recs = records["literal_tags"]
    if not recs:
        problems.append("no literal_tags records at all")
    tie_seen = False
    for rec in recs:
        name = rec["name"]
        out = rec.get("output")
        if not isinstance(out, list):
            problems.append("%s: output is a %s, want a list of [tag, mark] pairs (the dict's order)"
                            % (name, type(out).__name__))
            continue
        if not out:
            problems.append("%s: empty pairs list" % name)
            continue
        tags = []
        bad = False
        for pair in out:
            # list(result.items()) yields tuples; json.dumps writes them as JSON arrays, so both are the
            # same [tag, mark] pair as far as the file and the Rust consumer are concerned.
            if not (isinstance(pair, (list, tuple)) and len(pair) == 2
                    and isinstance(pair[0], str) and isinstance(pair[1], str)):
                problems.append("%s: %r is not a [tag, mark] pair of strings" % (name, pair))
                bad = True
                break
            tags.append(pair[0])
        if bad:
            continue
        lengths = [len(t) for t in tags]
        if lengths != sorted(lengths, reverse=True):
            problems.append("%s: tag lengths %r are not non-increasing: the longest tag must come first"
                            % (name, lengths))
        if len(set(tags)) != len(tags):
            problems.append("%s: a tag is recorded twice" % name)
        where = {c: i for i, c in enumerate(rec["input"])}
        for a, b in zip(tags, tags[1:]):
            if len(a) == len(b) and a in where and b in where:
                if where[a] > where[b]:
                    problems.append("%s: tied tags %r and %r are out of the controls' order" % (name, a, b))
                else:
                    tie_seen = True
    if not tie_seen:
        problems.append("no literal_tags record shows two controls of equal length: the stable order for "
                        "ties would not be covered")
    return problems


def dialect_text(records):
    """The dialect.json text: sort_keys, ensure_ascii=False, indent 2, one trailing newline. sort_keys is
    safe here because the only order-bearing value, the literal_tags outputs, is a list of pairs."""
    return json.dumps(records, sort_keys=True, ensure_ascii=False, indent=2) + "\n"


# ---------------------------------------------------------------- main

def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="gen_deepseek41_parser_corpus.py",
                                 description="record the DeepSeek41 parser and dialect golden corpora "
                                             "from BASALT")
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
    from serve.models import deepseek41 as d41mod
    patch_parser(d41mod.DeepseekParser)

    base_header = {
        "generated_by": REL_SCRIPT,
        "command": "BASALT/.venv/bin/python -I " + REL_SCRIPT + " --basalt BASALT",
        "basalt_commit": git_head(basalt),
        "sources": SOURCES,
    }

    baseline = git_status(basalt)
    stats, skipped = [], []
    for name in MODULES:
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

    synthetic = {"cases": len(synthetic_cases()), "cuts": list(CUTS), "sessions": synthetic_sessions()}

    sessions, before = session_records()
    sessions, dropped = apply_cap(sessions)

    def cut_patterns_per_module(sessions):
        mods = {s["name"].split(".")[0] for s in sessions}
        return {m: CUT_PATTERNS_N for m in sorted(mods)}

    header = dict(base_header)
    header["modules"] = stats
    header["skipped_modules"] = skipped
    header["dedup"] = DEDUP_TEXT
    header["format"] = FORMAT_TEXT
    header["input_char_cap"] = INPUT_CHAR_CAP
    header["dropped_over_8000_chars"] = dropped
    header["cut_patterns_per_module"] = cut_patterns_per_module(sessions)
    header["synthetic_cases"] = synthetic
    header["sessions_before"] = before
    header["sessions_after"] = len(sessions)
    header["note"] = NOTE_TEXT

    dialect = dialect_records(d41mod)
    problems = check_dialect_order(dialect)
    if problems:
        print("dialect.json order check FAILED (%d problem(s)):" % len(problems))
        for p in problems:
            print("  " + p)
        return 1

    outputs = {
        "parser_corpus.jsonl": jsonl_text(header, [compact_session(s) for s in sessions]),
        "dialect.json": dialect_text(dialect),
    }

    if args.check:
        for fn, want in outputs.items():
            p = os.path.join(HERE, fn)
            try:
                with open(p, "rb") as fh:
                    same = fh.read() == want.encode("utf-8")
            except FileNotFoundError:
                same = False
            if not same:
                print("DIFFERS: " + fn)
                return 1
        print("check ok: all files match")
        clean_pycache(os.getcwd())
        return 0

    for fn, text in outputs.items():
        with open(os.path.join(HERE, fn), "w", encoding="utf-8") as fh:
            fh.write(text)
        print("%s: %d bytes" % (fn, os.path.getsize(os.path.join(HERE, fn))))

    per_module = {}
    for s in sessions:
        mod = s["name"].split(".")[0]
        per_module[mod] = per_module.get(mod, 0) + 1
    print("sessions per test module: " + json.dumps(per_module, sort_keys=True))
    print("stream_tools on: %d" % sum(1 for s in sessions if s["stream_tools"]))
    print("with tools: %d" % sum(1 for s in sessions if s["tools"]))
    print("feed calls with final=true: %d"
          % sum(1 for s in sessions for c in s["calls"] if c["op"] == "feed" and c["final"]))
    print("state records: %d" % sum(1 for s in sessions for c in s["calls"] if c["op"] == "state"))
    for fn in outputs:
        with open(os.path.join(HERE, fn), encoding="utf-8") as fh:
            print("%s: %d lines" % (fn, sum(1 for _ in fh)))
    print("removed %d __pycache__ dirs from the worktree" % clean_pycache(os.getcwd()))
    return 0


if __name__ == "__main__":
    sys.exit(main())