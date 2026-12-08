#!/usr/bin/env python3
"""Generate the LA7 Shaper corpus: sessions recorded from the REAL Service.run under a scripted engine.

Run (from the worktree):
  BASALT/.venv/bin/python -I -B crates/flowtilla-engine/tests/data/shaping_la7/gen_shaper_corpus.py --basalt BASALT

Writes shaper_corpus.jsonl next to this file. `--check` re-runs and compares byte for byte.
Deterministic: no timings, no uuid ids. The generator never writes into BASALT (-B, totals_path None).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
REL_SCRIPT = "crates/flowtilla-engine/tests/data/shaping_la7/gen_shaper_corpus.py"
OUT_FILE = "shaper_corpus.jsonl"

CTX = 4096
FORMAT_TEXT = (
    "line 1 is {\"header\": {...}}; then one session per line. A session is {\"name\": str, "
    "\"inputs\": {...}, \"passes\": [...], \"events\": [...], \"done\": {...}}. "
    "\"inputs\": {\"prompt\": [ids], \"thinking\": bool, \"max_new\": int, \"sampling\": object, "
    "\"tools\": [...], \"force\": null | str, \"svc\": object}. \"svc\" is the Service attributes set on the "
    "Service right after it is constructed (attr name to value); {} when none. \"engine\" is only "
    "present for prompt-adaptive sessions: {\"adapt\": [thought, answer, end_in_thought]}, the engine "
    "option it was built with. A pass is "
    "{\"cap_asked\": int, \"prompt\": [ids], "
    "\"yielded\": [ids], \"drained\": bool, \"settled\": null | [int, int], "
    "\"soft_seen_after\": null | int, \"heartbeats\": int, \"held\": int}: the ids the engine was "
    "given, what it yielded in order, whether its generator ran to the end (drained false = closed "
    "early), the settled [counted, max_new] of a clipped text prompt, the number of tokens yielded "
    "before stop_soon was first seen set, the number of `None` heartbeats it yielded (a text prompt "
    "gets one right after the settle, before any token; they are not in \"yielded\"), and the "
    "number of tokens the engine HOLDS after the pass: all the tokens of every window it started, a "
    "window being decoded before its first token is out (with no window, the tokens it yielded). "
    "An event is {\"kind\": \"event\" | \"ping\", \"tag\": "
    "{\"pass\": int, \"k\": int} | {\"extras\": true} | {\"finish\": true}}, plus the Event's own "
    "kind as \"event\": \"content\" | \"reasoning\" | \"tool_call\", its \"text\", and "
    "\"name\"/\"arguments\" for a tool_call (the call's id is left out: random uuid). tag {pass, k} "
    "names the engine pass and the index of the last engine token yielded before the event; "
    "\"extras\" is text the SERVER wrote between passes (a close); \"finish\" follows the last "
    "pass. \"done\" is the run's done dict of S2380-2384 with its \"timings\" field dropped."
)


def json_line(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"


def engine_classes():
    """`ScriptEngine` over `MockEngine`: per-pass scripts of token ids, an optional window so a soft
    stop lands on a window end, an optional settled cap for a clipped text prompt, an optional
    `ask_before` k that sets `live.answer_now` before the k-th token. It records per pass: the prompt
    ids, `cap_asked`, the settled values, every id yielded, `drained` and `soft_seen_after`.

    Two classes, identical but for the signature: `Soft` has `stop_soon` (the soft-stop case), `Hard`
    has none (the `HardEngine` case of test_budget_wrap.py L183).

    Instead of `scripts` an engine can take `adapt=(thought, answer, end_in_thought)`: a prompt-adaptive
    engine (the `ThinkingEngine` of test_server.py L3068-3092) that builds each pass's tokens from the
    prompt it was given instead of replaying a script. And `clip_cap=N`: the `clipped` wrapper of
    test_server.py L3388-3399 (L3381), a text prompt's engine cutting the cap it was asked for to N."""
    from serve.engine.mock import MockEngine

    class _Engine(MockEngine):
        takes_text = True
        soft = False

        def __init__(self, tok, scripts, max_context=CTX, window=0, ask_before=None, takes_text=False,
                     adapt=None, clip_cap=None):
            super().__init__(tok, "x", max_context=max_context)
            self.takes_text = takes_text
            self.scripts_ids = [list(s) for s in scripts] if scripts is not None else []
            self.adapt = adapt
            self.clip_cap = clip_cap
            self.window = window
            self.ask_before = ask_before
            self.passes = []
            self.live = None
            self.in_pass = False
            self.turn = 0
            self.yielded_now = 0

        def _gen(self, ids, max_new, sampling, cancel, stop_soon):
            self.in_pass = True
            self.yielded_now = 0
            # the prompt ids of a text prompt are recorded after the pass converts them: `ids.ids()` counts the
            # prompt (sets `n`), and a counting engine must find `n` still None at its first heartbeat
            rec = {"cap_asked": max_new, "prompt": list(ids) if isinstance(ids, list) else None,
                   "yielded": [], "drained": False, "settled": None, "soft_seen_after": None,
                   "heartbeats": 0, "held": 0}
            self.passes.append(rec)
            k = 0
            try:
                if not isinstance(ids, list):
                    if self.clip_cap is not None:
                        # the `clipped` wrapper of test_server.py L3392-3398 (L3381): a heartbeat first (BEFORE
                        # the count: ids.n is still None), then the count and the engine's own cap, then the ids
                        yield None                              # L3394: waiting for the engine's prompt count
                        n = len(ids.ids())                      # L3395
                        ids.set_counted(n, self.clip_cap)       # L3395: the service learns count and cap
                        max_new = rec["cap_asked"] = self.clip_cap   # L3396: the pass runs with the clipped cap
                        rec["settled"] = [n, self.clip_cap]
                        yield None                              # L3397: the PT heartbeat
                        rec["heartbeats"] = 2
                        ids = ids.ids()                         # L3398: the original generate gets the ids list
                    else:
                        n = len(ids.ids())
                        if ids.clip:
                            if max_new > self.max_context - CTX_SLACK - n:
                                max_new = rec["cap_asked"] = self.max_context - CTX_SLACK - n
                            rec["settled"] = [n, max_new]
                            ids.set_counted(n, max_new)
                        elif max_new > self.max_context - CTX_SLACK - n:
                            raise ValueError(ids.explain(
                                "context_overflow prompt=%d max_new=%d context=%d: too long"
                                % (n, max_new, self.max_context)))
                        rec["heartbeats"] = 1     # WindowEngine L45: the heartbeat right after the settle, no token yet
                        yield None
                        ids = ids.ids()
                    rec["prompt"] = list(ids)
                self.requests.append((list(ids), dict(sampling or {})))
                self.last_prompt = list(ids)
                script = (self._adapt_script(ids) if self.adapt is not None
                          else self.scripts_ids[min(self.turn, len(self.scripts_ids) - 1)])
                self.turn += 1
                toks = script[:max_new]      # ThinkingEngine L3089: the tokens cut to max_new
                step = self.window or (len(toks) or 1)    # no window: the whole script is one window
                for w in range(0, len(toks), step):
                    window = toks[w:w + step]
                    if self.window:
                        # WindowEngine L56: a window is decoded before any of it is out, so the engine holds all of
                        # it from the moment it starts it
                        rec["held"] = w + len(window)
                    for t in window:
                        if cancel.is_set():
                            return
                        if self.ask_before is not None and k == self.ask_before and self.live is not None:
                            self.live.answer_now.set()
                        rec["yielded"].append(t)  # the bookkeeping is before the yield: a consumer that stops here
                        k += 1                    # leaves the generator suspended at the token, already delivered
                        self.yielded_now = k
                        if not self.window:
                            rec["held"] = k       # no window: the engine holds exactly what it has written
                        yield t
                        if stop_soon is not None and stop_soon.is_set():
                            if rec["soft_seen_after"] is None:
                                rec["soft_seen_after"] = k
                            if not self.window:
                                return            # no window: the check is per token, after the token
                    if stop_soon is not None and stop_soon.is_set():
                        # WindowEngine L60-61: a window is only ever checked once it is wholly out, so the first
                        # window always goes out even when the flag was already set before the first token
                        if rec["soft_seen_after"] is None:
                            rec["soft_seen_after"] = k
                        if self.window:
                            return
                rec["drained"] = True
            except GeneratorExit:
                rec["drained"] = False
                raise
            finally:
                self.in_pass = False

        def _adapt_script(self, ids):
            """Each pass's tokens the way `ThinkingEngine.generate` builds them (test_server.py L3082-3089):
            decode the prompt and continue from it; the caller cuts the result to max_new (L3089)."""
            thought, answer, end_in_thought = self.adapt
            text = self.tok.decode(ids)                                # L3082
            if text.endswith("</think>\n\n"):                          # L3083
                text = answer                                          # L3084
            else:   # L3085: a pass that continues an earlier one picks up where its prompt ends
                full = thought + ("" if end_in_thought else "</think>\n\n" + answer)   # L3086
                said = text.split("<think>\n")[-1] if "<think>\n" in text else ""      # L3087
                text = full[len(said):] if full.startswith(said) else full             # L3088
            return self.tok.encode(text) + self.tok.encode("<|im_end|>", parse_special=True)  # L3089

    class Soft(_Engine):
        soft = True

        def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None):
            yield from self._gen(ids, max_new, sampling, cancel, stop_soon)

    class Hard(_Engine):
        soft = False

        def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
            yield from self._gen(ids, max_new, sampling, cancel, None)

    return Soft, Hard


def strip_timings(d):
    """The done dict without its timings: S2380-2381 is the only field that carries them (and with them every
    wall-clock reading), so the rest of the dict records."""
    return {k: v for k, v in d.items() if k != "timings"}


def ev_rec(ev):
    """A Python `Event` as a record; the tool_call id is left out (random uuid)."""
    rec = {"kind": "event", "event": ev.kind, "text": ev.text}
    if getattr(ev, "call", None) is not None:
        rec["name"] = ev.call.name
        rec["arguments"] = ev.call.arguments
    return rec


def record_session(svc, engine, ids, thinking, tools, max_new, sampling, force=None, live=None):
    """Run the REAL `Service.run` and tag every item it yields."""
    cancel = threading.Event()
    engine.live = live
    events, done = [], None
    gen = svc.run(ids, thinking, tools, max_new, sampling, cancel, force=force, live=live)
    while True:
        try:
            kind, payload = next(gen)
        except StopIteration:
            break
        if kind == "done":
            done = strip_timings(dict(payload))
            events.append({"kind": "event", "event": "done", "tag": {"finish": True}})
            break
        tag = ({"pass": len(engine.passes) - 1, "k": engine.yielded_now - 1} if engine.in_pass
               else {"extras": True})
        if kind == "ping":
            events.append({"kind": "ping", "tag": tag})
            continue
        rec = ev_rec(payload)
        rec["tag"] = tag
        events.append(rec)
    return events, done


def text_of(events, kind):
    """The answer/thinking text a client sees: every content (or reasoning) event concatenated. Server-written
    extras count too, exactly as the HTTP reply's text does."""
    return "".join(e.get("text") or "" for e in events if e["kind"] == "event" and e.get("event") == kind)


def finish_of(done):
    return done.get("finish") if done else None


def ids_of(tok, text):
    return tok.encode(text, parse_special=True)


# --- scenario inputs: the engine's script per pass, as the Python test's fake would have written it ---------------

STOPS_ANSWER = "alpha END beta STOP gamma"                # test_server.py StopStrings.ANSWER (L511)
TE_ANSWER = "The answer is 4."                            # test_server.py ThinkingEngine.ANSWER (L3071)
TE_THOUGHT = "Let me think step by step about two plus two. " * 4
WE_THOUGHT = "Weighing each option in turn. " * 40        # test_budget_wrap.py WindowEngine.THOUGHT (L25)
WE_ANSWER = "The answer is 4."                            # test_budget_wrap.py WindowEngine.ANSWER (L26)
IM_END = "<|im_end|>"


def scen_cut(ctx):
    """test_server.py L558 test_cut_at_the_stop_string."""
    tok = ctx["tok"]
    script = ids_of(tok, "</think>\n\n" + STOPS_ANSWER) + ids_of(tok, IM_END)
    eng = ctx["Hard"](tok, [script])
    return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=400,
                sampling={"stop": ["END"]})


def check_cut(ctx, sess):
    """test_server.py L562-564: the text is "alpha ", finish "stop"; L570 the engine stopped early."""
    got = []
    if text_of(sess["events"], "content") != "alpha ":
        got.append("content=%r" % text_of(sess["events"], "content"))
    if finish_of(sess["done"]) != "stop":
        got.append("finish=%r" % finish_of(sess["done"]))
    yielded = sum(len(p["yielded"]) for p in sess["passes"])
    if not yielded < len("</think>\n\n" + STOPS_ANSWER):
        got.append("yielded=%d not < %d" % (yielded, len("</think>\n\n" + STOPS_ANSWER)))
    return got


def scen_first_of_several(ctx):
    """test_server.py L574 test_the_first_of_several."""
    tok = ctx["tok"]
    script = ids_of(tok, "</think>\n\n" + STOPS_ANSWER) + ids_of(tok, IM_END)
    eng = ctx["Hard"](tok, [script])
    return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=400,
                sampling={"stop": ["STOP", "beta", "zzz"]})


def check_first_of_several(ctx, sess):
    """test_server.py L578 the text is "alpha END "; L580 the earliest stop ("beta") wins."""
    got = []
    if text_of(sess["events"], "content") != "alpha END ":
        got.append("content=%r" % text_of(sess["events"], "content"))
    if finish_of(sess["done"]) != "stop":
        got.append("finish=%r" % finish_of(sess["done"]))
    if sess["done"].get("stop_sequence") != "beta":
        got.append("stop_sequence=%r" % sess["done"].get("stop_sequence"))
    return got


def scen_budget_off(ctx):
    """test_server.py L3154 test_off_by_default: no budget, the thinking ends on its own."""
    tok = ctx["tok"]
    script = ids_of(tok, TE_THOUGHT + "</think>\n\n" + TE_ANSWER) + ids_of(tok, IM_END)
    eng = ctx["Hard"](tok, [script])
    return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=600, sampling={})


def check_budget_off(ctx, sess):
    """test_server.py L3157-3159: reasoning_content is the whole THOUGHT, content the ANSWER; L3160-3168
    `assert_one_reply`: every pass after the first extends the one before with nothing the server inserted."""
    tok = ctx["tok"]
    got = []
    if text_of(sess["events"], "reasoning") != TE_THOUGHT:
        got.append("reasoning=%r" % text_of(sess["events"], "reasoning"))
    if text_of(sess["events"], "content") != TE_ANSWER:
        got.append("content=%r" % text_of(sess["events"], "content"))
    ps = [p["prompt"] for p in sess["passes"]]
    for a, b in zip(ps, ps[1:]):
        if b[:len(a)] != a:
            got.append("a pass does not extend the one before")
        if REASONING_CLOSE in tok.decode(b[len(a):]):
            got.append("the server closed the thinking between the passes")
    return got


def scen_budget_wraps(ctx):
    """test_server.py L3194 test_the_budget_wraps_up_the_thinking: reasoning_budget_tokens 20."""
    tok = ctx["tok"]
    p0 = ids_of(tok, TE_THOUGHT + "</think>\n\n" + TE_ANSWER) + ids_of(tok, IM_END)
    p1 = ids_of(tok, TE_ANSWER) + ids_of(tok, IM_END)
    eng = ctx["Hard"](tok, [p0, p1])
    return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=600,
                sampling={"reasoning_budget_tokens": 20})


def check_budget_wraps(ctx, sess):
    """test_server.py L3197-3205: THOUGHT[:20] + the wrap-up sentence, then the ANSWER, and the second prompt is the
    first plus THOUGHT[:20] plus REASONING_WRAP_UP."""
    tok = ctx["tok"]
    got = []
    wrap = REASONING_WRAP_UP.split("</think>")[0]
    if text_of(sess["events"], "reasoning") != TE_THOUGHT[:20] + wrap:
        got.append("reasoning=%r" % text_of(sess["events"], "reasoning"))
    if text_of(sess["events"], "content") != TE_ANSWER:
        got.append("content=%r" % text_of(sess["events"], "content"))
    if finish_of(sess["done"]) != "stop":
        got.append("finish=%r" % finish_of(sess["done"]))
    extra = tok.encode(REASONING_WRAP_UP, parse_special=True)
    ps = [p["prompt"] for p in sess["passes"]]
    if len(ps) < 2:
        got.append("passes=%d" % len(ps))
    elif ps[1] != ps[0] + tok.encode(TE_THOUGHT[:20]) + extra:
        got.append("second prompt is not first + THOUGHT[:20] + wrap-up")
    return got


def scen_budget_caps_pass(ctx):
    """test_server.py L3209 test_the_budget_caps_the_engine_pass."""
    return scen_budget_wraps(ctx)


def check_budget_caps_pass(ctx, sess):
    """test_server.py L3213 the first pass asks for the budget's tokens only: caps[0] == 20."""
    got = []
    if sess["passes"][0]["cap_asked"] != 20:
        got.append("cap_asked=%r" % sess["passes"][0]["cap_asked"])
    return got


LOOPED = "Let me see. " + "0" * 400                       # test_server.py L3228-3229


def scen_loop_guard(ctx):
    """test_server.py L3225 test_a_token_repeated_in_the_thinking_ends_it."""
    tok = ctx["tok"]
    script = ids_of(tok, LOOPED + "</think>\n\n" + TE_ANSWER) + ids_of(tok, IM_END)
    p1 = ids_of(tok, TE_ANSWER) + ids_of(tok, IM_END)
    eng = ctx["Hard"](tok, [script, p1])
    return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=2000, sampling={})


def check_loop_guard(ctx, sess):
    """test_server.py L3232-3238: 256 repeats then the close sentence, the ANSWER, and the second prompt is the first
    plus "Let me see. " + "0"*256 plus REASONING_CLOSE."""
    tok = ctx["tok"]
    got = []
    said = "Let me see. " + "0" * 256
    if text_of(sess["events"], "reasoning") != said + REASONING_CLOSE.split("</think>")[0]:
        got.append("reasoning=%r" % text_of(sess["events"], "reasoning"))
    if text_of(sess["events"], "content") != TE_ANSWER:
        got.append("content=%r" % text_of(sess["events"], "content"))
    if finish_of(sess["done"]) != "stop":
        got.append("finish=%r" % finish_of(sess["done"]))
    ps = [p["prompt"] for p in sess["passes"]]
    if len(ps) < 2:
        got.append("passes=%d" % len(ps))
    elif ps[1] != ps[0] + tok.encode(said) + tok.encode(REASONING_CLOSE, parse_special=True):
        got.append("second prompt is not first + the run + close")
    return got


def scen_turn_ended(ctx):
    """test_server.py L3264 test_a_turn_ended_while_thinking_is_closed_and_answered: end_in_thought."""
    tok = ctx["tok"]
    p0 = ids_of(tok, TE_THOUGHT) + ids_of(tok, IM_END)
    p1 = ids_of(tok, TE_ANSWER) + ids_of(tok, IM_END)
    eng = ctx["Hard"](tok, [p0, p1])
    return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=600, sampling={})


def check_turn_ended(ctx, sess):
    """test_server.py L3268-3274: the thinking stripped equals THOUGHT stripped, the ANSWER follows, and the second
    prompt is the first plus THOUGHT plus REASONING_CLOSE (the end token dropped)."""
    tok = ctx["tok"]
    got = []
    if text_of(sess["events"], "reasoning").strip() != TE_THOUGHT.strip():
        got.append("reasoning=%r" % text_of(sess["events"], "reasoning"))
    if text_of(sess["events"], "content") != TE_ANSWER:
        got.append("content=%r" % text_of(sess["events"], "content"))
    if finish_of(sess["done"]) != "stop":
        got.append("finish=%r" % finish_of(sess["done"]))
    ps = [p["prompt"] for p in sess["passes"]]
    if len(ps) < 2:
        got.append("passes=%d" % len(ps))
    elif ps[1] != ps[0] + tok.encode(TE_THOUGHT) + tok.encode(REASONING_CLOSE, parse_special=True):
        got.append("second prompt is not first + THOUGHT + close")
    return got


def scen_soft_window(ctx):
    """test_budget_wrap.py L113 test_the_first_pass_stops_on_the_budget_token: a soft stop with a window."""
    tok = ctx["tok"]
    script = ids_of(tok, WE_THOUGHT + "</think>\n\n" + WE_ANSWER) + ids_of(tok, IM_END)
    p1 = ids_of(tok, WE_ANSWER) + ids_of(tok, IM_END)
    eng = ctx["Soft"](tok, [script, p1], max_context=2048, window=7, takes_text=True)
    return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=300, sampling={})


def check_soft_window(ctx, sess):
    """test_budget_wrap.py L121 the first pass gave the budget's tokens (`len(passes[0][1]) - len(passes[0][0])`),
    L115-120 the thinking is THOUGHT[:budget] with the ANSWER after it, L122 `assert_extends` (L82-89)."""
    got = []
    budget = 150 - ctx["svc"].wrap_up_cost()
    if budget % 7 == 0:
        got.append("budget=%d is a window multiple" % budget)
    think = thinking_text(sess)
    if think != WE_THOUGHT[:budget]:
        got.append("thinking=%r (len %d, want %d)" % (think[:40], len(think), budget))
    if text_of(sess["events"], "content") != WE_ANSWER:
        got.append("content=%r" % text_of(sess["events"], "content"))
    passes = sess["passes"]
    if passes[0]["held"] != budget:
        got.append("pass0 held=%d, want %d" % (passes[0]["held"], budget))
    if len(passes) < 2:
        got.append("passes=%d, the budget did not close the thinking in a second pass" % len(passes))
    for prev, nxt in zip(passes, passes[1:]):
        held = prev["prompt"] + prev["yielded"][:prev["held"]]
        if prev["held"] > len(prev["yielded"]):
            got.append("the recording cannot show what the engine held: held=%d over %d yielded"
                       % (prev["held"], len(prev["yielded"])))
        elif len(nxt["prompt"]) - len(held) < 0:
            got.append("the next prompt is shorter than the engine's state")
        elif nxt["prompt"][:len(held)] != held:
            got.append("the next prompt does not extend what the engine holds")
    return got


def thinking_text(sess):
    """test_budget_wrap.py's `thinking` (L96-105): the reasoning without the server's closing text."""
    said = text_of(sess["events"], "reasoning")
    wrap, close = REASONING_WRAP_UP, REASONING_CLOSE
    if wrap and wrap.endswith(close):
        kept = wrap[:-len(close)] + "\n"
        if said.endswith(kept):
            return said[:-len(kept)]
    return said[:-1] if said.endswith("\n") else said


def scen_prefix_not_stop(ctx):
    """test_server.py L587 test_a_prefix_that_is_not_a_stop_is_sent: "ENDX" begins like "END" but is not a stop."""
    tok = ctx["tok"]
    script = ids_of(tok, "</think>\n\n" + STOPS_ANSWER) + ids_of(tok, IM_END)
    eng = ctx["Hard"](tok, [script])
    return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=400,
                sampling={"stop": ["ENDX", "gammaZ"]})


def check_prefix_not_stop(ctx, sess):
    """test_server.py L592-595: the whole ANSWER is sent, finish "stop", no stop_sequence."""
    got = []
    if text_of(sess["events"], "content") != STOPS_ANSWER:
        got.append("content=%r" % text_of(sess["events"], "content"))
    if finish_of(sess["done"]) != "stop":
        got.append("finish=%r" % finish_of(sess["done"]))
    if sess["done"].get("stop_sequence") is not None:
        got.append("stop_sequence=%r" % sess["done"].get("stop_sequence"))
    return got


def scen_parser_finish_stop(ctx):
    """test_server.py L624: trailing newlines held by the parser; max_tokens cuts after them, stop ["\\n\\n"]."""
    tok = ctx["tok"]
    script = ids_of(tok, "abc\n\nxyz") + ids_of(tok, IM_END)
    eng = ctx["Hard"](tok, [script])
    return dict(engine=eng, kwargs={"enable_thinking": False}, max_new=5, sampling={"stop": ["\n\n"]})


def check_parser_finish_stop(ctx, sess):
    """test_server.py L646-647: finish "stop" (not "length"), the content is "abc"."""
    got = []
    if text_of(sess["events"], "content") != "abc":
        got.append("content=%r" % text_of(sess["events"], "content"))
    if finish_of(sess["done"]) != "stop":
        got.append("finish=%r" % finish_of(sess["done"]))
    return got


SHORT_RUN_THOUGHT = "Let me see. " + "0" * 255 + "1" + "0" * 255       # test_server.py L3240
SHORT_RUN_ANSWER = "0" * 600                                            # test_server.py L3241


def scen_short_run_stays(ctx):
    """test_server.py L3239: no run of one token reaches the 256 safeguard, so the thinking and the answer stay."""
    tok = ctx["tok"]
    script = ids_of(tok, SHORT_RUN_THOUGHT + "</think>\n\n" + SHORT_RUN_ANSWER) + ids_of(tok, IM_END)
    eng = ctx["Hard"](tok, [script])
    return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=2000, sampling={})


def check_short_run_stays(ctx, sess):
    """test_server.py L3245-3246: reasoning the THOUGHT, content 600 zeros, and one pass (one prompt)."""
    got = []
    if text_of(sess["events"], "reasoning") != SHORT_RUN_THOUGHT:
        got.append("reasoning=%r" % text_of(sess["events"], "reasoning"))
    if text_of(sess["events"], "content") != SHORT_RUN_ANSWER:
        got.append("content=%r" % text_of(sess["events"], "content"))
    if len(sess["passes"]) != 1:
        got.append("passes=%d" % len(sess["passes"]))
    return got


def scen_loop_off(ctx):
    """test_server.py L3248: thinking_loop_tokens 0 turns the safeguard off, so a 400-run of one token stays."""
    tok = ctx["tok"]
    script = ids_of(tok, LOOPED + "</think>\n\n" + TE_ANSWER) + ids_of(tok, IM_END)
    eng = ctx["Hard"](tok, [script])
    return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=2000, sampling={},
                svc={"thinking_loop_tokens": 0})


def check_loop_off(ctx, sess):
    """test_server.py L3252-3253: reasoning the whole THOUGHT, and one pass (one prompt)."""
    got = []
    if text_of(sess["events"], "reasoning") != LOOPED:
        got.append("reasoning=%r" % text_of(sess["events"], "reasoning"))
    if len(sess["passes"]) != 1:
        got.append("passes=%d" % len(sess["passes"]))
    return got


def scen_loop_fill_cap_length(ctx):
    """test_server.py L3256: answer_room 0 and a cap the looped thinking fills - no room left, finish stays length."""
    tok = ctx["tok"]
    script = ids_of(tok, "0" * 400 + "</think>\n\n" + TE_ANSWER) + ids_of(tok, IM_END)
    eng = ctx["Hard"](tok, [script])
    return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=260, sampling={},
                svc={"answer_room": 0})


def check_loop_fill_cap_length(ctx, sess):
    """test_server.py L3261: finish_reason stays "length"."""
    got = []
    if finish_of(sess["done"]) != "length":
        got.append("finish=%r" % finish_of(sess["done"]))
    return got


def scen_answer_stop_after_wrapup(ctx):
    """test_server.py L3277: after the thinking budget the continuation is cut at a stop string too."""
    tok = ctx["tok"]
    p0 = ids_of(tok, TE_THOUGHT + "</think>\n\n" + TE_ANSWER) + ids_of(tok, IM_END)
    p1 = ids_of(tok, TE_ANSWER) + ids_of(tok, IM_END)
    eng = ctx["Hard"](tok, [p0, p1])
    return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=600,
                sampling={"reasoning_budget_tokens": 20, "stop": ["answer is"]})


def check_answer_stop_after_wrapup(ctx, sess):
    """test_server.py L3281: the content is "The " and finish_reason "stop"."""
    got = []
    if text_of(sess["events"], "content") != "The ":
        got.append("content=%r" % text_of(sess["events"], "content"))
    if finish_of(sess["done"]) != "stop":
        got.append("finish=%r" % finish_of(sess["done"]))
    return got


def scen_answer_room_wraps(ctx):
    """test_server.py L3284: thinking with no budget, cap 1024: answer room keeps 512, the thinking wraps at 512."""
    tok = ctx["tok"]
    thought = TE_THOUGHT * 4
    p0 = ids_of(tok, thought + "</think>\n\n" + TE_ANSWER) + ids_of(tok, IM_END)
    p1 = ids_of(tok, TE_ANSWER) + ids_of(tok, IM_END)
    eng = ctx["Hard"](tok, [p0, p1])
    return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=1024, sampling={})


def check_answer_room_wraps(ctx, sess):
    """test_server.py L3290-3292: reasoning THOUGHT[:512 - wrap_cost] + wrap-up, the ANSWER, finish "stop"."""
    thought = TE_THOUGHT * 4
    wrap = REASONING_WRAP_UP.split("</think>")[0]
    got = []
    if text_of(sess["events"], "reasoning") != thought[:512 - ctx["svc"].wrap_up_cost()] + wrap:
        got.append("reasoning=%r (len %d)" % (text_of(sess["events"], "reasoning")[:40],
                                              len(text_of(sess["events"], "reasoning"))))
    if text_of(sess["events"], "content") != TE_ANSWER:
        got.append("content=%r" % text_of(sess["events"], "content"))
    if finish_of(sess["done"]) != "stop":
        got.append("finish=%r" % finish_of(sess["done"]))
    return got


# --- prompt-adaptive scenarios: the engine is built with `adapt` (ThinkingEngine), not with a script ---------------


def scen_thinking_shorter_than_budget(ctx):
    """test_server.py L3216 test_a_thinking_shorter_than_the_budget_answers_as_one_reply: the thinking ends
    inside the capped pass, so the answer goes on in a further pass, unchanged."""
    eng = ctx["Hard"](ctx["tok"], None, adapt=(TE_THOUGHT, TE_ANSWER, False))
    return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=600,
                sampling={"reasoning_budget_tokens": len(TE_THOUGHT) + 5})


def check_thinking_shorter_than_budget(ctx, sess):
    """test_server.py L3221-3224: reasoning the THOUGHT, content the ANSWER, the first cap the budget,
    finish_reason "stop"."""
    got = []
    if text_of(sess["events"], "reasoning") != TE_THOUGHT:
        got.append("reasoning=%r" % text_of(sess["events"], "reasoning"))
    if text_of(sess["events"], "content") != TE_ANSWER:
        got.append("content=%r" % text_of(sess["events"], "content"))
    if sess["passes"][0]["cap_asked"] != len(TE_THOUGHT) + 5:
        got.append("cap_asked=%r" % sess["passes"][0]["cap_asked"])
    if finish_of(sess["done"]) != "stop":
        got.append("finish=%r" % finish_of(sess["done"]))
    return got


def scen_answer_room_cuts_budget(ctx):
    """test_server.py L3295 test_answer_room_cuts_a_budget_at_or_near_max_tokens: THOUGHT * 4, budget 1000,
    cap 1024 - the answer room cuts the budget, the thinking wraps at the room's limit."""
    eng = ctx["Hard"](ctx["tok"], None, adapt=(TE_THOUGHT * 4, TE_ANSWER, False))
    return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=1024,
                sampling={"reasoning_budget_tokens": 1000})


def check_answer_room_cuts_budget(ctx, sess):
    """test_server.py L3300-3301: reasoning THOUGHT[:512 - wrap_cost] + the wrap-up, content the ANSWER."""
    wrap = REASONING_WRAP_UP.split("</think>")[0]
    got = []
    if text_of(sess["events"], "reasoning") != (TE_THOUGHT * 4)[:512 - ctx["svc"].wrap_up_cost()] + wrap:
        got.append("reasoning=%r (len %d)" % (text_of(sess["events"], "reasoning")[:40],
                                              len(text_of(sess["events"], "reasoning"))))
    if text_of(sess["events"], "content") != TE_ANSWER:
        got.append("content=%r" % text_of(sess["events"], "content"))
    return got


def scen_answer_keeps_reserve(ctx):
    """test_server.py L3304 test_the_answer_keeps_its_whole_reserve_after_the_wrap_up: THOUGHT * 8, an ANSWER of
    511 fours, no budget, cap 1024 - the wrap-up at the room's limit does not cut the answer's reserve."""
    eng = ctx["Hard"](ctx["tok"], None, adapt=(TE_THOUGHT * 8, "4" * 511, False))
    return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=1024, sampling={})


def check_answer_keeps_reserve(ctx, sess):
    """test_server.py L3313-3315: reasoning ends with the wrap-up, content the ANSWER, finish "stop",
    completion_tokens 1024 (usage's is the done dict's n)."""
    wrap = REASONING_WRAP_UP.split("</think>")[0]
    got = []
    if not text_of(sess["events"], "reasoning").endswith(wrap):
        got.append("reasoning does not end with the wrap-up")
    if text_of(sess["events"], "content") != "4" * 511:
        got.append("content len=%d" % len(text_of(sess["events"], "content")))
    if finish_of(sess["done"]) != "stop":
        got.append("finish=%r" % finish_of(sess["done"]))
    if sess["done"].get("completion_tokens") != 1024:
        got.append("completion_tokens=%r" % sess["done"].get("completion_tokens"))
    return got


def scen_cap_too_small_for_wrapup(ctx):
    """test_server.py L3317 test_a_cap_too_small_for_the_wrap_up_closes_the_thinking_plainly: THOUGHT * 4 and a
    cap of 2 * wrap_up_cost - the reserve is half, no room for the wrap-up past it, so the bare close ends it."""
    eng = ctx["Hard"](ctx["tok"], None, adapt=(TE_THOUGHT * 4, TE_ANSWER, False))
    cost = Service(eng, ctx["tok"], ctx["tmpl"]).wrap_up_cost()
    return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=2 * cost, sampling={})


def check_cap_too_small_for_wrapup(ctx, sess):
    """test_server.py L3323-3327: the cap does not fit the wrap-up, reasoning THOUGHT[:cap//2] + the bare
    close, content the ANSWER."""
    cap = sess["inputs"]["max_new"]
    got = []
    if ctx["svc"].wrap_up_fits(cap):
        got.append("the cap fits the wrap-up")
    if text_of(sess["events"], "reasoning") != (TE_THOUGHT * 4)[:cap // 2] + REASONING_CLOSE.split("</think>")[0]:
        got.append("reasoning=%r (len %d)" % (text_of(sess["events"], "reasoning")[:40],
                                              len(text_of(sess["events"], "reasoning"))))
    if text_of(sess["events"], "content") != TE_ANSWER:
        got.append("content=%r" % text_of(sess["events"], "content"))
    return got


def scen_answer_room_zero(ctx):
    """test_server.py L3330 test_answer_room_zero_reserves_nothing: THOUGHT * 4, answer_room 0, cap 1024 -
    nothing is reserved and the thinking ends on its own."""
    eng = ctx["Hard"](ctx["tok"], None, adapt=(TE_THOUGHT * 4, TE_ANSWER, False))
    return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=1024, sampling={},
                svc={"answer_room": 0})


def check_answer_room_zero(ctx, sess):
    """test_server.py L3335: reasoning is the whole THOUGHT."""
    got = []
    if text_of(sess["events"], "reasoning") != TE_THOUGHT * 4:
        got.append("reasoning=%r (len %d)" % (text_of(sess["events"], "reasoning")[:40],
                                              len(text_of(sess["events"], "reasoning"))))
    return got


def make_scen_answer_room_auto_halves(cap):
    """test_server.py L3337 test_answer_room_auto_halves_small_caps_without_a_budget: THOUGHT * 4 and a small
    cap (the test loops 200, 400, 700) - without a budget the room halves the cap."""
    def scen(ctx):
        eng = ctx["Hard"](ctx["tok"], None, adapt=(TE_THOUGHT * 4, TE_ANSWER, False))
        return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=cap, sampling={})
    return scen


def make_check_answer_room_auto_halves(cap):
    """test_server.py L3345-3346: reasoning THOUGHT[:cap//2 - wrap_cost] + the wrap-up, content the ANSWER."""
    def check(ctx, sess):
        wrap = REASONING_WRAP_UP.split("</think>")[0]
        got = []
        want = (TE_THOUGHT * 4)[:cap // 2 - ctx["svc"].wrap_up_cost()] + wrap
        if text_of(sess["events"], "reasoning") != want:
            got.append("reasoning=%r (len %d)" % (text_of(sess["events"], "reasoning")[:40],
                                                  len(text_of(sess["events"], "reasoning"))))
        if text_of(sess["events"], "content") != TE_ANSWER:
            got.append("content=%r" % text_of(sess["events"], "content"))
        return got
    return check


def scen_answer_room_fixed(ctx):
    """test_server.py L3348 test_answer_room_fixed_reserve_lets_the_model_think_more: THOUGHT * 4, a fixed
    answer_room of 100 (auto would keep 512 at cap 1024) - the thinking ends on its own."""
    eng = ctx["Hard"](ctx["tok"], None, adapt=(TE_THOUGHT * 4, TE_ANSWER, False))
    return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=1024, sampling={},
                svc={"answer_room": 100})


def check_answer_room_fixed(ctx, sess):
    """test_server.py L3353: reasoning is the whole THOUGHT (924 allowed, 736 used)."""
    got = []
    if text_of(sess["events"], "reasoning") != TE_THOUGHT * 4:
        got.append("reasoning=%r (len %d)" % (text_of(sess["events"], "reasoning")[:40],
                                              len(text_of(sess["events"], "reasoning"))))
    return got


def make_scen_answer_room_engine_clip(effective_cap):
    """test_server.py L3381 test_answer_room_uses_the_engine_clipped_cap: THOUGHT * 4, a text-prompt engine
    with fit_max_tokens whose `clipped` wrapper (the `clip_cap` option) cuts the asked cap to effective_cap -
    the answer room uses the clipped cap. The test loops effective_cap 1024 and 400."""
    def scen(ctx):
        eng = ctx["Hard"](ctx["tok"], None, adapt=(TE_THOUGHT * 4, TE_ANSWER, False),
                          clip_cap=effective_cap, takes_text=True)
        return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=8192, sampling={},
                    svc={"fit_max_tokens": True})
    return scen


def make_check_answer_room_engine_clip(effective_cap):
    """test_server.py L3400-3403 (1024: also completion_tokens at most 1024) and L3408-3411 (400): reasoning
    THOUGHT[effective_cap//2 - wrap_cost] + the wrap-up, content the ANSWER."""
    def check(ctx, sess):
        wrap = REASONING_WRAP_UP.split("</think>")[0]
        got = []
        want = (TE_THOUGHT * 4)[:effective_cap // 2 - ctx["svc"].wrap_up_cost()] + wrap
        if text_of(sess["events"], "reasoning") != want:
            got.append("reasoning=%r (len %d)" % (text_of(sess["events"], "reasoning")[:40],
                                                  len(text_of(sess["events"], "reasoning"))))
        if text_of(sess["events"], "content") != TE_ANSWER:
            got.append("content=%r" % text_of(sess["events"], "content"))
        if effective_cap == 1024 and not sess["done"].get("completion_tokens", 0) <= 1024:
            got.append("completion_tokens=%r" % sess["done"].get("completion_tokens"))
        return got
    return check


SCENARIOS = [
    ("test_server.py:558 test_cut_at_the_stop_string", scen_cut, check_cut),
    ("test_server.py:574 test_the_first_of_several", scen_first_of_several, check_first_of_several),
    ("test_server.py:3154 test_off_by_default", scen_budget_off, check_budget_off),
    ("test_server.py:3194 test_the_budget_wraps_up_the_thinking", scen_budget_wraps, check_budget_wraps),
    ("test_server.py:3209 test_the_budget_caps_the_engine_pass", scen_budget_caps_pass, check_budget_caps_pass),
    ("test_server.py:3225 test_a_token_repeated_in_the_thinking_ends_it", scen_loop_guard, check_loop_guard),
    ("test_server.py:3264 test_a_turn_ended_while_thinking_is_closed_and_answered", scen_turn_ended,
     check_turn_ended),
    ("test_budget_wrap.py:113 test_the_first_pass_stops_on_the_budget_token", scen_soft_window, check_soft_window),
    ("test_server.py:587 test_a_prefix_that_is_not_a_stop_is_sent", scen_prefix_not_stop, check_prefix_not_stop),
    ("test_server.py:624 test_stop_sequence_hit_during_parser_finish_updates_finish_reason",
     scen_parser_finish_stop, check_parser_finish_stop),
    ("test_server.py:3239 test_a_shorter_run_in_the_thinking_and_any_run_in_the_answer_stay",
     scen_short_run_stays, check_short_run_stays),
    ("test_server.py:3248 test_the_loop_safeguard_can_be_turned_off", scen_loop_off, check_loop_off),
    ("test_server.py:3256 test_a_looped_thinking_that_fills_the_cap_is_length",
     scen_loop_fill_cap_length, check_loop_fill_cap_length),
    ("test_server.py:3277 test_a_stop_string_is_found_in_the_answer_after_the_wrap_up",
     scen_answer_stop_after_wrapup, check_answer_stop_after_wrapup),
    ("test_server.py:3284 test_answer_room_wraps_up_long_thinking_without_a_budget",
     scen_answer_room_wraps, check_answer_room_wraps),
    ("test_server.py:3216 test_a_thinking_shorter_than_the_budget_answers_as_one_reply",
     scen_thinking_shorter_than_budget, check_thinking_shorter_than_budget),
    ("test_server.py:3295 test_answer_room_cuts_a_budget_at_or_near_max_tokens",
     scen_answer_room_cuts_budget, check_answer_room_cuts_budget),
    ("test_server.py:3304 test_the_answer_keeps_its_whole_reserve_after_the_wrap_up",
     scen_answer_keeps_reserve, check_answer_keeps_reserve),
    ("test_server.py:3317 test_a_cap_too_small_for_the_wrap_up_closes_the_thinking_plainly",
     scen_cap_too_small_for_wrapup, check_cap_too_small_for_wrapup),
    ("test_server.py:3330 test_answer_room_zero_reserves_nothing",
     scen_answer_room_zero, check_answer_room_zero),
    ("test_server.py:3337 test_answer_room_auto_halves_small_caps_without_a_budget [cap=200]",
     make_scen_answer_room_auto_halves(200), make_check_answer_room_auto_halves(200)),
    ("test_server.py:3337 test_answer_room_auto_halves_small_caps_without_a_budget [cap=400]",
     make_scen_answer_room_auto_halves(400), make_check_answer_room_auto_halves(400)),
    ("test_server.py:3337 test_answer_room_auto_halves_small_caps_without_a_budget [cap=700]",
     make_scen_answer_room_auto_halves(700), make_check_answer_room_auto_halves(700)),
    ("test_server.py:3348 test_answer_room_fixed_reserve_lets_the_model_think_more",
     scen_answer_room_fixed, check_answer_room_fixed),
    ("test_server.py:3381 test_answer_room_uses_the_engine_clipped_cap [effective_cap=1024]",
     make_scen_answer_room_engine_clip(1024), make_check_answer_room_engine_clip(1024)),
    ("test_server.py:3381 test_answer_room_uses_the_engine_clipped_cap [effective_cap=400]",
     make_scen_answer_room_engine_clip(400), make_check_answer_room_engine_clip(400)),
]


def build_session(ctx, name, scen):
    """One scenario: build its inputs, run the REAL Service.run, record it."""
    from serve.live import LiveRequest

    kw = scen(ctx)
    engine = kw["engine"]
    svc = Service(engine, ctx["tok"], ctx["tmpl"])
    svc_attrs = kw.get("svc", {})
    for attr, value in svc_attrs.items():
        setattr(svc, attr, value)
    ctx["svc"] = svc
    ids, thinking, max_new = svc.prepare([{"role": "user", "content": "two plus two?"}], kw.get("tools", []),
                                         kw["kwargs"], max_new=kw["max_new"], force=kw.get("force"))
    live = LiveRequest("s", None, None) if kw.get("live") else None
    with _quiet():
        events, done = record_session(svc, engine, ids, thinking, kw.get("tools", []), max_new,
                                      kw["sampling"], force=kw.get("force"), live=live)
    prompt = list(ids.ids()) if not isinstance(ids, list) else list(ids)
    inputs = {"prompt": prompt, "thinking": bool(thinking), "max_new": max_new,
              "sampling": kw["sampling"], "tools": kw.get("tools", []), "force": kw.get("force"),
              "svc": svc_attrs}
    if engine.adapt is not None:
        inputs["engine"] = {"adapt": [engine.adapt[0], engine.adapt[1], engine.adapt[2]]}
    return {"name": name, "inputs": inputs,
            "passes": engine.passes, "events": events, "done": done}


def _quiet():
    """The prints of `Service.run` ([server] ...) do not belong in the report."""
    return contextlib.redirect_stdout(io.StringIO())


def main(argv=None):
    global CTX_SLACK, REASONING_CLOSE, REASONING_WRAP_UP, Service
    ap = argparse.ArgumentParser(prog="gen_shaper_corpus.py")
    ap.add_argument("--basalt", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--debug", default=None, help="print one session instead of writing the file")
    args = ap.parse_args(argv)
    sys.dont_write_bytecode = True
    basalt = os.path.abspath(args.basalt)
    sys.path.insert(0, basalt)
    from serve.frontend import ChatTemplate
    from serve.service import CTX_SLACK as CS, REASONING_CLOSE as RC, REASONING_WRAP_UP as RW
    from serve.service import Service as SVC
    from serve.util.text import ByteTokenizer
    CTX_SLACK, REASONING_CLOSE, REASONING_WRAP_UP, Service = CS, RC, RW, SVC

    global Soft, Hard
    Soft, Hard = engine_classes()
    tok = ByteTokenizer()
    ROOT = basalt
    tmpl = ChatTemplate.from_file(os.path.join(ROOT, "serve/chat_template.jinja"))

    ctx = {"tok": tok, "tmpl": tmpl, "Soft": Soft, "Hard": Hard, "basalt": basalt}

    sessions = []
    for name, scen, check in SCENARIOS:
        try:
            sess = build_session(ctx, name, scen)
        except Exception as e:      # noqa: BLE001 - a scenario that cannot run is reported, not fatal
            print("FAILED %s: %s: %s" % (name, type(e).__name__, e))
            continue
        problems = check(ctx, sess)
        if problems:
            print("MISMATCH %s: %s" % (name, "; ".join(problems)))
        else:
            print("CONFIRMED %s" % name)
        if args.debug == name or args.debug == "all":
            print(json.dumps(sess, ensure_ascii=False, indent=1, sort_keys=True))
        sessions.append(sess)

    commit = subprocess.run(["git", "-C", basalt, "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    header = {"generated_by": REL_SCRIPT,
              "command": "BASALT/.venv/bin/python -I -B " + REL_SCRIPT + " --basalt BASALT",
              "basalt_commit": commit,
              "sources": ["serve/service.py:1718-2386 (Service.run)",
                          "serve/engine/mock.py:MockEngine (the scripted engine)"],
              "sessions": len(sessions), "format": FORMAT_TEXT}
    text = json_line({"header": header}) + "".join(json_line(s) for s in sessions)
    if args.debug:
        return 0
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
    print("sessions: %d" % len(sessions))
    return 0


if __name__ == "__main__":
    sys.exit(main())

