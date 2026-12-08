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
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
REL_SCRIPT = "crates/flowtilla-engine/tests/data/shaping_la7/gen_shaper_corpus.py"
OUT_FILE = "shaper_corpus.jsonl"

CTX = 4096
FORMAT_TEXT = (
    "line 1 is {\"header\": {...}}; then one session per line. A session is {\"name\": str, "
    "\"inputs\": {...}, \"passes\": [...], \"events\": [...], \"done\": {...}}. "
    "\"inputs\": {\"prompt\": [ids], \"thinking\": bool, \"max_new\": int, \"sampling\": object, "
    "\"tools\": [...], \"force\": null | str, \"svc\": object}. \"svc\" is the Service attributes set on the "
    "Service right after it is constructed (attr name to value); {} when none. \"service\" is only "
    "present where the Service was built with constructor arguments beyond (engine, tokenizer, "
    "template) - the grammar sessions' grammar option - as the name to value given. \"engine\" always carries "
    "\"soft\": the engine's softness (a soft engine's generate takes a `stop_soon` flag, a hard one does not); it "
    "additionally carries the prompt-adaptive option it was built with: {\"adapt\": [thought, answer, "
    "end_in_thought]} (its 4th field, when present, is the close that branch tests instead of the model's own), "
    "{\"call_adapt\": [thought, answer]} or {\"slow\": [thought, answer, window]}; an adapt engine can additionally "
    "carry \"counted\": true, the counted text-prompt wrapper of test_thinking_budget_dialects.py L157-167: it "
    "counts the prompt, settles it with the cap as asked and heartbeats, and never clips that cap; an "
    "`ask_before` engine carries \"ask_before\": k, the token index at which it sets live.answer_now before "
    "yielding that token. \"patch\" is "
    "only present where the Python test ran under a unittest.mock.patch: the patched target to the value its mock "
    "returns for the whole run. A pass is "
    "{\"cap_asked\": int, \"prompt\": [ids], \"sampling\": object, "
    "\"yielded\": [ids], \"drained\": bool, \"exhausted\": bool, \"settled\": null | [int, int], "
    "\"soft_seen_after\": null | int, \"heartbeats\": int, \"held\": int}: the ids the engine was "
    "given, the sampling dict the engine's generate() received for that pass as JSON with keys sorted "
    "(what Service.run hands it per pass: the _grammar guard, _gprompt, _reply, a _logit_bias), what "
    "it yielded in order, whether its generator ran to the end (drained false = closed "
    "early), `exhausted` being `Service.run`'s for-else drained (S2094-2095: true when the engine's generator was "
    "exhausted, false when the loop broke and closed it), the settled [counted, max_new] of a clipped text prompt, "
    "the number of tokens yielded "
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
    "pass. \"done\" is the run's done dict of S2380-2384 with its \"timings\" field dropped. A run "
    "whose first item raises (the 400 the HTTP path answers with) records no events and "
    "\"done\": {\"error\": \"<ExcType>: <text>\"}. \"tools\" is null for a run called without tools."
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
    test_server.py L3388-3399 (L3381), a text prompt's engine cutting the cap it was asked for to N.

    `call_adapt=(thought, answer)`: the `CallingEngine` of test_tool_choice.py L24-46 - a prompt-adaptive
    engine too, but one that finishes a call its prompt already opens (run 7e). And
    `slow=(thought, answer, window)`: the `SlowThinker` of test_answer_now.py L25-73 - the thinking one token at
     a time, a soft stop only ending the pass at one of that engine's WINDOW boundaries (run 7e).

    Two more classes came with run 7f for the grammar sessions of test_grammar.py L251-312: `Mock` replays a
    script the way the plain `MockEngine._run` does (mock.py L63-80, no heartbeat, no settle), and `Replies`
    is the `TwoPass`/`WrapPass` of test_grammar.py L273-279/L297-303: the next reply encoded as given, then
    the end token, no `max_new` cut."""
    from serve.engine.mock import MockEngine
    from serve.prompt import PromptText

    class _Engine(MockEngine):
        takes_text = True
        soft = False

        def __init__(self, tok, scripts, max_context=CTX, window=0, ask_before=None, takes_text=False,
                     adapt=None, clip_cap=None, late_record=False, call_adapt=None, slow=None, counted=False):
            super().__init__(tok, "x", max_context=max_context)
            self.takes_text = takes_text
            self.counted = counted
            self.scripts_ids = [list(s) for s in scripts] if scripts is not None else []
            self.adapt = adapt
            self.call_adapt = call_adapt
            self.slow = slow
            self.clip_cap = clip_cap
            self.window = window
            self.ask_before = ask_before
            self.late_record = late_record
            self.passes = []
            self.live = None
            self.in_pass = False
            self.turn = 0
            self.yielded_now = 0

        def _gen(self, ids, max_new, sampling, cancel, stop_soon):
            self.in_pass = True
            self.yielded_now = 0
            # the sampling dict this pass's `generate()` received, copied at its start exactly as the fakes of
            # test_grammar.py L263/L285 copy it (`dict(sampling)`). `Service.run` never edits that dict in place:
            # every per-pass change rebinds a fresh one (S1729-1735 the grammar guard, S2249 the reasoning-ban
            # bias, S2261 the reply offset, S2262-2272 `_gprompt`), so this copy is what the engine was given
            sampling_rec = dict(sampling or {})
            # the prompt ids of a text prompt are recorded after the pass converts them: `ids.ids()` counts the
            # prompt (sets `n`), and a counting engine must find `n` still None at its first heartbeat
            rec = {"cap_asked": max_new, "prompt": list(ids) if isinstance(ids, list) else None,
                   "sampling": sampling_rec,
                   "yielded": [], "drained": False, "settled": None, "soft_seen_after": None,
                   "heartbeats": 0, "held": 0}
            if not self.late_record:
                self.passes.append(rec)
            k = 0
            # `exhausted` mirrors `Service.run`'s own `drained` (S2094-2095): true while the pass can still end by
            # the generator returning (its natural end or a `return`), cleared if it is closed or dies; a `return`
            # from `stop_soon`/answer_now keeps it true (the token loop's for-else still ran), GeneratorExit false
            exhausted = True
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
                    elif self.counted:
                        # the `counted` wrapper of test_thinking_budget_dialects.py L157-167, which the test puts
                        # over the engine's own generate (L154): the text prompt is counted by the wrapper (L159),
                        # settled with the cap as it was ASKED - no clipping, no slack (L160) - then the heartbeat
                        # (L161) and the ids to the original generate (L162). The `elif` raise of L163-164 is for
                        # plain ids; a text engine's passes all arrive as PromptText, so it never fires.
                        raw = ids.ids()                              # L159
                        ids.set_counted(len(raw), int(max_new))      # L160
                        rec["heartbeats"] = 1
                        yield None                                   # L161
                        ids = raw                                    # L162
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
                    if self.late_record:
                        # WindowEngine L52-53: the pass is recorded only after the heartbeat and the conversion to
                        # ids, so a Service that closes the generator at the heartbeat (its overflow check at
                        # S1951-1952) leaves no pass at all (test_budget_wrap.py L144).
                        self.passes.append(rec)
                self.requests.append((list(ids), dict(sampling or {})))
                self.last_prompt = list(ids)
                if self.slow is not None:
                    # the `SlowThinker` engine builds its own two runs of tokens (its `_run`) instead of a script
                    yield from self._slow_pass(rec, ids, max_new, cancel, stop_soon)
                    return
                script = (self._adapt_script(ids) if self.adapt is not None
                          else self._call_script(ids) if self.call_adapt is not None
                          else self.scripts_ids[min(self.turn, len(self.scripts_ids) - 1)])
                self.turn += 1
                toks = script[:max_new]      # ThinkingEngine L3089 / CallingEngine L45: the tokens cut to max_new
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
                exhausted = False
                raise
            except BaseException:      # the engine's own error (the overflow ValueError): the loop never reached
                exhausted = False      # its for-else, so Service.run's `drained` is false for this pass too
                raise
            finally:
                # `exhausted` is `Service.run`'s own `drained` (S2094-2095): true when the generator ended by
                # returning, false when the loop broke and closed it or an error propagated; it differs from the
                # engine's `drained` view for a soft-engine pass that winds down on `stop_soon` (it returns there)
                rec["exhausted"] = exhausted
                self.in_pass = False

        def _adapt_script(self, ids):
            """Each pass's tokens the way `ThinkingEngine.generate` builds them (test_server.py L3082-3089):
            decode the prompt and continue from it; the caller cuts the result to max_new (L3089). A 4th `adapt`
            field is the close that branch looks for instead of the model's own one - the `ScriptEngine` of
            test_thinking_budget_dialects.py L83 tests its dialect's `reasoning_close`."""
            thought, answer, end_in_thought = self.adapt[:3]
            close = self.adapt[3] if len(self.adapt) > 3 else "</think>\n\n"
            text = self.tok.decode(ids)                                # L3082
            if text.endswith(close):                                   # L3083 / ScriptEngine L83
                text = answer                                          # L3084
            else:   # L3085: a pass that continues an earlier one picks up where its prompt ends
                full = thought + ("" if end_in_thought else "</think>\n\n" + answer)   # L3086
                said = text.split("<think>\n")[-1] if "<think>\n" in text else ""      # L3087
                text = full[len(said):] if full.startswith(said) else full             # L3088
            return self.tok.encode(text) + self.tok.encode("<|im_end|>", parse_special=True)  # L3089

        def _slow_pass(self, rec, ids, max_new, cancel, stop_soon):
            """`SlowThinker._run` (test_answer_now.py L49-73): the thinking one token at a time, a set `stop_soon`
            only ending the pass at the end of its WINDOW (L66-67, counted from the thinking's own start), then the
            answer (L69-73). Its two sleeps (L64, L72) are what lets the test catch a reply mid-flight and decide
            nothing the record holds, so they are the one thing here that is not ported."""
            thought, answer, window = self.slow
            text = self.tok.decode(ids)                                 # L50
            done = text.endswith("</think>\n\n")                        # L52
            mark = self.tok.encode("<think>\n")                         # L53
            start = max(i + len(mark) for i in range(len(ids) - len(mark) + 1)
                        if ids[i:i + len(mark)] == mark)                # L54
            at = len(ids) - start                     # L55: thinking tokens the prompt already carries
            body = b"" if done else (thought + "</think>\n\n").encode()[at:]        # L56
            for k, t in enumerate(list(body)[:max_new]):                # L57
                if cancel.is_set():
                    return                                              # L58-59
                if self.ask_before is not None and at + k == self.ask_before and self.live is not None:
                    self.live.answer_now.set()      # L62-63: the test's `hook` (L208) asks at this token position
                rec["yielded"].append(t)
                self.yielded_now = rec["held"] = len(rec["yielded"])    # held: what it has written, no decoded window
                yield t                                                 # L65
                if stop_soon is not None and stop_soon.is_set():
                    if rec["soft_seen_after"] is None:
                        rec["soft_seen_after"] = self.yielded_now
                    if (at + k + 1) % window == 0:
                        return                                          # L66-67
            for t in (self.tok.encode(answer) + self.tok.encode(IM_END, parse_special=True))[:max_new]:   # L69
                if cancel.is_set():
                    return                                              # L70-71
                rec["yielded"].append(t)
                self.yielded_now = rec["held"] = len(rec["yielded"])
                yield t                                                 # L73
            rec["drained"] = True

        def _call_script(self, ids):
            """Each pass's tokens the way `CallingEngine.generate` builds them (test_tool_choice.py L36-47): a prompt
            that already opens a call finishes it, one that ends the thinking answers, any other continues the run
            from where its prompt leaves it. The caller cuts the result to max_new (L47)."""
            thought, answer = self.call_adapt
            prompt = self.tok.decode(ids)                                          # L36
            if prompt.endswith(CALL_START + "\n"):                                # L37
                text = "<function=search>\n" + TC_ARGS                             # L38
            elif prompt.endswith("<function=search>\n"):                           # L39
                text = TC_ARGS                                                     # L40
            elif prompt.endswith("</think>\n\n"):                                  # L41
                text = answer                                                      # L42
            else:   # L43: a pass that continues an earlier one picks up where its prompt ends
                full = thought + "</think>\n\n" + answer                           # L44
                said = prompt.split("<think>\n")[-1] if "<think>\n" in prompt else ""   # L45
                text = full[len(said):] if said and full.startswith(said) else full     # L46
            return self.tok.encode(text) + self.tok.encode("<|im_end|>", parse_special=True)   # L47

    class Soft(_Engine):
        soft = True

        def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None):
            yield from self._gen(ids, max_new, sampling, cancel, stop_soon)

    class Hard(_Engine):
        soft = False

        def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
            yield from self._gen(ids, max_new, sampling, cancel, None)

    class Mock(MockEngine):
        """The plain `MockEngine` as test_grammar.py L256 uses it, with only the corpus's per-pass record on top:
        `generate` ports `MockEngine._run` (mock.py L63-80) line by line - the ids converted at L65 (no
        heartbeat, no `set_counted`: the plain mock does neither), the request appended at L66, the script cut
        to `max_new` at L76; the `delay` of L78-79 is the fake's 0. It has no `takes_text`, so `prepare` hands
        it a plain ids list (service.py L1523), exactly like the test's engine."""

        def __init__(self, tok, script, max_context=CTX):
            super().__init__(tok, script, max_context=max_context)
            self.adapt = self.call_adapt = self.slow = None
            self.passes = []
            self.live = None
            self.in_pass = False
            self.yielded_now = 0

        def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):   # mock.py L40
            self.in_pass = True
            self.yielded_now = 0
            rec = {"cap_asked": max_new, "prompt": None, "sampling": dict(sampling or {}),
                   "yielded": [], "drained": False, "settled": None, "soft_seen_after": None,
                   "heartbeats": 0, "held": 0}
            self.passes.append(rec)
            if isinstance(ids, PromptText):
                ids = ids.ids()                                     # L65
            self.requests.append((list(ids), dict(sampling or {})))  # L66
            self.last_prompt = list(ids)                            # L67
            rec["prompt"] = list(ids)
            script = self.script                                    # L69
            if self.route:                                          # L70-71
                script = self.scripts[self.route(list(ids))]
            elif len(self.scripts) > 1:                             # L72-74
                script = self.scripts[min(self.turns, len(self.scripts) - 1)]
                self.turns += 1
            self.script = script                                    # L75
            exhausted = True                                        # Service.run's for-else drained (S2094-2095)
            try:
                for t in script[:max_new]:                          # L76
                    if cancel.is_set():
                        return                                      # L77
                    rec["yielded"].append(t)
                    self.yielded_now = rec["held"] = len(rec["yielded"])
                    yield t                                         # L80
                rec["drained"] = True
            except GeneratorExit:
                rec["drained"] = False
                exhausted = False
                raise
            except BaseException:      # the generator died before its for-else, so Service.run's drained is false
                exhausted = False
                raise
            finally:
                rec["exhausted"] = exhausted
                self.in_pass = False

    class Replies(MockEngine):
        """The `TwoPass` (test_grammar.py L273-279) and `WrapPass` (L297-303), ported line by line: the request
        appended before any prompt conversion (L275/L299), the next reply encoded `parse_special=True`
        (L276-278/L300-302), then the end token (L279/L303) - no `max_new` cut (the fake has none) and no
        `stop_soon` parameter (the `**kw` of L274/L298), so `Service.run` sees the hard-engine case."""

        def __init__(self, tok, replies, eos, max_context=CTX):
            super().__init__(tok, "", max_context=max_context)      # the fake's unused "" script (L281/L305)
            self.replies = iter(replies)                            # the test's own iter (L271/L295)
            self.eos = eos                                          # L270
            self.adapt = self.call_adapt = self.slow = None
            self.passes = []
            self.live = None
            self.in_pass = False
            self.yielded_now = 0

        def generate(self, prompt_ids, max_new, sampling, cancel, **kw):    # L274/L298
            self.in_pass = True
            self.yielded_now = 0
            rec = {"cap_asked": max_new, "prompt": list(prompt_ids), "sampling": dict(sampling),
                   "yielded": [], "drained": False, "settled": None, "soft_seen_after": None,
                   "heartbeats": 0, "held": 0}
            self.passes.append(rec)
            self.requests.append((list(prompt_ids), dict(sampling)))         # L275/L299
            exhausted = True                                        # Service.run's for-else drained (S2094-2095)
            try:
                text = next(self.replies)                                    # L276/L300
                for tid in self.tok.encode(text, parse_special=True):        # L277/L301
                    rec["yielded"].append(tid)
                    self.yielded_now = rec["held"] = len(rec["yielded"])
                    yield tid                                                # L278/L302
                rec["yielded"].append(self.eos)
                self.yielded_now = rec["held"] = len(rec["yielded"])
                yield self.eos                                               # L279/L303
                rec["drained"] = True
            except GeneratorExit:
                rec["drained"] = False
                exhausted = False
                raise
            except BaseException:      # StopIteration (no reply left) or any error: the loop never hit its for-else
                exhausted = False
                raise
            finally:
                rec["exhausted"] = exhausted
                self.in_pass = False

    return Soft, Hard, Mock, Replies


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


# --- run 7d: the rest of test_budget_wrap.py and two answer-room tests of test_server.py ----------------------------

TB_CTX = 2048                                               # test_budget_wrap.py CTX (L17)


def extends(sess):
    """test_budget_wrap.py's `assert_extends` (L82-89): every pass after the first starts with all the engine
    held after the one before (gap >= 0)."""
    got = []
    passes = sess["passes"]
    if len(passes) < 2:
        got.append("passes=%d, want >= 2 (the budget closed the thinking in a second pass)" % len(passes))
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


def scen_clipped_cap_window(ctx):
    """test_budget_wrap.py L125 test_a_clipped_cap_stops_soon_and_keeps_the_window: no max_tokens (the engine
    clips the cap to the context's room), THOUGHT * 5, the default WindowEngine (soft, WINDOW 7)."""
    eng = ctx["Soft"](ctx["tok"], None, max_context=TB_CTX, window=7, takes_text=True,
                      adapt=(WE_THOUGHT * 5, WE_ANSWER, False))
    return dict(engine=eng, kwargs={}, max_new=None, sampling={})


def check_clipped_cap_window(ctx, sess):
    """test_budget_wrap.py L131 the content is ANSWER, L132 finish "stop", L133 `assert_extends`."""
    got = []
    if sess["done"] is None or "error" in (sess["done"] or {}):
        got.append("no 200 (done=%r)" % (sess["done"] or {}).get("error"))
    if text_of(sess["events"], "content") != WE_ANSWER:
        got.append("content=%r" % text_of(sess["events"], "content"))
    if finish_of(sess["done"]) != "stop":
        got.append("finish=%r" % finish_of(sess["done"]))
    got += extends(sess)
    return got


def make_scen_cap_over_context(stream):
    """test_budget_wrap.py L137 test_a_cap_over_the_context_is_a_400_before_any_token: max_tokens CTX - 200;
    the subTest loop over stream False and True is one session each (the HTTP layer is not recorded)."""
    def scen(ctx):
        # the default WindowEngine (L139 self.start(WindowEngine)); late_record ports where IT appends its pass
        # record (L52-53): after the heartbeat the Service raises at, so no pass stands (L144 passes == []).
        eng = ctx["Soft"](ctx["tok"], None, max_context=TB_CTX, window=7, takes_text=True,
                          adapt=(WE_THOUGHT, WE_ANSWER, False), late_record=True)
        return dict(engine=eng, kwargs={}, max_new=TB_CTX - 200, sampling={}, error=True)
    return scen


def make_check_cap_over_context(stream):
    """test_budget_wrap.py L142 the code is 400, L143 the message says "exceeds the context window",
    L144 no pass was recorded (no token decoded)."""
    def check(ctx, sess):
        got = []
        err = (sess["done"] or {}).get("error")
        if err is None or "exceeds the context window" not in err:
            got.append("error=%r" % err)
        if sess["events"]:
            got.append("events=%d, want none before any token" % len(sess["events"]))
        if sess["passes"]:
            got.append("passes=%d, want none (no token was decoded)" % len(sess["passes"]))
        return got
    return check


def clipped_budget(ctx, sess):
    """test_budget_wrap.py's `clipped_budget` (L148-149): the budget over the CLIPPED cap - CTX - CTX_SLACK
    minus the prompt the engine counted (its `counted`, L41: the ids of the first pass)."""
    return ctx["svc"].answer_budget({}, TB_CTX - CTX_SLACK - len(sess["passes"][0]["prompt"]), None)


def scen_small_room(ctx):
    """test_budget_wrap.py L150 test_a_small_answer_room_is_not_spent_on_the_window: a fixed answer_room 40
    (smaller than what a soft stop may keep), WINDOW 50, THOUGHT * 5, no max_tokens."""
    eng = ctx["Soft"](ctx["tok"], None, max_context=TB_CTX, window=50, takes_text=True,
                      adapt=(WE_THOUGHT * 5, WE_ANSWER, False))
    return dict(engine=eng, kwargs={}, max_new=None, sampling={}, svc={"answer_room": 40})


def check_small_room(ctx, sess):
    """test_budget_wrap.py L157 the thinking is THOUGHT[:clipped_budget()], L158 the content is ANSWER,
    L159 finish "stop"."""
    got = []
    if not sess["passes"]:
        return ["no pass recorded"]
    budget = clipped_budget(ctx, sess)
    if thinking_text(sess) != (WE_THOUGHT * 5)[:budget]:
        got.append("thinking len=%d, want %d" % (len(thinking_text(sess)), budget))
    if text_of(sess["events"], "content") != WE_ANSWER:
        got.append("content=%r" % text_of(sess["events"], "content"))
    if finish_of(sess["done"]) != "stop":
        got.append("finish=%r" % finish_of(sess["done"]))
    return got


def scen_soft_wrap_bound(ctx):
    """test_budget_wrap.py L163 test_a_soft_wrap_keeps_at_most_its_bound_past_the_budget: WINDOW 80 (an engine
    that stops only after many tokens), THOUGHT * 5, no max_tokens, everything else default."""
    eng = ctx["Soft"](ctx["tok"], None, max_context=TB_CTX, window=80, takes_text=True,
                      adapt=(WE_THOUGHT * 5, WE_ANSWER, False))
    return dict(engine=eng, kwargs={}, max_new=None, sampling={})


def check_soft_wrap_bound(ctx, sess):
    """test_budget_wrap.py L170-171: clipped_budget() < kept <= clipped_budget() + WRAP_SOFT_MAX;
    L172 the content is ANSWER."""
    got = []
    if not sess["passes"]:
        return ["no pass recorded"]
    budget = clipped_budget(ctx, sess)
    kept = len(thinking_text(sess))
    if not budget < kept <= budget + WRAP_SOFT_MAX:
        got.append("kept=%d, want %d < kept <= %d" % (kept, budget, budget + WRAP_SOFT_MAX))
    if text_of(sess["events"], "content") != WE_ANSWER:
        got.append("content=%r" % text_of(sess["events"], "content"))
    return got


def scen_soft_no_live(ctx):
    """test_budget_wrap.py L174 test_soft_stops_need_no_live_tracker: Service.run called directly on a
    PromptText built with clip=True, thinking True, tools None, max_new CTX - CTX_SLACK, no live tracker
    (L177-180), THOUGHT * 5."""
    eng = ctx["Soft"](ctx["tok"], None, max_context=TB_CTX, window=7, takes_text=True,
                      adapt=(WE_THOUGHT * 5, WE_ANSWER, False))
    return dict(engine=eng, kwargs={}, max_new=None, sampling={}, raw=True)


def check_soft_no_live(ctx, sess):
    """test_budget_wrap.py L181: a done came (any k == "done"); L182 `assert_extends`."""
    got = []
    if sess["done"] is None:
        got.append("no done")
    got += extends(sess)
    return got


def scen_no_stop_soon_answers(ctx):
    """test_budget_wrap.py L183 test_without_stop_soon_the_clipped_cap_still_answers: the HardEngine (the
    signature without stop_soon, L65-68), THOUGHT * 5, no max_tokens."""
    eng = ctx["Hard"](ctx["tok"], None, max_context=TB_CTX, window=7, takes_text=True,
                      adapt=(WE_THOUGHT * 5, WE_ANSWER, False))
    return dict(engine=eng, kwargs={}, max_new=None, sampling={})


def check_no_stop_soon_answers(ctx, sess):
    """test_budget_wrap.py L187 the code is 200 (the run completes), L188 the content is ANSWER."""
    got = []
    if sess["done"] is None or "error" in (sess["done"] or {}):
        got.append("no 200 (done=%r)" % (sess["done"] or {}).get("error"))
    if text_of(sess["events"], "content") != WE_ANSWER:
        got.append("content=%r" % text_of(sess["events"], "content"))
    return got


OPT_OUTS = (
    {"reasoning_budget_tokens": 0, "thinking_budget_tokens": 10},
    {"thinking_budget_tokens": 0, "thinking": {"budget_tokens": 10}},
    {"thinking": {"budget_tokens": 0}},
)


def make_scen_opt_outs(fields):
    """test_server.py L3355 test_answer_room_preserves_explicit_opt_outs_and_budget_precedence: a server default
    budget of 20 and THOUGHT * 4, one subTest per fields dict; an explicit 0 opts the answer room out
    (service L408-413), whatever the other budget field says."""
    def scen(ctx):
        eng = ctx["Hard"](ctx["tok"], None, adapt=(TE_THOUGHT * 4, TE_ANSWER, False))
        return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=1024,
                    sampling=dict(fields), svc={"reasoning_budget_tokens": 20})
    return scen


def make_check_opt_outs(fields):
    """test_server.py L3364: the reasoning is the whole THOUGHT (no wrap-up was written)."""
    def check(ctx, sess):
        got = []
        if text_of(sess["events"], "reasoning") != TE_THOUGHT * 4:
            got.append("reasoning=%r (len %d, want %d)" % (text_of(sess["events"], "reasoning")[:40],
                                                           len(text_of(sess["events"], "reasoning")),
                                                           len(TE_THOUGHT) * 4))
        return got
    return check


BUDGET_DEFAULTS = (
    (0, {"reasoning_budget_tokens": 100}, 100),
    (100, {}, 100),
    (1000, {}, None),                                    # expected 512 - wrap_up_cost(): the answer room's half
    (1000, {"reasoning_budget_tokens": 100}, 100),
)


def make_scen_keep_budget(default, fields):
    """test_server.py L3366 test_answer_room_keeps_smaller_budgets_and_clamps_server_defaults: THOUGHT * 4, cap
    1024, one subTest per (default, fields) pair - a budget at or under the room stays, a bigger server
    default is clamped to the room."""
    def scen(ctx):
        eng = ctx["Hard"](ctx["tok"], None, adapt=(TE_THOUGHT * 4, TE_ANSWER, False))
        return dict(engine=eng, kwargs={"enable_thinking": True}, max_new=1024,
                    sampling=dict(fields), svc={"reasoning_budget_tokens": default})
    return scen


def make_check_keep_budget(default, fields, expected):
    """test_server.py L3375-3376: reasoning THOUGHT[:expected] + the wrap-up (None expected: 512 -
    wrap_up_cost), L3377 the content is ANSWER, L3378 completion_tokens at most 1024."""
    def check(ctx, sess):
        wrap = REASONING_WRAP_UP.split("</think>")[0]
        want = 512 - ctx["svc"].wrap_up_cost() if expected is None else expected
        got = []
        if text_of(sess["events"], "reasoning") != (TE_THOUGHT * 4)[:want] + wrap:
            got.append("reasoning=%r (len %d, want %d)" % (text_of(sess["events"], "reasoning")[:40],
                                                           len(text_of(sess["events"], "reasoning")), want))
        if text_of(sess["events"], "content") != TE_ANSWER:
            got.append("content=%r" % text_of(sess["events"], "content"))
        if not sess["done"].get("completion_tokens", 0) <= 1024:
            got.append("completion_tokens=%r" % sess["done"].get("completion_tokens"))
        return got
    return check


# --- run 7e: tool_choice, the answer-now clean point and the Qwen budget dialect ------------------------------------

TC_GT = chr(62)      # ">": a whole tool-call tag is spelled out in parts, so this file's text stays what it means
TC_ARGS = "<parameter=q>\n2+2\n</parameter" + TC_GT + "\n</function" + TC_GT + "\n</tool_call" + TC_GT
                                                # test_tool_choice.py ARGS (L22): how the fake finishes a call
TC_THOUGHT = "I could look this up. " * 8         # CallingEngine.THOUGHT (L27)
TC_ANSWER = "The answer is 4."                    # CallingEngine.ANSWER (L28)
TC_NAMED = {"type": "function", "function": {"name": "search"}}       # test_tool_choice.py OpenAI.NAMED (L126)
TC_FN = [{"type": "function", "function": {"name": "search", "description": "search the web",
                                           "parameters": {"type": "object",
                                                          "properties": {"q": {"type": "string"}}}}},
         {"type": "function", "function": {"name": "done",
                                           "parameters": {"type": "object", "properties": {}}}}]
                                                 # test_tool_choice.py FN (L53-55): the request's "tools"
TC_MESSAGE = [{"role": "user", "content": "2+2?"}]        # test_tool_choice.py OpenAI.chat (L130)


def tc_tools(ctx):
    """`openai_to_messages` (frontend L716-717), the handler's first line (handler L1090): the request's tools as the
    handler hands them to `prepare` and `run`, each OpenAI wrapper opened."""
    return openai_to_messages({"messages": [], "tools": TC_FN})[1]


def tc_opening(name):
    """test_tool_choice.py's `Base.opening` (L121-122): the text the server writes to open the call - the same text
    frontend.forced_call builds with the Qwen dialect's `forced_opening` (models/qwen.py L38-39) out of
    frontend.CALL_START (L858), the `CALL_START` this file imports."""
    return CALL_START + "\n" + ("<function=%s>\n" % name if name else "")


def calls_of(events):
    """The tool_call events in the shape the test compares them in: (name, its arguments) - the `calls` of
    test_tool_choice.py L136-138. `Event.call.arguments` is already the parsed dict (frontend.ToolCall L842-844):
    the API turns it into JSON text and the test parses that back, so the dict is what it compares."""
    return [(e["name"], e["arguments"]) for e in events if e.get("event") == "tool_call"]


def make_scen_forced_after(choice):
    """test_tool_choice.py L154 test_forced_after_the_thinking: thinking on, a forced choice, so the server writes the
    opening of the call where the thinking ended and a second pass finishes it. The subTest loop over (choice, name)
    is one session each; its inner loop over `stream` is the HTTP framing only (the same Service.run either way)."""
    def scen(ctx):
        # CallingEngine (L25-50): max_context 32768 (L31), no stop_soon in its signature (L34) -> the Hard engine
        eng = ctx["Hard"](ctx["tok"], None, max_context=32768, call_adapt=(TC_THOUGHT, TC_ANSWER))
        return dict(engine=eng, kwargs={}, messages=TC_MESSAGE, max_new=600, sampling={},
                    tools=tc_tools(ctx), tool_choice=choice, grammar=(choice, TC_FN))
    return scen


def make_check_forced_after(name):
    """test_tool_choice.py L160-165: the call is search with {"q": "2+2"} and the reasoning is the whole THOUGHT
    (L160-161), and the second prompt is the first plus THOUGHT + the thinking's own end + the opening (L164-165).
    L160's `finish` is the API's "tool_calls": api/openai.py L150 makes it out of the done's "stop" plus a call that
    came whole, so the record holds the done's "stop" and the tool_call event."""
    def check(ctx, sess):
        tok = ctx["tok"]
        got = []
        if finish_of(sess["done"]) != "stop":
            got.append("finish=%r" % finish_of(sess["done"]))
        if calls_of(sess["events"]) != [("search", {"q": "2+2"})]:
            got.append("calls=%r" % calls_of(sess["events"]))
        if text_of(sess["events"], "reasoning") != TC_THOUGHT:
            got.append("reasoning=%r" % text_of(sess["events"], "reasoning"))
        ps = [p["prompt"] for p in sess["passes"]]
        if len(ps) < 2:
            got.append("passes=%d, want a second pass finishing the call" % len(ps))
        elif ps[1] != ps[0] + tok.encode(TC_THOUGHT + "</think>\n\n" + tc_opening(name)):
            got.append("second prompt is not first + THOUGHT + the close + the opening")
        return got
    return check


def make_scen_forced_without_thinking(choice):
    """test_tool_choice.py L167 test_forced_without_thinking_ends_the_prompt: thinking off (NO_THINKING, L127:
    chat_template_kwargs.enable_thinking false, which openai_to_messages L736-742 hands on as
    {"enable_thinking": False}), so `prepare` ends the prompt with the forced opening itself (service L1531-1532) and
    one pass makes the whole call. The inner `stream` loop is HTTP framing only."""
    def scen(ctx):
        eng = ctx["Hard"](ctx["tok"], None, max_context=32768, call_adapt=(TC_THOUGHT, TC_ANSWER))
        return dict(engine=eng, kwargs={"enable_thinking": False}, messages=TC_MESSAGE, max_new=600, sampling={},
                    tools=tc_tools(ctx), tool_choice=choice, grammar=(choice, TC_FN))
    return scen


def make_check_forced_without_thinking(name):
    """test_tool_choice.py L174-177: the call is search with {"q": "2+2"} and no reasoning at all (L174), there is
    exactly one pass (L175), and the prompt ends with the thinking's end plus the opening (L176-177). L174's
    "tool_calls" is the API's own finish (api/openai.py L150): the record holds the done's "stop" plus the call."""
    def check(ctx, sess):
        tok = ctx["tok"]
        got = []
        if finish_of(sess["done"]) != "stop":
            got.append("finish=%r" % finish_of(sess["done"]))
        if calls_of(sess["events"]) != [("search", {"q": "2+2"})]:
            got.append("calls=%r" % calls_of(sess["events"]))
        if text_of(sess["events"], "reasoning") != "":
            got.append("reasoning=%r" % text_of(sess["events"], "reasoning"))
        if len(sess["passes"]) != 1:
            got.append("passes=%d, want one pass" % len(sess["passes"]))
        elif not tok.decode(sess["passes"][0]["prompt"]).endswith("</think>\n\n" + tc_opening(name)):
            got.append("the prompt does not end with the thinking's end + the opening")
        return got
    return check


def scen_budget_wrap_opens_call(ctx):
    """test_tool_choice.py L179 test_budget_wrap_up_opens_the_call: a forced call and a thinking budget - the first
    pass asks for the budget's 20 tokens (L180: reasoning_budget_tokens 20, thinking on), and the wrap-up the server
    writes at the budget opens the call, so the second pass finishes it."""
    eng = ctx["Hard"](ctx["tok"], None, max_context=32768, call_adapt=(TC_THOUGHT, TC_ANSWER))
    return dict(engine=eng, kwargs={}, messages=TC_MESSAGE, max_new=600,
                sampling={"reasoning_budget_tokens": 20}, tools=tc_tools(ctx), tool_choice="required",
                grammar=("required", TC_FN))


def check_budget_wrap_opens_call(ctx, sess):
    """test_tool_choice.py L181-184: the call is search with {"q": "2+2"} (L181, its "tool_calls" being the API's own
    finish of api/openai.py L150 out of the done's "stop"), and the second prompt is the first plus THOUGHT[:20] plus
    the wrap-up with the opening the same text adds (L183-184)."""
    tok = ctx["tok"]
    got = []
    if finish_of(sess["done"]) != "stop":
        got.append("finish=%r" % finish_of(sess["done"]))
    if calls_of(sess["events"]) != [("search", {"q": "2+2"})]:
        got.append("calls=%r" % calls_of(sess["events"]))
    ps = [p["prompt"] for p in sess["passes"]]
    if len(ps) < 2:
        got.append("passes=%d, want a second pass finishing the call" % len(ps))
    extra = tok.encode(REASONING_WRAP_UP + CALL_START + "\n", parse_special=True)
    if len(ps) >= 2 and ps[1] != ps[0] + tok.encode(TC_THOUGHT[:20]) + extra:
        got.append("second prompt is not first + THOUGHT[:20] + the wrap-up + the opening")
    return got


def make_scen_auto_absent_none(extra):
    """test_tool_choice.py L186 test_auto_absent_and_none_leave_it_to_the_model: no forcing (absent, "auto" or
    "none"), so the model answers in text. `forced_call` (L1020-1023) hands "none" on as no tools at all and "auto"
    and the absent choice as the tools with no opening - what `run` gets is recorded in inputs.tools/inputs.force."""
    def scen(ctx):
        eng = ctx["Hard"](ctx["tok"], None, max_context=32768, call_adapt=(TC_THOUGHT, TC_ANSWER))
        return dict(engine=eng, kwargs={}, messages=TC_MESSAGE, max_new=600, sampling={},
                    tools=tc_tools(ctx), tool_choice=extra, grammar=(extra, TC_FN))
    return scen


def make_check_auto_absent_none(offered):
    """test_tool_choice.py L190-197: the content is the ANSWER (L191), every later prompt only extends the first and
    writes no call opening after it (L193-196), and the prompt offers the tools unless the choice was "none" (L197,
    `offered()` of L117-118: the description of the tool the template rendered). L190's status code is HTTP-only."""
    def check(ctx, sess):
        tok = ctx["tok"]
        got = []
        if text_of(sess["events"], "content") != TC_ANSWER:
            got.append("content=%r" % text_of(sess["events"], "content"))
        ps = [p["prompt"] for p in sess["passes"]]
        if not ps:
            return ["no pass recorded"]
        first, is_offered = ps[0], "search the web" in tok.decode(ps[0])
        for later in ps[1:]:
            if later[:len(first)] != first:
                got.append("a later prompt does not extend the first")
            if CALL_START in tok.decode(later[len(first):]):
                got.append("a later prompt opens a call")
        if is_offered != offered:
            got.append("offered=%r, want %r" % (is_offered, offered))
        return got
    return check


def scen_cut_by_max_tokens(ctx):
    """test_tool_choice.py L204 test_cut_by_max_tokens_is_not_a_tool_call: a forced call, thinking off and
    max_tokens 5 - the prompt ends with the opening (service L1531-1532) but the cap cuts the call off before it is
    a call at all."""
    eng = ctx["Hard"](ctx["tok"], None, max_context=32768, call_adapt=(TC_THOUGHT, TC_ANSWER))
    return dict(engine=eng, kwargs={"enable_thinking": False}, messages=TC_MESSAGE, max_new=5, sampling={},
                tools=tc_tools(ctx), tool_choice="required", grammar=("required", TC_FN))


def check_cut_by_max_tokens(ctx, sess):
    """test_tool_choice.py L206: the finish is "length" and there is no call at all - here the API's finish_reason is
    the done's own (api/openai.py L150 only answers "tool_calls" in place of "stop")."""
    got = []
    if finish_of(sess["done"]) != "length":
        got.append("finish=%r" % finish_of(sess["done"]))
    if calls_of(sess["events"]) != []:
        got.append("calls=%r" % calls_of(sess["events"]))
    return got


AN_ANSWER = "The answer is 4."                      # SlowThinker.ANSWER (L31)
AN_THOUGHT = "Weighing the options one by one. " * 60        # SlowThinker.THOUGHT (L30)
AN_EUR = "\u20ac" * 600          # test_answer_now.py L206: three bytes a character, so windows of four cut a character
AN_WINDOW = 3                    # SlowThinker.WINDOW (L34)
AN_WINDOW_EUR = 4                # test_answer_now.py L206: the same test sets the engine's WINDOW to 4 with its THOUGHT
AN_MESSAGE = [{"role": "user", "content": "2+2?"}]     # test_answer_now.py AnswerNowServer.chat_body (L107)


def scen_window_ends_inside_a_character(ctx):
    """test_tool_choice.py's sibling test_answer_now.py L203 test_a_window_that_ends_inside_a_character_goes_on_to_a_
    clean_point: the client asks to answer at thinking token 5 (L208: the fake's `hook`, which our `ask_before` ports
    with the fake's own position `at + k`), the first window ends at byte 8 - inside a character - so the service
    waits for a clean point: one window more, and the close follows the fourth character."""
    eng = ctx["Soft"](ctx["tok"], None, max_context=1 << 16,      # SlowThinker.__init__ (L39): max_context 1 << 16
                      slow=(AN_EUR, AN_ANSWER, AN_WINDOW_EUR), ask_before=5)
    return dict(engine=eng, kwargs={}, messages=AN_MESSAGE, max_new=20000, sampling={}, live=True)


def check_window_ends_inside_a_character(ctx, sess):
    """test_answer_now.py L212-215: the reasoning is four characters plus the close and the content the ANSWER
    (L212), there are three passes (L213) and the last prompt ends with those four characters plus the whole close
    (L214-215). L211's status code is HTTP-only."""
    tok = ctx["tok"]
    close = REASONING_CLOSE.split("</think>")[0]      # test_answer_now.py CLOSE (L20): what the close adds
    got = []
    if text_of(sess["events"], "reasoning") != AN_EUR[:4] + close:
        got.append("reasoning=%r" % text_of(sess["events"], "reasoning"))
    if text_of(sess["events"], "content") != AN_ANSWER:
        got.append("content=%r" % text_of(sess["events"], "content"))
    if len(sess["passes"]) != 3:
        got.append("passes=%d, want 3" % len(sess["passes"]))
    elif not tok.decode(sess["passes"][-1]["prompt"]).endswith(AN_EUR[:4] + REASONING_CLOSE):
        got.append("the last prompt does not end with four characters + the close")
    return got


def scen_unasked_reply_is_unchanged(ctx):
    """test_answer_now.py L216 test_unasked_reply_is_unchanged: nobody asks, so the SlowThinker thinks its whole
    THOUGHT (its default, L30) with its default WINDOW of 3 (L34), closes the thinking itself and answers."""
    eng = ctx["Soft"](ctx["tok"], None, max_context=1 << 16, slow=(AN_THOUGHT, AN_ANSWER, AN_WINDOW))
    return dict(engine=eng, kwargs={}, messages=AN_MESSAGE, max_new=20000, sampling={})


def check_unasked_reply_is_unchanged(ctx, sess):
    """test_answer_now.py L220-221: the reasoning is the whole THOUGHT and the content the ANSWER (L220), in one pass
    (L221). L218's status code is HTTP-only."""
    got = []
    if text_of(sess["events"], "reasoning") != AN_THOUGHT:
        got.append("reasoning=%r (len %d)" % (text_of(sess["events"], "reasoning")[:40],
                                              len(text_of(sess["events"], "reasoning"))))
    if text_of(sess["events"], "content") != AN_ANSWER:
        got.append("content=%r" % text_of(sess["events"], "content"))
    if len(sess["passes"]) != 1:
        got.append("passes=%d, want 1" % len(sess["passes"]))
    return got


BD_MESSAGE = [{"role": "user", "content": "2+2?"}]      # test_thinking_budget_dialects.py Budget.chat (L106)


def scen_budget_dialect_qwen(ctx):
    """test_thinking_budget_dialects.py L116 test_the_budget_caps_the_pass_and_the_dialect_closes_the_thinking for its
    Qwen case: `Budget.chat` (L104-114) posts max_tokens 2000 and reasoning_budget_tokens 20, and `Budget.start` (L97-99)
    builds the Service on the case's own dialect - `Qwen` (L36-38), which the mock Service already is without one
    (models/__init__.py dialect_for(None) L92-97, service.py L209). The engine is `ScriptEngine` (L70-92): max_context
    32768 (L75), no stop_soon in its signature (L79), and its branch tests the dialect's `reasoning_close` (L83) - the
    Qwen one is REASONING_CLOSE's text (models/qwen.py L13). Its `said` (L87) is what follows the last "<think>\n" the
    prompt holds, which `adapt`'s own split (test_server.py L3087) is for a prompt that holds that marker."""
    eng = ctx["Hard"](ctx["tok"], None, max_context=32768,
                      adapt=(TE_THOUGHT, TE_ANSWER, False, REASONING_CLOSE))
    return dict(engine=eng, kwargs={}, messages=BD_MESSAGE, max_new=2000,
                sampling={"reasoning_budget_tokens": 20})


def check_budget_dialect_qwen(ctx, sess):
    """test_thinking_budget_dialects.py L120-129: the first pass asks for the budget's 20 tokens (L120, the fake's
    `caps[0]`), the reasoning is THOUGHT[:20] plus the wrap-up up to its close (L122-123), the content the ANSWER
    (L124) and the finish "stop" (L125), and the second prompt is the first plus THOUGHT[:20] plus the whole wrap-up
    (L128-129). L119's status code is HTTP-only."""
    tok = ctx["tok"]
    wrap = REASONING_WRAP_UP.split("</think>")[0]        # L122's wrap-up (models/qwen.py L14) split at L123's close
    got = []
    if not sess["passes"] or sess["passes"][0]["cap_asked"] != 20:
        got.append("cap_asked=%r" % (sess["passes"][0]["cap_asked"] if sess["passes"] else None))
    if text_of(sess["events"], "reasoning") != TE_THOUGHT[:20] + wrap:
        got.append("reasoning=%r" % text_of(sess["events"], "reasoning"))
    if text_of(sess["events"], "content") != TE_ANSWER:
        got.append("content=%r" % text_of(sess["events"], "content"))
    if finish_of(sess["done"]) != "stop":
        got.append("finish=%r" % finish_of(sess["done"]))
    ps = [p["prompt"] for p in sess["passes"]]
    if len(ps) < 2:
        got.append("passes=%d" % len(ps))
    elif ps[1] != ps[0] + tok.encode(TE_THOUGHT[:20]) + tok.encode(REASONING_WRAP_UP, parse_special=True):
        got.append("second prompt is not first + THOUGHT[:20] + the wrap-up")
    return got


# --- run 7f: the grammar sessions of test_grammar.py L251-312 ----------------------------------------------------

G_MSG = [{"role": "user", "content": "hi"}]                # test_grammar.py msgs (L258)
G_FN = {"name": "get_weather", "description": "weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
                                                           # test_grammar.py FN (L24)
G_TOOL = {"type": "function", "function": G_FN}            # test_grammar.py TOOL (L25)
G_FORCED = {"type": "function", "function": {"name": "get_weather"}}
                                                           # grammar_for's tool_choice (L261)
G_CALL = "<parameter=city>\nNYC\n</parameter" + TC_GT + "\n</function" + TC_GT + "\n</tool_call" + TC_GT
                                                           # L256/L271: how the test's fakes end the forced call


def scen_grammar_forced_no_thinking(ctx):
    """test_grammar.py L255-263, part 1: thinking off, a forced call and a grammar - the plain MockEngine
    (L256, its end token included), the Service built with the grammar constructor argument (L257), prepare
    with the forced opening and cap 64 (L259-260), run given the grammar grammar_for builds (L261-263)."""
    eng = ctx["Mock"](ctx["tok"], G_CALL, max_context=4096)         # L256
    return dict(engine=eng, service={"grammar": True}, messages=G_MSG, max_new=64,
                kwargs={"enable_thinking": False}, tools=[G_TOOL], force_tool="get_weather",
                grammar=(G_FORCED, [G_TOOL]), sampling={})


def check_grammar_forced_no_thinking(ctx, sess):
    """test_grammar.py L264-267: req_samp.get("_gprompt") is not None (L266) and the ids from there on decode
    to the forced opening (L267)."""
    tok = ctx["tok"]
    got = []
    gp = sess["passes"][0]["sampling"].get(GPROMPT_KEY)             # L264-265
    if gp is None:                                                  # L266 assertIsNotNone
        got.append("pass 0 sampling has no _gprompt")
    elif tok.decode(sess["passes"][0]["prompt"][gp:]) != ctx["svc"].dialect.forced_opening("get_weather"):
        got.append("the ids from _gprompt on are not the forced opening")   # L267
    return got


def scen_grammar_thinking_second_pass(ctx):
    """test_grammar.py L269-286, part 2: thinking on and the `TwoPass` fake (L273-281): the reply "hmm</think>"
    closes the thinking itself, the second reply finishes the forced call; `run` gets the same grammar as in
    part 1 (L285, the one `grammar_for` of L261 builds - deterministic, so re-calling it gives that value)."""
    eos = ids_of(ctx["tok"], IM_END)[0]                       # L270
    eng = ctx["Replies"](ctx["tok"], ["hmm</think>", G_CALL], eos, max_context=4096)   # L271, L281
    return dict(engine=eng, service={"grammar": True}, messages=G_MSG, max_new=128,
                kwargs={"enable_thinking": True}, tools=[G_TOOL], force_tool="get_weather",
                grammar=(G_FORCED, [G_TOOL]), sampling={})


def check_grammar_thinking_second_pass(ctx, sess):
    """test_grammar.py L287-292: two requests (L287), no `_gprompt` in the first one's sampling (L288), and the
    ids of the second one from its `_gprompt` on hold a `<tool_call>` (L291-292)."""
    tok = ctx["tok"]
    got = []
    ps = sess["passes"]
    if len(ps) != 2:                                          # L287
        got.append("passes=%d, want 2" % len(ps))
        return got
    if GPROMPT_KEY in ps[0]["sampling"]:                      # L288
        got.append("pass 0 sampling has _gprompt")
    gp2 = ps[1]["sampling"].get(GPROMPT_KEY)                  # L289-290
    if gp2 is None:                                           # L291 assertIsNotNone
        got.append("pass 1 sampling has no _gprompt")
    elif CALL_START not in tok.decode(ps[1]["prompt"][gp2:]):    # L292 (frontend L858: CALL_START is that tag)
        got.append("the ids from _gprompt on hold no tool-call tag")
    return got


def scen_grammar_json_wrap_up(ctx):
    """test_grammar.py L294-309, part 3: no tools and no force, thinking on, the `WrapPass` fake (L297-305) and
    the json_object grammar with a reasoning_max_tokens 5 wrap-up that `run` is given as-is (L308-309) - a
    thinking-budget continuation, so pass 2 must not get a `_gprompt`."""
    eos = ids_of(ctx["tok"], IM_END)[0]                       # L270 (the part-2 block's eos)
    eng = ctx["Replies"](ctx["tok"], ["abcde", '{"a": 1}'], eos, max_context=4096)   # L295, L305
    return dict(engine=eng, service={"grammar": True}, messages=G_MSG, max_new=128,
                kwargs={"enable_thinking": True}, tools=None,
                sampling={GRAMMAR_KEY: {"kind": "json_object"}, "reasoning_max_tokens": 5})


def check_grammar_json_wrap_up(ctx, sess):
    """test_grammar.py L310-311: two requests, and the second one's sampling has no `_gprompt`."""
    got = []
    ps = sess["passes"]
    if len(ps) != 2:                                          # L310
        got.append("passes=%d, want 2" % len(ps))
    elif GPROMPT_KEY in ps[1]["sampling"]:                    # L311
        got.append("pass 1 sampling has _gprompt")
    return got


# --- run 7g: the quoted marker of test_marker_in_a_quote.py L85-146, and the last two budget-dialect tests --------
#
# The test's engine is the plain `MockEngine` (test_marker_in_a_quote.py L76) - the `Mock` class above ports its
# `generate` (mock.py L40-44, L63-80) line by line - and `run_reply` (L74-86) builds it with `max_context=4096`
# (the same CTX the Mock class defaults to), sets `svc.answer_room = 0` (L78) and calls `run` directly on
# `tok.encode("hi")`, thinking False, tools [], sampling {}, a fresh cancel Event (L80). The turn-end continuation
# itself is `Service.run`'s (S1992-1998: the marker goes on as text while the answer ends inside a quote), recorded.


def scen_marker_in_quote_continued(ctx):
    """test_marker_in_a_quote.py L85 test_the_reply_goes_on_after_a_marker_in_a_quote: the first pass ends where
    the model quotes the marker, the second writes the rest of the sentence."""
    eng = ctx["Mock"](ctx["tok"], ["the answer is `", "` closes the mention. Done."])   # L76, L86
    return dict(engine=eng, direct="hi", svc={"answer_room": 0}, max_new=400, sampling={})   # L77-80


def check_marker_in_quote_continued(ctx, sess):
    """test_marker_in_a_quote.py L87: two requests; L88: the text holds the whole sentence with the marker as
    text; L90-92: the second prompt ends with the backtick and the marker encoded parse_special=False."""
    tok = ctx["tok"]
    got = []
    if len(sess["passes"]) != 2:                                          # L87
        got.append("passes=%d, want 2" % len(sess["passes"]))
    want = "the answer is `<|im_end|>` closes the mention. Done."
    if want not in text_of(sess["events"], "content"):                    # L88
        got.append("content=%r" % text_of(sess["events"], "content"))
    if len(sess["passes"]) >= 2:
        marker = tok.encode(IM_END, parse_special=False)                   # L90
        tail = sess["passes"][1]["prompt"][-len(marker) - 1:]              # L91
        if tail != tok.encode("`", parse_special=False) + marker:          # L91-92
            got.append("pass 1 prompt tail=%r" % (tail,))
    return got


def scen_plain_end_untouched(ctx):
    """test_marker_in_a_quote.py L95 test_a_plain_end_is_untouched: an answer that ends on no quote just ends."""
    eng = ctx["Mock"](ctx["tok"], ["all done here."])            # L76, L96
    return dict(engine=eng, direct="hi", svc={"answer_room": 0}, max_new=400, sampling={})   # L77-80


def check_plain_end_untouched(ctx, sess):
    """test_marker_in_a_quote.py L97: one request; L98: the text is the answer."""
    got = []
    if len(sess["passes"]) != 1:                                 # L97
        got.append("passes=%d, want 1" % len(sess["passes"]))
    if text_of(sess["events"], "content") != "all done here.":   # L98
        got.append("content=%r" % text_of(sess["events"], "content"))
    return got


def scen_closed_quote_end_untouched(ctx):
    """test_marker_in_a_quote.py L100 test_an_end_after_a_closed_quote_is_untouched: the quote closed before the
    end opens nothing."""
    eng = ctx["Mock"](ctx["tok"], ["it is `x`."])                # L76, L101
    return dict(engine=eng, direct="hi", svc={"answer_room": 0}, max_new=400, sampling={})   # L77-80


def check_closed_quote_end_untouched(ctx, sess):
    """test_marker_in_a_quote.py L102: one request; L103: the text is the answer."""
    got = []
    if len(sess["passes"]) != 1:                                 # L102
        got.append("passes=%d, want 1" % len(sess["passes"]))
    if text_of(sess["events"], "content") != "it is `x`.":       # L103
        got.append("content=%r" % text_of(sess["events"], "content"))
    return got


MQ_WRAPPED = '"* Rain feeds rivers.\n* Rain cools the air.'      # test_marker_in_a_quote.py L107


def make_scen_wrapped_answer(reply):
    """test_marker_in_a_quote.py L105 test_an_answer_wrapped_in_quotes_ends_at_its_closing_quote: the L108 loop's
    two replies are separate sessions; one run_reply (L110) each."""
    def scen(ctx):
        eng = ctx["Mock"](ctx["tok"], [reply])                   # L76, L110
        return dict(engine=eng, direct="hi", svc={"answer_room": 0}, max_new=400, sampling={})   # L77-80
    return scen


def make_check_wrapped_answer(reply):
    """test_marker_in_a_quote.py L111: one request; L112: the text is the reply, its closing quote included."""
    def check(ctx, sess):
        got = []
        if len(sess["passes"]) != 1:                             # L111
            got.append("passes=%d, want 1" % len(sess["passes"]))
        if text_of(sess["events"], "content") != reply:          # L112
            got.append("content=%r" % text_of(sess["events"], "content"))
        return got
    return check


def scen_marker_after_stray_quote(ctx):
    """test_marker_in_a_quote.py L114 test_a_marker_quoted_after_a_stray_quote_is_continued: with a stray quote
    earlier in the answer, the marker quoted after it is still the text the model writes about."""
    eng = ctx["Mock"](ctx["tok"], ['QUOTE = \'"\'\nEND = "', '"\nDone.'])     # L76, L115
    return dict(engine=eng, direct="hi", svc={"answer_room": 0}, max_new=400, sampling={})   # L77-80


def check_marker_after_stray_quote(ctx, sess):
    """test_marker_in_a_quote.py L116: two requests; L117: the text with the marker as text."""
    got = []
    if len(sess["passes"]) != 2:                                              # L116
        got.append("passes=%d, want 2" % len(sess["passes"]))
    want = 'QUOTE = \'"\'\nEND = "<|im_end|>"\nDone.'
    if text_of(sess["events"], "content") != want:                            # L117
        got.append("content=%r" % text_of(sess["events"], "content"))
    return got


def scen_each_double_quoted_marker(ctx):
    """test_marker_in_a_quote.py L119 test_each_marker_in_double_quotes_is_continued: a turn quoting the marker
    twice in double quotes gets one continuation each."""
    eng = ctx["Mock"](ctx["tok"], ['the format is "', '" and "', '" closes it. Done.'])    # L76, L120
    return dict(engine=eng, direct="hi", svc={"answer_room": 0}, max_new=400, sampling={})   # L77-80


def check_each_double_quoted_marker(ctx, sess):
    """test_marker_in_a_quote.py L121: three requests; L122: the text with both markers as text."""
    got = []
    if len(sess["passes"]) != 3:                                               # L121
        got.append("passes=%d, want 3" % len(sess["passes"]))
    want = 'the format is "<|im_end|>" and "<|im_end|>" closes it. Done.'
    if text_of(sess["events"], "content") != want:                             # L122
        got.append("content=%r" % text_of(sess["events"], "content"))
    return got


def scen_each_quoted_marker(ctx):
    """test_marker_in_a_quote.py L124 test_each_marker_in_a_quote_is_continued: the same turn with backticks."""
    eng = ctx["Mock"](ctx["tok"], ["the format is `", "` and `", "` closes it. Done."])    # L76, L126
    return dict(engine=eng, direct="hi", svc={"answer_room": 0}, max_new=400, sampling={})   # L77-80


def check_each_quoted_marker(ctx, sess):
    """test_marker_in_a_quote.py L127: three requests; L128: the text with both markers as text."""
    got = []
    if len(sess["passes"]) != 3:                                               # L127
        got.append("passes=%d, want 3" % len(sess["passes"]))
    want = "the format is `<|im_end|>` and `<|im_end|>` closes it. Done."
    if text_of(sess["events"], "content") != want:                             # L128
        got.append("content=%r" % text_of(sess["events"], "content"))
    return got


def scen_continuation_no_room_ends(ctx):
    """test_marker_in_a_quote.py L130 test_a_continuation_with_no_room_left_still_ends_the_turn: the marker's
    pieces cost tokens, so a reply at its cap of max_tokens=8 ends there instead of going on."""
    eng = ctx["Mock"](ctx["tok"], ["it is `"])                   # L76, L132
    return dict(engine=eng, direct="hi", svc={"answer_room": 0}, max_new=8, sampling={})   # L77-80, L132


def check_continuation_no_room_ends(ctx, sess):
    """test_marker_in_a_quote.py L133: at most two requests; L134: the finish is "stop"."""
    got = []
    if len(sess["passes"]) > 2:                                  # L133
        got.append("passes=%d, want <= 2" % len(sess["passes"]))
    if finish_of(sess["done"]) != "stop":                        # L134
        got.append("finish=%r" % finish_of(sess["done"]))
    return got


def scen_continuations_capped(ctx):
    """test_marker_in_a_quote.py L136 test_the_continuations_are_capped: the one string script repeats (L139),
    and the test patches `serve.service.ends_in_a_quote` to True for the whole run (L142) - an engine whose
    every turn ends inside a quote cannot keep the reply going for ever."""
    eng = ctx["Mock"](ctx["tok"], "it is `")                     # L139 (the string script, no max_context given)
    return dict(engine=eng, direct="hi", svc={"answer_room": 0}, max_new=2000, sampling={},   # L141, L143
                patch={"serve.service.ends_in_a_quote": True})   # L142


def check_continuations_capped(ctx, sess):
    """test_marker_in_a_quote.py L146: QUOTE_CONTINUE_MAX continuations and no more; L147: the cap ends the
    turn with "stop", it does not hang it."""
    got = []
    if len(sess["passes"]) != QUOTE_CONTINUE_MAX + 1:            # L146
        got.append("passes=%d, want %d" % (len(sess["passes"]), QUOTE_CONTINUE_MAX + 1))
    if finish_of(sess["done"]) != "stop":                        # L147
        got.append("finish=%r" % finish_of(sess["done"]))
    return got


# the last two budget-dialect tests, Qwen case only (as in run 7e). The file's `ScriptEngine` (L70-92) is what the
# existing prompt-adaptive `adapt` engine with its 4th field is: its branch tests `c.dialect.reasoning_close` (L83,
# the Qwen one REASONING_CLOSE, as run 7e cited for L116), its reply goes out whole on such a prompt (L84 = the
# adapt branch's `answer`), its else is `full = THOUGHT + c.close + reply` (L86) - QwenCase.close is "</think>\n\n"
# (L38), the adapt branch's own close - and its `said` is what follows the last opener (L87) with QwenCase.opener
# "<think>\n" (L37), the adapt split. The recorded prompts all carry the opener: the template's generation prompt
# opens the thinking itself (the QwenCase comment at L37).

def bd_call():
    """test_thinking_budget_dialects.py QwenCase.call (L44), read once `main` has bound CALL_START."""
    return (CALL_START + "\n<function=search>\n<parameter=q>\n2+2\n</parameter" + TC_GT + "\n</function" + TC_GT
            + "\n</tool_call" + TC_GT)
BD_TOOLS = [{"type": "function", "function": {"name": "search", "description": "search the web",
                                              "parameters": {"type": "object",
                                                             "properties": {"q": {"type": "string"}}}}}]
                                                                # test_thinking_budget_dialects.py TOOLS (L24-26)
def scen_budget_dialect_call_cut(ctx):
    """test_thinking_budget_dialects.py L131 test_a_call_the_capped_pass_cuts_goes_on_with_nothing_inserted, Qwen
    case: `Budget.chat` (L104-114) posts max_tokens 2000, reasoning_budget_tokens the budget below and TOOLS; the
    engine is `ScriptEngine(self.case, self.case.call)` (L73, reply = the call). The budget =
    len(encode(THOUGHT + close)) + 12 (L135): the thinking ends inside the capped pass, the call does not."""
    tok = ctx["tok"]
    budget = len(tok.encode(TE_THOUGHT + "</think>\n\n")) + 12      # L135 (QwenCase.close is "</think>\n\n", L38)
    eng = ctx["Hard"](tok, None, max_context=32768,                 # ScriptEngine L75
                      adapt=(TE_THOUGHT, bd_call(), False, REASONING_CLOSE))   # reply = the call (L132)
    return dict(engine=eng, kwargs={}, messages=BD_MESSAGE, max_new=2000,   # L106: max_tokens 2000
                sampling={"reasoning_budget_tokens": budget}, tools=list(BD_TOOLS))   # L136


def check_budget_dialect_call_cut(ctx, sess):
    """test_thinking_budget_dialects.py L137-145: caps[0] is the budget (L138, the fake's
    `caps[0]`); the second prompt is the first plus `written[:budget]` (L139-140) - nothing inserted; the
    reasoning is the THOUGHT (L142) and the call came out (L143-144); finish "tool_calls" (L145) is the API's own
    finish (api/openai.py L150, as run 7e cited for test_tool_choice.py): the record holds the done's "stop" plus
    the whole call. L137's status code is HTTP-only."""
    tok = ctx["tok"]
    budget = len(tok.encode(TE_THOUGHT + "</think>\n\n")) + 12      # L135
    written = tok.encode(TE_THOUGHT + "</think>\n\n" + bd_call())   # L134 (`written`)
    got = []
    if not sess["passes"] or sess["passes"][0]["cap_asked"] != budget:     # L138
        got.append("cap_asked=%r" % (sess["passes"][0]["cap_asked"] if sess["passes"] else None))
    ps = [p["prompt"] for p in sess["passes"]]
    if len(ps) < 2:
        got.append("passes=%d" % len(ps))
    elif ps[1] != ps[0] + written[:budget]:                         # L140
        got.append("second prompt is not first + written[:budget]")
    if text_of(sess["events"], "reasoning").strip() != TE_THOUGHT.strip():   # L142
        got.append("reasoning=%r" % text_of(sess["events"], "reasoning"))
    if calls_of(sess["events"]) != [("search", {"q": "2+2"})]:      # L143-144
        got.append("calls=%r" % calls_of(sess["events"]))
    if finish_of(sess["done"]) != "stop":                           # L145 via api/openai.py L150
        got.append("finish=%r" % finish_of(sess["done"]))
    return got


def scen_budget_dialect_unset_max_tokens(ctx):
    """test_thinking_budget_dialects.py L147 test_unset_max_tokens_with_text_prompt_does_not_overflow_on_wrapup,
    Qwen case: the `Budget.chat` body with max_tokens left out (L167) - the handler hands `prepare` max_new 0
    (L1099, `_checked_max_tokens` L120-129: unset = 0 = the rest of the context), which prepare answers with the
    full-context cap on a PromptText(clip=True) (service.py L1500-1505) - and the test sets `takes_text` on the
    engine (L152) and puts the `counted` wrapper over its generate (L154-166), the `counted` engine option above.
    The body is the L116 test's minus max_tokens, reasoning_budget_tokens 20 (L167)."""
    eng = ctx["Hard"](ctx["tok"], None, max_context=32768, takes_text=True, counted=True,     # L152, L154-166
                      adapt=(TE_THOUGHT, TE_ANSWER, False, REASONING_CLOSE))                  # ScriptEngine L73
    return dict(engine=eng, kwargs={}, messages=BD_MESSAGE, max_new=0,                        # L167: no max_tokens
                sampling={"reasoning_budget_tokens": 20})


def check_budget_dialect_unset_max_tokens(ctx, sess):
    """test_thinking_budget_dialects.py L171-174: the content is the ANSWER (L172), the finish "stop" (L173) and
    the wrap-up pass stays within the engine's context (L174): the second prompt plus its cap at most 32768.
    L171's status code is HTTP-only."""
    got = []
    if text_of(sess["events"], "content") != TE_ANSWER:                 # L172
        got.append("content=%r" % text_of(sess["events"], "content"))
    if finish_of(sess["done"]) != "stop":                                # L173
        got.append("finish=%r" % finish_of(sess["done"]))
    ps = sess["passes"]
    if len(ps) < 2:
        got.append("passes=%d, want a wrap-up pass" % len(ps))
    elif len(ps[1]["prompt"]) + ps[1]["cap_asked"] > 32768:              # L174
        got.append("pass 1: %d ids + cap %d > 32768" % (len(ps[1]["prompt"]), ps[1]["cap_asked"]))
    return got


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
    ("test_budget_wrap.py:125 test_a_clipped_cap_stops_soon_and_keeps_the_window",
     scen_clipped_cap_window, check_clipped_cap_window),
    ("test_budget_wrap.py:137 test_a_cap_over_the_context_is_a_400_before_any_token [stream=false]",
     make_scen_cap_over_context(False), make_check_cap_over_context(False)),
    ("test_budget_wrap.py:137 test_a_cap_over_the_context_is_a_400_before_any_token [stream=true]",
     make_scen_cap_over_context(True), make_check_cap_over_context(True)),
    ("test_budget_wrap.py:150 test_a_small_answer_room_is_not_spent_on_the_window",
     scen_small_room, check_small_room),
    ("test_budget_wrap.py:163 test_a_soft_wrap_keeps_at_most_its_bound_past_the_budget",
     scen_soft_wrap_bound, check_soft_wrap_bound),
    ("test_budget_wrap.py:174 test_soft_stops_need_no_live_tracker",
     scen_soft_no_live, check_soft_no_live),
    ("test_budget_wrap.py:183 test_without_stop_soon_the_clipped_cap_still_answers",
     scen_no_stop_soon_answers, check_no_stop_soon_answers),
    ("test_server.py:3355 test_answer_room_preserves_explicit_opt_outs_and_budget_precedence "
     "[reasoning_budget_tokens=0,thinking_budget_tokens=10]",
     make_scen_opt_outs(OPT_OUTS[0]), make_check_opt_outs(OPT_OUTS[0])),
    ("test_server.py:3355 test_answer_room_preserves_explicit_opt_outs_and_budget_precedence "
     "[thinking_budget_tokens=0,thinking.budget_tokens=10]",
     make_scen_opt_outs(OPT_OUTS[1]), make_check_opt_outs(OPT_OUTS[1])),
    ("test_server.py:3355 test_answer_room_preserves_explicit_opt_outs_and_budget_precedence "
     "[thinking.budget_tokens=0]",
     make_scen_opt_outs(OPT_OUTS[2]), make_check_opt_outs(OPT_OUTS[2])),
    ("test_server.py:3366 test_answer_room_keeps_smaller_budgets_and_clamps_server_defaults "
     "[default=0,fields=reasoning_budget_tokens=100]",
     make_scen_keep_budget(*BUDGET_DEFAULTS[0][:2]), make_check_keep_budget(*BUDGET_DEFAULTS[0])),
    ("test_server.py:3366 test_answer_room_keeps_smaller_budgets_and_clamps_server_defaults "
     "[default=100,fields=none]",
     make_scen_keep_budget(*BUDGET_DEFAULTS[1][:2]), make_check_keep_budget(*BUDGET_DEFAULTS[1])),
    ("test_server.py:3366 test_answer_room_keeps_smaller_budgets_and_clamps_server_defaults "
     "[default=1000,fields=none]",
     make_scen_keep_budget(*BUDGET_DEFAULTS[2][:2]), make_check_keep_budget(*BUDGET_DEFAULTS[2])),
    ("test_server.py:3366 test_answer_room_keeps_smaller_budgets_and_clamps_server_defaults "
     "[default=1000,fields=reasoning_budget_tokens=100]",
     make_scen_keep_budget(*BUDGET_DEFAULTS[3][:2]), make_check_keep_budget(*BUDGET_DEFAULTS[3])),
    ("test_tool_choice.py:154 test_forced_after_the_thinking [tool_choice=required]",
     make_scen_forced_after("required"), make_check_forced_after(None)),
    ("test_tool_choice.py:154 test_forced_after_the_thinking [tool_choice=named search]",
     make_scen_forced_after(TC_NAMED), make_check_forced_after("search")),
    ("test_tool_choice.py:167 test_forced_without_thinking_ends_the_prompt [tool_choice=required]",
     make_scen_forced_without_thinking("required"), make_check_forced_without_thinking(None)),
    ("test_tool_choice.py:167 test_forced_without_thinking_ends_the_prompt [tool_choice=named search]",
     make_scen_forced_without_thinking(TC_NAMED), make_check_forced_without_thinking("search")),
    ("test_tool_choice.py:179 test_budget_wrap_up_opens_the_call",
     scen_budget_wrap_opens_call, check_budget_wrap_opens_call),
    ("test_tool_choice.py:186 test_auto_absent_and_none_leave_it_to_the_model [tool_choice=absent]",
     make_scen_auto_absent_none(None), make_check_auto_absent_none(True)),
    ("test_tool_choice.py:186 test_auto_absent_and_none_leave_it_to_the_model [tool_choice=auto]",
     make_scen_auto_absent_none("auto"), make_check_auto_absent_none(True)),
    ("test_tool_choice.py:186 test_auto_absent_and_none_leave_it_to_the_model [tool_choice=none]",
     make_scen_auto_absent_none("none"), make_check_auto_absent_none(False)),
    ("test_tool_choice.py:204 test_cut_by_max_tokens_is_not_a_tool_call",
     scen_cut_by_max_tokens, check_cut_by_max_tokens),
    ("test_answer_now.py:203 test_a_window_that_ends_inside_a_character_goes_on_to_a_clean_point",
     scen_window_ends_inside_a_character, check_window_ends_inside_a_character),
    ("test_answer_now.py:216 test_unasked_reply_is_unchanged",
     scen_unasked_reply_is_unchanged, check_unasked_reply_is_unchanged),
    ("test_thinking_budget_dialects.py:116 test_the_budget_caps_the_pass_and_the_dialect_closes_the_thinking [Qwen]",
     scen_budget_dialect_qwen, check_budget_dialect_qwen),
    ("test_grammar.py:251 test_gprompt_set_for_forced_tool_without_thinking_and_after_thinking "
     "[forced call, no thinking]",
     scen_grammar_forced_no_thinking, check_grammar_forced_no_thinking),
    ("test_grammar.py:251 test_gprompt_set_for_forced_tool_without_thinking_and_after_thinking "
     "[thinking closes itself, second pass forced]",
     scen_grammar_thinking_second_pass, check_grammar_thinking_second_pass),
    ("test_grammar.py:251 test_gprompt_set_for_forced_tool_without_thinking_and_after_thinking "
     "[json wrap-up, no force]",
     scen_grammar_json_wrap_up, check_grammar_json_wrap_up),
    ("test_marker_in_a_quote.py:85 test_the_reply_goes_on_after_a_marker_in_a_quote",
     scen_marker_in_quote_continued, check_marker_in_quote_continued),
    ("test_marker_in_a_quote.py:95 test_a_plain_end_is_untouched",
     scen_plain_end_untouched, check_plain_end_untouched),
    ("test_marker_in_a_quote.py:100 test_an_end_after_a_closed_quote_is_untouched",
     scen_closed_quote_end_untouched, check_closed_quote_end_untouched),
    ("test_marker_in_a_quote.py:105 test_an_answer_wrapped_in_quotes_ends_at_its_closing_quote "
     "[closing quote right after the text]",
     make_scen_wrapped_answer(MQ_WRAPPED + '"'), make_check_wrapped_answer(MQ_WRAPPED + '"')),
    ("test_marker_in_a_quote.py:105 test_an_answer_wrapped_in_quotes_ends_at_its_closing_quote "
     "[closing quote on its own line]",
     make_scen_wrapped_answer(MQ_WRAPPED + '\n"'), make_check_wrapped_answer(MQ_WRAPPED + '\n"')),
    ("test_marker_in_a_quote.py:114 test_a_marker_quoted_after_a_stray_quote_is_continued",
     scen_marker_after_stray_quote, check_marker_after_stray_quote),
    ("test_marker_in_a_quote.py:119 test_each_marker_in_double_quotes_is_continued",
     scen_each_double_quoted_marker, check_each_double_quoted_marker),
    ("test_marker_in_a_quote.py:124 test_each_marker_in_a_quote_is_continued",
     scen_each_quoted_marker, check_each_quoted_marker),
    ("test_marker_in_a_quote.py:130 test_a_continuation_with_no_room_left_still_ends_the_turn",
     scen_continuation_no_room_ends, check_continuation_no_room_ends),
    ("test_marker_in_a_quote.py:136 test_the_continuations_are_capped",
     scen_continuations_capped, check_continuations_capped),
    ("test_thinking_budget_dialects.py:131 test_a_call_the_capped_pass_cuts_goes_on_with_nothing_inserted [Qwen]",
     scen_budget_dialect_call_cut, check_budget_dialect_call_cut),
    ("test_thinking_budget_dialects.py:147 test_unset_max_tokens_with_text_prompt_does_not_overflow_on_wrapup "
     "[Qwen]", scen_budget_dialect_unset_max_tokens, check_budget_dialect_unset_max_tokens),
]


def build_session(ctx, name, scen):
    """One scenario: build its inputs, run the REAL Service.run, record it."""
    from serve.live import LiveRequest
    from serve.prompt import PromptText

    kw = scen(ctx)
    engine = kw["engine"]
    # a scenario may give `service={...}`: extra Service constructor arguments, the way test_grammar.py L257
    # builds its grammar Service (`grammar` is service.py L198's constructor argument, not an attribute)
    svc = Service(engine, ctx["tok"], ctx["tmpl"], **kw.get("service", {}))
    svc_attrs = kw.get("svc", {})
    for attr, value in svc_attrs.items():
        setattr(svc, attr, value)
    ctx["svc"] = svc
    if kw.get("direct") is not None:
        # test_marker_in_a_quote.py `run_reply` L74-86: `run` is called directly on `tok.encode("hi")` (L80),
        # thinking False, tools [], sampling {}, max_tokens given - no prepare, no force, no live tracker.
        ids = ctx["tok"].encode(kw["direct"])
        thinking, max_new, tools, force = False, kw["max_new"], kw.get("tools", []), kw.get("force")
    elif kw.get("raw"):
        # test_budget_wrap.py L177-180: `run` called directly on a PromptText(clip=True) the test renders itself,
        # thinking True, tools None, max_new CTX - CTX_SLACK - no prepare, no live tracker, no force.
        ids = PromptText(svc.tok, svc.render_text([{"role": "user", "content": "two plus two?"}], None, {})[0],
                         clip=True)
        thinking, max_new, tools = True, TB_CTX - CTX_SLACK, None
        force = kw.get("force")
    else:
        tools, force = kw.get("tools", []), kw.get("force")
        if "tool_choice" in kw:
            # handler._openai L1091: the request's own tool_choice into the tools the run offers and the opening of the
            # call its reply must make (`frontend.forced_call` L1014-1034 with the Service's own dialect's
            # `forced_opening`). The 400 a bad choice is belongs to the HTTP layer and is not recorded.
            tools, force = forced_call(kw["tool_choice"], tools, svc.dialect.forced_opening)
        if "force_tool" in kw:
            # test_grammar.py L259-260/L283-284: the forced opening `svc.dialect.forced_opening(name)` handed
            # to `prepare` and `run` by hand - the same text frontend.forced_call builds on the handler path
            force = svc.dialect.forced_opening(kw["force_tool"])
        if "grammar" in kw:
            # the `_grammar` `Service.grammar_for` (service.py L715-719) builds for the request: test_grammar.py
            # L261 puts it into the dict `run` is given (L262/L285), and handler.py L1099-1100 does the same for
            # every tool_choice request - a request holding no grammar of its own, so `_explicit_grammar`
            # (handler.py L1331-1340) hands the `own` grammar_for value on unchanged
            kw["sampling"] = {GRAMMAR_KEY: svc.grammar_for(tools, kw["grammar"][0], kw["grammar"][1], None),
                              **kw["sampling"]}
        ids, thinking, max_new = svc.prepare(kw.get("messages", [{"role": "user", "content": "two plus two?"}]),
                                            tools, kw["kwargs"], max_new=kw["max_new"], force=force)
    live = LiveRequest("s", None, None) if kw.get("live") else None
    with _quiet(), _patches(kw.get("patch")):
        if kw.get("error"):
            # test_budget_wrap.py L137: the Service raises before any token and the HTTP path answers 400 - the
            # scenario records that error as its done instead of events.
            try:
                events, done = record_session(svc, engine, ids, thinking, tools, max_new,
                                              kw["sampling"], force=force, live=live)
            except Exception as e:  # noqa: BLE001 - the test asserts this very failure (its code==400)
                events, done = [], {"error": "%s: %s" % (type(e).__name__, e)}
        else:
            events, done = record_session(svc, engine, ids, thinking, tools, max_new,
                                          kw["sampling"], force=force, live=live)
    prompt = list(ids.ids()) if not isinstance(ids, list) else list(ids)
    inputs = {"prompt": prompt, "thinking": bool(thinking), "max_new": max_new,
              "sampling": kw["sampling"], "tools": tools, "force": force,
              "svc": svc_attrs}
    if kw.get("service"):
        # the Service constructor arguments beyond (engine, tokenizer, template) as given (test_grammar.py
        # L257's grammar=True); a session built the plain way carries no "service" key
        inputs["service"] = dict(kw["service"])
    if kw.get("patch"):
        # the mock.patch of the Python test (test_marker_in_a_quote.py L142): patched target -> the value its
        # mock returns, recorded so a replay holds that function there for the whole run
        inputs["patch"] = dict(kw["patch"])
    # (a) every session records the engine's softness, (c) an `ask_before` engine records its k; both go through
    # setdefault so the adapt/call_adapt/slow/counted entries below add to the dict instead of replacing it
    inputs.setdefault("engine", {})["soft"] = getattr(engine, "soft", False)
    inputs.setdefault("engine", {})["max_context"] = engine.max_context
    if engine.adapt is not None:
        inputs.setdefault("engine", {})["adapt"] = list(engine.adapt)
    if engine.call_adapt is not None:
        inputs.setdefault("engine", {})["call_adapt"] = [engine.call_adapt[0], engine.call_adapt[1]]
    if engine.slow is not None:
        inputs.setdefault("engine", {})["slow"] = [engine.slow[0], engine.slow[1], engine.slow[2]]
    if getattr(engine, "counted", False):
        # the `counted` text-prompt wrapper of test_thinking_budget_dialects.py L157-167 (run 7g): it settles the
        # prompt with the cap as asked and heartbeats, never clips it - so a clip=True prompt stays unclipped
        inputs.setdefault("engine", {})["counted"] = True
    if getattr(engine, "ask_before", None) is not None:
        inputs.setdefault("engine", {})["ask_before"] = engine.ask_before
    return {"name": name, "inputs": inputs,
            "passes": engine.passes, "events": events, "done": done}


def _quiet():
    """The prints of `Service.run` ([server] ...) do not belong in the report."""
    return contextlib.redirect_stdout(io.StringIO())


@contextlib.contextmanager
def _patches(patch):
    """The `unittest.mock.patch` context of the Python test, applied for the run and nothing else: every
    "module.func" of the mapping is patched to `return_value` the way the test patches it
    (test_marker_in_a_quote.py L142 patches `serve.service.ends_in_a_quote` to True)."""
    if not patch:
        yield
        return
    with contextlib.ExitStack() as stack:
        for target, value in patch.items():
            stack.enter_context(mock.patch(target, return_value=value))
        yield


def main(argv=None):
    global CTX_SLACK, REASONING_CLOSE, REASONING_WRAP_UP, WRAP_SOFT_MAX, QUOTE_CONTINUE_MAX, Service
    global CALL_START, forced_call, openai_to_messages, GRAMMAR_KEY, GPROMPT_KEY
    ap = argparse.ArgumentParser(prog="gen_shaper_corpus.py")
    ap.add_argument("--basalt", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--debug", default=None, help="print one session instead of writing the file")
    args = ap.parse_args(argv)
    sys.dont_write_bytecode = True
    basalt = os.path.abspath(args.basalt)
    sys.path.insert(0, basalt)
    from serve.frontend import CALL_START as CST, ChatTemplate, forced_call as FC, openai_to_messages as O2M
    from serve.api.grammar import GPROMPT_KEY as GPK, REQUEST_KEY as GK
    from serve.service import CTX_SLACK as CS, REASONING_CLOSE as RC, REASONING_WRAP_UP as RW
    from serve.service import WRAP_SOFT_MAX as WSM     # test_budget_wrap.py L11 imports it the same way
    from serve.service import QUOTE_CONTINUE_MAX as QCM    # test_marker_in_a_quote.py L16 imports it the same way
    from serve.service import Service as SVC
    from serve.util.text import ByteTokenizer
    CTX_SLACK, REASONING_CLOSE, REASONING_WRAP_UP, WRAP_SOFT_MAX, Service = CS, RC, RW, WSM, SVC
    QUOTE_CONTINUE_MAX = QCM
    CALL_START, forced_call, openai_to_messages = CST, FC, O2M
    GRAMMAR_KEY, GPROMPT_KEY = GK, GPK

    global Soft, Hard, Mock, Replies
    Soft, Hard, Mock, Replies = engine_classes()
    tok = ByteTokenizer()
    ROOT = basalt
    tmpl = ChatTemplate.from_file(os.path.join(ROOT, "serve/chat_template.jinja"))

    ctx = {"tok": tok, "tmpl": tmpl, "Soft": Soft, "Hard": Hard, "Mock": Mock, "Replies": Replies,
           "basalt": basalt}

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

