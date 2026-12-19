#!/usr/bin/env python3
"""TM9's goldens: the INFO-word update order of serve/engine/process.py, run through
the reference's real `info_facts`.

Run with the reference tree named by BASALT_REF (no default path, no home fallback):

    BASALT_REF=<the basalt tree at 0db0a4faa> python3 -I <this script>

It writes `goldens/` beside this script: one file per case - the exact `json.dumps(info)`
text of the case's `ProcessEngine.info` dict - or, where the reference's rule RAISES, a
`<case>.raises` file holding the exception's type name and nothing else. `manifest.json`
names every case with its input lines and its golden file (paths relative to `goldens/`).
Nothing in `goldens/` is edited by hand: change a case here and rerun the generator.

The update order is the reference's own statements (basalt @ 0db0a4faa
serve/engine/process.py): `self.info = {}` (P322), the BUILD.json version before any
INFO (P331-333 - no BUILD.json beside a test's engine, so `None`, P333),
`self.info.update(info_facts(line))` per line (P394 before READY, P526 after), and the
`engine=` overwrite at READY (P438-439). Only the reference's public `info_facts` is
called; the dict operations around it are the statements the reference runs, in the
order a real start runs them.

Beside those, three derived files, each driven by the reference's own functions where
one exists: `endings.json` (the scripted endings' `finally` figures, through the
reference's `_parse_done` P750-767 and its public `prompt_tokens_seen` S2650-2655),
`vram.json` (through the reference's own `_vram_command` P833-860) and `restart.json`
(the merge over two starts). Three figures have NO entry point to drive; there the
reference's own statements run inline, in their own order (basalt @ 0db0a4faa): the
reused0 booking and replacement and the totals loop live inside
`Service.generate` (S2138-2140, S2291-2292, S2304-2309 - driving `generate` needs a
live engine and a request stream), the restart merge is inside
`ProcessEngine.restart` (P748 - `restart` spawns the new engine), and `written` is
S2306's run-time count `n`, which no DONE line carries.
"""

import json
import os
import queue
import sys
from pathlib import Path

ref = os.environ.get("BASALT_REF")
if not ref:
    sys.exit("BASALT_REF is not set: name the basalt reference tree (serve/ at 0db0a4faa)")
sys.path.insert(0, ref)

from serve.engine.process import ProcessEngine, info_facts  # the reference's engine (P298) + public reader (P109-115)
from serve.service import prompt_tokens_seen  # the reference's public figures reader (S2650-2655)

HERE = Path(__file__).resolve().parent
OUT = HERE / "goldens"

FIXTURE = "startup_info.txt"


def _lazy_engine():
    """A `ProcessEngine` that spawns nothing: `__init__(lazy=True)` returns before the
    spawn (P327-328), so the reference's own methods run on it unchanged. The engine's
    liveness, its `_send` and its line queue are faked (the generator has no engine);
    `_vram_command`'s caller puts the answer line on the queue."""
    eng = ProcessEngine("gen-fake", [], lazy=True)
    eng.lines = queue.Queue()
    eng.alive = lambda: True
    eng._send = lambda command: None
    return eng


def run_case(lines):
    """The reference's update order over `lines`.

    Returns `(json.dumps(info), None)` when the order runs to the end, or
    `(None, exception type name)` where the reference's rule raises: `info_facts`
    decides `int(v) if v.lstrip("-").isdigit() else v`, and `int()` then raises on a
    word the `isdigit` test let through (`--5`: every leading dash is stripped, and
    `int()` takes one sign; `²`: `isdigit` is Unicode-aware, `int()` reads only
    decimal digits). The raise is recorded as produced - the type name, nothing else.
    """
    info = {}
    info["version"] = None  # P331-333: BUILD.json absent -> None (P333)
    try:
        for line in lines:
            info.update(info_facts(line))  # P394 / P526
        if info.get("engine"):  # P438-439
            info["version"] = str(info["engine"])
    except Exception as exc:
        return None, type(exc).__name__
    # Compact separators and raw non-ASCII (`ensure_ascii=False`): the two formatting
    # choices `serde_json::to_string` fixes - the goldens are compared byte-for-byte
    # against it (fields, order and values are the dict's own, exactly as `json.dumps`
    # records them).
    return json.dumps(info, separators=(",", ":"), ensure_ascii=False), None


def cases():
    """Every case: (name, the INFO lines as an engine sends them)."""
    fixture = (HERE / FIXTURE).read_text(encoding="utf-8").splitlines()
    if not fixture or not all(line.startswith("INFO ") for line in fixture):
        sys.exit(f"{FIXTURE} must hold the recorded INFO lines, verbatim")
    return [
        # The rule's arms: integers as ints, everything else as the engine sent it.
        ("ints", ["INFO a=1 b=2"]),
        ("negative", ["INFO x=-5"]),
        ("hex", ["INFO x=0x10"]),
        ("float", ["INFO x=1.5"]),
        # `partition("=")` splits at the FIRST `=`: the rest of the word is the value.
        ("eq_in_value", ["INFO spec=--cfg=a=b"]),
        # A repeated key keeps its first place and takes the last value, as a dict does.
        ("repeated", ["INFO a=1 b=2 a=3"]),
        # The words llm-stats reads from the engine block, in the engine's own forms.
        ("spill_total", ["INFO spill_total=24576"]),
        ("slot_cards", ["INFO slot_cards=0,0,1,1"]),
        # `engine=` overwrites `version` with its string form - the string it arrived as,
        # and the decimal text of an integer it arrived as.
        ("engine_word", ["INFO engine=0.5.7"]),
        ("engine_int", ["INFO engine=123"]),
        # `int("007")` is 7: leading zeros are still an integer.
        ("leading_zeros", ["INFO x=007"]),
        # Unicode decimal digits are digits to `int()`, mixed scripts included:
        # `int("１２") == 12`, `int("１２3") == 123` (the `pydigits` golden).
        ("unicode_digits", ["INFO generated=１２ mixed=１２3"]),
        # A word with no `=` is a key with an empty value (`partition` gives `""`).
        ("no_equals", ["INFO plain b=1"]),
        # An `INFO` line with no word merges nothing.
        ("empty_info", ["INFO"]),
        # The two words on which the reference's rule RAISES: recorded as the raise.
        ("double_dash", ["INFO x=--5"]),
        ("superscript", ["INFO x=²"]),
        # The recorded start-up: every INFO line of one real Basalt start, verbatim.
        ("startup_fixture", fixture),
    ]


def ending_case(name, prompt_len, done_line, written):
    """Python's `finally` figures for ONE scripted ending (service.py 2282-2309).

    `done_line` is the DONE line the stub sends, or `None` when no DONE arrived - the
    reference then settles with `last = {}` (S2286-2288). The request's last DONE is the
    reference's OWN `_parse_done` (P750-767) over that line, run on a lazy `ProcessEngine`
    that spawns nothing. The figures: `prompt += prompt_tokens_seen(len(ids), last)`,
    `reused += last.reused or 0`, `written += n` (S2304-2309). `prompt_read` is the
    Rust-side quantity: the server's own `read = prompt - reused` (S1280). `written` is the
    tokens the loop wrote - the tokens the scripted stub delivered before the ending (the
    `n` of S2306, a run-time count no DONE line carries, so the case scripts it).
    """
    if done_line is None:
        last = {}  # no DONE arrived: the reference settles with an empty last (S2286-2288)
    else:
        eng = _lazy_engine()
        eng._parse_done(done_line)
        last = dict(eng.last)
    seen = prompt_tokens_seen(prompt_len, last)
    reused = last.get("reused") or 0
    return {
        "name": name,
        "prompt_len": prompt_len,
        "done": done_line,
        "written": written,
        "prompt": seen,
        "reused": reused,
        "prompt_read": seen - reused,
    }


def multi_pass_case(name, prompt_len, first_reused, done_line, written):
    """Python's `finally` figures for ONE scripted MULTI-PASS ending.

    `done_line` is the LAST pass's DONE line; the reference's own `_parse_done`
    (P750-767) over it is the request's last DONE. The first pass's DONE reported
    `first_reused`: the reference books it as `reused0 = min(int(run_last["reused"]),
    len(ids))` (S2138-2140 - a later pass extends this reply, and the prompt is read in
    that first run only), and the `finally` REPLACES the last DONE's `reused` with
    `reused0` when the replacement holds (`if reused0 is not None and last.get("reused")
    is not None`, S2291-2292). Both of those statements live inside `Service.generate`'s
    `finally` - there is no entry point for gen.py to drive them (the module header says
    why) - so the replacement is scripted here, and `seen = prompt_tokens_seen(len(ids),
    last)` over the REPLACED last is the same public reader the single-pass cases call.
    `prompt_read` is the Rust-side quantity over the replaced figures (`read = prompt -
    reused`, S1280); `written` is the tokens the scripted stub delivered before the
    ending (S2306's `n`)."""
    eng = _lazy_engine()
    eng._parse_done(done_line)
    last = dict(eng.last)
    reused0 = min(int(first_reused), prompt_len)
    if last.get("reused") is not None:
        last["reused"] = reused0
    seen = prompt_tokens_seen(prompt_len, last)
    reused = last.get("reused") or 0
    return {
        "name": name,
        "prompt_len": prompt_len,
        "first_reused": first_reused,
        "done": done_line,
        "written": written,
        "prompt": seen,
        "reused": reused,
        "prompt_read": seen - reused,
    }


# One case per ending kind, each the script its stub engine plays (the tests in
# tests/basalt_tm9.rs drive them): cancel and disconnect mid-decode (no DONE yet, one
# token delivered), an engine error (no DONE, nothing delivered), the engine's death
# (no DONE, one token delivered), the DONE that says a cancel mid-read (the clamp),
# and the two-pass request whose last DONE's `reused` the first pass's replaces.
# The two DONE lines are the stubs' own, verbatim (clamp_engine.sh, and
# twopass_reused_engine.sh's second pass): the engine's pump hands them to
# `_parse_done` whole, `DONE` included (P1143-1144), and `first_reused` is the
# first pass's DONE's `reused` field (twopass's first pass carries `reused=2`).


def over_reuse_case(name, prompt_len, done_line, written):
    """Python's `finally` figures for ONE scripted ending whose DONE reports a `reused`
    ABOVE the prompt the request offered (the hits cap, TM9 round 6 L9).

    One pass, so this run's own DONE is also the first one reporting `reused`: the
    reference books `reused0 = min(int(run_last["reused"]), len(ids))` (S2138-2140) and
    the `finally` REPLACES the last DONE's `reused` with it (`if reused0 is not None and
    last.get("reused") is not None`, S2291-2292) - both inside `Service.generate`,
    scripted here as the module header says. The clamp is the REQUEST's prompt count
    `len(ids)` (`prompt, thought = ids, 0`, S1895 - a later pass extends `prompt`, never
    `ids`), so an engine that claims more `reused` than the prompt is booked AT the prompt:
    on this side `reused <= seen` always, and the totals the `finally` adds
    (S2304-2305, `("prompt", seen)` and `("reused", last.get("reused") or 0)`) carry that.
    `raw_reused` and `done_prompt_tokens` are the DONE line's own fields: the figure an
    UNcapped hits counter would report, and the count the DONE claims it read - the two
    numbers `tests/basalt_tm9.rs` names when it pins the Rust cap.
    """
    eng = _lazy_engine()
    eng._parse_done(done_line)
    last = dict(eng.last)
    raw_reused = int(last["reused"])
    reused0 = min(raw_reused, prompt_len)
    if last.get("reused") is not None:
        last["reused"] = reused0
    seen = prompt_tokens_seen(prompt_len, last)
    reused = last.get("reused") or 0
    return {
        "name": name,
        "prompt_len": prompt_len,
        "raw_reused": raw_reused,
        "done_prompt_tokens": int(last["prompt_tokens"]),
        "done": done_line,
        "written": written,
        "prompt": seen,
        "reused": reused,
        "prompt_read": seen - reused,
    }


ENDING_CASES = [
    ending_case("ending_cancel", 3, None, 1),
    ending_case("ending_disconnect", 3, None, 1),
    ending_case("ending_error", 3, None, 0),
    ending_case("ending_death", 3, None, 1),
    ending_case(
        "ending_done_clamp",
        10,
        "DONE 0 10 5.0 0.0 cancel 0 0 2 0 0 0 0 0 4",
        0,
    ),
    multi_pass_case(
        "ending_multipass_reused0",
        10,
        2,
        "DONE 1 10 5.0 20.0 cancel 0 0 7 0 0 0 0 0 4",
        1,
    ),
    # TM9 round 6 (L9): the engine over-reports its cache hits - `reused=50` on a
    # 3-token prompt - over `over_reuse_engine.sh`, whose DONE line is verbatim.
    over_reuse_case(
        "ending_over_reuse_capped",
        3,
        "DONE 1 60 5.0 20.0 stop 0 0 50 0 0 0 0 0 0",
        1,
    ),
]


def vram_case(name, line):
    """Python's `_vram_command` merge of ONE VRAM/SLEEP/WAKE answer (P855-861).

    The answer line is fed to the reference's OWN `_vram_command` (P833-860) on a lazy
    `ProcessEngine` that spawns nothing, its liveness, `_send` and line queue faked (the
    generator has no engine). `_vram_command` parses the line with the same rule as
    `info_facts` (`int(v) if v.lstrip("-").isdigit() else v`, P856-857 = P114) and runs
    the merge (P858-859, the reference's own two statements): `expert_slots`/`vram_free_mib`
    into info and the WHOLE answer under `vram`. The engine starts from an EMPTY info map -
    the empty map `InfoWords` starts from - so `merged` is exactly what the answer GAINS
    and `out` is the whole answer.
    """
    eng = _lazy_engine()
    eng.info = {}  # the golden records what the answer GAINS; InfoWords starts empty too
    eng.lines.put(line)
    out = eng._vram_command(line, 1.0)
    return {"name": name, "line": line, "out": out, "merged": dict(eng.info)}


# The VRAM/SLEEP/WAKE answers the backend folds into the INFO map (process.py 855-861):
# the plain reserve answer, one carrying a word the merge does NOT lift to the top (it
# stays inside `vram`), and one whose value is not a digit (the int rule keeps it a
# string). The engine-level test in tests/basalt_tm9.rs drives `vram_basic` through a
# real `VRAM` command; the rest are driven through `InfoWords::note_vram`.
VRAM_CASES = [
    vram_case("vram_basic", "VRAM expert_slots=2 vram_free_mib=50"),
    vram_case("vram_extra", "VRAM expert_slots=4 vram_free_mib=900 expert_count=8"),
    vram_case("vram_string", "VRAM expert_slots=2 vram_free_mib=abc"),
]


def start_map(version, lines):
    """One process's map by the reference's own start statements: `self.info = {}`
    (P322), the BUILD.json version before any INFO (P331-333 - `None` with no
    BUILD.json beside a test engine, P333), `self.info.update(info_facts(line))`
    per line (P394 before READY, P526 after), and the `engine=` overwrite at READY
    (P438-439), which reads THIS process's map."""
    info = {"version": version}
    for line in lines:
        info.update(info_facts(line))
    if info.get("engine"):
        info["version"] = str(info["engine"])
    return info


def restart_case(name, old_version, old_lines, new_version, new_lines):
    """The reference's restart merge over one old start and one new (P719, P748).

    `restart` saves the old map (`info = dict(self.info)`, P719), the new
    `__init__` rebuilds a fresh one (the overwrite above ran on THAT map, before
    the merge - a surviving `engine` word from the old process never overwrites
    the new version), and P748 merges: `self.info = {**info, **self.info}` -
    shared keys take the new value at the old key's place, old-only keys keep
    their order, new keys append. `merged` is that dict, exactly as `json.dumps`
    records it, key order included."""
    old = start_map(old_version, old_lines)
    new = start_map(new_version, new_lines)
    return {"name": name, "old_version": old_version, "old_lines": old_lines,
            "new_version": new_version, "new_lines": new_lines,
            "merged": {**old, **new}}


# The restart-merge goldens (P719 + P748): the old process's `engine=` word
# survives the merge but the NEW process's version stands (the overwrite ran on
# the new map, before the merge); the new process's own `engine=` overwrites;
# and the plain merge keeps the old order with shared values taking the new.
RESTART_CASES = [
    restart_case("restart_engine_survives", None, ["INFO engine=old alpha=1 beta=2"],
                 None, ["INFO alpha=9 gamma=3"]),
    restart_case("restart_engine_new", None, ["INFO engine=old alpha=1"],
                 None, ["INFO engine=new2 delta=4"]),
    restart_case("restart_plain", None, ["INFO alpha=1"],
                 None, ["INFO beta=2 alpha=3"]),
]


def main():
    OUT.mkdir(exist_ok=True)
    manifest = []
    for name, lines in cases():
        text, raised = run_case(lines)
        if raised is not None:
            golden = f"{name}.raises"
            (OUT / golden).write_text(raised, encoding="utf-8")
        else:
            golden = f"{name}.json"
            assert text is not None  # the order ran to the end: the golden is its text
            (OUT / golden).write_text(text, encoding="utf-8")
        manifest.append({"name": name, "lines": lines, "golden": golden})
        print(f"{name}: {golden}")
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(manifest)} cases -> {OUT.relative_to(HERE)}")
    (OUT / "endings.json").write_text(
        json.dumps(ENDING_CASES, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(ENDING_CASES)} ending cases -> {OUT.relative_to(HERE)}/endings.json")
    (OUT / "vram.json").write_text(
        json.dumps(VRAM_CASES, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(VRAM_CASES)} vram cases -> {OUT.relative_to(HERE)}/vram.json")
    (OUT / "restart.json").write_text(
        json.dumps(RESTART_CASES, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(RESTART_CASES)} restart cases -> {OUT.relative_to(HERE)}/restart.json")


if __name__ == "__main__":
    main()