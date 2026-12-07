#!/usr/bin/env python3
"""Mutation plants for LA1 run 1 (briefs/la1-r1-sampling.md step 5).

Each plant is one exact-string edit to the shipped Rust, chosen so a golden or
hand-built case must notice it.  Per plant: keep the target file's text in
memory, apply the plant, run `tools/check.sh --only test` and capture its exit
code, write the original text back from memory (never from git), and report.

A plant counts as caught only when the run FAILED A TEST: logs/check/test.log
carries nextest's `FAIL [` marker and no compile error (`error[E`, `could not
compile`).  A plant that PASSES is a hole in the test suite: the script prints
`PASSED (bad)`.  A plant that does not compile proves nothing about the tests:
the script prints `BROKEN (does not compile)`.  Either way it exits 1.

usage: python3 crates/flowtilla-engine/tests/data/basalt/plants_la1_sampling.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
SAMPLING = ROOT / "crates/flowtilla-engine/src/basalt/sampling.rs"
PYFMT = ROOT / "crates/flowtilla-models/src/pyfmt.rs"
TEST_LOG = ROOT / "logs/check/test.log"

# (name, file, exact text to replace, replacement)
PLANTS = [
    # a. a temperature of 0 is greedy, as an absent one (process.py:974)
    (
        "temperature-0-sent",
        SAMPLING,
        "if let Some(t) = number(s.temperature).filter(|t| t.float() > 0.0) {",
        "if let Some(t) = number(s.temperature).filter(|t| t.float() >= 0.0) {",
    ),
    # b. ensure_ascii still escapes everything above `~` (grammar.py:70)
    ("grammar-raw-non-ascii", SAMPLING, "(c as u32) > 0x7e", "(c as u32) > 0x110000"),
    # c. engine_key sorts the bias map by id (logit_bias.py:41)
    (
        "bias-unsorted",
        SAMPLING,
        "sorted.sort_by_key(|(id, _)| *id);",
        "",
    ),
    # d. repr switches to exponent form from 10^16 (pyfmt: repr's layout rule)
    ("repr-switches-at-1e17", PYFMT, "-4..16", "-4..17"),
    # e. Num::Int seeds stay exact, they do not round-trip an f64
    (
        "seed-through-f64",
        SAMPLING,
        "if let Some(n) = seed.int() {",
        "if let Some(n) = Num::Float(seed.float()).int() {",
    ),
    # f. from_gen maps repeat_penalty to frequency_penalty (briefs/la1-r4-from-gen.md);
    # the mapping is swapped both ways so the plant still compiles, and the full
    # request test sees penalty_repeat=0.2 and penalty_freq=1.1.  (R6 moved the
    # mapping from a struct literal into set_key's match arms.)
    (
        "from-gen-repeat-to-freq",
        SAMPLING,
        '        "repetition_penalty" => wire.repetition_penalty = Some(num),\n'
        '        "frequency_penalty" => wire.frequency_penalty = Some(num),',
        '        "repetition_penalty" => wire.frequency_penalty = Some(num),\n'
        '        "frequency_penalty" => wire.repetition_penalty = Some(num),',
    ),
    # g. from_gen drops logprobs.  (The obvious plant — an empty logit_bias turned
    # into Some(vec![]) — must not fail and does not: Python's bias_key sends
    # nothing for an empty map either, so the words are unchanged.)
    (
        "from-gen-logprobs-dropped",
        SAMPLING,
        "logprobs: req.logprobs.map(|n| Num::Int(i128::from(n))),",
        "logprobs: None,",
    ),
    # h. the greedy drop is skipped: a temperature-0 request would take a
    # preset's penalties after all (service.py:375-377,
    # briefs/la1-r6-from-gen-defaults.md); the greedy tests see the dropped
    # penalty_repeat=1.1 penalty_last_n=128 back on the line.
    (
        "greedy-drop-skipped",
        SAMPLING,
        ".filter(|(key, _)| !(greedy && GREEDY_DROPS.contains(&key.as_str())))",
        ".filter(|(key, _)| !(false && GREEDY_DROPS.contains(&key.as_str())))",
    ),
    # i. the merge order is swapped: the defaults win over the request
    # (service.py:378 has `{**defaults, **req_values}`); the request-wins test
    # gets the default temperature 0.6 over its own 0.8.
    (
        "defaults-win-over-request",
        SAMPLING,
        "    merged.extend(request);",
        "    for (key, value) in merged {\n        request.insert(key, value);\n    }\n    let merged = request;",
    ),
    # j. `extra` is ignored: the request's unnamed sampling keys never reach
    # the wire; the extra-keys test loses tfs and the xtc_* pair.
    (
        "extra-ignored",
        SAMPLING,
        "    for (key, value) in &s.extra {\n        request.insert(key.as_str(), ModelDefault::Sampled(*value));\n    }\n",
        "",
    ),
    # k. a `relaxed_drafting` Flag(false) maps to Relaxed::True (briefs/
    # la1-r7-flag.md): Python's `rd is False` word `relax=0` is never sent,
    # and the relaxed-drafting flags test loses ` relax=0` and gets
    # ` relax=1.0` where Flag(true) must send nothing.
    (
        "relaxed-flag-false-reads-true",
        SAMPLING,
        "Some(if on { Relaxed::True } else { Relaxed::False })",
        "Some(if on { Relaxed::True } else { Relaxed::True })",
    ),
    # l. a Flag in a numeric key is sent as 1/0 (briefs/la1-r7-flag.md): the
    # early return that carries `_number`'s bool refusal (process.py:192-195)
    # is dropped, so the Flag converts to a float and reaches the key match;
    # the relaxed-drafting flags test sees ` relax=0.0` and ` relax=1.0` for
    # the two bools.
    (
        "flag-as-number-in-numeric-key",
        SAMPLING,
        "            }\n            return;\n        }\n"
        "        ModelDefault::Sampled(SamplingValue::Whole(i)) => Num::Int(i),",
        "            }\n            Num::Float(if on { 1.0 } else { 0.0 })\n        }\n"
        "        ModelDefault::Sampled(SamplingValue::Whole(i)) => Num::Int(i),",
    ),
]


def run_plant(name: str, path: Path, old: str, new: str) -> str:
    """Plant, run the tests, restore; "caught", "passed" or "broken" comes back.

    Caught means the run failed a TEST, not merely exited non-zero: a plant that
    does not compile would fail the run too while proving nothing.
    """
    text = path.read_text()
    count = text.count(old)
    if count != 1:
        sys.exit(f"plant {name}: pattern occurs {count} times in {path.name}, must be 1")
    path.write_text(text.replace(old, new))
    try:
        subprocess.run(
            [str(ROOT / "tools/check.sh"), "--only", "test"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        log = TEST_LOG.read_text()
    finally:
        path.write_text(text)
    if "error[E" in log or "could not compile" in log:
        return "broken"
    return "caught" if "FAIL [" in log else "passed"


def main() -> int:
    bad = 0
    for name, path, old, new in PLANTS:
        verdict = run_plant(name, path, old, new)
        if verdict == "broken":
            print(f"PLANT {name}: BROKEN (does not compile)")
            bad += 1
        elif verdict == "passed":
            print(f"PLANT {name}: PASSED (bad)")
            bad += 1
        else:
            print(f"PLANT {name}: FAILED as expected")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
