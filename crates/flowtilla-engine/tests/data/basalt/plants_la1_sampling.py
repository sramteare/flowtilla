#!/usr/bin/env python3
"""Mutation plants for LA1 run 1 (briefs/la1-r1-sampling.md step 5).

Each plant is one exact-string edit to the shipped Rust, chosen so a golden or
hand-built case must notice it.  Per plant: keep the target file's text in
memory, apply the plant, run `tools/check.sh --only test` and capture its exit
code, write the original text back from memory (never from git), and report.

A plant that PASSES (check.sh exits 0) is a hole in the test suite: the script
prints `PASSED (bad)` for it and exits 1.

usage: python3 crates/flowtilla-engine/tests/data/basalt/plants_la1_sampling.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
SAMPLING = ROOT / "crates/flowtilla-engine/src/basalt/sampling.rs"
PYFMT = ROOT / "crates/flowtilla-models/src/pyfmt.rs"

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
    # request test sees penalty_repeat=0.2 and penalty_freq=1.1.
    (
        "from-gen-repeat-to-freq",
        SAMPLING,
        "        repetition_penalty: s.repeat_penalty.map(Num::Float),\n"
        "        frequency_penalty: s.frequency_penalty.map(Num::Float),",
        "        frequency_penalty: s.repeat_penalty.map(Num::Float),\n"
        "        repetition_penalty: s.frequency_penalty.map(Num::Float),",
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
]


def run_plant(name: str, path: Path, old: str, new: str) -> int:
    """Plant, run the tests, restore; the tests' exit code comes back."""
    text = path.read_text()
    count = text.count(old)
    if count != 1:
        sys.exit(f"plant {name}: pattern occurs {count} times in {path.name}, must be 1")
    path.write_text(text.replace(old, new))
    try:
        proc = subprocess.run(
            [str(ROOT / "tools/check.sh"), "--only", "test"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode
    finally:
        path.write_text(text)


def main() -> int:
    passed = 0
    for name, path, old, new in PLANTS:
        rc = run_plant(name, path, old, new)
        if rc == 0:
            print(f"PLANT {name}: PASSED (bad)")
            passed += 1
        else:
            print(f"PLANT {name}: FAILED as expected")
    return 1 if passed else 0


if __name__ == "__main__":
    sys.exit(main())
