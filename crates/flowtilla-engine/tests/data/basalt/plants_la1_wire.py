#!/usr/bin/env python3
"""Mutation plants for LA1 run 3 (briefs/la1-r3-done-goldens.md step 4).

Each plant is one exact-string edit to the shipped Rust, chosen so a golden or
hand-built case must notice it.  Per plant: keep the target file's text in
memory, apply the plant, run `tools/check.sh --only test` and capture its exit
code, write the original text back from memory (never from git), and report.

A plant counts as caught only when the run FAILED A TEST: logs/check/test.log
carries nextest's `FAIL [` marker and no compile error (`error[E`, `could not
compile`).  A plant that PASSES is a hole in the test suite: the script prints
`PASSED (bad)`.  A plant that does not compile proves nothing about the tests:
the script prints `BROKEN (does not compile)`.  Either way it exits 1.

usage: python3 crates/flowtilla-engine/tests/data/basalt/plants_la1_wire.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
WIRE = ROOT / "crates/flowtilla-engine/src/basalt/wire.rs"
TEST_LOG = ROOT / "logs/check/test.log"

# (name, file, exact text to replace, replacement)
PLANTS = [
    # a. parse_done's `>= 15` gate for prompt_read becomes `>= 16` (process.py:761-762)
    (
        "prompt-read-gate-16",
        WIRE,
        "    if f.len() >= 15 {\n        last.prompt_read = Some(want_int(14)?);",
        "    if f.len() >= 16 {\n        last.prompt_read = Some(want_int(14)?);",
    ),
    # b. bdone_last keeps prior's drafts_accepted instead of dropping it (process.py:1278)
    (
        "bdone-keeps-prior-drafts",
        WIRE,
        "    last.drafts_accepted = None;\n",
        "",
    ),
    # c. note_bdone skips the isdigit check on f[6] (process.py:1269)
    (
        "note-bdone-one-digit",
        WIRE,
        "let known = f.len() >= 7 && digits(f[5]) && digits(f[6]);",
        "let known = f.len() >= 7 && digits(f[5]);",
    ),
    # d. Ids::write joins plain ids with " " instead of "," (process.py:2029)
    (
        "ids-joined-with-space",
        WIRE,
        'Ids::Plain(ids) => ids.iter().map(i64::to_string).collect::<Vec<_>>().join(","),',
        'Ids::Plain(ids) => ids.iter().map(i64::to_string).collect::<Vec<_>>().join(" "),',
    ),
    # e. py_split treats U+001C as non-whitespace (str.isspace counts it)
    (
        "py-splits-not-separators",
        WIRE,
        "c.is_whitespace() || ('\\u{1c}'..='\\u{1f}').contains(&c)",
        "c.is_whitespace()",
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
