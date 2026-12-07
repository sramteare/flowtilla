#!/usr/bin/env python3
"""Mutation plants for LA1 run 3 (briefs/la1-r3-done-goldens.md step 4).

Each plant is one exact-string edit to the shipped Rust, chosen so a golden or
hand-built case must notice it.  Per plant: keep the target file's text in
memory, apply the plant, run `tools/check.sh --only test` and capture its exit
code, write the original text back from memory (never from git), and report.

A plant that PASSES (check.sh exits 0) is a hole in the test suite: the script
prints `PASSED (bad)` for it and exits 1.

usage: python3 crates/flowtilla-engine/tests/data/basalt/plants_la1_wire.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
WIRE = ROOT / "crates/flowtilla-engine/src/basalt/wire.rs"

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
