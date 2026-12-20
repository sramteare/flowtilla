#!/usr/bin/env python3
"""Mutation plants for crates/flowtilla-families/src/qwen4/encoding.rs (LA5 run 2).

For each plant: read qwen4_encoding.rs and keep it in memory, replace one or
two exact strings (each must occur exactly once), check it still compiles,
run `tools/check.sh --only test` WITHOUT FLOWTILLA_QWEN4_PACK (the corpus
segments/spans test, the py_json_dumps unit tests and the hand-written error
cases need no pack; the ids test prints its skip line), capture the exit
code, write the original back from memory, and print PLANT <name>: FAILED as
expected (a test failed, the plant is caught) or PLANT <name>: PASSED (bad)
(it did not). A plant that fails to compile prints PLANT <name>: BROKEN and
the run exits 1. Exit 1 if any plant passed.

Run from anywhere:
    python3 crates/flowtilla-models/tests/data/qwen4/plants_la5_encoding.py

stdlib only. Never edits anything except qwen4_encoding.rs, and restores it
even on a keyboard interrupt.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
TARGET = REPO / "crates" / "flowtilla-families" / "src" / "qwen4" / "encoding.rs"

# name, list of (old bytes, new bytes). Each old string must occur exactly
# once in the pristine file.
PLANTS = [
    # (a) the generation prompt removes the pre-opened  (THINK_O).
    (
        "gen_prompt_omits_think_open",
        [(b'            sp(&mut segs, THINK_O.to_string(), "gen", false);\n',
          b"")],
    ),
    # (b) py_json_dumps uses the compact "," and ":" separators.
    (
        "json_dumps_compact_separators",
        [(b'                    out.push_str(", ");\n'
          b"                }\n"
          b"                write_json_dumps(item, out);",
          b'                    out.push_str(",");\n'
          b"                }\n"
          b"                write_json_dumps(item, out);"),
         (b'                    out.push_str(", ");\n'
          b"                }\n"
          b"                out.push_str(&py_json_escaped(k));\n"
          b'                out.push_str(": ");',
          b'                    out.push_str(",");\n'
          b"                }\n"
          b"                out.push_str(&py_json_escaped(k));\n"
          b'                out.push_str(":");')],
    ),
    # (c) tool results are not reordered.
    (
        "tool_results_not_reordered",
        [(b"if self.reorder_tool_results {", b"if false {")],
    ),
    # (d) thinking controls: (enable_thinking=False, effort=None) maps to
    # "high" instead of "off".
    (
        "false_none_maps_to_high",
        [(b'(Some(false), None | Some("off")) => Some("off"),',
          b'(Some(false), None | Some("off")) => Some("high"),')],
    ),
    # (e) the plain spans include allow_special segments.
    (
        "plain_spans_include_special",
        [(b"if !seg.allow_special {", b"if true {")],
    ),
    # (f) py_strip keeps Rust's whitespace set: the Python's extra
    # U+001C-U+001F are not whitespace for it.
    (
        "py_strip_rust_whitespace_set",
        [(b"c.is_whitespace() || ('\\u{1c}'..='\\u{1f}').contains(&c)",
          b"c.is_whitespace()")],
    ),
]


def compile_ok() -> bool:
    proc = subprocess.run(
        ["cargo", "check", "-p", "flowtilla-families", "--all-targets", "--quiet"],
        cwd=REPO,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode == 0


def run_tests() -> int:
    """The brief's tests, from the repo root, with no pack in the env."""
    env = {k: v for k, v in os.environ.items() if k != "FLOWTILLA_QWEN4_PACK"}
    proc = subprocess.run(
        ["tools/check.sh", "--only", "test"],
        cwd=REPO,
        check=False,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode



def main() -> int:
    original = TARGET.read_bytes()
    for name, pairs in PLANTS:
        for old, _new in pairs:
            count = original.count(old)
            if count != 1:
                print(f"PLANT {name}: NOT PLANTED (pattern occurs {count} times)",
                      file=sys.stderr)
                return 2
    bad = 0
    for name, pairs in PLANTS:
        mutated = original
        for old, new in pairs:
            mutated = mutated.replace(old, new, 1)
        try:
            TARGET.write_bytes(mutated)
            if not compile_ok():
                print(f"PLANT {name}: BROKEN")
                return 1
            rc = run_tests()
        finally:
            TARGET.write_bytes(original)
        if rc != 0:
            print(f"PLANT {name}: FAILED as expected")
        else:
            print(f"PLANT {name}: PASSED (bad)")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
