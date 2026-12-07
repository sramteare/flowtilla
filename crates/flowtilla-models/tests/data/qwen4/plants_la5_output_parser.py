#!/usr/bin/env python3
"""Mutation plants for crates/flowtilla-models/src/parse.rs (LA5 run 6).

For each plant: read parse.rs and keep it in memory, replace one exact
string (it must occur exactly once), check it still compiles, run
`tools/check.sh --only test`, capture the exit code, write the original
back from memory, and print PLANT <name>: FAILED as expected (a test
failed, the plant is caught) or PLANT <name>: PASSED (bad) (it did not).
A plant that fails to compile prints PLANT <name>: BROKEN and the run
exits 1. Exit 1 if any plant passed.

Plants (from the run brief):
  (a) trim_newlines ignored,
  (b) a call inside the thinking is not split out,
  (c) stream_tools never emits tool_args,
  (d) finish drops held-back text,
  (e) the JsonPrefix safe offset is ignored, so all args are streamed at once,
  (f) set_buf keeps the byte sp unmapped instead of mapping it through the
      character count,
  (g) py_is_space drops the U+001C-U+001F range Python's strips also take.

Run from anywhere:
    python3 crates/flowtilla-models/tests/data/qwen4/plants_la5_output_parser.py

stdlib only. Never edits anything except parse.rs, and restores it even on
a keyboard interrupt.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
TARGET = REPO / "crates" / "flowtilla-models" / "src" / "parse.rs"

# name, list of (old bytes, new bytes). Each old string must occur exactly
# once in the pristine file.
PLANTS = [
    # (a) trim_newlines ignored: the newlines after </think> (or a call) are
    # never skipped, so every session that ends its thinking streams them.
    (
        "trim_newlines_ignored",
        [(b"self.lead = self.config.trim_newlines;", b"self.lead = false;")],
    ),
    # (b) a call inside the thinking is not split out: the reasoning branch
    # announces the end of the thinking but never opens the call, so the
    # call's text falls through as answer text.
    (
        "call_in_thinking_not_split",
        [(b"self.open_call(c);", b"let _ = c;")],
    ),
    # (c) stream_tools never emits tool_args: the args() closure drops every
    # piece it is handed.
    (
        "stream_tools_silent",
        [(b"text: String) {\n        if !text.is_empty() {",
          b"text: String) {\n        if false && !text.is_empty() {")],
    ),
    # (d) finish drops held-back text: the flush of what the parser held at
    # the end of the generation never happens.
    (
        "finish_drops_held_text",
        [(b"} else if !held.is_empty() {", b"} else if false {")],
    ),
    # (e) the JsonPrefix safe offset is ignored: the string parameter's fast
    # path streams every byte held for a partial </parameter tag, so the cut
    # patterns that split the tag leak fragments into the arguments.
    (
        "safe_offset_ignored",
        [(b"let mut safe = rest.len() - hold_back(rest, &[PARAM_END]);",
          b"let mut safe = rest.len();")],
    ),
    # (f) set_buf keeps the byte sp unmapped: it clamps the offset into the
    # new buffer instead of mapping it through the character count, so a
    # shorter or multi-byte buffer leaves the scan at the wrong (or a
    # mid-character) offset.
    (
        "set_buf_keeps_byte_sp_unmapped",
        [(b"        self.scan.sp = match self.buf.char_indices().nth(char_index) {\n"
          b"            Some((k, _)) => k,\n"
          b"            None => self.buf.len() + (char_index - new_char_count),\n"
          b"        };",
          b"        self.scan.sp = self.scan.sp.min(self.buf.len());\n"
          b"        let _ = (char_index, new_char_count);")],
    ),
    # (g) py_is_space drops the U+001C-U+001F range: Rust's bare whitespace
    # set again, so every strip differs from Python's on those characters.
    (
        "py_is_space_without_the_control_range",
        [(b"c.is_whitespace() || ('\\u{1c}'..='\\u{1f}').contains(&c)",
          b"c.is_whitespace()")],
    ),
]


def compile_ok() -> bool:
    proc = subprocess.run(
        ["cargo", "check", "-p", "flowtilla-models", "--all-targets", "--quiet"],
        cwd=REPO,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode == 0


def run_tests() -> int:
    """The workspace tests through the repo gate, from the repo root."""
    proc = subprocess.run(
        ["tools/check.sh", "--only", "test"],
        cwd=REPO,
        check=False,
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
