#!/usr/bin/env python3
"""Mutation plants for crates/flowtilla-models/src/parse.rs (LA5 run 4).

For each plant: read parse.rs and keep it in memory, replace one exact
string (it must occur exactly once), check it still compiles, run
`tools/check.sh --only test`, capture the exit code, write the original
back from memory, and print PLANT <name>: FAILED as expected (a test
failed, the plant is caught) or PLANT <name>: PASSED (bad) (it did not).
A plant that fails to compile prints PLANT <name>: BROKEN and the run
exits 1. Exit 1 if any plant passed.

Plants (from the run brief):
  (a) call_end ignores final, (b) parse_tool_call decodes every parameter
as a string, (c) hold_back holds nothing, (d) tool_choice_of maps
"required" to "auto".

Run from anywhere:
    python3 crates/flowtilla-models/tests/data/qwen4/plants_la5_parse_helpers.py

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
    # (a) call_end ignores final: the parameter close is always searched
    # with final=False, so a body that could only close at end of output
    # never does.
    (
        "call_end_ignores_final",
        [(b"let end = param_end(slice_from(text, gt + 1), final_, Some(pname));",
          b"let end = param_end(slice_from(text, gt + 1), false, Some(pname));")],
    ),
    # (b) parse_tool_call decodes every parameter as a string: the schema's
    # declared non-string types (int, number, bool, object, no-schema JSON)
    # are no longer decoded.
    (
        "parse_tool_call_decodes_everything_as_string",
        [(b"args.insert(pname.to_string(), decode_param(value, prop.unwrap_or(&Value::Null)));",
          b"args.insert(pname.to_string(), Value::String(value.to_string()));")],
    ),
    # (c) hold_back holds nothing: the longest tag-prefix suffix is kept in
    # the stream instead of held back.
    (
        "hold_back_holds_nothing",
        [(b"    if text.is_empty() || tags.is_empty() {\n        return 0;\n    }",
          b"    if true {\n        return 0;\n    }")],
    ),
    # (d) tool_choice_of maps the string "required" to "auto": a forced
    # choice silently becomes the model's choice.
    (
        "tool_choice_of_required_becomes_auto",
        [(b'            "required" => return Ok(ToolChoice::Required),',
          b'            "required" => return Ok(ToolChoice::Auto),')],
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
