#!/usr/bin/env python3
"""Mutation plants for LA2 run 2 (briefs/la2-r2-argv.md step 5).

Each plant is one exact-string edit to the shipped Rust of `basalt/argv.rs`,
chosen so a hand-built case in `tests/basalt_argv.rs` must notice it.  Per
plant: keep argv.rs's text in memory, apply the plant, run
`tools/check.sh --only test` and capture its exit code and log, write the
original text back from memory (never from git), and report.

A plant is caught only when the test log names a failing `basalt_argv` test:
`machete_ignores` fails on this branch (run 1's pending Cargo.toml hook), so
every check.sh run exits non-zero whatever the plant does and the exit code
never decides anything.  A plant no `basalt_argv` test noticed is a hole in the
suite: the script prints `PASSED (bad)` for it and exits 1.

A plant that does not COMPILE is not caught by anything: the script prints
`BROKEN` with the compiler's own lines and exits 1, and never counts it as a
catch.

usage: python3 crates/flowtilla-engine/tests/data/basalt_la2/plants_la2_argv.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
ARGV = ROOT / "crates/flowtilla-engine/src/basalt/argv.rs"
TEST_LOG = ROOT / "logs/check/test.log"

# What only a compile failure prints; a failing assertion prints neither.
BROKEN_MARKERS = ("error[E", "could not compile", "syntax error")

# (name, file, exact text to replace, replacement)
PLANTS = [
    # a. flag_value takes the FIRST match instead of the last (flags.py:6).
    (
        "flag-value-first-match",
        "words.iter().rposition(|word| word == flag)",
        "words.iter().position(|word| word == flag)",
    ),
    # b. plan_args numbers the cards from 1 (server.py:301).
    (
        "plan-args-numbers-cards-from-one",
        "(0..n_cards)",
        "(1..=n_cards)",
    ),
    # c. debug_gap_words ignores a `--gap-warnings=` already present
    # (server.py:407).
    (
        "debug-words-miss-the-equals-form",
        "if margs.iter().any(|word| word == flag || word.starts_with(&with_value)) {",
        "if margs.iter().any(|word| word == flag) {",
    ),
    # d. engine_argv puts gwords before margs (server.py:480).
    (
        "gwords-before-margs",
        "    argv.extend_from_slice(margs);\n    argv.extend(gwords);\n",
        "    argv.extend(gwords);\n    argv.extend_from_slice(margs);\n",
    ),
    # e. child_env drops CUDA_DEVICE_ORDER (vision.py:814).
    (
        "child-env-without-device-order",
        '        ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),\n',
        "",
    ),
    # f. pool mode passes --gpu-mode pool through as one engine, no per-card
    # split (server.py:168-185 replica_configs, :300-304 skip the plan words).
    (
        "pool-mode-passthrough",
        'if mode_text == "pool" {',
        'if false && mode_text == "pool" {',
    ),
    # g. shares use f64 Display again; Python's %g (pyfmt::g) shortens a
    # share that needs an exponent.
    (
        "shares-use-to-string",
        ".map(|share| pyfmt::g(*share))",
        ".map(ToString::to_string)",
    ),
    # h. launch reads the router's entry words instead of the engine's own
    # (backend.rs: LaunchSpec::flags never reach the engine).
    (
        "launch-reads-the-router-flags",
        "with_conversation_dir(&spec.engine_words, &opts.cache_dir)",
        "with_conversation_dir(&spec.flags, &opts.cache_dir)",
    ),
]


def failing_tests(text: str) -> list[str]:
    """The `basalt_argv` tests the log says failed."""
    return sorted(
        {
            line.split()[-1]
            for line in text.splitlines()
            if "FAIL" in line and "basalt_argv" in line
        }
    )


def compile_errors(text: str) -> list[str]:
    """The compiler's own lines, when the plant did not build."""
    return [line for line in text.splitlines() if any(m in line for m in BROKEN_MARKERS)]


def run_plant(name: str, old: str, new: str) -> tuple[str, str]:
    """Plant, run the tests, restore; the plant's verdict and its evidence."""
    text = ARGV.read_text()
    count = text.count(old)
    if count != 1:
        sys.exit(f"plant {name}: pattern occurs {count} times in {ARGV.name}, must be 1")
    ARGV.write_text(text.replace(old, new))
    try:
        proc = subprocess.run(
            [str(ROOT / "tools/check.sh"), "--only", "test"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        log = TEST_LOG.read_text() if TEST_LOG.exists() else ""
        evidence = "\n".join([proc.stdout, proc.stderr, log])
        broken = compile_errors(evidence)
        if broken:
            return "BROKEN", "\n".join(broken[:12])
        caught = failing_tests(evidence)
        if caught:
            return "FAILED", ", ".join(caught)
        return "PASSED (bad)", f"nothing in basalt_argv noticed (check.sh exited {proc.returncode})"
    finally:
        ARGV.write_text(text)


def main() -> int:
    """A plant is caught only by a failing basalt_argv test: the branch's other
    test failure (machete_ignores, run 1's pending Cargo.toml hook) makes every
    exit code non-zero, so the exit code alone never decides anything."""
    bad = 0
    for name, old, new in PLANTS:
        verdict, evidence = run_plant(name, old, new)
        print(f"PLANT {name}: {verdict} ({evidence})")
        if verdict != "FAILED":
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
