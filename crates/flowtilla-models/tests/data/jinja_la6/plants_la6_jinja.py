#!/usr/bin/env python3
"""Mutation plants for crates/flowtilla-models/src/jinja.rs (LA6 run 4).

For each plant: read jinja.rs and keep it in memory, replace one exact string
(assert it occurs exactly once), run `tools/check.sh --only test`, write the
original back from memory, then read logs/check/test.log: the plant counts as
caught only when one of the named tests FAILS; a compile failure prints BROKEN
and exits 1. Exit 1 if any plant passed.

Run from anywhere:
    python3 crates/flowtilla-models/tests/data/jinja_la6/plants_la6_jinja.py

stdlib only. Never edits anything except jinja.rs, and restores it even on a
keyboard interrupt.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
TARGET = REPO / "crates" / "flowtilla-models" / "src" / "jinja.rs"
LOG = REPO / "logs" / "check" / "test.log"

# name, old bytes, new bytes, the tests of which one must fail, each named by
# what follows in the nextest FAIL line after the binary ("jinja_la6 <test>"
# for the integration tests, "jinja::tests::<test>" for the unit tests in
# jinja.rs). Each old string must occur exactly once. The list is for a plant
# that breaks several tests: test runs are fail-fast, so a plant needs a
# catcher that starts before the baseline-red `template_corpus` can cancel the
# run.
PLANTS = [
    # (a) trim_blocks is left off: the newline after every block tag survives
    # and the corpus template renders with stray newlines everywhere.
    (
        "trim_blocks_off",
        b"env.set_trim_blocks(true);",
        b"env.set_trim_blocks(false);",
        ["jinja_la6 trim_and_lstrip_blocks_match_jinja2", "jinja_la6 template_corpus"],
    ),
    # (b) the default tojson separators become the compact (",", ":"): every
    # json.dumps spelling loses its spaces.
    (
        "tojson_compact_separators",
        b'                (", ".to_string(), ": ".to_string())',
        b'                (",".to_string(), ":".to_string())',
        [
            "jinja_la6 tojson_is_python_json_dumps",
            "jinja_la6 tojson_keeps_the_request_key_order",
            "jinja::tests::tojson_keeps_key_order",
            "jinja_la6 template_corpus",
        ],
    ),
    # (c) None prints as `none` instead of Python's `None`.
    (
        "none_prints_lowercase",
        b'        "None".to_string()',
        b'        "none".to_string()',
        ["jinja::tests::str_of_the_python_spellings", "jinja_la6 str_prints_like_python"],
    ),
    # (d) raise_exception answers instead of refusing: the 13 refusals render
    # as text and the corpus's error cases go missing.
    (
        "raise_exception_returns_ok",
        b"    Err(Error::new(ErrorKind::InvalidOperation, message).with_source(RequestMarker))",
        b"    Ok(Value::from(message))",
        ["jinja_la6 raise_exception_is_a_request_error", "jinja_la6 template_corpus"],
    ),
    # (e) every InvalidOperation is a Request error again (the run-4
    # behaviour): minijinja's own operation errors and the tojson argument
    # errors are reported as Python's TemplateRequestError.
    (
        "every_invalid_operation_is_a_request",
        b"    if has_request_marker(err) {",
        b"    if err.kind() == ErrorKind::InvalidOperation {",
        ["jinja_la6 other_invalid_operations_are_template_errors"],
    ),
    # (f) PySeq::render falls back to minijinja's Display (the default Seq
    # render, minijinja's own debug list): `~` and `|join` print `["low"]`
    # where Python gives `['low']`.
    (
        "pyseq_renders_with_minijinja_display",
        b"""    fn render(self: &Arc<Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&py_repr(&Value::from_dyn_object(Arc::clone(self))))
    }
}

/// The environment formatter""",
        b"""    fn render(self: &Arc<Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut dbg = f.debug_list();
        for value in &self.0 {
            dbg.entry(value);
        }
        dbg.finish()
    }
}

/// The environment formatter""",
        [
            "jinja_la6 concat_prints_a_list_with_python_str",
            "jinja_la6 join_prints_containers_with_python_str",
            "jinja_la6 chat_template_refuses_a_list_reasoning_effort_like_python",
            "jinja_la6 template_corpus",
        ],
    ),
    # (g) tojson does not refuse undefined (the run-6 behaviour): write_json
    # quietly writes `null` where Python raises `TypeError: Object of type
    # Undefined is not JSON serializable`.
    (
        "tojson_writes_undefined_as_null",
        b"""    assert_json_defined(value)?;
    let mut out = String::new();""",
        b"    let mut out = String::new();",
        ["jinja_la6 tojson_refuses_undefined_like_python"],
    ),
]


def run_step4() -> int:
    """The step-4 test command of the brief, from the repo root."""
    proc = subprocess.run(
        ["tools/check.sh", "--only", "test"],
        cwd=REPO,
        check=False,
    )
    return proc.returncode


def main() -> int:
    original = TARGET.read_bytes()
    bad = 0
    for name, old, new, test_names in PLANTS:
        count = original.count(old)
        if count != 1:
            print(f"PLANT {name}: NOT PLANTED (pattern occurs {count} times)",
                  file=sys.stderr)
            return 2
        try:
            TARGET.write_bytes(original.replace(old, new, 1))
            run_step4()
            log = LOG.read_text(errors="replace")
        finally:
            TARGET.write_bytes(original)
        if "could not compile" in log or "error[E" in log:
            print(f"PLANT {name}: BROKEN", file=sys.stderr)
            return 1
        tests = "|".join(re.escape(t) for t in test_names)
        if re.search(
            rf"FAIL \[.*(?:{tests})$",
            log,
            re.MULTILINE,
        ):
            print(f"PLANT {name}: FAILED as expected")
        else:
            print(f"PLANT {name}: PASSED (bad)")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
