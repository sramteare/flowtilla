#!/usr/bin/env python3
"""Plant bugs in tools/precheck_map.py, show the tests catching them, restore.

One plant per rule/assertion of the mapper (lane D pre-check, run 1): mutate
the mapper, run the test suite, restore, verify the md5. For each plant below:
md5 the mapper, apply the mutation (its anchor must occur exactly once, else
the plant is refused), run the test suite, restore the mapper and verify the
md5 matches the original. A plant counts as caught when the suite fails and
at least one test is named in the output.

The plants and the golden rows that catch them:
  1. rule 4 removed (tests/data maps to the package alone) -> rows 3-6 fail;
  2. rule 3 mapped to rdeps -> row 2 fails;
  3. rule 5 mapped to the package alone -> row 7 fails;
  4. rule 1 removed (a non-crates path ignored) -> row 12 fails;
  5. reverse_closure without the package itself -> rows 7, 8 fail;
  6. includers ignored -> row 16 fails;
  7. rule 2 removed (unknown dir ignored) -> row 13 fails;
  8. a "full" ignored when other paths map -> row 15 fails;
  9. the filter built with `package(` without the `=` -> the filter rows fail;
  10. workspace_graph keeping self edges -> test (a) fails;
  11. --no-renames removed from the git diff call (run 1b) -> a moved file
      lists only its new path, test_a_moved_file_lists_both_paths fails;
  12. nextest_count ignoring the N/M form (run 2) -> the failure-summary
      golden fails;
  13. --nextest-count exiting 0 for N=0 (run 2) -> the CLI golden fails;
  14. doctest_count ignoring `failed` (run 2) -> its golden fails;
  15. ALWAYS_PACKAGES emptied (rule 6 off) -> rows 02, 07 and the row-21 CLI
      test fail (the always-package never joins a plan);
  16. rule 6 without the workspace-membership check (the always-package is
      added even when it does not exist in the workspace) -> row 20 fails;
  17. includers_of back to requiring #[path/include! -> the include_str! and
      join-read includers tests fail;
  18. includers_of skipping benches/ -> the benches includers test fails.

Run from the repository root:

    python3 tools/tests/plant_precheck_map.py

Exits 0 when every plant was caught and every restore matched, 1 otherwise.
The test repos and throwaway trees the suite builds live under logs/tmp/ and
are removed by the tests themselves.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKER = ROOT / "tools" / "precheck_map.py"

# (name, anchor that must occur exactly once, mutated text)
PLANTS = [
    (
        # rule 4 removed: a shared tests/ payload maps to the package alone
        # instead of making the run full (rows 3-6).
        "rule4-tests-data-maps-to-package-alone",
        '            full_reason = full_reason or "shared tests/ payload"',
        "            package_pkgs.add(name)",
    ),
    (
        # rule 3 mapped to rdeps: a single tests/*.rs file drags in every
        # dependent instead of selecting the package alone (row 2).
        "rule3-tests-file-mapped-to-rdeps",
        '            if "/" not in tests_part and tests_part.endswith(".rs"):\n'
        "                package_pkgs.add(name)",
        '            if "/" not in tests_part and tests_part.endswith(".rs"):\n'
        "                rdeps_pkgs.add(name)",
    ),
    (
        # rule 5 mapped to the package alone: a src/ change no longer
        # re-tests the dependents (row 7).
        "rule5-src-mapped-to-package-alone",
        "        rdeps_pkgs.add(name)",
        "        package_pkgs.add(name)",
    ),
    (
        # rule 1 removed: a path outside crates/ is ignored instead of
        # making the run full (row 12).
        "rule1-non-crates-path-ignored",
        '            full_reason = full_reason or "outside crates/"',
        "            continue",
    ),
    (
        # reverse_closure without the seed: the changed package itself drops
        # out of its own closure (rows 7, 8).
        "reverse-closure-without-seed",
        "    seen = set(pkgs)",
        "    seen = set()",
    ),
    (
        # includers ignored: the packages that #[path]-include a tests file
        # are no longer tested (row 16).
        "includers-ignored",
        "                for inc in includers(path):",
        "                for inc in ():",
    ),
    (
        # rule 2 removed: an unknown crate dir is not placed anywhere
        # (row 13; the lookup then raises, which also fails the suite).
        "rule2-unknown-dir-not-full",
        "        if dir_name not in pkg_of_dir:",
        "        if False:",
    ),
    (
        # a "full" ignored when other paths map: one shared file no longer
        # widens the run (row 15).
        "full-ignored-when-other-paths-map",
        "    if full_reason is not None:",
        "    if full_reason is not None and not rdeps_pkgs and not package_pkgs:",
    ),
    (
        # the filter built with `package(` without the `=`: the expression no
        # longer selects exactly one package (rows 2, 14, 16).
        "package-part-missing-equals",
        '    package_parts = sorted(f"package(={p})" for p in package_pkgs - covered)',
        '    package_parts = sorted(f"package({p})" for p in package_pkgs - covered)',
    ),
    (
        # workspace_graph keeping self edges: router's dev-dep on itself
        # leaks into the graph (test a).
        "workspace-graph-keeps-self-edges",
        '        deps[name] = {\n'
        '            d["name"]\n'
        '            for d in pkg["dependencies"]\n'
        '            if d["name"] in names and d["name"] != name\n'
        "        }",
        '        deps[name] = {\n'
        '            d["name"]\n'
        '            for d in pkg["dependencies"]\n'
        '            if d["name"] in names\n'
        "        }",
    ),
    (
        # --no-renames removed from the git diff: a moved file lists only its
        # new path, so the crate that lost the file is never selected
        # (run 1b, test_a_moved_file_lists_both_paths).
        "git-diff-without-no-renames",
        '["git", "diff", "--name-only", "--no-renames", base]',
        '["git", "diff", "--name-only", base]',
    ),
    (
        # nextest_count ignoring the N/M form: the failure summary
        # "1779/3707 tests run" no longer matches, so its golden fails
        # (run 2, test_nextest_count_counts_n_of_the_n_over_m_form).
        "nextest-count-ignores-n-over-m-form",
        r"(?:/\d+)?\s+tests?",
        r"\s+tests?",
    ),
    (
        # --nextest-count exiting 0 for N=0: the CLI golden that expects exit
        # 3 for a 0-test log fails (run 2).
        "nextest-count-cli-exits-0-on-zero",
        "if args.nextest_count is not None and count == 0:",
        "if args.nextest_count is not None and False:",
    ),
    (
        # doctest_count ignoring `failed`: the goldens whose result lines have
        # failures count only the passed, so they fail (run 2).
        "doctest-count-ignores-failed",
        "int(m.group(1)) + int(m.group(2))",
        "int(m.group(1))",
    ),
    (
        # rule 6 off: ALWAYS_PACKAGES emptied, the always-selected package
        # never joins a package/rdeps plan (rows 02, 07, 21).
        "always-packages-emptied",
        'ALWAYS_PACKAGES = ("flowtilla-workspace-checks",)',
        "ALWAYS_PACKAGES = ()",
    ),
    (
        # rule 6 without the workspace-membership check: the always-package is
        # added even when it does not exist in the workspace (row 20).
        "always-package-added-when-absent",
        "        if name in known and name not in covered:",
        "        if name not in covered:",
    ),
    (
        # includers_of back to requiring #[path/include!: the include_str! and
        # join-read tests fail (review F2).
        "includers-requires-path-include",
        "                        if basename in line:",
        '                        if basename in line and ("#[path" in line or "include!" in line):',
    ),
    (
        # includers_of skipping benches/: the benches test fails (review F2).
        "includers-skips-benches",
        '("src", "tests", "benches", "examples")',
        '("src", "tests", "examples")',
    ),
]

# unittest failure lines look like "FAIL: test_name (module.Class.test_name)";
# the " (" is what keeps the checker's own summary lines out of the list.
FAIL_LINE = re.compile(r"^(?:FAIL|ERROR): (\w+) \(", re.MULTILINE)


def md5_of(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def run_suite() -> tuple[int, list[str]]:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tools/tests"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
    )
    output = proc.stdout + proc.stderr
    return proc.returncode, sorted(set(FAIL_LINE.findall(output)))


def main() -> int:
    original = CHECKER.read_bytes()
    original_md5 = hashlib.md5(original).hexdigest()
    print(f"checker: {CHECKER}")
    print(f"md5 before: {original_md5}")
    all_caught = True
    for name, anchor, mutated in PLANTS:
        text = original.decode("utf-8")
        count = text.count(anchor)
        if count != 1:
            print(f"PLANT {name}: anchor occurs {count} times, expected exactly 1 - refused")
            all_caught = False
            continue
        CHECKER.write_text(text.replace(anchor, mutated, 1), encoding="utf-8")
        try:
            rc, broken = run_suite()
        finally:
            CHECKER.write_bytes(original)
        restored = md5_of(CHECKER) == original_md5
        caught = rc != 0 and bool(broken) and restored
        all_caught = all_caught and caught
        names = ", ".join(broken) if broken else "NONE"
        print(f"PLANT {name}: suite exit {rc}; tests that failed: {names}")
        print(f"  md5 after restore: {md5_of(CHECKER)} ({'match' if restored else 'MISMATCH'})")
    print(f"md5 before: {original_md5}")
    print(f"md5 after:  {md5_of(CHECKER)}")
    if all_caught:
        print("ALL PLANTS CAUGHT: every plant failed the suite and every restore matched")
        return 0
    print("SOME PLANTS WERE NOT CAUGHT, OR A RESTORE DID NOT MATCH")
    return 1


if __name__ == "__main__":
    sys.exit(main())
