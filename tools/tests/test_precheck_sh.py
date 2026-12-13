"""Tests for tools/precheck.sh (lane D pre-check, run 2).

Hermetic rows on throwaway git repos under logs/tmp/ (mirroring
tools/tests/test_owners_check.py): each repo gets a copy of tools/
precheck_map.py and tools/precheck.sh plus a tiny cargo workspace of three
fake packages - flowtilla-a, flowtilla-b (depends on a) and flowtilla-c
(whose only test target holds no test functions) - committed after
`cargo generate-lockfile` so the mapper's `cargo metadata` can never leak an
untracked Cargo.lock into a plan. The plan-only rows run `--plan --base
HEAD` over a changed working tree: nothing compiles. The three real rows
(e2e pass, failing clippy, 0-tests selection) run the four steps for real in
the throwaway workspace with their own CARGO_TARGET_DIR under logs/tmp/, so
this repo's target dir is never touched.

Rows (the brief's list, one method each):
  - crates/a/src/lib.rs changed  -> mode=rdeps, packages=flowtilla-a,
    flowtilla-b, filter=rdeps(flowtilla-a) (run from a subdirectory: the
    script must cd to the repo top itself);
  - crates/b/tests/t.rs changed  -> mode=package, flowtilla-b,
    filter=package(=flowtilla-b);
  - a new crates/a/tests/data/x.json -> mode=full, packages=all;
  - Cargo.lock / tools/x changed -> mode=full;
  - no change -> exit 0 and "nothing changed";
  - the default base: no --base in a repo with no origin/phase1 -> non-zero
    exit naming the base it could not resolve (never an empty plan);
  - upstream drift: a commit on the base branch AFTER branching must not
    over-select - the diff from the merge base lists only the branch's own
    change (the merge-base row; plant 1 fails it);
  - `bash -n tools/precheck.sh` passes and the script contains neither
    "/tmp" nor "/dev/null";
  - every --plan row leaves logs/precheck/ absent (plant 3);
  - a clippy error in crate b exits 1 with FAIL (clippy) while all four step
    names still appear (plants 4 and 5);
  - a filter that selects no test fails with the 0-tests message (plant 2);
  - one real end-to-end row: `--base HEAD` after changing crates/b/tests/
    t.rs runs fmt, clippy, nextest and doctests for real and ends
    "precheck: PASS (mode package)" with "nextest ran 1 tests".

Run from the repository root:

    python3 -m unittest discover -s tools/tests
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PRECHECK_SH = REPO_ROOT / "tools" / "precheck.sh"
MAPPER = REPO_ROOT / "tools" / "precheck_map.py"
TMP_BASE = REPO_ROOT / "logs" / "tmp"
TMP_BASE.mkdir(parents=True, exist_ok=True)

sys.dont_write_bytecode = True

ROOT_CARGO_TOML = """\
[workspace]
members = ["crates/*"]
resolver = "2"
"""

GITIGNORE = """/logs/
/target/
"""

PKG_A_TOML = """\
[package]
name = "flowtilla-a"
version = "0.1.0"
edition = "2021"
"""

PKG_B_TOML = """\
[package]
name = "flowtilla-b"
version = "0.1.0"
edition = "2021"

[dependencies]
flowtilla-a = { path = "../a" }
"""

PKG_C_TOML = """\
[package]
name = "flowtilla-c"
version = "0.1.0"
edition = "2021"
"""

LIB_A = """\
/// Returns a greeting.
pub fn hello() -> &'static str {
    "hello from a"
}
"""

LIB_B = """\
/// Returns a greeting.
///
/// ```
/// assert_eq!(flowtilla_b::hello(), "hello from b");
/// ```
pub fn hello() -> &'static str {
    "hello from b"
}
"""

# The needless_return clippy error the failing-clippy row plants in crate b.
LIB_B_NEEDLESS_RETURN = """\
/// Returns a greeting.
///
/// ```
/// assert_eq!(flowtilla_b::hello(), "hello from b");
/// ```
pub fn hello() -> &'static str {
    return "hello from b";
}
"""

LIB_C = """\
/// A helper with no doctests.
pub fn noop() {}
"""

# Clippy-clean test bodies: assert!(true) trips assertions_on_constants and
# vec![] trips useless_vec under -D warnings.
TESTS_T = """\
#[test]
fn passes() {
    let values = [1, 2, 3];
    assert_eq!(values.len(), 3);
}
"""

TESTS_T_MODIFIED = """\
#[test]
fn passes() {
    let values = [1, 2, 4];
    assert_eq!(values.len(), 3);
}
"""

# A test target with no test functions: the plan selects the package, but
# nextest finds nothing to run.
TESTS_T_NO_TESTS = "// a test target with no test functions\n"


def run_git(repo, *args):
    proc = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True
    )
    if proc.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {proc.stderr}")
    return proc.stdout


class PrecheckShRepo(unittest.TestCase):
    """A throwaway repo with the mapper, the script and the fake workspace."""

    def build_repo(self):
        repo = Path(tempfile.mkdtemp(prefix="precheck-sh-", dir=str(TMP_BASE)))
        self.addCleanup(shutil.rmtree, repo, True)
        target = Path(tempfile.mkdtemp(prefix="precheck-sh-target-", dir=str(TMP_BASE)))
        self.addCleanup(shutil.rmtree, target, True)
        self.target = target
        for crate, manifest, lib, tests in (
            ("a", PKG_A_TOML, LIB_A, TESTS_T),
            ("b", PKG_B_TOML, LIB_B, TESTS_T),
            ("c", PKG_C_TOML, LIB_C, TESTS_T_NO_TESTS),
        ):
            (repo / "crates" / crate / "src").mkdir(parents=True)
            (repo / "crates" / crate / "tests").mkdir(parents=True)
            (repo / "crates" / crate / "Cargo.toml").write_text(manifest)
            (repo / "crates" / crate / "src" / "lib.rs").write_text(lib)
            (repo / "crates" / crate / "tests" / "t.rs").write_text(tests)
        (repo / "Cargo.toml").write_text(ROOT_CARGO_TOML)
        (repo / ".gitignore").write_text(GITIGNORE)
        (repo / "tools").mkdir()
        shutil.copy(MAPPER, repo / "tools" / "precheck_map.py")
        shutil.copy(PRECHECK_SH, repo / "tools" / "precheck.sh")
        # The committed lock keeps `cargo metadata` from leaking an untracked
        # Cargo.lock into a later plan (it creates one when none exists).
        subprocess.run(
            ["cargo", "generate-lockfile", "-q"], cwd=repo, check=True,
            capture_output=True, text=True,
        )
        run_git(repo, "init", "-b", "main")
        run_git(repo, "config", "user.name", "precheck-test")
        run_git(repo, "config", "user.email", "precheck-test@example.invalid")
        run_git(repo, "add", "-A")
        run_git(repo, "commit", "-qm", "base")
        return repo

    def write(self, repo, rel, content):
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def run_script(self, repo, *args, cwd=None):
        env = dict(os.environ, CARGO_TARGET_DIR=str(self.target))
        return subprocess.run(
            ["bash", str(repo / "tools" / "precheck.sh"), *args],
            cwd=str(cwd or repo),
            capture_output=True,
            text=True,
            env=env,
            timeout=1800,
        )

    def assert_no_step_logs(self, repo):
        # --plan must leave logs/precheck/ absent: it runs nothing (plant 3).
        self.assertFalse(
            (repo / "logs" / "precheck").exists(),
            msg="the plan-only run created logs/precheck/ - it must run nothing",
        )


class PlanRows(PrecheckShRepo):
    """The plan-only rows: `--plan --base HEAD` over a changed tree."""

    def test_a_src_change_is_rdeps_of_a_and_its_dependents(self):
        repo = self.build_repo()
        self.write(repo, "crates/a/src/lib.rs", LIB_A + "\npub fn extra() {}\n")
        # Run from a subdirectory: the script must cd to the repo top itself.
        proc = self.run_script(repo, "--plan", "--base", "HEAD", cwd=repo / "crates")
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("precheck: mode=rdeps base=", proc.stdout)
        self.assertIn("packages=flowtilla-a,flowtilla-b", proc.stdout)
        self.assertIn("precheck: filter=rdeps(flowtilla-a)", proc.stdout)
        self.assert_no_step_logs(repo)

    def test_b_tests_file_is_package_only(self):
        repo = self.build_repo()
        self.write(repo, "crates/b/tests/t.rs", TESTS_T_MODIFIED)
        proc = self.run_script(repo, "--plan", "--base", "HEAD")
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("precheck: mode=package base=", proc.stdout)
        self.assertIn("packages=flowtilla-b", proc.stdout)
        self.assertNotIn("packages=flowtilla-a", proc.stdout)
        self.assertIn("precheck: filter=package(=flowtilla-b)", proc.stdout)
        self.assert_no_step_logs(repo)

    def test_shared_tests_payload_is_full(self):
        repo = self.build_repo()
        self.write(repo, "crates/a/tests/data/x.json", "{}\n")
        proc = self.run_script(repo, "--plan", "--base", "HEAD")
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("precheck: mode=full base=", proc.stdout)
        self.assertIn("packages=all", proc.stdout)
        self.assertIn("precheck: filter=none", proc.stdout)
        self.assert_no_step_logs(repo)

    def test_lockfile_and_tools_changes_are_full(self):
        for rel, content in (
            ("Cargo.lock", "# touched by the precheck test\n"),
            ("tools/x", "# not a crate: outside crates/ is full\n"),
        ):
            with self.subTest(path=rel):
                repo = self.build_repo()
                if rel == "Cargo.lock":
                    with (repo / rel).open("a") as fh:
                        fh.write(content)
                else:
                    self.write(repo, rel, content)
                proc = self.run_script(repo, "--plan", "--base", "HEAD")
                self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
                self.assertIn("precheck: mode=full base=", proc.stdout)
                self.assertIn("packages=all", proc.stdout)
                self.assert_no_step_logs(repo)

    def test_no_change_is_nothing_changed(self):
        repo = self.build_repo()
        proc = self.run_script(repo, "--base", "HEAD")
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("precheck: nothing changed against ", proc.stdout)
        self.assert_no_step_logs(repo)

    def test_default_base_names_the_base_it_could_not_resolve(self):
        repo = self.build_repo()
        proc = self.run_script(repo, "--plan")
        self.assertNotEqual(proc.returncode, 0, msg=proc.stdout)
        self.assertIn("origin/phase1", proc.stdout + proc.stderr)
        self.assert_no_step_logs(repo)

    def test_upstream_drift_never_over_selects(self):
        """A commit on the base branch AFTER branching must not enter the
        plan: the diff runs from the merge base, so only the branch's own
        change is selected (the merge-base row; plant 1 fails it)."""
        repo = self.build_repo()
        run_git(repo, "checkout", "-qb", "lane")
        self.write(repo, "crates/a/src/lib.rs", LIB_A + "\npub fn extra() {}\n")
        run_git(repo, "add", "-A")
        run_git(repo, "commit", "-qm", "the branch's own change")
        run_git(repo, "checkout", "-q", "main")
        with (repo / "Cargo.lock").open("a") as fh:
            fh.write("# base-branch drift after the fork point\n")
        run_git(repo, "add", "-A")
        run_git(repo, "commit", "-qm", "base-branch drift")
        run_git(repo, "checkout", "-q", "lane")
        proc = self.run_script(repo, "--plan", "--base", "main")
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        # Diffing against `main` itself would list Cargo.lock and make the
        # plan full; the merge base selects only the branch's own change.
        self.assertIn("precheck: mode=rdeps base=", proc.stdout)
        self.assertIn("packages=flowtilla-a,flowtilla-b", proc.stdout)
        self.assertIn("precheck: filter=rdeps(flowtilla-a)", proc.stdout)
        self.assert_no_step_logs(repo)

    def test_bash_n_and_no_forbidden_strings(self):
        proc = subprocess.run(
            ["bash", "-n", str(PRECHECK_SH)], capture_output=True, text=True
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        text = PRECHECK_SH.read_text()
        self.assertNotIn("/tmp", text)
        self.assertNotIn("/dev/null", text)


class RealRuns(PrecheckShRepo):
    """The three real rows: they compile and run the four steps for real, in
    the throwaway workspace with its own CARGO_TARGET_DIR under logs/tmp/."""

    def test_e2e_package_mode_passes(self):
        repo = self.build_repo()
        self.write(repo, "crates/b/tests/t.rs", TESTS_T_MODIFIED)
        start = time.monotonic()
        proc = self.run_script(repo, "--base", "HEAD")
        elapsed = time.monotonic() - start
        print(f"precheck-sh e2e row (first build included): {elapsed:.1f}s")
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        for name in ("fmt", "clippy", "nextest", "doctest"):
            self.assertIn(f"--- {name}", proc.stdout)
            self.assertTrue((repo / "logs" / "precheck" / f"{name}.log").is_file())
        self.assertIn("precheck: nextest ran 1 tests (mode package)", proc.stdout)
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        self.assertEqual(lines[-1], "precheck: PASS (mode package)")

    def test_clippy_error_fails_the_step_but_not_the_others(self):
        repo = self.build_repo()
        self.write(repo, "crates/b/src/lib.rs", LIB_B_NEEDLESS_RETURN)
        proc = self.run_script(repo, "--base", "HEAD")
        self.assertEqual(proc.returncode, 1, msg=proc.stdout + proc.stderr)
        self.assertIn("precheck: FAIL (clippy)", proc.stdout)
        # A failed step never stops the others: all four still run (plant 5).
        for name in ("fmt", "clippy", "nextest", "doctest"):
            self.assertIn(f"--- {name}", proc.stdout)

    def test_filter_selecting_no_test_is_a_failure(self):
        repo = self.build_repo()
        self.write(repo, "crates/c/tests/t.rs", TESTS_T_NO_TESTS + "// touched\n")
        proc = self.run_script(repo, "--base", "HEAD")
        self.assertEqual(proc.returncode, 1, msg=proc.stdout + proc.stderr)
        self.assertIn("precheck: mode=package base=", proc.stdout)
        self.assertIn(
            "precheck: nextest ran 0 tests (mode package): "
            "refusing to call that a pass",
            proc.stdout,
        )
        self.assertIn("precheck: FAIL (nextest)", proc.stdout)


if __name__ == "__main__":
    unittest.main()