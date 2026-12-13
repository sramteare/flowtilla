"""Tests for the tools/check.sh `pytools` step.

Every row builds a throwaway git repository under logs/pytools-tmp/<test name>/
(removed again at the end of the row; never /tmp) holding a copy of
tools/check.sh, a .gitignore for /logs/ (the step writes logs/check/pytools.log
inside the repo, and without the ignore that log would land in the changed-file
list as an untracked file) and a passing tools/tests/test_ok.py, committed on
`main`. The step is then run as `bash <repo>/tools/check.sh --only pytools`
with PYTOOLS_BASE=main, so the base is the repo's own main and the merge base
is the commit just made: the diff is exactly the working tree plus whatever is
untracked. check.sh roots itself at its own location, which is why the copy in
the scratch repo is the one under test.

Rows (one method each, the brief's list):
  - an unchanged tree SKIPs with the "no file under tools/ changed" reason and
    exits 0;
  - an uncommitted tools/foo.py runs the passing tests: PASS, exit 0;
  - a changed file under tools/ plus a failing test in tools/tests: FAIL and a
    non-zero exit;
  - a tools/x/tests directory holding a failing test: FAIL and a non-zero exit;
  - a tools/x/tests directory whose only test file holds no test: FAIL with
    "ran 0 tests" and a non-zero exit (discovery found nothing, so a green step
    would mean nothing);
  - a change only outside tools/ (docs/a.md): SKIP, exit 0;
  - a PYTOOLS_BASE naming a ref that does not resolve: the tests still run,
    PASS, exit 0 (a missing base never hides them);
  - a tools/ change committed after the base (clean working tree): PASS, exit 0;
  - a staged rename `git mv tools/foo.py other/foo.py` (the source is gone from
    tools/): the step still runs, PASS, exit 0;
  - a fake `python3` earlier on PATH that prints nothing and exits 0, with
    tools/ changed: FAIL with "ran 0 tests" and a non-zero exit (an empty
    capture is no exception);
  - an untracked tools/café.py: PASS, exit 0 (git quotes non-ASCII paths
    unless core.quotePath=false, and a quoted path hides the tools/ prefix);
  - a tools/café.py committed after the base: PASS, exit 0 (same quoting);
  - a tracked tools/ change plus 1600 untracked files, a changed list over
    64 KiB with the tools line first: PASS, exit 0 (no pipe into grep -q: a
    SIGPIPE'd printf plus pipefail would look like "no match" and skip);
  - a fake `git` whose diff/ls-files fail with a fatal: the tests still run,
    PASS, exit 0 (a failed diff never hides them).

PYTOOLS_CHECK_SH names the check.sh under test and defaults to this
repository's own tools/check.sh; tools/tests/plant_pytools_step.py points it at
a mutated copy.

Run from the repository root:

    python3 -m unittest discover -s tools/tests -p 'test_pytools_step.py' -v
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECK_SH = Path(os.environ.get("PYTOOLS_CHECK_SH") or REPO_ROOT / "tools" / "check.sh")
TMP_BASE = REPO_ROOT / "logs" / "pytools-tmp"

sys.dont_write_bytecode = True

BASH = shutil.which("bash") or "/bin/bash"

# The passing payload every scratch repo starts with, plus the two payloads the
# failing rows add: a test that fails on purpose, and a test file that holds no
# test at all (unittest prints "Ran 0 tests" and exits 5 for it).
TEST_OK = """\
import unittest


class OkTest(unittest.TestCase):
    def test_ok(self):
        self.assertTrue(True)
"""

TEST_FAIL = """\
import unittest


class FailTest(unittest.TestCase):
    def test_fail(self):
        self.fail("planted failure")
"""

TEST_NO_TESTS = """\
import unittest


class NoTestsTest(unittest.TestCase):
    pass
"""

GITIGNORE = "/logs/\n"


def run_git(repo, *args):
    proc = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True
    )
    if proc.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {proc.stderr}")
    return proc.stdout


class PytoolsStepTest(unittest.TestCase):
    def make_repo(self, name, files):
        """A committed scratch repo: tools/check.sh, the /logs/ ignore and a
        passing tools/tests/test_ok.py, plus whatever `files` adds."""
        repo = TMP_BASE / name
        shutil.rmtree(repo, ignore_errors=True)
        repo.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, repo, True)
        run_git(repo, "init", "-b", "main")
        run_git(repo, "config", "user.name", "pytools-test")
        run_git(repo, "config", "user.email", "pytools-test@example.invalid")
        payload = {".gitignore": GITIGNORE, "tools/tests/test_ok.py": TEST_OK}
        payload.update(files)
        for rel, content in payload.items():
            path = repo / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        (repo / "tools").mkdir(exist_ok=True)
        shutil.copy(CHECK_SH, repo / "tools" / "check.sh")
        run_git(repo, "add", "-A")
        run_git(repo, "commit", "-m", "base")
        return repo

    def run_step(self, repo, base="main", extra_bin=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env["PYTOOLS_BASE"] = base
        env.pop("FLOWTILLA_TASK", None)
        env.pop("FLOWTILLA_INTEGRATOR", None)
        if extra_bin is not None:
            env["PATH"] = extra_bin + os.pathsep + env.get("PATH", "")
        return subprocess.run(
            [BASH, str(repo / "tools" / "check.sh"), "--only", "pytools"],
            capture_output=True,
            text=True,
            cwd=repo,
            env=env,
        )

    def write(self, repo, rel, content):
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    # (a) nothing under tools/ changed --------------------------------------
    def test_unchanged_tree_skips(self):
        repo = self.make_repo("unchanged-tree", {})
        proc = self.run_step(repo)
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn("SKIP pytools", out)
        self.assertIn("no file under tools/ changed", out)

    # (b) an uncommitted tools/ change runs the passing tests ---------------
    def test_changed_tools_file_passes(self):
        repo = self.make_repo("changed-tools-file", {})
        self.write(repo, "tools/foo.py", "print('a tool')\n")
        proc = self.run_step(repo)
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn("PASS pytools", out)
        self.assertNotIn("SKIP pytools", out)

    # (c) a failing test under tools/tests fails the step -------------------
    def test_failing_tool_test_fails_the_step(self):
        repo = self.make_repo(
            "failing-tool-test", {"tools/tests/test_bad.py": TEST_FAIL}
        )
        self.write(repo, "tools/foo.py", "print('a tool')\n")
        proc = self.run_step(repo)
        out = proc.stdout + proc.stderr
        self.assertNotEqual(proc.returncode, 0, out)
        self.assertIn("FAIL pytools", out)

    # (d) a failing test in a tools/<x>/tests directory fails the step ------
    def test_subdir_failing_test_fails_the_step(self):
        repo = self.make_repo(
            "subdir-failing-test", {"tools/x/tests/test_bad.py": TEST_FAIL}
        )
        self.write(repo, "tools/foo.py", "print('a tool')\n")
        proc = self.run_step(repo)
        out = proc.stdout + proc.stderr
        self.assertNotEqual(proc.returncode, 0, out)
        self.assertIn("FAIL pytools", out)

    # (e) a tools/<x>/tests directory with no test in it fails the step -----
    def test_subdir_with_zero_tests_fails_the_step(self):
        repo = self.make_repo(
            "subdir-zero-tests", {"tools/x/tests/test_empty.py": TEST_NO_TESTS}
        )
        self.write(repo, "tools/foo.py", "print('a tool')\n")
        proc = self.run_step(repo)
        out = proc.stdout + proc.stderr
        self.assertNotEqual(proc.returncode, 0, out)
        self.assertIn("FAIL pytools", out)
        self.assertIn("ran 0 tests", out)

    # (f) a change only outside tools/ skips the step -----------------------
    def test_change_outside_tools_skips(self):
        repo = self.make_repo("change-outside-tools", {})
        self.write(repo, "docs/a.md", "# a\n")
        proc = self.run_step(repo)
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn("SKIP pytools", out)
        self.assertIn("no file under tools/ changed", out)

    # (g) a PYTOOLS_BASE that does not resolve runs the tests ---------------
    def test_missing_base_runs_the_tests(self):
        repo = self.make_repo("missing-base", {})
        proc = self.run_step(repo, base="no-such-ref")
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn("PASS pytools", out)
        self.assertNotIn("SKIP pytools", out)

    # (h) a tools/ change committed after the base runs the tests -----------
    def test_committed_tools_change_passes(self):
        repo = self.make_repo("committed-tools-change", {})
        run_git(repo, "checkout", "-b", "work")
        self.write(repo, "tools/foo.py", "print('a tool')\n")
        run_git(repo, "add", "tools/foo.py")
        run_git(repo, "commit", "-m", "tools change")
        proc = self.run_step(repo)
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn("PASS pytools", out)
        self.assertNotIn("SKIP pytools", out)

    # (i) a rename out of tools/ still runs the step ------------------------
    def test_rename_out_of_tools_still_runs(self):
        repo = self.make_repo(
            "rename-out-of-tools", {"tools/foo.py": "print('a tool')\n"}
        )
        (repo / "other").mkdir()
        run_git(repo, "mv", "tools/foo.py", "other/foo.py")
        proc = self.run_step(repo)
        out = proc.stdout + proc.stderr
        self.assertNotIn("SKIP pytools", out)
        self.assertIn("PASS pytools", out)
        self.assertEqual(proc.returncode, 0, out)

    # (j) a python3 that reports no test fails the step ---------------------
    def test_fake_python3_fails_the_step(self):
        repo = self.make_repo("fake-python3", {})
        self.write(repo, "tools/foo.py", "print('a tool')\n")
        bin_dir = repo / "fakebin"
        bin_dir.mkdir()
        fake = bin_dir / "python3"
        fake.write_text("#!/bin/sh\nexit 0\n")
        fake.chmod(0o755)
        proc = self.run_step(repo, extra_bin=str(bin_dir))
        out = proc.stdout + proc.stderr
        self.assertNotEqual(proc.returncode, 0, out)
        self.assertIn("FAIL pytools", out)
        self.assertIn("ran 0 tests", out)

    # (k) an untracked non-ASCII tools/ path runs the tests -----------------
    def test_non_ascii_untracked_tools_path_runs(self):
        repo = self.make_repo("non-ascii-untracked", {})
        self.write(repo, "tools/café.py", "print('café')\n")
        proc = self.run_step(repo)
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn("PASS pytools", out)
        self.assertNotIn("SKIP pytools", out)

    # (l) a non-ASCII tools/ path committed after the base runs the tests ---
    def test_non_ascii_committed_tools_path_runs(self):
        repo = self.make_repo("non-ascii-committed", {})
        run_git(repo, "checkout", "-b", "work")
        self.write(repo, "tools/café.py", "print('café')\n")
        run_git(repo, "add", "-A")
        run_git(repo, "commit", "-m", "non-ascii tools file")
        proc = self.run_step(repo)
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn("PASS pytools", out)
        self.assertNotIn("SKIP pytools", out)

    # (m) a huge change list whose tools line comes first runs the tests ----
    def test_large_change_list_with_early_match_runs(self):
        repo = self.make_repo(
            "large-change-list", {"tools/tool.py": "print('a tool')\n"}
        )
        self.write(repo, "tools/tool.py", "print('a changed tool')\n")
        for i in range(1600):
            self.write(repo, f"zzz/{i:060d}.txt", "x\n")
        proc = self.run_step(repo)
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn("PASS pytools", out)
        self.assertNotIn("SKIP pytools", out)

    # (n) a failing git diff/ls-files still runs the tests -------------------
    def test_git_failure_runs_the_tests(self):
        repo = self.make_repo("git-failure", {})
        self.write(repo, "tools/foo.py", "print('a tool')\n")
        real_git = shutil.which("git")
        self.assertTrue(real_git, "no git on PATH to fake around")
        bin_dir = repo / "fakebin"
        bin_dir.mkdir()
        fake = bin_dir / "git"
        fake.write_text(
            "#!/bin/sh\n"
            "for arg in \"$@\"; do\n"
            "  case \"$arg\" in\n"
            "    diff|ls-files) echo \"fatal: fake\" >&2; exit 3 ;;\n"
            "  esac\n"
            "done\n"
            f"exec {real_git} \"$@\"\n"
        )
        fake.chmod(0o755)
        proc = self.run_step(repo, extra_bin=str(bin_dir))
        out = proc.stdout + proc.stderr
        # A passing step's own output lives in logs/check/pytools.log (only a
        # FAIL echoes it), so the "running the tests anyway" line is read from
        # the log; /logs/ is gitignored and stays out of the changed list.
        log = (repo / "logs" / "check" / "pytools.log").read_text()
        self.assertEqual(proc.returncode, 0, out + log)
        self.assertIn("running the tests anyway", log)
        self.assertIn("PASS pytools", out)
        self.assertNotIn("SKIP pytools", out)

    # (k) a test file sitting directly in a tools/<dir>/ is run too ----------
    def test_test_file_directly_in_a_tools_dir_runs(self):
        repo = self.make_repo("direct-test-file", {"tools/drift/test_drift.py": TEST_FAIL})
        self.write(repo, "tools/drift/drift.py", "print('a tool')\n")
        proc = self.run_step(repo)
        out = proc.stdout + proc.stderr
        self.assertNotEqual(proc.returncode, 0, out)
        self.assertIn("FAIL pytools", out)


if __name__ == "__main__":
    unittest.main()
