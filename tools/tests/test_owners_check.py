"""Tests for tools/owners_check.py (phase-1 closing task C6, plan §6).

Every test builds a throwaway git repository under logs/tmp/ (never /tmp) and
runs the checker against it with --repo. Run from the repository root:

    python3 -m unittest discover -s tools/tests

The scenarios (a)-(f) are the ones the C6 brief names: a worker branch editing
its own file passes; editing another task's file fails naming it; a worker
editing Cargo.lock fails; the integrator passes on the same diff; an unowned
file fails; the most specific glob wins. The rest cover the table validation
(--self-test: duplicate globs, unknown keys, unknown owners), the two
documented exceptions (the gate table for C6, the request log for every task),
the base handling and the file list (committed, worktree, untracked).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKER = REPO_ROOT / "tools" / "owners_check.py"
TMP_BASE = REPO_ROOT / "logs" / "tmp"

DEFAULT_OWNERS = """\
version = 1

[[own]]
glob = "src/mine.rs"
owner = "T1"
why = "test: T1's file"

[[own]]
glob = "src/other.rs"
owner = "T2"
why = "test: T2's file"

[[own]]
glob = "Cargo.lock"
owner = "integrator"
why = "test: an integrator-only file"

[[own]]
glob = "docs/followups.md"
owner = "integrator"
why = "test: the request log"

[[own]]
glob = "tools/owners.toml"
owner = "integrator"
why = "test: the table itself"

[[own]]
glob = "src/**"
owner = "T1"
why = "test: T1's area"

[[own]]
glob = "src/special.rs"
owner = "T2"
why = "test: T2's specific file inside T1's area"

[[own]]
glob = "docs/**"
owner = "T1"
why = "test: T1's docs area"

[[own]]
glob = "docs/*.md"
owner = "T2"
why = "test: T2's markdown, fewer wildcard characters than docs/**"
"""

PLAN_MD = """\
# test plan

## 6. Phase 1 task list (router port)

| id | task | owner | done when |
| --- | --- | --- | --- |
| T1 | first task | a model | done |
| T2 | second task | a model | done |

## 7. Guardrails

Nothing here; the section boundary is what ends the §6 scan.
"""


def run_git(repo, *args):
    proc = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True
    )
    if proc.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {proc.stderr}")
    return proc.stdout


def run_checker(repo, *args):
    return subprocess.run(
        [sys.executable, str(CHECKER), "--repo", str(repo), *args],
        capture_output=True,
        text=True,
    )


class OwnersCheckTest(unittest.TestCase):
    def setUp(self):
        os.makedirs(TMP_BASE, exist_ok=True)
        self.repo = Path(tempfile.mkdtemp(prefix="owners-check-", dir=TMP_BASE))
        run_git(self.repo, "init", "-b", "main")
        run_git(self.repo, "config", "user.name", "owners-test")
        run_git(self.repo, "config", "user.email", "owners-test@example.invalid")
        self.write("tools/owners.toml", DEFAULT_OWNERS)
        self.write("docs/plan.md", PLAN_MD)
        self.write("src/mine.rs", "// mine\n")
        self.write("src/other.rs", "// other\n")
        self.write("src/normal.rs", "// normal\n")
        self.write("src/special.rs", "// special\n")
        self.write("docs/readme.md", "# docs\n")
        self.write("Cargo.lock", "# lock\n")
        run_git(self.repo, "add", "-A")
        run_git(self.repo, "commit", "-m", "base")
        run_git(self.repo, "checkout", "-q", "-b", "p1/T1")

    def tearDown(self):
        shutil.rmtree(self.repo, ignore_errors=True)

    def write(self, rel, content):
        path = self.repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def append(self, rel, content):
        with open(self.repo / rel, "a", encoding="utf-8") as fh:
            fh.write(content)

    def commit_all(self, msg="change"):
        run_git(self.repo, "add", "-A")
        run_git(self.repo, "commit", "-m", msg)

    # (a) a worker branch editing its own file passes -----------------------
    def test_worker_branch_editing_its_own_file_passes(self):
        self.write("src/mine.rs", "// changed by T1\n")
        self.commit_all()
        rc = run_checker(self.repo, "--task", "T1")
        self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
        self.assertIn("PASS", rc.stdout)

    def test_uncommitted_and_untracked_owned_files_pass(self):
        self.write("src/mine.rs", "// uncommitted worktree edit\n")
        self.write("src/new.rs", "// untracked, inside T1's area\n")
        rc = run_checker(self.repo, "--task", "T1")
        self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)

    # (b) editing another task's file fails naming it -----------------------
    def test_editing_another_task_s_file_fails_naming_it(self):
        self.write("src/other.rs", "// stolen by T1\n")
        self.commit_all()
        rc = run_checker(self.repo, "--task", "T1")
        self.assertEqual(rc.returncode, 1)
        self.assertIn("src/other.rs", rc.stdout)
        self.assertIn("T2", rc.stdout)

    # (c) a worker editing Cargo.lock fails ---------------------------------
    def test_worker_editing_cargo_lock_fails(self):
        self.write("Cargo.lock", "# stolen\n")
        self.commit_all()
        rc = run_checker(self.repo, "--task", "T1")
        self.assertEqual(rc.returncode, 1)
        self.assertIn("Cargo.lock", rc.stdout)
        self.assertIn("integrator", rc.stdout)

    # (d) the integrator passes on the same diff ----------------------------
    def test_integrator_passes_on_the_same_diff(self):
        self.write("Cargo.lock", "# touched\n")
        self.write("src/other.rs", "// touched\n")
        self.write("src/mine.rs", "// touched\n")
        self.commit_all()
        rc = run_checker(self.repo, "--task", "integrator")
        self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)

    # (e) an unowned file fails ---------------------------------------------
    def test_unowned_file_fails(self):
        self.write("scratch/notes.txt", "untracked and unowned\n")
        rc = run_checker(self.repo, "--task", "T1")
        self.assertEqual(rc.returncode, 1)
        self.assertIn("unowned file", rc.stdout)
        self.assertIn("add an owners.toml entry", rc.stdout)
        self.assertIn("scratch/notes.txt", rc.stdout)

    def test_bytecode_caches_are_skipped(self):
        # compiled artifacts are not source: the gate never checks them, even
        # though they are untracked and not ignored (the repo's .gitignore has
        # no __pycache__ entry; the durable fix is one the integrator lands).
        # Without the skip these three .pyc paths would be "unowned file".
        self.write("tools/__pycache__/stale.pyc", "compiled\n")
        self.write("stray.pyc", "compiled\n")
        self.write("src/mine.rs", "// a real change\n")
        self.commit_all()
        rc = run_checker(self.repo, "--task", "T1")
        self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
        self.assertNotIn("stale.pyc", rc.stdout)
        self.assertNotIn("stray.pyc", rc.stdout)

    # (f) most-specific glob wins -------------------------------------------
    def test_most_specific_glob_wins(self):
        # each scenario is checked with --base at the commit before it, so the
        # diff holds exactly the file under test (the default base would
        # accumulate every earlier commit of the branch).
        base = run_git(self.repo, "rev-parse", "HEAD").strip()
        # a literal file beats the area glob: src/special.rs is T2's
        self.write("src/special.rs", "// T2 edits its own\n")
        self.commit_all()
        specific = run_git(self.repo, "rev-parse", "HEAD").strip()
        self.assertEqual(
            run_checker(self.repo, "--task", "T2", "--base", base).returncode, 0
        )
        rc = run_checker(self.repo, "--task", "T1", "--base", base)
        self.assertEqual(rc.returncode, 1)
        self.assertIn("src/special.rs", rc.stdout)
        self.assertIn("T2", rc.stdout)
        # the area glob still owns the rest of its area
        self.write("src/normal.rs", "// T1 edits its own\n")
        self.commit_all()
        self.assertEqual(
            run_checker(self.repo, "--task", "T1", "--base", specific).returncode, 0
        )
        # fewer wildcard characters beats a '**' area: docs/*.md (T2) over
        # docs/** (T1)
        area = run_git(self.repo, "rev-parse", "HEAD").strip()
        self.write("docs/readme.md", "# T2 edits markdown\n")
        self.commit_all()
        self.assertEqual(
            run_checker(self.repo, "--task", "T2", "--base", area).returncode, 0
        )
        rc = run_checker(self.repo, "--task", "T1", "--base", area)
        self.assertEqual(rc.returncode, 1)
        self.assertIn("docs/readme.md", rc.stdout)

    # table validation ------------------------------------------------------
    def test_duplicate_glob_is_an_error(self):
        self.append(
            "tools/owners.toml",
            '\n[[own]]\nglob = "src/mine.rs"\nowner = "T2"\nwhy = "test: duplicate"\n',
        )
        rc = run_checker(self.repo, "--task", "T1")
        self.assertEqual(rc.returncode, 1)
        self.assertIn("duplicate", rc.stdout)
        rc = run_checker(self.repo, "--self-test")
        self.assertEqual(rc.returncode, 1)
        self.assertIn("duplicate", rc.stdout)

    def test_ambiguous_equal_specificity_is_an_error(self):
        self.write(
            "tools/owners.toml",
            'version = 1\n\n'
            '[[own]]\nglob = "a/*"\nowner = "T1"\nwhy = "test: ties with a/?"\n\n'
            '[[own]]\nglob = "a/?"\nowner = "T2"\nwhy = "test: ties with a/*"\n',
        )
        self.write("a/x", "tie\n")
        self.commit_all()
        rc = run_checker(self.repo, "--task", "T1")
        self.assertEqual(rc.returncode, 1)
        self.assertIn("ambiguous", rc.stdout)

    def test_self_test_passes_on_a_good_table(self):
        rc = run_checker(self.repo, "--self-test")
        self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
        self.assertIn("PASS", rc.stdout)

    def test_self_test_rejects_an_unknown_owner(self):
        self.write(
            "tools/owners.toml",
            DEFAULT_OWNERS.replace('owner = "T1"', 'owner = "T9"', 1),
        )
        rc = run_checker(self.repo, "--self-test")
        self.assertEqual(rc.returncode, 1)
        self.assertIn("T9", rc.stdout)

    def test_self_test_rejects_an_unknown_key(self):
        self.append(
            "tools/owners.toml",
            '\n[[own]]\nglob = "z.txt"\nowner = "T1"\nwhy = "test"\nnotes = "nope"\n',
        )
        rc = run_checker(self.repo, "--self-test")
        self.assertEqual(rc.returncode, 1)
        self.assertIn("unknown key", rc.stdout)

    # the two documented exceptions -----------------------------------------
    def test_owners_table_is_integrator_only_except_c6(self):
        self.append("tools/owners.toml", "# touched by the test\n")
        rc = run_checker(self.repo, "--task", "T1")
        self.assertEqual(rc.returncode, 1)
        self.assertIn("tools/owners.toml", rc.stdout)
        self.assertIn("integrator", rc.stdout)
        self.assertEqual(run_checker(self.repo, "--task", "C6").returncode, 0)
        self.assertEqual(run_checker(self.repo, "--task", "integrator").returncode, 0)

    def test_followups_is_open_to_every_task(self):
        self.write("docs/followups.md", "- a request from T1\n")
        rc = run_checker(self.repo, "--task", "T1")
        self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)

    # base handling ---------------------------------------------------------
    def test_invalid_base_fails(self):
        self.write("src/other.rs", "// stolen\n")
        self.commit_all()
        rc = run_checker(self.repo, "--task", "T1", "--base", "nosuchrev")
        self.assertEqual(rc.returncode, 1)
        self.assertIn("nosuchrev", rc.stdout + rc.stderr)

    def test_base_flag_is_used_verbatim(self):
        run_git(self.repo, "checkout", "-q", "main")
        self.write("src/other.rs", "// main changed it\n")
        self.commit_all("main change")
        other_rev = run_git(self.repo, "rev-parse", "HEAD").strip()
        run_git(self.repo, "checkout", "-q", "p1/T1")
        self.write("src/mine.rs", "// T1 work\n")
        self.commit_all("T1 work")
        # default base: merge-base(main, HEAD) is the original base commit, so
        # main's change to other.rs is NOT in this branch's diff
        self.assertEqual(run_checker(self.repo, "--task", "T1").returncode, 0)
        # --base at main's tip puts other.rs in the diff: T1 does not own it
        rc = run_checker(self.repo, "--task", "T1", "--base", other_rev)
        self.assertEqual(rc.returncode, 1)
        self.assertIn("src/other.rs", rc.stdout)

    def test_no_integration_branch_fails_with_a_hint(self):
        repo2 = Path(tempfile.mkdtemp(prefix="owners-nobase-", dir=TMP_BASE))
        try:
            run_git(repo2, "init", "-b", "trunk")  # neither main nor phase1
            run_git(repo2, "config", "user.name", "owners-test")
            run_git(repo2, "config", "user.email", "owners-test@example.invalid")
            (repo2 / "tools").mkdir()
            shutil.copy(
                self.repo / "tools" / "owners.toml", repo2 / "tools" / "owners.toml"
            )
            (repo2 / "f.txt").write_text("x\n")
            run_git(repo2, "add", "-A")
            run_git(repo2, "commit", "-m", "base")
            rc = run_checker(repo2, "--task", "T1")
            self.assertEqual(rc.returncode, 1)
            self.assertIn("--base", rc.stdout)
        finally:
            shutil.rmtree(repo2, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
