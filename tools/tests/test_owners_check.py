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

Four more scenarios close the pre-PR gate review findings (each was verified
to slip on the previous code): a committed `git mv` shows both sides (D-H1),
`**` is a whole-segment wildcard (D-H2), the check.sh `owners` step resolves
a task from a branch suffix with a `-tail` and SKIPs (never PASSes) when no
task id exists (D-M3), and the diff check decides with the table at the merge
base, not the branch's own edited copy; `--task integrator` requires
FLOWTILLA_INTEGRATOR=1 (D-M4).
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
CHECK_SH = REPO_ROOT / "tools" / "check.sh"
TMP_BASE = REPO_ROOT / "logs" / "tmp"

# The D-H2 test unit-tests owners_check.compile_glob directly. Writing no
# __pycache__ into the real repo keeps the ownership gate's own diff clean.
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO_ROOT / "tools"))
import owners_check  # noqa: E402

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


def run_checker(repo, *args, env=None):
    child_env = dict(os.environ)
    child_env.pop("FLOWTILLA_INTEGRATOR", None)
    child_env.update(env or {})
    return subprocess.run(
        [sys.executable, str(CHECKER), "--repo", str(repo), *args],
        capture_output=True,
        text=True,
        env=child_env,
    )


def run_check_sh_owners_step(repo):
    """Run the check.sh `owners` step inside a throwaway repo (check.sh roots
    itself at its own location, so the copy in the scratch repo is the one
    under test). FLOWTILLA_TASK/FLOWTILLA_INTEGRATOR are never inherited."""
    child_env = dict(os.environ)
    child_env.pop("FLOWTILLA_TASK", None)
    child_env.pop("FLOWTILLA_INTEGRATOR", None)
    return subprocess.run(
        ["bash", str(repo / "tools" / "check.sh"), "--only", "owners"],
        capture_output=True,
        text=True,
        cwd=repo,
        env=child_env,
    )


def build_harness_repo(prefix):
    """A throwaway repo holding tools/check.sh, tools/owners_check.py and the
    DEFAULT_OWNERS table, committed on main - enough for the `owners` step."""
    repo = Path(tempfile.mkdtemp(prefix=prefix, dir=TMP_BASE))
    run_git(repo, "init", "-b", "main")
    run_git(repo, "config", "user.name", "owners-test")
    run_git(repo, "config", "user.email", "owners-test@example.invalid")
    (repo / "tools").mkdir()
    shutil.copy(CHECK_SH, repo / "tools" / "check.sh")
    shutil.copy(CHECKER, repo / "tools" / "owners_check.py")
    for rel, content in (
        # the real repo ignores logs/; without this the step's own
        # logs/check/owners.log would land in the diff as an unowned file.
        (".gitignore", "logs/\n"),
        ("tools/owners.toml", DEFAULT_OWNERS),
        ("docs/plan.md", PLAN_MD),
        ("src/mine.rs", "// mine\n"),
        ("src/other.rs", "// other\n"),
    ):
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    run_git(repo, "add", "-A")
    run_git(repo, "commit", "-m", "base")
    return repo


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
        rc = run_checker(
            self.repo, "--task", "integrator", env={"FLOWTILLA_INTEGRATOR": "1"}
        )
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
        # the table that decides ownership is the one at the base (D-M4), so
        # the ambiguous table is landed on main first; the branch then adds a
        # file whose ownership the ambiguous entries cannot decide.
        self.write(
            "tools/owners.toml",
            'version = 1\n\n'
            '[[own]]\nglob = "a/*"\nowner = "T1"\nwhy = "test: ties with a/?"\n\n'
            '[[own]]\nglob = "a/?"\nowner = "T2"\nwhy = "test: ties with a/*"\n',
        )
        run_git(self.repo, "checkout", "-q", "main")
        self.commit_all("ambiguous table on main")
        run_git(self.repo, "checkout", "-q", "-b", "p1/T1-amb")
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
        self.assertEqual(
            run_checker(
                self.repo, "--task", "integrator", env={"FLOWTILLA_INTEGRATOR": "1"}
            ).returncode,
            0,
        )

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

    # D-H1: a committed rename shows BOTH sides ------------------------------
    def test_committed_rename_checks_both_sides(self):
        # `git mv` another task's file into T1's own area and commit: with
        # rename detection (git's default) `git diff --name-only <base>`
        # lists only the destination, which T1 owns, so the deletion of T2's
        # file slips through. The gate must list changes with --no-renames.
        run_git(self.repo, "mv", "src/other.rs", "src/stolen.rs")
        self.commit_all("git mv T2's file into T1's area")
        rc = run_checker(self.repo, "--task", "T1")
        self.assertEqual(rc.returncode, 1, rc.stdout + rc.stderr)
        self.assertIn("src/other.rs", rc.stdout)
        self.assertIn("T2", rc.stdout)

    # D-H2: '**' is a whole-segment wildcard ---------------------------------
    def test_double_star_is_a_whole_segment_wildcard(self):
        # a trailing `x/**` must not match the sibling `x_extra.rs` or the
        # file `x.rs`, and a middle `a/**/b` must match `a/b` and `a/x/b` but
        # never `ax/b`.
        trailing = owners_check.compile_glob("crates/flowtilla-api/src/openai/**")
        self.assertTrue(trailing.match("crates/flowtilla-api/src/openai/chat.rs"))
        self.assertTrue(trailing.match("crates/flowtilla-api/src/openai/deep/chat.rs"))
        self.assertFalse(trailing.match("crates/flowtilla-api/src/openai_extra.rs"))
        self.assertFalse(trailing.match("crates/flowtilla-api/src/openai.rs"))
        middle = owners_check.compile_glob("a/**/b")
        self.assertTrue(middle.match("a/b"))
        self.assertTrue(middle.match("a/x/b"))
        self.assertTrue(middle.match("a/x/y/b"))
        self.assertFalse(middle.match("ax/b"))
        self.assertFalse(middle.match("a/b/c"))
        leading = owners_check.compile_glob("**/tests/x.rs")
        self.assertTrue(leading.match("tests/x.rs"))
        self.assertTrue(leading.match("crates/c/tests/x.rs"))
        self.assertFalse(leading.match("tests/y.rs"))
        self.assertTrue(owners_check.compile_glob("**").match("any/thing.rs"))

    # D-M3: the check.sh step resolves a task from the branch suffix ----------
    def test_check_sh_owners_step_suffix_and_skip_reporting(self):
        repo = build_harness_repo("owners-checksh-")
        try:
            # p1/T1-fix: the suffix is not exactly an owner but its first '-'
            # segment is (D-M3: `p1/a2-fix` used to skip the diff check).
            # Stolen file -> the step must FAIL.
            run_git(repo, "checkout", "-q", "-b", "p1/T1-fix")
            (repo / "src" / "other.rs").write_text("// stolen by T1-fix\n")
            run_git(repo, "add", "-A")
            run_git(repo, "commit", "-m", "steal T2's file on a -fix branch")
            rc = run_check_sh_owners_step(repo)
            self.assertEqual(rc.returncode, 1, rc.stdout + rc.stderr)
            self.assertIn("FAIL owners", rc.stdout)
            self.assertIn("src/other.rs", rc.stdout)
            # the same suffix shape editing its OWN file must PASS (the diff
            # check ran - a skip would print SKIP, not PASS).
            run_git(repo, "checkout", "-q", "-b", "p1/T1-r2", "main")
            (repo / "src" / "mine.rs").write_text("// T1-r2 work\n")
            run_git(repo, "add", "-A")
            run_git(repo, "commit", "-m", "own work on a -r2 branch")
            rc = run_check_sh_owners_step(repo)
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            self.assertIn("PASS owners", rc.stdout)
            # a branch suffix that IS a table role must not hand out the
            # integrator role (D-M4): no derivable task -> SKIP, never PASS.
            run_git(repo, "checkout", "-q", "-b", "p1/integrator", "main")
            (repo / "src" / "other.rs").write_text("// hidden behind a role name\n")
            run_git(repo, "add", "-A")
            run_git(repo, "commit", "-m", "branch named integrator")
            rc = run_check_sh_owners_step(repo)
            self.assertIn("SKIP owners", rc.stdout)
            self.assertNotIn("PASS owners", rc.stdout)
            # detached HEAD and a branch outside p1/ p2/ lane-*/ still SKIP,
            # and the summary shows SKIP (not PASS).
            run_git(repo, "checkout", "-q", "--detach", "main")
            rc = run_check_sh_owners_step(repo)
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            self.assertIn("SKIP owners", rc.stdout)
            self.assertNotIn("PASS owners", rc.stdout)
            run_git(repo, "checkout", "-q", "-b", "trunk", "main")
            rc = run_check_sh_owners_step(repo)
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            self.assertIn("SKIP owners", rc.stdout)
            self.assertNotIn("PASS owners", rc.stdout)
        finally:
            shutil.rmtree(repo, ignore_errors=True)

    # D-M4: the table that decides is the one at the merge base ----------------
    def test_diff_check_decides_with_the_base_table(self):
        # A worker rewrites the branch's own tools/owners.toml to grant itself
        # T2's file and the table itself, and commits. The decision table is
        # `git show <base>:tools/owners.toml`, so both files still FAIL.
        self.write(
            "tools/owners.toml",
            DEFAULT_OWNERS.replace(
                'glob = "src/other.rs"\nowner = "T2"',
                'glob = "src/other.rs"\nowner = "T1"',
            ).replace(
                'glob = "tools/owners.toml"\nowner = "integrator"',
                'glob = "tools/owners.toml"\nowner = "T1"',
            ),
        )
        self.write("src/other.rs", "// self-granted\n")
        self.commit_all("worker grants itself T2's file and the table")
        rc = run_checker(self.repo, "--task", "T1")
        self.assertEqual(rc.returncode, 1, rc.stdout + rc.stderr)
        self.assertIn("src/other.rs", rc.stdout)
        self.assertIn("tools/owners.toml", rc.stdout)
        # the task id is trusted only from an explicit human decision:
        # --task integrator needs FLOWTILLA_INTEGRATOR=1.
        rc = run_checker(self.repo, "--task", "integrator")
        self.assertEqual(rc.returncode, 1)
        self.assertIn("FLOWTILLA_INTEGRATOR", rc.stdout + rc.stderr)
        self.assertEqual(
            run_checker(
                self.repo, "--task", "integrator", env={"FLOWTILLA_INTEGRATOR": "1"}
            ).returncode,
            0,
        )


if __name__ == "__main__":
    unittest.main()
