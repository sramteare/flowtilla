"""Tests for tools/cite_check.py (EU9 step C: the citation rule).

Every test builds a throwaway git repository under logs/tmp/ (never /tmp)
and runs the checker as a subprocess against it. Run from the repository
root:

    python3 -m unittest discover -s tools/tests -p 'test_cite_check.py'

The scenarios are the ones the brief names: each line-number shape is
flagged, the same line with a ``serve/x.py::Symbol`` for that file passes,
a file-only mention passes, an unchanged old citation (context line)
passes, an untracked new .rs file is flagged, a non-.rs file is ignored,
and no resolvable base exits 2. The rest pin the base handling
(--base / $CITE_BASE / default order), staged, committed and removed
lines, .rs files outside crates/, and the check.sh ``cite`` step.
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
CHECKER = REPO_ROOT / "tools" / "cite_check.py"
CHECK_SH = REPO_ROOT / "tools" / "check.sh"
TMP_BASE = REPO_ROOT / "logs" / "tmp"

LIB = "crates/example/src/lib.rs"
OTHER = "crates/example/src/b.rs"


def run_git(repo, *args):
    proc = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True
    )
    if proc.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {proc.stderr}")
    return proc.stdout


def run_checker(repo, *args, env_extra=None):
    child_env = dict(os.environ)
    child_env.pop("CITE_BASE", None)
    child_env.pop("CITE_SERVE_LIST", None)
    if env_extra:
        child_env.update(env_extra)
    return subprocess.run(
        [sys.executable, str(CHECKER), *args],
        capture_output=True,
        text=True,
        cwd=str(repo),
        env=child_env,
    )


class CiteCheckTest(unittest.TestCase):
    def setUp(self):
        os.makedirs(TMP_BASE, exist_ok=True)
        self.repo = Path(tempfile.mkdtemp(prefix="cite-check-", dir=TMP_BASE))
        run_git(self.repo, "init", "-q", "-b", "main")
        run_git(self.repo, "config", "user.name", "cite-test")
        run_git(self.repo, "config", "user.email", "cite-test@example.invalid")
        self.write(LIB, "// baseline\n")
        run_git(self.repo, "add", "-A")
        run_git(self.repo, "commit", "-q", "-m", "base")
        self.base_rev = run_git(self.repo, "rev-parse", "HEAD").strip()
        run_git(self.repo, "checkout", "-q", "-b", "work")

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
        run_git(self.repo, "commit", "-q", "-m", msg)

    def check(self, *args, **kw):
        return run_checker(self.repo, "--base", self.base_rev, *args, **kw)

    def assert_flagged(self, rc, serve_path="serve/router.py"):
        self.assertEqual(rc.returncode, 1, rc.stdout + rc.stderr)
        self.assertIn(f"{LIB}:2:", rc.stdout)
        self.assertIn(f"cite {serve_path}::Symbol, not line numbers", rc.stdout)

    def assert_passes(self, rc):
        self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)

    def serve_list_env(self, paths, name="serve-list.txt"):
        """Small committed-list stand-in via $CITE_SERVE_LIST."""
        self.write(name, "\n".join(paths) + "\n")
        return {"CITE_SERVE_LIST": str(self.repo / name)}

    def assert_bare_flagged(self, rc, serve_path="serve/x.py"):
        self.assertEqual(rc.returncode, 1, rc.stdout + rc.stderr)
        self.assertIn(f"{LIB}:2:", rc.stdout)
        self.assertIn(f"cite {serve_path}::Symbol, not line numbers", rc.stdout)

    def _land_bare_citation_on_main(self, line="// see x.py:12\n"):
        run_git(self.repo, "checkout", "-q", "main")
        self.write(LIB, line + "// baseline\n")
        self.commit_all("old bare citation on main")
        run_git(self.repo, "checkout", "-q", "-b", "bare-work", "main")
        self.base_rev = run_git(self.repo, "rev-parse", "HEAD").strip()

    def make_basalt_ref(self, rels):
        basalt = Path(tempfile.mkdtemp(prefix="cite-basalt-", dir=TMP_BASE))
        self.addCleanup(lambda: shutil.rmtree(basalt, ignore_errors=True))
        for rel in rels:
            path = basalt / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# basalt stub\n")
        return basalt

    # line-number shapes: each is flagged --------------------------------
    def test_line_number_shapes_are_flagged(self):
        shapes = [
            ("// see serve/router.py:123\n", "serve/router.py"),
            ("// see serve/router.py:123-140\n", "serve/router.py"),
            ("// see `serve/router.py` 123-140\n", "serve/router.py"),
            ("// see serve/router.py 123\n", "serve/router.py"),
            ("// see serve/router.py 12-30\n", "serve/router.py"),
            ("// see `serve/router.py`, lines 12-30\n", "serve/router.py"),
            ("// see serve/router.py lines 12-30\n", "serve/router.py"),
            ("// see serve/router.py L123\n", "serve/router.py"),
            ("// see `serve/router.py` L123-L140\n", "serve/router.py"),
            ("// (basalt @ 0db0a4faa `serve/handler.py` 1591-1610 `_anthropic`)\n",
             "serve/handler.py"),
            ("// see `serve/service.py` 12-30)\n", "serve/service.py"),
            ("// see `serve/server.py`:440-509 @\n", "serve/server.py"),
            ("// see `serve/router.py`:123\n", "serve/router.py"),
        ]
        for shape, serve_path in shapes:
            with self.subTest(shape=shape.strip()):
                self.write(LIB, "// baseline\n" + shape)
                self.assert_flagged(self.check(), serve_path)

    # ::Symbol for the same file exempts ----------------------------------
    def test_symbol_form_passes(self):
        for line in (
            "// see serve/router.py::route\n",
            "// see serve/router.py::Router.route\n",
            "// see `serve/router.py::_session_id` (L175-L182)\n",
            "// see serve/router.py:123 with serve/router.py::route\n",
        ):
            with self.subTest(line=line.strip()):
                self.write(LIB, "// baseline\n" + line)
                self.assert_passes(self.check())

    def test_symbol_for_other_file_does_not_exempt(self):
        self.write(
            LIB,
            "// baseline\n// see serve/router.py:123 and serve/handler.py::_foo\n",
        )
        rc = self.check()
        self.assertEqual(rc.returncode, 1, rc.stdout + rc.stderr)
        self.assertIn("serve/router.py::Symbol", rc.stdout)
        self.assertNotIn("serve/handler.py::Symbol", rc.stdout)

    # file-only / no number right after the file token --------------------
    def test_file_only_mention_passes(self):
        self.write(LIB, "// baseline\n// see `serve/router.py` only\n")
        self.assert_passes(self.check())

    def test_number_not_right_after_file_token_passes(self):
        self.write(LIB, "// baseline\n// see serve/router.py and 42 other things\n")
        self.assert_passes(self.check())

    # unchanged old citation is context, not an added line ----------------
    def test_unchanged_old_citation_as_context_passes(self):
        # Land an old line-number citation on main first, then touch only
        # the next line on work: the citation stays a context line.
        run_git(self.repo, "checkout", "-q", "main")
        self.write(LIB, "// see serve/router.py:123\n// baseline\n")
        self.commit_all("old citation on main")
        run_git(self.repo, "checkout", "-q", "-b", "work2", "main")
        self.base_rev = run_git(self.repo, "rev-parse", "HEAD").strip()
        self.append(LIB, "// a clean new line\n")
        self.assert_passes(self.check())

    def test_removed_old_citation_passes(self):
        run_git(self.repo, "checkout", "-q", "main")
        self.write(LIB, "// see serve/router.py:123\n// baseline\n")
        self.commit_all("old citation on main")
        run_git(self.repo, "checkout", "-q", "-b", "work3", "main")
        self.base_rev = run_git(self.repo, "rev-parse", "HEAD").strip()
        self.write(LIB, "// baseline\n")
        self.assert_passes(self.check())

    # committed / staged / unstaged added lines ---------------------------
    def test_committed_added_line_is_flagged(self):
        self.append(LIB, "// see serve/router.py:123\n")
        self.commit_all()
        self.assert_flagged(self.check())

    def test_staged_added_line_is_flagged(self):
        self.append(LIB, "// see serve/router.py:123\n")
        run_git(self.repo, "add", LIB)
        self.assert_flagged(self.check())

    # untracked files ------------------------------------------------------
    def test_untracked_new_rs_file_is_flagged(self):
        rel = "crates/example/src/new.rs"
        self.write(rel, "// see serve/router.py:123\n")
        rc = self.check()
        self.assertEqual(rc.returncode, 1, rc.stdout + rc.stderr)
        self.assertIn(f"{rel}:1:", rc.stdout)

    def test_untracked_non_rs_file_is_ignored(self):
        self.write("notes.txt", "// see serve/router.py:123\n")
        self.assert_passes(self.check())

    def test_rs_file_outside_crates_is_ignored(self):
        self.write("src/outside.rs", "// see serve/router.py:123\n")
        self.assert_passes(self.check())

    def test_changed_non_rs_file_is_ignored(self):
        self.write("README.md", "// see serve/router.py:123\n")
        self.commit_all()
        self.assert_passes(self.check())

    # clean diff ------------------------------------------------------------
    def test_clean_diff_exits_0_with_one_line_summary(self):
        rc = self.check()
        self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
        self.assertEqual(len(rc.stdout.splitlines()), 1, rc.stdout)

    def test_clean_added_line_exits_0(self):
        self.append(LIB, "// see serve/router.py::route\n")
        rc = self.check()
        self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
        self.assertEqual(len(rc.stdout.splitlines()), 1, rc.stdout)

    # base resolution --------------------------------------------------------
    def test_default_base_uses_main(self):
        self.append(LIB, "// see serve/router.py:123\n")
        rc = run_checker(self.repo)  # no --base, no CITE_BASE, main resolves
        self.assert_flagged(rc)

    def test_cite_base_env_is_used(self):
        self.append(LIB, "// see serve/router.py:123\n")
        rc = run_checker(self.repo, env_extra={"CITE_BASE": self.base_rev})
        self.assert_flagged(rc)

    def test_bogus_base_exits_2(self):
        rc = run_checker(self.repo, "--base", "nosuchrev")
        self.assertEqual(rc.returncode, 2, rc.stdout + rc.stderr)
        self.assertIn("nosuchrev", rc.stdout + rc.stderr)

    def test_no_base_resolves_exits_2(self):
        repo2 = Path(tempfile.mkdtemp(prefix="cite-nobase-", dir=TMP_BASE))
        try:
            run_git(repo2, "init", "-q", "-b", "trunk")
            run_git(repo2, "config", "user.name", "cite-test")
            run_git(repo2, "config", "user.email", "cite-test@example.invalid")
            (repo2 / "crates" / "x").mkdir(parents=True)
            (repo2 / "crates" / "x" / "a.rs").write_text("// baseline\n")
            run_git(repo2, "add", "-A")
            run_git(repo2, "commit", "-q", "-m", "base")
            rc = run_checker(repo2)
            self.assertEqual(rc.returncode, 2, rc.stdout + rc.stderr)
            self.assertIn("CITE_BASE", rc.stdout + rc.stderr)
        finally:
            shutil.rmtree(repo2, ignore_errors=True)

    # pure moves: a moved citation line is not touched ----------------------
    def _land_citation_on_main(self):
        run_git(self.repo, "checkout", "-q", "main")
        self.write(LIB, "// see serve/router.py:123\n// baseline\n")
        self.commit_all("old citation on main")
        run_git(self.repo, "checkout", "-q", "-b", "move-work", "main")
        self.base_rev = run_git(self.repo, "rev-parse", "HEAD").strip()

    def test_moved_citation_verbatim_passes(self):
        self._land_citation_on_main()
        self.write(LIB, "// baseline\n")
        self.write(OTHER, "// see serve/router.py:123\n")
        rc = self.check()
        self.assert_passes(rc)
        self.assertIn("1 moved", rc.stdout)

    def test_moved_citation_indentation_only_passes(self):
        self._land_citation_on_main()
        self.write(LIB, "// baseline\n")
        self.write(OTHER, "    // see serve/router.py:123\n")
        rc = self.check()
        self.assert_passes(rc)
        self.assertIn("1 moved", rc.stdout)

    def test_moved_and_edited_citation_is_flagged(self):
        self._land_citation_on_main()
        self.write(LIB, "// baseline\n")
        self.write(OTHER, "// see serve/router.py:124\n")
        rc = self.check()
        self.assertEqual(rc.returncode, 1, rc.stdout + rc.stderr)
        self.assertIn(f"{OTHER}:1:", rc.stdout)
        self.assertIn("cite serve/router.py::Symbol, not line numbers", rc.stdout)

    def test_moved_added_twice_removed_once_move_and_copy(self):
        # First added occurrence consumes the removed one (move); the
        # second is a copy of text still present in the base tree.
        self._land_citation_on_main()
        self.write(LIB, "// baseline\n")
        self.write(OTHER, "// see serve/router.py:123\n// see serve/router.py:123\n")
        rc = self.check()
        self.assert_passes(rc)
        self.assertIn("1 moved", rc.stdout)
        self.assertIn("1 copied", rc.stdout)

    # copies of base text: an existing line copied, not a new citation -----
    def test_copied_citation_into_new_file_passes(self):
        self._land_citation_on_main()
        self.write(OTHER, "    // see serve/router.py:123\n")
        rc = self.check()
        self.assert_passes(rc)
        self.assertIn("1 copied", rc.stdout)

    def test_copied_citation_pasted_three_times_passes(self):
        self._land_citation_on_main()
        self.write(OTHER, "// see serve/router.py:123\n" * 3)
        rc = self.check()
        self.assert_passes(rc)
        self.assertIn("3 copied", rc.stdout)

    def test_genuinely_new_citation_next_to_copies_is_flagged(self):
        self._land_citation_on_main()
        self.write(
            OTHER,
            "// see serve/router.py:123\n// see serve/router.py:999\n",
        )
        rc = self.check()
        self.assertEqual(rc.returncode, 1, rc.stdout + rc.stderr)
        self.assertEqual(rc.stdout.count("cite serve/router.py::Symbol"), 1, rc.stdout)
        self.assertIn(f"{OTHER}:2:", rc.stdout)

    def test_copy_of_text_only_in_non_crates_file_is_flagged(self):
        run_git(self.repo, "checkout", "-q", "main")
        self.write("src/outside.rs", "// see serve/router.py:123\n")
        self.commit_all("citation only outside crates")
        run_git(self.repo, "checkout", "-q", "-b", "copy-work", "main")
        self.base_rev = run_git(self.repo, "rev-parse", "HEAD").strip()
        self.write(OTHER, "// see serve/router.py:123\n")
        rc = self.check()
        self.assertEqual(rc.returncode, 1, rc.stdout + rc.stderr)
        self.assertIn(f"{OTHER}:1:", rc.stdout)

    def test_range_copy_from_range_start_passes(self):
        self.append(LIB, "// see serve/router.py:123\n")
        self.commit_all("bad citation")
        bad_rev = run_git(self.repo, "rev-parse", "HEAD").strip()
        self.write(OTHER, "// see serve/router.py:123\n")
        self.commit_all("copy")
        copy_rev = run_git(self.repo, "rev-parse", "HEAD").strip()
        rc = run_checker(self.repo, "--range", f"{bad_rev}..{copy_rev}")
        self.assert_passes(rc)
        self.assertIn("1 copied", rc.stdout)

    # --range: exactly that commit range --------------------------------------
    def test_range_checks_only_that_range(self):
        # Commit 1 adds a bad citation; commit 2 adds only a clean line.
        self.append(LIB, "// see serve/router.py:123\n")
        self.commit_all("bad citation")
        bad_rev = run_git(self.repo, "rev-parse", "HEAD").strip()
        self.append(LIB, "// clean\n")
        self.commit_all("clean")
        clean_rev = run_git(self.repo, "rev-parse", "HEAD").strip()
        rc = run_checker(self.repo, "--range", f"{self.base_rev}..{bad_rev}")
        self.assertEqual(rc.returncode, 1, rc.stdout + rc.stderr)
        self.assertIn("cite serve/router.py::Symbol", rc.stdout)
        rc = run_checker(self.repo, "--range", f"{bad_rev}..{clean_rev}")
        self.assert_passes(rc)

    # bare <name>.py citations ------------------------------------------------
    def test_bare_colon_citation_is_flagged(self):
        env = self.serve_list_env(["serve/x.py"])
        self.write(LIB, "// baseline\n// see x.py:12\n")
        self.assert_bare_flagged(self.check(env_extra=env))

    def test_bare_backtick_range_is_flagged(self):
        env = self.serve_list_env(["serve/x.py"])
        self.write(LIB, "// baseline\n// `x.py` 12-30\n")
        self.assert_bare_flagged(self.check(env_extra=env))

    def test_bare_symbol_form_passes(self):
        env = self.serve_list_env(["serve/x.py"])
        self.write(LIB, "// baseline\n// x.py::Name (was x.py:12)\n")
        self.assert_passes(self.check(env_extra=env))

    def test_bare_symbol_for_other_name_does_not_exempt(self):
        env = self.serve_list_env(["serve/x.py", "serve/y.py"])
        self.write(LIB, "// baseline\n// y.py::Name, x.py:12\n")
        rc = self.check(env_extra=env)
        self.assert_bare_flagged(rc)
        self.assertNotIn("serve/y.py::Symbol", rc.stdout)

    def test_serve_symbol_exempts_bare_on_same_line(self):
        env = self.serve_list_env(["serve/x.py"])
        self.write(LIB, "// baseline\n// serve/x.py::Name, x.py 12\n")
        self.assert_passes(self.check(env_extra=env))

    def test_bare_name_not_in_list_passes(self):
        env = self.serve_list_env(["serve/x.py"])
        self.write(LIB, "// baseline\n// other.py:5\n")
        self.assert_passes(self.check(env_extra=env))

    def test_path_prefixed_or_suffixed_names_are_not_bare(self):
        env = self.serve_list_env(["serve/x.py"])
        for line in ("// tools/x.py:5\n", "// my_x.py:5\n", "// foo-x.py:5\n", "// foo\\x.py:5\n"):
            with self.subTest(line=line.strip()):
                self.write(LIB, "// baseline\n" + line)
                self.assert_passes(self.check(env_extra=env))

    def test_moved_bare_citation_passes(self):
        self._land_bare_citation_on_main()
        env = self.serve_list_env(["serve/x.py"])
        self.write(LIB, "// baseline\n// see x.py:12\n")
        rc = self.check(env_extra=env)
        self.assert_passes(rc)
        self.assertIn("1 moved", rc.stdout)

    def test_copied_bare_citation_passes(self):
        self._land_bare_citation_on_main()
        env = self.serve_list_env(["serve/x.py"])
        self.write(OTHER, "// see x.py:12\n")
        rc = self.check(env_extra=env)
        self.assert_passes(rc)
        self.assertIn("1 copied", rc.stdout)

    def test_ambiguous_bare_name_lists_both_paths(self):
        env = self.serve_list_env(["serve/x.py", "serve/engine/x.py"])
        self.write(LIB, "// baseline\n// see x.py:12\n")
        rc = self.check(env_extra=env)
        self.assertEqual(rc.returncode, 1, rc.stdout + rc.stderr)
        self.assertIn(f"{LIB}:2:", rc.stdout)
        self.assertIn(
            "cite serve/x.py::Symbol or serve/engine/x.py::Symbol, "
            "not line numbers",
            rc.stdout,
        )

    def test_check_serve_list_detects_stale_and_fresh(self):
        basalt = self.make_basalt_ref(["serve/x.py"])
        env = self.serve_list_env(["serve/x.py"])
        env["BASALT_REF"] = str(basalt)
        rc = run_checker(self.repo, "--check-serve-list", env_extra=env)
        self.assertEqual(rc.returncode, 1, rc.stdout + rc.stderr)
        self.assertIn("stale", rc.stdout + rc.stderr)
        rc = run_checker(self.repo, "--write-serve-list", env_extra=env)
        self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
        rc = run_checker(self.repo, "--check-serve-list", env_extra=env)
        self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
        self.assertIn("serve list OK", rc.stdout)

    def test_write_serve_list_skips_pycache_and_tests(self):
        basalt = self.make_basalt_ref(
            [
                "serve/x.py",
                "serve/engine/y.py",
                "serve/__pycache__/cached.py",
                "serve/engine/__pycache__/cached.py",
                "serve/tests/test_x.py",
                "serve/tests/nested/test_y.py",
            ]
        )
        env = self.serve_list_env(["serve/x.py"])
        env["BASALT_REF"] = str(basalt)
        rc = run_checker(self.repo, "--write-serve-list", env_extra=env)
        self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
        content = Path(env["CITE_SERVE_LIST"]).read_text(encoding="utf-8")
        self.assertIn("serve/x.py", content)
        self.assertIn("serve/engine/y.py", content)
        self.assertNotIn("__pycache__", content)
        self.assertNotIn("serve/tests/", content)

    # check.sh step -----------------------------------------------------------
    def test_check_sh_cite_step(self):
        # Copy check.sh + cite_check.py into a harness repo, like the
        # owners step test: check.sh roots itself at its own location.
        harness = Path(tempfile.mkdtemp(prefix="cite-checksh-", dir=TMP_BASE))
        try:
            run_git(harness, "init", "-q", "-b", "main")
            run_git(harness, "config", "user.name", "cite-test")
            run_git(harness, "config", "user.email", "cite-test@example.invalid")
            (harness / "tools").mkdir()
            (harness / "crates" / "x").mkdir(parents=True)
            shutil.copy(CHECK_SH, harness / "tools" / "check.sh")
            shutil.copy(CHECKER, harness / "tools" / "cite_check.py")
            (harness / ".gitignore").write_text("logs/\n")
            (harness / "crates" / "x" / "a.rs").write_text("// baseline\n")
            run_git(harness, "add", "-A")
            run_git(harness, "commit", "-q", "-m", "base")
            run_git(harness, "checkout", "-q", "-b", "work")
            (harness / "crates" / "x" / "a.rs").write_text(
                "// baseline\n// see serve/router.py:123\n"
            )
            rc = subprocess.run(
                ["bash", str(harness / "tools" / "check.sh"), "--only", "cite"],
                capture_output=True, text=True, cwd=str(harness),
            )
            self.assertEqual(rc.returncode, 1, rc.stdout + rc.stderr)
            self.assertIn("FAIL cite", rc.stdout)
            # Clean diff passes the same step.
            (harness / "crates" / "x" / "a.rs").write_text("// baseline\n")
            rc = subprocess.run(
                ["bash", str(harness / "tools" / "check.sh"), "--only", "cite"],
                capture_output=True, text=True, cwd=str(harness),
            )
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            self.assertIn("PASS cite", rc.stdout)
        finally:
            shutil.rmtree(harness, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
