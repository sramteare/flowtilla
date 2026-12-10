"""Tests for tools/drift/drift.py (DL1, docs/cutover/drift.md).

Every test builds a throwaway git repository under logs/tmp/ (never /tmp) with a
base commit and one commit per fixture at fixed author dates, then runs the tool
as a subprocess against it with --ref-repo. Run from the repository root:

    python3 -m unittest discover -s tools/drift -p test_drift.py -v

The scenarios are (a)-(i) of the DL1 brief: `list` prints the tracked commits
newest first under the table header; `list --other` prints the serve/ commits
that touch no tracked path and have files outside serve/tests/ and serve/web/;
`check` exits 0 when the log names every tracked commit by a hash prefix of at
least seven characters, exits 1 with a `missing:` line for the ones it does not
name; an unknown REV exits 2; the tool never writes into the reference repo; and
a merge commit is not listed while the side commit it brings in is.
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
DRIFT = REPO_ROOT / "tools" / "drift" / "drift.py"
TMP_BASE = REPO_ROOT / "logs" / "tmp"

HEADER = ["commit", "date", "subject", "files"]
RULE = ["---", "---", "---", "---"]

# (label, author date, subject, files), in commit order, oldest first. The dates
# are fixed so the ordering and the date column of the tool are deterministic.
FIXTURES = (
    (
        "api_a",
        "2026-01-01T09:00:00+00:00",
        "api: add a",
        {"serve/api/a.py": "a = 1\n"},
    ),
    (
        "frontend",
        "2026-01-02T09:00:00+00:00",
        "frontend: tweak",
        {"serve/frontend.py": "x = 1\n"},
    ),
    (
        "models",
        "2026-01-03T09:00:00+00:00",
        "models: add m",
        {"serve/models/m.py": "m = 1\n"},
    ),
    (
        "handler",
        "2026-01-04T09:00:00+00:00",
        "handler: tweak",
        {"serve/handler.py": "h = 1\n"},
    ),
    (
        "web_only",
        "2026-01-05T09:00:00+00:00",
        "web: tweak",
        {"serve/web/x.js": "// x\n"},
    ),
    (
        "tests_only",
        "2026-01-06T09:00:00+00:00",
        "tests: add t",
        {"serve/tests/t.py": "t = 1\n"},
    ),
    (
        "readme",
        "2026-01-07T09:00:00+00:00",
        "docs: readme",
        {"README.md": "# ref\n\nrow\n"},
    ),
    (
        "api_tests",
        "2026-01-08T09:00:00+00:00",
        "api+tests: add b",
        {"serve/api/b.py": "b = 1\n", "serve/tests/t2.py": "t2 = 1\n"},
    ),
)

# The commits `list` (without --other) prints, newest first.
TRACKED = ("api_tests", "models", "frontend", "api_a")


def run_git(repo, *args, env=None):
    proc = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, env=env
    )
    if proc.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {proc.stderr}")
    return proc.stdout


def run_drift(*args):
    return subprocess.run(
        [sys.executable, str(DRIFT), *args], capture_output=True, text=True
    )


def table_rows(stdout):
    """The markdown table of a `list` run, as a list of cell lists."""
    lines = [ln for ln in stdout.splitlines() if ln.startswith("|")]
    return [
        [cell.strip() for cell in ln.strip().strip("|").split("|")] for ln in lines
    ]


class DriftTest(unittest.TestCase):
    def setUp(self):
        os.makedirs(TMP_BASE, exist_ok=True)
        self.repo = Path(tempfile.mkdtemp(prefix="drift-ref-", dir=TMP_BASE))
        self.scratch = Path(tempfile.mkdtemp(prefix="drift-scratch-", dir=TMP_BASE))
        run_git(self.repo, "init", "-q", "-b", "main")
        run_git(self.repo, "config", "user.name", "t")
        run_git(self.repo, "config", "user.email", "t@example.invalid")
        self.commits = {}
        self.write("README.md", "# ref\n")
        run_git(self.repo, "add", "-A")
        run_git(self.repo, "commit", "-q", "-m", "base")
        self.base = run_git(self.repo, "rev-parse", "HEAD").strip()
        for label, date, subject, files in FIXTURES:
            self.commit(label, date, subject, files)

    def tearDown(self):
        shutil.rmtree(self.repo, ignore_errors=True)
        shutil.rmtree(self.scratch, ignore_errors=True)

    def write(self, rel, content):
        path = self.repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def commit(self, label, date, subject, files):
        for rel, content in files.items():
            self.write(rel, content)
        env = dict(os.environ)
        env.update(
            {
                "GIT_AUTHOR_NAME": "t",
                "GIT_AUTHOR_EMAIL": "t@example.invalid",
                "GIT_AUTHOR_DATE": date,
                "GIT_COMMITTER_NAME": "t",
                "GIT_COMMITTER_EMAIL": "t@example.invalid",
                "GIT_COMMITTER_DATE": date,
            }
        )
        run_git(self.repo, "add", "-A")
        run_git(self.repo, "commit", "-q", "-m", subject, env=env)
        self.commits[label] = run_git(self.repo, "rev-parse", "HEAD").strip()

    def log_path(self, text, name="drift-log.md"):
        path = self.scratch / name
        path.write_text(text, encoding="utf-8")
        return path

    def run_list(self, *extra):
        return run_drift(
            "list",
            "--ref-repo",
            str(self.repo),
            "--from",
            self.base,
            "--to",
            "HEAD",
            *extra,
        )

    def run_check(self, log, *extra):
        return run_drift(
            "check",
            "--ref-repo",
            str(self.repo),
            "--from",
            self.base,
            "--to",
            "HEAD",
            "--log",
            str(log),
            *extra,
        )

    def missing_lines(self, proc):
        return [ln for ln in proc.stdout.splitlines() if ln.startswith("missing:")]

    # (a) list prints the four tracked commits, newest first ------------------
    def test_list_prints_the_tracked_commits_newest_first(self):
        proc = self.run_list()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        rows = table_rows(proc.stdout)
        self.assertEqual(rows[:2], [HEADER, RULE])
        self.assertEqual(
            rows[2:],
            [
                [
                    self.commits["api_tests"][:9],
                    "2026-01-08",
                    "api+tests: add b",
                    "serve/api/b.py",
                ],
                [
                    self.commits["models"][:9],
                    "2026-01-03",
                    "models: add m",
                    "serve/models/m.py",
                ],
                [
                    self.commits["frontend"][:9],
                    "2026-01-02",
                    "frontend: tweak",
                    "serve/frontend.py",
                ],
                [self.commits["api_a"][:9], "2026-01-01", "api: add a", "serve/api/a.py"],
            ],
        )
        self.assertNotIn("t@example.invalid", proc.stdout)

    # (a2) a subject containing a pipe is escaped in the table ----------------
    def test_a_subject_with_a_pipe_is_escaped_in_the_table(self):
        self.commit(
            "pipe",
            "2026-01-10T09:00:00+00:00",
            "api: a | b",
            {"serve/api/p.py": "p = 1\n"},
        )
        proc = self.run_list()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        short = self.commits["pipe"][:9]
        lines = [
            ln for ln in proc.stdout.splitlines() if ln.startswith(f"| {short} ")
        ]
        self.assertEqual(len(lines), 1)
        self.assertEqual(
            lines[0], f"| {short} | 2026-01-10 | api: a \\| b | serve/api/p.py |"
        )

    # (b) list --other prints the untracked serve/ commit ---------------------
    def test_list_other_prints_only_the_untracked_serve_commit(self):
        proc = self.run_list("--other")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        rows = table_rows(proc.stdout)
        self.assertEqual(rows[:2], [HEADER, RULE])
        self.assertEqual(
            rows[2:],
            [
                [
                    self.commits["handler"][:9],
                    "2026-01-04",
                    "handler: tweak",
                    "serve/handler.py",
                ]
            ],
        )

    # (c) check passes when every tracked commit is named ---------------------
    def test_check_passes_when_the_log_names_every_tracked_commit(self):
        log = self.log_path(
            "\n".join(self.commits[label][:9] for label in TRACKED) + "\n"
        )
        proc = self.run_check(log)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(self.missing_lines(proc), [])

    # (d) check fails and names the commit the log leaves out -----------------
    def test_check_fails_on_the_one_commit_the_log_leaves_out(self):
        named = [label for label in TRACKED if label != "models"]
        log = self.log_path(
            "\n".join(self.commits[label][:9] for label in named) + "\n"
        )
        proc = self.run_check(log)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertEqual(
            self.missing_lines(proc),
            [f"missing: {self.commits['models'][:9]} 2026-01-03 models: add m"],
        )

    # (e) a 6-char prefix does not count, a 7-char prefix does ----------------
    def test_check_needs_at_least_seven_hash_characters(self):
        short = self.log_path(
            " ".join(self.commits[label][:6] for label in TRACKED) + "\n", "six.md"
        )
        proc = self.run_check(short)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertEqual(len(self.missing_lines(proc)), 4)

        long = self.log_path(
            " ".join(self.commits[label][:7] for label in TRACKED) + "\n", "seven.md"
        )
        proc = self.run_check(long)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(self.missing_lines(proc), [])

    # (f) a hash that is not a prefix does not count --------------------------
    def test_check_ignores_a_hash_that_is_not_a_prefix(self):
        wrong = self.commits["frontend"][:9]
        wrong = wrong[:-1] + ("0" if wrong[-1] != "0" else "1")
        tokens = [
            wrong if label == "frontend" else self.commits[label][:9]
            for label in TRACKED
        ]
        log = self.log_path("\n".join(tokens) + "\n")
        proc = self.run_check(log)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertEqual(
            self.missing_lines(proc),
            [f"missing: {self.commits['frontend'][:9]} 2026-01-02 frontend: tweak"],
        )

    # (f2) a hash inside the full hash, but not at its start, does not count --
    def test_check_ignores_a_hash_that_is_not_at_the_start(self):
        inside = self.commits["frontend"][3:12]
        tokens = [
            inside if label == "frontend" else self.commits[label][:9]
            for label in TRACKED
        ]
        log = self.log_path("\n".join(tokens) + "\n")
        proc = self.run_check(log)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertEqual(
            self.missing_lines(proc),
            [f"missing: {self.commits['frontend'][:9]} 2026-01-02 frontend: tweak"],
        )

    # (g) an unknown --to REV exits 2 -----------------------------------------
    def test_unknown_rev_exits_two(self):
        listed = run_drift(
            "list",
            "--ref-repo",
            str(self.repo),
            "--from",
            self.base,
            "--to",
            "no-such-rev",
        )
        self.assertEqual(listed.returncode, 2, listed.stdout + listed.stderr)
        self.assertTrue(listed.stderr.strip())

        log = self.log_path("nothing here\n")
        checked = run_drift(
            "check",
            "--ref-repo",
            str(self.repo),
            "--from",
            self.base,
            "--to",
            "no-such-rev",
            "--log",
            str(log),
        )
        self.assertEqual(checked.returncode, 2, checked.stdout + checked.stderr)
        self.assertTrue(checked.stderr.strip())

    def test_missing_ref_repo_exits_two(self):
        proc = run_drift(
            "list",
            "--ref-repo",
            str(self.scratch / "no-such-repo"),
            "--from",
            self.base,
            "--to",
            "HEAD",
        )
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertTrue(proc.stderr.strip())

    # (h) the tool never writes into the reference repo -----------------------
    def test_the_tool_never_writes_into_the_ref_repo(self):
        head_before = run_git(self.repo, "rev-parse", "HEAD").strip()
        listed = self.run_list()
        self.assertEqual(listed.returncode, 0, listed.stdout + listed.stderr)
        log = self.log_path(
            "\n".join(self.commits[label][:9] for label in TRACKED) + "\n"
        )
        checked = self.run_check(log)
        self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
        self.assertEqual(run_git(self.repo, "status", "--porcelain").strip(), "")
        self.assertEqual(
            run_git(self.repo, "rev-parse", "HEAD").strip(), head_before
        )

    # (i) a merge commit is not listed, its side commit is --------------------
    def test_a_merge_commit_is_not_listed_but_its_side_commit_is(self):
        run_git(self.repo, "checkout", "-q", "-b", "side")
        self.commit(
            "side",
            "2026-01-09T09:00:00+00:00",
            "api: add c",
            {"serve/api/c.py": "c = 1\n"},
        )
        side = self.commits["side"]
        run_git(self.repo, "checkout", "-q", "main")
        run_git(self.repo, "merge", "--no-ff", "-m", "merge side", "side")
        merge = run_git(self.repo, "rev-parse", "HEAD").strip()

        proc = self.run_list()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        listed = [row[0] for row in table_rows(proc.stdout)[2:]]
        self.assertIn(side[:9], listed)
        self.assertNotIn(merge[:9], listed)


if __name__ == "__main__":
    unittest.main()