#!/usr/bin/env python3
"""Tests for tools/engine_delta/engine_delta.py (EU1).

Everything runs from throwaway trees under logs/tmp/ (never /tmp, never the
real repo): a synthetic Basalt "tree" git repository holding an OLD commit and
a NEW commit tagged vNEW, and a throwaway --repo git repository for the golden
generators to write into. The tool itself is run as a subprocess, so the CLI,
its exit codes and its JSON report are all under test; the pure rules are
unit-tested directly.

Rows (one method each, the brief's list):
  - test_synthetic_pair: the main test. The synthetic tree splits
    serve/engine/process.py into process.py plus process_slots.py at NEW, so
    the wire class must be compared move-aware (per file, process_slots.py
    would look like a whole new file and every line of it a wire word). It
    also holds a pure variable rename in serve/engine/console.py (no wire
    words: "shared behaviour", not must-port), an unchanged move
    serve/engine/moved.py -> serve/engine/moved_too.py ("moved, no change"),
    a file whose only change is a docstring mentioning ENCM
    (serve/engine/doconly.py: shared with the note, never a task), two
    changed dialects (one served, one not), a changed shared file and a
    changed test file (ignored count). Asserted from the JSON report, plus
    exactly one "- [ ] TASK:" line in the Markdown, naming
    serve/engine/process_slots.py.
  - test_goldens: a throwaway --fixtures-dir with five generators: one that
    exits 0 (unchanged), one that prints "differs: x.json" and exits 1
    (changed), one that exits 3 (failed), one whose text holds no "--check"
    (not checkable) and one that writes a file into --repo (wrote files).
    Also asserts every generator sees BASALT_REF equal to the tree.
  - test_head_check_and_missing_tree: the tree checked out at OLD with the
    goldens not skipped exits 2 and names the new revision on stderr; a
    missing --tree directory exits 2.
  - test_wire_words: the wire-word extraction unit tests, plus the docstring
    row: a line inside a triple-quoted block is a doc line and carries no
    wire word, while a code line after the block closes still does.
  - test_real_basalt: opt-in, skipped unless $BASALT_REF is set; runs the tool
    on the real tree over 0db0a4faa..v0.10.0. It asserts serve/engine/
    process_slots.py is a must-port on its ":turn" handling (PMATCH is not
    required: those lines moved byte-identically), and that serve/engine/mock.py
    and serve/engine/slots.py are NOT must-port (their wire words were
    docstring-only).

Every assertion names the code it would catch: removing the wire-word check,
the ":word" rule, the move-aware comparison or the exit-1 handling turns a
row red (see the plant results in logs/report-eu1.md).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# No __pycache__ in the real repo: the ownership gate reads its own diff.
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL = REPO_ROOT / "tools" / "engine_delta" / "engine_delta.py"
SCRATCH = REPO_ROOT / "logs" / "tmp"

sys.path.insert(0, str(REPO_ROOT / "tools" / "engine_delta"))
import rules  # noqa: E402
import engine_delta  # noqa: E402
from unittest import mock  # noqa: E402


def run_git(repo, *args, check=True):
    """A read-only git command in repo, as a list of decoded lines."""
    proc = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True
    )
    if check and proc.returncode != 0:
        raise AssertionError(f"git {' '.join(args)}: {proc.stderr.strip()}")
    return proc.stdout


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


class WireWordsTest(unittest.TestCase):
    """Test 4: rules.wire_words on the brief's example lines and extras."""

    def test_brief_examples(self):
        cases = (
            ('if w.endswith(":turn"):', {":turn"}),
            ('self._send(f"PMATCH {handle}")', {"PMATCH"}),
            ('line = self._drain_control("PMATCH", born=born)', {"PMATCH"}),
            ("x = compute(a, b)", set()),
            ('log.info("loaded %s", name)', set()),
        )
        for line, expected in cases:
            with self.subTest(line=line):
                self.assertEqual(rules.wire_words(line), expected)

    def test_single_quoted_and_too_short(self):
        cases = (
            ("slot = 'XSLOT'", {"XSLOT"}),
            ("PMATCH = 3", set()),
            ('self._send("Ab")', set()),
            ('self._send("AB")', set()),
        )
        for line, expected in cases:
            with self.subTest(line=line):
                self.assertEqual(rules.wire_words(line), expected)

    def test_upper_case_outside_quotes_and_comments(self):
        # The word is outside every literal, and the only quote on the line is
        # an apostrophe in a comment: neither yields a wire word.
        self.assertEqual(rules.wire_words("# PMATCH the turn"), set())
        self.assertEqual(rules.wire_words("PMATCH"), set())

    def test_both_kinds_in_one_line(self):
        self.assertEqual(
            rules.wire_words('self._send(f"PMATCH {w}", tag=":turn")'),
            {"PMATCH", ":turn"},
        )

    def test_tokenizer_string_cases(self):
        # The cases the hand scanner got wrong, now read by Python's own
        # tokenizer: a comment is not a literal, a same-quote nested f-string
        # is, and an f-string format spec is not a ":word".
        cases = (
            ('x = 1  # uses "PMATCH" frames', set()),
            ('f"{d["PMATCH"]} {x}"', {"PMATCH"}),
            ('f"{n:d} items"', set()),
            ('msg = """ok \\" XMAP"""', {"XMAP"}),
            ('send("""XMAP""")', {"XMAP"}),
            ('x = 1; y = """doc"""; send("PMATCH")', {"PMATCH"}),
            ('if w.endswith(":turn"):', {":turn"}),
            ('self._send(f"PMATCH {handle}")', {"PMATCH"}),
            ("'XSLOT'", {"XSLOT"}),
            ("PMATCH = 3", set()),
        )
        for line, expected in cases:
            with self.subTest(line=line):
                self.assertEqual(rules.wire_words(line), expected)

    def test_docstring_is_prose_per_file(self):
        # A real docstring (the first statement of a module) is prose: its
        # words never count. A triple-quoted string that is data (an
        # assignment, an argument) is not a docstring: its words do. The PROTO
        # block spans lines 2-4, so PMATCH is attributed to the middle line.
        text = (
            '"""Module doc mentioning XMAP."""\n'
            'PROTO = """\n'
            'PMATCH\n'
            '"""\n'
            'send("""XMAP""")\n'
        )
        words_by_line, fallback = rules.file_wire_words(text)
        self.assertFalse(fallback)
        self.assertEqual(words_by_line.get(1, set()), set())
        self.assertEqual(words_by_line.get(3, set()), {"PMATCH"})
        self.assertEqual(words_by_line.get(5, set()), {"XMAP"})

    def test_class_and_func_docstrings_are_prose(self):
        # The first statement of a class and of a def are docstrings too.
        text = (
            'class C:\n'
            '    """Class doc with XMAP."""\n'
            '    def m(self):\n'
            '        """Method doc with PMATCH."""\n'
            '        return self._send(":turn")\n'
        )
        words_by_line, fallback = rules.file_wire_words(text)
        self.assertFalse(fallback)
        self.assertEqual(words_by_line.get(2, set()), set())
        self.assertEqual(words_by_line.get(4, set()), set())
        self.assertEqual(words_by_line.get(5, set()), {":turn"})

    def test_fallback_when_the_file_is_not_python(self):
        # Not valid Python: tokenize/ast fail and the hand scanner is used,
        # so the file is reported as scanned without the tokenizer.
        text = 'def broken(:\n    send("PMATCH")\n'
        words_by_line, fallback = rules.file_wire_words(text)
        self.assertTrue(fallback)
        self.assertEqual(words_by_line.get(2, set()), {"PMATCH"})

    def test_classify_and_dialect_name(self):
        self.assertEqual(rules.classify("serve/engine/process.py"), "wire")
        self.assertEqual(rules.classify("serve/tests/test_x.py"), "ignored")
        self.assertEqual(rules.classify("serve/web/app.js"), "ignored")
        self.assertEqual(rules.classify("serve/models/__init__.py"), "shared")
        self.assertEqual(rules.classify("serve/models/qwen4.py"), "dialect")
        self.assertEqual(rules.classify("serve/chat_template.jinja"), "shared")
        self.assertEqual(rules.dialect_name("serve/models/qwen4.py"), "qwen4")
        self.assertEqual(
            rules.dialect_name("serve/models/foo/bar.py"), "foo"
        )
        self.assertIsNone(rules.dialect_name("serve/service.py"))


OLD_FILES = {
    "serve/engine/process.py": 'def meet(w):\n    a, b = w.split(":")\n    return a, b\n',
    "serve/engine/console.py": "def log_line(x):\n    old = 1\n    return old + x\n",
    "serve/engine/moved.py": "def helper():\n    return 7\n",
    "serve/engine/doconly.py": (
        'def doconly():\n'
        '    """The old doconly doc."""\n'
        "    return 42\n"
    ),
    "serve/models/foo.py": "def foo():\n    return 1\n",
    "serve/models/bar.py": "def bar():\n    return 2\n",
    "serve/service.py": "def service():\n    return 3\n",
    "serve/tests/test_x.py": "def test_x():\n    assert True\n",
}

#: At NEW, process.py is split: process.py keeps one unrelated line and
#: process_slots.py holds the moved lines plus two lines carrying wire words.
NEW_FILES = {
    "serve/engine/process.py": "def meet(w):\n    total = 1 + 2\n    return total\n",
    "serve/engine/process_slots.py": (
        'def meet(w):\n'
        '    a, b = w.split(":")\n'
        "    return a, b\n"
        "\n"
        "\n"
        "def slots(w):\n"
        '    if w.endswith(":turn"):\n'
        "        h = w\n"
        '        send(f"PMATCH {h}")\n'
    ),
    "serve/engine/console.py": "def log_line(x):\n    brand_new = 1\n    return brand_new + x\n",
    "serve/engine/moved_too.py": "def helper():\n    return 7\n",
    "serve/engine/doconly.py": (
        'def doconly():\n'
        '    """The new doconly ENCM doc."""\n'
        "    return 42\n"
    ),
    "serve/models/foo.py": "def foo():\n    return 11\n",
    "serve/models/bar.py": "def bar():\n    return 22\n",
    "serve/service.py": "def service():\n    return 33\n",
    "serve/tests/test_x.py": "def test_x():\n    assert False\n",
}

#: The golden generators of test 2. Each appends "<script> <BASALT_REF>" to
#: REF_LOG (outside --repo, so writing it is not "the script wrote files");
#: a_fixtures.py exits 0 only when BASALT_REF is the tree it was handed.
GOLDEN_A = '''\
# a: run with --check, the goldens must match.
import argparse
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--check", action="store_true")
parser.parse_args()

with open(os.environ["REF_LOG"], "a", encoding="utf-8") as handle:
    handle.write("%s %s\\n" % (os.path.basename(__file__),
                               os.environ.get("BASALT_REF", "")))
if os.environ.get("BASALT_REF") != os.environ["EXPECT_TREE"]:
    print("a: BASALT_REF is not the tree", file=sys.stderr)
    raise SystemExit(5)
print("a: every golden matches")
raise SystemExit(0)
'''

GOLDEN_B = '''\
# b: run with --check, prints what differs and exits 1.
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--check", action="store_true")
parser.parse_args()

with open(os.environ["REF_LOG"], "a", encoding="utf-8") as handle:
    handle.write("%s %s\\n" % (os.path.basename(__file__),
                               os.environ.get("BASALT_REF", "")))
print("differs: x.json")
raise SystemExit(1)
'''

GOLDEN_C = '''\
# c: run with --check, crashes the way a broken engine would.
import argparse
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--check", action="store_true")
parser.parse_args()

with open(os.environ["REF_LOG"], "a", encoding="utf-8") as handle:
    handle.write("%s %s\\n" % (os.path.basename(__file__),
                               os.environ.get("BASALT_REF", "")))
print("c: traceback", file=sys.stderr)
raise SystemExit(3)
'''

#: No "--check" anywhere in its text: the tool must not run it at all.
GOLDEN_D = '''\
print("d: this generator has nothing to compare")
'''

#: Writes into --repo (its cwd) and exits 0: --check must never write.
GOLDEN_E = '''\
# e: run with --check, and writes a file it must not write.
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--check", action="store_true")
parser.parse_args()

with open(os.environ["REF_LOG"], "a", encoding="utf-8") as handle:
    handle.write("%s %s\\n" % (os.path.basename(__file__),
                               os.environ.get("BASALT_REF", "")))
with open("wrote-by-check.txt", "w", encoding="utf-8") as handle:
    handle.write("written by e\\n")
'''

GOLDENS = {
    "a_fixtures.py": GOLDEN_A,
    "b_fixtures.py": GOLDEN_B,
    "c_fixtures.py": GOLDEN_C,
    "d_fixtures.py": GOLDEN_D,
    "e_fixtures.py": GOLDEN_E,
}


def git_init(repo):
    """A throwaway git repository with a local identity (never the global one)."""
    repo.mkdir(parents=True, exist_ok=True)
    run_git(repo, "init", "-q", "-b", "main", ".")
    run_git(repo, "config", "user.email", "engine-delta@example.test")
    run_git(repo, "config", "user.name", "engine delta tests")
    run_git(repo, "config", "commit.gpgsign", "false")


def build_tree(root):
    """The synthetic Basalt tree: commit OLD, then NEW tagged vNEW.

    Returns (tree, old_rev, new_rev); HEAD is left at NEW.
    """
    tree = root / "tree"
    git_init(tree)
    for path, text in OLD_FILES.items():
        write(tree / path, text)
    run_git(tree, "add", "-A")
    run_git(tree, "commit", "-qm", "the old engine")
    old = run_git(tree, "rev-parse", "HEAD").strip()
    for path, text in NEW_FILES.items():
        write(tree / path, text)
    (tree / "serve/engine/moved.py").unlink()
    run_git(tree, "add", "-A")
    run_git(tree, "commit", "-qm", "the new engine")
    run_git(tree, "tag", "vNEW")
    return tree, old, "vNEW"


def build_pair_tree(root, old_files, new_files):
    """A throwaway tree from two flat {path: text} dicts; returns (tree, old).

    Files in old_files but not new_files are deleted at NEW; files in new_files
    but not old_files are added; the rest are written as given (an identical
    rewrite leaves the file unchanged for git). HEAD is left at NEW.
    """
    tree = root / "tree"
    git_init(tree)
    for path, text in old_files.items():
        write(tree / path, text)
    run_git(tree, "add", "-A")
    run_git(tree, "commit", "-qm", "the old engine")
    old = run_git(tree, "rev-parse", "HEAD").strip()
    for path in old_files:
        if path not in new_files:
            (tree / path).unlink()
    for path, text in new_files.items():
        write(tree / path, text)
    run_git(tree, "add", "-A")
    run_git(tree, "commit", "-qm", "the new engine")
    return tree, old


def run_tool(*args, env=None):
    """The CLI as a subprocess, with the environment of this run extended."""
    child = dict(os.environ)
    child.update(env or {})
    return subprocess.run(
        [sys.executable, str(TOOL), *[str(a) for a in args]],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=child,
    )


class ScratchCase(unittest.TestCase):
    """A throwaway directory under logs/tmp/, removed after the test."""

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        holder = tempfile.TemporaryDirectory(prefix="engine-delta-", dir=SCRATCH)
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name)


class SyntheticPairTest(ScratchCase):
    """Test 1: the whole classification of a synthetic OLD -> NEW pair."""

    def setUp(self):
        super().setUp()
        self.tree, self.old, self.new = build_tree(self.root)
        self.report = self.root / "report.md"
        self.data = self.root / "report.json"
        proc = run_tool(
            "--tree", self.tree, "--old", self.old, "--new", self.new,
            "--served", "foo", "--skip-goldens",
            "--out", self.report, "--json", self.data,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.json = json.loads(self.data.read_text(encoding="utf-8"))
        self.markdown = self.report.read_text(encoding="utf-8")

    def rows(self, key):
        return {row["file"]: row for row in self.json[key]}

    def test_must_port_is_only_the_split_file(self):
        # Move-aware: the moved lines of process.py are claimed by
        # process_slots.py, so only the two genuinely new lines are reported,
        # and only that file carries wire words.
        self.assertEqual(
            [row["file"] for row in self.json["must_port"]],
            ["serve/engine/process_slots.py"],
        )
        row = self.json["must_port"][0]
        self.assertEqual(set(row["words"]), {":turn", "PMATCH"})
        self.assertEqual(row["words"], sorted(row["words"]))
        self.assertEqual(
            row["lines"],
            ['+if w.endswith(":turn"):', '+send(f"PMATCH {h}")'],
        )

    def test_markdown_has_exactly_one_task_line(self):
        tasks = [
            line for line in self.markdown.splitlines()
            if line.startswith("- [ ] TASK:")
        ]
        self.assertEqual(len(tasks), 1)
        self.assertIn("serve/engine/process_slots.py", tasks[0])
        self.assertIn(":turn", tasks[0])
        self.assertIn("PMATCH", tasks[0])

    def test_console_is_shared_not_must_port(self):
        # A pure variable rename with no literals: changed, but no wire word,
        # so it is "shared behaviour" and never a task.
        self.assertNotIn(
            "serve/engine/console.py",
            [row["file"] for row in self.json["must_port"]],
        )
        shared = self.rows("shared")
        self.assertIn("serve/engine/console.py", shared)
        self.assertEqual(
            shared["serve/engine/console.py"]["note"],
            "engine file, no wire words changed",
        )
        self.assertIn("serve/service.py", shared)
        self.assertEqual(shared["serve/service.py"]["status"], "M")
        self.assertEqual(shared["serve/service.py"]["added"], 1)
        self.assertEqual(shared["serve/service.py"]["deleted"], 1)
        self.assertIn(
            "- serve/service.py M (+1 -1)",
            [line for line in self.markdown.splitlines()],
        )

    def test_docstring_only_change_is_shared_not_must_port(self):
        # doconly.py's one changed line is a docstring mentioning ENCM. A doc
        # line is prose, not protocol: the file still shows as changed under
        # shared behaviour (with the note), and never becomes a task.
        self.assertNotIn(
            "serve/engine/doconly.py",
            [row["file"] for row in self.json["must_port"]],
        )
        shared = self.rows("shared")
        self.assertIn("serve/engine/doconly.py", shared)
        self.assertEqual(
            shared["serve/engine/doconly.py"]["note"],
            "engine file, no wire words changed",
        )
        self.assertIn(
            "- serve/engine/doconly.py M (engine file, no wire words changed)",
            self.markdown.splitlines(),
        )
        tasks = [
            line for line in self.markdown.splitlines()
            if line.startswith("- [ ] TASK:")
        ]
        self.assertFalse(any("doconly" in line for line in tasks))

    def test_dialects_split_by_served(self):
        self.assertEqual(set(self.rows("dialect_served")), {"serve/models/foo.py"})
        self.assertEqual(
            self.rows("dialect_served")["serve/models/foo.py"]["dialect"], "foo"
        )
        self.assertEqual(
            set(self.rows("dialect_not_served")), {"serve/models/bar.py"}
        )
        self.assertIn("## Port for served models (dialect)", self.markdown)
        self.assertIn("## Not served (dialect)", self.markdown)

    def test_skip_goldens_reports_skipped(self):
        # This row runs with --skip-goldens: no golden results in the JSON,
        # and the Markdown golden table says "skipped", not "none".
        self.assertEqual(self.json["goldens"], [])
        tail = self.markdown.split("## Golden generators", 1)[1]
        self.assertIn("\nskipped\n", tail)

    def test_pure_move_is_moved_no_change(self):
        self.assertEqual(
            [(row["file"], row["old"]) for row in self.json["moved"]],
            [("serve/engine/moved_too.py", "serve/engine/moved.py")],
        )
        self.assertIn(
            "- serve/engine/moved_too.py (was serve/engine/moved.py)",
            self.markdown.splitlines(),
        )
        self.assertNotIn(
            "serve/engine/moved_too.py",
            [row["file"] for row in self.json["shared"]],
        )

    def test_ignored_is_a_count_and_the_header_names_both_commits(self):
        self.assertEqual(self.json["ignored"], {"serve/tests/*": 1})
        self.assertIn("- serve/tests/*: 1 files", self.markdown.splitlines())
        self.assertNotIn("serve/tests/test_x.py", self.markdown)
        self.assertEqual(self.json["commits"], 1)
        self.assertEqual(self.json["old_commit"], self.old)
        self.assertEqual(len(self.json["new_commit"]), 40)
        self.assertNotEqual(self.json["old_commit"], self.json["new_commit"])
        head = self.markdown.splitlines()[0]
        self.assertEqual(head, f"# Engine delta: {self.old} -> vNEW")
        for section in (
            "## Must port before use (wire/protocol)",
            "## Changed goldens",
            "## Port soon (shared behaviour)",
            "## Port for served models (dialect)",
            "## Not served (dialect)",
            "## Moved, no change",
            "## Golden generators",
            "## Ignored",
        ):
            self.assertIn(section, self.markdown.splitlines())


class AttributionTest(ScratchCase):
    """Item 2: the move-aware attribution names the file that really changed.

    Each file is matched against the SAME path on the other side first, so a
    line a file already held is never charged to it and never lets another
    file claim it; only the leftovers go to the pool of all other files.
    """

    def run_pair(self, old_files, new_files):
        tree, old = build_pair_tree(self.root, old_files, new_files)
        data = self.root / "report.json"
        proc = run_tool(
            "--tree", tree, "--old", old, "--new", "HEAD",
            "--skip-goldens",
            "--out", self.root / "report.md", "--json", data,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(data.read_text(encoding="utf-8"))

    def listed(self, report):
        files = set()
        for key in ("must_port", "shared", "moved",
                    "dialect_served", "dialect_not_served"):
            for row in report[key]:
                files.add(row["file"])
        return files

    def test_same_path_first_names_the_gainer(self):
        # OLD z.py holds the line; NEW z.py is unchanged and a.py gains the
        # same line. The task is a.py; z.py is not listed anywhere.
        line = 'def f():\n    send("PMATCH x")\n'
        report = self.run_pair(
            {"serve/engine/z.py": line},
            {"serve/engine/z.py": line, "serve/engine/a.py": line},
        )
        self.assertEqual(
            [row["file"] for row in report["must_port"]], ["serve/engine/a.py"]
        )
        self.assertNotIn("serve/engine/z.py", self.listed(report))

    def test_move_plus_addition_names_the_addition(self):
        # OLD a.py holds the line; NEW moves it to z.py (a rename) and also
        # adds it to a2.py. The task is a2.py; z.py is the move, not a task.
        content = 'def helper():\n    send("PMATCH")\n    return 1\n'
        report = self.run_pair(
            {"serve/engine/a.py": content},
            {"serve/engine/z.py": content,
             "serve/engine/a2.py": 'def a2():\n    send("PMATCH")\n    return 2\n'},
        )
        self.assertEqual(
            [row["file"] for row in report["must_port"]], ["serve/engine/a2.py"]
        )
        self.assertIn("serve/engine/z.py",
                      [row["file"] for row in report["moved"]])

    def test_no_file_with_lines_is_silently_dropped(self):
        # A file that gains a wire-word line is a task; one that gains a plain
        # line is shared; neither disappears from the report.
        report = self.run_pair(
            {"serve/engine/base.py": "def base():\n    return 1\n"},
            {"serve/engine/base.py": "def base():\n    return 1\n",
             "serve/engine/task.py": 'def task():\n    send("PMATCH")\n',
             "serve/engine/plain.py": "def plain():\n    return 2\n"},
        )
        self.assertIn(
            "serve/engine/task.py", [row["file"] for row in report["must_port"]]
        )
        self.assertIn(
            "serve/engine/plain.py", [row["file"] for row in report["shared"]]
        )

    def test_rename_is_one_task_for_the_destination(self):
        # Renaming a.py -> b.py and changing ":turn" to ":turn2" is ONE task,
        # naming b.py; the old path is never a task of its own.
        report = self.run_pair(
            {"serve/engine/a.py":
             'def handle(w):\n    if w.endswith(":turn"):\n        return 1\n    return 0\n'},
            {"serve/engine/b.py":
             'def handle(w):\n    if w.endswith(":turn2"):\n        return 1\n    return 0\n'},
        )
        self.assertEqual(
            [row["file"] for row in report["must_port"]], ["serve/engine/b.py"]
        )
        markdown = (self.root / "report.md").read_text(encoding="utf-8")
        tasks = [line for line in markdown.splitlines()
                 if line.startswith("- [ ] TASK:")]
        self.assertEqual(len(tasks), 1)
        self.assertIn("serve/engine/b.py", tasks[0])

    def test_non_py_wire_file_uses_its_own_diff(self):
        # serve/engine/proto.json is a wire file but not in the line multiset;
        # its own -U0 diff decides: PMATCH -> PMATCH2 is a must-port.
        report = self.run_pair(
            {"serve/engine/proto.json": '{"protocol": "PMATCH"}\n'},
            {"serve/engine/proto.json": '{"protocol": "PMATCH2"}\n'},
        )
        self.assertIn(
            "serve/engine/proto.json",
            [row["file"] for row in report["must_port"]],
        )

    def test_non_py_modify_without_wire_word_is_shared(self):
        report = self.run_pair(
            {"serve/engine/proto.json": '{"count": 1}\n'},
            {"serve/engine/proto.json": '{"count": 2}\n'},
        )
        self.assertNotIn(
            "serve/engine/proto.json",
            [row["file"] for row in report["must_port"]],
        )
        self.assertIn(
            "serve/engine/proto.json", [row["file"] for row in report["shared"]]
        )

    def test_non_py_added_wire_file_is_must_port(self):
        report = self.run_pair(
            {"serve/engine/base.py": "def base():\n    return 1\n"},
            {"serve/engine/base.py": "def base():\n    return 1\n",
             "serve/engine/proto.json": '{"protocol": "PMATCH"}\n'},
        )
        self.assertIn(
            "serve/engine/proto.json",
            [row["file"] for row in report["must_port"]],
        )

    def test_non_py_deleted_wire_file_is_must_port_removal(self):
        report = self.run_pair(
            {"serve/engine/proto.json": '{"protocol": "PMATCH"}\n',
             "serve/engine/base.py": "def base():\n    return 1\n"},
            {"serve/engine/base.py": "def base():\n    return 1\n"},
        )
        rows = [r for r in report["must_port"]
                if r["file"] == "serve/engine/proto.json"]
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0].get("removal"))

    def test_non_py_rename_100_percent_is_moved_only(self):
        report = self.run_pair(
            {"serve/engine/proto.json": '{"protocol": "PMATCH"}\n'},
            {"serve/engine/proto2.json": '{"protocol": "PMATCH"}\n'},
        )
        self.assertNotIn(
            "serve/engine/proto2.json",
            [row["file"] for row in report["must_port"]],
        )
        self.assertIn(
            ("serve/engine/proto2.json", "serve/engine/proto.json"),
            [(r["file"], r["old"]) for r in report["moved"]],
        )

    def test_non_py_rename_below_100_uses_own_diff(self):
        lines = "".join(f'  "k{i}": "v{i}"\n' for i in range(20))
        report = self.run_pair(
            {"serve/engine/proto.json":
             '{\n  "protocol": "PMATCH"\n' + lines + "}\n"},
            {"serve/engine/proto2.json":
             '{\n  "protocol": "PMATCH2"\n' + lines + "}\n"},
        )
        self.assertIn(
            "serve/engine/proto2.json",
            [row["file"] for row in report["must_port"]],
        )


    def test_rename_out_of_subdirectory_has_counts(self):
        report = self.run_pair(
            {"serve/engine/sub/x.py": "def f():\n    return 1\n    return 2\n"},
            {"serve/engine/x.py":
             "def f():\n    return 1\n    return 2\n    x = 1\n"},
        )
        shared = [r for r in report["shared"]
                  if r["file"] == "serve/engine/x.py"]
        self.assertEqual(len(shared), 1)
        self.assertEqual(shared[0]["added"], 1)
        self.assertEqual(shared[0]["deleted"], 0)
        self.assertNotIn("serve/engine/sub/x.py", self.listed(report))


class ServedDialectTest(ScratchCase):
    """Item 5: served by stem, by served-name prefix, or by import at NEW."""

    def run_pair(self, old_files, new_files, served):
        tree, old = build_pair_tree(self.root, old_files, new_files)
        data = self.root / "report.json"
        proc = run_tool(
            "--tree", tree, "--old", old, "--new", "HEAD",
            "--served", served, "--skip-goldens",
            "--out", self.root / "report.md", "--json", data,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(data.read_text(encoding="utf-8"))

    def test_imported_by_served_dialect(self):
        report = self.run_pair(
            {"serve/models/qwen4.py": "from serve.models.qwen import encode\n",
             "serve/models/qwen.py": "V = 1\n",
             "serve/models/bar.py": "V = 1\n"},
            {"serve/models/qwen4.py": "from serve.models.qwen import encode\n",
             "serve/models/qwen.py": "V = 2\n",
             "serve/models/bar.py": "V = 2\n"},
            "qwen4",
        )
        self.assertIn("serve/models/qwen.py",
                      [r["file"] for r in report["dialect_served"]])
        self.assertNotIn("serve/models/qwen.py",
                         [r["file"] for r in report["dialect_not_served"]])
        row = [r for r in report["dialect_served"]
               if r["file"] == "serve/models/qwen.py"][0]
        self.assertEqual(row.get("imported_by"), "qwen4")
        markdown = (self.root / "report.md").read_text(encoding="utf-8")
        self.assertIn("qwen (imported by qwen4)", markdown)
        self.assertIn("serve/models/bar.py",
                      [r["file"] for r in report["dialect_not_served"]])

    def test_import_forms_and_transitive(self):
        report = self.run_pair(
            {"serve/models/qwen4.py": "from serve.models import qwen\n",
             "serve/models/qwen.py": "import serve.models.helper\nV = 1\n",
             "serve/models/helper.py": "V = 1\n"},
            {"serve/models/qwen4.py": "from serve.models import qwen\n",
             "serve/models/qwen.py": "import serve.models.helper\nV = 2\n",
             "serve/models/helper.py": "V = 2\n"},
            "qwen4",
        )
        served = [r["file"] for r in report["dialect_served"]]
        self.assertIn("serve/models/qwen.py", served)
        self.assertIn("serve/models/helper.py", served)
        row = [r for r in report["dialect_served"]
               if r["file"] == "serve/models/helper.py"][0]
        self.assertEqual(row.get("imported_by"), "qwen4")

    def test_prefix_stem_is_served_but_not_without_underscore(self):
        report = self.run_pair(
            {"serve/models/deepseek41_encoding.py": "V = 1\n",
             "serve/models/deepseek41x.py": "V = 1\n"},
            {"serve/models/deepseek41_encoding.py": "V = 2\n",
             "serve/models/deepseek41x.py": "V = 2\n"},
            "deepseek41",
        )
        self.assertIn("serve/models/deepseek41_encoding.py",
                      [r["file"] for r in report["dialect_served"]])
        self.assertIn("serve/models/deepseek41x.py",
                      [r["file"] for r in report["dialect_not_served"]])


class GoldenTest(ScratchCase):
    """Test 2: the five golden generators and the BASALT_REF they are handed."""

    def setUp(self):
        super().setUp()
        self.tree, self.old, self.new = build_tree(self.root)
        self.fixtures = self.root / "fixtures"
        for name, text in GOLDENS.items():
            write(self.fixtures / name, text)
        self.repo = self.root / "repo"
        git_init(self.repo)
        write(self.repo / "README.md", "the throwaway repo\n")
        run_git(self.repo, "add", "-A")
        run_git(self.repo, "commit", "-qm", "one commit")
        self.reflog = self.root / "basalt-ref.log"
        self.report = self.root / "report.md"
        self.data = self.root / "report.json"
        proc = run_tool(
            "--tree", self.tree, "--old", self.old, "--new", self.new,
            "--python", sys.executable, "--fixtures-dir", self.fixtures,
            "--repo", self.repo, "--out", self.report, "--json", self.data,
            env={"EXPECT_TREE": str(self.tree), "REF_LOG": str(self.reflog)},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.json = json.loads(self.data.read_text(encoding="utf-8"))
        self.markdown = self.report.read_text(encoding="utf-8")
        self.results = {row["script"]: row for row in self.json["goldens"]}

    def test_results_of_the_five_generators(self):
        self.assertEqual(
            {name: row["result"] for name, row in self.results.items()},
            {
                "a_fixtures.py": "unchanged",
                "b_fixtures.py": "changed",
                "c_fixtures.py": "failed",
                "d_fixtures.py": "not checkable",
                # e exits 0 but writes: the exit result stays "unchanged"
                # and the write is reported in the separate "wrote" key.
                "e_fixtures.py": "unchanged",
            },
        )
        self.assertEqual(self.results["e_fixtures.py"]["wrote"],
                         ["wrote-by-check.txt"])

    def test_tails_of_changed_and_failed(self):
        self.assertIn("differs: x.json", self.results["b_fixtures.py"]["tail"])
        self.assertIn("c: traceback", self.results["c_fixtures.py"]["tail"])
        self.assertEqual(self.results["d_fixtures.py"]["tail"], "")

    def test_writing_script_is_reported_and_left_alone(self):
        written = self.repo / "wrote-by-check.txt"
        self.assertTrue(written.exists(), "--check wrote a file and it was undone")
        self.assertEqual(self.results["e_fixtures.py"]["wrote"],
                         ["wrote-by-check.txt"])

    def test_every_generator_sees_basalt_ref_as_the_tree(self):
        lines = self.reflog.read_text(encoding="utf-8").splitlines()
        self.assertEqual(
            sorted(line.split(" ", 1)[0] for line in lines),
            ["a_fixtures.py", "b_fixtures.py", "c_fixtures.py", "e_fixtures.py"],
        )
        for line in lines:
            name, _, ref = line.partition(" ")
            self.assertEqual(ref, str(self.tree), f"{name} saw BASALT_REF={ref}")

    def test_markdown_lists_the_changed_goldens_and_the_table(self):
        body = self.markdown.splitlines()
        self.assertIn("- b_fixtures.py: changed", body)
        self.assertIn("    differs: x.json", body)
        self.assertIn("- c_fixtures.py: failed", body)
        self.assertIn(
            "- e_fixtures.py: unchanged (wrote: wrote-by-check.txt)", body
        )
        self.assertNotIn("- a_fixtures.py: unchanged", body)
        for name, row in self.results.items():
            self.assertIn(
                f"| {name} | {row['result']} | {row.get('reason', '')} | "
                f"{', '.join(row.get('wrote', []))} |",
                body,
            )


_ARG_CHECK = '''\
import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--check", action="store_true")
args = parser.parse_args()
'''


class GoldenClassificationTest(ScratchCase):
    """Item 1: exit 0/1/2/other classification, reason, report sections."""

    def setUp(self):
        super().setUp()
        self.tree, self.old, self.new = build_tree(self.root)
        self.repo = self.root / "repo"
        git_init(self.repo)
        write(self.repo / "README.md", "the throwaway repo\n")
        run_git(self.repo, "add", "-A")
        run_git(self.repo, "commit", "-qm", "one commit")
        self._fixture_counter = 0

    def run_fixtures(self, fixtures):
        self._fixture_counter += 1
        fixtures_dir = self.root / f"fixtures-{self._fixture_counter}"
        for name, text in fixtures.items():
            write(fixtures_dir / name, text)
        report = self.root / f"report-{self._fixture_counter}.md"
        data = self.root / f"report-{self._fixture_counter}.json"
        proc = run_tool(
            "--tree", self.tree, "--old", self.old, "--new", self.new,
            "--python", sys.executable, "--fixtures-dir", fixtures_dir,
            "--repo", self.repo, "--out", report, "--json", data,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data_json = json.loads(data.read_text(encoding="utf-8"))
        return data_json, report.read_text(encoding="utf-8")

    def one(self, name, text):
        data, markdown = self.run_fixtures({name: text})
        self.assertEqual(len(data["goldens"]), 1)
        return data["goldens"][0], markdown

    def test_exit0_is_unchanged_even_with_traceback_text(self):
        row, _ = self.one(
            "ok_fixtures.py",
            _ARG_CHECK
            + 'print("Traceback (most recent call last):", file=sys.stderr)\n'
            + 'print("ImportError: cannot import name \'x\'", file=sys.stderr)\n'
            + "raise SystemExit(0)\n",
        )
        self.assertEqual(row["result"], "unchanged")

    def test_exit1_traceback_is_broke_with_last_line_reason(self):
        row, _ = self.one(
            "broke_fixtures.py",
            _ARG_CHECK
            + 'print("Traceback (most recent call last):", file=sys.stderr)\n'
            + 'print("  File \\"x.py\\", line 1, in <module>", file=sys.stderr)\n'
            + 'print("ImportError: cannot import name \'x\' from \'serve.handler\'",\n'
            + "      file=sys.stderr)\n"
            + "raise SystemExit(1)\n",
        )
        self.assertEqual(row["result"], "broke")
        self.assertEqual(
            row["reason"],
            "ImportError: cannot import name 'x' from 'serve.handler'",
        )

    def test_exit1_without_traceback_is_changed(self):
        row, _ = self.one(
            "diff_fixtures.py",
            _ARG_CHECK + 'print("differs: crates/x/goldens.json")\n'
            + "raise SystemExit(1)\n",
        )
        self.assertEqual(row["result"], "changed")

    def test_traceback_not_at_line_start_is_changed(self):
        row, _ = self.one(
            "note_fixtures.py",
            _ARG_CHECK
            + 'print("note: Traceback (most recent call last): mentioned")\n'
            + "raise SystemExit(1)\n",
        )
        self.assertEqual(row["result"], "changed")

    def test_exit1_no_output_is_changed(self):
        row, _ = self.one("quiet_fixtures.py", _ARG_CHECK + "raise SystemExit(1)\n")
        self.assertEqual(row["result"], "changed")
        self.assertEqual(row.get("reason", ""), "")

    def test_exit2_required_arguments_is_needs_arguments(self):
        text = (
            "import argparse\n\nparser = argparse.ArgumentParser()\n"
            'parser.add_argument("--check", action="store_true")\n'
            'parser.add_argument("--pack", required=True)\n'
            "args = parser.parse_args()\n"
            "raise SystemExit(0)\n"
        )
        row, _ = self.one("pack_fixtures.py", text)
        self.assertEqual(row["result"], "needs arguments")
        self.assertIn("--pack", row["reason"])

    def test_exit2_without_phrase_is_failed(self):
        row, _ = self.one(
            "bad2_fixtures.py",
            _ARG_CHECK + 'print("plain failure", file=sys.stderr)\n'
            + "raise SystemExit(2)\n",
        )
        self.assertEqual(row["result"], "failed")
        self.assertIn("plain failure", row["reason"])

    def test_exit3_is_failed_with_last_line_reason(self):
        row, _ = self.one(
            "bad3_fixtures.py",
            _ARG_CHECK + 'print("boom: something broke", file=sys.stderr)\n'
            + "raise SystemExit(3)\n",
        )
        self.assertEqual(row["result"], "failed")
        self.assertIn("boom: something broke", row["reason"])

    def test_markdown_table_reason_column_and_broken_section(self):
        data, markdown = self.run_fixtures(
            {
                "broke_fixtures.py": _ARG_CHECK
                + 'print("Traceback (most recent call last):", file=sys.stderr)\n'
                + 'print("AttributeError: \'x\' object has no attribute \'y\'",\n'
                + "      file=sys.stderr)\nraise SystemExit(1)\n",
                "diff_fixtures.py": _ARG_CHECK
                + 'print("differs: x.json")\nraise SystemExit(1)\n',
                "pack_fixtures.py": (
                    "import argparse\n\nparser = argparse.ArgumentParser()\n"
                    'parser.add_argument("--check", action="store_true")\n'
                    'parser.add_argument("--pack", required=True)\n'
                    "args = parser.parse_args()\nraise SystemExit(0)\n"
                ),
            }
        )
        rows = {row["script"]: row for row in data["goldens"]}
        self.assertEqual(rows["broke_fixtures.py"]["result"], "broke")
        self.assertEqual(rows["diff_fixtures.py"]["result"], "changed")
        self.assertEqual(rows["pack_fixtures.py"]["result"], "needs arguments")
        body = markdown.splitlines()
        self.assertIn(
            "| broke_fixtures.py | broke | "
            "AttributeError: 'x' object has no attribute 'y' |  |",
            body,
        )
        self.assertIn(
            "## Broken generators (the reference API they call changed: "
            "port the generator)",
            body,
        )
        changed_section = markdown.split("## Changed goldens", 1)[1].split(
            "## Broken generators", 1
        )[0]
        self.assertIn("- diff_fixtures.py: changed", changed_section)
        self.assertNotIn("- broke_fixtures.py", changed_section)
        broken_section = markdown.split("## Broken generators", 1)[1].split(
            "## ", 1
        )[0]
        self.assertIn("- broke_fixtures.py: broke", broken_section)
        self.assertIn("AttributeError: 'x' object has no attribute 'y'",
                      broken_section)
        self.assertIn("--gen-args pack_fixtures.py", markdown)


class GenArgsTest(ScratchCase):
    """Item 2: --gen-args NAME=ARGS appended after --check."""

    PACK = (
        "import argparse\n\nparser = argparse.ArgumentParser()\n"
        'parser.add_argument("--check", action="store_true")\n'
        'parser.add_argument("--pack", required=True)\n'
        'parser.add_argument("--flag")\n'
        "args = parser.parse_args()\n"
        "if args.pack == 'a b' and args.flag == 'yes':\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )

    def setUp(self):
        super().setUp()
        self.tree, self.old, self.new = build_tree(self.root)
        self.repo = self.root / "repo"
        git_init(self.repo)
        write(self.repo / "README.md", "the throwaway repo\n")
        run_git(self.repo, "add", "-A")
        run_git(self.repo, "commit", "-qm", "one commit")
        self._counter = 0

    def run_fixtures(self, fixtures, *extra):
        self._counter += 1
        fixtures_dir = self.root / f"fixtures-{self._counter}"
        for name, text in fixtures.items():
            write(fixtures_dir / name, text)
        report = self.root / f"report-{self._counter}.md"
        data = self.root / f"report-{self._counter}.json"
        proc = run_tool(
            "--tree", self.tree, "--old", self.old, "--new", self.new,
            "--python", sys.executable, "--fixtures-dir", fixtures_dir,
            "--repo", self.repo, "--out", report, "--json", data, *extra,
        )
        return proc, report, data

    def test_gen_args_makes_needs_arguments_pass(self):
        proc, _report, data = self.run_fixtures(
            {"pack_fixtures.py": self.PACK},
            "--gen-args", "pack_fixtures.py=--pack 'a b' --flag yes",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        rows = json.loads(data.read_text(encoding="utf-8"))["goldens"]
        self.assertEqual(rows[0]["result"], "unchanged")

    def test_gen_args_shlex_quoted_arg(self):
        # Without shlex, --pack "a b" would split into two tokens and the
        # generator's pack != 'a b' check would exit 1 (changed).
        proc, _report, data = self.run_fixtures(
            {"pack_fixtures.py": self.PACK},
            "--gen-args", 'pack_fixtures.py=--pack "a b" --flag yes',
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        rows = json.loads(data.read_text(encoding="utf-8"))["goldens"]
        self.assertEqual(rows[0]["result"], "unchanged")

    def test_gen_args_only_for_named_script(self):
        proc, _report, data = self.run_fixtures(
            {"pack_fixtures.py": self.PACK, "ok_fixtures.py": _ARG_CHECK
             + "raise SystemExit(0)\n"},
            "--gen-args", "pack_fixtures.py=--pack 'a b' --flag yes",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        rows = {
            row["script"]: row["result"]
            for row in json.loads(data.read_text(encoding="utf-8"))["goldens"]
        }
        self.assertEqual(rows, {"ok_fixtures.py": "unchanged",
                                "pack_fixtures.py": "unchanged"})

    def test_unknown_gen_args_name_exits_2(self):
        proc, report, _data = self.run_fixtures(
            {"ok_fixtures.py": _ARG_CHECK + "raise SystemExit(0)\n"},
            "--gen-args", "nosuch_fixtures.py=--pack v",
        )
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertIn("nosuch_fixtures.py", proc.stderr)
        self.assertFalse(report.exists())

    def test_gen_args_without_equals_exits_2(self):
        proc, report, _data = self.run_fixtures(
            {"ok_fixtures.py": _ARG_CHECK + "raise SystemExit(0)\n"},
            "--gen-args", "ok_fixtures.py",
        )
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertIn("=", proc.stderr)
        self.assertFalse(report.exists())


class ScrubTest(ScratchCase):
    """Item 3: absolute tree/repo/python/home paths never reach the outputs."""

    def test_fake_generator_paths_are_scrubbed(self):
        tree, old, new = build_tree(self.root)
        repo = self.root / "repo"
        git_init(repo)
        write(repo / "README.md", "the throwaway repo\n")
        run_git(repo, "add", "-A")
        run_git(repo, "commit", "-qm", "one commit")
        fixtures = self.root / "fixtures"
        write(
            fixtures / "leaky_fixtures.py",
            _ARG_CHECK
            + 'import os\n'
            + 'print("TREE=" + os.environ.get("BASALT_REF", ""), file=sys.stderr)\n'
            + 'print("REPO=" + os.getcwd(), file=sys.stderr)\n'
            + 'print("PY=" + sys.executable, file=sys.stderr)\n'
            + 'print("HOME=" + os.path.join(os.path.expanduser("~"), '
              '"some-secret-dir", "file.txt"), file=sys.stderr)\n'
            + 'print("Traceback (most recent call last):", file=sys.stderr)\n'
            + 'print("ImportError: from " + os.environ.get("BASALT_REF", ""), file=sys.stderr)\n'
            + "raise SystemExit(1)\n",
        )
        report = self.root / "report.md"
        data = self.root / "report.json"
        proc = run_tool(
            "--tree", tree, "--old", old, "--new", new,
            "--python", sys.executable, "--fixtures-dir", fixtures,
            "--repo", repo, "--out", report, "--json", data,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        markdown = report.read_text(encoding="utf-8")
        json_text = data.read_text(encoding="utf-8")
        home_path = str(Path(os.path.expanduser("~")).resolve()
                        / "some-secret-dir" / "file.txt")
        for blob in (markdown, json_text):
            self.assertNotIn(str(tree), blob)
            self.assertNotIn(str(repo), blob)
            self.assertNotIn(sys.executable, blob)
            self.assertNotIn(home_path, blob)
            self.assertIn("$BASALT_REF", blob)
            self.assertIn("$PY", blob)
            self.assertIn("~/some-secret-dir/file.txt", blob)
            self.assertIn("REPO=.", blob)
        rows = json.loads(json_text)["goldens"]
        self.assertEqual(rows[0]["result"], "broke")
        self.assertIn("$BASALT_REF", rows[0]["reason"])
        self.assertNotIn(str(tree), rows[0]["reason"])

    def test_header_has_no_path(self):
        tree, old, new = build_tree(self.root)
        report = self.root / "report.md"
        proc = run_tool(
            "--tree", tree, "--old", old, "--new", new,
            "--skip-goldens", "--out", report,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        markdown = report.read_text(encoding="utf-8")
        header = markdown.splitlines()[2]
        self.assertNotIn("Tree:", header)
        self.assertNotIn(str(tree), markdown)
        self.assertIn(old[:7], header)
        self.assertIn(new, header)


class RelativePathsTest(ScratchCase):
    """Item 4: --tree/--repo/--python/--fixtures-dir resolved in main."""

    def test_relative_paths_from_other_cwd(self):
        tree, old, new = build_tree(self.root)
        repo = self.root / "repo"
        git_init(repo)
        write(repo / "README.md", "the throwaway repo\n")
        run_git(repo, "add", "-A")
        run_git(repo, "commit", "-qm", "one commit")
        fixtures = self.root / "fixtures"
        write(
            fixtures / "a_fixtures.py",
            _ARG_CHECK
            + 'import os\n'
            + 'with open(os.environ["REF_LOG"], "a", encoding="utf-8") as handle:\n'
            + '    handle.write("BASALT_REF=" + os.environ.get("BASALT_REF", "") + "\\n")\n'
            + '    handle.write("FILE=" + __file__ + "\\n")\n'
            + '    handle.write("PY=" + sys.executable + "\\n")\n'
            + "raise SystemExit(0)\n",
        )
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        os.symlink(sys.executable, elsewhere / "mypython")
        reflog = self.root / "seen.log"
        child = dict(os.environ)
        child["REF_LOG"] = str(reflog)
        proc = subprocess.run(
            [sys.executable, str(TOOL),
             "--tree", "../tree", "--old", old, "--new", new,
             "--python", "mypython", "--fixtures-dir", "../fixtures",
             "--repo", "../repo", "--out", "report.md", "--json", "report.json"],
            capture_output=True, text=True, cwd=str(elsewhere), env=child,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report_json = json.loads(
            (elsewhere / "report.json").read_text(encoding="utf-8")
        )
        self.assertEqual(report_json["goldens"][0]["result"], "unchanged",
                         report_json["goldens"])
        self.assertTrue(reflog.exists(), "generator never ran")
        seen = dict(
            line.split("=", 1) for line in reflog.read_text(encoding="utf-8").splitlines()
        )
        self.assertEqual(seen["BASALT_REF"], str(tree.resolve()))
        self.assertTrue(os.path.isabs(seen["FILE"]), seen)
        self.assertEqual(
            Path(seen["FILE"]).resolve(),
            (fixtures / "a_fixtures.py").resolve(),
        )
        self.assertTrue(os.path.isabs(seen["PY"]), seen)
        self.assertTrue((elsewhere / "report.json").exists())


class WroteFilesTest(ScratchCase):
    """Item 5: wrote is reported next to the exit result, via hashes."""

    def run_fixtures(self, fixtures, prepare=None):
        tree, old, new = build_tree(self.root)
        repo = self.root / "repo"
        git_init(repo)
        write(repo / "README.md", "the throwaway repo\n")
        write(repo / "modified.txt", "v1\n")
        run_git(repo, "add", "-A")
        run_git(repo, "commit", "-qm", "one commit")
        if prepare is not None:
            prepare(repo)
        fixtures_dir = self.root / "fixtures"
        for name, text in fixtures.items():
            write(fixtures_dir / name, text)
        report = self.root / "report.md"
        data = self.root / "report.json"
        proc = run_tool(
            "--tree", tree, "--old", old, "--new", new,
            "--python", sys.executable, "--fixtures-dir", fixtures_dir,
            "--repo", repo, "--out", report, "--json", data,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return (
            json.loads(data.read_text(encoding="utf-8")),
            report.read_text(encoding="utf-8"),
        )

    def test_rewrite_of_already_modified_file_is_wrote(self):
        def prepare(repo):
            write(repo / "modified.txt", "v2-before\n")

        data, _ = self.run_fixtures(
            {"w_fixtures.py": _ARG_CHECK
             + 'with open("modified.txt", "w", encoding="utf-8") as handle:\n'
             + '    handle.write("v2-after\\n")\nraise SystemExit(0)\n'},
            prepare=prepare,
        )
        row = data["goldens"][0]
        self.assertEqual(row["result"], "unchanged")
        self.assertEqual(row["wrote"], ["modified.txt"])

    def test_new_file_in_already_untracked_directory_is_wrote(self):
        def prepare(repo):
            write(repo / "newdir" / "existing.txt", "old\n")

        data, _ = self.run_fixtures(
            {"w_fixtures.py": _ARG_CHECK
             + 'with open("newdir/added.txt", "w", encoding="utf-8") as handle:\n'
             + '    handle.write("new\\n")\nraise SystemExit(0)\n'},
            prepare=prepare,
        )
        row = data["goldens"][0]
        self.assertEqual(row["result"], "unchanged")
        self.assertEqual(row["wrote"], ["newdir/added.txt"])

    def test_write_then_exit1_differs_is_changed_and_wrote(self):
        data, _ = self.run_fixtures(
            {"w_fixtures.py": _ARG_CHECK
             + 'with open("out.json", "w", encoding="utf-8") as handle:\n'
             + '    handle.write("x\\n")\n'
             + 'print("differs: out.json")\nraise SystemExit(1)\n'},
        )
        row = data["goldens"][0]
        self.assertEqual(row["result"], "changed")
        self.assertEqual(row["wrote"], ["out.json"])

    def test_write_and_exit0_is_unchanged_and_wrote(self):
        data, _ = self.run_fixtures(
            {"w_fixtures.py": _ARG_CHECK
             + 'with open("made.txt", "w", encoding="utf-8") as handle:\n'
             + '    handle.write("made\\n")\n'},
        )
        row = data["goldens"][0]
        self.assertEqual(row["result"], "unchanged")
        self.assertEqual(row["wrote"], ["made.txt"])

    def test_no_write_has_empty_wrote(self):
        data, _ = self.run_fixtures(
            {"w_fixtures.py": _ARG_CHECK + "raise SystemExit(0)\n"},
        )
        self.assertEqual(data["goldens"][0]["wrote"], [])


class TimeoutTest(ScratchCase):
    """Item 6: timeout kills the whole process group; env overrides it."""

    def run_one(self, text, env):
        tree, old, new = build_tree(self.root)
        repo = self.root / "repo"
        git_init(repo)
        write(repo / "README.md", "the throwaway repo\n")
        run_git(repo, "add", "-A")
        run_git(repo, "commit", "-qm", "one commit")
        fixtures = self.root / "fixtures"
        write(fixtures / "slow_fixtures.py", text)
        report = self.root / "report.md"
        data = self.root / "report.json"
        proc = run_tool(
            "--tree", tree, "--old", old, "--new", new,
            "--python", sys.executable, "--fixtures-dir", fixtures,
            "--repo", repo, "--out", report, "--json", data, env=env,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(data.read_text(encoding="utf-8"))["goldens"][0]

    def test_timeout_kills_child_process_group(self):
        pid_file = self.root / "child.pid"
        row = self.run_one(
            _ARG_CHECK
            + "import os\nimport subprocess\nimport time\n"
            + 'child = subprocess.Popen([sys.executable, "-c", '
              '"import time; time.sleep(30)"])\n'
            + 'with open(os.environ["CHILD_PID_FILE"], "w", encoding="utf-8") as handle:\n'
            + "    handle.write(str(child.pid))\n"
            + "time.sleep(30)\n",
            env={"ENGINE_DELTA_TIMEOUT": "2",
                 "CHILD_PID_FILE": str(pid_file)},
        )
        self.assertEqual(row["result"], "failed")
        self.assertIn("timeout", row["reason"].lower())
        self.assertTrue(pid_file.exists(), "generator never spawned its child")
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        deadline = 5.0
        import time as _time
        while deadline > 0:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                break
            _time.sleep(0.1)
            deadline -= 0.1
        else:
            self.fail(f"child pid {child_pid} still alive after timeout")

    def test_timeout_still_reports_wrote(self):
        row = self.run_one(
            _ARG_CHECK
            + "import time\n"
            + 'with open("made.txt", "w", encoding="utf-8") as handle:\n'
            + '    handle.write("made\\n")\n'
            + "time.sleep(30)\n",
            env={"ENGINE_DELTA_TIMEOUT": "2"},
        )
        self.assertEqual(row["result"], "failed")
        self.assertIn("timeout", row["reason"].lower())
        self.assertEqual(row["wrote"], ["made.txt"])


class NoBytecodeTest(ScratchCase):
    """Item 7: no __pycache__ from the tool itself or from generators."""

    def test_tool_copy_creates_no_pycache(self):
        tree, old, new = build_tree(self.root)
        copy_dir = self.root / "tool-copy"
        copy_dir.mkdir()
        for name in ("engine_delta.py", "rules.py"):
            (copy_dir / name).write_bytes(
                (REPO_ROOT / "tools" / "engine_delta" / name).read_bytes()
            )
        child = dict(os.environ)
        child.pop("PYTHONDONTWRITEBYTECODE", None)
        proc = subprocess.run(
            [sys.executable, str(copy_dir / "engine_delta.py"),
             "--tree", tree, "--old", old, "--new", new,
             "--skip-goldens", "--out", self.root / "report.md"],
            capture_output=True, text=True, cwd=str(self.root), env=child,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(
            (copy_dir / "__pycache__").exists(),
            "running the tool created __pycache__ in its directory",
        )

    def test_generator_import_creates_no_pycache(self):
        tree, old, new = build_tree(self.root)
        repo = self.root / "repo"
        git_init(repo)
        write(repo / "README.md", "the throwaway repo\n")
        run_git(repo, "add", "-A")
        run_git(repo, "commit", "-qm", "one commit")
        fixtures = self.root / "fixtures"
        write(fixtures / "helper_mod.py", "VALUE = 1\n")
        write(
            fixtures / "a_fixtures.py",
            _ARG_CHECK
            + "import os\n"
            + "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
            + "import helper_mod\nraise SystemExit(0 if helper_mod.VALUE == 1 else 1)\n",
        )
        report = self.root / "report.md"
        data = self.root / "report.json"
        proc = run_tool(
            "--tree", tree, "--old", old, "--new", new,
            "--python", sys.executable, "--fixtures-dir", fixtures,
            "--repo", repo, "--out", report, "--json", data,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        rows = json.loads(data.read_text(encoding="utf-8"))["goldens"]
        self.assertEqual(rows[0]["result"], "unchanged")
        self.assertFalse(
            (fixtures / "__pycache__").exists(),
            "generator import created __pycache__ in the fixtures dir",
        )
        self.assertFalse((repo / "__pycache__").exists())


class CheckDetectionTest(ScratchCase):
    """Item 8: --check must be in an add_argument call or an in-sys.argv."""

    def run_one(self, name, text):
        tree, old, new = build_tree(self.root)
        repo = self.root / "repo"
        git_init(repo)
        write(repo / "README.md", "the throwaway repo\n")
        run_git(repo, "add", "-A")
        run_git(repo, "commit", "-qm", "one commit")
        fixtures = self.root / "fixtures"
        write(fixtures / name, text)
        report = self.root / "report.md"
        data = self.root / "report.json"
        proc = run_tool(
            "--tree", tree, "--old", old, "--new", new,
            "--python", sys.executable, "--fixtures-dir", fixtures,
            "--repo", repo, "--out", report, "--json", data,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(data.read_text(encoding="utf-8"))["goldens"][0]

    def test_add_argument_check_is_run(self):
        row = self.run_one(
            "a_fixtures.py",
            "import argparse\nparser = argparse.ArgumentParser()\n"
            'parser.add_argument("--check", action="store_true")\n'
            "parser.parse_args()\nraise SystemExit(0)\n",
        )
        self.assertEqual(row["result"], "unchanged")

    def test_add_argument_single_quotes_is_run(self):
        row = self.run_one(
            "a_fixtures.py",
            "import argparse\nparser = argparse.ArgumentParser()\n"
            "parser.add_argument('--check', action='store_true')\n"
            "parser.parse_args()\nraise SystemExit(0)\n",
        )
        self.assertEqual(row["result"], "unchanged")

    def test_in_sys_argv_check_is_run(self):
        row = self.run_one(
            "a_fixtures.py",
            "import sys\n"
            'if "--check" in sys.argv:\n'
            "    raise SystemExit(0)\n"
            "raise SystemExit(1)\n",
        )
        self.assertEqual(row["result"], "unchanged")

    def test_comment_only_check_is_not_checkable(self):
        row = self.run_one(
            "a_fixtures.py",
            "# run with --check to compare\n"
            "print('would run if checked')\n"
            "raise SystemExit(0)\n",
        )
        self.assertEqual(row["result"], "not checkable")


class UsageErrorTest(ScratchCase):
    """Test 3: the two exit-2 rows of the brief."""

    def test_tree_not_at_the_new_revision_exits_2(self):
        tree, old, new = build_tree(self.root)
        run_git(tree, "checkout", "-q", "--detach", old)
        proc = run_tool(
            "--tree", tree, "--old", old, "--new", new,
            "--python", sys.executable,
            "--fixtures-dir", self.root / "fixtures",
            "--repo", self.root / "repo",
            "--out", self.root / "report.md",
        )
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertIn(new, proc.stderr)
        self.assertIn("checkout", proc.stderr)
        self.assertFalse((self.root / "report.md").exists())

    def test_missing_tree_exits_2(self):
        proc = run_tool(
            "--tree", self.root / "no-such-tree", "--old", "a", "--new", "b",
            "--skip-goldens", "--out", self.root / "report.md",
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("not a directory", proc.stderr)
        self.assertFalse((self.root / "report.md").exists())

    def test_unknown_revision_exits_2(self):
        tree, old, _new = build_tree(self.root)
        proc = run_tool(
            "--tree", tree, "--old", old, "--new", "no-such-rev",
            "--skip-goldens", "--out", self.root / "report.md",
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("no-such-rev", proc.stderr)


class SymbolTest(ScratchCase):
    """EU9 B2: changed Python symbols, move-aware, with manifest owners."""

    def run_pair(self, old_files, new_files, pin_text=None):
        tree, old = build_pair_tree(self.root, old_files, new_files)
        data = self.root / "report.json"
        extra = []
        if pin_text is not None:
            pin = self.root / "pin.toml"
            pin.write_text(pin_text, encoding="utf-8")
            extra = ["--pin-file", pin]
        proc = run_tool(
            "--tree", tree, "--old", old, "--new", "HEAD",
            "--skip-goldens", *extra,
            "--out", self.root / "report.md", "--json", data,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return (
            json.loads(data.read_text(encoding="utf-8")),
            (self.root / "report.md").read_text(encoding="utf-8"),
        )

    def names(self, report, kind):
        return [row["name"] for row in report["symbols"][kind]]

    def test_body_change_is_changed(self):
        report, markdown = self.run_pair(
            {"serve/engine/a.py": "def f():\n    return 1\n"},
            {"serve/engine/a.py": "def f():\n    return 2\n"},
        )
        self.assertEqual(self.names(report, "changed"), ["f"])
        row = report["symbols"]["changed"][0]
        self.assertEqual(row["old_path"], "serve/engine/a.py")
        self.assertEqual(row["new_path"], "serve/engine/a.py")
        self.assertEqual(row["goldens"], [])
        self.assertEqual(row["rust"], [])
        self.assertEqual(self.names(report, "moved"), [])
        self.assertIn(
            "- [ ] serve/engine/a.py::f (changed) — no golden covers it",
            markdown.splitlines(),
        )
        self.assertLess(
            markdown.index("## Changed Python symbols"),
            markdown.index("## Changed goldens"),
        )
        self.assertLess(
            markdown.index("## Must port before use (wire/protocol)"),
            markdown.index("## Changed Python symbols"),
        )

    def test_docstring_only_change_is_nothing(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py":
             'def f():\n    """Old doc."""\n    return 1\n'},
            {"serve/engine/a.py":
             'def f():\n    """New doc."""\n    return 1\n'},
        )
        for kind in ("changed", "moved", "added", "removed"):
            self.assertEqual(self.names(report, kind), [], kind)

    def test_comment_and_reformat_only_is_nothing(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py": "def f(x):\n    return x+1\n"},
            {"serve/engine/a.py":
             "# a comment\n\n\ndef f(x):\n    return x + 1  # trailing\n"},
        )
        for kind in ("changed", "moved", "added", "removed"):
            self.assertEqual(self.names(report, kind), [], kind)

    def test_pure_split_into_two_files_is_moved_not_changed(self):
        report, markdown = self.run_pair(
            {"serve/engine/a.py":
             "def f():\n    return 1\n\n\ndef g():\n    return 2\n"},
            {"serve/engine/b.py": "def f():\n    return 1\n",
             "serve/engine/c.py": "def g():\n    return 2\n"},
        )
        self.assertEqual(self.names(report, "changed"), [])
        self.assertEqual(
            sorted((row["name"], row["old_path"], row["new_path"])
                   for row in report["symbols"]["moved"]),
            [("f", "serve/engine/a.py", "serve/engine/b.py"),
             ("g", "serve/engine/a.py", "serve/engine/c.py")],
        )
        self.assertIn(
            "- [ ] serve/engine/b.py::f (moved from serve/engine/a.py) "
            "— no golden covers it",
            markdown.splitlines(),
        )

    def test_moved_and_changed_reports_changed_with_both_paths(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py": "def f():\n    return 1\n"},
            {"serve/engine/b.py": "def f():\n    return 2\n"},
        )
        self.assertEqual(self.names(report, "moved"), [])
        row = report["symbols"]["changed"][0]
        self.assertEqual((row["old_path"], row["new_path"]),
                         ("serve/engine/a.py", "serve/engine/b.py"))

    def test_moved_and_changed_keeps_full_names(self):
        # Two distinct names sharing a first letter, both moved and changed:
        # phase 3 must report the full names, not their first letter.
        report, _ = self.run_pair(
            {"serve/engine/a.py":
             "def apple():\n    return 1\n\n\ndef avocado():\n    return 1\n"},
            {"serve/engine/b.py":
             "def apple():\n    return 2\n\n\ndef avocado():\n    return 2\n"},
        )
        self.assertEqual(sorted(self.names(report, "changed")),
                         ["apple", "avocado"])

    def test_manifest_owner_for_changed_symbol(self):
        report, markdown = self.run_pair(
            {"serve/engine/a.py":
             "def target():\n    return 1\n\n\ndef other():\n    return 1\n"},
            {"serve/engine/a.py":
             "def target():\n    return 2\n\n\ndef other():\n    return 1\n"},
            pin_text=(
                '[goldens.my_fixtures]\nref = "x"\n'
                'python = ["serve/engine/a.py::target"]\n'
                'rust = ["crates/x/target.rs"]\n\n'
                '[goldens.other_fixtures]\nref = "x"\n'
                'python = ["serve/engine/a.py::other"]\n'
                'rust = ["crates/x/other.rs"]\n'
            ),
        )
        self.assertEqual(self.names(report, "changed"), ["target"])
        row = report["symbols"]["changed"][0]
        self.assertEqual(row["goldens"], ["my_fixtures"])
        self.assertEqual(row["rust"], ["crates/x/target.rs"])
        self.assertIn(
            "- [ ] serve/engine/a.py::target (changed) — goldens: "
            "my_fixtures — rust: crates/x/target.rs",
            markdown.splitlines(),
        )

    def test_moved_symbol_matches_manifest_by_name(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py": "def target():\n    return 1\n"},
            {"serve/engine/b.py": "def target():\n    return 1\n"},
            pin_text=(
                '[goldens.my_fixtures]\nref = "x"\n'
                'python = ["serve/engine/b.py::target"]\n'
                'rust = ["crates/x/target.rs"]\n'
            ),
        )
        self.assertEqual(self.names(report, "moved"), ["target"])
        self.assertEqual(report["symbols"]["moved"][0]["goldens"],
                         ["my_fixtures"])
        self.assertEqual(report["symbols"]["moved"][0]["rust"],
                         ["crates/x/target.rs"])

    def test_missing_manifest_keys_are_empty(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py": "def f():\n    return 1\n"},
            {"serve/engine/a.py": "def f():\n    return 2\n"},
            pin_text='[goldens.plain_fixtures]\nref = "x"\noutputs = []\n',
        )
        row = report["symbols"]["changed"][0]
        self.assertEqual(row["goldens"], [])
        self.assertEqual(row["rust"], [])

    def test_added_and_removed(self):
        report, markdown = self.run_pair(
            {"serve/engine/a.py": "def gone():\n    return 1\n"},
            {"serve/engine/a.py": "def fresh():\n    return 2\n"},
        )
        self.assertEqual(self.names(report, "removed"), ["gone"])
        self.assertEqual(report["symbols"]["removed"][0]["old_path"],
                         "serve/engine/a.py")
        self.assertIsNone(report["symbols"]["removed"][0]["new_path"])
        self.assertEqual(self.names(report, "added"), ["fresh"])
        self.assertIsNone(report["symbols"]["added"][0]["old_path"])
        self.assertIn("- [ ] serve/engine/a.py::gone (removed) "
                      "— no golden covers it", markdown.splitlines())
        self.assertIn("Added: serve/engine/a.py::fresh", markdown)

    def test_method_change_inside_class(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py":
             "class C:\n    def m(self):\n        return 1\n"},
            {"serve/engine/a.py":
             "class C:\n    def m(self):\n        return 2\n"},
        )
        self.assertIn("C.m", self.names(report, "changed"))
        row = [r for r in report["symbols"]["changed"] if r["name"] == "C.m"][0]
        self.assertEqual(row["old_path"], "serve/engine/a.py")
        self.assertEqual(row["new_path"], "serve/engine/a.py")

    def test_async_and_class_body_changes(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py":
             "async def afunc():\n    return 1\n\n\nclass C:\n    x = 1\n"},
            {"serve/engine/a.py":
             "async def afunc():\n    return 2\n\n\nclass C:\n    x = 2\n"},
        )
        self.assertEqual(sorted(self.names(report, "changed")),
                         ["C", "afunc"])

    def test_nested_function_is_not_a_symbol(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py":
             "def outer():\n    def inner():\n        return 1\n"
             "    return inner()\n"},
            {"serve/engine/a.py":
             "def outer():\n    def inner():\n        return 2\n"
             "    return inner()\n"},
        )
        self.assertEqual(self.names(report, "changed"), ["outer"])

    def test_unparsable_file_listed_no_crash(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py": "def f():\n    return 1\n",
             "serve/engine/bad.py": "def bad():\n    return 1\n"},
            {"serve/engine/a.py": "def f():\n    return 2\n",
             "serve/engine/bad.py": "def broken(:\n"},
        )
        self.assertEqual(self.names(report, "changed"), ["f"])
        self.assertEqual(len(report["symbols"]["unparsable"]), 1)
        entry = report["symbols"]["unparsable"][0]
        self.assertEqual(entry["path"], "serve/engine/bad.py")
        self.assertTrue(entry["error"])

    def test_manifest_unions_multiple_goldens(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py": "def f():\n    return 1\n"},
            {"serve/engine/a.py": "def f():\n    return 2\n"},
            pin_text=(
                '[goldens.zeta_fixtures]\nref = "x"\n'
                'python = ["serve/engine/a.py::f"]\n'
                'rust = ["crates/z.rs"]\n\n'
                '[goldens.alpha_fixtures]\nref = "x"\n'
                'python = ["serve/engine/a.py::f"]\n'
                'rust = ["crates/a.rs", "crates/z.rs"]\n'
            ),
        )
        row = report["symbols"]["changed"][0]
        self.assertEqual(row["goldens"], ["alpha_fixtures", "zeta_fixtures"])
        self.assertEqual(row["rust"], ["crates/a.rs", "crates/z.rs"])

    def test_empty_old_file_and_added_symbol(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py": ""},
            {"serve/engine/a.py": "def f():\n    return 1\n"},
        )
        self.assertEqual(self.names(report, "added"), ["f"])
        self.assertEqual(report["symbols"]["unparsable"], [])

    def test_defaults_and_decorators_count_as_body(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py": "def f(x=1):\n    return x\n"},
            {"serve/engine/a.py": "def f(x=2):\n    return x\n"},
        )
        self.assertEqual(self.names(report, "changed"), ["f"])

    def test_duplicate_names_match_by_path_first(self):
        # V is a non-symbol change so the second commit exists.
        report, _ = self.run_pair(
            {"serve/engine/a.py": "V = 1\ndef dup():\n    return 1\n",
             "serve/engine/b.py": "def dup():\n    return 2\n"},
            {"serve/engine/a.py": "V = 2\ndef dup():\n    return 1\n",
             "serve/engine/b.py": "def dup():\n    return 2\n"},
        )
        for kind in ("changed", "moved", "added", "removed"):
            self.assertEqual(self.names(report, kind), [], kind)

    def test_duplicate_move_with_distinct_hashes_pairs_by_hash(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py": "def dup():\n    return 1\n",
             "serve/engine/b.py": "def dup():\n    return 2\n"},
            {"serve/engine/c.py": "def dup():\n    return 1\n",
             "serve/engine/d.py": "def dup():\n    return 2\n"},
        )
        self.assertEqual(self.names(report, "changed"), [])
        self.assertEqual(
            sorted((row["old_path"], row["new_path"])
                   for row in report["symbols"]["moved"]),
            [("serve/engine/a.py", "serve/engine/c.py"),
             ("serve/engine/b.py", "serve/engine/d.py")],
        )

    # Fix round 1, item 1: only def/class/module docstrings are stripped.
    def test_leading_string_inside_if_counts_as_change(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py":
             'def f():\n    if True:\n        "old"\n    return 1\n'},
            {"serve/engine/a.py":
             'def f():\n    if True:\n        "new"\n    return 1\n'},
        )
        self.assertEqual(self.names(report, "changed"), ["f"])

    def test_leading_string_inside_try_counts_as_change(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py":
             'def f():\n    try:\n        "old"\n    except ValueError:\n'
             '        return 1\n'},
            {"serve/engine/a.py":
             'def f():\n    try:\n        "new"\n    except ValueError:\n'
             '        return 1\n'},
        )
        self.assertEqual(self.names(report, "changed"), ["f"])

    # Fix round 1, item 2: a class hash excludes method bodies.
    def test_method_body_change_reports_only_method(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py":
             "class C:\n    def m(self):\n        return 1\n"},
            {"serve/engine/a.py":
             "class C:\n    def m(self):\n        return 2\n"},
        )
        self.assertEqual(self.names(report, "changed"), ["C.m"])

    def test_new_class_attribute_reports_class(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py":
             "class C:\n    x = 1\n    def m(self):\n        return 1\n"},
            {"serve/engine/a.py":
             "class C:\n    x = 1\n    y = 2\n    def m(self):\n"
             "        return 1\n"},
        )
        self.assertEqual(self.names(report, "changed"), ["C"])

    def test_new_base_reports_class(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py":
             "class C:\n    def m(self):\n        return 1\n"},
            {"serve/engine/a.py":
             "class C(Base):\n    def m(self):\n        return 1\n"},
        )
        self.assertEqual(self.names(report, "changed"), ["C"])

    def test_added_method_reports_method_added_and_class_changed(self):
        # Chosen: C is changed, because the ordered method-name list changed.
        report, _ = self.run_pair(
            {"serve/engine/a.py":
             "class C:\n    def m(self):\n        return 1\n"},
            {"serve/engine/a.py":
             "class C:\n    def m(self):\n        return 1\n"
             "    def n(self):\n        return 2\n"},
        )
        self.assertEqual(self.names(report, "added"), ["C.n"])
        self.assertEqual(self.names(report, "changed"), ["C"])

    def test_method_reorder_reports_class_only(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py":
             "class C:\n    def m(self):\n        return 1\n"
             "    def n(self):\n        return 2\n"},
            {"serve/engine/a.py":
             "class C:\n    def n(self):\n        return 2\n"
             "    def m(self):\n        return 1\n"},
        )
        self.assertEqual(self.names(report, "changed"), ["C"])

    def test_method_signature_change_reports_only_method(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py":
             "class C:\n    def m(self):\n        return 1\n"},
            {"serve/engine/a.py":
             "class C:\n    def m(self, x=1):\n        return 1\n"},
        )
        self.assertEqual(self.names(report, "changed"), ["C.m"])

    # Fix round 1, item 3: unparsable at either ref drops the path both ways.
    def test_unparsable_at_new_drops_old_symbols(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py": "def f():\n    return 1\n",
             "serve/engine/bad.py":
              "def bad():\n    return 1\n\n\ndef other():\n    return 2\n"},
            {"serve/engine/a.py": "def f():\n    return 1\n",
             "serve/engine/bad.py": "def broken(:\n"},
        )
        self.assertEqual(self.names(report, "changed"), [])
        self.assertEqual(self.names(report, "removed"), [])
        self.assertEqual(self.names(report, "moved"), [])
        self.assertEqual(self.names(report, "added"), [])
        self.assertEqual(len(report["symbols"]["unparsable"]), 1)
        entry = report["symbols"]["unparsable"][0]
        self.assertEqual(entry["path"], "serve/engine/bad.py")
        self.assertEqual(entry["rev"], report["new_commit"])

    def test_unparsable_at_old_drops_new_symbols(self):
        report, _ = self.run_pair(
            {"serve/engine/bad.py": "def broken(:\n"},
            {"serve/engine/bad.py": "def bad():\n    return 1\n"},
        )
        self.assertEqual(self.names(report, "added"), [])
        self.assertEqual(self.names(report, "changed"), [])
        self.assertEqual(len(report["symbols"]["unparsable"]), 1)
        self.assertEqual(report["symbols"]["unparsable"][0]["rev"],
                         report["old_commit"])

    # Fix round 1, item 5: pairing and owner-by-name uniqueness.
    def test_duplicate_in_one_path_identical_hash_first(self):
        # Hash order makes hash-sorted pairing report 2 changed rows; the
        # identical hash (return 1) must pair first, leaving 1 changed.
        report, _ = self.run_pair(
            {"serve/engine/a.py":
             "def dup():\n    return 3\n\n\ndef dup():\n    return 1\n"},
            {"serve/engine/a.py":
             "def dup():\n    return 2\n\n\ndef dup():\n    return 1\n"},
        )
        self.assertEqual(len(report["symbols"]["changed"]), 1)
        self.assertEqual(report["symbols"]["changed"][0]["name"], "dup")

    def test_owner_by_name_only_when_single_manifest_path(self):
        report, _ = self.run_pair(
            {"serve/engine/a.py": "def f():\n    return 1\n"},
            {"serve/engine/c.py": "def f():\n    return 1\n"},
            pin_text=(
                '[goldens.one_fixtures]\nref = "x"\n'
                'python = ["serve/engine/b.py::f"]\n'
                'rust = ["crates/one.rs"]\n\n'
                '[goldens.two_fixtures]\nref = "x"\n'
                'python = ["serve/engine/d.py::f"]\n'
                'rust = ["crates/two.rs"]\n'
            ),
        )
        self.assertEqual(self.names(report, "moved"), ["f"])
        self.assertEqual(report["symbols"]["moved"][0]["goldens"], [])
        self.assertEqual(report["symbols"]["moved"][0]["rust"], [])

    def test_lone_removed_and_added_same_name_is_changed_moved(self):
        report, markdown = self.run_pair(
            {"serve/engine/a.py": "def f():\n    return 1\n"},
            {"serve/engine/b.py": "def f():\n    return 2\n"},
        )
        self.assertEqual(self.names(report, "changed"), ["f"])
        self.assertEqual(self.names(report, "added"), [])
        self.assertEqual(self.names(report, "removed"), [])
        self.assertIn(
            "- [ ] serve/engine/b.py::f (changed, moved from "
            "serve/engine/a.py)",
            "\n".join(
                line.rsplit(" — ", 1)[0] for line in markdown.splitlines()),
        )

    def test_hashing_error_after_parse_is_unparsable(self):
        with mock.patch.object(
            engine_delta, "_symbol_hash",
            side_effect=RuntimeError("boom hash"),
        ):
            found, bad = engine_delta.symbols_from_source(
                "serve/engine/a.py", "def f():\n    return 1\n")
        self.assertEqual(found, [])
        self.assertIsNotNone(bad)
        self.assertEqual(bad["path"], "serve/engine/a.py")
        self.assertIn("boom hash", bad["error"])


class SymbolRobustnessTest(ScratchCase):
    """Fix round 1, item 4: one bad file never stops the run."""

    def build_bytes_tree(self, root, old_files, new_files):
        tree = root / "tree"
        git_init(tree)
        for path, data in old_files.items():
            target = tree / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        run_git(tree, "add", "-A")
        run_git(tree, "commit", "-qm", "the old engine")
        old = run_git(tree, "rev-parse", "HEAD").strip()
        for path in old_files:
            if path not in new_files:
                (tree / path).unlink()
        for path, data in new_files.items():
            target = tree / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        run_git(tree, "add", "-A")
        run_git(tree, "commit", "-qm", "the new engine")
        return tree, old

    def run_built(self, tree, old, *extra):
        data = self.root / "report.json"
        proc = run_tool(
            "--tree", tree, "--old", old, "--new", "HEAD",
            "--skip-goldens", *extra,
            "--out", self.root / "report.md", "--json", data,
        )
        return proc, data

    def test_non_utf8_content_is_unparsable_not_crash(self):
        tree, old = self.build_bytes_tree(
            self.root,
            {"serve/good.py": b"def f():\n    return 1\n",
             "serve/bad.py": b"def bad():\n    return 1\n"},
            {"serve/good.py": b"def f():\n    return 2\n",
             "serve/bad.py": b"\xff\xfe def bad():\n    return 1\n"},
        )
        proc, data = self.run_built(tree, old)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(data.read_text(encoding="utf-8"))
        self.assertEqual([r["name"] for r in report["symbols"]["changed"]],
                         ["f"])
        self.assertEqual(len(report["symbols"]["unparsable"]), 1)
        self.assertEqual(report["symbols"]["unparsable"][0]["path"],
                         "serve/bad.py")

    def test_coding_cookie_content_parses_as_bytes(self):
        # Latin-1 bytes differ only in the string; utf-8/replace decoding
        # would make both sides identical and miss the change.
        tree, old = self.build_bytes_tree(
            self.root,
            {"serve/a.py":
             b"# -*- coding: latin-1 -*-\ndef f():\n    s = 'caf\xe9'\n"
             b"    return s\n"},
            {"serve/a.py":
             b"# -*- coding: latin-1 -*-\ndef f():\n    s = 'caf\xe8'\n"
             b"    return s\n"},
        )
        proc, data = self.run_built(tree, old)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(data.read_text(encoding="utf-8"))
        self.assertEqual(report["symbols"]["unparsable"], [])
        self.assertEqual([r["name"] for r in report["symbols"]["changed"]],
                         ["f"])

    def test_non_utf8_filename_is_listed_not_crash(self):
        bad_name = os.fsdecode(b"serve/caf\xff.py")
        tree, old = self.build_bytes_tree(
            self.root,
            {"serve/good.py": b"def f():\n    return 1\n",
             bad_name: b"def weird():\n    return 1\n"},
            {"serve/good.py": b"def f():\n    return 2\n",
             bad_name: b"def weird():\n    return 1\n"},
        )
        proc, data = self.run_built(tree, old)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(data.read_text(encoding="utf-8"))
        self.assertEqual([r["name"] for r in report["symbols"]["changed"]],
                         ["f"])
        self.assertTrue(any("non-UTF-8" in entry["error"]
                            for entry in report["symbols"]["unparsable"]),
                        report["symbols"]["unparsable"])
        (self.root / "report.md").read_text(encoding="utf-8")

    def test_gitlink_path_is_unparsable_not_crash(self):
        tree = self.root / "tree"
        git_init(tree)
        write(tree / "serve/good.py", "def f():\n    return 1\n")
        run_git(tree, "add", "serve/good.py")
        run_git(tree, "update-index", "--add", "--cacheinfo",
                "160000,1111111111111111111111111111111111111111,"
                "serve/link.py")
        run_git(tree, "commit", "-qm", "the old engine")
        old = run_git(tree, "rev-parse", "HEAD").strip()
        write(tree / "serve/good.py", "def f():\n    return 2\n")
        run_git(tree, "add", "serve/good.py")
        run_git(tree, "commit", "-qm", "the new engine")
        proc, data = self.run_built(tree, old)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(data.read_text(encoding="utf-8"))
        self.assertEqual([r["name"] for r in report["symbols"]["changed"]],
                         ["f"])
        self.assertTrue(any(entry["path"] == "serve/link.py"
                            and entry["error"]
                            for entry in report["symbols"]["unparsable"]),
                        report["symbols"]["unparsable"])

    def test_explicit_missing_pin_file_exits_2(self):
        tree, old = build_pair_tree(
            self.root,
            {"serve/engine/a.py": "def f():\n    return 1\n"},
            {"serve/engine/a.py": "def f():\n    return 2\n"},
        )
        proc, _data = self.run_built(
            tree, old, "--pin-file", self.root / "no-such-pin.toml")
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertEqual(len([l for l in proc.stderr.splitlines() if l.strip()]), 1)

    def test_explicit_bad_pin_file_exits_2(self):
        pin = write(self.root / "pin.toml", "not [ valid toml ==\n")
        tree, old = build_pair_tree(
            self.root,
            {"serve/engine/a.py": "def f():\n    return 1\n"},
            {"serve/engine/a.py": "def f():\n    return 2\n"},
        )
        proc, _data = self.run_built(tree, old, "--pin-file", pin)
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertEqual(len([l for l in proc.stderr.splitlines() if l.strip()]), 1)

    def test_explicit_non_utf8_pin_file_exits_2(self):
        pin = self.root / "pin.toml"
        pin.write_bytes(b"\xff\xfe[goldens.x]\n")
        tree, old = build_pair_tree(
            self.root,
            {"serve/engine/a.py": "def f():\n    return 1\n"},
            {"serve/engine/a.py": "def f():\n    return 2\n"},
        )
        proc, _data = self.run_built(tree, old, "--pin-file", pin)
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertEqual(len([l for l in proc.stderr.splitlines() if l.strip()]), 1)

    def test_default_missing_pin_file_is_empty_owners(self):
        tree, old = build_pair_tree(
            self.root,
            {"serve/engine/a.py": "def f():\n    return 1\n"},
            {"serve/engine/a.py": "def f():\n    return 2\n"},
        )
        empty_repo = self.root / "emptyrepo"
        empty_repo.mkdir()
        proc, data = self.run_built(tree, old, "--repo", empty_repo)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(data.read_text(encoding="utf-8"))
        row = report["symbols"]["changed"][0]
        self.assertEqual(row["goldens"], [])
        self.assertEqual(row["rust"], [])


class RealBasaltTest(unittest.TestCase):
    """Test 5: opt-in, only with $BASALT_REF set to a real Basalt checkout."""

    @unittest.skipUnless(
        os.environ.get("BASALT_REF"),
        "set BASALT_REF to a Basalt checkout to run this row",
    )
    def test_process_slots_is_a_must_port(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        holder = tempfile.TemporaryDirectory(prefix="engine-delta-real-", dir=SCRATCH)
        self.addCleanup(holder.cleanup)
        root = Path(holder.name)
        data = root / "report.json"
        proc = run_tool(
            "--tree", os.environ["BASALT_REF"], "--old", "0db0a4faa",
            "--new", "v0.10.0", "--skip-goldens",
            "--out", root / "report.md", "--json", data,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(data.read_text(encoding="utf-8"))
        by_file = {row["file"]: row for row in report["must_port"]}
        self.assertIn("serve/engine/process_slots.py", by_file)
        words = set(by_file["serve/engine/process_slots.py"]["words"])
        # The change is the :turn handling. PMATCH is not required: those
        # lines are byte-identical on both sides (a move, not a change), so
        # they never reach the wire-word scan at all.
        self.assertIn(":turn", words)
        # mock.py and slots.py were must-port only on docstring words (INFO,
        # FCFS): doc lines carry no wire word, so they are not tasks.
        self.assertNotIn("serve/engine/mock.py", by_file)
        self.assertNotIn("serve/engine/slots.py", by_file)


if __name__ == "__main__":
    unittest.main()