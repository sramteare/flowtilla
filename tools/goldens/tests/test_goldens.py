#!/usr/bin/env python3
"""Tests for tools/basalt-ref.toml, tools/goldens/pin.py and tools/goldens/run.py.

Scratch (throwaway git repos, fake generators) goes under logs/tmp only.
"""

import contextlib
import importlib.util
import io
import os
import re
import shutil
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
SCRATCH = ROOT / "logs" / "tmp"
PIN_FILE = ROOT / "tools" / "basalt-ref.toml"
RUN_PY = ROOT / "tools" / "goldens" / "run.py"
HEX40 = re.compile(r"^[0-9a-f]{40}$")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pin = load_module("goldens_pin", ROOT / "tools" / "goldens" / "pin.py")
run = load_module("goldens_run", RUN_PY)


def git(*args, cwd):
    return subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                           *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


class PinFileTest(unittest.TestCase):
    def test_covers_every_script_and_every_entry_exists(self):
        with PIN_FILE.open("rb") as fh:
            data = tomllib.load(fh)
        scripts = {p.stem for p in (ROOT / "tools").glob("*_fixtures.py")}
        self.assertEqual(scripts, set(data["goldens"]))
        for stem in data["goldens"]:
            self.assertTrue((ROOT / "tools" / f"{stem}.py").is_file(), stem)

    def test_refs_are_full_commits_and_entries_resolve(self):
        with PIN_FILE.open("rb") as fh:
            data = tomllib.load(fh)
        for name, commit in data["refs"].items():
            self.assertRegex(commit, HEX40, name)
        for stem, entry in data["goldens"].items():
            self.assertIn(entry["ref"], ("none", *data["refs"]), stem)
            self.assertIsInstance(entry["outputs"], list)
            self.assertTrue(entry["outputs"], stem)
            self.assertIsInstance(entry["args"], list)
            self.assertTrue(entry["family"], stem)


class RequirePinTest(unittest.TestCase):
    def setUp(self):
        self.work = SCRATCH / "pin-test"
        shutil.rmtree(self.work, ignore_errors=True)
        self.checkout = self.work / "checkout"
        self.checkout.mkdir(parents=True)
        git("init", "-q", cwd=self.checkout)
        (self.checkout / "file.txt").write_text("one\n")
        git("add", ".", cwd=self.checkout)
        git("commit", "-qm", "first", cwd=self.checkout)
        self.first = git("rev-parse", "HEAD", cwd=self.checkout)
        (self.checkout / "file.txt").write_text("two\n")
        git("add", ".", cwd=self.checkout)
        git("commit", "-qm", "second", cwd=self.checkout)
        self.second = git("rev-parse", "HEAD", cwd=self.checkout)
        self.assertNotEqual(self.first, self.second)
        # Fake generator + pin file pinning it to the FIRST commit.
        self.tools = self.work / "tools"
        self.tools.mkdir()
        self.script = self.tools / "fake_fixtures.py"
        self.script.write_text("def main():\n    pass\n")
        (self.tools / "basalt-ref.toml").write_text(
            '[refs]\n"testref" = "' + self.first + '"\n\n'
            '[goldens.fake_fixtures]\nref = "testref"\noutputs = []\nargs = []\nfamily = "test"\n')

    def test_passes_right_commit(self):
        # Pin to the commit HEAD is actually at (the second one).
        (self.tools / "basalt-ref.toml").write_text(
            '[refs]\n"testref" = "' + self.second + '"\n\n'
            '[goldens.fake_fixtures]\nref = "testref"\noutputs = []\nargs = []\nfamily = "test"\n')
        with mock.patch.dict(os.environ, {"BASALT_REF": str(self.checkout)}):
            pin.require_pin(self.script)  # must not raise

    def test_refuses_wrong_commit(self):
        with mock.patch.dict(os.environ, {"BASALT_REF": str(self.checkout)}):
            # HEAD is the second commit; the pin wants the first.
            err = io.StringIO()
            with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(err):
                pin.require_pin(self.script)
            self.assertEqual(cm.exception.code, 2)
            text = err.getvalue()
            self.assertIn("testref", text)
            self.assertIn(self.first, text)
            self.assertIn(self.second, text)

    def test_refuses_unset_basalt_ref(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("BASALT_REF", None)
            with self.assertRaises(SystemExit) as cm:
                pin.require_pin(self.script)
            self.assertEqual(cm.exception.code, 2)

    def test_override_warns_instead_of_refusing(self):
        with mock.patch.dict(os.environ, {"BASALT_REF": str(self.checkout),
                                          "FLOWTILLA_ALLOW_REF_MISMATCH": "1"}):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                pin.require_pin(self.script)  # must not raise
            text = err.getvalue()
            self.assertIn("WARNING", text)
            self.assertIn(self.first, text)

    def test_override_value_other_than_1_still_refuses(self):
        with mock.patch.dict(os.environ, {"BASALT_REF": str(self.checkout),
                                          "FLOWTILLA_ALLOW_REF_MISMATCH": "0"}):
            with self.assertRaises(SystemExit) as cm:
                pin.require_pin(self.script)
            self.assertEqual(cm.exception.code, 2)

    def test_none_ref_needs_no_checkout(self):
        (self.tools / "basalt-ref.toml").write_text(
            '[goldens.fake_fixtures]\nref = "none"\noutputs = []\nargs = []\nfamily = "test"\n')
        with mock.patch.dict(os.environ):
            os.environ.pop("BASALT_REF", None)
            pin.require_pin(self.script)  # must not raise

    def test_unknown_script_and_unknown_ref_refuse(self):
        with mock.patch.dict(os.environ, {"BASALT_REF": str(self.checkout)}):
            with self.assertRaises(SystemExit) as cm:
                pin.require_pin(self.tools / "ghost_fixtures.py")
            self.assertEqual(cm.exception.code, 2)
        (self.tools / "basalt-ref.toml").write_text(
            '[refs]\n"other" = "' + self.first + '"\n\n'
            '[goldens.fake_fixtures]\nref = "missing"\noutputs = []\nargs = []\nfamily = "test"\n')
        with mock.patch.dict(os.environ, {"BASALT_REF": str(self.checkout)}):
            with self.assertRaises(SystemExit) as cm:
                pin.require_pin(self.script)
            self.assertEqual(cm.exception.code, 2)

    def test_git_failure_refuses(self):
        plain = self.work / "plain"
        plain.mkdir()
        with mock.patch.dict(os.environ, {"BASALT_REF": str(plain)}):
            with self.assertRaises(SystemExit) as cm:
                pin.require_pin(self.script)
            self.assertEqual(cm.exception.code, 2)


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.work = SCRATCH / "run-test"
        shutil.rmtree(self.work, ignore_errors=True)
        self.tools = self.work / "tools"
        self.tools.mkdir(parents=True)
        (self.tools / "ok_fixtures.py").write_text(
            "import sys\nprint('ok', sys.argv[1:])\n")
        (self.tools / "packy_fixtures.py").write_text(
            "import sys, pathlib\n"
            "pathlib.Path(__file__).resolve().parents[1].joinpath('argv.txt').write_text(repr(sys.argv[1:]))\n")
        (self.tools / "needref_fixtures.py").write_text("print('needref')\n")
        (self.tools / "bad_fixtures.py").write_text("import sys; sys.exit(3)\n")
        self.pin = self.work / "alt-pin.toml"
        self.pin.write_text(
            '[refs]\n"testref" = "' + "0" * 40 + '"\n\n'
            '[goldens.ok_fixtures]\nref = "none"\noutputs = []\nargs = []\nfamily = "alpha"\n\n'
            '[goldens.packy_fixtures]\nref = "none"\noutputs = []\nargs = ["--pack"]\nfamily = "beta"\n\n'
            '[goldens.needref_fixtures]\nref = "testref"\noutputs = []\nargs = []\nfamily = "alpha"\n\n'
            '[goldens.bad_fixtures]\nref = "none"\noutputs = []\nargs = []\nfamily = "beta"\n')

    def cli(self, *extra):
        return subprocess.run(
            [sys.executable, str(RUN_PY), "--pin-file", str(self.pin),
             "--root", str(self.work), *extra],
            capture_output=True, text=True)

    def test_list_prints_table(self):
        proc = self.cli("--list")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for stem in ("ok_fixtures", "packy_fixtures", "needref_fixtures", "bad_fixtures"):
            self.assertIn(stem, proc.stdout)

    def test_selects_by_ref_and_family(self):
        proc = self.cli("--ref", "none", "--family", "beta")
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)  # bad_fixtures FAILs
        self.assertIn("packy_fixtures", proc.stdout)
        self.assertIn("bad_fixtures", proc.stdout)
        self.assertNotIn("ok_fixtures", proc.stdout)
        self.assertNotIn("needref_fixtures", proc.stdout)
        proc = self.cli("--ref", "testref")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("SKIP needref_fixtures", proc.stdout)

    def test_skips_missing_checkout_and_missing_pack(self):
        proc = self.cli("--ref", "none", "--family", "beta")
        self.assertIn("SKIP packy_fixtures: needs --pack", proc.stdout)
        proc = self.cli("--ref", "testref")
        self.assertIn("SKIP needref_fixtures: ref testref has no --basalt-dir given", proc.stdout)
        self.assertEqual(proc.returncode, 0)

    def test_pack_is_forwarded(self):
        proc = self.cli("--ref", "none", "--family", "beta", "--pack", "/some/pack.basalt")
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)  # bad still FAILs
        self.assertIn("PASS packy_fixtures", proc.stdout)
        self.assertEqual((self.work / "argv.txt").read_text(), "['--pack', '/some/pack.basalt']")

    def test_failing_generator_is_fail_with_nonzero_exit(self):
        proc = self.cli("--ref", "none", "--family", "beta", "--pack", "/some/pack.basalt")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("FAIL bad_fixtures", proc.stdout)

    def test_unknown_basalt_dir_ref_is_an_error(self):
        proc = self.cli("--basalt-dir", "nope=/tmp/nowhere", "--list")
        self.assertEqual(proc.returncode, 2)

    def test_missing_venv_python_is_fail_not_crash(self):
        status, line = run.run_one(self.work, "needref_fixtures",
                                   {"ref": "testref", "outputs": [], "args": [], "family": "alpha"},
                                   {"testref": str(self.work / "no-checkout")}, False, None)
        self.assertEqual(status, "FAIL")
        self.assertIn("cannot run", line)

    def test_check_without_check_support_restores_changed_outputs(self):
        # A ref != none generator that rewrites its output: --check must FAIL
        # and put the original bytes back.
        self.tools.joinpath("rewrite_fixtures.py").write_text(
            "from pathlib import Path\n"
            "Path(__file__).resolve().parents[1].joinpath('out.json').write_text('CHANGED')\n")
        checkout = self.work / "checkout"
        venv = checkout / ".venv" / "bin"
        venv.mkdir(parents=True)
        os.symlink(sys.executable, venv / "python")
        (self.work / "out.json").write_text("ORIGINAL")
        status, _line = run.run_one(
            self.work, "rewrite_fixtures",
            {"ref": "testref", "outputs": ["out.json"], "args": [], "family": "alpha"},
            {"testref": str(checkout)}, True, None)
        self.assertEqual(status, "FAIL")
        self.assertEqual((self.work / "out.json").read_text(), "ORIGINAL")


if __name__ == "__main__":
    unittest.main()
