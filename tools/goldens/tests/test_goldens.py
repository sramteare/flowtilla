#!/usr/bin/env python3
"""Tests for tools/basalt-ref.toml, tools/goldens/pin.py and tools/goldens/run.py.

Scratch (throwaway git repos, fake generators) goes under logs/tmp only.
"""

import ast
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

    def test_refuses_subdirectory_of_checkout(self):
        sub = self.checkout / "subdir"
        sub.mkdir()
        with mock.patch.dict(os.environ, {"BASALT_REF": str(sub)}):
            err = io.StringIO()
            with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(err):
                pin.require_pin(self.script)
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("not the checkout root", err.getvalue())

    def test_refuses_file_and_nonexistent_basalt_ref(self):
        for bad in (str(self.checkout / "file.txt"), str(self.work / "nope")):
            with self.subTest(bad=bad):
                with mock.patch.dict(os.environ, {"BASALT_REF": bad}):
                    err = io.StringIO()
                    with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(err):
                        pin.require_pin(self.script)
                    self.assertEqual(cm.exception.code, 2)
                    self.assertIn("not an existing directory", err.getvalue())

    def test_symlink_to_checkout_root_passes(self):
        (self.tools / "basalt-ref.toml").write_text(
            '[refs]\n"testref" = "' + self.second + '"\n\n'
            '[goldens.fake_fixtures]\nref = "testref"\noutputs = []\nargs = []\nfamily = "test"\n')
        link = self.work / "link"
        os.symlink(self.checkout, link)
        with mock.patch.dict(os.environ, {"BASALT_REF": str(link)}):
            pin.require_pin(self.script)  # must not raise

    def test_git_failure_message_includes_git_stderr(self):
        plain = self.work / "plain"
        plain.mkdir()
        with mock.patch.dict(os.environ, {"BASALT_REF": str(plain),
                                          "GIT_CEILING_DIRECTORIES": str(self.work)}):
            err = io.StringIO()
            with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(err):
                pin.require_pin(self.script)
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("not a git repository", err.getvalue())

    def test_malformed_pin_files_exit_2_without_traceback(self):
        cases = {
            "bad toml": b"[[[",
            "non-utf8": b"\xff\xfe[",
            "refs not a table": b'refs = "x"\n\n[goldens.fake_fixtures]\nref = "none"\noutputs = []\nargs = []\nfamily = "test"\n',
            "ref not a string": ('[refs]\n"testref" = "' + self.first + '"\n\n'
                                 '[goldens.fake_fixtures]\nref = 42\noutputs = []\nargs = []\nfamily = "test"\n').encode(),
            "commit not a string": b'[refs]\n"testref" = 42\n\n[goldens.fake_fixtures]\nref = "testref"\noutputs = []\nargs = []\nfamily = "test"\n',
            "entry not a table": b'[goldens]\nfake_fixtures = "x"\n',
        }
        for name, blob in cases.items():
            with self.subTest(name=name):
                (self.tools / "basalt-ref.toml").write_bytes(blob)
                with mock.patch.dict(os.environ, {"BASALT_REF": str(self.checkout)}):
                    err = io.StringIO()
                    with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(err):
                        pin.require_pin(self.script)
                    self.assertEqual(cm.exception.code, 2)
                    self.assertNotIn("Traceback", err.getvalue())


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


class PinOrderTest(unittest.TestCase):
    """require_pin must be a module-level statement right after the stdlib
    imports, before every serve import, os.environ/BASALT_REF use and
    runpy/_load load of another generator."""

    def _generators(self):
        return sorted(p for p in (ROOT / "tools").glob("*_fixtures.py")
                      if p.name != "family_fixtures.py")

    def test_pin_is_module_level_after_imports_and_before_everything_else(self):
        for path in self._generators():
            with self.subTest(path=path.name):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                pin_at = [i for i, node in enumerate(tree.body)
                          if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                          and isinstance(node.value.func, ast.Attribute)
                          and node.value.func.attr == "require_pin"]
                self.assertEqual(len(pin_at), 1, f"{path.name}: module-level require_pin count")
                pin_index = pin_at[0]
                # The pin snippet is the 6 statements ending at pin_index.
                snippet = tree.body[pin_index - 5:pin_index + 1]
                self.assertEqual(len(snippet), 6)
                seg = "\n".join(ast.get_source_segment(path.read_text(encoding="utf-8"), n) or "" for n in snippet)
                self.assertIn("sys.dont_write_bytecode = True", seg)
                self.assertLess(seg.index("sys.dont_write_bytecode"), seg.index("exec_module"))
                # Everything before the snippet: docstring or imports only.
                for node in tree.body[:pin_index - 5]:
                    self.assertTrue(
                        (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))
                        or isinstance(node, (ast.Import, ast.ImportFrom)),
                        f"{path.name}: non-import before pin at line {node.lineno}")
                # No require_pin inside a function.
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        self.assertNotIn("require_pin", ast.dump(node), f"{path.name}: require_pin in {node.name}")
                # No serve import, os.environ use, runpy or _load call before the pin
                # (the docstring may mention them; only code counts).
                for node in tree.body[:pin_index]:
                    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                        continue
                    if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "serve":
                        self.fail(f"{path.name}: from serve at line {node.lineno} before pin")
                    if isinstance(node, ast.Import) and any(a.name.split(".")[0] == "serve" for a in node.names):
                        self.fail(f"{path.name}: import serve at line {node.lineno} before pin")
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Attribute) and sub.attr == "environ" and isinstance(sub.value, ast.Name) and sub.value.id == "os":
                            self.fail(f"{path.name}: os.environ at line {node.lineno} before pin")
                        if isinstance(sub, ast.Call) and (
                                (isinstance(sub.func, ast.Name) and sub.func.id == "_load")
                                or (isinstance(sub.func, ast.Attribute) and sub.func.attr == "run_path"
                                    and isinstance(sub.func.value, ast.Name) and sub.func.value.id == "runpy")):
                            self.fail(f"{path.name}: runpy/_load call at line {node.lineno} before pin")

    def test_nested_generators_share_the_outer_ref(self):
        with PIN_FILE.open("rb") as fh:
            data = tomllib.load(fh)
        goldens = data["goldens"]
        self.assertEqual(goldens["c1a_reply_fixtures"]["ref"], goldens["le4_fixtures"]["ref"])
        self.assertEqual(goldens["ld8_fixtures"]["ref"], goldens["ld1_fixtures"]["ref"])
        self.assertEqual(goldens["ld8_fixtures"]["ref"], goldens["ld3_fixtures"]["ref"])
        self.assertEqual(goldens["router_view_fixtures"]["ref"], goldens["metrics_fixtures"]["ref"])


def _eval_path_constants(path):
    """Evaluate module-level OUT/OUT_*/GOLDENS/ANTHROPIC/RESPONSES Path constants."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    namespace = {"__file__": str(path), "Path": Path, "os": os, "sys": sys}
    found = {}
    with mock.patch.dict(os.environ, {"BASALT_REF": str(ROOT)}):
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                try:
                    value = eval(compile(ast.Expression(node.value), str(path), "eval"), namespace)
                except Exception:
                    continue
                namespace[node.targets[0].id] = value
                if isinstance(value, Path) and (node.targets[0].id.startswith("OUT")
                                               or node.targets[0].id in ("SERVER_OUT", "ROUTER_OUT", "GOLDENS",
                                                                         "ANTHROPIC", "RESPONSES")):
                    found[node.targets[0].id] = value
    return found


class OutputsTest(unittest.TestCase):
    def test_out_constants_match_toml_outputs(self):
        with PIN_FILE.open("rb") as fh:
            data = tomllib.load(fh)
        for stem, entry in sorted(data["goldens"].items()):
            if stem == "family_fixtures":
                continue
            with self.subTest(stem=stem):
                path = ROOT / "tools" / f"{stem}.py"
                constants = _eval_path_constants(path)
                if stem == "pyfmt_fixtures":
                    # pyfmt prints to stdout; run.py compares stdout to the golden.
                    self.assertEqual(constants, {})
                    self.assertEqual(entry["outputs"], ["prototype/basalt-pyfmt/tests/fixtures.json"])
                    self.assertIn("print(json.dumps(rows))", path.read_text(encoding="utf-8"))
                    continue
                self.assertTrue(constants, f"{stem}: no OUT/OUT_* constant found")
                rels = {str(p.relative_to(ROOT)) for p in constants.values()}
                outputs = entry["outputs"]
                for rel in rels:
                    self.assertTrue(rel in outputs or any(o.startswith(rel + "/") for o in outputs),
                                    f"{stem}: constant {rel} is not a toml output or its directory")
                for out in outputs:
                    self.assertTrue(out in rels or any(out.startswith(rel + "/") for rel in rels),
                                    f"{stem}: toml output {out} is not under any OUT constant {sorted(rels)}")


class PinNoBytecodeTest(unittest.TestCase):
    def test_loading_pin_writes_no_pycache(self):
        work = SCRATCH / "nopyc-test"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        pin_copy = work / "pin.py"
        shutil.copy(ROOT / "tools" / "goldens" / "pin.py", pin_copy)
        code = ("import importlib.util, sys\n"
                "spec = importlib.util.spec_from_file_location('pin_copy', sys.argv[1])\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(mod)\n")
        proc = subprocess.run([sys.executable, "-c", code, str(pin_copy)],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse((work / "__pycache__").exists(), "loading pin.py wrote __pycache__")


class RunnerTreeCheckTest(unittest.TestCase):
    def setUp(self):
        self.work = SCRATCH / "tree-check"
        shutil.rmtree(self.work, ignore_errors=True)
        self.tools = self.work / "tools"
        self.tools.mkdir(parents=True)
        (self.tools / "stray_fixtures.py").write_text(
            "from pathlib import Path\n"
            "root = Path(__file__).resolve().parents[1]\n"
            "(root / 'out.json').write_text('CHANGED')\n"
            "(root / 'stray.txt').write_text('stray')\n")
        (self.work / "out.json").write_text("ORIGINAL")
        checkout = self.work / "checkout"
        venv = checkout / ".venv" / "bin"
        venv.mkdir(parents=True)
        os.symlink(sys.executable, venv / "python")
        git("init", "-q", cwd=self.work)
        git("add", ".", cwd=self.work)
        git("commit", "-qm", "initial", cwd=self.work)

    def test_stray_created_file_is_fail_and_cleaned_up(self):
        checkout = self.work / "checkout"
        status, line = run.run_one(
            self.work, "stray_fixtures",
            {"ref": "testref", "outputs": ["out.json"], "args": [], "family": "alpha"},
            {"testref": str(checkout)}, True, None)
        self.assertEqual(status, "FAIL", line)
        self.assertIn("stray.txt", line)
        self.assertEqual((self.work / "out.json").read_text(), "ORIGINAL")
        self.assertFalse((self.work / "stray.txt").exists())

    def test_run_one_uses_dash_B_and_dont_write_bytecode(self):
        (self.tools / "ok_fixtures.py").write_text("print('ok')\n")
        captured = {}

        def fake(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
            return type("P", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        with mock.patch.object(run.subprocess, "run", fake):
            status, _line = run.run_one(
                self.work, "ok_fixtures",
                {"ref": "none", "outputs": [], "args": [], "family": "alpha"}, {}, False, None)
        self.assertEqual(status, "PASS")
        self.assertIn("-B", captured["cmd"])
        self.assertEqual(captured["kwargs"]["env"]["PYTHONDONTWRITEBYTECODE"], "1")
        self.assertEqual(captured["kwargs"]["timeout"], 600)

    def test_pyfmt_missing_golden_is_fail_not_pass(self):
        (self.tools / "pyfmt_fixtures.py").write_text("print('{\"a\": 1}')\n")
        status, line = run.run_one(
            self.work, "pyfmt_fixtures",
            {"ref": "none", "outputs": ["golden.json"], "args": [], "family": "engine"}, {}, True, None)
        self.assertEqual(status, "FAIL", line)
        self.assertIn("golden.json", line)

    def test_pyfmt_empty_and_bad_json_stdout_are_fail(self):
        for body in ("pass\n", "print('not json')\n"):
            with self.subTest(body=body):
                (self.tools / "pyfmt_fixtures.py").write_text(body)
                (self.work / "golden.json").write_text('{"a": 1}\n')
                status, _line = run.run_one(
                    self.work, "pyfmt_fixtures",
                    {"ref": "none", "outputs": ["golden.json"], "args": [], "family": "engine"}, {}, True, None)
                self.assertEqual(status, "FAIL")

    def test_pyfmt_matching_golden_passes(self):
        (self.tools / "pyfmt_fixtures.py").write_text("print('{\"a\": 1}')\n")
        (self.work / "golden.json").write_text('{"a": 1}\n')
        status, _line = run.run_one(
            self.work, "pyfmt_fixtures",
            {"ref": "none", "outputs": ["golden.json"], "args": [], "family": "engine"}, {}, True, None)
        self.assertEqual(status, "PASS")

    def test_timeout_is_fail(self):
        (self.tools / "slow_fixtures.py").write_text("import time\ntime.sleep(30)\n")
        status, line = run.run_one(
            self.work, "slow_fixtures",
            {"ref": "none", "outputs": [], "args": [], "family": "alpha"}, {}, False, None, timeout=1)
        self.assertEqual(status, "FAIL", line)
        self.assertIn("timed out", line)

    def test_literals_skip_names_both_packs(self):
        (self.tools / "literals_fixtures.py").write_text("print('x')\n")
        entry = {"ref": "none", "outputs": [], "args": ["--qwen-pack", "--deepseek-pack"], "family": "models"}
        for pack in (None, "/some/pack.basalt"):
            with self.subTest(pack=pack):
                status, line = run.run_one(self.work, "literals_fixtures", entry, {}, False, pack)
                self.assertEqual(status, "SKIP", line)
                self.assertIn("--qwen-pack", line)
                self.assertIn("--deepseek-pack", line)

    def test_nonpositive_timeout_is_error(self):
        self.assertEqual(run.main(["--timeout", "0", "--list"]), 2)


class VerifyManifestTest(unittest.TestCase):
    def setUp(self):
        self.work = SCRATCH / "verify-test"
        shutil.rmtree(self.work, ignore_errors=True)
        self.checkout = self.work / "checkout"
        (self.checkout / "serve").mkdir(parents=True)
        git("init", "-q", cwd=self.checkout)
        (self.checkout / "serve" / "x.py").write_text(
            "def f():\n    return 1\n\n\nclass C:\n    def m(self):\n        return 2\n")
        git("add", ".", cwd=self.checkout)
        git("commit", "-qm", "pinned", cwd=self.checkout)
        self.pinned = git("rev-parse", "HEAD", cwd=self.checkout)
        # Move HEAD: f/C disappear, so only the pinned commit has them.
        (self.checkout / "serve" / "x.py").write_text("def h():\n    return 3\n")
        git("add", ".", cwd=self.checkout)
        git("commit", "-qm", "moved", cwd=self.checkout)
        self.root = self.work / "root"
        (self.root / "crates" / "foo" / "src").mkdir(parents=True)
        (self.root / "crates" / "foo" / "src" / "lib.rs").write_text("")
        self.pin = self.work / "pin.toml"
        self.pin.write_text(
            '[refs]\n"testref" = "' + self.pinned + '"\n\n'
            '[goldens.good_fixtures]\nref = "testref"\noutputs = []\nargs = []\nfamily = "test"\n'
            'python = ["serve/x.py::f", "serve/x.py::C", "serve/x.py::C.m"]\n'
            'rust = ["crates/foo/src/lib.rs"]\n\n'
            '[goldens.no_checkout_fixtures]\nref = "otherref"\noutputs = []\nargs = []\nfamily = "test"\n'
            'python = ["serve/x.py::nope"]\n')

    def _data(self, stem="good_fixtures", **entry):
        base = {"ref": "testref", "outputs": [], "args": [], "family": "test"}
        base.update(entry)
        return {"refs": {"testref": self.pinned}, "goldens": {stem: base}}

    def _verify(self, data, dirs=None):
        return dict(run.verify_manifest(data, dirs or {"testref": str(self.checkout)}, self.root))

    def test_good_specs_ok_against_pinned_commit(self):
        result = self._verify(self._data(python=["serve/x.py::f", "serve/x.py::C", "serve/x.py::C.m"],
                                         rust=["crates/foo/src/lib.rs"]))
        self.assertEqual(result, {"good_fixtures": []})

    def test_missing_name_is_bad(self):
        result = self._verify(self._data(python=["serve/x.py::missing"]))
        self.assertTrue(result["good_fixtures"])
        self.assertIn("missing", result["good_fixtures"][0])

    def test_missing_file_is_bad(self):
        result = self._verify(self._data(python=["serve/nope.py::f"]))
        self.assertTrue(result["good_fixtures"])
        self.assertIn("serve/nope.py::f", result["good_fixtures"][0])

    def test_method_not_in_class_is_bad(self):
        for spec in ("serve/x.py::C.nope", "serve/x.py::f.m", "serve/x.py::Nope.m"):
            with self.subTest(spec=spec):
                result = self._verify(self._data(python=[spec]))
                self.assertTrue(result["good_fixtures"], spec)

    def test_missing_rust_path_is_bad(self):
        result = self._verify(self._data(rust=["crates/foo/src/nope.rs"]))
        self.assertTrue(result["good_fixtures"])
        self.assertIn("crates/foo/src/nope.rs", result["good_fixtures"][0])

    def test_entry_without_basalt_dir_is_not_symbol_checked(self):
        data = {"refs": {"testref": self.pinned, "otherref": self.pinned},
                "goldens": {"x_fixtures": {"ref": "otherref", "python": ["serve/x.py::nope"]}}}
        # Shape is valid and there is no rust to check, so no error even
        # though `nope` cannot be verified without a checkout for otherref.
        self.assertEqual(run.verify_manifest(data, {"testref": str(self.checkout)}, self.root),
                         [("x_fixtures", [])])

    def test_no_basalt_dir_missing_rust_is_bad(self):
        self.pin.write_text(self.pin.read_text().replace(
            'rust = ["crates/foo/src/lib.rs"]', 'rust = ["crates/foo/src/nope.rs"]'))
        proc = subprocess.run(
            [sys.executable, str(RUN_PY), "--pin-file", str(self.pin),
             "--root", str(self.root), "--verify-manifest"],
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("BAD good_fixtures:", proc.stdout)
        self.assertIn("crates/foo/src/nope.rs", proc.stdout)

    def test_no_basalt_dir_all_good_prints_skip_and_exits_zero(self):
        proc = subprocess.run(
            [sys.executable, str(RUN_PY), "--pin-file", str(self.pin),
             "--root", str(self.root), "--verify-manifest"],
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("SKIP good_fixtures: python symbols not checked (no --basalt-dir for testref)",
                      proc.stdout)
        self.assertIn("SKIP no_checkout_fixtures: python symbols not checked (no --basalt-dir for otherref)",
                      proc.stdout)
        self.assertIn("no python symbols checked", proc.stdout)
        self.assertNotIn("BAD", proc.stdout)

    def test_malformed_python_spec_is_bad_without_basalt_dir(self):
        self.pin.write_text(self.pin.read_text().replace(
            'python = ["serve/x.py::f", "serve/x.py::C", "serve/x.py::C.m"]',
            'python = ["serve/x.py::C.m.extra"]'))
        proc = subprocess.run(
            [sys.executable, str(RUN_PY), "--pin-file", str(self.pin),
             "--root", str(self.root), "--verify-manifest"],
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("BAD good_fixtures:", proc.stdout)
        self.assertIn("malformed python spec", proc.stdout)

    def test_ref_none_with_python_entries_is_bad(self):
        pin = self.work / "none-pin.toml"
        pin.write_text(
            '[goldens.none_fixtures]\nref = "none"\noutputs = []\nargs = []\nfamily = "test"\n'
            'python = ["serve/x.py::f"]\n')
        proc = subprocess.run(
            [sys.executable, str(RUN_PY), "--pin-file", str(pin),
             "--root", str(self.root), "--verify-manifest"],
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("BAD none_fixtures:", proc.stdout)

    def test_cli_prints_ok_and_bad_with_exit_codes(self):
        proc = subprocess.run(
            [sys.executable, str(RUN_PY), "--pin-file", str(self.pin),
             "--root", str(self.root), "--verify-manifest",
             "--basalt-dir", f"testref={self.checkout}"],
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("OK good_fixtures", proc.stdout)
        self.assertIn("SKIP no_checkout_fixtures: python symbols not checked (no --basalt-dir for otherref)",
                      proc.stdout)
        self.pin.write_text(self.pin.read_text().replace(
            'python = ["serve/x.py::f", "serve/x.py::C", "serve/x.py::C.m"]',
            'python = ["serve/x.py::missing"]'))
        proc = subprocess.run(
            [sys.executable, str(RUN_PY), "--pin-file", str(self.pin),
             "--root", str(self.root), "--verify-manifest",
             "--basalt-dir", f"testref={self.checkout}"],
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("BAD good_fixtures:", proc.stdout)


if __name__ == "__main__":
    unittest.main()
