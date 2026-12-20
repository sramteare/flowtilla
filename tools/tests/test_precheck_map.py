"""Tests for tools/precheck_map.py (lane D pre-check, run 1).

The hermetic rows (1)-(20) pin the golden table of classify(): each row is a
constant graph (the ten packages of this workspace, dev-deps included, self
edges removed - never a cargo call) plus the paths, the expected mode, the
expected packages and the expected nextest filter. Row 18 also pins the
doc_packages rule with a small custom graph where one package has no lib.
Rows 19 and 20 pin the always-package rule (rule 6): flowtilla-workspace-
checks joins every package/rdeps plan (not repeated when an rdeps part already
covers it), and a graph without the package gains nothing.

The real-tools tests close the loop against the outside world, not Rust-vs-
Rust: (a) workspace_graph() on this repo returns exactly the ten packages and
the dependency edges the lane brief lists, every package with a lib; (b) for
EVERY package P, the packages `cargo nextest list -E 'rdeps(P)'` itself
selects equal reverse_closure(deps, {P}) limited to the packages that have
tests, and more than 0 tests are listed for every P that has tests; (c)
includers_of() finds the crates that name a tests file - #[path], include!,
include_str!, a join(...) read, a benches/ file - in throwaway trees under
logs/tmp/. The CLI tests pin --paths (same JSON as classify) and the exit-2
failure path (a bad --repo never prints an empty plan); row 21 pins the
always-package rule through the real-repo CLI.

Run from the repository root:

    python3 -m unittest discover -s tools/tests
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MAPPER = REPO_ROOT / "tools" / "precheck_map.py"
TMP_BASE = REPO_ROOT / "logs" / "tmp"
TMP_BASE.mkdir(parents=True, exist_ok=True)

# The D-rows unit-test precheck_map directly; no __pycache__ into the repo.
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO_ROOT / "tools"))
import precheck_map  # noqa: E402

# The workspace graph as constants: cargo metadata's view of the ten members
# (dev-deps included, self edges removed), verified by the real-repo tests.
PKG_OF_DIR = {
    "flowtilla-api": "flowtilla-api",
    "flowtilla-config": "flowtilla-config",
    "flowtilla-conformance": "flowtilla-conformance",
    "flowtilla-engine": "flowtilla-engine",
    "flowtilla-families": "flowtilla-families",
    "flowtilla-hw": "flowtilla-hw",
    "flowtilla-models": "flowtilla-models",
    "flowtilla-router": "flowtilla-router",
    "flowtilla-server": "flowtilla-server",
    "flowtilla-workspace-checks": "flowtilla-workspace-checks",
}
DEPS = {
    "flowtilla-api": {"flowtilla-engine", "flowtilla-router"},
    "flowtilla-config": set(),
    "flowtilla-conformance": set(),
    "flowtilla-engine": {"flowtilla-config", "flowtilla-models"},
    "flowtilla-families": {"flowtilla-engine", "flowtilla-models"},
    "flowtilla-hw": set(),
    "flowtilla-models": set(),
    "flowtilla-router": {"flowtilla-config", "flowtilla-engine", "flowtilla-hw"},
    "flowtilla-server": {
        "flowtilla-api",
        "flowtilla-config",
        "flowtilla-engine",
        "flowtilla-families",
        "flowtilla-hw",
        "flowtilla-models",
        "flowtilla-router",
    },
    "flowtilla-workspace-checks": set(),
}
HAS_LIB = {name: True for name in DEPS}
ALL_PKGS = sorted(DEPS)
ENGINE_RDEPS = [
    "flowtilla-api",
    "flowtilla-engine",
    "flowtilla-families",
    "flowtilla-router",
    "flowtilla-server",
]


def no_includers(path):
    return set()


class GoldenRows(unittest.TestCase):
    """The hermetic golden table, rows (1)-(20)."""

    def assert_plan(self, paths, mode, packages, filt, includers=no_includers):
        result = precheck_map.classify(
            paths, PKG_OF_DIR, DEPS, HAS_LIB, includers=includers
        )
        self.assertEqual(result["mode"], mode, msg=f"paths={paths}")
        self.assertEqual(result["packages"], sorted(packages), msg=f"paths={paths}")
        self.assertEqual(
            result["doc_packages"],
            sorted(p for p in packages if HAS_LIB[p]),
            msg=f"paths={paths}",
        )
        self.assertEqual(result["filter"], filt, msg=f"paths={paths}")
        return result

    def test_row_01_no_paths(self):
        self.assert_plan([], "none", [], None)

    def test_row_02_tests_file_is_package_only(self):
        self.assert_plan(
            ["crates/flowtilla-server/tests/basalt_c2_chat_binary.rs"],
            "package",
            ["flowtilla-server", "flowtilla-workspace-checks"],
            "package(=flowtilla-server) | package(=flowtilla-workspace-checks)",
        )

    def test_row_03_tests_data_corpus_is_full(self):
        self.assert_plan(
            ["crates/flowtilla-engine/tests/data/basalt_le4/render_corpus.json"],
            "full",
            ALL_PKGS,
            None,
        )

    def test_row_04_tests_python_helper_is_full(self):
        self.assert_plan(
            ["crates/flowtilla-engine/tests/basalt_la4/tee_engine.py"],
            "full",
            ALL_PKGS,
            None,
        )

    def test_row_05_tests_subdirectory_rs_is_full(self):
        self.assert_plan(
            ["crates/flowtilla-server/tests/support/boot_port.rs"],
            "full",
            ALL_PKGS,
            None,
        )

    def test_row_06_tests_top_level_non_rs_is_full(self):
        self.assert_plan(
            ["crates/flowtilla-engine/tests/notes.md"], "full", ALL_PKGS, None
        )

    def test_row_07_engine_src_is_rdeps(self):
        self.assert_plan(
            ["crates/flowtilla-engine/src/basalt/render.rs"],
            "rdeps",
            ENGINE_RDEPS + ["flowtilla-workspace-checks"],
            "rdeps(flowtilla-engine) | package(=flowtilla-workspace-checks)",
        )

    def test_row_08_server_src_is_rdeps(self):
        self.assert_plan(
            ["crates/flowtilla-server/src/main.rs"],
            "rdeps",
            ["flowtilla-server", "flowtilla-workspace-checks"],
            "rdeps(flowtilla-server) | package(=flowtilla-workspace-checks)",
        )

    def test_row_09_engine_manifest_is_rdeps(self):
        self.assert_plan(
            ["crates/flowtilla-engine/Cargo.toml"],
            "rdeps",
            ENGINE_RDEPS + ["flowtilla-workspace-checks"],
            "rdeps(flowtilla-engine) | package(=flowtilla-workspace-checks)",
        )

    def test_row_10_hw_src_is_rdeps(self):
        self.assert_plan(
            ["crates/flowtilla-hw/src/nvml.rs"],
            "rdeps",
            [
                "flowtilla-api",
                "flowtilla-hw",
                "flowtilla-router",
                "flowtilla-server",
                "flowtilla-workspace-checks",
            ],
            "rdeps(flowtilla-hw) | package(=flowtilla-workspace-checks)",
        )

    def test_row_11_config_src_is_rdeps(self):
        self.assert_plan(
            ["crates/flowtilla-config/src/lib.rs"],
            "rdeps",
            [
                "flowtilla-api",
                "flowtilla-config",
                "flowtilla-engine",
                "flowtilla-families",
                "flowtilla-router",
                "flowtilla-server",
                "flowtilla-workspace-checks",
            ],
            "rdeps(flowtilla-config) | package(=flowtilla-workspace-checks)",
        )

    def test_row_12_workspace_files_are_full(self):
        for path in (
            "Cargo.toml",
            "Cargo.lock",
            "tools/check.sh",
            ".config/nextest.toml",
            "docs/plan.md",
        ):
            with self.subTest(path=path):
                self.assert_plan([path], "full", ALL_PKGS, None)

    def test_row_13_unknown_crate_dir_is_full(self):
        self.assert_plan(
            ["crates/nosuch/src/lib.rs"], "full", ALL_PKGS, None
        )

    def test_row_14_mixed_rdeps_and_package(self):
        self.assert_plan(
            [
                "crates/flowtilla-api/src/x.rs",
                "crates/flowtilla-hw/tests/cuda_map.rs",
            ],
            "rdeps",
            [
                "flowtilla-api",
                "flowtilla-hw",
                "flowtilla-server",
                "flowtilla-workspace-checks",
            ],
            "rdeps(flowtilla-api) | package(=flowtilla-hw) | package(=flowtilla-workspace-checks)",
        )

    def test_row_15_full_wins_over_mapped_paths(self):
        self.assert_plan(
            ["crates/flowtilla-api/src/x.rs", "Cargo.lock"], "full", ALL_PKGS, None
        )

    def test_row_16_includers_join_the_package(self):
        self.assert_plan(
            ["crates/flowtilla-engine/tests/fake_x.rs"],
            "package",
            ["flowtilla-engine", "flowtilla-server", "flowtilla-workspace-checks"],
            "package(=flowtilla-engine) | package(=flowtilla-server) | package(=flowtilla-workspace-checks)",
            includers=lambda path: {"flowtilla-server"},
        )

    def test_row_17_rdeps_part_swallows_the_package_part(self):
        self.assert_plan(
            [
                "crates/flowtilla-server/src/main.rs",
                "crates/flowtilla-server/tests/a.rs",
            ],
            "rdeps",
            ["flowtilla-server", "flowtilla-workspace-checks"],
            "rdeps(flowtilla-server) | package(=flowtilla-workspace-checks)",
        )

    def test_row_18_doc_packages_need_a_lib(self):
        result = self.assert_plan(
            ["crates/flowtilla-engine/src/basalt/render.rs"],
            "rdeps",
            ENGINE_RDEPS + ["flowtilla-workspace-checks"],
            "rdeps(flowtilla-engine) | package(=flowtilla-workspace-checks)",
        )
        self.assertEqual(result["doc_packages"], result["packages"])
        custom_pkg_of_dir = {"x": "x", "y": "y"}
        custom_deps = {"x": set(), "y": {"x"}}
        custom_has_lib = {"x": True, "y": False}
        result = precheck_map.classify(
            ["crates/x/src/a.rs"], custom_pkg_of_dir, custom_deps, custom_has_lib
        )
        self.assertEqual(result["mode"], "rdeps")
        self.assertEqual(result["packages"], ["x", "y"])
        self.assertEqual(result["doc_packages"], ["x"])
        self.assertEqual(result["filter"], "rdeps(x)")

    def test_row_19_workspace_checks_src_is_rdeps_alone(self):
        """flowtilla-workspace-checks has no dependents: its own src change is
        an rdeps of itself alone, and rule 6 does not repeat the package (an
        rdeps part already covers it)."""
        self.assert_plan(
            ["crates/flowtilla-workspace-checks/src/lib.rs"],
            "rdeps",
            ["flowtilla-workspace-checks"],
            "rdeps(flowtilla-workspace-checks)",
        )

    def test_row_20_always_package_absent_adds_nothing(self):
        """Row 18's custom graph, without flowtilla-workspace-checks: rule 6
        adds nothing when the package does not exist in the workspace (the
        throwaway workspaces of test_precheck_sh.py)."""
        custom_pkg_of_dir = {"x": "x", "y": "y"}
        custom_deps = {"x": set(), "y": {"x"}}
        custom_has_lib = {"x": True, "y": False}
        result = precheck_map.classify(
            ["crates/x/src/a.rs"], custom_pkg_of_dir, custom_deps, custom_has_lib
        )
        self.assertEqual(result["mode"], "rdeps")
        self.assertEqual(result["packages"], ["x", "y"])
        self.assertEqual(result["doc_packages"], ["x"])
        self.assertEqual(result["filter"], "rdeps(x)")
        result = precheck_map.classify(
            ["crates/x/tests/a.rs"], custom_pkg_of_dir, custom_deps, custom_has_lib
        )
        self.assertEqual(result["mode"], "package")
        self.assertEqual(result["packages"], ["x"])
        self.assertEqual(result["doc_packages"], ["x"])
        self.assertEqual(result["filter"], "package(=x)")

    def test_reverse_closure_seed_and_dependents(self):
        self.assertEqual(
            precheck_map.reverse_closure(DEPS, {"flowtilla-hw"}),
            {"flowtilla-hw", "flowtilla-router", "flowtilla-server", "flowtilla-api"},
        )
        self.assertEqual(
            precheck_map.reverse_closure(DEPS, {"flowtilla-server"}),
            {"flowtilla-server"},
        )
        self.assertEqual(precheck_map.reverse_closure(DEPS, set()), set())


def nextest_listing(expr=None):
    """(package -> test count) of what `cargo nextest list` selects, no test run."""
    cmd = ["cargo", "nextest", "list"]
    if expr is not None:
        cmd += ["-E", expr]
    cmd += ["--message-format", "json"]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, cwd=REPO_ROOT, timeout=900
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"cargo nextest list {'-E ' + expr if expr else ''} failed: {proc.stderr}"
        )
    counts = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        for suite in obj.get("rust-suites", {}).values():
            if suite.get("testcases"):
                name = suite["package-name"]
                counts[name] = counts.get(name, 0) + len(suite["testcases"])
    return counts


class RealRepo(unittest.TestCase):
    """The non-hermetic tests: the real graph, nextest itself, a throwaway tree."""

    def test_a_workspace_graph_matches_the_brief(self):
        pkg_of_dir, deps, has_lib = precheck_map.workspace_graph(str(REPO_ROOT))
        self.assertEqual(pkg_of_dir, PKG_OF_DIR)
        self.assertEqual(set(has_lib), set(DEPS))
        for pkg in sorted(DEPS):
            self.assertTrue(has_lib.get(pkg), msg=f"{pkg} has no lib target")
            self.assertEqual(
                deps.get(pkg),
                DEPS[pkg],
                msg=f"dependency edges of {pkg} differ from the brief",
            )

    def test_b_nextest_rdeps_matches_reverse_closure(self):
        with_tests = nextest_listing()
        self.assertTrue(with_tests, "no tests listed at all")
        for pkg in sorted(DEPS):
            counts = nextest_listing(f"rdeps({pkg})")
            expected = precheck_map.reverse_closure(DEPS, {pkg}) & set(with_tests)
            self.assertEqual(
                set(counts),
                expected,
                msg=(
                    f"rdeps({pkg}): nextest selects {sorted(counts)}, "
                    f"reverse_closure expects {sorted(expected)}"
                ),
            )
            if pkg in with_tests:
                self.assertGreater(
                    sum(counts.values()),
                    0,
                    msg=f"rdeps({pkg}): 0 tests listed for a package that has tests",
                )

    def test_c_includers_of_finds_path_include(self):
        root = Path(tempfile.mkdtemp(dir=str(TMP_BASE)))
        self.addCleanup(shutil.rmtree, root, True)
        tests_a = root / "crates" / "a" / "tests"
        tests_a.mkdir(parents=True)
        (tests_a / "fake_x.rs").write_text("// the included file\n")
        src_b = root / "crates" / "b" / "src"
        src_b.mkdir(parents=True)
        (src_b / "lib.rs").write_text(
            '#[path = "../../a/tests/fake_x.rs"]\nmod fake_x;\n'
        )
        found = precheck_map.includers_of("crates/a/tests/fake_x.rs", repo=str(root))
        self.assertEqual(found, {"b"})
        (src_b / "inc.rs").write_text('include!("../../a/tests/fake_x.rs");\n')
        found = precheck_map.includers_of("crates/a/tests/fake_x.rs", repo=str(root))
        self.assertEqual(found, {"b"})

    def test_c_includers_of_excludes_the_own_crate(self):
        root = Path(tempfile.mkdtemp(dir=str(TMP_BASE)))
        self.addCleanup(shutil.rmtree, root, True)
        tests_a = root / "crates" / "a" / "tests"
        tests_a.mkdir(parents=True)
        (tests_a / "own_helper.rs").write_text("// own\n")
        src_a = root / "crates" / "a" / "src"
        src_a.mkdir(parents=True)
        (src_a / "lib.rs").write_text(
            '#[path = "../tests/own_helper.rs"]\nmod own_helper;\n'
        )
        found = precheck_map.includers_of("crates/a/tests/own_helper.rs", repo=str(root))
        self.assertEqual(found, set())

    def test_c_includers_of_finds_include_str(self):
        """Review F2: a bare include_str! read of another crate's tests file
        counts; crate c, which never names the file, gives nothing."""
        root = Path(tempfile.mkdtemp(dir=str(TMP_BASE)))
        self.addCleanup(shutil.rmtree, root, True)
        tests_a = root / "crates" / "a" / "tests"
        tests_a.mkdir(parents=True)
        (tests_a / "fake_x.rs").write_text("// the read file\n")
        src_b = root / "crates" / "b" / "src"
        src_b.mkdir(parents=True)
        (src_b / "lib.rs").write_text(
            'const _X: &str = include_str!("../../a/tests/fake_x.rs");\n'
        )
        src_c = root / "crates" / "c" / "src"
        src_c.mkdir(parents=True)
        (src_c / "lib.rs").write_text("pub fn unrelated() {}\n")
        found = precheck_map.includers_of("crates/a/tests/fake_x.rs", repo=str(root))
        self.assertEqual(found, {"b"})

    def test_c_includers_of_finds_a_join_read(self):
        """Review F2: a relative join(...) read naming the file counts."""
        root = Path(tempfile.mkdtemp(dir=str(TMP_BASE)))
        self.addCleanup(shutil.rmtree, root, True)
        tests_a = root / "crates" / "a" / "tests"
        tests_a.mkdir(parents=True)
        (tests_a / "fake_x.rs").write_text("// the read file\n")
        src_b = root / "crates" / "b" / "src"
        src_b.mkdir(parents=True)
        (src_b / "lib.rs").write_text(
            "fn read_it() {\n"
            "    let _ = std::fs::read_to_string(\n"
            '        Path::new(env!("CARGO_MANIFEST_DIR")).join("../a/tests/fake_x.rs"),\n'
            "    );\n"
            "}\n"
        )
        src_c = root / "crates" / "c" / "src"
        src_c.mkdir(parents=True)
        (src_c / "lib.rs").write_text("pub fn unrelated() {}\n")
        found = precheck_map.includers_of("crates/a/tests/fake_x.rs", repo=str(root))
        self.assertEqual(found, {"b"})

    def test_c_includers_of_scans_benches(self):
        """Review F2: a file under benches/ naming the file counts."""
        root = Path(tempfile.mkdtemp(dir=str(TMP_BASE)))
        self.addCleanup(shutil.rmtree, root, True)
        tests_a = root / "crates" / "a" / "tests"
        tests_a.mkdir(parents=True)
        (tests_a / "fake_x.rs").write_text("// the read file\n")
        benches_b = root / "crates" / "b" / "benches"
        benches_b.mkdir(parents=True)
        (benches_b / "read.rs").write_text(
            "fn main() {\n"
            '    let _ = std::fs::read_to_string("../a/tests/fake_x.rs");\n'
            "}\n"
        )
        src_c = root / "crates" / "c" / "src"
        src_c.mkdir(parents=True)
        (src_c / "lib.rs").write_text("pub fn unrelated() {}\n")
        found = precheck_map.includers_of("crates/a/tests/fake_x.rs", repo=str(root))
        self.assertEqual(found, {"b"})


def run_git(repo, *args):
    proc = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True
    )
    if proc.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {proc.stderr}")
    return proc.stdout


class PathsFromBase(unittest.TestCase):
    """_paths_from_base on a throwaway git repo (run 1b).

    Why: a pre-check must never under-select. `git diff --name-only` with
    git's default rename detection prints only the NEW path of a moved file,
    so moving crates/flowtilla-a/src/x.rs to crates/flowtilla-b/src/x.rs
    selects only crate b - crate a, which lost the file, would never be
    tested. The repos are built like the ones in tools/tests/test_owners_
    check.py (local user.name/user.email, one commit) under logs/tmp/ and
    removed again.
    """

    def build_repo(self):
        repo = Path(tempfile.mkdtemp(prefix="precheck-base-", dir=str(TMP_BASE)))
        self.addCleanup(shutil.rmtree, repo, True)
        run_git(repo, "init", "-b", "main")
        run_git(repo, "config", "user.name", "precheck-test")
        run_git(repo, "config", "user.email", "precheck-test@example.invalid")
        return repo

    def write(self, rel, content):
        path = self.repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def test_a_moved_file_lists_both_paths(self):
        """A renamed or moved file selects BOTH crates: with --no-renames the
        diff lists the old path too, so the crate that lost the file is tested
        as well as the crate that gained it."""
        self.repo = self.build_repo()
        self.write("crates/flowtilla-a/src/x.rs", "fn a() {}\nfn b() {}\n")
        run_git(self.repo, "add", "-A")
        run_git(self.repo, "commit", "-m", "base")
        (self.repo / "crates" / "flowtilla-b" / "src").mkdir(parents=True)
        src = "crates/flowtilla-a/src/x.rs"
        dst = "crates/flowtilla-b/src/x.rs"
        run_git(self.repo, "mv", src, dst)
        paths = precheck_map._paths_from_base("HEAD", str(self.repo))
        self.assertIn(src, paths)
        self.assertIn(dst, paths)

    def test_a_deleted_and_an_untracked_file_are_listed(self):
        """A deleted committed file reaches the plan through the diff and an
        untracked file through ls-files --others: neither may drop out."""
        self.repo = self.build_repo()
        self.write("crates/flowtilla-a/src/x.rs", "fn a() {}\n")
        self.write("crates/flowtilla-a/src/y.rs", "fn y() {}\n")
        run_git(self.repo, "add", "-A")
        run_git(self.repo, "commit", "-m", "base")
        (self.repo / "crates" / "flowtilla-a" / "src" / "x.rs").unlink()
        self.write("crates/flowtilla-b/src/new.rs", "fn new() {}\n")
        paths = precheck_map._paths_from_base("HEAD", str(self.repo))
        self.assertIn("crates/flowtilla-a/src/x.rs", paths)
        self.assertIn("crates/flowtilla-b/src/new.rs", paths)


class Cli(unittest.TestCase):
    """The command line: --paths prints the classify dict; failures exit 2."""

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(MAPPER), *args],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
            timeout=300,
        )

    def test_paths_prints_the_classify_json(self):
        paths = ["crates/flowtilla-engine/src/basalt/render.rs"]
        pkg_of_dir, deps, has_lib = precheck_map.workspace_graph(str(REPO_ROOT))
        expected = precheck_map.classify(
            paths,
            pkg_of_dir,
            deps,
            has_lib,
            includers=lambda path: precheck_map.includers_of(path, repo=str(REPO_ROOT)),
        )
        proc = self.run_cli("--paths", *paths, "--repo", ".")
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(json.loads(proc.stdout), expected)
        self.assertEqual(expected["mode"], "rdeps")
        self.assertEqual(
            expected["packages"],
            ENGINE_RDEPS + ["flowtilla-workspace-checks"],
        )
        self.assertEqual(
            expected["doc_packages"],
            ENGINE_RDEPS + ["flowtilla-workspace-checks"],
        )
        self.assertEqual(
            expected["filter"],
            "rdeps(flowtilla-engine) | package(=flowtilla-workspace-checks)",
        )

    def test_row_21_cli_always_selects_workspace_checks(self):
        """Review F1 through the real CLI: flowtilla-workspace-checks has no
        dependency edges, but its tests scan every crate, so a rdeps plan for
        another crate still carries it in packages and filter."""
        proc = self.run_cli(
            "--paths", "crates/flowtilla-router/src/x.rs", "--repo", "."
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        plan = json.loads(proc.stdout)
        self.assertEqual(plan["mode"], "rdeps")
        self.assertIn("flowtilla-workspace-checks", plan["packages"])
        self.assertIn("package(=flowtilla-workspace-checks)", plan["filter"])

    def test_bad_repo_exits_2_never_an_empty_plan(self):
        with tempfile.TemporaryDirectory(dir=str(TMP_BASE)) as plain:
            env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(Path(plain).resolve().parent))
            proc = subprocess.run(
                [sys.executable, str(MAPPER), "--base", "HEAD", "--repo", plain],
                capture_output=True,
                text=True,
                cwd=REPO_ROOT,
                timeout=300,
                env=env,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertEqual(proc.stdout, "")
            self.assertNotEqual(proc.stderr.strip(), "")
        missing = str(REPO_ROOT / "logs" / "tmp" / "no-such-repo-dir")
        proc = self.run_cli("--base", "HEAD", "--repo", missing)
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(proc.stdout, "")
        self.assertNotEqual(proc.stderr.strip(), "")


# The nextest/doctest output shapes the N>0 parser reads (run 2), copied from
# the real tool output: the human Summary line, the 1-test singular, the
# N/M summary nextest prints on a failure, the "no tests to run" error, an
# empty log, and cargo test --doc's "test result:" lines (single and
# multi-binary, with and without failures).
NEXTEST_OK_88 = "     Summary [   0.049s] 88 tests run: 88 passed, 0 skipped\n"
NEXTEST_ONE = "     Summary [   0.150s] 1 test run: 1 passed, 5 skipped\n"
NEXTEST_FAILURE_N_OVER_M = (
    "Summary [  30.663s] 1779/3707 tests run: 1778 passed, 1 failed, 2 skipped\n"
)
NEXTEST_NO_TESTS = "error: no tests to run\n"
NEXTEST_EMPTY = ""
NEXTEST_TWO_SUMMARIES = NEXTEST_OK_88 + NEXTEST_ONE

DOCTEST_WITH_FAILURE = (
    "test result: FAILED. 0 passed; 2 failed; 0 ignored; 0 measured;"
    " 0 filtered out; finished in 0.30s\n"
)
DOCTEST_MULTI_BINARY = (
    "   Doc-tests flowtilla-a\n"
    "\n"
    "running 1 test\n"
    "test src/lib.rs - greet (line 4) ... ok\n"
    "\n"
    "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured;"
    " 0 filtered out; finished in 0.09s\n"
    "\n"
    "   Doc-tests flowtilla-b\n"
    "\n"
    "running 2 tests\n"
    "test src/lib.rs - hello (line 5) ... ok\n"
    "test src/lib.rs - bye (line 9) ... FAILED\n"
    "\n"
    "test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured;"
    " 0 filtered out; finished in 0.12s\n"
)
DOCTEST_NONE = "error: no tests to run\n"
DOCTEST_EMPTY = ""


class CountParsers(unittest.TestCase):
    """The N>0 parser: nextest_count and doctest_count (run 2)."""

    def test_nextest_count_human_form(self):
        self.assertEqual(precheck_map.nextest_count(NEXTEST_OK_88), 88)

    def test_nextest_count_one_test_singular(self):
        self.assertEqual(precheck_map.nextest_count(NEXTEST_ONE), 1)

    def test_nextest_count_counts_n_of_the_n_over_m_form(self):
        # The failure summary "1779/3707 tests run" counts N=1779, not M.
        self.assertEqual(precheck_map.nextest_count(NEXTEST_FAILURE_N_OVER_M), 1779)

    def test_nextest_count_sums_every_summary_line(self):
        self.assertEqual(precheck_map.nextest_count(NEXTEST_TWO_SUMMARIES), 89)

    def test_nextest_count_no_summary_is_zero(self):
        self.assertEqual(precheck_map.nextest_count(NEXTEST_NO_TESTS), 0)

    def test_nextest_count_empty_is_zero(self):
        self.assertEqual(precheck_map.nextest_count(NEXTEST_EMPTY), 0)

    def test_doctest_count_sums_passed_and_failed(self):
        self.assertEqual(precheck_map.doctest_count(DOCTEST_WITH_FAILURE), 2)

    def test_doctest_count_multi_binary_log(self):
        # Two "test result:" lines: (1 passed + 0 failed) + (1 passed + 1 failed).
        self.assertEqual(precheck_map.doctest_count(DOCTEST_MULTI_BINARY), 3)

    def test_doctest_count_no_result_line_is_zero(self):
        self.assertEqual(precheck_map.doctest_count(DOCTEST_NONE), 0)

    def test_doctest_count_empty_is_zero(self):
        self.assertEqual(precheck_map.doctest_count(DOCTEST_EMPTY), 0)


class CountCli(unittest.TestCase):
    """The count CLI (run 2): --nextest-count exits 3 on 0, --doctest-count 0."""

    def run_cli(self, flag, content):
        with tempfile.TemporaryDirectory(dir=str(TMP_BASE)) as plain:
            log = Path(plain) / "out.log"
            log.write_text(content)
            return subprocess.run(
                [sys.executable, str(MAPPER), flag, str(log)],
                capture_output=True,
                text=True,
                cwd=REPO_ROOT,
                timeout=60,
            )

    def test_nextest_count_cli_prints_and_exits_0_when_positive(self):
        proc = self.run_cli("--nextest-count", NEXTEST_OK_88)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(proc.stdout.strip(), "88")

    def test_nextest_count_cli_exits_3_on_zero(self):
        for content in (NEXTEST_NO_TESTS, NEXTEST_EMPTY, NEXTEST_FAILURE_N_OVER_M.replace("1779/3707", "0/3707")):
            with self.subTest(content=content[:40]):
                proc = self.run_cli("--nextest-count", content)
                self.assertEqual(proc.returncode, 3, msg=proc.stderr)
                self.assertEqual(proc.stdout.strip(), "0")

    def test_doctest_count_cli_always_exits_0(self):
        for content, expected in (
            (DOCTEST_MULTI_BINARY, "3"),
            (DOCTEST_NONE, "0"),
            (DOCTEST_EMPTY, "0"),
        ):
            with self.subTest(content=content[:40]):
                proc = self.run_cli("--doctest-count", content)
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertEqual(proc.stdout.strip(), expected)


if __name__ == "__main__":
    unittest.main()
