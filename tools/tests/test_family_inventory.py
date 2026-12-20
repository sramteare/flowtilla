#!/usr/bin/env python3
"""Tests for tools/family_inventory.py, on small synthetic trees.

Run: python3 -m unittest discover -s tools/tests -p 'test_family_inventory.py'
"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "tools" / "family_inventory.py"

_spec = importlib.util.spec_from_file_location("family_inventory", SCRIPT)
fi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fi)

DIALECT_RS = """pub enum DialectKind {
    Qwen,
    Qwen4,
}

impl DialectKind {
    pub fn video_pad(self) -> &'static str {
        match self {
            Self::Qwen => "q",
            Self::Qwen4 => "q4",
        }
    }
}

const NOT_PORTED: [&str; 1] = ["ernie55"];
const QWEN_ARCHS: [&str; 2] = ["qwen4exp", "qwen35"];

pub fn dialect_for(arch: Option<&str>) -> DialectKind {
    if let Some(arch) = arch {
        if arch == "deepseek41" {
            return DialectKind::Qwen;
        }
        if arch == "qwen35" {
            return DialectKind::Qwen;
        }
    }
    DialectKind::Qwen
}
"""

BASALT_INIT = '''class Dialect:
    name = ""
    video_pad = ""
    video_max_tokens = 0
    reasoning_close = ""

    def template(self):
        pass

    def parser(self):
        pass

    def effort_level(self):
        pass


def dialect_for(arch, template=None, protocol=None):
    if arch == "deepseek41":
        from serve.models.deepseek41 import DeepSeek41
        return DeepSeek41()
    if arch in ("qwen4exp", "qwen35", None):
        from serve.models.qwen import Qwen
        return Qwen()
    if arch == "ernie55":
        from serve.models.ernie55 import Ernie55
        return Ernie55()
    if arch == "mistral5":
        from serve.models.mistral5 import Mistral5
        return Mistral5()
    raise ValueError("no dialect")
'''


def clean_env():
    env = dict(os.environ)
    for key in [k for k in env if k.startswith("GIT_")]:
        del env[key]
    env.pop("BASALT_REF", None)
    return env


def run_script(root, *args, env=None):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(root), *args],
        capture_output=True, text=True, env=env or clean_env())


class TreeCase(unittest.TestCase):
    def make_tree(self, files, basalt=True):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        all_files = {
            "crates/flowtilla-engine/src/basalt/pack/dialect.rs": DIALECT_RS,
        }
        all_files.update(files)
        for rel, content in all_files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        if basalt:
            basalt_init = root / "basalt" / "serve" / "models" / "__init__.py"
            basalt_init.parent.mkdir(parents=True, exist_ok=True)
            basalt_init.write_text(BASALT_INIT)
        return root

    def inventory(self, root, *args):
        proc = run_script(root, *args, "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def dispatch(self, root, *args):
        return self.inventory(root, *args)["dispatch"]


class TestLexer(unittest.TestCase):
    def test_line_comment_not_tokenized(self):
        toks = fi.tokenize("// DialectKind::Qwen\nfn f() {}")
        self.assertEqual([t.text for t in toks], ["fn", "f", "(", ")", "{", "}"])

    def test_nested_block_comment(self):
        toks = fi.tokenize("/* /* DialectKind::Qwen */ still comment */ fn f() {}")
        self.assertEqual([t.text for t in toks], ["fn", "f", "(", ")", "{", "}"])

    def test_string_literal_single_token(self):
        toks = fi.tokenize('let s = "DialectKind::Qwen } {";')
        strings = [t for t in toks if t.kind == "string"]
        self.assertEqual(len(strings), 1)
        self.assertEqual(strings[0].value, "DialectKind::Qwen } {")
        self.assertEqual([t.text for t in toks].count("}"), 0)

    def test_raw_string_one_and_two_hashes(self):
        for src, want in [('r#"DialectKind::Qwen"#', "DialectKind::Qwen"),
                          ('r##"a"b"##', 'a"b')]:
            toks = fi.tokenize(src)
            self.assertEqual(len(toks), 1)
            self.assertEqual(toks[0].kind, "string")
            self.assertEqual(toks[0].value, want)

    def test_byte_string(self):
        toks = fi.tokenize('b"DialectKind::Qwen"')
        self.assertEqual(len(toks), 1)
        self.assertEqual(toks[0].kind, "string")

    def test_char_literals(self):
        toks = fi.tokenize("let a = '{'; let b = '}'; let c = '\\n'; let d = '\\u{1F600}';")
        chars = [t for t in toks if t.kind == "char"]
        self.assertEqual(len(chars), 4)
        self.assertEqual([t.value for t in chars], ["{", "}", "\n", "\U0001F600"])

    def test_lifetime_is_not_char(self):
        toks = fi.tokenize("fn f<'a>(x: &'a str) -> &'a str { x }")
        self.assertFalse(any(t.kind == "char" for t in toks))
        self.assertIn("a", [t.text for t in toks])


class TestTestRegions(TreeCase):
    def test_cfg_test_mod_goes_to_tests_not_production(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
pub fn real() -> DialectKind {
    DialectKind::Qwen
}

#[cfg(test)]
mod tests {
    #[test]
    fn in_test() {
        let _ = match DialectKind::Qwen {
            DialectKind::Qwen => 1,
            DialectKind::Qwen4 => 2,
        };
    }
}
""",
        })
        inv = self.inventory(root, "--basalt", str(root / "basalt"))
        prod = [d for d in inv["dispatch"]
                if d["file"] == "crates/flowtilla-engine/src/extra.rs"]
        self.assertEqual([(d["kind"], d["family"]) for d in prod],
                         [("enum-construct", "qwen")])
        # Scrutinee + Qwen arm (qwen x2) and the Qwen4 arm (qwen4 x1).
        self.assertEqual(inv["tests"]["qwen"]["test_region_matches"], 2)
        self.assertEqual(inv["tests"]["qwen4"]["test_region_matches"], 1)

    def test_braces_in_strings_and_chars_do_not_end_test_region(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
#[cfg(test)]
mod tests {
    #[test]
    fn in_test() {
        let s = "}";
        let c = '{';
        let _ = DialectKind::Qwen4;
    }
}

pub fn after() -> DialectKind {
    DialectKind::Qwen4
}
""",
        })
        inv = self.inventory(root, "--basalt", str(root / "basalt"))
        prod = [d for d in inv["dispatch"]
                if d["file"] == "crates/flowtilla-engine/src/extra.rs"]
        self.assertEqual([(d["kind"], d["family"]) for d in prod],
                         [("enum-construct", "qwen4")])
        self.assertEqual(inv["tests"]["qwen4"]["test_region_matches"], 1)

    def test_cfg_test_mod_file_is_a_test_file_entirely(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
#[cfg(test)]
mod foo;
""",
            "crates/flowtilla-engine/src/foo.rs": """
pub fn looks_real() -> DialectKind {
    DialectKind::Qwen
}
""",
        })
        inv = self.inventory(root, "--basalt", str(root / "basalt"))
        self.assertFalse(any(d["file"] == "crates/flowtilla-engine/src/foo.rs"
                             for d in inv["dispatch"]))
        self.assertEqual(inv["tests"]["qwen"]["test_region_matches"], 1)

    def test_two_cfg_test_items_in_one_file(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
#[cfg(test)]
fn first_test() {
    let _ = DialectKind::Qwen;
}

#[cfg(test)]
fn second_test() {
    let _ = DialectKind::Qwen4;
}

pub fn real() -> DialectKind {
    DialectKind::Qwen
}
""",
        })
        inv = self.inventory(root, "--basalt", str(root / "basalt"))
        prod = [d for d in inv["dispatch"]
                if d["file"] == "crates/flowtilla-engine/src/extra.rs"]
        self.assertEqual([(d["kind"], d["family"]) for d in prod],
                         [("enum-construct", "qwen")])
        self.assertEqual(inv["tests"]["qwen"]["test_region_matches"], 1)
        self.assertEqual(inv["tests"]["qwen4"]["test_region_matches"], 1)


class TestDispatchKinds(TreeCase):
    def test_enum_match(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
pub fn pick(d: DialectKind) -> u8 {
    match d {
        DialectKind::Qwen => 1,
        DialectKind::Qwen4 => 2,
    }
}
""",
        })
        rows = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
                if d["file"].endswith("extra.rs")]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["kind"], "enum-match")
        self.assertEqual(rows[0]["family"], "all")
        self.assertEqual(rows[0]["arms"], 2)
        self.assertEqual(rows[0]["item"], "fn pick")

    def test_enum_test_comparison_and_matches(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
pub fn is_qwen4(d: DialectKind) -> bool {
    if d == DialectKind::Qwen4 {
        return true;
    }
    matches!(d, DialectKind::Qwen)
}
""",
        })
        rows = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
                if d["file"].endswith("extra.rs") and d["kind"] == "enum-test"]
        self.assertEqual([(d["kind"], d["family"]) for d in rows],
                         [("enum-test", "qwen4"), ("enum-test", "qwen")])

    def test_enum_construct(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
pub fn make() -> DialectKind {
    DialectKind::Qwen4
}
""",
        })
        rows = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
                if d["file"].endswith("extra.rs")]
        self.assertEqual([(d["kind"], d["family"]) for d in rows],
                         [("enum-construct", "qwen4")])

    def test_family_fn_qwen4_not_qwen(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
pub fn qwen4_shape_model() {}
pub fn qwen_effort() {}
""",
        })
        rows = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
                if d["file"].endswith("extra.rs")]
        self.assertEqual([(d["kind"], d["family"], d["item"]) for d in rows],
                         [("family-fn", "qwen4", "fn qwen4_shape_model"),
                          ("family-fn", "qwen", "fn qwen_effort")])

    def test_aliases(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        dialect = root / "crates/flowtilla-engine/src/basalt/pack/dialect.rs"
        dialect.parent.mkdir(parents=True, exist_ok=True)
        dialect.write_text("pub enum DialectKind {\n    Qwen,\n    DeepSeek41,\n    MuseGlimmer,\n}\n")
        extra = root / "crates/flowtilla-engine/src/extra.rs"
        extra.parent.mkdir(parents=True, exist_ok=True)
        extra.write_text("pub fn glimmer_meta() {}\npub fn deepseek_thing() {}\n")
        rows = [d for d in self.dispatch(root) if d["file"].endswith("extra.rs")]
        self.assertEqual([(d["kind"], d["family"]) for d in rows],
                         [("family-fn", "museglimmer"), ("family-fn", "deepseek41")])

    def test_family_impl_import_resolved(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
use flowtilla_models::qwen4_dialect::Qwen4Parser;

impl ShapeParser for Qwen4Parser {}
""",
        })
        rows = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
                if d["file"].endswith("extra.rs") and d["kind"] == "family-impl"]
        self.assertEqual([(d["family"], d["item"]) for d in rows],
                         [("qwen4", "impl ShapeParser for Qwen4Parser")])

    def test_family_impl_known_items(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
use flowtilla_models::parse::OutputParser;

impl ShapeParser for OutputParser {}
""",
        })
        rows = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
                if d["file"].endswith("extra.rs") and d["kind"] == "family-impl"]
        self.assertEqual([(d["family"], d["item"]) for d in rows],
                         [("qwen", "impl ShapeParser for OutputParser")])

    def test_unresolved_impl(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
impl ShapeParser for Mystery {}
""",
        })
        inv = self.inventory(root, "--basalt", str(root / "basalt"))
        rows = [d for d in inv["dispatch"]
                if d["file"].endswith("extra.rs") and d["kind"] == "family-impl"]
        self.assertEqual([(d["family"], d["item"]) for d in rows],
                         [("?", "impl ShapeParser for Mystery")])
        self.assertIn({"file": "crates/flowtilla-engine/src/extra.rs",
                       "line": 2, "kind": "family-impl", "name": "Mystery"},
                      inv["unresolved"])

    def test_family_const(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
pub const QWEN_ARCHS: [&str; 1] = ["qwen35"];
pub const PLAIN: MediaDialect = MediaDialect;
""",
        })
        inv = self.inventory(root, "--basalt", str(root / "basalt"))
        rows = [d for d in inv["dispatch"]
                if d["file"].endswith("extra.rs") and d["kind"] == "family-const"]
        self.assertEqual([(d["family"], d["item"]) for d in rows],
                         [("qwen", "const QWEN_ARCHS"), ("?", "const PLAIN")])
        self.assertIn("PLAIN", [u["name"] for u in inv["unresolved"]])

    def test_family_ref(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
pub fn use_it() -> &'static str {
    flowtilla_models::qwen_dialect::VIDEO_PAD
}
""",
        })
        rows = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
                if d["file"].endswith("extra.rs") and d["kind"] == "family-ref"]
        self.assertEqual([(d["family"]) for d in rows], ["qwen"])

    def test_family_mod(self):
        root = self.make_tree({
            "crates/flowtilla-models/src/lib.rs": """
pub mod qwen_dialect;
pub mod other;
""",
        })
        rows = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
                if d["file"].endswith("lib.rs")]
        self.assertEqual([(d["kind"], d["family"], d["item"]) for d in rows],
                         [("family-mod", "qwen", "mod qwen_dialect")])

    def test_family_module_one_row(self):
        root = self.make_tree({
            "crates/flowtilla-models/src/qwen_dialect.rs": """
pub fn inside() -> DialectKind {
    DialectKind::Qwen
}
""",
        })
        rows = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
                if d["file"].endswith("qwen_dialect.rs")]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["kind"], "family-module")
        self.assertEqual(rows[0]["line"], 1)
        self.assertEqual(rows[0]["family"], "qwen")

    def test_pretokenizer_key(self):
        root = self.make_tree({
            "crates/flowtilla-models/src/bpe.rs": """
pub fn from_parts(pre: &str) -> bool {
    pre == "qwen4" || pre == "joyai-llm"
}
""",
        })
        rows = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
                if d["file"].endswith("bpe.rs")]
        self.assertEqual([(d["kind"], d["family"]) for d in rows],
                         [("pretokenizer-key", "qwen4")])

    def test_members_from_basalt_and_dict(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
impl ShapeParser for OutputParser {}

pub fn video_pad(self) -> &'static str {
    match self {
        Self::Qwen => "q",
        Self::Qwen4 => "q4",
    }
}
""",
        })
        rows = self.dispatch(root, "--basalt", str(root / "basalt"))
        impl_row = [d for d in rows if d["kind"] == "family-impl"][0]
        self.assertEqual(impl_row["members"], ["parser"])
        # Without Basalt, members come from the dict only.
        rows_no = self.dispatch(root)
        self.assertEqual([d for d in rows_no if d["kind"] == "family-impl"][0]["members"],
                         ["parser"])

    def test_self_match_in_impl(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
impl DialectKind {
    pub fn video_pad(self) -> &'static str {
        match self {
            Self::Qwen => "q",
            Self::Qwen4 => "q4",
        }
    }
}
""",
        })
        rows = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
                if d["file"].endswith("extra.rs")]
        self.assertEqual([(d["kind"], d["family"], d["arms"]) for d in rows],
                         [("enum-match", "all", 2)])
        self.assertIn("video_pad", rows[0]["members"])


class TestBasaltDiff(TreeCase):
    def test_basalt_diff_statuses(self):
        root = self.make_tree({}, basalt=True)
        inv = self.inventory(root, "--basalt", str(root / "basalt"))
        by_arch = {r["arch"]: r["status"] for r in inv["basalt"]["rows"]}
        self.assertEqual(by_arch, {
            "deepseek41": "ported",      # arch == "deepseek41" in Rust
            "qwen4exp": "ported",        # in Rust QWEN_ARCHS
            "qwen35": "ported",
            "ernie55": "not-ported",     # in Rust NOT_PORTED
            "mistral5": "missing",       # neither
        })
        self.assertEqual(inv["basalt"]["rust_only"], [])

    def test_no_basalt_skips(self):
        root = self.make_tree({}, basalt=False)
        proc = run_script(root)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("skipped: no --basalt and BASALT_REF unset", proc.stdout)

    def test_bad_basalt_exits_2(self):
        root = self.make_tree({}, basalt=False)
        proc = run_script(root, "--basalt", str(root / "nope"))
        self.assertEqual(proc.returncode, 2)


class TestDeterminism(TreeCase):
    def test_two_runs_identical_and_no_absolute_paths(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
pub fn qwen_shape() -> DialectKind {
    DialectKind::Qwen
}
""",
        })
        first = run_script(root, "--basalt", str(root / "basalt"))
        second = run_script(root, "--basalt", str(root / "basalt"))
        self.assertEqual(first.returncode, 0)
        self.assertEqual(first.stdout, second.stdout)
        self.assertNotIn(str(root), first.stdout)
        first_json = run_script(root, "--json")
        second_json = run_script(root, "--json")
        self.assertEqual(first_json.stdout, second_json.stdout)
        payload = json.loads(first_json.stdout)
        self.assertEqual(set(payload), {"families", "dispatch", "production_files",
                                        "unresolved", "shared", "tests", "basalt", "gate"})


class TestGate(unittest.TestCase):
    def _git(self, repo, *args):
        proc = subprocess.run(["git", *args], cwd=str(repo), capture_output=True,
                              text=True, env=clean_env())
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc

    def _repo(self, second_file, second_content):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        repo = Path(tmp.name) / "repo"
        repo.mkdir()
        self._git(repo, "init", "-q")
        self._git(repo, "config", "user.name", "test")
        self._git(repo, "config", "user.email", "test@example.invalid")
        dialect = repo / "crates/flowtilla-engine/src/basalt/pack/dialect.rs"
        dialect.parent.mkdir(parents=True, exist_ok=True)
        dialect.write_text(DIALECT_RS)
        (repo / "README.md").write_text("hi\n")
        self._git(repo, "add", "-A")
        self._git(repo, "commit", "-q", "-m", "base")
        if second_file is not None:
            path = repo / second_file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(second_content)
            self._git(repo, "add", "-A")
            self._git(repo, "commit", "-q", "-m", "second")
        return repo

    def test_gate_passes_for_dispatch_file(self):
        repo = self._repo("crates/flowtilla-engine/src/foo.rs",
                          "pub fn qwen_shape() {}\n")
        proc = run_script(repo, "--gate", "HEAD")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("crates/flowtilla-engine/src/foo.rs: OK", proc.stdout)

    def test_gate_fails_when_file_is_not_a_dispatch_point(self):
        repo = self._repo("crates/flowtilla-engine/src/foo.rs",
                          "pub fn nothing_here() {}\n")
        proc = run_script(repo, "--gate", "HEAD")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("crates/flowtilla-engine/src/foo.rs: MISSING", proc.stdout)

    def test_gate_fails_on_commit_touching_no_src(self):
        repo = self._repo("README.md", "changed\n")
        proc = run_script(repo, "--gate", "HEAD")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("no production file touched; wrong revision?", proc.stdout)

    def test_gate_unknown_revision_exits_2(self):
        repo = self._repo(None, None)
        proc = run_script(repo, "--gate", "deadbeefdeadbeef")
        self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
