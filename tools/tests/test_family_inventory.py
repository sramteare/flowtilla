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

REGISTRY_RS = """use crate::deepseek41::engines::basalt::DEEPSEEK41;
use crate::qwen::engines::basalt::QWEN;
use crate::qwen4::engines::basalt::QWEN4;

pub static FAMILIES: &[&dyn DynFamily] = &[&DEEPSEEK41, &QWEN4, &QWEN];

pub const NOT_PORTED: &[&str] = &["ernie55", "mistral5"];

pub fn dialect_for(arch: Option<&str>) -> Result<(), String> {
    if let Some(arch) = arch {
        if NOT_PORTED.contains(&arch) {
            return Err("not ported".to_string());
        }
    }
    Ok(())
}
"""

# Per-family engine stubs: the static's type names the variant, and
# `claims` carries the arch facts the registry-era selector reads.
REGISTRY_DEFAULT = {
    "crates/flowtilla-families/src/registry.rs": REGISTRY_RS,
    "crates/flowtilla-families/src/deepseek41/mod.rs": "",
    "crates/flowtilla-families/src/deepseek41/engines/mod.rs": "",
    "crates/flowtilla-families/src/deepseek41/engines/basalt.rs": """
pub static DEEPSEEK41: DeepSeek41 = DeepSeek41;

pub fn claims(arch: Option<&str>) -> bool {
    if arch == Some("deepseek41") {
        true
    } else {
        false
    }
}
""",
    "crates/flowtilla-families/src/qwen/mod.rs": "",
    "crates/flowtilla-families/src/qwen/engines/mod.rs": "",
    "crates/flowtilla-families/src/qwen/engines/basalt.rs": """
pub static QWEN: Qwen = Qwen;

pub fn claims(arch: Option<&str>) -> bool {
    match arch {
        None | Some("qwen4exp" | "qwen35" | "qwen35moe") => true,
        Some(_) => false,
    }
}
""",
    "crates/flowtilla-families/src/qwen4/mod.rs": "",
    "crates/flowtilla-families/src/qwen4/engines/mod.rs": "",
    "crates/flowtilla-families/src/qwen4/engines/basalt.rs": """
pub static QWEN4: Qwen4 = Qwen4;

pub fn claims(arch: Option<&str>) -> bool {
    match arch {
        None | Some("qwen4exp" | "qwen35" | "qwen35moe") => true,
        Some(_) => false,
    }
}
""",
}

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
    def make_tree(self, files, basalt=True, registry=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        if registry:
            # Registry era: no dialect.rs at all.
            all_files = dict(REGISTRY_DEFAULT)
        else:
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

    def references(self, root, *args):
        return self.inventory(root, *args)["references"]


class TestLexer(TreeCase):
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

    def test_raw_byte_string(self):
        toks = fi.tokenize(r'br"\" DialectKind::Qwen')
        self.assertEqual(toks[0].kind, "string")
        self.assertEqual(toks[1].text, "DialectKind")
        toks = fi.tokenize('br#"x"#')
        self.assertEqual(len(toks), 1)
        self.assertEqual(toks[0].kind, "string")
        self.assertEqual(toks[0].value, "x")

    def test_raw_byte_string_dispatch_found(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": r"""
pub fn f() -> DialectKind {
    let _s = br"\"; DialectKind::Qwen
}
""",
        })
        rows = [d for d in self.dispatch(root)
                if d["file"].endswith("extra.rs")]
        self.assertEqual([(d["kind"], d["family"]) for d in rows],
                         [("enum-construct", "qwen")])

    def test_number_dot_before_ident(self):
        toks = fi.tokenize("self.0.video_pad()")
        idents = [t.text for t in toks if t.kind == "ident"]
        self.assertIn("video_pad", idents)
        self.assertEqual([t.text for t in toks if t.kind == "number"], ["0"])
        # A real float still lexes as one number; `2.` is `2` then `.`.
        toks = fi.tokenize("1.5 + 2.")
        self.assertEqual([t.text for t in toks if t.kind == "number"], ["1.5", "2"])

    def test_char_literals(self):
        toks = fi.tokenize("let a = '{'; let b = '}'; let c = '\\n'; let d = '\\u{1F600}';")
        chars = [t for t in toks if t.kind == "char"]
        self.assertEqual(len(chars), 4)
        self.assertEqual([t.value for t in chars], ["{", "}", "\n", "\U0001F600"])

    def test_parse_enum_variants_with_attribute(self):
        toks = fi.tokenize(
            "pub enum DialectKind { #[default] Qwen, Qwen4, }")
        self.assertEqual(fi.parse_enum_variants(toks, "DialectKind"),
                         ["Qwen", "Qwen4"])

    def test_glob_import_resolves_family(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
use flowtilla_models::qwen_dialect::*;

impl ShapeParser for QwenParser {}
""",
        })
        rows = [d for d in self.dispatch(root)
                if d["file"].endswith("extra.rs") and d["kind"] == "family-impl"]
        self.assertEqual([(d["family"], d["item"]) for d in rows],
                         [("qwen", "impl ShapeParser for QwenParser")])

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

    def test_cfg_test_fn_array_param_semicolon(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
#[cfg(test)]
fn h(a: [u8; 4]) {
    let _ = DialectKind::Qwen;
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
        self.assertEqual(inv["tests"]["qwen"]["test_region_matches"], 1)

    def test_cfg_not_and_any_are_not_test_but_all_is(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
#[cfg(not(test))]
fn not_test() -> DialectKind { DialectKind::Qwen }

#[cfg(any(test, debug_assertions))]
fn any_test() -> DialectKind { DialectKind::Qwen4 }

#[cfg(all(test, debug_assertions))]
fn all_test() -> DialectKind { DialectKind::Qwen }
""",
        })
        inv = self.inventory(root, "--basalt", str(root / "basalt"))
        prod = [d for d in inv["dispatch"]
                if d["file"] == "crates/flowtilla-engine/src/extra.rs"]
        self.assertEqual(sorted((d["kind"], d["family"]) for d in prod),
                         [("enum-construct", "qwen"), ("enum-construct", "qwen4")])
        self.assertEqual(inv["tests"]["qwen"]["test_region_matches"], 1)
        self.assertEqual(inv["tests"]["qwen4"]["test_region_matches"], 0)

    def test_inner_cfg_test_whole_file(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """#![cfg(test)]
pub fn looks_real() -> DialectKind {
    DialectKind::Qwen
}
""",
        })
        inv = self.inventory(root, "--basalt", str(root / "basalt"))
        self.assertFalse(any(d["file"] == "crates/flowtilla-engine/src/extra.rs"
                             for d in inv["dispatch"]))
        self.assertEqual(inv["tests"]["qwen"]["test_region_matches"], 1)

    def test_trailing_lone_hash(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
pub fn real() -> DialectKind {
    DialectKind::Qwen
}
#
""",
        })
        inv = self.inventory(root, "--basalt", str(root / "basalt"))
        prod = [d for d in inv["dispatch"]
                if d["file"] == "crates/flowtilla-engine/src/extra.rs"]
        self.assertEqual([(d["kind"], d["family"]) for d in prod],
                         [("enum-construct", "qwen")])

    def test_cfg_test_mod_tests_in_subdir(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/foo.rs": """
#[cfg(test)]
mod tests;
""",
            "crates/flowtilla-engine/src/foo/tests.rs": """
pub fn looks_real() -> DialectKind {
    DialectKind::Qwen
}
""",
            "crates/flowtilla-engine/src/bar.rs": """
#[cfg(test)]
pub(crate) mod tests;
""",
            "crates/flowtilla-engine/src/bar/tests.rs": """
pub fn looks_real() -> DialectKind {
    DialectKind::Qwen4
}
""",
        })
        inv = self.inventory(root, "--basalt", str(root / "basalt"))
        self.assertFalse(any(d["file"].endswith("/tests.rs")
                             for d in inv["dispatch"]))
        self.assertEqual(inv["tests"]["qwen"]["test_region_matches"], 1)
        self.assertEqual(inv["tests"]["qwen4"]["test_region_matches"], 1)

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

    def test_nested_match_inside_arm(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/basalt/render.rs": """
pub enum RenderTemplate {
    Jinja(String),
}
""",
            "crates/flowtilla-engine/src/extra.rs": """
pub fn pick(d: DialectKind, t: RenderTemplate) -> u8 {
    match d {
        DialectKind::Qwen => match t {
            RenderTemplate::Jinja(_) => 1,
            _ => 0,
        },
        DialectKind::Qwen4 => 2,
    }
}
""",
        })
        rows = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
                if d["file"].endswith("extra.rs") and d["kind"] == "enum-match"]
        self.assertEqual(len(rows), 2)
        self.assertEqual(sorted(r["arms"] for r in rows), [2, 2])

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
use flowtilla_families::qwen4::dialect::Qwen4Parser;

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

    def test_shared_items_caps_and_effort_input(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
use flowtilla_models::qwen_dialect::Caps;
use flowtilla_models::effort::EffortInput;

impl ShapeParser for Caps {}
impl ShapeParser for EffortInput {}

pub fn use_it() {
    let _ = flowtilla_models::qwen_dialect::Caps;
}
""",
        })
        rows = [d for d in self.dispatch(root)
                if d["file"].endswith("extra.rs") and d["kind"] == "family-impl"]
        self.assertEqual([(d["family"], d["item"]) for d in rows],
                         [("shared", "impl ShapeParser for Caps"),
                          ("shared", "impl ShapeParser for EffortInput")])
        refs = [d for d in self.references(root)
                if d["file"].endswith("extra.rs") and d["kind"] == "family-ref"]
        # Both `use` lines and the qualified use in the fn body.
        self.assertEqual([d["family"] for d in refs], ["shared"] * 3)

    def test_dispatch_call_scope(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
pub fn callers() {
    let _ = dialect_for(None);
    let _ = media_dialect(&t);
    let _ = render_text(&m, &r, 1);
}
""",
        })
        rows = [d for d in self.dispatch(root)
                if d["file"].endswith("extra.rs") and d["kind"] == "dispatch-call"]
        self.assertEqual([(d["line"], d["item"]) for d in rows],
                         [(3, "fn callers"), (4, "fn callers")])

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
        rows = [d for d in self.references(root, "--basalt", str(root / "basalt"))
                if d["file"].endswith("extra.rs") and d["kind"] == "family-ref"]
        self.assertEqual([(d["family"]) for d in rows], ["qwen"])

    def test_family_mod(self):
        root = self.make_tree({
            "crates/flowtilla-models/src/lib.rs": """
pub mod qwen_dialect;
pub mod other;
""",
        })
        rows = [d for d in self.references(root, "--basalt", str(root / "basalt"))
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

    def test_family_module_families_crate_one_row(self):
        root = self.make_tree({
            "crates/flowtilla-families/src/qwen/dialect.rs": """
pub fn inside() -> DialectKind {
    DialectKind::Qwen
}
""",
        })
        rows = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
                if d["file"].endswith("qwen/dialect.rs")]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["kind"], "family-module")
        self.assertEqual(rows[0]["line"], 1)
        self.assertEqual(rows[0]["family"], "qwen")

    def test_family_module_families_crate_completion_one_row(self):
        root = self.make_tree({
            "crates/flowtilla-families/src/qwen/completion.rs": """
pub fn inside() -> DialectKind {
    DialectKind::Qwen
}
""",
        })
        rows = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
                if d["file"].endswith("qwen/completion.rs")]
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
        self.assertEqual(sorted((d["kind"], d["family"]) for d in rows),
                         [("pretokenizer-key", "deepseek41"),
                          ("pretokenizer-key", "qwen4")])

    def test_pretokenizer_all_keys_and_unknown_unresolved(self):
        root = self.make_tree({
            "crates/flowtilla-models/src/bpe.rs": """
pub fn from_parts(pre: &str) -> bool {
    pre != "qwen4" || pre != "qwen35" || pre != "joyai-llm"
        || pre != "museglimmer" || pre == "tekken"
}
""",
        })
        rows = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
                if d["file"].endswith("bpe.rs") and d["kind"] == "pretokenizer-key"]
        self.assertEqual(sorted(d["family"] for d in rows),
                         ["deepseek41", "museglimmer", "qwen", "qwen4"])
        inv = self.inventory(root, "--basalt", str(root / "basalt"))
        self.assertIn({"file": "crates/flowtilla-models/src/bpe.rs",
                       "line": 4, "kind": "pretokenizer-key", "name": "tekken"},
                      inv["unresolved"])

    def test_members_from_basalt_and_dict(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
impl ShapeParser for OutputParser {}

pub fn qwen_thing() {
    let name = "qwen";
}
""",
        })
        rows = self.dispatch(root, "--basalt", str(root / "basalt"))
        impl_row = [d for d in rows if d["kind"] == "family-impl"][0]
        # `parser` comes from the RUST_TO_PYTHON dict (ShapeParser).
        self.assertEqual(impl_row["members"], ["parser"])
        # `name` is only in the Basalt `class Dialect` parse: no
        # RUST_TO_PYTHON entry yields it, and the fn name does not
        # contain it as a word sequence either.
        fn_row = [d for d in rows if d["kind"] == "family-fn"][0]
        self.assertIn("name", fn_row["members"])
        # Without Basalt, members come from the dict only.
        rows_no = self.dispatch(root)
        self.assertEqual([d for d in rows_no if d["kind"] == "family-impl"][0]["members"],
                         ["parser"])
        self.assertNotIn("name",
                         [d for d in rows_no if d["kind"] == "family-fn"][0]["members"])

    def test_members_only_from_dispatch_point_region(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/basalt/render.rs": """
pub enum RenderTemplate {
    Jinja(String),
}
""",
            "crates/flowtilla-engine/src/extra.rs": """
pub fn pick(d: DialectKind, t: RenderTemplate) -> bool {
    let _unrelated = effort_level;
    let _caps: ShapeCaps = todo!();
    matches!(d, DialectKind::Qwen)
}

pub fn pick_render(t: RenderTemplate) -> bool {
    let _unrelated = video_pad;
    matches!(t, RenderTemplate::Jinja(_))
}
""",
        })
        rows = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
                if d["file"].endswith("extra.rs") and d["kind"] == "enum-test"]
        by_item = {d["item"]: d["members"] for d in rows}
        # First statement mentions only DialectKind::Qwen: no effort_level,
        # no caps (ShapeCaps), no template (RenderTemplate is a parameter,
        # not the matched enum).
        self.assertEqual(by_item["fn pick"], [])
        # Second statement matches on RenderTemplate, so template only.
        self.assertEqual(by_item["fn pick_render"], ["template"])

    def test_enum_match_members_from_arms_only(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
pub fn pick(d: DialectKind) -> u8 {
    let _unrelated = effort_level;
    match d {
        DialectKind::Qwen => 1,
        DialectKind::Qwen4 => 2,
    }
}
""",
        })
        rows = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
                if d["file"].endswith("extra.rs") and d["kind"] == "enum-match"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["members"], [])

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


class TestProductionRoles(TreeCase):
    def test_roles_family_module_dispatch_reference_shared(self):
        root = self.make_tree({
            "crates/flowtilla-models/src/qwen_dialect.rs": """
use crate::parse::helper;
pub fn inside() {}
""",
            "crates/flowtilla-models/src/parse.rs": """
pub fn helper() {}
""",
            "crates/flowtilla-models/src/lib.rs": """
pub mod qwen_dialect;
""",
            "crates/flowtilla-engine/src/extra.rs": """
pub fn make() -> DialectKind {
    DialectKind::Qwen
}
""",
        })
        inv = self.inventory(root)
        roles = {entry["file"]: entry["role"] for entry in inv["production_files"]}
        self.assertEqual(roles["crates/flowtilla-models/src/qwen_dialect.rs"], "family-module")
        self.assertEqual(roles["crates/flowtilla-engine/src/extra.rs"], "dispatch")
        self.assertEqual(roles["crates/flowtilla-models/src/lib.rs"], "reference")
        self.assertEqual(roles["crates/flowtilla-models/src/parse.rs"], "shared")
        proc = run_script(root)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("- crates/flowtilla-models/src/qwen_dialect.rs (family-module)", proc.stdout)
        self.assertIn("- crates/flowtilla-models/src/parse.rs (shared)", proc.stdout)
        self.assertIn("- crates/flowtilla-models/src/lib.rs (reference)", proc.stdout)

    def test_gate_prints_role_and_role_counts(self):
        # Reuse TestGate's repo builder via a fresh repo here.
        import subprocess as _sp
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        repo = Path(tmp.name) / "repo"
        repo.mkdir()
        def git(*a):
            _sp.run(["git", *a], cwd=str(repo), check=True, capture_output=True,
                    env=clean_env())
        git("init", "-q"); git("config", "user.name", "test"); git("config", "user.email", "t@e.invalid")
        d = repo / "crates/flowtilla-engine/src/basalt/pack/dialect.rs"
        d.parent.mkdir(parents=True, exist_ok=True); d.write_text(DIALECT_RS)
        (repo / "README.md").write_text("hi\n"); git("add", "-A"); git("commit", "-q", "-m", "base")
        f = repo / "crates/flowtilla-engine/src/foo.rs"; f.write_text("pub fn qwen_shape() {}\n")
        git("add", "-A"); git("commit", "-q", "-m", "second")
        proc = run_script(repo, "--gate", "HEAD")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("crates/flowtilla-engine/src/foo.rs: OK (dispatch)", proc.stdout)
        self.assertIn("dispatch: 1", proc.stdout)


class TestStringKey(TreeCase):
    def test_string_key_const_protocol_pretokenizers(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/basalt/pack/file.rs": """
const PROTOCOL_PRETOKENIZERS: [(&str, &str); 1] = [("qwen4", "qwen4")];
""",
        })
        rows = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
                if d["file"].endswith("file.rs") and d["kind"] == "string-key"]
        self.assertEqual([(d["family"], d["item"]) for d in rows],
                         [("qwen4", "const PROTOCOL_PRETOKENIZERS")])

    def test_string_key_arch_lists_are_all(self):
        # dialect.rs itself in the fixture: QWEN_ARCHS and NOT_PORTED
        # are architecture lists, not one family's key.
        root = self.make_tree({}, basalt=True)
        rows = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
                if d["kind"] == "string-key" and d["file"].endswith("dialect.rs")]
        by_item = {d["item"]: d["family"] for d in rows}
        self.assertEqual(by_item.get("const QWEN_ARCHS"), "all")
        self.assertEqual(by_item.get("const NOT_PORTED"), "all")

    def test_string_key_match_arm_and_qwen35_pretokenizer(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
pub fn pick(pre: &str) -> u8 {
    match pre {
        "qwen4" => 1,
        "deepseek41" => 2,
        _ => 0,
    }
}
""",
            "crates/flowtilla-models/src/bpe.rs": """
pub fn from_parts(pre: &str) -> bool {
    pre == "qwen35" || pre == "qwen4"
}
""",
        })
        rows = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
                if d["file"].endswith("extra.rs") and d["kind"] == "string-key"]
        self.assertEqual([(d["family"], d["line"]) for d in rows],
                         [("qwen4", 4), ("deepseek41", 5)])
        pre = [d for d in self.dispatch(root, "--basalt", str(root / "basalt"))
               if d["file"].endswith("bpe.rs") and d["kind"] == "pretokenizer-key"]
        self.assertEqual(sorted(d["family"] for d in pre), ["qwen", "qwen4"])


class TestReferencesSeparated(TreeCase):
    def test_family_ref_and_mod_are_references_not_dispatch(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
pub fn use_it() -> &'static str {
    flowtilla_models::qwen_dialect::VIDEO_PAD
}
""",
            "crates/flowtilla-models/src/lib.rs": """
pub mod qwen_dialect;
""",
        })
        inv = self.inventory(root)
        self.assertIn("references", inv)
        self.assertFalse(any(d["kind"] in ("family-ref", "family-mod")
                             for d in inv["dispatch"]))
        refs = [(d["kind"], d["family"]) for d in inv["references"]
                if d["file"].endswith(("extra.rs", "lib.rs"))]
        self.assertIn(("family-ref", "qwen"), refs)
        self.assertIn(("family-mod", "qwen"), refs)
        # Markdown: separate section with per-kind counts at top of each.
        proc = run_script(root)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("## References", proc.stdout)
        self.assertIn("family-ref: 1", proc.stdout)
        self.assertIn("family-mod: 1", proc.stdout)
        # Dispatch section counts dispatch kinds, not reference kinds.
        dispatch_section = proc.stdout.split("## Production dispatch points")[1].split("## References")[0]
        self.assertNotIn("family-ref", dispatch_section)
        self.assertNotIn("family-mod", dispatch_section)


class TestBasaltDiff(TreeCase):
    def test_basalt_diff_statuses(self):
        root = self.make_tree({}, basalt=True)
        inv = self.inventory(root, "--basalt", str(root / "basalt"))
        by_arch = {r["arch"]: r["status"] for r in inv["basalt"]["rows"]}
        self.assertEqual(by_arch, {
            # Fixture Rust returns DialectKind::Qwen for deepseek41, but
            # Python's class is DeepSeek41: wrong class, not ported.
            "deepseek41": "ported-wrong (python DeepSeek41, rust Qwen)",
            "qwen4exp": "ported (Qwen or Qwen4 by protocol or template)",
            "qwen35": "ported (Qwen or Qwen4 by protocol or template)",
            "None": "ported (Qwen or Qwen4 by protocol or template)",
            "ernie55": "not-ported",     # in Rust NOT_PORTED
            "mistral5": "missing",       # neither
        })
        self.assertEqual(inv["basalt"]["rust_only"], [])

    def test_no_dialect_for_branches_exits_2(self):
        root = self.make_tree({}, basalt=False)
        stub = root / "basalt" / "serve" / "models" / "__init__.py"
        stub.parent.mkdir(parents=True, exist_ok=True)
        stub.write_text('''class Dialect:
    video_pad = ""

def dialect_for(arch):
    match arch:
        case "deepseek41":
            return DeepSeek41()
        case _:
            return Qwen()
''')
        proc = run_script(root, "--basalt", str(root / "basalt"))
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn(
            "basalt: no dialect_for branches parsed from serve/models/__init__.py",
            proc.stderr)

    def test_basalt_diff_compares_returned_variant(self):
        dialect = """pub enum DialectKind {
    Qwen,
    Gemma4,
    DeepSeek41,
}

const NOT_PORTED: [&str; 1] = ["ernie55"];
const QWEN_ARCHS: [&str; 2] = ["qwen4exp", "qwen35"];

pub fn dialect_for(arch: Option<&str>) -> Result<DialectKind, String> {
    if let Some(arch) = arch {
        if arch == "deepseek41" {
            return Ok(DialectKind::Qwen);
        }
        if arch == "gemma4" {
            return Ok(DialectKind::Gemma4);
        }
    }
    Ok(DialectKind::Qwen)
}

#[cfg(test)]
mod tests {
    #[test]
    fn fake() {
        let _ = dialect_for(Some("mistral5"));
    }
}
"""
        root = self.make_tree(
            {"crates/flowtilla-engine/src/basalt/pack/dialect.rs": dialect},
            basalt=False)
        stub = root / "basalt" / "serve" / "models" / "__init__.py"
        stub.parent.mkdir(parents=True, exist_ok=True)
        stub.write_text(BASALT_INIT.replace(
            '    if arch == "ernie55":',
            '    if arch == "gemma4":\n'
            '        from serve.models.gemma4 import Gemma4\n'
            '        return Gemma4()\n'
            '    if arch == "ernie55":'))
        inv = self.inventory(root, "--basalt", str(root / "basalt"))
        by_arch = {r["arch"]: r["status"] for r in inv["basalt"]["rows"]}
        self.assertEqual(by_arch["deepseek41"],
                         "ported-wrong (python DeepSeek41, rust Qwen)")
        self.assertEqual(by_arch["gemma4"], "ported")
        self.assertEqual(by_arch["qwen4exp"],
                         "ported (Qwen or Qwen4 by protocol or template)")
        self.assertEqual(by_arch["None"],
                         "ported (Qwen or Qwen4 by protocol or template)")
        # Test-region occurrences must not count as Rust architectures.
        self.assertNotIn("mistral5", inv["basalt"]["rust_only"])

    def _basalt_git_repo(self, root, tag):
        import subprocess as _sp
        basalt = root / "basalt"
        (basalt / "serve" / "models").mkdir(parents=True, exist_ok=True)
        (basalt / "serve" / "models" / "__init__.py").write_text(BASALT_INIT)

        def git(*a):
            _sp.run(["git", *a], cwd=str(basalt), check=True, capture_output=True,
                    env=clean_env())
        git("init", "-q"); git("config", "user.name", "test")
        git("config", "user.email", "t@e.invalid")
        git("add", "-A"); git("commit", "-q", "-m", "basalt")
        git("tag", tag)
        return basalt

    def test_basalt_git_describe_in_header_and_warning(self):
        root = self.make_tree({}, basalt=False)
        basalt = self._basalt_git_repo(root, "v0.10.0")
        proc = run_script(root, "--basalt", str(basalt))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        section = proc.stdout.split("## Basalt diff")[1]
        self.assertIn("v0.10.0", section.splitlines()[0])
        self.assertNotIn("warning", section)
        root2 = self.make_tree({}, basalt=False)
        basalt2 = self._basalt_git_repo(root2, "v0.9.0")
        proc2 = run_script(root2, "--basalt", str(basalt2))
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        section2 = proc2.stdout.split("## Basalt diff")[1]
        self.assertIn("v0.9.0", section2.splitlines()[0])
        self.assertIn("warning", section2.lower())

    def test_no_basalt_skips(self):
        root = self.make_tree({}, basalt=False)
        proc = run_script(root)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("skipped: no --basalt and BASALT_REF unset", proc.stdout)

    def test_bad_basalt_exits_2(self):
        root = self.make_tree({}, basalt=False)
        proc = run_script(root, "--basalt", str(root / "nope"))
        self.assertEqual(proc.returncode, 2)


class TestSharedCapabilities(TreeCase):
    def test_super_imports_resolved_full_path(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/basalt/pack/dialect.rs": """
pub enum DialectKind {
    Qwen,
    Qwen4,
    Gemma4,
}
""",
            "crates/flowtilla-engine/src/basalt/render.rs": """
pub struct RenderModel;
pub enum RenderTemplate {}
pub fn caps_json() {}
""",
            "crates/flowtilla-engine/src/basalt/render/gemma4.rs": """
use super::{RenderModel, RenderTemplate};
use crate::outcome::EngineError;

pub fn caps_json() {
    super::caps_json();
}

pub fn render_model() -> Option<RenderModel> {
    None
}
""",
        })
        inv = self.inventory(root)
        shared = inv["shared"]["gemma4"]
        self.assertIn("flowtilla_engine::basalt::render::RenderModel", shared)
        self.assertIn("flowtilla_engine::basalt::render::RenderTemplate", shared)
        self.assertIn("flowtilla_engine::basalt::render::caps_json", shared)
        self.assertIn("flowtilla_engine::outcome::EngineError", shared)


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
        self.assertEqual(set(payload), {"families", "dispatch", "references",
                                        "production_files",
                                        "unresolved", "shared", "tests", "basalt", "gate"})


class TestRegistry(TreeCase):
    def test_families_from_families_array_in_order(self):
        root = self.make_tree({
            "crates/flowtilla-engine/src/extra.rs": """
pub fn make() -> DialectKind {
    DialectKind::Qwen4
}
""",
        }, registry=True)
        inv = self.inventory(root)
        self.assertEqual(
            [(f["variant"], f["key"]) for f in inv["families"]],
            [("DeepSeek41", "deepseek41"), ("Qwen4", "qwen4"), ("Qwen", "qwen")])
        self.assertEqual([f["key"] for f in inv["families"]],
                         ["deepseek41", "qwen4", "qwen"])
        rows = [d for d in inv["dispatch"] if d["file"].endswith("extra.rs")]
        self.assertEqual([(d["kind"], d["family"]) for d in rows],
                         [("enum-construct", "qwen4")])

    def test_parse_families_array_and_variants(self):
        toks = fi.tokenize(REGISTRY_RS)
        self.assertEqual(fi.parse_families_array(toks),
                         ["DEEPSEEK41", "QWEN4", "QWEN"])
        self.assertIsNone(fi.parse_families_array(fi.tokenize("fn f() {}")))

    def test_registry_not_ported_and_claims_in_basalt_diff(self):
        root = self.make_tree({}, registry=True)
        inv = self.inventory(root, "--basalt", str(root / "basalt"))
        by_arch = {r["arch"]: r["status"] for r in inv["basalt"]["rows"]}
        self.assertEqual(by_arch, {
            # Claims `arch == Some("deepseek41")` names this family.
            "deepseek41": "ported",
            # Qwen arch set from the qwen/qwen4 `claims` match arms.
            "qwen4exp": "ported (Qwen or Qwen4 by protocol or template)",
            "qwen35": "ported (Qwen or Qwen4 by protocol or template)",
            # Registry `dialect_for` starts with `if let Some(arch)`.
            "None": "ported (Qwen or Qwen4 by protocol or template)",
            # NOT_PORTED from registry.rs (mistral5 is registry-only).
            "ernie55": "not-ported",
            "mistral5": "not-ported",
        })
        # qwen35moe is in the claims' arch set but no Python branch.
        self.assertEqual(inv["basalt"]["rust_only"], ["qwen35moe"])

    def test_registry_arch_map(self):
        root = self.make_tree({}, registry=True)
        self.assertEqual(fi._rust_dialect_for_arch_map(root), {
            "ernie55": None,
            "mistral5": None,
            "qwen4exp": "qwen",
            "qwen35": "qwen",
            "qwen35moe": "qwen",
            "deepseek41": "deepseek41",
        })

    def test_old_dialect_layout_still_supported(self):
        # Intentional fallback: pre-T2.5 trees (e.g. --gate revs) have
        # only the DialectKind enum, no registry.
        root = self.make_tree({})
        inv = self.inventory(root)
        self.assertEqual(
            [(f["variant"], f["key"]) for f in inv["families"]],
            [("Qwen", "qwen"), ("Qwen4", "qwen4")])

    def test_missing_registry_and_dialect_exits_2(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        extra = root / "crates/flowtilla-engine/src/extra.rs"
        extra.parent.mkdir(parents=True)
        extra.write_text("pub fn f() {}\n")
        proc = run_script(root)
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("crates/flowtilla-families/src/registry.rs", proc.stderr)
        self.assertIn("crates/flowtilla-engine/src/basalt/pack/dialect.rs", proc.stderr)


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

    def _repo_with_edit(self, first, second):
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
        path = repo / "crates/flowtilla-engine/src/foo.rs"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(first)
        self._git(repo, "add", "-A")
        self._git(repo, "commit", "-q", "-m", "base")
        path.write_text(second)
        self._git(repo, "add", "-A")
        self._git(repo, "commit", "-q", "-m", "second")
        return repo

    def test_gate_delete_production_add_test_is_missing(self):
        repo = self._repo_with_edit(
            "pub fn real() -> DialectKind {\n"
            "    DialectKind::Qwen\n"
            "}\n"
            "\n"
            "#[cfg(test)]\n"
            "fn in_test() {\n"
            "    let _ = DialectKind::Qwen4;\n"
            "}\n",
            "#[cfg(test)]\n"
            "fn in_test() {\n"
            "    let _ = DialectKind::Qwen4;\n"
            "    let _ = DialectKind::Qwen;\n"
            "}\n")
        proc = run_script(repo, "--gate", "HEAD")
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("crates/flowtilla-engine/src/foo.rs: MISSING", proc.stdout)

    def test_gate_added_content_line_plus_plus_is_checked(self):
        repo = self._repo_with_edit(
            "#[cfg(test)]\n"
            "fn in_test() {\n"
            "    let _ = DialectKind::Qwen4;\n"
            "}\n",
            "#[cfg(test)]\n"
            "fn in_test() {\n"
            "    let _ = DialectKind::Qwen4;\n"
            "++x\n"
            "}\n")
        proc = run_script(repo, "--gate", "HEAD")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("crates/flowtilla-engine/src/foo.rs: test", proc.stdout)


if __name__ == "__main__":
    unittest.main()
