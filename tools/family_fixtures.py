#!/usr/bin/env python3
"""Coverage fixtures for the `flowtilla-families` registry: Python's selector
and the nine ported dialects' `DialectSpec` values.

The Python reference tree comes from the environment and nowhere else:
`$BASALT_REF` must name the Basalt v0.10.0 @ a4cfc94f7 checkout (the one
with `.venv/bin/python`). There is no default path - the tool refuses to
guess one. No dialect value is typed here: selector expectations come from
calling `serve.models.dialect_for`, spec values from `getattr` on Python
instances, and the two Qwen templates from the Rust tests' `registry.rs`,
read from disk - so a special-token value never appears in this file.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/family_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the files
on disk (exit 1 naming the differing file); regenerate, never edit by hand.
"""

import argparse
import inspect
import json
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/family_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the Basalt v0.10.0 @ a4cfc94f7 checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/family_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
sys.path.insert(0, str(ROOT))

from serve.models import dialect_for
from serve.models.qwen4 import QWEN4_PROTOCOL

REPO = Path(__file__).resolve().parents[1]
REGISTRY_RS = REPO / "crates/flowtilla-families/tests/registry.rs"
OUT_SELECTOR = REPO / "crates/flowtilla-families/tests/data/selector.json"
OUT_SPECS = REPO / "crates/flowtilla-families/tests/data/specs.json"
REL_SCRIPT = "tools/family_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/family_fixtures.py"

# The Python classes Rust ports. Any other class `dialect_for` returns is a
# family Rust does not port.
PORTED_CLASSES = {"Qwen", "Qwen4", "DeepSeek41", "Ernie55", "Gemma4", "Glm5Next", "Hy4Flash", "Inkling2", "MuseGlimmer", "Mistral5"}

# `DialectSpec`'s fields, in `crates/flowtilla-engine/src/family.rs` order.
SPEC_FIELDS = (
    "name",
    "stop_texts",
    "reasoning_close",
    "reasoning_wrap_up",
    "answer_lead",
    "reasoning_ban",
    "forced_call_ends_reply",
    "nothink_lead",
    "call_newlines",
    "thinks_in_blocks",
    "minimal_effort",
    "image_pad",
    "image_start",
    "video_pad",
    "video_marker",
    "video_max_tokens",
    "vision_layers_key",
    "marked_controls",
    "caps",
)

CAPS_FIELDS = (
    "supports_tool_calls",
    "supports_parallel_tool_calls",
    "supports_reasoning_effort",
    "supports_system_role",
    "supports_preserve_reasoning",
)

# Family name -> the `dialect_for` call that yields its Python instance.
FAMILY_CALLS = (
    ("qwen", ("qwen35", None, None)),
    ("qwen4", ("qwen4exp", None, QWEN4_PROTOCOL)),
    ("deepseek41", ("deepseek41", None, None)),
    ("ernie55", ("ernie55", None, None)),
    ("gemma4", ("gemma4", None, None)),
    ("glm5next", ("glm5next", None, None)),
    ("hy4flash", ("hy4flash", None, None)),
    ("inkling2", ("inkling2", None, None)),
    ("mistral5", ("mistral5", None, None)),
    ("museglimmer", ("museglimmer", None, None)),
)


def dumps(obj):
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def _unescape_rust_string(body):
    """Decode a Rust string-literal body (the templates use only `\\n`)."""
    out = []
    i = 0
    while i < len(body):
        ch = body[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        esc = body[i + 1]
        if esc == "n":
            out.append("\n")
        elif esc == "r":
            out.append("\r")
        elif esc == "t":
            out.append("\t")
        elif esc == "\\":
            out.append("\\")
        elif esc == '"':
            out.append('"')
        elif esc == "'":
            out.append("'")
        elif esc == "0":
            out.append("\0")
        elif esc == "u" and i + 2 < len(body) and body[i + 2] == "{":
            end = body.index("}", i + 3)
            out.append(chr(int(body[i + 3:end], 16)))
            i = end
        else:  # pragma: no cover - the templates carry no other escape
            raise ValueError(f"unsupported Rust escape: \\{esc}")
        i += 2
    return "".join(out)


def rust_template(name):
    """A template constant from `crates/flowtilla-families/tests/registry.rs`."""
    text = REGISTRY_RS.read_text(encoding="utf-8")
    match = re.search(
        rf'const\s+{re.escape(name)}\s*:\s*&str\s*=\s*"((?:[^"\\]|\\.)*)"\s*;',
        text,
    )
    if match is None:
        sys.exit(f"tools/family_fixtures.py: no const {name} in {REGISTRY_RS}")
    return _unescape_rust_string(match.group(1))


def arch_strings():
    """Every architecture literal in `dialect_for`'s source, in order.

    The docstring is stripped first and only single-line, identifier-shaped
    literals survive, so the error message's literal is not an arch and a
    new arch in Python shows up on regeneration.
    """
    source = re.sub(r'"""(?:.|\n)*?"""', "", inspect.getsource(dialect_for))
    archs = []
    for literal in re.findall(r'"([^"\n]+)"', source):
        if re.fullmatch(r"[A-Za-z0-9_-]+", literal) and literal not in archs:
            archs.append(literal)
    return archs


def expected_for(arch, template, protocol):
    try:
        dialect = dialect_for(arch, template, protocol)
    except Exception as exc:
        return {"error": "no_dialect", "message": str(exc)}
    if type(dialect).__name__ not in PORTED_CLASSES:
        return {"error": "not_ported"}
    return {"ok": dialect.name}


def build_selector():
    archs = arch_strings()
    # The Qwen archs: those whose plain call returns the Qwen class.
    qwen_archs = []
    for arch in archs:
        try:
            if type(dialect_for(arch)).__name__ == "Qwen":
                qwen_archs.append(arch)
        except Exception:
            pass

    def row(arch, template, protocol):
        return {
            "arch": arch,
            "template": template,
            "protocol": protocol,
            "expected": expected_for(arch, template, protocol),
        }

    rows = [row(arch, None, None) for arch in [*archs, None, "nope"]]
    qwen4_template = rust_template("QWEN4_TEMPLATE")
    qwen35_template = rust_template("QWEN35_TEMPLATE")
    for arch in [*qwen_archs, None]:
        rows.append(row(arch, None, QWEN4_PROTOCOL))
        rows.append(row(arch, qwen4_template, None))
        rows.append(row(arch, qwen35_template, None))
    return rows


def convert_caps(caps):
    """`caps` as a dict of its five booleans, from a dict or an object."""
    if isinstance(caps, Mapping):
        converted = dict(caps)
    else:
        converted = {field: getattr(caps, field) for field in CAPS_FIELDS}
    if set(converted) != set(CAPS_FIELDS) or not all(
        isinstance(value, bool) for value in converted.values()
    ):
        sys.exit(f"tools/family_fixtures.py: unexpected caps shape: {caps!r}")
    return converted


def build_specs():
    specs = {}
    for family, call in FAMILY_CALLS:
        dialect = dialect_for(*call)
        if dialect.name != family:
            sys.exit(
                f"tools/family_fixtures.py: {call} gives {dialect.name!r}, not {family!r}"
            )
        record = {}
        for field in SPEC_FIELDS:
            value = getattr(dialect, field)
            if field in ("stop_texts", "marked_controls"):
                record[field] = list(value)
            elif field == "caps":
                record[field] = convert_caps(value)
            else:
                record[field] = value
        specs[family] = record
    return specs


def main():
    ap = argparse.ArgumentParser(
        description="Coverage fixtures: Python's selector and the nine DialectSpec values."
    )
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory, compare byte for byte with the files on disk")
    args = ap.parse_args()

    files = {
        str(OUT_SELECTOR): dumps(build_selector()),
        str(OUT_SPECS): dumps(build_specs()),
    }

    if args.check:
        for path, text in files.items():
            try:
                on_disk = Path(path).read_text(encoding="utf-8")
            except OSError:
                sys.exit(f"--check: missing file {path}")
            if on_disk != text:
                sys.exit(f"--check: {path} differs from the regenerated fixtures")
        print("--check: all two files match")
        return 0

    for path, text in files.items():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text, encoding="utf-8")
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
