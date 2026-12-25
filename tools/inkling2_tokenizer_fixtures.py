"""Golden fixtures for the Inkling 2 release tokenizer and rendered prompts."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
import importlib.util as _pin_importlib

sys.dont_write_bytecode = True
_pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
_pin_mod = _pin_importlib.module_from_spec(_pin_spec)
_pin_spec.loader.exec_module(_pin_mod)
_pin_mod.require_pin(__file__)

REFERENCE = "BASALT_REF"
ROOT = Path(os.environ[REFERENCE])
TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from tools.model_file import ModelFile
from serve.models import dialect_for
from serve.server import tokenizer_of
from serve.util.text import control_literals
import serve.models.inkling2 as INK

sys.path.insert(0, str(TOOLS_DIR))
from mistral5_tokenizer_fixtures import dumps
from mistral5_tokenizer_fixtures import texts

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-families/tests/data/inkling2/tokenizer_corpus.json"
RENDER_CORPUS = REPO / "crates/flowtilla-families/tests/data/inkling2/render_corpus.json"
REL_SCRIPT = "tools/inkling2_tokenizer_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/inkling2_tokenizer_fixtures.py --pack PACK"
SOURCE = "Basalt v0.10.0 release pack Inkling-2-Mini-NVFP4-MX8.basalt (docs/models/inkling2.md)"
SPECIAL_NAMES = ("HEADER", "THINK", "TEXT", "TOOL_ERROR", "TOOL_TEXT", "TOOL_JSON", "END", "END_TURN", "IMAGE", "IMAGE_PAD")
DIALECT_NAMES = ("stop_texts", "image_pad", "image_start")


def build_reference(pack):
    mf = ModelFile(pack)
    raw = {}
    sections = {}
    for section in mf.sections:
        if not section.startswith("tokenizer/"):
            continue
        data = mf.read(section)
        raw[os.path.basename(section)] = data
        sections[section] = hashlib.sha256(data).hexdigest()
    tok = tokenizer_of(raw)
    controls = control_literals(tok)
    missing = [t for t in INK.OWN_TOKENS if t not in controls]
    assert not missing, f"OWN_TOKENS not among the release's control literals: {missing!r}"
    pre = json.loads(raw["tokenizer.json"].decode("utf-8")).get("pre", "inkling2")
    return tok, pre, sections, controls


def header(pack, pre, sections):
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    with pack.open("rb") as stream:
        source_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "generated_by": REL_SCRIPT,
        "command": COMMAND,
        "basalt_commit": commit,
        "source": SOURCE,
        "source_sha256": source_sha256,
        "sections": sections,
        "pre": pre,
    }


def add_special(special_ids, tok, name, text):
    special_ids.append({
        "name": name,
        "text": text,
        "special": tok.encode(text, parse_special=True),
        "plain": tok.encode(text, parse_special=False),
    })


def build_corpus(tok, controls):
    dialect = dialect_for("inkling2")
    special_ids = []
    for name in SPECIAL_NAMES:
        add_special(special_ids, tok, name, getattr(INK, name))
    for name in DIALECT_NAMES:
        value = getattr(dialect, name)
        if isinstance(value, str):
            add_special(special_ids, tok, name, value)
        else:
            for index, text in enumerate(value):
                add_special(special_ids, tok, f"{name}[{index}]", text)
    for index, text in enumerate(controls):
        add_special(special_ids, tok, f"control[{index}]", text)

    text_rows = []
    for text in [*texts(),
                 "<|message_model|><|content_thinking|>reasoning<|end_message|><|message_model|><|content_text|>answer<|end_message|>",
                 'get_weather<|content_invoke_tool_json|>{"name": "get_weather", "args": {"city": "Paris"}}',
                 "12345678901 don't DON'T"]:
        text_rows.append({
            "text": text,
            "special": tok.encode(text, parse_special=True),
            "plain": tok.encode(text, parse_special=False),
        })

    render = json.loads(RENDER_CORPUS.read_text(encoding="utf-8"))
    prompts = []
    for case in render["cases"]:
        if "error" in case:
            continue
        prompts.append({
            "name": case["name"],
            "ids": tok.encode(
                case["text"], parse_special=True,
                plain=[tuple(p) for p in case["plain"]], cuts=case["cuts"]),
        })
    return {"controls": controls, "special_ids": special_ids, "texts": text_rows, "prompts": prompts}


def main():
    ap = argparse.ArgumentParser(
        description="Golden fixtures: the Inkling 2 release tokenizer through the Python reference.")
    ap.add_argument("--pack", required=True, help="the Inkling 2 .basalt pack")
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory, compare byte for byte with the file on disk")
    args = ap.parse_args()

    pack = Path(args.pack)
    tok, pre, sections, controls = build_reference(pack)
    text = dumps({"header": header(pack, pre, sections), **build_corpus(tok, controls)})

    if args.check:
        try:
            on_disk = OUT.read_text(encoding="utf-8")
        except OSError:
            sys.exit(f"--check: missing file {OUT}")
        if on_disk != text:
            sys.exit(f"--check: {OUT} differs from the regenerated fixtures")
        print("--check: tokenizer_corpus.json matches")
        return 0

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
