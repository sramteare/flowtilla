"""Golden fixtures for the GLM-5.3-Flash release tokenizer and rendered prompts."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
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

import tokenizer
from tools.model_file import ModelFile
from serve.models import dialect_for
from serve.server import tokenizer_of
from serve.util.text import control_literals
import serve.models.glm5next as GLM

sys.path.insert(0, str(TOOLS_DIR))
from glm5next_fixtures import CONTROLS
from mistral5_tokenizer_fixtures import dumps
from mistral5_tokenizer_fixtures import texts

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-families/tests/data/glm5next/tokenizer_corpus.json"
RENDER_CORPUS = REPO / "crates/flowtilla-families/tests/data/glm5next/render_corpus.json"
REL_SCRIPT = "tools/glm5next_tokenizer_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/glm5next_tokenizer_fixtures.py --pack PACK"
SOURCE = "huggingface.co/unsloth/GLM-5.3-Flash-GGUF UD-IQ1_S/GLM-5.3-Flash-UD-IQ1_S-00001-of-00003.gguf"
SPECIAL_NAMES = (
    "CALL", "CALL_END", "KEY", "KEY_END", "VALUE", "VALUE_END",
    "THINK", "THINK_END", "RESPONSE", "RESPONSE_END",
)
DIALECT_NAMES = ("stop_texts", "image_pad", "image_start", "video_pad", "video_marker")


def build_reference(pack):
    if pack.name.endswith(".gguf"):
        with tempfile.TemporaryDirectory() as d:
            tokenizer.extract(pack, Path(d))
            tokenizer_dir = Path(d) / "tokenizer"
            raw = {
                path.name: path.read_bytes()
                for path in sorted(tokenizer_dir.iterdir()) if path.is_file()
            }
        sections = {
            "tokenizer/" + name: hashlib.sha256(data).hexdigest()
            for name, data in raw.items()
        }
    else:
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
    actual_controls = control_literals(tok)
    assert actual_controls == CONTROLS, (
        "control_literals(tok) does not match glm5next_fixtures.CONTROLS: "
        f"expected {CONTROLS!r}, got {actual_controls!r}"
    )
    pre = json.loads(raw["tokenizer.json"].decode("utf-8")).get("pre", "qwen35")
    return tok, pre, sections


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


def build_corpus(tok):
    dialect = dialect_for("glm5next")
    special_ids = []
    for name in SPECIAL_NAMES:
        add_special(special_ids, tok, name, getattr(GLM, name))
    for name in DIALECT_NAMES:
        value = getattr(dialect, name)
        if isinstance(value, str):
            add_special(special_ids, tok, name, value)
        else:
            for index, text in enumerate(value):
                add_special(special_ids, tok, f"{name}[{index}]", text)
    for index, text in enumerate(CONTROLS):
        add_special(special_ids, tok, f"control[{index}]", text)

    text_rows = []
    for text in [*texts(),
                 "<think>reasoning</think>answer",
                 "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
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
    return {"special_ids": special_ids, "texts": text_rows, "prompts": prompts}


def main():
    ap = argparse.ArgumentParser(
        description="Golden fixtures: the GLM release tokenizer through the Python reference.")
    ap.add_argument("--pack", required=True, help="a .basalt pack or a GGUF first shard")
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory, compare byte for byte with the file on disk")
    args = ap.parse_args()

    pack = Path(args.pack)
    tok, pre, sections = build_reference(pack)
    text = dumps({"header": header(pack, pre, sections), **build_corpus(tok)})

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
