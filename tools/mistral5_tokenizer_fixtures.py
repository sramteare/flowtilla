#!/usr/bin/env python3
"""Golden fixtures: the real Mistral 5 pack's Tekken tokenizer through the
Python reference's `Tokenizer`, and the rendered prompts encoded by it.

The Python reference tree comes from the environment and nowhere else: `$BASALT_REF` must
name the Basalt v0.10.0 @ a4cfc94f7 checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one. The model pack is passed with `--pack` and is never copied
into the repo (the header stores only its base name and the sha256 of each `tokenizer/*` section).

Usage:
    $BASALT_REF/.venv/bin/python -I tools/mistral5_tokenizer_fixtures.py --pack PACK [--check]

`--check` regenerates in memory and compares byte for byte with the file on disk (exit 1
on a difference); regenerate, never edit by hand.

Writes crates/flowtilla-families/tests/data/mistral5/tokenizer_corpus.json:

    {"header": {"generated_by", "command", "basalt_commit", "pack",
                "sections", "pre"},
     "special_ids": [{"name", "text", "special", "plain"}, ...],
     "texts": [{"text", "special", "plain"}, ...],
     "prompts": [{"name", "ids"}, ...]}

`special` is `tok.encode(t, parse_special=True)` and `plain` is
`tok.encode(t, parse_special=False)`. The prompts are the non-error cases of
`render_corpus.json`, read from that file (never re-rendered), encoded as
`PromptText.ids()` encodes them: `tok.encode(prompt, parse_special=True,
plain=[tuple(p) for p in plain], cuts=cuts)` in Python code-point offsets.
"""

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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from tools.model_file import ModelFile  # noqa: E402
from serve.server import tokenizer_of  # noqa: E402
import serve.models.mistral5 as MISTRAL5  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-families/tests/data/mistral5/tokenizer_corpus.json"
RENDER_CORPUS = REPO / "crates/flowtilla-families/tests/data/mistral5/render_corpus.json"
REL_SCRIPT = "tools/mistral5_tokenizer_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/mistral5_tokenizer_fixtures.py --pack PACK"

# The markers the Mistral 5 renderer and parser use, by module constant name,
# in the order the brief lists them. The texts come from the module, never typed.
SPECIAL_NAMES = (
    "BOS", "EOS", "INST", "INST_END", "SYSTEM", "SYSTEM_END", "TOOLS", "TOOLS_END",
    "RESULTS", "RESULTS_END", "SETTINGS", "SETTINGS_END", "THINK", "THINK_END",
    "CALL", "ARGS", "IMAGE",
)


def build_reference(pack):
    """The reference tokenizer, exactly as the brief specifies (Basalt v0.10.0)."""
    mf = ModelFile(pack)
    raw = {os.path.basename(s): mf.read(s) for s in mf.sections if s.startswith("tokenizer/")}
    tok = tokenizer_of(raw)
    pre = json.loads(raw["tokenizer.json"].decode("utf-8")).get("pre", "qwen35")
    return mf, raw, tok, pre


def header(mf, pack, pre):
    """The header: what generated this, how to regenerate it, and what the pack was."""
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return {
        "generated_by": REL_SCRIPT,
        "command": COMMAND,
        "basalt_commit": commit,
        "pack": os.path.basename(pack),
        "sections": {
            s: hashlib.sha256(mf.read(s)).hexdigest()
            for s in mf.sections if s.startswith("tokenizer/")
        },
        "pre": pre,
    }


def dumps(obj):
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def texts():
    """The probe texts. Every non-ASCII or control character is an escape."""
    long_sentence = "The quick brown fox jumps over the lazy dog. "
    long_text = (long_sentence * (3000 // len(long_sentence) + 1))[:3000]
    assert len(long_text) == 3000
    return [
        "",
        "Hello world",
        "1234567 89 3.14159",
        "CamelCaseWordsAndALLCAPS HELLOworld",
        "na\u00efve caf\u00e9 \u2014 \u6771\u4eac \U0001f642",
        "e\u0301clair \u01c5ungla",
        "line1\nline2\r\n\r\nline3   \n  \t\n",
        "\u0000\u0001\u007f\u001c\u001f\u0085\u00a0\u2028 ctl",
        "x = foo(bar[1], 'baz')  # note\n\n\n",
        "ok.\n/path a/b/c",
        "say " + MISTRAL5.INST + " and " + MISTRAL5.EOS + " and " + MISTRAL5.CALL,
        "\u0663\u0664\u0665 \u00b2\u00bd \u2160",
        long_text,
    ]


def build_corpus(tok):
    special_ids = []
    for name in SPECIAL_NAMES:
        text = getattr(MISTRAL5, name)
        special_ids.append({
            "name": name,
            "text": text,
            "special": tok.encode(text, parse_special=True),
            "plain": tok.encode(text, parse_special=False),
        })

    text_rows = []
    for text in texts():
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
                case["prompt"], parse_special=True,
                plain=[tuple(p) for p in case["plain"]], cuts=case["cuts"]),
        })

    return {"special_ids": special_ids, "texts": text_rows, "prompts": prompts}


def main():
    ap = argparse.ArgumentParser(
        description="Golden fixtures: the Mistral 5 pack's Tekken tokenizer "
                    "through the Python reference.")
    ap.add_argument("--pack", required=True, help="the .basalt pack file (read via ModelFile only)")
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory, compare byte for byte with the file on disk")
    args = ap.parse_args()

    mf, _raw, tok, pre = build_reference(args.pack)
    text = dumps({"header": header(mf, args.pack, pre), **build_corpus(tok)})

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
