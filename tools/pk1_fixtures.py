#!/usr/bin/env python3
"""Golden fixtures for the Basalt pack reader (lane A, PK1a).

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the basalt @ 0db0a4faa checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/pk1_fixtures.py --pack PATH... [--check]

Writes crates/flowtilla-engine/tests/data/basalt_pk1/packs.json:

    {"packs": {"<base name of the pack>": {...}, ...}}

One record per pack, every value what basalt @ 0db0a4faa itself answers, so
`crates/flowtilla-engine/tests/basalt_pk1_pack.rs` can compare its own
`flowtilla_engine::basalt::pack` reader against the reference:

    cache_dir_name   basalt @ 0db0a4faa `serve/engine/modelfile.py` 26-32 `cache_dir(mf).name`:
                     the meta section's STORED sha256 in hex, first 16 characters
    arch             `(meta.get("gguf_kv") or {}).get("general.architecture")`
                     (basalt @ 0db0a4faa `serve/engine/modelfile.py` 95-118 `model_config`)
    chat_protocol    basalt @ 0db0a4faa `serve/models/__init__.py` 8-15 `chat_protocol(kv)`:
                     the `tokenizer.chat_protocol` key, else the one `tokenizer.ggml.pre` implies
    dialect          the class name of basalt @ 0db0a4faa `serve/models/__init__.py` 84-118
                     `dialect_for(arch, template, protocol)`; the template is the pack's own
                     `tokenizer/chat_template.jinja` section when it has one, else the bundled
                     `serve/chat_template.jinja` under the reference tree (as
                     basalt @ 0db0a4faa `serve/server.py` 495-498 does)
    model_name       `spec.alias or meta.get("name") or "basalt"` with the alias None
                     (basalt @ 0db0a4faa `serve/engine/modelfile.py` 95-118)
    sampling         basalt @ 0db0a4faa `serve/engine/modelfile.py` 56-62 `sampling_defaults(meta)`:
                     the `general.sampling.*` gguf keys by request field, float32s shortened
    tokenizer        basalt @ 0db0a4faa `serve/engine/modelfile.py` 62-69 `tokenizer_files`: the
                     `tokenizer/*` sections by file name, each `{"sha256": <hex>, "size": <bytes>}`
                     with the sha256 of the bytes Python read
    sections         `ModelFile.names()` (basalt @ 0db0a4faa `tools/model_file.py` 277-321):
                     every section name in the file's index order

Only the header, the `meta` and the `tokenizer/*` sections are read; the weights are never
touched. No pack bytes and no full paths are written: a pack is its base name
(`Path(path).name`). A pack whose architecture `dialect_for` does not know makes this tool
fail with Python's own `ValueError` - the fixtures are for ported packs.

Regenerate, never edit by hand:
    $BASALT_REF/.venv/bin/python -I tools/pk1_fixtures.py --pack PATH...

Check the file on disk against a fresh generation of the same packs (exit 1 and name the
differing file otherwise): the same command with `--check`.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/pk1_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the basalt @ 0db0a4faa checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/pk1_fixtures.py --pack PATH..."
    )
ROOT = Path(os.environ[REFERENCE])
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from model_file import ModelFile  # noqa: E402
from serve.engine.modelfile import cache_dir, sampling_defaults, tokenizer_files  # noqa: E402
from serve.models import chat_protocol, dialect_for  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "crates/flowtilla-engine/tests/data/basalt_pk1/packs.json"


def record(path: Path) -> dict:
    """One pack as Python reads it (header, meta and tokenizer only; never the weights)."""
    mf = ModelFile(str(path))
    meta = json.loads(mf.read("meta"))
    kv = meta.get("gguf_kv") or {}
    arch = kv.get("general.architecture")
    protocol = chat_protocol(kv)
    template = (mf.read("tokenizer/chat_template.jinja").decode("utf-8")
                if "tokenizer/chat_template.jinja" in mf.sections
                else (ROOT / "serve/chat_template.jinja").read_text(encoding="utf-8"))
    dialect = type(dialect_for(arch, template, protocol)).__name__
    tokenizer = {name: {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
                 for name, data in tokenizer_files(mf).items()}
    return {
        "cache_dir_name": cache_dir(mf).name,
        "arch": arch,
        "chat_protocol": protocol,
        "dialect": dialect,
        "model_name": meta.get("name") or "basalt",
        "sampling": sampling_defaults(meta),
        "tokenizer": tokenizer,
        "sections": mf.names(),
    }


def render(packs: dict) -> str:
    return json.dumps({"packs": packs}, indent=1, sort_keys=True) + "\n"


def main():
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    ap = argparse.ArgumentParser(description="Golden fixtures for the Basalt pack reader (lane A, PK1a).")
    ap.add_argument("--pack", action="append", required=True, metavar="PATH",
                    help="a .basalt pack to record; repeatable")
    ap.add_argument("--check", action="store_true",
                    help="compare the file on disk against a fresh generation, write nothing")
    args = ap.parse_args()

    packs = {}
    for raw in args.pack:
        path = Path(raw)
        if not path.is_file():
            sys.exit(f"no such pack: {path}")
        base = path.name
        if base in packs:
            sys.exit(f"two packs share the base name {base}")
        packs[base] = record(path)

    text = render(packs)
    if args.check:
        try:
            got = OUT.read_text(encoding="utf-8")
        except OSError:
            got = None
        if got != text:
            print(f"differs: {OUT}")
            sys.exit(1)
        print("check ok: the file on disk matches a fresh generation")
        return

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} with {len(packs)} packs")


if __name__ == "__main__":
    main()