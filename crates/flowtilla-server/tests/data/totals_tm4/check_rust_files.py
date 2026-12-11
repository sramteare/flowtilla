#!/usr/bin/env python3
"""Read the Rust-written TM4 files back with the REAL serve/totals.py.

    BASALT_REF=/path/to/basalt-live-main python3 -I \
        crates/flowtilla-server/tests/data/totals_tm4/check_rust_files.py DIR [DIR ...]

Each DIR holds files a Rust test wrote under CARGO_TARGET_TMPDIR. The script
runs the reference's totals_load_file on every *.json under them and prints
{"<dir-name>/<file>": what Python read} as strict JSON - the round-trip proof
the Rust test keeps as `rust_readback.json`. A file Rust wrote that Python's
load cannot read as a dict (it must not happen) is reported as its repr.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path


def load_totals_module() -> types.ModuleType:
    ref = os.environ.get("BASALT_REF")
    if not ref:
        sys.exit("BASALT_REF is not set: point it at the basalt reference tree "
                 "(the directory holding serve/totals.py)")
    src = Path(ref) / "serve" / "totals.py"
    if not src.is_file():
        sys.exit(f"BASALT_REF={ref} has no serve/totals.py")
    spec = importlib.util.spec_from_file_location("basalt_totals_ref", src)
    if spec is None or spec.loader is None:
        sys.exit(f"cannot load {src}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("usage: check_rust_files.py DIR [DIR ...]")
    totals = load_totals_module()
    out: dict = {}
    for raw in sys.argv[1:]:
        root = Path(raw)
        if not root.is_dir():
            sys.exit(f"{root} is not a directory")
        for path in sorted(root.rglob("*.json")):
            out[f"{root.name}/{path.relative_to(root)}"] = totals.totals_load_file(path)
    print(json.dumps(out, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
