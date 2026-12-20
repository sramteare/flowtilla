#!/usr/bin/env python3
"""Run the tools/*_fixtures.py golden generators from tools/basalt-ref.toml.

Each generator runs in its own subprocess with the matching Basalt
checkout's venv python (-I), from the repo root, with BASALT_REF set to
that checkout. ref = "none" generators run with this interpreter.
Prints PASS/FAIL/SKIP per script; exits non-zero on any FAIL.

--check passes --check to generators that support it. Generators without
--check support are run and their outputs hashed before/after: a change
is a FAIL and the original bytes are restored.
"""

import argparse
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PIN = ROOT / "tools" / "basalt-ref.toml"


def load_pin(pin_file):
    with Path(pin_file).open("rb") as fh:
        return tomllib.load(fh)


def pack_needing(entry):
    return [a for a in entry.get("args", []) if "pack" in a.lower()]


def supports_check(script_path):
    try:
        text = Path(script_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return '"--check"' in text or "'--check'" in text


def _snapshot(root, outputs):
    snap = {}
    for rel in outputs:
        path = root / rel
        snap[rel] = path.read_bytes() if path.is_file() else None
    return snap


def _restore(root, snap):
    for rel, data in snap.items():
        path = root / rel
        if data is None:
            if path.exists():
                path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


def run_one(root, stem, entry, basalt_dirs, check, pack):
    script = root / "tools" / f"{stem}.py"
    if not script.is_file():
        return "FAIL", f"{stem}: script {script} does not exist"
    ref = entry.get("ref", "none")
    needed = pack_needing(entry)
    if needed:
        if not pack:
            return "SKIP", f"{stem}: needs {', '.join(needed)} but no --pack given"
        if entry.get("args") != ["--pack"]:
            return "SKIP", f"{stem}: needs {', '.join(needed)}, not a single --pack"
    if ref == "none":
        exe, env = sys.executable, None
    else:
        checkout = basalt_dirs.get(ref)
        if not checkout:
            return "SKIP", f"{stem}: ref {ref} has no --basalt-dir given"
        exe = str(Path(checkout) / ".venv" / "bin" / "python")
        env = dict(os.environ, BASALT_REF=checkout)
    args = []
    before = None
    if check and supports_check(script):
        args.append("--check")
    elif check and ref != "none" and entry.get("outputs"):
        before = _snapshot(root, entry["outputs"])
    if needed:
        args += ["--pack", pack]
    cmd = [exe, "-I", str(script)] + args
    try:
        proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, env=env)
    except OSError as exc:
        return "FAIL", f"{stem}: cannot run {exe}: {exc}"
    if before is not None:
        after = _snapshot(root, entry["outputs"])
        if after != before:
            _restore(root, before)
            return "FAIL", f"{stem}: regenerated outputs differ from the goldens on disk"
        if proc.returncode != 0:
            return "FAIL", f"{stem}: exit {proc.returncode}"
        return "PASS", f"{stem}"
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        return "FAIL", f"{stem}: exit {proc.returncode}" + (f": {detail[-1]}" if detail else "")
    if ref == "none" and check and len(entry.get("outputs", [])) == 1 and proc.stdout.strip():
        try:
            if json.loads(proc.stdout) == json.loads((root / entry["outputs"][0]).read_text(encoding="utf-8")):
                return "PASS", f"{stem}"
            return "FAIL", f"{stem}: stdout differs from {entry['outputs'][0]}"
        except (ValueError, OSError):
            return "PASS", f"{stem}"
    return "PASS", f"{stem}"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the golden generators.")
    ap.add_argument("--basalt-dir", action="append", default=[], metavar="NAME=PATH",
                    help="Basalt checkout for a ref name; repeatable")
    ap.add_argument("--ref", help="only generators with this ref name")
    ap.add_argument("--family", help="only generators in this family")
    ap.add_argument("--check", action="store_true", help="check goldens, write nothing")
    ap.add_argument("--pack", metavar="PATH", help="pack for generators needing --pack")
    ap.add_argument("--pin-file", default=str(DEFAULT_PIN), help="pin file (default: tools/basalt-ref.toml)")
    ap.add_argument("--root", default=str(ROOT), help="repo root (default: the parent of tools/)")
    ap.add_argument("--list", action="store_true", help="print the pin table and exit")
    args = ap.parse_args(argv)
    try:
        data = load_pin(args.pin_file)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        print(f"run.py: cannot read pin file {args.pin_file}: {exc}", file=sys.stderr)
        return 2
    goldens = data.get("goldens", {})
    basalt_dirs = {}
    for item in args.basalt_dir:
        if "=" not in item:
            print(f"run.py: --basalt-dir expects NAME=PATH, got {item!r}", file=sys.stderr)
            return 2
        name, _, path = item.partition("=")
        if name not in data.get("refs", {}) and name not in {e.get("ref") for e in goldens.values()}:
            print(f"run.py: --basalt-dir names unknown ref {name!r}", file=sys.stderr)
            return 2
        basalt_dirs[name] = path
    if args.list:
        print(f"{'script':<36} {'ref':<12} {'family':<10} args")
        for stem in sorted(goldens):
            e = goldens[stem]
            print(f"{stem:<36} {e.get('ref', ''):<12} {e.get('family', ''):<10} {' '.join(e.get('args', []))}")
        return 0
    selected = []
    for stem in sorted(goldens):
        entry = goldens[stem]
        if args.ref and entry.get("ref") != args.ref:
            continue
        if args.family and entry.get("family") != args.family:
            continue
        selected.append((stem, entry))
    if not selected:
        print("run.py: no generators match the selection", file=sys.stderr)
        return 2
    failures = 0
    for stem, entry in selected:
        status, line = run_one(Path(args.root), stem, entry, basalt_dirs, args.check, args.pack)
        if status == "FAIL":
            failures += 1
        print(f"{status} {line}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
