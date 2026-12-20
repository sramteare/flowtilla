#!/usr/bin/env python3
"""Run the tools/*_fixtures.py golden generators from tools/basalt-ref.toml.

Each generator runs in its own subprocess with the matching Basalt
checkout's venv python (-I), from the repo root, with BASALT_REF set to
that checkout. ref = "none" generators run with this interpreter.
Prints PASS/FAIL/SKIP per script; exits non-zero on any FAIL.

--check passes --check to generators that support it. Generators without
--check support are run and the whole tree (git status plus the outputs'
bytes) is compared before/after: any changed or new path is a FAIL naming
the paths, and the listed outputs are restored and created files deleted.
"""

import argparse
import ast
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


def _git_status(root):
    """{path: XY} from `git status --porcelain --untracked-files=all`, or None if git is unavailable."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"],
            capture_output=True, text=True,
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    status = {}
    for line in proc.stdout.splitlines():
        if len(line) < 4:
            continue
        path = line[3:]
        if " -> " in path:
            path = path.rsplit(" -> ", 1)[1]
        status[path] = line[:2]
    return status


def _tree_diff(before, after):
    """Sorted paths whose git status differs, or None when either status is unavailable."""
    if before is None or after is None:
        return None
    return sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))


def _delete_created(root, before, after):
    if before is None or after is None:
        return
    for path in sorted(set(after) - set(before)):
        # Porcelain only lists dirty paths, so a clean tracked file the
        # generator modified appears "new" here too; only untracked/added
        # paths are files the generator created.
        if after[path][:1] not in ("?", "A"):
            continue
        target = root / path
        try:
            if target.is_file():
                target.unlink()
        except OSError:
            pass


def run_one(root, stem, entry, basalt_dirs, check, pack, timeout=600):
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
        exe = sys.executable
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    else:
        checkout = basalt_dirs.get(ref)
        if not checkout:
            return "SKIP", f"{stem}: ref {ref} has no --basalt-dir given"
        exe = str(Path(checkout) / ".venv" / "bin" / "python")
        env = dict(os.environ, BASALT_REF=checkout, PYTHONDONTWRITEBYTECODE="1")
    args = []
    use_tree = check and ref != "none" and entry.get("outputs") and not supports_check(script)
    before_status = before = None
    if check and supports_check(script):
        args.append("--check")
    elif use_tree:
        before_status = _git_status(root)
        before = _snapshot(root, entry["outputs"])
    if needed:
        args += ["--pack", pack]
    cmd = [exe, "-I", "-B", str(script)] + args
    proc = None
    run_error = None
    after_status = None
    after_snapshot = None
    try:
        try:
            proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, env=env, timeout=timeout)
        except subprocess.TimeoutExpired:
            run_error = f"timed out after {timeout} s"
        except OSError as exc:
            run_error = f"cannot run {exe}: {exc}"
    finally:
        if use_tree:
            after_status = _git_status(root)
            after_snapshot = _snapshot(root, entry["outputs"])
            try:
                _restore(root, before)
                _delete_created(root, before_status, after_status)
            except OSError:
                pass
    if run_error:
        return "FAIL", f"{stem}: {run_error}"
    assert proc is not None
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        return "FAIL", f"{stem}: exit {proc.returncode}" + (f": {detail[-1]}" if detail else "")
    if use_tree:
        assert before is not None and after_snapshot is not None
        diff = _tree_diff(before_status, after_status)
        if diff:
            return "FAIL", f"{stem}: --check changed or created: {', '.join(diff)}"
        if after_snapshot != before:
            changed = [rel for rel in entry["outputs"] if after_snapshot[rel] != before[rel]]
            return "FAIL", f"{stem}: regenerated outputs differ from the goldens on disk: {', '.join(changed)}"
        return "PASS", f"{stem}"
    if ref == "none" and check and len(entry.get("outputs", [])) == 1:
        if not proc.stdout.strip():
            return "FAIL", f"{stem}: empty stdout, expected JSON matching {entry['outputs'][0]}"
        try:
            golden = json.loads((root / entry["outputs"][0]).read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            return "FAIL", f"{stem}: missing or unreadable golden {entry['outputs'][0]}: {exc}"
        try:
            generated = json.loads(proc.stdout)
        except ValueError as exc:
            return "FAIL", f"{stem}: stdout is not valid JSON: {exc}"
        if generated == golden:
            return "PASS", f"{stem}"
        return "FAIL", f"{stem}: stdout differs from {entry['outputs'][0]}"
    return "PASS", f"{stem}"


def _python_spec_shape_error(spec):
    """None if `spec` has the shape 'serve/...py::Name' or '::Class.method', else a reason."""
    if not isinstance(spec, str) or "::" not in spec:
        return f"malformed python spec {spec!r} (expected 'serve/x.py::name')"
    path, _, name = spec.partition("::")
    if "::" in name or not path.startswith("serve/") or not path.endswith(".py"):
        return f"malformed python spec {spec!r} (expected 'serve/x.py::name')"
    if any(part in ("", ".", "..") for part in path.split("/")):
        return f"malformed python spec {spec!r} (expected 'serve/x.py::name')"
    parts = name.split(".")
    if not name or len(parts) > 2 or not all(part.isidentifier() for part in parts):
        return f"malformed python spec {spec!r} (expected name or Class.method)"
    return None


def _python_spec_error(source, spec):
    """None if `spec` is defined in `source`, else a short reason string."""
    shape_error = _python_spec_shape_error(spec)
    if shape_error:
        return shape_error
    path, _, name = spec.partition("::")
    parts = name.split(".")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        return f"{path}: cannot parse pinned source: {exc}"
    if len(parts) == 1:
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
                return None
        return f"{spec}: no top-level def/class named {name!r} at the pinned commit"
    class_name, method = parts
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == method:
                    return None
            return f"{spec}: class {class_name!r} has no method {method!r} at the pinned commit"
    return f"{spec}: no top-level class named {class_name!r} at the pinned commit"


def verify_manifest(data, basalt_dirs, root):
    """[(stem, [error, ...]), ...] for every golden entry.

    Every entry's `rust` paths must exist under `root` and every `python`
    spec must have the shape `serve/...py::Name` / `::Class.method`,
    whatever the ref. Only the symbol-exists check needs a --basalt-dir
    for the entry's ref (via `git -C <checkout> show <commit>:<path>`),
    so entries without one get no symbol errors from this function; the
    caller reports them as SKIP. A ref of "none" with python entries is
    an error, since there is no checkout to check them against.
    """
    refs = data.get("refs") if isinstance(data.get("refs"), dict) else {}
    goldens = data.get("goldens") if isinstance(data.get("goldens"), dict) else {}
    root = Path(root)
    cache = {}
    results = []
    for stem in sorted(goldens):
        entry = goldens[stem]
        if not isinstance(entry, dict):
            results.append((stem, [f"entry is not a table"]))
            continue
        ref = entry.get("ref")
        errors = []
        python = entry.get("python", [])
        if not isinstance(python, list):
            errors.append(f"python is not a list: {python!r}")
            python = []
        for spec in python:
            shape_error = _python_spec_shape_error(spec)
            if shape_error:
                errors.append(shape_error)
        if ref == "none" and python:
            errors.append(f'ref "none" has python entries but no Basalt checkout to check them against')
        if ref != "none" and ref in basalt_dirs:
            if ref not in refs:
                errors.append(f"ref {ref!r} has no pinned commit in [refs]")
            else:
                commit = refs[ref]
                checkout = basalt_dirs[ref]
                for spec in python:
                    if _python_spec_shape_error(spec):
                        continue
                    path = spec.partition("::")[0]
                    key = (str(checkout), str(commit), path)
                    if key not in cache:
                        try:
                            proc = subprocess.run(
                                ["git", "-C", str(checkout), "show", f"{commit}:{path}"],
                                capture_output=True,
                            )
                        except OSError as exc:
                            cache[key] = (None, str(exc))
                        else:
                            if proc.returncode != 0:
                                detail = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
                                cache[key] = (None, detail or f"git show exited {proc.returncode}")
                            else:
                                cache[key] = (proc.stdout, None)
                    source, fetch_error = cache[key]
                    if source is None:
                        errors.append(f"{spec}: {path} not available at {ref} ({commit}): {fetch_error}")
                    else:
                        err = _python_spec_error(source, spec)
                        if err:
                            errors.append(err)
        rust = entry.get("rust", [])
        if not isinstance(rust, list):
            errors.append(f"rust is not a list: {rust!r}")
            rust = []
        for path in rust:
            if not isinstance(path, str) or not path:
                errors.append(f"malformed rust path {path!r}")
            elif not (root / path).is_file():
                errors.append(f"rust path {path} does not exist in this repo")
        results.append((stem, errors))
    return results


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
    ap.add_argument("--verify-manifest", action="store_true",
                    help="verify python/rust owners in the pin file against the pinned commits and this repo, then exit")
    ap.add_argument("--timeout", type=int, default=600, help="per-generator timeout in seconds (default: 600)")
    args = ap.parse_args(argv)
    if args.timeout <= 0:
        print(f"run.py: --timeout must be positive, got {args.timeout}", file=sys.stderr)
        return 2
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
    if args.verify_manifest:
        goldens = data.get("goldens", {})
        refs = data.get("refs", {}) if isinstance(data.get("refs"), dict) else {}
        checked_python = any(
            isinstance(e, dict) and e.get("python") and e.get("ref") in basalt_dirs and e.get("ref") in refs
            for e in goldens.values())
        bad = 0
        for stem, errors in verify_manifest(data, basalt_dirs, args.root):
            entry = goldens.get(stem) if isinstance(goldens, dict) else None
            ref = entry.get("ref") if isinstance(entry, dict) else None
            if errors:
                bad += 1
                for err in errors:
                    print(f"BAD {stem}: {err}")
            elif isinstance(entry, dict) and entry.get("python") and ref != "none" and ref not in basalt_dirs:
                print(f"SKIP {stem}: python symbols not checked (no --basalt-dir for {ref})")
            else:
                print(f"OK {stem}")
        if not checked_python:
            print("SKIP: no python symbols checked (no --basalt-dir for any ref with python specs)")
        return 1 if bad else 0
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
        status, line = run_one(Path(args.root), stem, entry, basalt_dirs, args.check, args.pack, timeout=args.timeout)
        if status == "FAIL":
            failures += 1
        print(f"{status} {line}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
