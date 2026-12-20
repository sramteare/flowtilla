#!/usr/bin/env python3
"""Reference-pin check shared by every tools/*_fixtures.py golden generator.

Each generator loads this module and calls require_pin(__file__) at module
top level, before any other top-level code. The pin file
(tools/basalt-ref.toml, next to the generator) maps the generator's stem to
a named ref; the name resolves to a FULL commit in [refs]. Unless
FLOWTILLA_ALLOW_REF_MISMATCH=1, $BASALT_REF must name the checkout root at
exactly that commit or the generator exits 2. ref = "none" needs no checkout.
"""

import sys

sys.dont_write_bytecode = True

import os
import subprocess
import tomllib
from pathlib import Path
from typing import NoReturn


def _fail(message: str) -> NoReturn:
    print(message, file=sys.stderr)
    raise SystemExit(2)


def _git(script: Path, basalt_ref: str, *args: str) -> str:
    """`git -C <basalt_ref> <args>` stdout, or exit 2 naming git's stderr."""
    try:
        proc = subprocess.run(
            ["git", "-C", basalt_ref, *args],
            capture_output=True, text=True,
        )
    except OSError as exc:
        _fail(f"require_pin: {script.name} cannot run git -C {basalt_ref} {' '.join(args)}: {exc}")
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or "(no output)"
        _fail(f"require_pin: {script.name} git -C {basalt_ref} {' '.join(args)} "
              f"failed (exit {proc.returncode}): {detail}")
    return proc.stdout.strip()


def require_pin(script_file) -> None:
    script = Path(script_file).resolve()
    pin_file = script.parent / "basalt-ref.toml"
    try:
        with pin_file.open("rb") as fh:
            data = tomllib.load(fh)
    except OSError as exc:
        _fail(f"require_pin: cannot read pin file {pin_file}: {exc}")
    except ValueError as exc:
        # tomllib.TOMLDecodeError and UnicodeDecodeError (non-UTF-8) are ValueErrors.
        _fail(f"require_pin: cannot parse pin file {pin_file}: {exc}")
    if not isinstance(data, dict):
        _fail(f"require_pin: pin file {pin_file} is malformed: top level is not a table")
    refs = data.get("refs", {})
    if not isinstance(refs, dict):
        _fail(f"require_pin: pin file {pin_file} is malformed: [refs] is not a table")
    goldens = data.get("goldens", {})
    if not isinstance(goldens, dict):
        _fail(f"require_pin: pin file {pin_file} is malformed: [goldens] is not a table")
    entry = goldens.get(script.stem)
    if entry is None:
        _fail(f"require_pin: {script.name} has no entry in {pin_file}")
    if not isinstance(entry, dict):
        _fail(f"require_pin: {script.name} entry in {pin_file} is malformed: not a table")
    ref = entry.get("ref")
    if not isinstance(ref, str) or not ref:
        _fail(f"require_pin: {script.name} entry in {pin_file} has no ref")
    if ref == "none":
        return
    expected = refs.get(ref)
    if not isinstance(expected, str) or not expected:
        _fail(f"require_pin: {script.name} names ref {ref!r}, which has no commit in {pin_file}")
    basalt_ref = os.environ.get("BASALT_REF")
    if not basalt_ref:
        _fail(f"require_pin: {script.name} expects ref {ref} at commit {expected}, "
              f"but BASALT_REF is not set")
    assert basalt_ref
    if not Path(basalt_ref).is_dir():
        _fail(f"require_pin: {script.name} expects ref {ref} at commit {expected}, "
              f"but BASALT_REF ({basalt_ref}) is not an existing directory")
    top = _git(script, basalt_ref, "rev-parse", "--show-toplevel")
    if not top:
        _fail(f"require_pin: {script.name} expects ref {ref} at commit {expected}, "
              f"but git -C {basalt_ref} rev-parse --show-toplevel gave no output")
    if Path(top).resolve() != Path(basalt_ref).resolve():
        _fail(f"require_pin: {script.name} expects ref {ref} at commit {expected}, "
              f"but BASALT_REF ({basalt_ref}) is not the checkout root: "
              f"git reports the checkout root as {top}")
    found = _git(script, basalt_ref, "rev-parse", "HEAD")
    if found == expected:
        return
    message = (f"require_pin: {script.name} expects ref {ref} at commit {expected}, "
               f"but $BASALT_REF ({basalt_ref}) is at commit {found}")
    if os.environ.get("FLOWTILLA_ALLOW_REF_MISMATCH") == "1":
        print(f"WARNING: {message} (FLOWTILLA_ALLOW_REF_MISMATCH=1)", file=sys.stderr)
        return
    _fail(message)
