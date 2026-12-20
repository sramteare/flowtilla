#!/usr/bin/env python3
"""Reference-pin check shared by every tools/*_fixtures.py golden generator.

Each generator calls require_pin(__file__) first thing in main(). The pin
file (tools/basalt-ref.toml, next to the generator) maps the generator's
stem to a named ref; the name resolves to a FULL commit in [refs]. Unless
FLOWTILLA_ALLOW_REF_MISMATCH=1, the $BASALT_REF checkout must be exactly
at that commit or the generator exits 2. ref = "none" needs no checkout.
"""

import os
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import NoReturn


def _fail(message: str) -> NoReturn:
    print(message, file=sys.stderr)
    raise SystemExit(2)


def require_pin(script_file) -> None:
    script = Path(script_file).resolve()
    pin_file = script.parent / "basalt-ref.toml"
    try:
        with pin_file.open("rb") as fh:
            data = tomllib.load(fh)
    except OSError as exc:
        _fail(f"require_pin: cannot read pin file {pin_file}: {exc}")
    except tomllib.TOMLDecodeError as exc:
        _fail(f"require_pin: cannot parse pin file {pin_file}: {exc}")
    entry = data.get("goldens", {}).get(script.stem)
    if entry is None:
        _fail(f"require_pin: {script.name} has no entry in {pin_file}")
    ref = entry.get("ref")
    if ref == "none":
        return
    if not ref:
        _fail(f"require_pin: {script.name} entry in {pin_file} has no ref")
    expected = data.get("refs", {}).get(ref)
    if not expected:
        _fail(f"require_pin: {script.name} names ref {ref!r}, which has no commit in {pin_file}")
    basalt_ref = os.environ.get("BASALT_REF")
    if not basalt_ref:
        _fail(f"require_pin: {script.name} expects ref {ref} at commit {expected}, "
              f"but BASALT_REF is not set")
    assert basalt_ref
    try:
        found = subprocess.run(
            ["git", "-C", basalt_ref, "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        _fail(f"require_pin: {script.name} expects ref {ref} at commit {expected}, "
              f"but git -C {basalt_ref} rev-parse HEAD failed: {exc}")
    if found == expected:
        return
    message = (f"require_pin: {script.name} expects ref {ref} at commit {expected}, "
               f"but $BASALT_REF ({basalt_ref}) is at commit {found}")
    if os.environ.get("FLOWTILLA_ALLOW_REF_MISMATCH") == "1":
        print(f"WARNING: {message} (FLOWTILLA_ALLOW_REF_MISMATCH=1)", file=sys.stderr)
        return
    _fail(message)
