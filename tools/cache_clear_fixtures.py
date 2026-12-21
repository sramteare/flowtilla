#!/usr/bin/env python3
"""Golden fixtures: the engine's CACHE CLEAR answer and stdout routing (basalt v0.10.0).

The Python reference tree comes from the environment and nowhere else: `$BASALT_REF` must name
the Basalt v0.10.0 checkout (the one with `.venv/bin/python`). There is no default path - the
tool refuses to guess one.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/cache_clear_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file on disk (exit 1 on a
difference); regenerate, never edit by hand. Every answer and route value is read from Python
(`serve/engine/process_control.py::ProcessEngine.clear_cache` and the pump's `line.startswith("CACHE ")`
test), never typed.
"""

import argparse
import json
import os
import platform
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
import importlib.util as _pin_importlib
sys.dont_write_bytecode = True
_pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
_pin_mod = _pin_importlib.module_from_spec(_pin_spec)
_pin_spec.loader.exec_module(_pin_mod)
_pin_mod.require_pin(__file__)

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/cache_clear_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the Basalt v0.10.0 checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/cache_clear_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
sys.path.insert(0, str(ROOT))

from serve.engine.process import ProcessEngine

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-engine/tests/data/cache_clear/answers.json"
REL_SCRIPT = "tools/cache_clear_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/cache_clear_fixtures.py"

LINES = [
    "CACHE conversations=3 ram_mib=120 disk_conversations=2 disk_mib=900\n",
    "CACHE conversations=0 ram_mib=0 disk_conversations=0 disk_mib=0",
    "CACHE ERR the cache is off\n",
    "CACHE ERR\n",
    "CACHE ERR   \n",
    "CACHE flag a=1\n",
    "CACHE a=-1 b=1.5 c=07\n",
    "CACHE a=１２\n",
    "CACHE a=²\n",
    "CACHE a=b=c\n",
    "  CACHE   a=1   \n",
    "CACHE\n",
    "CACHE n=9223372036854775808\n",
    "CACHE n=18446744073709551615\n",
    "CACHE n=18446744073709551616\n",
]

ROUTE_LINES = ["CACHE a=1", "CACHE", "CACHEX a=1", " CACHE a=1", "TRACE path=x"]


def fake():
    e = ProcessEngine("missing-executable", [], lazy=True)
    e.ended = False
    e.lines = queue.Queue()
    e.prompt_q = queue.Queue()
    e.slot_q = []
    e.trace_q = queue.Queue()
    e.cache_q = queue.Queue()
    e.cache_lock = threading.Lock()
    e.wlock = threading.Lock()
    writes = []
    e.proc = SimpleNamespace(poll=lambda: None, terminated=False,
                             stdin=SimpleNamespace(write=writes.append, flush=lambda: None),
                             terminate=lambda: setattr(e.proc, "terminated", True))
    return e, writes


def answer_after_the_send(e, writes, line):
    def later():
        while not writes:
            time.sleep(0.005)
        e.cache_q.put(line)
    threading.Thread(target=later, daemon=True).start()


def build_answers():
    rows = []
    for line in LINES:
        e, writes = fake()
        answer_after_the_send(e, writes, line)
        try:
            result = e.clear_cache(timeout=5)
            row = {"line": line, "result": result}
        except Exception as exc:
            row = {"line": line, "error": [type(exc).__name__, str(exc)]}
        row["writes"] = writes
        rows.append(row)
    return rows


def build_routes():
    return [{"route_line": line, "to_cache": line.startswith("CACHE ")} for line in ROUTE_LINES]


def collapsed_ranges(predicate):
    ranges = []
    start = None
    for codepoint in range(sys.maxunicode + 1):
        if predicate(chr(codepoint)):
            if start is None:
                start = codepoint
        elif start is not None:
            ranges.append([start, codepoint - 1])
            start = None
    if start is not None:
        ranges.append([start, sys.maxunicode])
    return ranges


def build_digit_ranges():
    decimal = collapsed_ranges(lambda c: c.isdecimal())
    other = collapsed_ranges(lambda c: c.isdigit() and not c.isdecimal())
    return decimal, other


def header():
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return {"generated_by": REL_SCRIPT, "command": COMMAND, "basalt_commit": commit}


def dumps(obj):
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Golden fixtures: CACHE CLEAR answers and routing (basalt v0.10.0).")
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory, compare byte for byte with the file on disk")
    args = ap.parse_args()

    decimal_ranges, other_digit_ranges = build_digit_ranges()
    text = dumps({
        "header": header(),
        "answers": build_answers(),
        "routes": build_routes(),
        "decimal_ranges": decimal_ranges,
        "other_digit_ranges": other_digit_ranges,
        "python_version": platform.python_version(),
    })
    if args.check:
        try:
            on_disk = OUT.read_text(encoding="utf-8")
        except OSError:
            sys.exit(f"--check: missing file {OUT}")
        if on_disk != text:
            sys.exit(f"--check: {OUT} differs from the regenerated fixtures")
        print("--check: file matches")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
