#!/usr/bin/env python3
"""Golden fixtures: the engine's WAIT heartbeat line and stdout routing (basalt v0.12.0).

The Python reference tree comes from the environment and nowhere else: `$BASALT_REF` must name
the Basalt v0.12.0 checkout (the one with `.venv/bin/python`). There is no default path - the
tool refuses to guess one.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/wait_heartbeat_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file on disk (exit 1 on a
difference); regenerate, never edit by hand. Every route, progress and logging value is read from
Python (`serve/engine/process_run.py::EngineRun.read_output` and
`serve/engine/process_lines.py::log_unparsed`), never typed.
"""

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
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
        f"tools/wait_heartbeat_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the Basalt v0.12.0 checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/wait_heartbeat_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
sys.path.insert(0, str(ROOT))

from serve.engine.process_run import EngineRun

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-engine/tests/data/wait_heartbeat/routes.json"
REL_SCRIPT = "tools/wait_heartbeat_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/wait_heartbeat_fixtures.py"

CASES = [
    ("WAIT 0 1234\n", 2),
    ("WAIT 1 0\r\n", 2),
    ("WAIT x y\n", 2),
    ("WAIT 0 1234\n", 0),
    ("WAIT 3 77", 0),
    ("WAIT\n", 0),
    ("WAITING 5\n", 0),
    (" WAIT 0 1\n", 0),
    ("BWAIT 0\n", 0),
    ("BT 0 5 6\n", 2),
]


def run_one(line, batch):
    run = EngineRun(ended=False)
    run.slot_q = [queue.Queue() for _ in range(batch)]
    logged = []
    run.log = SimpleNamespace(write=logged.append, flush=lambda: None)
    proc = SimpleNamespace(stdout=[line], terminate=lambda: None)
    run.read_output(proc, threading.Condition())

    def taken(q):
        items = []
        while not q.empty():
            items.append(q.get_nowait())
        return [item for item in items if item is not None]

    places = [("lines", run.lines), ("prompt", run.prompt_q), ("trace", run.trace_q), ("cache", run.cache_q)]
    places += [(f"slot{i}", q) for i, q in enumerate(run.slot_q)]
    got = [name for name, q in places if taken(q)]
    return {"line": line, "batch": batch, "queue": got[0] if got else "none",
            "queues": got, "progress": run.batch_progress > 0, "logged": bool(logged)}


def build_rows():
    return [run_one(line, batch) for line, batch in CASES]


def header():
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return {"generated_by": REL_SCRIPT, "command": COMMAND, "basalt_commit": commit}


def dumps(obj):
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Golden fixtures: the engine's WAIT heartbeat line (basalt v0.12.0).")
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory, compare byte for byte with the file on disk")
    args = ap.parse_args()

    text = dumps({"header": header(), "rows": build_rows()})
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
