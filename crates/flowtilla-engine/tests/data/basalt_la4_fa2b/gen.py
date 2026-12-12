#!/usr/bin/env python3
"""LA4-FA2b's golden: the fork-window health through the reference's real
`serve.engine.process.ProcessEngine`, on the repo's own slow-ready stub engine.

The stub (crates/flowtilla-engine/tests/basalt_la4/slow_ready_engine.sh, relative to
this script's grandparent) writes its pid file at once, sleeps `--ready-delay`, then
prints INFO and READY - so between the fork and READY the engine is a real process
that has not answered READY yet, exactly the window LA4-FA2b is about.

Run with the reference tree named by BASALT_REF (no default path, no home fallback):

    BASALT_REF=<the basalt tree at 0db0a4faa> python3 -I <this script>

Only the reference's public entry points run, in the order a real request makes them:
`ProcessEngine(..., lazy=True)` (P298, lazy returns before the spawn, P334-335),
`restart(tries=1)` on a thread (P717: `loading` True, `ended` True until READY),
`alive()` (P674-676: proc set AND not ended AND still running), `close()` (P2192).
Two snapshots are recorded exactly as Python gives them - `before_ready`, taken once
the stub's pid file exists (the fork has happened, READY has not), and `after_ready`,
once `restart` returns (READY seen, `ended` cleared at P440). Nothing in `golden.json`
is edited by hand: change this script and rerun the generator.

`--check` regenerates the two snapshots and compares them with `golden.json`
without writing: exit 0 when they match, 1 (with the difference) when they do not.
"""

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

ref = os.environ.get("BASALT_REF")
if not ref:
    sys.exit("BASALT_REF is not set: name the basalt reference tree (serve/ at 0db0a4faa)")
sys.path.insert(0, ref)

from serve.engine.process import ProcessEngine  # the reference's engine (P298)

HERE = Path(__file__).resolve().parent
OUT = HERE / "golden.json"
STUB = (HERE.parent.parent / "basalt_la4" / "slow_ready_engine.sh").resolve()
READY_DELAY = "3"
PID_POLL_S = 30.0


def snapshot(engine):
    """The three figures the Rust side must match, read from the reference itself."""
    return {"alive": engine.alive(), "loading": engine.loading, "proc_set": engine.proc is not None}


def drive():
    """The reference's own start of the stub, recorded at the two moments of the brief.

    `restart(tries=1)` blocks until READY (the ready loop, P378-427, ends only at READY
    or a timeout, and `ended` stays True until P440), so the before-ready snapshot is
    taken while that thread is still inside `__init__`: once the stub's pid file exists,
    the fork has happened and READY cannot have been answered yet.
    """
    if not STUB.is_file():
        sys.exit(f"the stub engine is missing: {STUB}")
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        pidfile = Path(tmp) / "pid"
        engine = ProcessEngine(str(STUB), ["--pid-file", str(pidfile), "--ready-delay", READY_DELAY],
                               lazy=True)
        thread = threading.Thread(target=engine.restart, kwargs={"tries": 1}, name="fa2b-start")
        thread.start()
        try:
            deadline = time.monotonic() + PID_POLL_S
            while not pidfile.exists():
                if not thread.is_alive():
                    sys.exit("the start thread ended before the stub wrote its pid file")
                if time.monotonic() > deadline:
                    sys.exit(f"the stub never wrote {pidfile}")
                time.sleep(0.01)
            before = snapshot(engine)
            thread.join(timeout=120)
            if thread.is_alive():
                sys.exit("restart(tries=1) never returned: the stub never answered READY")
            after = snapshot(engine)
        finally:
            engine.close()
    return {"before_ready": before, "after_ready": after}


def main():
    check = "--check" in sys.argv[1:]
    golden = drive()
    text = json.dumps(golden, indent=2) + "\n"
    if check:
        have = OUT.read_text() if OUT.is_file() else None
        if have == text:
            print("check: golden.json matches")
            return 0
        print(f"check: golden.json DIFFERS\n--- on disk\n{have}\n--- generated\n{text}")
        return 1
    OUT.write_text(text)
    print(f"wrote {OUT.name}: {json.dumps(golden)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())