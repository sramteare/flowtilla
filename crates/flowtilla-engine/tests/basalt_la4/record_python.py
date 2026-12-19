#!/usr/bin/env python3
"""LA4 run R7, piece 2: record the stdin byte stream of Python's real ProcessEngine.

Drives `ProcessEngine` (basalt @ 0db0a4faa, serve/engine/process.py: `__init__` 298,
`generate` 2017, `generate_batched` 1417, `unload` 686) over the conformance fake engine,
wrapped in tests/basalt_la4/tee_engine.py, which appends every byte the engine's stdin
receives to a recording file. One recording per scenario is written to
crates/flowtilla-engine/tests/data/basalt_la4_stdin/<scenario>.txt; the Rust test
tests/basalt_la4_stdin.rs compares the bytes its own backend writes against them.

The engine command is swapped the way serve/tests/test_parallel.py 380-410 does it
(the Popen patch around the ProcessEngine start): lifeline.popen (serve/engine/lifeline.py)
calls `subprocess.Popen` by attribute, so patching the module attribute steers exactly the
engine spawn and nothing else.

Run from the repo root with the Basalt checkout as the only argument:

    <basalt>/.venv/bin/python -I -B crates/flowtilla-engine/tests/basalt_la4/record_python.py <basalt>
"""
import subprocess
import sys
import threading
from pathlib import Path

if len(sys.argv) != 2:
    sys.exit("usage: record_python.py <basalt checkout>")
BASALT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(BASALT))

from serve.engine.process import ProcessEngine  # noqa: E402  (the path exists only now)

HERE = Path(__file__).resolve().parent
TEEE = HERE / "tee_engine.py"
DATA = HERE.parent / "data" / "basalt_la4_stdin"

IDS = [1, 2, 3]  # the prompt both backends send, as engine token ids


def start(words, recording):
    """A running ProcessEngine whose engine is tee_engine.py recording into `recording`."""
    recording.write_bytes(b"")
    real = subprocess.Popen

    def patched(cmd, **kw):
        return real([sys.executable, str(TEEE), "--record", str(recording), *cmd[1:]], **kw)

    subprocess.Popen = patched
    try:
        return ProcessEngine("basalt", list(words))
    finally:
        subprocess.Popen = real


def read_to_end(engine, max_new, sampling, cancel):
    for _ in engine.generate(IDS, max_new, sampling, cancel):
        pass


def solo_one(recording):
    """A solo engine: one generate read to the end, then unload."""
    engine = start([], recording)
    try:
        read_to_end(engine, 4, {}, threading.Event())
    finally:
        engine.unload()


def batch_one(recording):
    """--max-running 2: the same request, then unload."""
    engine = start(["--max-running", "2"], recording)
    try:
        read_to_end(engine, 4, {}, threading.Event())
    finally:
        engine.unload()


def batch_two_in_turn(recording):
    """--max-running 2: two requests, the second starts after the first ended; then unload."""
    engine = start(["--max-running", "2"], recording)
    try:
        read_to_end(engine, 4, {}, threading.Event())
        read_to_end(engine, 4, {}, threading.Event())
    finally:
        engine.unload()


def batch_sampling(recording):
    """--max-running 2: one request with temperature 0.7, top_p 0.9, top_k 20 and seed 7."""
    sampling = {"temperature": 0.7, "top_p": 0.9, "top_k": 20, "seed": 7}
    engine = start(["--max-running", "2"], recording)
    try:
        read_to_end(engine, 4, sampling, threading.Event())
    finally:
        engine.unload()


def batch_cancel(recording):
    """--max-running 2: max_new 50, cancel after the 2nd token, then unload.

    `cancel` is answered the way serve/engine/process.py answers it on a lone batched
    request (the solo phase of `generate_batched`): the run is STOPped and drained to
    DONE before the held prompt is freed."""
    engine = start(["--max-running", "2"], recording)
    cancel = threading.Event()
    try:
        seen = 0
        for _ in engine.generate(IDS, 50, {}, cancel):
            seen += 1
            if seen == 2:
                cancel.set()
    finally:
        engine.unload()


SCENARIOS = [solo_one, batch_one, batch_two_in_turn, batch_sampling, batch_cancel]


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for scenario in SCENARIOS:
        recording = DATA / f"{scenario.__name__}.txt"
        scenario(recording)
        print(f"wrote {recording.relative_to(HERE.parents[2])} ({recording.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
