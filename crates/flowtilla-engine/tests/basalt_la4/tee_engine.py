#!/usr/bin/env python3
"""Wrapper around conformance/fake-engine/fake_batch.py that records the raw
bytes written to the engine's stdin.

Removes `--record <file>` and the optional `--hold-gen <file>` from its own arguments, starts
fake_batch.py with the remaining arguments, copies its stdout to the wrapper's stdout, and appends
every chunk read from stdin to <file> as raw bytes before writing it on to the child.

`--hold-gen <file>` is a gate for a test that has to read a state while a request stands: while
that file EXISTS, a chunk carrying a line - at the chunk's start or after a `\n` - that begins with
`GEN `, `BGEN ` or `SGEN ` is held back. The tee waits for the file to go away (10 ms polls, 30 s
at most, after which it forwards as usual) BEFORE appending the chunk to the recording and before
writing it on to the child, so the recording shows what the child got and when. Without the flag
nothing is ever held and the bytes travel exactly as before.

Used by the R7 stdin-diff run: Python's ProcessEngine and the Rust BasaltBackend
are each driven with this wrapper as the engine, and the two recordings of the
stdin byte stream are compared.

basalt @ 0db0a4faa, serve/tests/test_parallel.py (fake engine via Popen patch)
"""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

FAKE = (Path(__file__).resolve().parent / "../../../../conformance/fake-engine/fake_batch.py")

HOLD_HEADS = (b"GEN ", b"BGEN ", b"SGEN ")
HOLD_POLL = 0.01
HOLD_GIVE_UP = 30.0


def pop_option(argv, name):
    """The (value, the other arguments) of `name <file>` wherever it sits."""
    value, rest, i = None, [], 0
    while i < len(argv):
        if argv[i] == name and i + 1 < len(argv):
            value = argv[i + 1]
            i += 2
        else:
            rest.append(argv[i])
            i += 1
    return value, rest


def generates(chunk):
    """True when the chunk has a line - at its start or after a `\\n` - that begins a generate."""
    starts = [0] + [i + 1 for i, byte in enumerate(chunk) if byte == 0x0A]
    return any(chunk[at:at + len(head)] == head for head in HOLD_HEADS for at in starts)


def wait_for_release(path):
    """Block while `path` exists: `HOLD_POLL` seconds per look, `HOLD_GIVE_UP` seconds at most."""
    stop = time.monotonic() + HOLD_GIVE_UP
    while path.exists() and time.monotonic() < stop:
        time.sleep(HOLD_POLL)


def main():
    record, rest = pop_option(sys.argv[1:], "--record")
    hold_gen, rest = pop_option(rest, "--hold-gen")
    hold = Path(hold_gen) if hold_gen else None
    if record is None:
        sys.exit("tee_engine.py: a --record <file> argument is required")
    child = subprocess.Popen([sys.executable, str(FAKE), *rest], stdin=subprocess.PIPE)
    to_child = child.stdin
    if to_child is None:
        sys.exit("tee_engine.py: the child got no stdin pipe")
    signal.signal(signal.SIGTERM, lambda *_: child.terminate())
    sink = open(record, "ab")
    try:
        while True:
            chunk = os.read(0, 65536)
            if not chunk:
                break
            if hold is not None and generates(chunk):
                wait_for_release(hold)
            sink.write(chunk)
            sink.flush()
            try:
                to_child.write(chunk)
                to_child.flush()
            except (BrokenPipeError, OSError):
                break
    finally:
        try:
            to_child.close()
        except OSError:
            pass
        code = child.wait()
    sys.exit(code if code >= 0 else 128 - code)


if __name__ == "__main__":
    main()
