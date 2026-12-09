#!/usr/bin/env python3
"""Wrapper around conformance/fake-engine/fake_batch.py that records the raw
bytes written to the engine's stdin.

Removes `--record <file>` from its own arguments, starts fake_batch.py with the
remaining arguments, copies its stdout to the wrapper's stdout, and appends every
chunk read from stdin to <file> as raw bytes before writing it on to the child.

Used by the R7 stdin-diff run: Python's ProcessEngine and the Rust BasaltBackend
are each driven with this wrapper as the engine, and the two recordings of the
stdin byte stream are compared.

basalt @ 0db0a4faa, serve/tests/test_parallel.py (fake engine via Popen patch)
"""
import os
import signal
import subprocess
import sys
from pathlib import Path

FAKE = (Path(__file__).resolve().parent / "../../../../conformance/fake-engine/fake_batch.py")


def split_record(argv):
    """The (record file, the other arguments) of `--record <file>` wherever it sits."""
    record, rest, i = None, [], 0
    while i < len(argv):
        if argv[i] == "--record" and i + 1 < len(argv):
            record = argv[i + 1]
            i += 2
        else:
            rest.append(argv[i])
            i += 1
    return record, rest


def main():
    record, rest = split_record(sys.argv[1:])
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
