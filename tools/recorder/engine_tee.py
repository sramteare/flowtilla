#!/usr/bin/env python3
"""Wrapper around the conformance fake engine that records the raw bytes written to the
engine's stdin, for tools/recorder/transcribe.py.

Like crates/flowtilla-engine/tests/basalt_la4/tee_engine.py, but the recording file comes
from the RC1_TEE_FILE environment variable (so the engine argv stays exactly what the
Python router passes) and the fake engine comes from RC1_FAKE_ENGINE (default:
conformance/fake-engine/fake_batch.py under the repo root, found from this file's
location). Every chunk read from stdin is appended to the recording file (opened in append
mode per chunk and flushed) before it is written on to the child. Signals are forwarded to
the child and the wrapper exits with the child's status.

basalt @ 0db0a4faa, serve/tests/test_parallel.py (fake engine via Popen patch)
"""
import os
import signal
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FAKE = os.environ.get("RC1_FAKE_ENGINE") or str(REPO_ROOT / "conformance" / "fake-engine" / "fake_batch.py")


def main():
    record = os.environ.get("RC1_TEE_FILE")
    if not record:
        sys.exit("engine_tee.py: the RC1_TEE_FILE environment variable is required")
    child = subprocess.Popen([sys.executable, FAKE, *sys.argv[1:]], stdin=subprocess.PIPE)
    to_child = child.stdin
    if to_child is None:
        sys.exit("engine_tee.py: the child got no stdin pipe")

    def forward(signum, _frame):
        try:
            child.send_signal(signum)
        except ProcessLookupError:
            pass

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, forward)

    try:
        while True:
            chunk = os.read(0, 65536)
            if not chunk:
                break
            with open(record, "ab") as sink:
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