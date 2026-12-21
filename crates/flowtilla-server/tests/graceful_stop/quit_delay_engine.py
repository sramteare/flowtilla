#!/usr/bin/env python3
"""Engine wrapper that adds a quit delay to the verbatim fake engine.

Runs ``conformance/fake-engine/fake_batch.py`` as a child with the same
arguments minus ``--quit-delay S`` (which the fake engine does not
understand: it is extracted verbatim from Basalt and must not be edited
by hand). Copies stdin to the child and the child's stdout to this
wrapper's stdout line by line. On reading a ``QUIT`` line it forwards
it, waits for the child to exit, sleeps S seconds, then exits with the
child's exit code - so a server that stops its engine waits for the
delay after the engine itself has ended, as if the engine's disk-tier
QUIT were slow.
"""
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

FAKE = (
    Path(__file__).resolve().parents[4] / "conformance" / "fake-engine" / "fake_batch.py"
)


def pop_option(argv, name):
    """The (value, the other arguments) of `name <value>` wherever it sits."""
    value, rest, i = None, [], 0
    while i < len(argv):
        if argv[i] == name and i + 1 < len(argv):
            value = argv[i + 1]
            i += 2
        else:
            rest.append(argv[i])
            i += 1
    return value, rest


def forward_stdout(child):
    """The child's stdout to this wrapper's stdout, a line at a time."""
    out = sys.stdout.buffer
    try:
        while True:
            line = child.stdout.readline()
            if not line:
                break
            out.write(line)
            out.flush()
    except (OSError, ValueError):
        pass


def main():
    delay_text, rest = pop_option(sys.argv[1:], "--quit-delay")
    delay = float(delay_text) if delay_text is not None else 0.0
    child = subprocess.Popen(
        [sys.executable, str(FAKE), *rest], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    if child.stdin is None or child.stdout is None:
        sys.exit("quit_delay_engine.py: the child got no stdin/stdout pipe")
    signal.signal(signal.SIGTERM, lambda *_: child.terminate())
    forwarder = threading.Thread(target=forward_stdout, args=(child,), daemon=True)
    forwarder.start()
    saw_quit = False
    try:
        while True:
            line = sys.stdin.buffer.readline()
            if not line:
                break
            try:
                child.stdin.write(line)
                child.stdin.flush()
            except (BrokenPipeError, OSError):
                break
            if line.strip() == b"QUIT":
                saw_quit = True
                break
    finally:
        try:
            child.stdin.close()
        except (BrokenPipeError, OSError, ValueError):
            pass
    code = child.wait()
    forwarder.join(timeout=35)
    if saw_quit and delay > 0:
        time.sleep(delay)
    sys.exit(code if code >= 0 else 128 - code)


if __name__ == "__main__":
    main()
