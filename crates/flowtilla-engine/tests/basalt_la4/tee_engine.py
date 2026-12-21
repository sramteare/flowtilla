#!/usr/bin/env python3
"""Wrapper around conformance/fake-engine/fake_batch.py that records the raw
bytes written to the engine's stdin.

Removes `--record <file>`, the optional `--hold-gen <file>` and the optional `--gate-bdone <file>`
from its own arguments, starts fake_batch.py with the remaining arguments, copies its stdout to the
wrapper's stdout, and appends every chunk read from stdin to <file> as raw bytes before writing it
on to the child.

`--hold-gen <file>` is a gate for a test that has to read a state while a request stands: while
that file EXISTS, a chunk carrying a line - at the chunk's start or after a `\n` - that begins with
`GEN `, `BGEN ` or `SGEN ` is held back. The tee waits for the file to go away (10 ms polls, 30 s
at most, after which it forwards as usual) BEFORE appending the chunk to the recording and before
writing it on to the child, so the recording shows what the child got and when. Without the flag
nothing is ever held and the bytes travel exactly as before.

`--gate-bdone <file>` (not `--hold-bdone`: `basalt_le1b_passes/fake_ext.py` re-enters this main with
its own bare `--hold-bdone` flag) is the same gate on the child's STDOUT, for a test that has to hold a slot
draining past its run's `DONE`: while that file EXISTS, a line the child writes that begins with
`BDONE ` is held back. ONLY with this flag does the wrapper give the child a stdout pipe of its
own and forward it line by line from a thread (every line flushed); without it the child keeps
inheriting this wrapper's stdout exactly as before. The wait is the same one - 10 ms polls, 30 s
at most, after which the line travels. Before the wrapper leaves, `main` joins that thread once
the child is waited - 35 s at most, past the give-up - so the child's last lines, a held `BDONE`
or an `ERR` death note, are never cut off by the interpreter's exit.

In `--gate-bdone` mode only, the wrapper also writes two timestamped sidecars alongside the
`--record` file, for diagnosing a hang while a `BDONE` is held: `<record>.out` gets one
`"<monotonic:.3f> "`-prefixed entry per forwarded stdout line (flushed right after the line
reaches this wrapper's stdout, so a held `BDONE` is stamped when it travels), preceded by a
`"<monotonic:.3f> HELD "` entry written before the wait when a `BDONE` is about to be held,
and `<record>.in` gets one `"<monotonic:.3f> "`-prefixed entry per stdin chunk; the `<record>`
file itself stays raw bytes exactly as before, and neither sidecar is written without
`--gate-bdone`.

Used by the R7 stdin-diff run: Python's ProcessEngine and the Rust BasaltBackend
are each driven with this wrapper as the engine, and the two recordings of the
stdin byte stream are compared.

basalt @ 0db0a4faa, serve/tests/test_parallel.py (fake engine via Popen patch)
"""
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

FAKE = (Path(__file__).resolve().parent / "../../../../conformance/fake-engine/fake_batch.py")

HOLD_HEADS = (b"GEN ", b"BGEN ", b"SGEN ")
HOLD_BDONE = b"BDONE "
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


def forward(child, hold, out_record):
    """The child's stdout to this wrapper's, a line at a time, every line flushed.

    `hold` is the `--gate-bdone` file: while it EXISTS, a line that begins `BDONE ` waits for it
    to go away (`wait_for_release`) before it travels. Every other line travels at once.

    Every forwarded line is also appended to `out_record` (in `--gate-bdone` mode only) as
    `f"{time.monotonic():.3f} "` followed by the raw line, flushed right after the line is
    written to this wrapper's stdout, so a held `BDONE` is stamped when it travels; a `BDONE`
    about to be held gets a `"<t> HELD "` line, flushed, before the wait instead.
    """
    out = sys.stdout.buffer
    stream = child.stdout
    if stream is None:
        return
    sink = open(out_record, "ab")
    try:
        while True:
            line = stream.readline()
            if not line:
                break
            if hold is not None and line.startswith(HOLD_BDONE):
                if hold.exists():
                    sink.write(f"{time.monotonic():.3f} HELD ".encode() + line)
                    sink.flush()
                wait_for_release(hold)
            out.write(line)
            out.flush()
            sink.write(f"{time.monotonic():.3f} ".encode() + line)
            sink.flush()
    finally:
        sink.close()


def main():
    record, rest = pop_option(sys.argv[1:], "--record")
    hold_gen, rest = pop_option(rest, "--hold-gen")
    hold = Path(hold_gen) if hold_gen else None
    hold_bdone, rest = pop_option(rest, "--gate-bdone")
    if record is None:
        sys.exit("tee_engine.py: a --record <file> argument is required")
    # The child's stdout is inherited - and so travels to whoever spawned this wrapper - unless a
    # `--gate-bdone` gate has to read it, which is the one case a pipe is given.
    forwarder = None
    if hold_bdone is None:
        child = subprocess.Popen([sys.executable, str(FAKE), *rest], stdin=subprocess.PIPE)
    else:
        child = subprocess.Popen(
            [sys.executable, str(FAKE), *rest], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        forwarder = threading.Thread(
            target=forward, args=(child, Path(hold_bdone), record + ".out"), daemon=True
        )
        forwarder.start()
    to_child = child.stdin
    if to_child is None:
        sys.exit("tee_engine.py: the child got no stdin pipe")
    signal.signal(signal.SIGTERM, lambda *_: child.terminate())
    sink = open(record, "ab")
    in_sink = open(record + ".in", "ab") if hold_bdone is not None else None
    try:
        while True:
            chunk = os.read(0, 65536)
            if not chunk:
                break
            if hold is not None and generates(chunk):
                wait_for_release(hold)
            sink.write(chunk)
            sink.flush()
            if in_sink is not None:
                in_sink.write(f"{time.monotonic():.3f} ".encode() + chunk)
                in_sink.flush()
            try:
                to_child.write(chunk)
                to_child.flush()
            except (BrokenPipeError, OSError):
                break
    finally:
        if in_sink is not None:
            in_sink.close()
        try:
            to_child.close()
        except OSError:
            pass
        code = child.wait()
        if forwarder is not None:
            forwarder.join(timeout=35)
    sys.exit(code if code >= 0 else 128 - code)


if __name__ == "__main__":
    main()
