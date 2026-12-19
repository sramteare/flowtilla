#!/usr/bin/env python3
"""A small scripted stand-in for the fake engine, for test_wrapper.py only.

It is NOT the fake engine (conformance/fake-engine/fake_batch.py is that, and
the wrapper's tests run the wrapper over this script through SHADOW_FAKE_ENGINE
to keep every scenario deterministic): it speaks just enough of the engine's
wire for the wrapper's hold, reply, relay and registration tests. One scenario
per run, named by argv[1]:

  log <file>   copy every stdin byte to <file>, then exit 0
  talk         two lines, then wait for stdin's end and exit 0
  exit <code>  exit with <code> at once
  die          die of SIGTERM (no handler)
  sigterm      exit 7 on SIGTERM, after two ready lines
  sleeper      say nothing, live an hour (or until a signal)
  batch        INFO batch_slots=2, READY, one BT line, then on a `GO` stdin
               line a BWAIT/BADM pair and a held BT/BDONE run
  solo         INFO, READY, one T line, then on a `GO` line the rest and DONE
  bstop        INFO batch_slots=2, READY, one BT line; a `BSTOP 0` stdin line
               is answered with a passing PP line, `QUIT` ends the run with a
               BDONE

Python 3 standard library only.
"""
import os
import selectors
import signal
import sys
import time

STEP = 0.02


def out(line):
    sys.stdout.buffer.write(line.encode("utf-8") + b"\n")
    sys.stdout.buffer.flush()


def stdin_lines():
    """The stdin lines until EOF, each as a stripped str."""
    for raw in sys.stdin.buffer:
        yield raw.decode("utf-8", "replace").strip()


def wait_for(word, deadline_s=10.0):
    """Read stdin lines until one equals `word`; False at the deadline (the
    bytes past the word line in the same read are not for this scenario)."""
    sel = selectors.DefaultSelector()
    sel.register(0, selectors.EVENT_READ)
    buf = b""
    end = time.monotonic() + deadline_s
    try:
        while True:
            left = end - time.monotonic()
            if left <= 0:
                return False
            sel.select(left)
            chunk = os.read(0, 65536)
            if not chunk:
                return False
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if line.decode("utf-8", "replace").strip() == word:
                    return True
    finally:
        sel.close()


def main():
    # FAKE_SCENARIO names the scenario when the wrapper's own argv must be
    # something else (the entry test checks the argv the state records).
    scenario = os.environ.get("FAKE_SCENARIO") or (sys.argv[1] if len(sys.argv) > 1 else "talk")
    if scenario == "log":
        path = sys.argv[2]
        with open(path, "wb") as sink:
            while True:
                chunk = os.read(0, 65536)
                if not chunk:
                    break
                sink.write(chunk)
                sink.flush()
        return 0
    if scenario == "talk":
        out("hello")
        out("world")
        for _ in stdin_lines():
            pass
        return 0
    if scenario == "exit":
        return int(sys.argv[2])
    if scenario == "die":
        os.kill(os.getpid(), signal.SIGTERM)
        return 0
    if scenario == "sigterm":
        def handler(_signum, _frame):
            sys.exit(7)
        signal.signal(signal.SIGTERM, handler)
        out("INFO engine=0.0.1")
        out("READY 4096 stop")
        time.sleep(3600)
        return 0
    if scenario == "sleeper":
        # An idle engine: says nothing, and ends when the router is done with
        # its stdin (or a signal takes it first).
        for _ in sys.stdin.buffer:
            pass
        return 0
    if scenario == "batch":
        out("INFO engine=0.0.1 text_prompt=1 batch_slots=2")
        out("READY 4096 stop")
        out("BT 0 101")
        if not wait_for("GO"):
            return 1
        time.sleep(STEP)
        out("BWAIT 1")
        time.sleep(STEP)
        out("BADM 1 0")
        time.sleep(STEP)
        out("BT 0 102")
        time.sleep(STEP)
        out("BT 0 103")
        time.sleep(STEP)
        out("BDONE 0 3 stop 60.0")
        for line in stdin_lines():
            if line == "QUIT":
                break
        return 0
    if scenario == "solo":
        out("INFO engine=0.0.1")
        out("READY 4096 stop")
        out("T 101")
        if not wait_for("GO"):
            return 1
        time.sleep(STEP)
        out("T 102")
        time.sleep(STEP)
        out("DONE 2 5 1.0 40.0 stop 0 0 0")
        for line in stdin_lines():
            if line == "QUIT":
                break
        return 0
    if scenario == "bstop":
        out("INFO engine=0.0.1 batch_slots=2")
        out("READY 4096 stop")
        out("BT 0 201")
        for line in stdin_lines():
            if line == "BSTOP 0":
                out("PP 5 10 2.0 100.0")
            elif line == "QUIT":
                break
        out("BDONE 0 1 cancel 10.0")
        for _ in stdin_lines():
            pass
        return 0
    if scenario == "batchlp":
        # A batch run with logprobs, in the real order: the admission's T and
        # DONE, a continuing BADM, then windows where each BP group rides ahead
        # of its BT.
        out("INFO engine=0.0.1 text_prompt=1 batch_slots=2")
        out("READY 4096 stop")
        if not wait_for("GO"):
            return 1
        time.sleep(STEP)
        out("T 300")
        time.sleep(STEP)
        out("DONE 1 6 5.0 20.0 length 0 0 0")
        time.sleep(STEP)
        out("BADM 0 1")
        time.sleep(STEP)
        out("BP 0 201 -0.25")
        time.sleep(STEP)
        out("BP 0 202 -0.25")
        time.sleep(STEP)
        out("BT 0 201 202")
        time.sleep(STEP)
        out("BP 0 203 -0.25")
        time.sleep(STEP)
        out("BT 0 203")
        time.sleep(STEP)
        out("BDONE 0 3 stop 60.0")
        for line in stdin_lines():
            if line == "QUIT":
                break
        return 0
    if scenario == "bpfirst":
        # BP and a continuing BADM arrive before the first BT; a RELEASE
        # issued before the token must not flush the prefix on its own.
        out("INFO engine=0.0.1 batch_slots=2")
        out("READY 16")
        out("BADM 0 1")
        out("BP 0 201 -0.25")
        if not wait_for("GO"):
            return 1
        out("BT 0 201")
        out("BT 0 202")
        out("BDONE 0 2 stop 4.0")
        for line in stdin_lines():
            if line == "QUIT":
                break
        return 0
    if scenario == "errhold":
        # Slot 1 holds a run; an ERR (naming no slot) must not clear it.
        out("INFO engine=0.0.1 batch_slots=2")
        out("READY 4096 stop")
        if not wait_for("GO"):
            return 1
        time.sleep(STEP)
        out("BT 1 301")
        time.sleep(STEP)
        out("BT 1 302")
        time.sleep(STEP)
        out("BT 1 303")
        time.sleep(STEP)
        out("ERR slot 0: verify failed")
        time.sleep(STEP)
        out("BT 1 304")
        time.sleep(STEP)
        out("BDONE 1 4 stop 40.0")
        for line in stdin_lines():
            if line == "QUIT":
                break
        return 0
    if scenario == "stress":
        # A long, sustained burst of BT lines for slot 0, so a release lands
        # while the child is still emitting (the concurrency stress of the
        # flush race). argv[2] is the line count, argv[3] the per-line pause.
        out("INFO engine=0.0.1 batch_slots=2")
        out("READY 4096 stop")
        if not wait_for("GO"):
            return 1
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
        pause = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0004
        for i in range(1, n + 1):
            out(f"BT 0 {i}")
            if pause:
                time.sleep(pause)
        out(f"BDONE 0 {n} stop 100.0")
        for line in stdin_lines():
            if line == "QUIT":
                break
        return 0
    sys.stderr.write(f"fake_child: unknown scenario {scenario!r}\n")
    return 2


if __name__ == "__main__":
    sys.exit(main())