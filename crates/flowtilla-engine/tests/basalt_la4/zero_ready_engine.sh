#!/usr/bin/env python3
# An engine that answers `READY 0`: a usable-looking handshake that names no
# context. Python reads the context at process.py P399 and fails the start when
# `max_context <= 0` (P409-435), ending the child; this stub stays alive after
# `READY 0` (serving stdin until EOF) so a start that WRONGLY accepts it leaves
# a running process, and the fix's cleanup must end it.
import sys
import threading
import time

print("INFO engine=zero", flush=True)
print("READY 0 stop", flush=True)

awake = threading.Event()


def reader():
    rd = sys.stdin.buffer
    while True:
        raw = rd.readline()
        if not raw:
            break
    awake.set()


threading.Thread(target=reader, daemon=True).start()
awake.wait(600)
