#!/usr/bin/env python3
"""Fake engine for P1-F1: every process logs each TERM it receives.

Usage: term_once.py LOG READY [worker]
The leader forks one worker in its process group; the worker writes its pid to
READY after installing the TERM handler. The leader delays its own exit after
recording TERM so the worker can finish on the group signal.
"""

import os
import signal
import sys
import time

log_path, ready_path = sys.argv[1], sys.argv[2]
role = sys.argv[3] if len(sys.argv) > 3 else "leader"


def on_term(signum, frame):
    with open(log_path, "a") as log:
        log.write(f"{os.getpid()}\n")
        log.flush()
    if role == "leader":
        time.sleep(0.2)
    os._exit(0)


signal.signal(signal.SIGTERM, on_term)

if role == "leader":
    child = os.fork()
    if child == 0:
        os.execv(
            sys.executable, [sys.executable, __file__, log_path, ready_path, "worker"]
        )
    while True:
        time.sleep(1)
else:
    tmp = ready_path + ".tmp"
    with open(tmp, "w") as out:
        out.write(str(os.getpid()))
    os.replace(tmp, ready_path)
    while True:
        time.sleep(1)
