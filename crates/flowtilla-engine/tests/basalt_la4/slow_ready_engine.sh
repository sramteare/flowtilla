#!/usr/bin/env python3
# A Basalt engine that is slow to become ready: it records its own pid the
# moment it runs, prints INFO, waits `--ready-delay` seconds (so the READY
# handshake is still in flight during that window), then prints READY and
# serves stdin until EOF.
#
#   --pid-file F    write os.getpid() to F before anything else (lets a test
#                   observe the forked child without waiting for READY)
#   --ready-delay S seconds to sleep before READY (default 2)
#
# The pre-READY sleep makes `--ready-delay 600` an engine that stays alive and
# never answers, the shape a start that is cancelled during the spawn waits on.
import os
import sys
import threading
import time

args = sys.argv[1:]


def word(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


pidfile = word("--pid-file")
if pidfile:
    with open(pidfile, "w") as f:
        f.write(str(os.getpid()))
        f.flush()

# Sleep BEFORE touching stdout: a start cancelled during the spawn drops the
# child's stdout pipe, and a process already writing would die on the broken
# pipe (exit 120) instead of staying owned. Sleeping first keeps the child alive
# through the window, which is exactly what a cancelled start must still end.
time.sleep(float(word("--ready-delay", "2")))
print("INFO engine=slow_ready", flush=True)
print("READY 4096 stop", flush=True)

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
