#!/usr/bin/env python3
# LA4 R5b slow-QUIT stub engine (logs/briefs/la4-r5b-folders-quit.md): answers
# READY like the other stubs, and plays the disk-tier engine of
# process.py:87-88, 302 - one that writes the conversations it holds before it
# ends, so its QUIT takes seconds:
#
#   QUIT      -> sleep --quit-s seconds, append "SAVED" to --log, exit 0
#   SIGTERM   -> append "TERM" to --log, otherwise ignored (a save must not be
#                cut in half; only a KILL can end it before the SAVED)
#
# --quit-s S  seconds the QUIT takes (default 0)
# --log F     append every stdin line read, plus TERM / SAVED, one per line
import os
import signal
import sys
import time

args = sys.argv[1:]


def word(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


QUIT_SLEEP = float(word("--quit-s", "0"))
LOG = open(word("--log"), "a") if "--log" in args else None


def note(word):
    if LOG:
        LOG.write(word + "\n")
        LOG.flush()


def on_term(_sig, _frame):
    note("TERM")  # seen, and survived: the save goes on (PEP 475 resumes the sleep)


signal.signal(signal.SIGTERM, on_term)

print("INFO engine=slow-quit-stub", flush=True)
print("READY 4096 stop", flush=True)

for raw in sys.stdin.buffer:
    line = raw.decode().strip()
    note(line)
    if line == "QUIT":
        time.sleep(QUIT_SLEEP)
        note("SAVED")
        os._exit(0)
