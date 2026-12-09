#!/usr/bin/env python3
# A READY engine that keeps a written record of every line it reads on
# stdin, at the path named by `--stub-log <path>`. `fake_batch.py` swallows
# `STATS` silently, so this stub is what proves the post-READY `STATS` write
# (process.py:485-491) reaches the engine.
import sys

argv = sys.argv[1:]
log = argv[argv.index("--stub-log") + 1] if "--stub-log" in argv else None

def note(line):
    if log is not None:
        with open(log, "a") as handle:
            handle.write(line + "\n")

print("INFO engine=0.0.1 batch_slots=1", flush=True)
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    line = raw.strip()
    note(line)
    if line == "QUIT":
        break
