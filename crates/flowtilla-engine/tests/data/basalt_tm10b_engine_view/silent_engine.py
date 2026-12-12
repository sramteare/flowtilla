#!/usr/bin/env python3
# TM10b-1 G1a's silent fake: READY and not one INFO word - `engine_info()` owes
# `Unsupported` until the first INFO word arrives (TM9's gate), and `engine_view`
# must answer an EMPTY `info` map with `Ok` in that case: Python's `info` is `{}`
# from each spawn (basalt @ 0db0a4faa serve/engine/process.py P323) and the
# conversation figures still show. QUIT ends it.
import sys

print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.strip() == "QUIT":
        break