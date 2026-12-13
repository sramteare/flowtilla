#!/usr/bin/env python3
# TM10b-1 G1a's silent fake: READY and not one INFO word - `engine_info()` owes
# `Unsupported` until the first INFO word arrives (TM9's gate), while `engine_view`
# answers `Ok` with Python's seeded `info`: NOT `{}` - `__init__` writes the
# BUILD.json `version` seed right after `self.info = {}` (basalt @ 0db0a4faa
# serve/engine/process.py 322, 330-333), and this stub's folder has no BUILD.json,
# so the seed is `null`; the conversation figures still show. QUIT ends it.
import sys

print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.strip() == "QUIT":
        break