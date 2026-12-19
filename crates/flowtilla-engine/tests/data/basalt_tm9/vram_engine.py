#!/usr/bin/env python3
"""TM9's VRAM stub: one INFO line at start (so `engine_info()` has words to answer),
then the control commands the sleep family sends answer their `VRAM` line - `VRAM k`
answers `expert_slots=2 vram_free_mib=k`, the shape `tests/basalt_la4/sleep_engine.sh`
uses. This is the answer the backend must fold into the INFO map `engine_info()` reads
(process.py 855-861). QUIT ends it."""
import os
import sys

print("INFO engine=vram-stub", flush=True)
print("READY 4096 stop", flush=True)
for raw in sys.stdin.buffer:
    line = raw.decode().strip()
    if not line:
        continue
    words = line.split()
    if line == "QUIT":
        os._exit(0)
    if words[0] == "VRAM":
        reserve = words[1] if len(words) > 1 else "0"
        print(f"VRAM expert_slots=2 vram_free_mib={reserve}", flush=True)