#!/usr/bin/env python3
# TM10b-1 G1a view stub (logs/briefs/tm10b1-g1a.md): two INFO words, then READY,
# then the CONV doors the test's VRAM calls carry - the same door shape as
# tests/basalt_la4/conv_engine.sh (the VRAM number names the line):
#
#   VRAM 1  -> CONV parked=6 bytes=100 cache_ms=1.5 evictions=0  (four facts)
#   VRAM 2  -> CONV parked=9 hits_ms=2.5   (overrides parked, adds hits_ms)
#   VRAM 3  -> CONV restored=7 restored_ms=0  (the totals' first line, 0.0 ms)
#   VRAM 4  -> CONV cache_ms=inf  (a float JSON cannot hold)
#   QUIT    -> exit
#
# STATS is not written; QUIT is the only ender the tests use.
import sys

print("INFO engine=view-stub", flush=True)
print("INFO quant=4", flush=True)
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    line = raw.strip()
    if line == "VRAM 1":
        print("CONV parked=6 bytes=100 cache_ms=1.5 evictions=0", flush=True)
        print("VRAM expert_slots=0 vram_free_mib=1", flush=True)
    elif line == "VRAM 2":
        print("CONV parked=9 hits_ms=2.5", flush=True)
        print("VRAM expert_slots=0 vram_free_mib=2", flush=True)
    elif line == "VRAM 3":
        print("CONV restored=7 restored_ms=0", flush=True)
        print("VRAM expert_slots=0 vram_free_mib=3", flush=True)
    elif line == "VRAM 4":
        print("CONV cache_ms=inf", flush=True)
        print("VRAM expert_slots=0 vram_free_mib=4", flush=True)
    elif line == "QUIT":
        break