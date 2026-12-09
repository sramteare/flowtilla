#!/usr/bin/env python3
# LA4 R5a conv stub engine (logs/briefs/la4-r5a-conv-figures.md): the FAKE of
# serve/tests/test_console_figures.py 46-57 in this adapter's stub shape. The
# Python fake reads PARK / PARK2 on stdin and prints the matching CONV line;
# the only stdin doors this adapter exposes are the control commands, so the
# two CONV lines ride on the two VRAM numbers the test's `vram` calls carry:
#
#   VRAM 1  -> CONV parked=6 ...   then its VRAM answer   (Python's PARK)
#   VRAM 2  -> CONV ... restored=187342 restored_ms=912.3 then its VRAM answer (PARK2)
#   QUIT    -> exit
#
# STATS (the post-READY write) is swallowed, like fake_batch.py swallows it.
import sys

PARK = "CONV parked=6 bytes=13314398618 evictions=3"
RESTORE = "CONV parked=5 bytes=12000000000 evictions=1 restored=187342 restored_ms=912.3"

print("INFO engine=conv-stub", flush=True)
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    line = raw.strip()
    if line == "VRAM 1":
        print(PARK, flush=True)
        print("VRAM expert_slots=0 vram_free_mib=1", flush=True)
    elif line == "VRAM 2":
        print(RESTORE, flush=True)
        print("VRAM expert_slots=0 vram_free_mib=2", flush=True)
    elif line == "QUIT":
        break
