#!/usr/bin/env python3
# An engine that says READY and then dies the fatal way: the reader's
# terminate branch (process.py:546-554) must end it without being asked.
import sys
import time

print("INFO engine=0.0.1 batch_slots=1", flush=True)
print("READY 4096 stop", flush=True)
print("ERR verify: timed out at layer 34", flush=True)
for line in sys.stdin:
    if line.strip() == "QUIT":
        break
time.sleep(60)
