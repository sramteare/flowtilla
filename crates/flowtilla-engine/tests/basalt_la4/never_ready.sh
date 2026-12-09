#!/usr/bin/env python3
# An engine that loads forever: INFO, no READY, alive until the ladder ends
# it (the shape the `ready_s` deadline exists for, process.py:406-412).
import time

print("INFO engine=0.0.1", flush=True)
time.sleep(60)
