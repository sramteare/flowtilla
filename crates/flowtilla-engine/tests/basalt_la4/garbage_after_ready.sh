#!/usr/bin/env python3
# A line with a byte that is not valid UTF-8 AFTER READY, followed by a
# clean one: errors="replace" (process.py:355) makes the bad byte U+FFFD and
# the reader keeps reading.
import sys

sys.stdout.buffer.write(b"INFO engine=0.0.1 batch_slots=1\n")
sys.stdout.buffer.write(b"READY 4096 stop\n")
sys.stdout.buffer.write(b"GARB\xffAGE line\n")
sys.stdout.buffer.write(b"AFTER the broken byte\n")
sys.stdout.buffer.flush()
for line in sys.stdin:
    if line.strip() == b"QUIT":
        break
