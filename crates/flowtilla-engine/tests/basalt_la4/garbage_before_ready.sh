#!/usr/bin/env python3
# A line with a byte that is not valid UTF-8 BEFORE READY: the Python reads
# stdout with errors="replace" (process.py:355), so the bad byte is a
# replacement character, never the end of the engine.
import sys

sys.stdout.buffer.write(b"INFO garbage\xff=1\n")
sys.stdout.buffer.write(b"READY 4096 stop\n")
sys.stdout.buffer.flush()
for line in sys.stdin:
    if line.strip() == b"QUIT":
        break
