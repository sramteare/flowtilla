#!/usr/bin/env python3
# An engine that names its failure and dies before READY: the shape of a
# bad word or a broken pack (process.py:425-431 reads the trailing ERR).
import sys

print("INFO x=1", flush=True)
print("ERR boom", flush=True)
sys.exit(1)
