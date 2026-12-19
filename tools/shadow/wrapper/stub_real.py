#!/usr/bin/env python3
"""A stand-in for the real engine binary, for test_wrapper.py only.

The wrapper always runs it as `[stub, --list-flags]`, so the answer comes from
the environment: STUB_FLAGS the words to print on stdout (space-separated,
empty for nothing) and STUB_CODE the exit code. Defaults: a small flag list
and exit 0. Python 3 standard library only.
"""
import os
import sys

DEFAULT_FLAGS = "--serve --model --max-running --kv int8 --gpu-plan --gpu --gpu-mode --gpu-share"


def main():
    if "--list-flags" in sys.argv[1:]:
        flags = os.environ.get("STUB_FLAGS", DEFAULT_FLAGS)
        if flags:
            sys.stdout.write(flags + "\n")
            sys.stdout.flush()
    try:
        return int(os.environ.get("STUB_CODE", "0"))
    except ValueError:
        sys.stderr.write("stub_real: STUB_CODE is not a number\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())