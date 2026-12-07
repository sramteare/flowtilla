#!/usr/bin/env python3
"""Tee a Basalt engine child process: relay stdin/stdout line by line, log both directions.

Usage: python tee_engine.py <log path> <engine script> <engine args...>

Every line written to the child's stdin is logged as "> <line>", every line read
from the child's stdout is logged as "< <line>", in the order they pass through,
under one lock. Text mode, UTF-8, newline="" so line endings are kept exactly;
the log stores lines without their "\\n", with "\\r" escaped as \\r.
Exits with the child's exit code when the child's stdout ends.
"""

import io
import subprocess
import sys
import threading


def log_line(lock, log_file, prefix, line):
    if line.endswith("\n"):
        line = line[:-1]
    line = line.replace("\r", "\\r")
    with lock:
        log_file.write(prefix + line + "\n")
        log_file.flush()


def relay_stdin(stdin, child_stdin, log_file, lock):
    try:
        for line in stdin:
            log_line(lock, log_file, "> ", line)
            child_stdin.write(line)
            child_stdin.flush()
        child_stdin.close()
    except (BrokenPipeError, OSError, ValueError):
        pass


def text(stream, encoding, newline, line_buffering=False):
    return io.TextIOWrapper(stream, encoding=encoding, newline=newline, line_buffering=line_buffering)


def main():
    if len(sys.argv) < 3:
        print("usage: tee_engine.py <log path> <engine script> <engine args...>", file=sys.stderr)
        return 2
    log_path = sys.argv[1]
    cmd = [sys.executable, sys.argv[2]] + sys.argv[3:]
    with open(log_path, "w", encoding="utf-8", newline="") as log_file:
        lock = threading.Lock()
        child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr)
        child_stdin = text(child.stdin, "utf-8", "")
        child_stdout = text(child.stdout, "utf-8", "", line_buffering=True)
        stdin = text(sys.stdin.buffer, "utf-8", "")
        stdout = text(sys.stdout.buffer, "utf-8", "", line_buffering=True)
        relay = threading.Thread(
            target=relay_stdin, args=(stdin, child_stdin, log_file, lock), daemon=True
        )
        relay.start()
        for line in child_stdout:
            log_line(lock, log_file, "< ", line)
            stdout.write(line)
            stdout.flush()
        child_stdout.close()
        child.wait()
        return child.returncode


if __name__ == "__main__":
    sys.exit(main())
