#!/usr/bin/env python3
# LA4 fb1 (logs/briefs/la4-fix-b1-session-life.md) F4 stub: a solo engine whose
# VRAM answer is preceded by a stray line the command's reader must read past.
# Python's `_vram_command` (P847-861) reads `self.lines` until the answer, and a
# line that is neither `VRAM ` nor `ERR` is simply dropped (no `else`: the loop
# `continue`s). This stub emits a stray `DONE` before the `VRAM ` answer so a
# test can prove the session task drops it instead of handing it to the next
# request.
#
#   VRAM [k] -> "DONE 7 1 0.0 0.0 stop 0 0 0" then VRAM expert_slots=2 vram_free_mib=<k>
#   SLEEP    -> VRAM expert_slots=0 vram_free_mib=900
#   WAKE     -> VRAM expert_slots=8 vram_free_mib=100
#   GEN n ...-> one T per --gap seconds to the cap n, then DONE (STOP -> fin cancel)
#   QUIT     -> exit
import os
import sys
import threading
import time

args = sys.argv[1:]


def word(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


GAP = float(word("--gap", "0.02"))
LOG = open(word("--log"), "a") if "--log" in args else None
_out = threading.Lock()
stop_all = threading.Event()


def emit(line):
    with _out:
        print(line, flush=True)


def log(line):
    if LOG:
        LOG.write(line + "\n")
        LOG.flush()


print("INFO engine=vram-stray-stub", flush=True)
print("READY 4096 stop", flush=True)


def stream(cap, nids):
    stop_all.clear()
    out = 0
    while out < cap and not stop_all.is_set():
        emit(f"T {65 + out % 26}")
        out += 1
        time.sleep(GAP)
    fin = "cancel" if stop_all.is_set() else "stop"
    emit(f"DONE {out} {nids} 5.0 {out * GAP * 1000:.1f} {fin} 0 0 0")


for raw in sys.stdin.buffer:
    line = raw.decode().strip()
    log(line)
    if not line:
        continue
    if line == "QUIT":
        os._exit(0)
    f = line.split()
    if line == "STOP":
        stop_all.set()
    elif f[0] == "SLEEP":
        emit("VRAM expert_slots=0 vram_free_mib=900")
    elif f[0] == "WAKE":
        emit("VRAM expert_slots=8 vram_free_mib=100")
    elif f[0] == "VRAM":
        emit("DONE 7 1 0.0 0.0 stop 0 0 0")
        emit(f"VRAM expert_slots=2 vram_free_mib={f[1] if len(f) > 1 else '0'}")
    elif f[0] == "GEN":
        nids = len([x for x in f[-1].split(",") if x])
        threading.Thread(target=stream, args=(int(f[1]), nids), daemon=True).start()
