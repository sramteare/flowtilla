#!/usr/bin/env python3
# LA4 R4 sleep stub engine (logs/briefs/la4-r4-sleep.md): answers READY, then the
# sleep family's control commands answer their VRAM line, and every stdin line it
# read goes to the --log file - so a test can assert what the engine GOT, in order:
#
#   SLEEP     -> VRAM expert_slots=0 vram_free_mib=900   (with --refuse-sleep: ERR no)
#   WAKE      -> VRAM expert_slots=8 vram_free_mib=100
#   VRAM [k]  -> VRAM expert_slots=2 vram_free_mib=<k>   (no k: the starting reserve, 0)
#   GEN n ... -> one T per --gap seconds to the cap n, then DONE (STOP ends fin cancel),
#                like tests/basalt_la4/stub_engine.sh's solo stream
#   QUIT      -> exit
#
# --frozen: after a SLEEP it was taken, the stub plays the driver-frozen engine: QUIT and
# the closed pipe behind it change nothing and a SIGTERM only logs "TERM" (it cannot run) -
# only a KILL ends it.
#
# --mute-sleep: a SLEEP it was asked is read and logged and NEVER answered - the sleep of a
# control command that gets no answer, which Python retires (serve/engine/process.py P848,
# P863-865); the fix run fe2 c NEW-2 drops its future while it waits.
#
# solo engine: the INFO carries no batch_slots, so the session task runs SoloCores.
import os
import signal
import sys
import threading
import time

args = sys.argv[1:]


def word(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


GAP = float(word("--gap", "0.02"))
REFUSE = "--refuse-sleep" in args
FROZEN = "--frozen" in args
MUTE = "--mute-sleep" in args
frozen = False
LOG = open(word("--log"), "a") if "--log" in args else None
_out = threading.Lock()
stop_all = threading.Event()


def emit(line):
    with _out:
        print(line, flush=True)


print("INFO engine=sleep-stub", flush=True)
print("READY 4096 stop", flush=True)


def stream(cap, nids):
    stop_all.clear()  # a new run clears the old STOP (fake_batch.py:196)
    out = 0
    while out < cap and not stop_all.is_set():
        emit(f"T {65 + out % 26}")
        out += 1
        time.sleep(GAP)
    fin = "cancel" if stop_all.is_set() else "stop"
    emit(f"DONE {out} {nids} 5.0 {out * GAP * 1000:.1f} {fin} 0 0 0")


for raw in sys.stdin.buffer:
    line = raw.decode().strip()
    if LOG:
        LOG.write(line + "\n")
        LOG.flush()
    if not line:
        continue
    if line == "QUIT" and not frozen:
        os._exit(0)
    f = line.split()
    if line == "STOP":
        stop_all.set()
    elif f[0] == "SLEEP":
        if MUTE:
            # read, logged above, and never answered: the caller's SLEEP is a
            # control command with no answer, so its future can only be abandoned.
            continue
        if FROZEN and not REFUSE:
            frozen = True
            signal.signal(signal.SIGTERM, lambda _s, _f: (LOG and (LOG.write("TERM\n"), LOG.flush())))
        emit("ERR no" if REFUSE else "VRAM expert_slots=0 vram_free_mib=900")
    elif f[0] == "WAKE":
        emit("VRAM expert_slots=8 vram_free_mib=100")
    elif f[0] == "VRAM":
        emit(f"VRAM expert_slots=2 vram_free_mib={f[1] if len(f) > 1 else '0'}")
    elif f[0] == "GEN":
        nids = len([x for x in f[-1].split(",") if x])
        threading.Thread(target=stream, args=(int(f[1]), nids), daemon=True).start()

# a frozen engine cannot even see the QUIT rung close the pipe: it waits for a KILL.
while frozen:
    time.sleep(0.05)
