#!/usr/bin/env python3
# LA4 R3b stub engine (logs/briefs/la4-r3b-solo-cancel-bounds.md): answers READY and then
# does exactly what its words ask, logging every stdin line it read - so a test can assert
# the engine GOT a STOP or a BSTOP at once, and that a slot's BDONE can be late.
#
#   --slots N       INFO batch_slots=N slot_cache=1 continuous=1 (N >= 1); 0 is a solo engine
#   --late-bdone S  after a BSTOP, sleep S seconds before that slot's BDONE (the 2.0 s
#                   BDONE_WAIT_S review follow-up, P1852-1863, P1261-1265)
#   --one-token     a solo run answers ONE T line and then goes silent (no DONE): the
#                   stall-bound shape of the brief's concern 3
#   --silent        answers nothing after READY: the before-the-first-token shape
#   --no-quit       ignores QUIT and the EOF behind it (the QUIT rung closes the pipe): the
#                   shape of an engine that cannot read stdin (frozen)
#   --ignore-term   ignores SIGTERM: only a KILL ends it, as a frozen process's does
#   --gap S         seconds between streamed tokens (default 0.02)
#   --log F         append every stdin line read, one per line, flushed
#
# Run shapes mirror `conformance/fake-engine/fake_batch.py`: a BGEN is answered by one T
# and one `DONE 1 <ids> 5.0 20.0 length 0 0 0`, then BT windows until its BSTOP (fin
# cancel) or its cap (fin stop), then `BDONE <slot> <produced> <fin> 1.0`
# (fake_batch.py:231-261); a GEN streams T lines and ends `DONE <out> <ids> ... <fin>
# 0 0 0` (fake_batch.py:233-247); an SGEN is the solo run of a slot-cache engine, whose
# single BADM slot 0 (fake_batch.py:229) is answered on the first one. Tokens are ids
# 65 + n % 26: text bytes the sink decodes.
import os
import queue
import signal
import sys
import threading
import time

args = sys.argv[1:]


def word(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


SLOTS = int(word("--slots", "0"))
LATE_BDONE = float(word("--late-bdone", "0"))
GAP = float(word("--gap", "0.02"))
ONE_TOKEN = "--one-token" in args
SILENT = "--silent" in args
NO_QUIT = "--no-quit" in args
if "--ignore-term" in args:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
LOG = open(word("--log"), "a") if "--log" in args else None
_out_lock = threading.Lock()

print("INFO engine=stub" + (f" batch_slots={SLOTS} slot_cache=1 continuous=1" if SLOTS >= 1 else ""), flush=True)
print("READY 4096 stop", flush=True)

lines = queue.Queue()
stop_all = threading.Event()
bstops = {}
prompts = {}
hseq = 0


def emit(line):
    with _out_lock:
        print(line, flush=True)


def log(line):
    if LOG:
        LOG.write(line + "\n")
        LOG.flush()


def reader():
    rd = sys.stdin.buffer
    while True:
        raw = rd.readline()
        if not raw:
            break
        log(raw.decode().strip())
        lines.put(raw.decode().strip())
    lines.put(None)


threading.Thread(target=reader, daemon=True).start()


def ids_count(field):
    if field.startswith("#"):
        held, _, more = field[1:].partition("+")
        return prompts.get(int(held), 0) + len([x for x in more.split(",") if x])
    return len([x for x in field.split(",") if x])


def stream_run(kind, slot, cap, nids):
    if kind == "BGEN":
        bstops[slot] = False  # a new run clears its slot's old BSTOP (fake_batch.py:196)
        emit("T 65")
        emit(f"DONE 1 {nids} 5.0 20.0 length 0 0 0")
        emit(f"BADM {slot} 1")
        produced = 1
        while produced < cap and not bstops.get(slot):
            time.sleep(GAP)
            emit(f"BT {slot} {65 + produced % 26}")
            produced += 1
        fin = "cancel" if bstops.get(slot) else "stop"
        if LATE_BDONE > 0:
            time.sleep(LATE_BDONE)
        emit(f"BDONE {slot} {produced} {fin} 1.0")
        return
    if ONE_TOKEN:
        emit("T 65")
        return
    stop_all.clear()  # a new run clears the old STOP (fake_batch.py:196)
    out = 0
    while out < cap and not stop_all.is_set():
        emit(f"T {65 + out % 26}")
        out += 1
        time.sleep(GAP)
    fin = "cancel" if stop_all.is_set() else "stop"
    emit(f"DONE {out} {nids} 5.0 {out * GAP * 1000:.1f} {fin} 0 0 0")
    if kind == "SGEN":
        emit(f"BADM {slot} 0")


while True:
    line = lines.get()
    if NO_QUIT and line is None:
        continue
    if line is None or (line == "QUIT" and not NO_QUIT):
        os._exit(0)
    if SILENT:
        continue
    f = line.split()
    if not f:
        continue
    if line == "STOP":
        stop_all.set()
    elif f[0] == "BSTOP":
        bstops[int(f[1])] = True
    elif f[0] == "PROMPTI":
        hseq += 1
        prompts[hseq] = ids_count(f[-1]) if f[-1] != "img" else 0
        emit(f"PROMPT {hseq} {prompts[hseq]}")
    elif f[0] == "PMATCH":
        emit(f"PMATCH {f[1]} " + " ".join("0:0" for _ in range(max(SLOTS, 1))))
    elif f[0] in ("GEN", "SGEN", "BGEN"):
        slot = int(f[1]) if f[0] in ("SGEN", "BGEN") else None
        max_new = int(f[2] if slot is not None else f[1])
        threading.Thread(
            target=stream_run, args=(f[0], slot, max_new, ids_count(f[-1])), daemon=True
        ).start()
