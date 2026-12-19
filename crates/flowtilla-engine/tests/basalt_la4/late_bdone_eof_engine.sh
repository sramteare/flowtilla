#!/usr/bin/env python3
# LA4 fb1 (logs/briefs/la4-fix-b1-session-life.md) F5 stub: a two-slot batch
# engine whose slot's BT/BDONE burst is still in flight when the process ends.
# Python's pump `finally` (P574-583) puts `None` in EVERY queue, so a slot reader
# ends on its own slot's `None` - the control `None` must not cut a core that
# still reads `self.slot_q[slot]` (P1749) short before its `BDONE`. This stub
# answers a BGEN with the batch handshake, then a large burst of `BT <slot>`
# windows and the slot's `BDONE`, then exits, so a test can see the control EOF
# reach the core before the slot's `BDONE` was read.
#
#   --bt N   BT windows before the BDONE (default 2000)
#   --gap S  seconds between BT windows (default 0)
import os
import sys
import threading
import time

args = sys.argv[1:]


def word(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


SLOTS = 2
BT = int(word("--bt", "2000"))
GAP = float(word("--gap", "0"))
LOG = open(word("--log"), "a") if "--log" in args else None
_out = threading.Lock()
prompts = {}
hseq = 0


def emit(line):
    with _out:
        print(line, flush=True)


def log(line):
    if LOG:
        LOG.write(line + "\n")
        LOG.flush()


print("INFO engine=five-stub batch_slots=2 slot_cache=1 continuous=1", flush=True)
print("READY 4096 stop", flush=True)


def ids_count(field):
    if field.startswith("#"):
        held, _, more = field[1:].partition("+")
        return prompts.get(int(held), 0) + len([x for x in more.split(",") if x])
    return len([x for x in field.split(",") if x])


def run(slot, nids):
    emit("T 65")
    emit(f"DONE 1 {nids} 5.0 20.0 length 0 0 0")
    emit(f"BADM {slot} 1")
    for n in range(BT):
        emit(f"BT {slot} {65 + n % 26}")
        if GAP > 0:
            time.sleep(GAP)
    emit(f"BDONE {slot} {BT} stop 1.0")
    os._exit(0)


for raw in sys.stdin.buffer:
    line = raw.decode().strip()
    log(line)
    if not line:
        continue
    if line == "QUIT":
        os._exit(0)
    f = line.split()
    if f[0] == "PROMPTI":
        hseq += 1
        prompts[hseq] = ids_count(f[-1]) if f[-1] != "img" else 0
        emit(f"PROMPT {hseq} {prompts[hseq]}")
    elif f[0] == "PMATCH":
        emit(f"PMATCH {f[1]} " + " ".join("0:0" for _ in range(SLOTS)))
    elif f[0] == "BGEN":
        slot = int(f[1])
        nids = ids_count(f[-1])
        threading.Thread(target=run, args=(slot, nids), daemon=True).start()
