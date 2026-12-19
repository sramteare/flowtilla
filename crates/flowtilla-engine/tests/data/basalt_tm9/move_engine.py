#!/usr/bin/env python3
"""TM9's batch fake for the core-moving test, a minimal twin of the conformance fake's
prompt-hold and BGEN paths (fake_batch.py 48-70, 161-262): `PROMPTI <ids>` is held
and answered `PROMPT <handle> <len>` at once; `BGEN <slot> <max_new> ... #<handle>`
runs the admission (one token + its DONE), answers `BADM <slot> 1` for a continuous
run (max_new > 1), streams the slot's remaining tokens one per 20 ms as BT lines, and
ends with `BDONE <slot> <produced> length 1.0` - with the FIRST BDONE held 3 s, over
the release drain's 2 s "wait" (`batch_release.rs` 26), so a request whose first pass
ends MOVES to a new core while its old core keeps the slot until the held BDONE comes.
`--log <file>` gets a mark the moment the held BDONE is released. The INFO line carries
the facts the session task reads for a batched engine (`start.rs` 324-331,
process.py 448-452): `batch_slots=3`, `text_prompt=1`, `continuous=1`."""
import os
import queue
import sys
import threading
import time

STEP = 0.02

log = None
if "--log" in sys.argv:
    log = sys.argv[sys.argv.index("--log") + 1]

lines = queue.Queue()
prompts = {}
hseq = 0
held_first = True
lock = threading.Lock()


def hold(pids):
    """The prompt-hold answer, as the engine's input thread gives it (fake_batch.py 49-53)."""
    global hseq
    hseq += 1
    prompts[hseq] = pids
    print(f"PROMPT {hseq} {len(pids)}", flush=True)


def reader():
    for line in sys.stdin:
        lines.put(line.strip())
    lines.put(None)


def run_slot(slot, max_new, n_ids):
    global held_first
    # The admission run: one token and its DONE (fake_batch.py 232-250).
    print("T 100", flush=True)
    print(f"DONE 1 {n_ids} 5.0 20.0 length 0 0 0", flush=True)
    if max_new > 1:
        # A continuous run (fake_batch.py 256-261): BADM 1, then the slot's remaining
        # tokens, one per 20 ms, then the slot's BDONE.
        print(f"BADM {slot} 1", flush=True)
        produced = 1
        while produced < max_new:
            time.sleep(STEP)
            print(f"BT {slot} {100 + produced}", flush=True)
            produced += 1
        with lock:
            hold_bdone = held_first
            held_first = False
        if hold_bdone:
            time.sleep(3.0)
            if log is not None:
                with open(log, "a", encoding="utf-8") as handle:
                    handle.write("LATEBDONE\n")
        print(f"BDONE {slot} {produced} length 1.0", flush=True)
    else:
        print(f"BADM {slot} 0", flush=True)


print("INFO engine=0.0.1 text_prompt=1 batch_slots=3 continuous=1", flush=True)
print("READY 4096 stop", flush=True)
threading.Thread(target=reader, daemon=True).start()
while True:
    line = lines.get()
    if line is None or line == "QUIT":
        break
    words = line.split()
    if line.startswith("PROMPTI"):
        hold(
            [int(x) for x in words[-1].split(",")]
            if len(words) > 1 and words[-1] != "img"
            else []
        )
    elif line.startswith("PFREE "):
        prompts.pop(int(words[1]), None)
    elif line.startswith("PMATCH "):
        # The prompt-match answer (fake_batch.py 157-160): one `match:len` pair per
        # slot. These slots hold no conversation, so every match is 0 and every held
        # stream empty - the task then sends the whole prompt.
        pairs = " ".join(f"{b}:0" for b in range(3))
        print(f"PMATCH {words[1]} {pairs}", flush=True)
    elif line.startswith("BGEN "):
        slot = int(words[1])
        max_new = int(words[2])
        last = words[-1]
        if last.startswith("#"):
            handle, _, more = last[1:].partition("+")
            n_ids = len(prompts.get(int(handle), [])) + len([x for x in more.split(",") if x])
        else:
            n_ids = len(last.split(","))
        threading.Thread(
            target=run_slot, args=(slot, max_new, n_ids), daemon=True
        ).start()
# As the conformance fake (fake_batch.py 270): a plain exit fights the daemon threads
# over the stdout lock at interpreter shutdown.
sys.stdout.flush()
os._exit(0)