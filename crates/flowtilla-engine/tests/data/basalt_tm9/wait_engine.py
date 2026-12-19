#!/usr/bin/env python3
"""TM9's admission-wait fake for the requests_processing test: ONE batch slot, so the
second request must WAIT for it (the admission line of serve/service.py 1078-1087 -
`active = max(0, min(max(1, total), running - waiting))` with waiting = queue_depth,
process.py 1941-1944). The first request runs a continuous stream (admission token +
BADM 1 + BT lines one per 20 ms + BDONE, the conformance fake's paths, fake_batch.py
161-262); the second request's PROMPTI is held and its PMATCH answered, and with the
one slot busy it waits for the slot - the wait the count must leave out. `--log <file>`
gets a mark the moment the second request's PMATCH is answered, so the test knows the
wait has begun. The INFO line carries the batch facts the session task reads
(process.py 448-452): `batch_slots=1`, `text_prompt=1`, `continuous=1`."""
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
seen = 0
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
        print(f"BDONE {slot} {produced} length 1.0", flush=True)
    else:
        print(f"BADM {slot} 0", flush=True)


print("INFO engine=0.0.1 text_prompt=1 batch_slots=1 continuous=1", flush=True)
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
        # slot. This engine runs ONE slot, so one pair, match 0.
        print(f"PMATCH {words[1]} 0:0", flush=True)
        with lock:
            seen += 1
            if seen >= 2 and log is not None:
                # The SECOND request's PMATCH: it has no free slot to take, so its
                # wait for the slot begins now.
                with open(log, "a", encoding="utf-8") as handle:
                    handle.write("WAITING\n")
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