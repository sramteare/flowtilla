#!/usr/bin/env python3
"""Record real Basalt wire transcripts: drive the reference ProcessEngine against the fake engine
through tee_engine.py, and save the exact stdin/stdout lines of each scenario.

Run from the worktree root:
  BASALT/.venv/bin/python -I crates/flowtilla-engine/tests/data/basalt/gen_wire_transcripts.py --basalt BASALT
  ... --check   reruns every scenario and compares with transcripts/*.txt (timings masked).
"""

import argparse
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent                 # crates/flowtilla-engine/tests/data/basalt
WORKTREE = HERE.parents[4]                             # the worktree root
TEE = HERE / "tee_engine.py"
FAKE = WORKTREE / "conformance" / "fake-engine" / "fake_batch.py"
TRANSCRIPTS = HERE / "transcripts"
LOGS = WORKTREE / "logs" / "transcripts"

COMMAND = "BASALT/.venv/bin/python -I crates/flowtilla-engine/tests/data/basalt/gen_wire_transcripts.py --basalt BASALT"
SAMPLING = {"temperature": 0.7, "top_p": 0.9, "top_k": 40, "seed": 7, "repetition_penalty": 1.1}
SOLO_SRC = "serve/engine/process.py:2017-2060 (generate: the GEN head), 2060-2146 (STOP and the drain), 686-700 (unload)"
BATCH_SRC = ("serve/engine/process.py:1417-1430 (generate_batched), 1672-1674 (the BGEN head), "
             "1754-1792 (BSTOP), 686-700 (unload)")
# What the reference really does with one request at a time in batch mode (never edited by hand): the wire shows it.
ALONE_NOTE = ("a lone generate_batched request runs solo: process.py:1511-1527 (alone) sends the prompt's GEN with "
              "its held-prompt ref (#handle); no BGEN/BADM/BT/BDONE line, those need a second request waiting "
              "(process.py:1535,1584), which this transcript set drives one at a time")
# A continuous engine runs every request in a slot, even a lone one: process.py:1510-1512
# (`and not self.info.get("continuous")`); the fake reports continuous=1 with --continuous
# (conformance/fake-engine/fake_batch.py:76).
CONTINUOUS_NOTE = ("a continuous engine runs even a lone request in a slot: process.py:1510-1512 "
                   "(`and not self.info.get(\"continuous\")`) skips the solo path, so the wire shows the slot "
                   "lines BGEN/BADM/BT/BDONE; requests are still driven one at a time, so the wire stays "
                   "deterministic")


def req(method, ids, max_new, sampling=None, cancel_after=None):
    return {"method": method, "ids": ids, "max_new": max_new, "sampling": sampling or {},
            "cancel_after": cancel_after}


SCENARIOS = [
    {"name": "solo_greedy", "flags": [], "source": SOLO_SRC,
     "drives": "one generate(list(b'hello'), 8, {}, cancel)",
     "requests": [req("generate", list(b"hello"), 8)]},
    {"name": "solo_sampling", "flags": [], "source": SOLO_SRC,
     "drives": "one generate(list(b'hello'), 8, {temperature, top_p, top_k, seed, repetition_penalty}, cancel)",
     "requests": [req("generate", list(b"hello"), 8, SAMPLING)]},
    {"name": "solo_cancel", "flags": [], "source": SOLO_SRC,
     "drives": "generate(list(b'LONGREPLY'), 200, {}, cancel), cancel set after the 3rd token (STOP, a short DONE)",
     "requests": [req("generate", list(b"LONGREPLY"), 200, cancel_after=3)]},
    {"name": "solo_windows_drafts", "flags": ["--windows", "--draft-counts"], "source": SOLO_SRC,
     "drives": "one generate(list(b'hello'), 8, {}, cancel) on an engine with --windows --draft-counts",
     "requests": [req("generate", list(b"hello"), 8)]},
    {"name": "batch_one", "flags": ["--max-running", "2"], "source": BATCH_SRC, "note": ALONE_NOTE,
     "drives": "one generate_batched(list(b'hello'), 8, {}, cancel)",
     "requests": [req("generate_batched", list(b"hello"), 8)]},
    {"name": "batch_drafts_windows", "flags": ["--max-running", "2", "--bdone-drafts", "--windows"], "source": BATCH_SRC,
     "note": ALONE_NOTE + "; with no BDONE line, --bdone-drafts changes nothing on this wire",
     "drives": "two generate_batched(list(b'hello'/'again'), 8, {}, cancel) one after the other",
     "requests": [req("generate_batched", list(b"hello"), 8), req("generate_batched", list(b"again"), 8)]},
    {"name": "batch_draft_counts", "flags": ["--max-running", "2", "--draft-counts"], "source": BATCH_SRC,
     "note": ALONE_NOTE + "; the solo run's DONE carries the draft counts (--draft-counts)",
     "drives": "one generate_batched(list(b'hello'), 8, {}, cancel)",
     "requests": [req("generate_batched", list(b"hello"), 8)]},
    {"name": "batch_cancel", "flags": ["--max-running", "2"], "source": BATCH_SRC,
     "note": ALONE_NOTE + "; the cancel of that solo run is a STOP and a DONE ... cancel "
             "(BSTOP/BDONE would be process.py:1754-1792, reached only once the request runs in a slot)",
     "drives": "generate_batched(list(b'LONGREPLY'), 200, {}, cancel), cancelled after 3 tokens",
     "requests": [req("generate_batched", list(b"LONGREPLY"), 200, cancel_after=3)]},
    {"name": "slot_one", "flags": ["--max-running", "2", "--continuous"], "source": BATCH_SRC,
     "note": CONTINUOUS_NOTE,
     "drives": "one generate_batched(list(b'hello'), 8, {}, cancel) on a continuous engine",
     "requests": [req("generate_batched", list(b"hello"), 8)]},
    {"name": "slot_drafts_windows", "flags": ["--max-running", "2", "--continuous", "--bdone-drafts", "--windows"],
     "source": BATCH_SRC, "note": CONTINUOUS_NOTE + "; the BDONE line carries the draft fields (--bdone-drafts)",
     "drives": "two generate_batched(list(b'hello'/'again'), 8, {}, cancel) one after the other on a continuous engine",
     "requests": [req("generate_batched", list(b"hello"), 8), req("generate_batched", list(b"again"), 8)]},
    {"name": "slot_draft_counts", "flags": ["--max-running", "2", "--continuous", "--draft-counts"],
     "source": BATCH_SRC, "note": CONTINUOUS_NOTE + "; the slot run's BDONE carries the draft counts (--draft-counts)",
     "drives": "one generate_batched(list(b'hello'), 8, {}, cancel) on a continuous engine",
     "requests": [req("generate_batched", list(b"hello"), 8)]},
    {"name": "slot_cancel", "flags": ["--max-running", "2", "--continuous"], "source": BATCH_SRC,
     "note": CONTINUOUS_NOTE + "; the cancel of the slot run is a BSTOP and a BDONE (process.py:1754-1792)",
     "drives": "generate_batched(list(b'LONGREPLY'), 200, {}, cancel), cancelled after 3 tokens, on a continuous engine",
     "requests": [req("generate_batched", list(b"LONGREPLY"), 200, cancel_after=3)]},
    {"name": "slot_sampling", "flags": ["--max-running", "2", "--continuous"], "source": BATCH_SRC,
     "note": CONTINUOUS_NOTE,
     "drives": "one generate_batched(list(b'hello'), 8, {temperature, top_p, top_k, seed, repetition_penalty}, cancel) "
               "on a continuous engine",
     "requests": [req("generate_batched", list(b"hello"), 8, SAMPLING)]},
]


def drive_request(engine, r):
    cancel = threading.Event()
    tokens = []
    gen = engine.generate_batched(r["ids"], r["max_new"], dict(r["sampling"]), cancel) \
        if r["method"] == "generate_batched" else \
        engine.generate(r["ids"], r["max_new"], dict(r["sampling"]), cancel)
    for t in gen:
        if t is not None:
            tokens.append(t)
            if r["cancel_after"] is not None and len(tokens) >= r["cancel_after"]:
                cancel.set()
    return tokens


def run_scenario(sc, log_path):
    """Start the engine (ProcessEngine -> tee_engine.py -> fake_batch.py), drive its requests, unload. Always unloaded."""
    real = subprocess.Popen
    with mock.patch.object(subprocess, "Popen",
                           lambda cmd, **kw: real([sys.executable, str(TEE), str(log_path), str(FAKE), *cmd[1:]], **kw)):
        engine = ProcessEngine("basalt", list(sc["flags"]))
    try:
        for r in sc["requests"]:
            drive_request(engine, r)
    finally:
        engine.unload()


def log_lines(log_path):
    return log_path.read_text(encoding="utf-8").splitlines()


def mask_line(ln):
    """Mask the timing fields (those containing '.') of DONE/BDONE lines."""
    body = ln[2:] if ln[:2] in ("> ", "< ") else ln
    word = body.split(" ", 1)[0]
    if word not in ("DONE", "BDONE"):
        return ln
    fields = [f if "." not in f else "<f>" for f in body.split()[1:]]
    return ln[:2] + " ".join([word] + fields)


def mask(lines):
    return [mask_line(l) for l in lines]


def basalt_commit(basalt):
    return subprocess.run(["git", "-C", str(basalt), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()


def write_transcript(sc, log_path, commit):
    header = [
        f"# generated_by: {COMMAND}",
        f"# basalt_commit: {commit}",
        f"# fake_flags: {' '.join(sc['flags']) if sc['flags'] else '(none)'}",
        f"# drives: {sc['drives']}",
        f"# source: {sc['source']}",
    ]
    if sc.get("note"):
        header.append(f"# note: {sc['note']}")
    TRANSCRIPTS.mkdir(parents=True, exist_ok=True)
    out = TRANSCRIPTS / f"{sc['name']}.txt"
    out.write_text("\n".join(header + log_lines(log_path)) + "\n", encoding="utf-8")
    return out


def disk_transcript_lines(name):
    lines = (TRANSCRIPTS / f"{name}.txt").read_text(encoding="utf-8").splitlines()
    return [l for l in lines if not l.startswith("# ")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basalt", required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    global ProcessEngine
    basalt = Path(a.basalt).resolve()
    sys.path.insert(0, str(basalt))
    from serve.engine.process import ProcessEngine
    import serve.engine.lifeline as lifeline

    LOGS.mkdir(parents=True, exist_ok=True)
    failures, mismatches = [], []
    try:
        for sc in SCENARIOS:
            log_path = LOGS / f"{sc['name']}{'.check' if a.check else ''}.log"
            try:
                run_scenario(sc, log_path)
            except Exception as e:  # noqa: BLE001 - report and go on with the rest
                failures.append((sc["name"], repr(e)))
                print(f"{'[check] ' if a.check else ''}FAILED {sc['name']}: {e!r}", flush=True)
                continue
            if a.check:
                old = mask(disk_transcript_lines(sc["name"]))
                new = mask(log_lines(log_path))
                if old != new:
                    mismatches.append(sc["name"])
                    print(f"MISMATCH {sc['name']}", flush=True)
                    for i, (o, n) in enumerate(zip(old, new)):
                        if o != n:
                            print(f"  line {i}: disk {o!r} != rerun {n!r}", flush=True)
                            break
                    if len(old) != len(new):
                        print(f"  line count: disk {len(old)} != rerun {len(new)}", flush=True)
            else:
                out = write_transcript(sc, log_path, basalt_commit(basalt))
                print(f"ok {sc['name']}: {len(log_lines(log_path))} wire lines -> {out.relative_to(WORKTREE)}", flush=True)
    finally:
        lifeline.reap(2.0)                             # no engine process left behind
    if failures:
        print(f"{len(failures)} scenario(s) failed", flush=True)
    if a.check:
        sys.exit(1 if mismatches or failures else 0)


if __name__ == "__main__":
    main()
