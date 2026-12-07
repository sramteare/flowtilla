#!/usr/bin/env python3
"""Record real Basalt wire transcripts: drive the reference ProcessEngine against the fake engine
through tee_engine.py, and save the exact stdin/stdout lines of each scenario.

Run from the worktree root:
  BASALT/.venv/bin/python -I crates/flowtilla-engine/tests/data/basalt/gen_wire_transcripts.py --basalt BASALT
  ... --check   reruns every scenario and compares with transcripts/*.txt (timings masked).
"""

import argparse
import re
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
    {"name": "heldprompt_solo_one", "flags": ["--max-running", "2"], "source": BATCH_SRC, "note": ALONE_NOTE,
     "drives": "one generate_batched(list(b'hello'), 8, {}, cancel)",
     "requests": [req("generate_batched", list(b"hello"), 8)]},
    {"name": "heldprompt_solo_two", "flags": ["--max-running", "2", "--bdone-drafts", "--windows"], "source": BATCH_SRC,
     "note": ALONE_NOTE + "; with no BDONE line, --bdone-drafts changes nothing on this wire",
     "drives": "two generate_batched(list(b'hello'/'again'), 8, {}, cancel) one after the other",
     "requests": [req("generate_batched", list(b"hello"), 8), req("generate_batched", list(b"again"), 8)]},
    {"name": "heldprompt_solo_draft_counts", "flags": ["--max-running", "2", "--draft-counts"], "source": BATCH_SRC,
     "note": ALONE_NOTE + "; the solo run's DONE carries the draft counts (--draft-counts)",
     "drives": "one generate_batched(list(b'hello'), 8, {}, cancel)",
     "requests": [req("generate_batched", list(b"hello"), 8)]},
    {"name": "heldprompt_solo_cancel", "flags": ["--max-running", "2"], "source": BATCH_SRC,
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


TIMING = re.compile(r"\d+\.\d+")


def mask_count_line(ln):
    """Cancel scenarios: mask the generated token count (field 1 of DONE, field 2 of BDONE)."""
    body = ln[2:] if ln[:2] in ("> ", "< ") else ln
    fields = body.split()
    idx = {"DONE": 1, "BDONE": 2}.get(fields[0] if fields else "")
    if idx is None or len(fields) <= idx:
        return ln
    return ln[:2] + " ".join(fields[:idx] + ["<n>"] + fields[idx + 1:])


def checkable(lines, cancel):
    """One direction's lines ready for comparison; in cancel scenarios the token lines
    (< T / < BT) are timing-dependent, as is the DONE/BDONE count, so drop/mask them."""
    out = mask(lines)
    if cancel:
        out = [l for l in out if not (l.startswith("< T ") or l.startswith("< BT "))]
        out = [mask_count_line(l) for l in out]
    return out


def basalt_commit(basalt):
    return subprocess.run(["git", "-C", str(basalt), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()


def header_lines(sc, commit):
    header = [
        f"# generated_by: {COMMAND}",
        f"# basalt_commit: {commit}",
        f"# fake_flags: {' '.join(sc['flags']) if sc['flags'] else '(none)'}",
        f"# drives: {sc['drives']}",
        f"# source: {sc['source']}",
    ]
    if sc.get("note"):
        header.append(f"# note: {sc['note']}")
    return header


def write_transcript(sc, log_path, commit):
    TRANSCRIPTS.mkdir(parents=True, exist_ok=True)
    out = TRANSCRIPTS / f"{sc['name']}.txt"
    out.write_text("\n".join(header_lines(sc, commit) + log_lines(log_path)) + "\n", encoding="utf-8")
    return out


def disk_transcript_lines(name):
    return (TRANSCRIPTS / f"{name}.txt").read_text(encoding="utf-8").splitlines()


def check_scenario(sc, commit, new_body):
    """Compare disk transcript vs rerun: headers, then `>` and `<` lines each in their own
    order (the cross-direction interleaving is two tee threads racing, not cause and effect)."""
    problems = []
    disk = disk_transcript_lines(sc["name"])
    disk_head = [l for l in disk if l.startswith("# ")]
    disk_body = [l for l in disk if not l.startswith("# ")]
    new_head = header_lines(sc, commit)
    bad = [l for l in new_head + disk_head if TIMING.search(l)]
    if bad:
        problems.append(f"TIMING {sc['name']}: header line holds timing: {bad[0]!r}")
    if disk_head != new_head:
        problems.append(f"MISMATCH {sc['name']} header")
        for i, (o, n) in enumerate(zip(disk_head, new_head)):
            if o != n:
                problems.append(f"  header line {i}: disk {o!r} != rerun {n!r}")
                break
        if len(disk_head) != len(new_head):
            problems.append(f"  header count: disk {len(disk_head)} != rerun {len(new_head)}")
    cancel = sc["name"].endswith("_cancel")
    for prefix in ("> ", "< "):
        old = checkable([l for l in disk_body if l.startswith(prefix)], cancel)
        new = checkable([l for l in new_body if l.startswith(prefix)], cancel)
        if old != new:
            problems.append(f"MISMATCH {sc['name']} {prefix.strip()}")
            for i, (o, n) in enumerate(zip(old, new)):
                if o != n:
                    problems.append(f"  line {i}: disk {o!r} != rerun {n!r}")
                    break
            if len(old) != len(new):
                problems.append(f"  line count: disk {len(old)} != rerun {len(new)}")
    return problems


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
    commit = basalt_commit(basalt)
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
                problems = check_scenario(sc, commit, log_lines(log_path))
                if problems:
                    mismatches.append(sc["name"])
                    for p in problems:
                        print(p, flush=True)
            else:
                out = write_transcript(sc, log_path, commit)
                print(f"ok {sc['name']}: {len(log_lines(log_path))} wire lines -> {out.relative_to(WORKTREE)}", flush=True)
    finally:
        lifeline.reap(2.0)                             # no engine process left behind
    if failures:
        print(f"{len(failures)} scenario(s) failed", flush=True)
    if a.check:
        sys.exit(1 if mismatches or failures else 0)


if __name__ == "__main__":
    main()
