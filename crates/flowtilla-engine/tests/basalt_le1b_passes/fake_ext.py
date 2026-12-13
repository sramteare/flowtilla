#!/usr/bin/env python3
"""Flowtilla test extension around the verbatim conformance/fake-engine/fake_batch.py:
adds --late-bdone S and a one-slot --fit; the fake itself stays verbatim.

Mode (a), `--record <file>` among the args (what the tests launch): the stdin
recorder tee_engine.py starts the fake as its child - FAKE is pointed at THIS
file, so the child lands in mode (b). tee_engine reads FAKE inside main().

Mode (b), engine mode: the verbatim fake behind a stdout proxy that answers an
explicit `--fit 1` with ` batch_slots=1` on the INFO line, and holds the FIRST
`BDONE ` line `--late-bdone S` seconds, marking `LATEBDONE <slot>` in the
`--log` file before releasing it - exactly the two lines LE1b used to carry
inside the fake (basalt @ 0db0a4faa, serve/tests/test_parallel.py, FAKE_BATCH).
LE1b r1d adds `--late-done S`: the FIRST solo `DONE ` line that ends a STOPped
run (finish word `cancel`) is held S seconds, marking `LATEDONE` in the `--log`
file before it goes out - the solo twin of `--late-bdone`. Without the option
nothing changes.
LE1b r1e adds `--hold-bdone` (needs `--log`): the FIRST `BDONE ` line is held until
the TEST creates `<log>.release` - no timer decides the order - and one event log,
`<log>.events`, numbers every stdin line the fake receives (logged as the fake's
reader takes it, before the fake handles it) and the release (`BDONE-RELEASED
<slot>`, after a `HOLDCAP <slot>` when the 20 s safety cap let it go instead)
under one lock: one total order. A session that frees only after the BDONE runs
into the cap and fails at its loud `HOLDCAP` line (`stop_bound.rs` H1 test).
LE1b r2 adds `--hold-bt-for-bstop` (needs `--log`): the fake's later `BT ` lines wait -
before `_lock`, never under it - for a `BSTOP ` line on stdin, which sets `_bstop_seen` once
the fake's reader has put it in the fake's line queue (the wrapper swaps `queue.Queue` for one
that flags it), up to a 10 s cap that appends `HOLDBT-CAP` to the
`--log` file when it runs out. The FIRST `BT ` goes out as now, so the sink's stop is
asked for by the tokens it carries while the fake is blocked on the second: the reader
thread still queues the `BSTOP`, and once released the main loop takes it and the slot
ends `cancel` (FLAKE-LE1B-STOP: the run must end only through the stop, whatever the
load). Without the option nothing changes.
"""
import queue
import runpy
import sys
import threading
import time
from pathlib import Path

if "--record" in sys.argv[1:]:                                        # mode (a): the tee'd flow
    sys.path.insert(0, str((Path(__file__).resolve().parent / "../basalt_la4").resolve()))
    import tee_engine
    tee_engine.FAKE = Path(__file__).resolve()
    tee_engine.main()                                                 # never returns (sys.exit)

if "--late-bdone" in sys.argv:                                        # mode (b): the fake + proxy
    _at = sys.argv.index("--late-bdone")
    late = float(sys.argv[_at + 1])
    del sys.argv[_at:_at + 2]                                         # the fake never sees it
else:
    late = 0.0
if "--late-done" in sys.argv:
    _at = sys.argv.index("--late-done")
    late_done = float(sys.argv[_at + 1])
    del sys.argv[_at:_at + 2]
else:
    late_done = 0.0
hold_bdone = "--hold-bdone" in sys.argv
if hold_bdone:
    sys.argv.remove("--hold-bdone")
hold_bt = "--hold-bt-for-bstop" in sys.argv
if hold_bt:
    sys.argv.remove("--hold-bt-for-bstop")                               # the fake never sees it
one_slot = "--fit" in sys.argv and int(sys.argv[sys.argv.index("--fit") + 1]) == 1
log_path = sys.argv[sys.argv.index("--log") + 1] if "--log" in sys.argv else None
FAKE = Path(__file__).resolve().parent / "../../../../conformance/fake-engine/fake_batch.py"

_real = sys.stdout                                                    # the fake's own print()
_lock = threading.Lock()                                              # writes one whole line
_sent = [False]                                                       # the late BDONE was held
_sent_done = [False]                                                  # the late solo DONE was held
_pending = []                                                         # its thread, joined on a normal end
HOLD_CAP_S = 20.0                                                     # --hold-bdone's safety cap
_seq = [0]                                                            # the event log's last number
_bstop_seen = threading.Event()                                       # a `BSTOP ` line came on stdin
_bt_seen = [0]                                                        # the fake's `BT ` lines so far
_holdbt_out = [False]                                                 # the BT hold ran its cap once
HOLDBT_CAP_S = 10.0                                                   # --hold-bt-for-bstop's safety cap


class _BstopQueue(queue.Queue):
    """`--hold-bt-for-bstop`: the fake's line queue (`fake_batch.py` 34). A `BSTOP ` line sets
    `_bstop_seen` only AFTER it is in the queue, so the main loop takes it before its next window."""

    def put(self, item, block=True, timeout=None):
        super().put(item, block, timeout)
        if isinstance(item, str) and item.startswith("BSTOP "):
            _bstop_seen.set()


def _event(text):
    """Append `<seq> <text>` to `<log>.events`. The caller holds `_lock`: one total order."""
    _seq[0] += 1
    with open(log_path + ".events", "a") as f:
        f.write(f"{_seq[0]} {text}\n")
        f.flush()


class _Lines:
    """The fake's stdin bytes (`fake_batch.py` reads `sys.stdin.buffer.readline()` in its
    reader thread): each line is an event as the reader takes it, before the fake handles it."""

    def __init__(self, raw):
        self._raw = raw

    def readline(self):
        line = self._raw.readline()
        if line:
            with _lock:
                _event(line.decode("utf-8", "replace").rstrip("\n"))
        return line

    def __getattr__(self, name):
        return getattr(self._raw, name)


class _Stdin:
    """`sys.stdin` under `--hold-bdone`: its `buffer` is the logging `_Lines`."""

    def __init__(self, real):
        self.buffer = _Lines(real.buffer)
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)


def _hold_until_release(line, slot):
    release = Path(log_path + ".release")
    end = time.monotonic() + HOLD_CAP_S
    while not release.exists() and time.monotonic() < end:
        time.sleep(0.02)
    with _lock:
        if not release.exists():
            _event(f"HOLDCAP {slot}")
        _event(f"BDONE-RELEASED {slot}")
        _real.write(line)
        _real.flush()


def _hold(line, slot, wait=None, marker="LATEBDONE"):
    time.sleep(late if wait is None else wait)
    with _lock:
        if log_path:                                                  # append only when writing
            with open(log_path, "a") as f:
                f.write(f"{marker} {slot}\n")
                f.flush()
        _real.write(line)
        _real.flush()


class Proxy:
    def write(self, s):
        if hold_bt and s.startswith("BT "):
            _bt_seen[0] += 1
            if _bt_seen[0] > 1 and not _bstop_seen.is_set() and not _holdbt_out[0]:
                if not _bstop_seen.wait(HOLDBT_CAP_S):                 # never wait while holding `_lock`
                    _holdbt_out[0] = True
                    if log_path:                                       # append only when writing
                        with open(log_path, "a") as f:
                            f.write("HOLDBT-CAP\n")
                            f.flush()
        with _lock:
            if one_slot and s.startswith("INFO engine=0.0.1") and " batch_slots=" not in s:
                s = "INFO engine=0.0.1 batch_slots=1" + s[len("INFO engine=0.0.1"):]
                return _real.write(s)
            if hold_bdone and s.startswith("BDONE ") and not _sent[0]:
                _sent[0] = True
                t = threading.Thread(target=_hold_until_release, args=(s, s.split()[1]), daemon=True)
                _pending.append(t)
                t.start()
                return len(s)
            if late > 0 and s.startswith("BDONE ") and not _sent[0]:
                _sent[0] = True
                t = threading.Thread(target=_hold, args=(s, s.split()[1]), daemon=True)
                _pending.append(t)
                t.start()
                return len(s)
            if late_done > 0 and s.startswith("DONE ") and s.split()[5:6] == ["cancel"] and not _sent_done[0]:
                _sent_done[0] = True
                t = threading.Thread(target=_hold, args=(s, "solo", late_done, "LATEDONE"), daemon=True)
                _pending.append(t)
                t.start()
                return len(s)
            return _real.write(s)

    def flush(self):
        with _lock:
            _real.flush()

    def __getattr__(self, name):
        return getattr(_real, name)


# The fake's QUIT end is os._exit(0): a BDONE still held then dies with the process, as the
# daemon thread of the in-fake extension did - the wrapper adds no line the fake would not print.
if hold_bt:
    if not log_path:
        raise SystemExit("--hold-bt-for-bstop needs --log")
    queue.Queue = _BstopQueue                                     # the fake builds its queue from this
sys.stdout = Proxy()
if hold_bdone:
    sys.stdin = _Stdin(sys.stdin)
try:
    runpy.run_path(str(FAKE), run_name="__main__")
finally:
    sys.stdout = _real
    for t in _pending:
        t.join()
