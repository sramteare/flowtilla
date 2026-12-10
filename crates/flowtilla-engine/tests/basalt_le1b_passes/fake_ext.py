#!/usr/bin/env python3
"""Flowtilla test extension around the verbatim conformance/fake-engine/fake_batch.py:
adds --late-bdone S and a one-slot --fit; the fake itself stays verbatim.

Mode (a), `--record <file>` among the args (what the tests launch): the stdin
recorder tee_engine.py starts the fake as its child - FAKE is pointed at THIS
file, so the child lands in mode (b). tee_engine reads FAKE inside main().

Mode (b), engine mode: the verbatim fake behind a stdout proxy that answers an
explicit `--fit 1` with ` batch_slots=1` on the INFO line, and holds the FIRST
`BDONE ` line `--late-bdone S` seconds, marking `LATEBDONE <slot> freed=<0|1>`
in the `--log` file before releasing it - `freed=1` when the fake had already
handled a `PFREE` (conformance/fake-engine/fake_batch.py L152-155). The marker is
what LE1b used to carry inside the fake (basalt @ 0db0a4faa, serve/tests/test_parallel.py,
FAKE_BATCH); the `freed=` tail is new in r1e and rides on `LATEDONE` lines too.
LE1b r1d adds `--late-done S`: the FIRST solo `DONE ` line that ends a STOPped
run (finish word `cancel`) is held S seconds, marking `LATEDONE` in the `--log`
file before it goes out - the solo twin of `--late-bdone`. Without the option
nothing changes.
"""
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
one_slot = "--fit" in sys.argv and int(sys.argv[sys.argv.index("--fit") + 1]) == 1
log_path = sys.argv[sys.argv.index("--log") + 1] if "--log" in sys.argv else None
FAKE = Path(__file__).resolve().parent / "../../../../conformance/fake-engine/fake_batch.py"

_real = sys.stdout                                                    # the fake's own print()
_lock = threading.Lock()                                              # writes one whole line
_sent = [False]                                                       # the late BDONE was held
_sent_done = [False]                                                  # the late solo DONE was held
_pending = []                                                         # its thread, joined on a normal end


def _hold(line, slot, wait=None, marker="LATEBDONE"):
    time.sleep(late if wait is None else wait)
    with _lock:
        if log_path:                                                  # append only when writing
            free = Path(log_path + ".free")                           # the fake's PFREE log:
            freed = int(free.exists() and "PFREE" in free.read_text().split())  # fake_batch.py L152-155
            with open(log_path, "a") as f:
                f.write(f"{marker} {slot} freed={freed}\n")
                f.flush()
        _real.write(line)
        _real.flush()


class Proxy:
    def write(self, s):
        with _lock:
            if one_slot and s.startswith("INFO engine=0.0.1") and " batch_slots=" not in s:
                s = "INFO engine=0.0.1 batch_slots=1" + s[len("INFO engine=0.0.1"):]
                return _real.write(s)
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
sys.stdout = Proxy()
try:
    runpy.run_path(str(FAKE), run_name="__main__")
finally:
    sys.stdout = _real
    for t in _pending:
        t.join()
