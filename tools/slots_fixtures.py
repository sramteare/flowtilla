#!/usr/bin/env python3
"""Golden fixtures for the /slots running rows (lane D, TG1b-2).

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the basalt @ 0db0a4faa checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one.

Usage:
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/slots_fixtures.py [--check]

The Rust `/slots` rows are written against these files; nothing here is Rust and no row is
hand-authored or derived from Rust: every `expected` is what basalt @ 0db0a4faa's own code
answers on a stub built from the case's `input`. The tool writes one file per case into
`crates/flowtilla-server/tests/data/slots_tg1b2/`:

    <NN>-<name>.json   {"name", "input", "expected"}   (that key order; `input` is everything
                       the stub was built from, `expected` is {"rows", "queue"})

Every file is written with `json.dump`'s parameters `indent=1, ensure_ascii=False,
allow_nan=False` and NO key sorting: a row's key order is the order the dict literal at
basalt @ 0db0a4faa `serve/service.py` 1148-1155 builds it in, so it is part of the contract.

What runs (the REAL functions, imported from the reference tree, never copied):

  serve.service.Service.slot_table   basalt @ 0db0a4faa `serve/service.py` 1095-1179, called
                                     UNBOUND on a stub service: the row loop (1140-1178), the
                                     owner/active split (1104, 1112-1124), the queue
                                     (1126-1128), the single reader's prefill_done (1130,
                                     1162), draft_len (1164-1165, 1171) and the tok_s of every
                                     running row (1167).
  serve.service.Service.slot_stats   1078-1087, bound onto the stub with types.MethodType: the
                                     `total` a row is built for and the `active` cut of the
                                     running list (1119).
  serve.service.Service._engine_slots  1089-1093, bound the same way: the view is the engine's
                                     only when it is a list of exactly `total` rows.
  serve.service.Service._rate_of     1054-1063, the staticmethod as it is (attached unbound, so
                                     `self._rate_of(st, rate)` is the real call): the rate over
                                     the samples of the last RATE_WINDOW_S = 2.0 s (75) once
                                     they span RATE_MIN_SPAN_S = 0.25 s (84), else the mean with
                                     the span floored.
  serve.service.RATE_SAMPLES         76, the stub's ring length: every request's ring is built
                                     `collections.deque(maxlen=RATE_SAMPLES)` and fed the case's
                                     samples in order, exactly as the service feeds it (242,
                                     1647, 1796), so a request with more tokens than the ring
                                     keeps only the newest RATE_SAMPLES of them (case 12).

`time.time` is patched (`serve.service.time.time`) to the case's `now` for the whole call, so
`tok_s`, `ttft_s` and the queue's `waited_s` are pinned.

The stub (`build_service(inp)`, module level and reusable - `import slots_fixtures` from tools/
works without running main):

  engine     `batch`, `max_context`, `queue_depth()` answering the input's `queue_depth`,
             `slot_view()` answering the input's `slot_view` (a list of {"owner", "held"} rows
             or None), `progress` (the input's [read, total] or None), `info` {} (no preempted
             slots), `slot_drafts` {} and NO `console` attribute, so `cons` is the three nulls
             (1134, 1146-1147) and a running row's drafts_offered/drafts_accepted stay what
             `slot_last` held (1174-1175).
  service    `status_lock` a fresh threading.Lock, `live_reqs` {i: (st, ring)} in the input's
             order, `status` {} (never busy: no case runs the 1109-1111 single-request
             fallback), `rate` an empty deque, `waiting` {}, `slot_last` {} and `history` [].
             An idle row is therefore the plain base row (1142-1155): these fixtures are the
             RUNNING rows, the idle rows' console figures are out of scope.
  st         one live request's status, the keys `slot_table` reads of the real one (basalt @
             0db0a4faa `serve/service.py` 1852-1858): `started`, `thread` (the engine's owner
             names it - `threading.get_ident()`, process.py 2003), `slot` (the sticky slot
             `_slot_of` gave it, 1659-1667), `first_token`, `generated`, `prompt_tokens`,
             `max_tokens`, `prompt_ms`, `reused`, `api`, `model`, `path`, `busy`, and the
             window counts `windows`, `window_tokens`, `run_windows`, `run_tokens` (0 or
             absent: 1164-1165 reads them `or 0`). Its ring holds ONE (time, n) sample PER
             TOKEN, n = 1..generated consecutively - that is how the service feeds it (1647) -
             at the case's stamps.

The case file's `input`:

  now      float; the patched time.time.
  engine   `batch` (the slot count), `max_context` (every row's n_ctx), `queue_depth` (what
           engine.queue_depth() answers), `slot_view` (the engine's rows, or null), `progress`
           ([read, total], or null).
  live     the live requests, in live_reqs insertion order. Each: `started`, `thread`, `slot`,
           `first_token`, `generated`, `prompt_tokens`, `max_tokens`, `prompt_ms`, `reused`,
           `api`, `model`, `path`, `busy`, `windows`, `window_tokens`, `run_windows`,
           `run_tokens` and `rate` (the ring's samples, [[time, n], ...], oldest first).

The case file's `expected`: `rows`, one per slot, and `queue`, the waiting requests - the live
ones the engine gave no slot to (owner mode) or the ones past the active cut, then
`self.waiting`, which is empty in every case here.

The 14 cases (NN in this order; each named for what it pins):

  01 no-owner-prefill   no engine slot view, two slots, one live request reading its prompt:
                        the plain prefill row on slot 0, one idle row, an empty queue
  02 active-cut         three slots, four live requests, queue_depth 1: slot_stats' active
                        count (1085-1087) cuts the running list to the three oldest and the
                        fourth waits (1119), with its waited_s (1126-1128)
  03 sticky-slots       no engine slot view: two running requests keep the slots 1 and 0 they
                        hold and a third with none takes the lowest free one (1120-1124), so
                        the rows are not in started order
  04 owner-mode         the engine's slot_view names its owners: the request it names runs on
                        that row whatever its own `slot` said, a view owner with no live request
                        leaves its row idle, and a live request in no row waits (1104,
                        1113-1118); an idle row's ctx_used is the view's `held` (1156-1157)
  05 owner-mode-decoding
                        the running row's own figures: ttft_s, draft_len over the finished
                        windows and the run in progress (1164-1171), the windowed tok_s (1167)
                        and ctx_used = prompt + generated over the view's `held`
  06 single-reader      one row reading and the engine's progress: prefill_done is min(read,
                        prompt) when that row is the only reader (1130, 1162)
  07 two-readers        two rows reading with the same progress: prefill_done is null on both,
                        the engine cannot say which prompt the read belongs to
  08 null-prompt-fields a decoding row with prompt_tokens, reused and prompt_ms all null:
                        prompt reads 0 (1160), ctx_used is 0 + generated, the two stay null
  09 zero-windows       a decoding row with no window at all: draft_len null (1171)
  10 tok-s-stall        100 tokens, 5 s of nothing, then 10 more: the rate is the last
                        RATE_WINDOW_S of samples alone, the stalled ones dropped (1057-1060)
  11 tok-s-young        3 tokens over 0.1 s: the window spans less than RATE_MIN_SPAN_S, so the
                        mean takes the floored span (1061-1063)
  12 tok-s-ring-1024    2000 tokens through a RATE_SAMPLES = 1024 ring: the oldest sample the
                        rate can see is the 977th, not the first (242, 1647)
  13 max-tokens-none    a running row whose request never named a maximum: max_tokens null
                        (1167)
  14 first-token-zero-generated
                        a running row whose first_token is set with generated 0: Python calls it
                        decoding (1161), its rate is the floored mean of 0 (1063) and its
                        prefill_done is the whole prompt (1162)

Regenerate, never edit by hand:
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/slots_fixtures.py

Check the files on disk against a fresh generation (exit 1 and name the first differing file
and the JSON path into it, plus every file the folder holds that generation would not write,
otherwise): the same command with `--check`.
"""

import argparse
import collections
import copy
import json
import os
import sys
import threading
import types
from pathlib import Path
from unittest import mock

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/slots_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the basalt @ 0db0a4faa checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/slots_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
if not ROOT.is_dir():
    sys.exit(f"{REFERENCE}={ROOT} is not a directory: it must name the Python reference tree")
sys.path.insert(0, str(ROOT))

from serve.service import RATE_SAMPLES, Service  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "crates/flowtilla-server/tests/data/slots_tg1b2"

# The folder also holds a hand-written README.md: the tool never writes it and --check never
# calls it unexpected.
KEEP = {"README.md"}

THREAD_A = 4101
THREAD_B = 4102
THREAD_C = 4103
THREAD_PHANTOM = 999      # case 04: a view owner with no live request behind it


# ------------------------------------------------------------------------------------------------ the stubs

class _EngineStub:
    """The engine object `slot_table` reads (service.py 1080-1093, 1131-1146, 1152): `batch`,
    `queue_depth()`, `slot_view()`, `progress`, `info`, `max_context`, `slot_drafts` - and no
    `console` attribute, so the engine-console figures stay the three nulls."""

    def __init__(self, e):
        self.batch = e["batch"]
        self.max_context = e["max_context"]
        self.progress = copy.deepcopy(e["progress"])
        self.info = {}
        self.slot_drafts = {}
        self._slot_view = copy.deepcopy(e["slot_view"])
        self._queue_depth = e["queue_depth"]

    def queue_depth(self):
        return self._queue_depth

    def slot_view(self):
        return copy.deepcopy(self._slot_view)


def _status_of(r):
    """One live request's status dict: the keys `slot_table` reads of the real one (service.py
    1852-1858). The window counts read as 0 when the request never had one (1164-1165)."""
    return {
        "started": r["started"],
        "thread": r["thread"],
        "slot": r["slot"],
        "first_token": r["first_token"],
        "generated": r["generated"],
        "prompt_tokens": r["prompt_tokens"],
        "max_tokens": r["max_tokens"],
        "prompt_ms": r["prompt_ms"],
        "reused": r["reused"],
        "api": r["api"],
        "model": r["model"],
        "path": r["path"],
        "busy": r.get("busy", True),
        "windows": r.get("windows") or 0,
        "window_tokens": r.get("window_tokens") or 0,
        "run_windows": r.get("run_windows") or 0,
        "run_tokens": r.get("run_tokens") or 0,
    }


class _ServiceStub:
    """A plain object with what the real `Service.slot_table` touches (service.py 1095-1179);
    never a Service subclass. `slot_stats`, `_engine_slots` and the staticmethod `_rate_of` are
    the real ones - bound with types.MethodType, `_rate_of` as it is, since it takes (s, rate)
    and not self - so every row comes from the reference code and never from this file."""

    def __init__(self, inp):
        inp = copy.deepcopy(inp)
        self.status_lock = threading.Lock()
        self.engine = _EngineStub(inp["engine"])
        self.status = {}
        self.rate = collections.deque(maxlen=RATE_SAMPLES)
        self.waiting = {}
        self.slot_last = {}
        self.history = []
        self.live_reqs = {}
        for i, r in enumerate(inp["live"]):
            ring = collections.deque(maxlen=RATE_SAMPLES)
            ring.extend(tuple(s) for s in r["rate"])
            st = _status_of(r)
            # the ring holds one sample per token, counting on from the first: its newest count is
            # the request's generated (service.py 1633, 1647)
            if ring and ring[-1][1] != st["generated"]:
                sys.exit(f"slots_fixtures: live request {i} has {len(ring)} rate samples whose "
                         f"newest count is {ring[-1][1]}, not its generated {st['generated']}")
            self.live_reqs[i] = (st, ring)
        self.slot_stats = types.MethodType(Service.slot_stats, self)
        self._engine_slots = types.MethodType(Service._engine_slots, self)
        self._rate_of = Service._rate_of


def build_service(inp):
    """One service stub from one case input: the engine and the live requests exactly as the
    input says, the real slot_table's dependencies bound onto it."""
    return _ServiceStub(inp)


def run_case(inp):
    """The expected dict for one case input: slot_table's (rows, queue).

    Pure: `slot_table` writes `st["slot"]` (1117, 1123) and reads the rings, so the stub is
    rebuilt from the input for every call and the input is never mutated; `time.time` is patched
    inside to the case's `now`.
    """
    with mock.patch("serve.service.time.time", return_value=inp["now"]):
        rows, queue = Service.slot_table(build_service(inp))
    return {"rows": rows, "queue": queue}


# ------------------------------------------------------------------------------------------------ the inputs

def _stamps(t0, step, n, n0=1):
    """n rate samples, one per token: (t0 + step * i, n0 + i) for i in 0..n-1, the way the
    service feeds the ring (service.py 1647) - the count running on from the request's first
    token, so a case that appends a second pass numbers it on (n0) instead of restarting.
    Rounded to the microsecond so the JSON carries the case's own stamps and not float noise."""
    return [[round(t0 + step * i, 6), n0 + i] for i in range(n)]


def _req(started, thread=THREAD_A, **kw):
    """One live request: the keys of the input's `live` entries, in the order the tool reads
    them. The defaults are the shape a request has while it reads its prompt - no first token
    yet, so `prompt_ms` and `reused` are still None (service.py 1854-1856) - and a decoding case
    overrides them."""
    r = {"started": started, "thread": thread, "slot": None, "first_token": None, "generated": 0,
         "prompt_tokens": 512, "max_tokens": 200, "prompt_ms": None, "reused": None,
         "api": "openai", "model": "model-a", "path": "/v1/chat/completions", "busy": True,
         "windows": 0, "window_tokens": 0, "run_windows": 0, "run_tokens": 0, "rate": []}
    r.update(kw)
    return r


def _view(*rows):
    """The engine's own slot_view: one {"owner", "held"} row per slot (process.py 2008-2015),
    the owner being the thread whose request runs in it and `held` the tokens it holds for the
    next turn."""
    return [{"owner": o, "held": h} for o, h in rows]


def base():
    """The shared base input: two slots, no engine slot view, no engine progress, and one live
    request reading its prompt - the plainest running row there is."""
    return {
        "now": 100.0,
        "engine": {"batch": 2, "max_context": 32768, "queue_depth": 0, "slot_view": None,
                   "progress": None},
        "live": [_req(99.5)],
    }


# ------------------------------------------------------------------------------------------------ the cases

def case_01():
    return copy.deepcopy(base())


def case_02():
    inp = copy.deepcopy(base())
    inp["engine"]["batch"] = 3
    inp["engine"]["queue_depth"] = 1
    inp["live"] = [_req(90.0 + i, prompt_tokens=100 * (i + 1)) for i in range(4)]
    return inp


def case_03():
    inp = copy.deepcopy(base())
    inp["engine"]["batch"] = 3
    inp["live"] = [_req(90.0, THREAD_A, slot=1),
                   _req(91.0, THREAD_B, slot=0),
                   _req(92.0, THREAD_C, prompt_tokens=700)]
    return inp


def case_04():
    inp = copy.deepcopy(base())
    inp["engine"]["batch"] = 3
    inp["engine"]["slot_view"] = _view((THREAD_B, 512), (THREAD_PHANTOM, 0), (None, 128))
    inp["live"] = [_req(90.0, THREAD_A, prompt_tokens=256),
                   _req(91.0, THREAD_B, prompt_tokens=128)]
    return inp


def case_05():
    inp = copy.deepcopy(base())
    inp["engine"]["slot_view"] = _view((THREAD_B, 0), (None, 256))
    inp["now"] = 100.45
    inp["live"] = [_req(98.5, THREAD_B, first_token=100.0, generated=10, prompt_tokens=100,
                        max_tokens=200, prompt_ms=12.3, reused=40, windows=1, run_windows=3,
                        window_tokens=4, run_tokens=6, rate=_stamps(100.0, 0.05, 10))]
    return inp


def case_06():
    inp = copy.deepcopy(base())
    inp["engine"]["slot_view"] = _view((THREAD_A, 0), (None, 0))
    inp["engine"]["progress"] = [300, 400]
    inp["live"] = [_req(99.0, prompt_tokens=250)]
    return inp


def case_07():
    inp = copy.deepcopy(base())
    inp["engine"]["slot_view"] = _view((THREAD_A, 0), (THREAD_B, 0))
    inp["engine"]["progress"] = [300, 400]
    inp["live"] = [_req(99.0, prompt_tokens=250),
                   _req(99.5, THREAD_B, prompt_tokens=300)]
    return inp


def case_08():
    inp = copy.deepcopy(base())
    inp["now"] = 100.3
    inp["live"] = [_req(99.0, first_token=99.5, generated=5, prompt_tokens=None,
                        rate=_stamps(99.5, 0.2, 5))]
    return inp


def case_09():
    inp = copy.deepcopy(base())
    inp["now"] = 101.0
    inp["live"] = [_req(99.0, first_token=100.0, generated=10, prompt_tokens=100, prompt_ms=21.7,
                        reused=0, rate=_stamps(100.0, 0.1, 10))]
    return inp


def case_10():
    inp = copy.deepcopy(base())
    inp["now"] = 106.89
    inp["live"] = [_req(99.5, first_token=100.0, generated=110, prompt_ms=33.1, reused=0,
                        rate=_stamps(100.0, 0.01, 100) + _stamps(105.99, 0.1, 10, 101))]
    return inp


def case_11():
    inp = copy.deepcopy(base())
    inp["now"] = 100.1
    inp["live"] = [_req(99.8, first_token=100.0, generated=3, prompt_tokens=64, prompt_ms=5.2,
                        reused=0, rate=_stamps(100.0, 0.05, 3))]
    return inp


def case_12():
    inp = copy.deepcopy(base())
    inp["now"] = 101.0
    inp["live"] = [_req(99.0, first_token=100.0, generated=2000, prompt_tokens=4096,
                        prompt_ms=120.5, reused=0,
                        rate=_stamps(100.0, 0.000001, 1000) + _stamps(100.001, 0.001, 1000, 1001))]
    return inp


def case_13():
    inp = copy.deepcopy(base())
    inp["now"] = 101.0
    inp["live"] = [_req(99.0, first_token=100.0, generated=5, max_tokens=None, prompt_ms=40.0,
                        reused=128, rate=_stamps(100.0, 0.25, 5))]
    return inp


def case_14():
    inp = copy.deepcopy(base())
    inp["now"] = 100.5
    inp["live"] = [_req(99.0, first_token=100.0, generated=0, prompt_tokens=250)]
    return inp


CASES = [
    ("01", "no-owner-prefill", case_01),
    ("02", "active-cut", case_02),
    ("03", "sticky-slots", case_03),
    ("04", "owner-mode", case_04),
    ("05", "owner-mode-decoding", case_05),
    ("06", "single-reader", case_06),
    ("07", "two-readers", case_07),
    ("08", "null-prompt-fields", case_08),
    ("09", "zero-windows", case_09),
    ("10", "tok-s-stall", case_10),
    ("11", "tok-s-young", case_11),
    ("12", "tok-s-ring-1024", case_12),
    ("13", "max-tokens-none", case_13),
    ("14", "first-token-zero-generated", case_14),
]


def build_docs():
    """Every case file as a document, in the order the corpus numbers them."""
    docs = {}
    for nn, slug, build in CASES:
        name = f"{nn}-{slug}"
        inp = build()
        docs[f"{name}.json"] = {"name": name, "input": inp, "expected": run_case(inp)}
    return docs


def _summarize(doc):
    """One line per case: how many rows, which are running, their states and tok_s, and the
    queue's waited_s - enough to see in a run's output what the case answers."""
    rows, queue = doc["expected"]["rows"], doc["expected"]["queue"]
    return (f"rows={len(rows)} running={[r['id'] for r in rows if r['is_processing']]}"
            f" states={[r['state'] for r in rows]} tok_s={[r['tok_s'] for r in rows]}"
            f" queue={[q['waited_s'] for q in queue]}")


# ------------------------------------------------------------------------------------------------ the json

def _render(obj) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def _ptr(part):
    return str(part).replace("~", "~0").replace("/", "~1")


def _first_diff(want, got, pointer=""):
    """The first place two decoded documents differ, as a JSON pointer (RFC 6901, `~` and `/`
    escaped) naming the two values; None when they are equal. Mappings are walked in `want`'s
    key order, so the pointer names the first key of the fresh generation that does not match."""
    here = pointer or "/"
    if isinstance(want, dict):
        if not isinstance(got, dict):
            return f"{here}: the file on disk holds {type(got).__name__}, the generation writes an object"
        for key in want:
            if key not in got:
                return f"{pointer}/{_ptr(key)}: the file on disk has no such key"
            diff = _first_diff(want[key], got[key], f"{pointer}/{_ptr(key)}")
            if diff is not None:
                return diff
        for key in got:
            if key not in want:
                return f"{pointer}/{_ptr(key)}: the file on disk carries a key the generation does not write"
        return None
    if isinstance(want, list):
        if not isinstance(got, list):
            return f"{here}: the file on disk holds {type(got).__name__}, the generation writes an array"
        if len(want) != len(got):
            return f"{here}: the file on disk holds {len(got)} entries, the generation writes {len(want)}"
        for i, (w, g) in enumerate(zip(want, got)):
            diff = _first_diff(w, g, f"{pointer}/{i}")
            if diff is not None:
                return diff
        return None
    if type(want) is not type(got) or want != got:
        return f"{here}: the file on disk holds {got!r}, the generation writes {want!r}"
    return None


def _compare(rel, want, want_text, path):
    """None when the file on disk is the file a fresh generation writes, else the message naming
    the first difference: the JSON path into it, or - when the values are the same - the fact
    that its key order or its number formatting differs, which is a difference too."""
    try:
        got_text = path.read_text(encoding="utf-8")
    except OSError:
        return f"{rel}: missing - a fresh generation writes it"
    if got_text == want_text:
        return None
    try:
        got = json.loads(got_text)
    except ValueError as exc:
        return f"{rel}: the file on disk does not parse as JSON ({exc})"
    diff = _first_diff(want, got)
    if diff is not None:
        return f"{rel}: {diff}"
    return f"{rel}: the same values, but the key order or the number formatting differs"


def main() -> int:
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    ap = argparse.ArgumentParser(description="Golden fixtures for the /slots running rows (TG1b-2 corpus).")
    ap.add_argument("--check", action="store_true",
                    help="compare the files on disk against a fresh generation, write nothing")
    args = ap.parse_args()

    docs = build_docs()
    files = {rel: _render(doc) for rel, doc in docs.items()}
    for rel, doc in docs.items():
        print(f"{rel[:-len('.json')]}: {_summarize(doc)}")

    if args.check:
        bad = [_compare(rel, doc, files[rel], OUT / rel) for rel, doc in docs.items()]
        bad = [msg for msg in bad if msg is not None]
        if OUT.is_dir():
            for path in sorted(OUT.iterdir()):
                if path.name not in files and path.name not in KEEP:
                    bad.append(f"{path.name}: unexpected - a fresh generation does not write it")
        if bad:
            for msg in bad:
                print(msg)
            return 1
        print(f"check ok: {len(files)} files match a fresh generation, nothing extra in the folder")
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        (OUT / rel).write_text(text, encoding="utf-8")
    print(f"wrote {len(files)} files into {OUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())