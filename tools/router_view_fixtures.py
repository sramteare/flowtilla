#!/usr/bin/env python3
"""Golden fixtures for the router's own `/metrics` figures (TM10b-1 G2, lane A).

The Rust test of `views::telemetry_of` (`crates/flowtilla-router/src/views.rs`) compares against
the files this tool writes. Everything recorded here is produced by the REAL basalt @ 0db0a4faa
router code running on stub state - nothing is translated, copied or hand-authored.

The reference tree is taken from the environment and nowhere else: `$BASALT_REF` must name the
basalt @ 0db0a4faa checkout (the one with `.venv/bin/python`). There is no default path.

Usage:
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/router_view_fixtures.py [--check]

The tool writes one JSON file per case into
`crates/flowtilla-router/tests/data/views_tm10b/golden/`:

    <NN>-<name>.json   {"name", "input", "input_floats", "expected", "floats"}   (that key order;
                       a case may carry an optional top-level "note" right after "name")

`input` is the neutral shape the Rust test rebuilds the stub state from - no Python object, no
path, nothing lane D's corpus needs:

    {"now": <float>,
     "models": [{"name": <str>, "gpu": <int>, "pool": null | [<str>, ...]}],
     "queue": [{"model": <str>, "at": <float>, "holds": <bool>}],
     "swap": null | {"svc": <str>, "from": <str|null>, "phase": <str>, "since": <float>}}

Every name a `pool` lists (the lead first, then its replicas in pool order) is one of `models`,
so the replica gpu indices are readable in order from the pool list; a model outside any pool
carries `"pool": null`. `swap.svc` names the model being loaded, `swap.from` the one it replaces
(`null` for a load beside). `queue` is the router's waiting queue in order, `at` the turn's
`Turn.at` (basalt @ 0db0a4faa `serve/router.py` 255-262).

`expected` is the captured output of the real functions, recorded exactly as produced:

    swap cases    {"swap": <Router.swap_status()>}          the dict or null
    queue rows    {"queue": ..., "queue_model_queue": ...}  metrics(svc)["live"]["queue"]
    pool          {"replicas": ...}                         metrics(lead)["replicas"]

What runs (the REAL functions, imported from the reference tree, never copied):

  serve.router.Router.swap_status   basalt @ 0db0a4faa `serve/router.py` 784-790, bound onto the
                                    stub with `types.MethodType`: `from`, `to` (the swap's
                                    `svc.model`), `phase`, `elapsed_s` = round(now - since, 1)
                                    and `waiting` = len(self.queue) - the queue's length NOW,
                                    every turn holds or not. It reads none of the swap's `olds`.
  serve.router.Router.metrics       basalt @ 0db0a4faa `serve/router.py` 791-817, called through
                                    metrics_fixtures' `build_router`/`build_service` (lane D owns
                                    that tool; this one imports it and never edits it): the
                                    router-queue waiting rows (810-815, the `t.holds` filter and
                                    the `model_queue` gate) and the pool's `replicas` rows
                                    (796-802, `self.pools[svc]` order with each member's
                                    `gpu_index`; the row's `state`, `queued`, `tok_s` and `load`
                                    are the member's own `live` block, basalt @ 0db0a4faa
                                    `serve/service.py` 1211-1231).
  serve.router.Turn                 the queue turns are metrics_fixtures'
                                    `types.SimpleNamespace(svc=..., at=..., holds=...)`
                                    (build_router, lane D): the three attributes basalt @
                                    0db0a4faa `serve/router.py` 257-261 sets on a real turn, and
                                    the only ones 784-817 reads.

`time.time` is patched (`unittest.mock.patch` on the `time.time` the two modules use,
`serve.service.time.time` and `serve.router.time.time`) to return the case's `now` for the whole
capture, so `elapsed_s` and `waited_s` are pinned.

Every case file is written with `json.dump`'s parameters `indent=1, ensure_ascii=False,
allow_nan=False` and NO key sorting - the key order of every mapping is part of the contract, and
`-0.0` stays `-0.0`. A NaN or Inf anywhere would make `allow_nan=False` raise, so each side is
sanitized the way metrics_fixtures does it: the value is written as `null` and recorded in the
matching top-level list - `input_floats` for the input side, `floats` for the expected side - one
`[<JSON pointer into that side>, "NaN"|"Infinity"|"-Infinity"]` entry per value; both lists are
always present, empty when there is none (no case produces one today). Lane D's `_sanitize` and
`_render` do it, so the two corpora are formatted by the same code.

Regenerate, never edit by hand:
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/router_view_fixtures.py

Check the files on disk against a fresh generation (exit 1 and name each differing, missing or
extra file, by a path relative to the repo root, otherwise): the same command with `--check`.
"""

import argparse
import contextlib
import copy
import json
import os
import sys
import types
from pathlib import Path
from unittest import mock

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/router_view_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the basalt @ 0db0a4faa checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/router_view_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
if not ROOT.is_dir():
    sys.exit(f"{REFERENCE}={ROOT} is not a directory: it must name the Python reference tree")
sys.path.insert(0, str(ROOT))
# lane D's tool sits beside this one; `-I` keeps the script's own directory off sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import metrics_fixtures  # noqa: E402  (lane D: imported, never edited)
from serve.router import Router  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "crates/flowtilla-router/tests/data/views_tm10b/golden"

NOW = metrics_fixtures.NOW        # 1765411200.0, the patched time.time every case pins


# ------------------------------------------------------------------------------------------------ the captures

@contextlib.contextmanager
def _pinned(now):
    """The clock every capture runs under: both modules' `time.time` answer the case's `now`."""
    with mock.patch("serve.service.time.time", return_value=now), \
            mock.patch("serve.router.time.time", return_value=now):
        yield


def _service(model, template):
    """One service input of lane D's corpus: the shared base retargeted to this model and card."""
    s = copy.deepcopy(template)
    s["model"] = model["name"]
    s["gpu_index"] = model["gpu"]
    return s


def _metrics_input(case):
    """The metrics_fixtures input for one neutral case: one service per model that is not a pool
    tail, the pool tails as its `replicas`, the queue turns, and no swap - the real one is bound
    onto the stub below.

    A neutral `pool` lists every member, the lead first - Python's `self.pools[svc]` order, the
    order `replicas` answers. Lane D's input names only the tails there (`build_router` puts the
    lead back at the front, tools/metrics_fixtures.py 709-719), so the lead is dropped on the
    way."""
    members = {m["name"]: list(m["pool"]) for m in case["models"] if m["pool"]}
    named = {m["name"] for m in case["models"]}
    tails = set()
    for lead, group in members.items():
        if lead not in group:
            sys.exit(f"router_view_fixtures: the pool {lead!r} does not list itself first")
        for name in group:
            if name not in named:
                sys.exit(f"router_view_fixtures: the pool {lead!r} names {name!r}, which is not one of the models")
        tails.update(group[1:])
    for name in sorted(tails):
        if sum(1 for group in members.values() if name in group) > 1:
            sys.exit(f"router_view_fixtures: {name!r} is a replica of more than one pool")
    template = metrics_fixtures.base()["services"][0]
    inp = metrics_fixtures.base()
    inp["now"] = case["now"]
    inp["services"] = [_service(m, template) for m in case["models"] if m["name"] not in tails]
    inp["router"]["pools"] = {lead: group[1:] for lead, group in members.items()}
    inp["router"]["replicas"] = [_service(m, template) for m in case["models"] if m["name"] in tails]
    inp["router"]["queue"] = [dict(t) for t in case["queue"]]
    inp["router"]["swap"] = None
    return inp


def _stub(case):
    """The stub router of one neutral case, with the REAL `Router.swap_status` bound onto it.

    metrics_fixtures' `_RouterStub` answers `swap_status` from the raw input dict (lane D's corpus
    never reaches the real one); here the real function is bound and `swap` carries the shape
    router.py 1548-1553 creates - `svc` the service object, `from`, `olds`, `phase`, `since`.
    `olds` is empty because 784-790 never reads it."""
    inp = _metrics_input(case)
    services = [metrics_fixtures.build_service(s) for s in inp["services"]]
    router = metrics_fixtures.build_router(inp, services)
    by_model = {s.model: s for s in services}
    swap = case["swap"]
    router.swap = None if swap is None else {
        "svc": by_model[swap["svc"]], "from": swap["from"], "olds": [],
        "phase": swap["phase"], "since": swap["since"],
    }
    router.swap_status = types.MethodType(Router.swap_status, router)
    return router, by_model


def _metrics(case, model, **kwargs):
    """`Router.metrics` on freshly built stubs (the calls must not leak into each other)."""
    router, by_model = _stub(case)
    with _pinned(case["now"]):
        return Router.metrics(router, by_model[model], **kwargs)


def capture_swap(case):
    """`Router.swap_status()` on the real bound function."""
    router, _ = _stub(case)
    with _pinned(case["now"]):
        return {"swap": router.swap_status()}


def capture_queue(case):
    """`metrics(svc)["live"]["queue"]`, with and without the `model_queue` gate (router.py 810-815)."""
    return {"queue": _metrics(case, "model-a")["live"]["queue"],
            "queue_model_queue": _metrics(case, "model-a", model_queue=True)["live"]["queue"]}


def capture_replicas(case):
    """`metrics(lead)["replicas"]`: one row per pool member, `self.pools[svc]` order (router.py 796-802)."""
    return {"replicas": _metrics(case, "model-a")["replicas"]}


# ------------------------------------------------------------------------------------------------ the cases

def _model(name, gpu, pool=None):
    return {"name": name, "gpu": gpu, "pool": pool}


def case_01():
    """No swap under way: `swap_status` answers null (router.py 787-789, `if not s`)."""
    return {"now": NOW, "models": [_model("model-a", 0)], "queue": [], "swap": None}


def case_02():
    """A swap unloading an old: `from` set, phase "unloading", and `waiting` counts ALL the queued
    turns - the three holds or not (router.py 790, `len(self.queue)`, no `holds` filter)."""
    return {"now": NOW, "models": [_model("model-a", 0), _model("model-b", 1)],
            "queue": [{"model": "model-a", "at": NOW - 30.0, "holds": True},
                      {"model": "model-b", "at": NOW - 20.0, "holds": False},
                      {"model": "model-a", "at": NOW - 10.0, "holds": True}],
            "swap": {"svc": "model-b", "from": "model-a", "phase": "unloading", "since": NOW - 4.5}}


def case_03():
    """A load beside: nothing to end, so `from` is null and the phase starts at "loading"
    (router.py 1552, `"unloading" if olds else "loading"`)."""
    return {"now": NOW, "models": [_model("model-a", 0), _model("model-b", 1)], "queue": [],
            "swap": {"svc": "model-b", "from": None, "phase": "loading", "since": NOW - 2.0}}


def case_04():
    """A load that failed while unloading: Python has no failing phase. `_swap`'s handler returns
    the failure without writing `phase` (router.py 1666-1697), so the swap keeps the half it was
    in - the word the read answers is the phase itself, never "failing"."""
    return {"now": NOW, "models": [_model("model-a", 0), _model("model-b", 1)], "queue": [],
            "swap": {"svc": "model-b", "from": "model-a", "phase": "unloading", "since": NOW - 7.0}}


def case_05():
    """The same for a load that failed after the olds were out: the phase stands at "loading"
    (router.py 1662-1665 set it, 1666-1697 left it)."""
    return {"now": NOW, "models": [_model("model-a", 0), _model("model-b", 1)], "queue": [],
            "swap": {"svc": "model-b", "from": "model-a", "phase": "loading", "since": NOW - 1.5}}


def case_06():
    """`elapsed_s` on a binary tie: 12.25 is exact, and `round(12.25, 1)` is banker's - 12.2.
    Recorded as Python gives it, whichever way that falls (router.py 789)."""
    return {"now": NOW, "models": [_model("model-a", 0), _model("model-b", 1)], "queue": [],
            "swap": {"svc": "model-b", "from": "model-a", "phase": "loading", "since": NOW - 12.25}}


def case_07():
    """`elapsed_s` on a fractional second: 3.35 is not exact in binary, so the round falls the
    other way from case 06's tie. Recorded as Python gives it (router.py 789)."""
    return {"now": NOW, "models": [_model("model-a", 0), _model("model-b", 1)], "queue": [],
            "swap": {"svc": "model-b", "from": "model-a", "phase": "loading", "since": NOW - 3.35}}


def case_08():
    """The waiting rows: turns for this model and another, holding and not, `at` a fractional
    offset each - 0.25 and 0.05 are the .x5 ties of `round(now - t.at, 1)` (router.py 812-813).
    `queue` is the console's read (every held turn), `queue_model_queue` the scrape's (this
    model's turns only)."""
    return {"now": NOW, "models": [_model("model-a", 0), _model("model-b", 1)],
            "queue": [{"model": "model-a", "at": NOW - 0.25, "holds": True},
                      {"model": "model-b", "at": NOW - 0.15, "holds": True},
                      {"model": "model-a", "at": NOW - 0.05, "holds": False},
                      {"model": "model-b", "at": NOW - 1.35, "holds": True},
                      {"model": "model-a", "at": NOW - 2.5, "holds": True}],
            "swap": None}


def case_09():
    """A three-member pool on cards 2, 0 and 1 in that order: `replicas` is one row per member in
    `self.pools[svc]` order, each carrying its own `gpu_index` (router.py 796-802). Every member
    stands at the corpus base - idle, nothing queued, no load - so the rows differ by their card
    alone and the case pins the order and the gpu field."""
    return {"now": NOW,
            "models": [_model("model-a", 2, ["model-a", "rep-1", "rep-2"]),
                       _model("rep-1", 0), _model("rep-2", 1)],
            "queue": [], "swap": None}


# (number, slug, note, the neutral input, the capture)
CASES = [
    ("01", "no-swap", None, case_01, capture_swap),
    ("02", "swap-unloading", None, case_02, capture_swap),
    ("03", "swap-loading-beside", None, case_03, capture_swap),
    ("04", "swap-failed-unloading",
     "a load that failed keeps the phase it was in: basalt @ 0db0a4faa serve/router.py 1666-1697 "
     "returns the failure without writing `phase`, and the worker clears `self.swap` only after "
     "(1561-1587) - Python has no failing word to answer", case_04, capture_swap),
    ("05", "swap-failed-loading",
     "the same for the half after the olds are out (router.py 1662-1665 set the phase, "
     "1666-1697 left it): the word is the phase itself", case_05, capture_swap),
    ("06", "elapsed-tie", None, case_06, capture_swap),
    ("07", "elapsed-fraction", None, case_07, capture_swap),
    ("08", "queue-rows",
     "`queue` is metrics(svc)[\"live\"][\"queue\"] with model_queue False (the JSON /metrics "
     "branch, basalt @ 0db0a4faa serve/handler.py 542), `queue_model_queue` with it True (the "
     "Prometheus scrape, basalt @ 0db0a4faa serve/handler.py 529): the holding turns of the whole "
     "queue, or of this model alone", case_08, capture_queue),
    ("09", "pool-replicas",
     "metrics(lead)[\"replicas\"]: one row per pool member in `self.pools[svc]` order "
     "(basalt @ 0db0a4faa serve/router.py 796-802), each with its own gpu_index", case_09,
     capture_replicas),
]


# ------------------------------------------------------------------------------------------------ the files

def build_files():
    """Every output file as text, in case order."""
    files = {}
    for nn, slug, note, build, capture in CASES:
        case = build()
        expected = capture(case)
        input_floats = []
        floats = []
        doc = {"name": f"{nn}-{slug}"}
        if note is not None:
            doc["note"] = note
        doc.update({"input": metrics_fixtures._sanitize(case, "", input_floats),
                    "input_floats": input_floats,
                    "expected": metrics_fixtures._sanitize(expected, "", floats),
                    "floats": floats})
        files[f"{nn}-{slug}.json"] = metrics_fixtures._render(doc)
    return files


def _summarize(expected):
    """One line per case: what the capture answered."""
    if "swap" in expected:
        swap = expected["swap"]
        if swap is None:
            return "swap null"
        return (f"swap from={swap['from']!r} to={swap['to']!r} phase={swap['phase']!r} "
                f"elapsed_s={swap['elapsed_s']!r} waiting={swap['waiting']}")
    if "replicas" in expected:
        rows = ", ".join(f"{r['gpu']}:{r['state']}" for r in expected["replicas"])
        return f"replicas [{rows}]"
    return (f"queue {[r['waited_s'] for r in expected['queue']]} "
            f"queue_model_queue {[r['waited_s'] for r in expected['queue_model_queue']]}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Golden fixtures for the router's own /metrics figures (TM10b-1 G2).")
    ap.add_argument("--check", action="store_true",
                    help="compare the files on disk against a fresh generation, write nothing")
    args = ap.parse_args()

    if not CASES:
        sys.exit("router_view_fixtures: no cases to write")
    files = build_files()
    if len(files) != len(CASES):
        sys.exit(f"router_view_fixtures: {len(CASES)} cases produced {len(files)} files")
    for nn, slug, _note, _build, _capture in CASES:
        name = f"{nn}-{slug}"
        doc = json.loads(files[f"{name}.json"])
        print(f"{name}: {_summarize(doc['expected'])}")

    if args.check:
        bad = []
        for rel, text in files.items():
            path = OUT / rel
            try:
                got = path.read_text(encoding="utf-8")
            except OSError:
                bad.append((path, "missing"))
                continue
            if got != text:
                bad.append((path, "differs"))
        if OUT.is_dir():
            for path in sorted(OUT.iterdir()):
                if path.name not in files:
                    bad.append((path, "extra"))
        if bad:
            for path, why in bad:
                print(f"{why}: {path.relative_to(REPO_ROOT)}")
            return 1
        print(f"check ok: {len(files)} files match a fresh generation, nothing extra in the folder")
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        (OUT / rel).write_text(text, encoding="utf-8")
    print(f"wrote {len(files)} files into {OUT.relative_to(REPO_ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())