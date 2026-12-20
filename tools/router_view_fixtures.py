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
     "models": [{"name": <str>, "gpu": <int>, "pool": null | [<str>, ...],
                 "status": <dict>, "slot_stats": <dict>, "tok_s": <float>,
                 "loading": null | "weights" | "wake", "load_status": <dict>}],
     "queue": [{"model": <str>, "at": <float>, "holds": <bool>}],
     "swap": null | {"svc": <str>, "from": <str|null>, "phase": <str>, "since": <float>,
                     "failed": <bool>}}

Every name a `pool` lists (the lead first, then its replicas in pool order) is one of `models`,
so the replica gpu indices are readable in order from the pool list; a model outside any pool
carries `"pool": null`. `swap.svc` names the model being loaded, `swap.from` the one it replaces
(`null` for a load beside). `queue` is the router's waiting queue in order, `at` the turn's
`Turn.at` (basalt @ 0db0a4faa `serve/router.py` 255-262).

A model may carry its own live figures - `"status"`, `"slot_stats"`, `"tok_s"`, `"loading"`,
`"load_status"` - over the corpus base, so a pool member stands at its own figures (case 09); a
model without them stands at the base every other case uses. `"loading"` is `null` (not loading)
or a `load_kind` word, `"weights"` or `"wake"`; a `"weights"` load also carries `"load_status"`,
the engine's `{"percent", "gib"}`. A loading member's `load` is then the REAL
`Service.load_progress` (basalt @ 0db0a4faa serve/service.py 444-448) bound onto its stub. A case
may carry a `"note"` inside its `input`, for a note the neutral input itself has to carry.

A neutral `swap` carries `"failed": true|false`: Python's swap dict has no such field and
swap_status never reads it (basalt @ 0db0a4faa `serve/router.py` 784-790: the phase is never
rewritten on failure, and `serve/router.py` 1561-1588 clears `self.swap` in the same cv section
after `_swap` returns), so the expected value is the plain half's; the marker exists only so the
Rust test builds `SwapPhase::Failing`. A case whose swap is null stays null.

`elapsed_s` and `waited_s` are `round(now - since, 1)` and `round(now - t.at, 1)` on doubles: at
this magnitude (NOW near 1.7e9) the subtraction carries an ulp of about 2.4e-7, so the Rust side
must compute `now - since` / `now - at` in f64 from the same doubles to match.

`expected` is the captured output of the real functions, recorded exactly as produced:

    swap cases    {"swap": <Router.swap_status()>}          the dict or null
    queue rows    {"queue": ..., "queue_model_queue": ...}  metrics(svc)["live"]["queue"]
    pool          {"replicas": ..., "live": ...}            metrics(lead)["replicas"] and the
                                                            merged lead block (805-809)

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
  serve.service.Service.load_progress
                                    basalt @ 0db0a4faa `serve/service.py` 444-448, bound onto each
                                    loading pool member's stub with `types.MethodType` - a member
                                    whose neutral `"loading"` is `"weights"` or `"wake"`: `None`
                                    when not loading, else `{"kind": load_kind}` plus the engine's
                                    `load_status` for `"weights"`. `"weights"` | `"wake"` are the
                                    `load_kind` words the Rust `LoadKind::as_str` answers.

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
from serve.service import Service  # noqa: E402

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
    """One service input of lane D's corpus: the shared base retargeted to this model and card,
    with the case's own live figures over the base where the neutral input carries them."""
    s = copy.deepcopy(template)
    s["model"] = model["name"]
    s["gpu_index"] = model["gpu"]
    for key in ("status", "slot_stats", "tok_s", "loading"):
        if key in model:
            s[key] = model[key]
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


def _bind_load_progress(case, router, services):
    """For each pool member the neutral input marks loading, bind the REAL
    `Service.load_progress` (basalt @ 0db0a4faa `serve/service.py` 444-448) onto its stub and set
    exactly the attributes that function reads: `loading = True`, `load_kind` = the word, and the
    engine's `load_status` - the input's `{percent, gib}` for a `"weights"` load, `{}` for a wake
    (448 spreads it only when `load_kind == "weights"`). A member the input leaves unloading keeps
    lane D's stub, whose `load_progress` answers the base's null. `load_progress` reads nothing
    else, so nothing else is set."""
    by_name = {s.model: s for s in services}
    for group in router.pools.values():
        for stub in group:
            by_name[stub.model] = stub
    for m in case["models"]:
        kind = m.get("loading")
        if kind is None:
            continue
        stub = by_name[m["name"]]
        stub.loading = True
        stub.load_kind = kind
        stub.engine.load_status = m.get("load_status", {})
        stub.load_progress = types.MethodType(Service.load_progress, stub)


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
    _bind_load_progress(case, router, services)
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
    """`metrics(lead)["replicas"]` in full, and the merged lead block the same call builds:
    one row per pool member in `self.pools[svc]` order (router.py 796-802), then `live` updated
    with the best member's block, `queued` summed and `tok_s` summed over the rates (805-809)."""
    m = _metrics(case, "model-a")
    return {"replicas": m["replicas"],
            "live": {"state": m["live"]["state"], "queued": m["live"]["queued"], "tok_s": m["live"]["tok_s"]}}


# ------------------------------------------------------------------------------------------------ the cases

def _model(name, gpu, pool=None, **live):
    m = {"name": name, "gpu": gpu, "pool": pool}
    m.update(live)
    return m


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
            "swap": {"svc": "model-b", "from": "model-a", "phase": "unloading", "since": NOW - 4.5,
                     "failed": False}}


def case_03():
    """A load beside: nothing to end, so `from` is null and the phase starts at "loading"
    (router.py 1552, `"unloading" if olds else "loading"`)."""
    return {"now": NOW, "models": [_model("model-a", 0), _model("model-b", 1)], "queue": [],
            "swap": {"svc": "model-b", "from": None, "phase": "loading", "since": NOW - 2.0,
                     "failed": False}}


def case_04():
    """A load that failed while unloading: Python's swap dict has no such field and `swap_status`
    never reads it (router.py 784-790: the phase is never rewritten on failure, router.py
    1561-1588 clears `self.swap` in the same cv section after `_swap` returns), so the swap keeps
    the half it was in - the expected value is the plain half's and the `"failed": true` marker
    exists only so the Rust test builds `SwapPhase::Failing`."""
    return {"now": NOW, "models": [_model("model-a", 0), _model("model-b", 1)], "queue": [],
            "swap": {"svc": "model-b", "from": "model-a", "phase": "unloading", "since": NOW - 7.0,
                     "failed": True}}


def case_05():
    """The same for a load that failed after the olds were out: Python's swap dict has
    no such field and `swap_status` never reads it (router.py 1662-1665 set the phase,
    1561-1588 cleared `self.swap` after `_swap` returned), so the phase stands at "loading" -
    the expected value is the plain half's and the `"failed": true` marker exists only so the
    Rust test builds `SwapPhase::Failing`."""
    return {"now": NOW, "models": [_model("model-a", 0), _model("model-b", 1)], "queue": [],
            "swap": {"svc": "model-b", "from": "model-a", "phase": "loading", "since": NOW - 1.5,
                     "failed": True}}


def case_06():
    """`elapsed_s` on a binary tie: 12.25 is exact, and `round(12.25, 1)` is banker's - 12.2.
    Recorded as Python gives it, whichever way that falls (router.py 789)."""
    return {"now": NOW, "models": [_model("model-a", 0), _model("model-b", 1)], "queue": [],
            "swap": {"svc": "model-b", "from": "model-a", "phase": "loading", "since": NOW - 12.25,
                     "failed": False}}


def case_07():
    """`elapsed_s` on a fractional second: this and case 06's tie both round DOWN (12.2, 3.3),
    but for different reasons. 12.25 is an exact binary tie and `round(12.25, 1)` is half-even,
    -> 12.2; 3.35 is not exact in binary and the reason is magnitude: NOW - 3.35 near 1.7e9 has
    an ulp of about 2.4e-7, so `now - since` is 3.34999990..., which rounds down. Recorded as
    Python gives it (router.py 789)."""
    return {"now": NOW, "models": [_model("model-a", 0), _model("model-b", 1)], "queue": [],
            "swap": {"svc": "model-b", "from": "model-a", "phase": "loading", "since": NOW - 3.35,
                     "failed": False}}


def case_08():
    """The waiting rows: turns for this model and another, holding and not, `at` a fractional
    offset each (router.py 812-813). 0.25 is an exact binary tie and `round(0.25, 1)` is
    half-even, -> 0.2; 0.15 and 0.05 are not ties at that magnitude - NOW - 0.15 near 1.7e9 has
    an ulp of about 2.4e-7, so `now - t.at` lands off the tie and 0.15 rounds up to 0.2 only
    because of the same representation error. `queue` is the console's read (every held turn),
    `queue_model_queue` the scrape's (this model's turns only)."""
    return {"now": NOW, "models": [_model("model-a", 0), _model("model-b", 1)],
            "queue": [{"model": "model-a", "at": NOW - 0.25, "holds": True},
                      {"model": "model-b", "at": NOW - 0.15, "holds": True},
                      {"model": "model-a", "at": NOW - 0.05, "holds": False},
                      {"model": "model-b", "at": NOW - 1.35, "holds": True},
                      {"model": "model-a", "at": NOW - 2.5, "holds": True}],
            "swap": None}


def case_09():
    """A three-member pool on cards 2, 0 and 1 in that order, each member at its own live figure:
    `replicas` is one row per member in `self.pools[svc]` order, each carrying its own `gpu_index`
    and the member's own `state`, `queued`, `tok_s` and `load` (router.py 796-802, the member's
    `live` block, basalt @ 0db0a4faa `serve/service.py` 1225-1231): the lead generates with a
    tok_s, rep-1 loads `"weights"` and rep-2 is a waking member `"wake"`, so the rows differ by
    their state and not by their card alone. A member's `load` is the REAL `Service.load_progress`
    (basalt @ 0db0a4faa `serve/service.py` 444-448) bound onto its stub: `"weights"` | `"wake"`
    are both Python's `load_kind` words and the Rust `LoadKind::as_str` words; a `"weights"` load
    carries the engine's `percent`/`gib` from the input's `load_status`, a `"wake"` carries no
    figures. The merged lead block the same call builds (router.py 805-809) takes the best
    member's state, the summed queued and the summed tok_s. The router view (Rust
    `Views::Telemetry`) carries the order, gpu, generation and load kind; the per-member live
    fields come from each replica's service and are compared by TM10b-2's live-input test against
    this golden."""
    return {"now": NOW,
            "models": [_model("model-a", 2, ["model-a", "rep-1", "rep-2"],
                              status={"busy": True, "queued": 0, "first_token": 128,
                                      "started": NOW - 9.0},
                              tok_s=18.5),
                       _model("rep-1", 0, loading="weights",
                              load_status={"percent": 42.0, "gib": 14.5}),
                       _model("rep-2", 1, loading="wake",
                              slot_stats={"total": 2, "active": 0, "queue_depth": 3})],
            "queue": [], "swap": None,
            "note": "the router view (Rust `Views::Telemetry`) carries the order, gpu, generation "
                    "and load kind; each member's `load` is the real Service.load_progress "
                    "(basalt @ 0db0a4faa serve/service.py 444-448), where \"weights\" | \"wake\" "
                    "are Python's `load_kind` words and the Rust `LoadKind::as_str` words; the "
                    "per-member live fields come from each replica's service and are compared by "
                    "TM10b-2's live-input test against this golden"}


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
    def qrows(rs):
        return [f"{r['model']}={r['waited_s']}" for r in rs]
    return (f"queue {qrows(expected['queue'])} "
            f"queue_model_queue {qrows(expected['queue_model_queue'])}")


def main() -> int:
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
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