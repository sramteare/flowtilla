#!/usr/bin/env python3
"""Golden fixtures for the "combined" console metrics of basalt v0.10.0.

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the basalt v0.10.0 checkout (the one with `.venv/bin/python`). There is no default path -
the tool refuses to guess one.

Usage:
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/metrics_combined_fixtures.py [--check]

The tool writes 13 case files into `crates/flowtilla-server/tests/data/metrics_combined/`:

    <NN>-<name>.json   {"name", "input", "expected"}   (that key order)

Every case file is written with `json.dump`'s parameters `indent=1, ensure_ascii=False,
allow_nan=False` and NO key sorting: the key order of every mapping in `input` and `expected`
is part of the contract.

What runs (the REAL functions, imported from the reference tree, never copied):

  serve.router_status.RouterStatus.metrics   called UNBOUND on a stub router with
      include_slots=True, combined=True: the `combined and self.max_loaded > 1` branch
      (rate summed from the other active models' `telemetry_extra()["tok_s"]`, the
      idle/asleep/unloaded -> generating promotion, `live.models` from `_run_state` and
      `loaded_requests` from `_requests_of` sorted newest first and cut to REQUESTS_SHOWN),
      over the router-queue waiting tail (empty queue in every case).
  serve.router_status.RouterStatus._requests_of / ._run_state / ._slot_offsets /
      ._pool_slots   bound onto the stub router with `types.MethodType`.
  serve.service_status.ServiceStatus.run_state   bound onto each stub service with
      `types.MethodType`: the state chain (loading / reading / generating / unloaded /
      asleep / idle), the newest live request's fields, `elapsed_s` and the generating
      `tok_s` from `_tok_s()`.

`time.time` is patched (unittest.mock.patch on `serve.router_status.time.time` and
`serve.service_status.time.time`) to return the case's `now` for the whole recording, so
`elapsed_s` is pinned.

The stubs (plain objects, never subclasses):

  Service stub: `model`, `status_lock` (a fresh `threading.Lock`), `history`, `status`,
      `live_reqs` as `{i: (dict, None)}` in the input's insertion order, `loading`, `engine`
      a `types.SimpleNamespace(asleep=..., prefill_tok_s_mean=...)` with
      `prefill_tok_s_mean` present only when the service input carries it,
      `loaded()` answering the input's `loaded`,
      `metrics(include_slots=True)` answering the canned base frame
      `{"live": base_live, "requests": base_requests, "slots": []}`, `telemetry_extra()`
      answering `{"tok_s": rate}`, `_tok_s()` answering `rate`, and `run_state` bound.
  Router stub: `pools = {}`, `max_loaded`, `active` (the stubs named by the input's
      `active`, in order), `cv` a fresh `threading.Condition`, `queue = []`,
      `registry = None`, `replicas_for(s) -> [s]`, `models() -> []`,
      `swap_status() -> None`, `extra_fields() -> {}`, and `_requests_of` / `_run_state` /
      `_slot_offsets` / `_pool_slots` bound with `types.MethodType`.

The case file's `input`:

  now                 float; the patched `time.time`.
  max_loaded          the router stub's `max_loaded` (the combined gate is `> 1`).
  shown               the model `RouterStatus.metrics` is called for.
  services            list of service inputs, in order. A service input:
                        model, loaded, loading, asleep, status (dict), live_reqs (list of
                        status dicts, insertion order), history (list of request-record
                        dicts, each with `time`), rate (what `telemetry_extra()` and
                        `_tok_s()` answer), base_live (the canned `live` frame:
                        `state`, `tok_s`, `queued`, `queue`), base_requests (the canned
                        `requests` frame; `[]` in every case - `loaded_requests` comes
                        from `history` through the real `_requests_of`, not from here),
                        and optionally `prefill_tok_s_mean`, which sets the stub
                        engine's attribute of that name (absent in cases 01-12).
  active              the loaded models, in order: the router stub's `active`.

The case file's `expected` is the WHOLE dict `RouterStatus.metrics` returned, minus the keys
`models` / `swap` / `startup` that the stubs fill trivially (`[]`, `None`, absent).

The 13 cases (each changes only what it is about):

  01 max-loaded-1                max_loaded 1 with the other model generating: combined
                                 does nothing at all.
  02 only-shown-loaded           max_loaded 2, only the shown model in `active` and idle:
                                 rate 0 and one loaded, so nothing changes.
  03 other-generating-idle-shown shown idle, the other generating at 12.5 tok/s: state
                                 becomes generating, tok_s 12.5, `live.models` with both
                                 run states, `loaded_requests`.
  04 asleep-other-generating     shown asleep, other generating: generating.
  05 both-generating             shown generating at 20.0 with a live request, other at
                                 12.5: tok_s 32.5, state stays generating.
  06 reading-other-generating    shown reading (busy, no first token), other generating:
                                 state stays reading, tok_s summed.
  07 loaded-requests-interleaved both idle, 9 history records on each model with
                                 interleaved times: the 12 newest overall, newest first,
                                 each tagged with its model.
  08 unloaded-shown-other-generating  the shown model not loaded (unloaded) and one other
                                 loaded generating: tok_s added, state generating
                                 (unloaded -> generating), and NO `live.models` /
                                 `loaded_requests` (only one loaded).
  09 other-idle-two-loaded       other loaded but idle (rate 0) with two loaded: state and
                                 tok_s unchanged, but `live.models` and `loaded_requests`
                                 present.
  10 generating-base-tok-s-none  shown generating with tok_s None in its base live (the
                                 branch's `live["tok_s"] or 0.0`), other at 3.0: tok_s 3.0.
                                 The shown model's `rate` is still 20.0, so its
                                 `live.models` entry says 20.0 while `live.tok_s` is 3.0:
                                 the sum uses the base live frame, not the run states.
  11 equal-time-ties             two loaded models, history records with the same `time`
                                 on both models (two ties, plus unique times): the stable
                                 sort keeps the active order (model-a before model-b) on
                                 equal times, newest first overall.
  12 shown-not-first-in-active   active = [model-b, model-a], shown = model-a, model-b
                                 generating at 7.5: `live.tok_s` 7.5 and `live.models`
                                 in active order (model-b first).
  13 reading-prefill-tok-s-mean  shown busy reading (no first token) with
                                 `prefill_tok_s_mean` 812.5 on its engine: its
                                 `live.models` entry carries 812.5, the idle other's
                                 entry carries null.

Regenerate, never edit by hand:
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/metrics_combined_fixtures.py

Check the files on disk against a fresh generation (exit 1 and name each differing file, and
each file the folder holds that generation would not write, by a path relative to the repo
root, otherwise): the same command with `--check`.
"""

import argparse
import copy
import json
import os
import sys
import threading
import types
from pathlib import Path
from unittest import mock
import importlib.util as _pin_importlib
sys.dont_write_bytecode = True
_pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
_pin_mod = _pin_importlib.module_from_spec(_pin_spec)
_pin_spec.loader.exec_module(_pin_mod)
_pin_mod.require_pin(__file__)

REFERENCE = "BASALT_REF"
if REFERENCE not in os.environ:
    sys.exit(f"{REFERENCE} must be set: it must name the Python reference tree")
ROOT = Path(os.environ[REFERENCE])
if not ROOT.is_dir():
    sys.exit(f"{REFERENCE}={ROOT} is not a directory: it must name the Python reference tree")
sys.path.insert(0, str(ROOT))

from serve.router_status import RouterStatus  # noqa: E402
from serve.service_status import ServiceStatus  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "crates/flowtilla-server/tests/data/metrics_combined"

NOW = 1765411200.0  # the patched time.time every case pins


# ------------------------------------------------------------------------------------------------ the stubs

class _ServiceStub:
    """A plain object with the attributes and methods RouterStatus.metrics and the real
    ServiceStatus.run_state touch; never a Service subclass."""

    def __init__(self, inp):
        inp = copy.deepcopy(inp)
        self.model = inp["model"]
        self.status_lock = threading.Lock()
        self.history = inp["history"]
        self.status = inp["status"]
        self.live_reqs = {i: (dict(st), None) for i, st in enumerate(inp["live_reqs"])}
        self.loading = inp["loading"]
        engine_kwargs = {"asleep": inp["asleep"]}
        if "prefill_tok_s_mean" in inp:
            engine_kwargs["prefill_tok_s_mean"] = inp["prefill_tok_s_mean"]
        self.engine = types.SimpleNamespace(**engine_kwargs)
        self._loaded = inp["loaded"]
        self._rate = inp["rate"]
        self._base_live = inp["base_live"]
        self._base_requests = inp["base_requests"]
        # the real function, bound onto the stub (imported, never copied)
        self.run_state = types.MethodType(ServiceStatus.run_state, self)

    def loaded(self):
        return self._loaded

    def metrics(self, include_slots=True):
        return {"live": copy.deepcopy(self._base_live),
                "requests": copy.deepcopy(self._base_requests),
                "slots": []}

    def telemetry_extra(self):
        return {"tok_s": self._rate}

    def _tok_s(self):
        return self._rate


class _RouterStub:
    """A plain object with what RouterStatus.metrics touches: pools (none), max_loaded,
    active, cv, queue, registry, replicas_for, models, swap_status, extra_fields, and the
    real _requests_of / _run_state / _slot_offsets / _pool_slots bound onto it."""

    def __init__(self, max_loaded, active):
        self.pools = {}
        self.max_loaded = max_loaded
        self.active = list(active)
        self.cv = threading.Condition()
        self.queue = []
        self.registry = None
        # the real functions, bound onto the stub (imported, never copied)
        self._requests_of = types.MethodType(RouterStatus._requests_of, self)
        self._run_state = types.MethodType(RouterStatus._run_state, self)
        self._slot_offsets = types.MethodType(RouterStatus._slot_offsets, self)
        self._pool_slots = types.MethodType(RouterStatus._pool_slots, self)

    def replicas_for(self, svc):
        return [svc]

    def models(self):
        return []

    def swap_status(self):
        return None

    def extra_fields(self):
        return {}


def build_router(inp, services):
    """A stub router for the whole case input plus the built stubs of the `services` entries."""
    by_model = {s.model: s for s in services}
    return _RouterStub(inp["max_loaded"], [by_model[m] for m in inp["active"]])


def run_case(inp):
    """The expected dict for one case input: RouterStatus.metrics on the shown model.

    Pure: the input is never mutated (the stubs copy what they take) and time.time is
    patched inside to the case's `now`. The `models` / `swap` / `startup` keys the stubs
    fill trivially are stripped.
    """
    with mock.patch("serve.router_status.time.time", return_value=inp["now"]), \
            mock.patch("serve.service_status.time.time", return_value=inp["now"]):
        services = [_ServiceStub(s) for s in inp["services"]]
        router = build_router(inp, services)
        by_model = {s.model: s for s in services}
        result = RouterStatus.metrics(router, by_model[inp["shown"]],
                                      include_slots=True, combined=True)
    return {k: v for k, v in result.items() if k not in ("models", "swap", "startup")}


# ------------------------------------------------------------------------------------------------ the inputs

def _rec(time, prompt_tokens, output_tokens):
    """One finished-request record: `time` (what the combined sort reads) plus counts."""
    return {"time": time, "prompt_tokens": prompt_tokens, "output_tokens": output_tokens}


def _live(state, tok_s=None):
    """A canned base `live` frame."""
    return {"state": state, "tok_s": tok_s, "queued": 0, "queue": []}


def _svc(model, loaded=True, loading=False, asleep=False, status=None, live_reqs=None,
         history=None, rate=0.0, base_live=None, base_requests=None,
         prefill_tok_s_mean=None):
    svc = {
        "model": model,
        "loaded": loaded,
        "loading": loading,
        "asleep": asleep,
        "status": status if status is not None else {},
        "live_reqs": live_reqs if live_reqs is not None else [],
        "history": history if history is not None else [],
        "rate": rate,
        "base_live": base_live if base_live is not None else _live("idle"),
        "base_requests": base_requests if base_requests is not None else [],
    }
    if prefill_tok_s_mean is not None:
        svc["prefill_tok_s_mean"] = prefill_tok_s_mean
    return svc


def _generating(elapsed, prompt_tokens=512, generated=128, phase="answering"):
    """A busy status with a first token: run_state reads it as generating."""
    return {"busy": True, "started": NOW - elapsed, "prompt_tokens": prompt_tokens,
            "generated": generated, "first_token": NOW - elapsed + 1.0, "phase": phase}


def _reading(elapsed, prompt_tokens=1024):
    """A busy status with no first token: run_state reads it as reading."""
    return {"busy": True, "started": NOW - elapsed, "prompt_tokens": prompt_tokens,
            "generated": 0, "first_token": None, "phase": "reading the prompt"}


def _case(max_loaded, shown, services, active):
    return {"now": NOW, "max_loaded": max_loaded, "shown": shown,
            "services": services, "active": active}


# ------------------------------------------------------------------------------------------------ the cases

def case_01():
    shown = _svc("model-a", history=[_rec(NOW - 40.0, 512, 64)], base_live=_live("idle"))
    other = _svc("model-b", status=_generating(10.0), live_reqs=[_generating(10.0)],
                 history=[_rec(NOW - 20.0, 512, 128)], rate=12.5, base_live=_live("generating", 12.5))
    return _case(1, "model-a", [shown, other], ["model-a", "model-b"])


def case_02():
    shown = _svc("model-a", history=[_rec(NOW - 40.0, 512, 64)], base_live=_live("idle"))
    other = _svc("model-b", loaded=False, base_live=_live("unloaded"))
    return _case(2, "model-a", [shown, other], ["model-a"])


def case_03():
    shown = _svc("model-a", history=[_rec(NOW - 90.0, 512, 64), _rec(NOW - 30.0, 512, 128)],
                 base_live=_live("idle"))
    other = _svc("model-b", status=_generating(10.0, generated=256), live_reqs=[_generating(10.0, generated=256)],
                 history=[_rec(NOW - 60.0, 512, 96), _rec(NOW - 10.0, 512, 160)],
                 rate=12.5, base_live=_live("generating", 12.5))
    return _case(2, "model-a", [shown, other], ["model-a", "model-b"])


def case_04():
    shown = _svc("model-a", asleep=True, history=[_rec(NOW - 20.0, 512, 64)],
                 base_live=_live("asleep"))
    other = _svc("model-b", status=_generating(5.0), live_reqs=[_generating(5.0)],
                 history=[_rec(NOW - 10.0, 512, 128)], rate=12.5,
                 base_live=_live("generating", 12.5))
    return _case(2, "model-a", [shown, other], ["model-a", "model-b"])


def case_05():
    shown = _svc("model-a", status=_generating(8.0, prompt_tokens=640, generated=192),
                 live_reqs=[_generating(8.0, prompt_tokens=640, generated=192)],
                 history=[_rec(NOW - 40.0, 512, 64)], rate=20.0,
                 base_live=_live("generating", 20.0))
    other = _svc("model-b", status=_generating(6.0, generated=128), live_reqs=[_generating(6.0, generated=128)],
                 history=[_rec(NOW - 20.0, 512, 96)], rate=12.5,
                 base_live=_live("generating", 12.5))
    return _case(2, "model-a", [shown, other], ["model-a", "model-b"])


def case_06():
    shown = _svc("model-a", status=_reading(4.0), live_reqs=[_reading(4.0)],
                 history=[_rec(NOW - 30.0, 512, 64)], base_live=_live("reading"))
    other = _svc("model-b", status=_generating(3.0), live_reqs=[_generating(3.0)],
                 history=[_rec(NOW - 15.0, 512, 96)], rate=12.5,
                 base_live=_live("generating", 12.5))
    return _case(2, "model-a", [shown, other], ["model-a", "model-b"])


def case_07():
    shown_history = [_rec(NOW - 170.0 + 20.0 * i, 512 + 64 * i, 256 + 16 * i) for i in range(9)]
    other_history = [_rec(NOW - 160.0 + 20.0 * i, 1024 + 32 * i, 128 + 8 * i) for i in range(9)]
    shown = _svc("model-a", history=shown_history, base_live=_live("idle"))
    other = _svc("model-b", history=other_history, base_live=_live("idle"))
    return _case(2, "model-a", [shown, other], ["model-a", "model-b"])


def case_08():
    shown = _svc("model-a", loaded=False, base_live=_live("unloaded"))
    other = _svc("model-b", status=_generating(7.0, prompt_tokens=384, generated=96),
                 live_reqs=[_generating(7.0, prompt_tokens=384, generated=96)],
                 history=[_rec(NOW - 25.0, 512, 96)], rate=9.5,
                 base_live=_live("generating", 9.5))
    return _case(2, "model-a", [shown, other], ["model-b"])


def case_09():
    shown = _svc("model-a", history=[_rec(NOW - 50.0, 512, 64)], base_live=_live("idle"))
    other = _svc("model-b", history=[_rec(NOW - 25.0, 512, 96)], base_live=_live("idle"))
    return _case(2, "model-a", [shown, other], ["model-a", "model-b"])


def case_10():
    # The base live tok_s is None on purpose: the branch sums `live["tok_s"] or 0.0`.
    shown = _svc("model-a", status=_generating(9.0, generated=160),
                 live_reqs=[_generating(9.0, generated=160)],
                 history=[_rec(NOW - 35.0, 512, 64)], rate=20.0,
                 base_live=_live("generating", None))
    other = _svc("model-b", status=_generating(2.0, prompt_tokens=256, generated=32),
                 live_reqs=[_generating(2.0, prompt_tokens=256, generated=32)],
                 history=[_rec(NOW - 18.0, 512, 48)], rate=3.0,
                 base_live=_live("generating", 3.0))
    return _case(2, "model-a", [shown, other], ["model-a", "model-b"])


def case_11():
    # Two ties at NOW-60 and NOW-40, plus unique times on each side: on equal
    # `time` the stable sort must keep the active order (model-a, then model-b).
    shown = _svc("model-a", history=[
        _rec(NOW - 100.0, 512, 64), _rec(NOW - 60.0, 512, 96),
        _rec(NOW - 40.0, 512, 128), _rec(NOW - 20.0, 512, 160)],
        base_live=_live("idle"))
    other = _svc("model-b", history=[
        _rec(NOW - 90.0, 1024, 48), _rec(NOW - 60.0, 1024, 80),
        _rec(NOW - 40.0, 1024, 112), _rec(NOW - 30.0, 1024, 144)],
        base_live=_live("idle"))
    return _case(2, "model-a", [shown, other], ["model-a", "model-b"])


def case_12():
    shown = _svc("model-a", history=[_rec(NOW - 30.0, 512, 64), _rec(NOW - 10.0, 512, 128)],
                 base_live=_live("idle"))
    other = _svc("model-b", status=_generating(7.0, prompt_tokens=384, generated=96),
                 live_reqs=[_generating(7.0, prompt_tokens=384, generated=96)],
                 history=[_rec(NOW - 40.0, 512, 48), _rec(NOW - 20.0, 512, 96)],
                 rate=7.5, base_live=_live("generating", 7.5))
    # Active order is model-b first even though model-a is shown.
    return _case(2, "model-a", [shown, other], ["model-b", "model-a"])


def case_13():
    shown = _svc("model-a", status=_reading(4.0), live_reqs=[_reading(4.0)],
                 history=[_rec(NOW - 30.0, 512, 64)], base_live=_live("reading"),
                 prefill_tok_s_mean=812.5)
    other = _svc("model-b", history=[_rec(NOW - 15.0, 512, 96)], base_live=_live("idle"))
    return _case(2, "model-a", [shown, other], ["model-a", "model-b"])


CASES = [
    ("01", "max-loaded-1", case_01),
    ("02", "only-shown-loaded", case_02),
    ("03", "other-generating-idle-shown", case_03),
    ("04", "asleep-other-generating", case_04),
    ("05", "both-generating", case_05),
    ("06", "reading-other-generating", case_06),
    ("07", "loaded-requests-interleaved", case_07),
    ("08", "unloaded-shown-other-generating", case_08),
    ("09", "other-idle-two-loaded", case_09),
    ("10", "generating-base-tok-s-none", case_10),
    ("11", "equal-time-ties", case_11),
    ("12", "shown-not-first-in-active", case_12),
    ("13", "reading-prefill-tok-s-mean", case_13),
]


def _render(obj) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def build_files():
    """Every output file as text: the 13 case files, in order."""
    files = {}
    for nn, slug, build in CASES:
        name = f"{nn}-{slug}"
        inp = build()
        doc = {"name": name, "input": inp, "expected": run_case(inp)}
        files[f"{name}.json"] = _render(doc)
    return files


def main() -> int:
    ap = argparse.ArgumentParser(description="Golden fixtures for the \"combined\" console metrics (basalt v0.10.0).")
    ap.add_argument("--check", action="store_true",
                    help="compare the files on disk against a fresh generation, write nothing")
    args = ap.parse_args()

    files = build_files()
    for rel, text in files.items():
        case = json.loads(text)
        live = case["expected"]["live"]
        extra = []
        if "models" in live:
            extra.append("models")
        if "loaded_requests" in case["expected"]:
            extra.append("loaded_requests")
        print(f"{case['name']}: live.state={live['state']} live.tok_s={live['tok_s']} "
              f"{','.join(extra) if extra else 'no combined extras'}")

    if args.check:
        bad = []
        for rel, text in files.items():
            path = OUT / rel
            try:
                got = path.read_text(encoding="utf-8")
            except OSError:
                got = None
            if got != text:
                bad.append((path, "differs"))
        if OUT.is_dir():
            for path in sorted(OUT.iterdir()):
                if path.name not in files:
                    bad.append((path, "unexpected"))
        if bad:
            for path, why in bad:
                print(f"{why}: {path.relative_to(REPO_ROOT)}")
            return 1
        print(f"check ok: {len(files)} files match a fresh generation, nothing extra in the folder")
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        (OUT / rel).write_text(text, encoding="utf-8")
    print(f"wrote {len(files)} files into {OUT.name}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
