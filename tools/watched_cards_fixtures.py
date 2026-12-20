#!/usr/bin/env python3
"""Golden fixtures for the watched-cards union (lane E, TM10b-1).

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the basalt @ 0db0a4faa checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one.

Usage:
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/watched_cards_fixtures.py [--check]

The sampler watches every card the configured models name, in the configured order, first
sight of a card winning. Python builds that list at server start from the model SETTINGS
(`serve/server.py:514 @ basalt 0db0a4faa`: a plain model's engine cards are
`gpus_in_play(cfg, ...)`, "the cards /metrics reads"), not from the router books, because a
plain model's replica in this build is booked on its FIRST `--gpu` card alone, and at telemetry
start the books hold every model STAGED (the registration installs them at READY, after the
sampler has its list), so the books would give neither a placed model's every placement nor
`--gpu 1,0`'s card 0. The Rust port
(`flowtilla_server::startup::watched_cards`) runs against the server file; the router's
`views::watched_union` (the books' union over the registered models) runs against the router
file. Nothing here is Rust.

What runs (the REAL functions, imported from the reference tree, never copied):

  serve.engine.vision.gpus_in_play   basalt @ 0db0a4faa `serve/engine/vision.py` 800-805, on
                                     a one-key cfg `{"gpu": <the row's value or None>}`. Its
                                     `gpu_smi` reading is ALWAYS empty in this build: `gpu_smi`
                                     is set only by Python's placement/plan paths
                                     (`serve/server.py:181, 299 @ basalt 0db0a4faa`), which
                                     this build refuses, so the port reads the `--gpu` word
                                     alone (`gpu_text` 741-747, `gpu_list` 788-793).
  serve.router._watched_cards        basalt @ 0db0a4faa `serve/router.py` 119-129, on stub
                                     services: a plain service's is its `gpu_indices` or `[0]`
                                     (`getattr(svc, "gpu_indices", None) or [0]`, 122); a
                                     placed service's is every placement's cards, each sorted,
                                     card 0 where a placement's are unknown (127). A placement
                                     stub is read by the real `_placement_cards` (87-97): its
                                     `gpu_indices` as a set plus its `vision_gpu`.
  the union                          `list(dict.fromkeys(i for svc in services for i in
                                     _watched_cards(svc)))`, `serve/router.py:1382 @ basalt
                                     0db0a4faa`: first seen first, in the order seen, never
                                     sorted.

Two files are written, each `{"rows": [...]}`, with `json.dump`'s parameters
`indent=1, ensure_ascii=False` and NO key sorting, and a trailing newline:

  crates/flowtilla-server/tests/data/watched_cards_tm10b/goldens.json
      one row per models' `gpu` settings shape, in the settings level:
      {"name", "gpu" (the models' `gpu` settings, one entry per model in config order, null
      for a model that gives none), "union"}. Every stub service of a row is plain
      (`placements=None`, `gpu_indices=gpus_in_play({"gpu": <the entry or None>})`), the way
      `serve/server.py:514` sets them.

  crates/flowtilla-router/tests/data/watched_cards_tm10b/goldens.json
      one row per test `crates/flowtilla-router/tests/watched_cards_tm10b.rs` asserts, matched
      by name: {"name" (the test's name), "services" (the stub services the test's state
      stands for, each {"gpu_indices": [...] or null, "placements": [{"gpu_indices": [...] or
      null, "vision_gpu": int or null}] or null}), "union"}. The `gpu_indices_config_order`
      row is NOT here: a plain replica is one card in this build and the config-order case is
      covered at the settings level (the server file's rows).

The computed unions are checked against the table the goldens were taken from (the brief's
row table for the server file, the literals the router tests assert today for the router
file); a mismatch exits 1 without writing, so a moved reference is caught here, not in the
Rust runs.

Regenerate, never edit by hand:
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/watched_cards_fixtures.py

Check the files on disk against a fresh generation (exit 1 and name each differing file, and
each file a folder holds that generation would not write, by a path relative to the repo
root, otherwise): the same command with `--check`.
"""

import argparse
import json
import os
import sys
import types
from pathlib import Path

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/watched_cards_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the basalt @ 0db0a4faa checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/watched_cards_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
if not ROOT.is_dir():
    sys.exit(f"{REFERENCE}={ROOT} is not a directory: it must name the Python reference tree")
sys.path.insert(0, str(ROOT))

from serve.engine.vision import gpus_in_play  # noqa: E402
from serve.router import _watched_cards  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_OUT = REPO_ROOT / "crates/flowtilla-server/tests/data/watched_cards_tm10b"
ROUTER_OUT = REPO_ROOT / "crates/flowtilla-router/tests/data/watched_cards_tm10b"

# Files that live in a goldens folder and are not the generator's to write: the router
# folder keeps its plants script beside the goldens. `--check` does not call them unexpected.
KNOWN = {ROUTER_OUT / "plants.sh"}

# The server rows: (name, the models' `gpu` settings in config order, the union the table
# owes). A settings entry is the `--gpu` word's text or None for a model that gives none.
SERVER_CASES = [
    ("gpu-list-two-cards", ["1,0"], [1, 0]),
    ("gpu-list-three-cards", ["2,0,1"], [2, 0, 1]),
    ("gpu-list-sorted", ["0,1"], [0, 1]),
    ("gpu-single-card", ["1"], [1]),
    ("gpu-unset", [None], [0]),
    ("gpu-all", ["all"], [0]),
    ("two-models-first-seen", ["1", "0,1"], [1, 0]),
    ("three-models-union", ["1,0", "2", "0"], [1, 0, 2]),
    ("uuid-item-dropped", ["GPU-abc,1"], [1]),
    ("spaces-trimmed", [" 1 , 0 "], [1, 0]),
]

# The router rows: (the test's name, the services the test's state stands for, the union the
# test asserts today). A service is ("gpu_indices" or None, placements or None); a placement
# is ("gpu_indices" or None, "vision_gpu" or None).
ROUTER_CASES = [
    (
        "one_model_on_card_1_of_2",
        [([1], None)],
        [1],
    ),
    (
        "overlapping_models_first_seen",
        [([1], None), ([0, 1], None)],
        [1, 0],
    ),
    (
        "placement_without_cards",
        [([1], [(None, None)])],
        [0],
    ),
    (
        "placements_sorted_each",
        [([2], [([2, 1], None), ([0], None)])],
        [1, 2, 0],
    ),
    (
        "pool_replicas_1_then_0",
        [([1], None), ([0], None)],
        [1, 0],
    ),
    (
        "cardless_replica_position",
        [([1], None), (None, None), ([2], None)],
        [1, 0, 2],
    ),
    (
        "placement_with_vision_card",
        [([1], [([1], 3)])],
        [1, 3],
    ),
    (
        "the_public_setup_watches_one_model_on_card_1_of_2",
        [([1], None)],
        [1],
    ),
    (
        "the_public_setup_watches_overlapping_models_first_seen",
        [([1], None), ([0], [([0, 1], None)])],
        [1, 0],
    ),
]


def union_of(services):
    """`serve/router.py:1382 @ basalt 0db0a4faa`: the `dict.fromkeys` union of every engine's
    `_watched_cards`, first seen first."""
    return list(dict.fromkeys(i for svc in services for i in _watched_cards(svc)))


def plain(gpu_indices):
    """One plain service stub: `placements=None`, `gpu_indices` as the config gives it."""
    return types.SimpleNamespace(placements=None, gpu_indices=gpu_indices)


def placed(gpu_indices, placements):
    """One placed service stub: its placements as written, `gpu_indices` beside them."""
    return types.SimpleNamespace(
        gpu_indices=gpu_indices,
        placements=[types.SimpleNamespace(gpu_indices=gpu_indices_, vision_gpu=vision) for gpu_indices_, vision in placements],
    )


def service_doc(gpu_indices, placements):
    """The JSON shape of one service stub."""
    return {
        "gpu_indices": gpu_indices,
        "placements": None
        if placements is None
        else [{"gpu_indices": g, "vision_gpu": v} for g, v in placements],
    }


def build_server():
    """The server goldens document: one row per settings shape, the union off the real
    `gpus_in_play` over plain stub services."""
    rows = []
    for name, settings, want in SERVER_CASES:
        services = [plain(gpus_in_play({"gpu": given})) for given in settings]
        union = union_of(services)
        if union != want:
            raise SystemExit(f"{name}: the reference answers {union}, the table owes {want}")
        rows.append({"name": name, "gpu": settings, "union": union})
    return {"rows": rows}


def build_router():
    """The router goldens document: one row per test the router tests assert, the union off
    the real `_watched_cards` over the stub services the test's state stands for."""
    rows = []
    for name, services, want in ROUTER_CASES:
        stubs = [plain(gpu) if placements is None else placed(gpu, placements) for gpu, placements in services]
        union = union_of(stubs)
        if union != want:
            raise SystemExit(f"{name}: the reference answers {union}, the test owes {want}")
        rows.append({"name": name, "services": [service_doc(*s) for s in services], "union": union})
    return {"rows": rows}


def render(obj) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False) + "\n"


def summarize_server(doc):
    parts = []
    for row in doc["rows"]:
        given = ", ".join("unset" if g is None else f'"{g}"' for g in row["gpu"])
        parts.append(f"{given} -> {row['union']}")
    return "; ".join(parts)


def summarize_router(doc):
    return "; ".join(f"{row['name']} -> {row['union']}" for row in doc["rows"])


def main() -> int:
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    ap = argparse.ArgumentParser(description="Golden fixtures for the watched-cards union (TM10b-1).")
    ap.add_argument("--check", action="store_true",
                    help="compare the files on disk against a fresh generation, write nothing")
    args = ap.parse_args()

    files = {
        SERVER_OUT / "goldens.json": render(build_server()),
        ROUTER_OUT / "goldens.json": render(build_router()),
    }
    for path, text in files.items():
        doc = json.loads(text)
        which = "server" if path.parent.parent.parent.name == "flowtilla-server" else "router"
        line = summarize_server(doc) if which == "server" else summarize_router(doc)
        print(f"{path.relative_to(REPO_ROOT)}: {len(doc['rows'])} rows; {line}")

    if args.check:
        bad = []
        for path, text in files.items():
            try:
                got = path.read_text(encoding="utf-8")
            except OSError:
                got = None
            if got != text:
                bad.append((path, "differs"))
            folder = path.parent
            if folder.is_dir():
                for extra in sorted(folder.iterdir()):
                    if extra not in files and extra not in KNOWN:
                        bad.append((extra, "unexpected"))
        if bad:
            for path, why in bad:
                print(f"{why}: {path.relative_to(REPO_ROOT)}")
            return 1
        print(f"check ok: {len(files)} files match a fresh generation, nothing extra in the folders")
        return 0

    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(f"wrote {len(files)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
