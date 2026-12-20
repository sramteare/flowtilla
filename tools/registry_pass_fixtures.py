#!/usr/bin/env python3
"""Golden fixtures for the start-up registration pass (lane E, prep 2).

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the basalt @ 0db0a4faa checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one.

Usage:
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/registry_pass_fixtures.py [--check]

The registration pass is what lets one bad model leave the others serving: Python builds the
slots from the model SETTINGS before it binds (`serve/server.py:681-684 @ basalt 0db0a4faa`),
`serve()` binds and listens first (`:688`), and `register()` runs in a thread
(`:729-819`): per model, a `ModelError` is one `refuse(i, why)` and the pass goes on, while
`give_up` ends the whole start. `Registry.fatal` is then read by the main loop
(`:873-875`), which is where the exit code 2 comes from.

What runs (the REAL `Registry`, imported from the reference tree, never copied):

  serve.startup.Registry               basalt @ 0db0a4faa `serve/startup.py` 51-118. Every
                                       frame of a run is taken after one step, through the
                                       real `status`, `placeholder`, `fatal` and `wait`.

The slot-entry formula is NOT importable - it stands inline in `serve()` at
`serve/server.py:681-684 @ basalt 0db0a4faa`, over the `(settings, _, file_engine,
cli_engine)` rows - so [`entry`] below carries it verbatim, with the reference's own line
numbers. The refuse and give_up lines (`:838-846`) are f-strings in the same function and
are carried as the templates they are, under [`texts`].

One file is written, `json.dump`'s parameters `indent=1, ensure_ascii=False` and NO key
sorting, and a trailing newline:

  crates/flowtilla-server/tests/data/registry_pass/goldens.json
      {"entries": [...], "runs": [...], "texts": {...}}

      entries   one row per slot-entry shape, in the order below: {"alias", "model",
                "max_context" (the `--max-context` word as the config gives it, null for a
                model that gives none), "entry" ([name, file, max_context] as the real
                formula answers)}. The four shapes are the ones the Rust port's
                `startup::slot_entries` test asserts: no alias with a context, an alias
                without one, no model at all, and a model path with a separator that only
                the last component names.
      runs      one record per registration pass: {"name", "steps" (the calls handed to the
                real Registry, in order), "frames"}. Each frame is {"after" (the label),
                "status" (`Registry.status`), "placeholders" (one `Registry.placeholder` per
                slot with no Service, at the fixed `CREATED` below), "fatal", "rc" (2 when
                `fatal` stands, else 0 - `serve/server.py:873-875`), "wait_a" and "wait_zz"
                (`Registry.wait` at timeout 0 for a registered name and for one no slot has).
      texts     the two stderr lines as templates, plus the words the pass gives up with.

Regenerate, never edit by hand:
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/registry_pass_fixtures.py

Check the file on disk against a fresh generation (exit 1 and name it, and name any file the
folder holds that generation would not write, by a path relative to the repo root,
otherwise): the same command with `--check`.
"""

import argparse
import json
import os
import sys
from pathlib import Path

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/registry_pass_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the basalt @ 0db0a4faa checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/registry_pass_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
if not ROOT.is_dir():
    sys.exit(f"{REFERENCE}={ROOT} is not a directory: it must name the Python reference tree")
sys.path.insert(0, str(ROOT))

from serve.startup import Registry  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "crates/flowtilla-server/tests/data/registry_pass"
GOLDENS = OUT_DIR / "goldens.json"

# Files that live in a goldens folder and are not the generator's to write: the folder keeps
# its plants script beside the goldens. `--check` does not call it unexpected.
KNOWN = {OUT_DIR / "plants.sh"}

# The `now` every placeholder's `created` is cut from: fixed, so the goldens never move with
# the clock (`Registry.placeholder` takes it and answers `int(created)`).
CREATED = 1700000000.5

# The slot-entry shapes: (alias, model, the `--max-context` word or None). The order is the
# reference's own, and the four shapes are the four branches of the formula.
ENTRY_CASES = [
    (None, "/m/Qwen-8B.gguf", "8192"),
    ("qwen", "/m/Qwen-8B.gguf", None),
    (None, None, None),
    ("ds", "C:/m/DeepSeek.gguf", "262144"),
]

# The two slots every run registers, the reference's own pair: `a` with a context, `b`
# without one, so a placeholder's `meta.n_ctx` tells the two apart.
RUN_SLOTS = [("a", "/m/A.gguf", "4096"), ("b", "/m/B.gguf", None)]


def entry(alias, model, max_ctx):
    """`serve/server.py:681-684 @ basalt 0db0a4faa`, verbatim: the alias, else the model
    file's name, else "basalt"; the file's name; and `--max-context` or 0."""
    return (
        alias or (Path(model).name if model else "basalt"),
        Path(model).name if model else "basalt",
        int(max_ctx or 0),
    )


class Svc:
    """What `Registry.ready` wants off a Service: the model's name and the names it answers
    to. `serve/startup.py:73 @ basalt 0db0a4faa` reads `svc.served_names()` and `svc.model`."""

    def __init__(self, model, names):
        self.model = model
        self._names = names

    def served_names(self):
        return self._names


def build_entries():
    """The `entries` document: one row per shape, the real formula's answer beside it."""
    rows = []
    for alias, model, max_ctx in ENTRY_CASES:
        rows.append(
            {
                "alias": alias,
                "model": model,
                "max_context": max_ctx,
                "entry": list(entry(alias, model, max_ctx)),
            }
        )
    return {"entries": rows}


def run(name, steps):
    """One registration pass over the real `Registry`, one frame after every step."""
    registry = Registry([entry(alias, model, max_ctx) for alias, model, max_ctx in RUN_SLOTS])
    record = {"name": name, "steps": steps, "frames": []}

    def frame(label):
        record["frames"].append(
            {
                "after": label,
                "status": registry.status(),
                "placeholders": [
                    registry.placeholder(slot, CREATED) for slot in registry.slots if slot.svc is None
                ],
                "fatal": registry.fatal,
                "rc": 2 if registry.fatal is not None else 0,
                "wait_a": registry.wait("a", timeout=0)[0],
                "wait_zz": registry.wait("zz", timeout=0)[0],
            }
        )

    frame("start")
    for step in steps:
        if step[0] == "ready":
            registry.ready(step[1], Svc(step[2], [step[2], step[3]]))
        elif step[0] == "failed":
            registry.failed(step[1], step[2])
        elif step[0] == "finish":
            registry.finish()
        elif step[0] == "abort":
            registry.abort(step[1])
        frame(" ".join(str(part) for part in step))
    return record


def build_runs():
    """The `runs` document: the three passes the Rust port's behaviour is read off.

    `one_fails_other_serves` is the pass TM10b-2a needs - one model refused for a totals
    file another model already uses, the other still serving (`serve/server.py:783-790`).
    `all_fail_give_up` is the pass that ends the start: every model refused, so `register`
    gives up and `Registry.fatal` stands, which the main loop reads as exit code 2.
    `both_ready` is the plain pass, the control the other two are read against.
    """
    return {
        "runs": [
            run(
                "one_fails_other_serves",
                [
                    [
                        "failed",
                        1,
                        "models 'a' and 'b' would share the totals file t.json; rename one of them",
                    ],
                    ["ready", 0, "a", "A.gguf"],
                    ["finish"],
                ],
            ),
            run(
                "all_fail_give_up",
                [["failed", 0, "x"], ["failed", 1, "y"], ["abort", "no model passed its checks"]],
            ),
            run("both_ready", [["ready", 0, "a", "A.gguf"], ["ready", 1, "b", "B.gguf"], ["finish"]]),
        ]
    }


# The two stderr lines and the words the pass gives up with, verbatim from
# `serve/server.py:838-851, 802 @ basalt 0db0a4faa`. `refuse_stderr` and `give_up_stderr`
# are f-strings there, so they are carried as the templates they are: the Rust port's
# `startup::refuse_line` and `startup::give_up_line` fill them in.
TEXTS = {
    "refuse_stderr": "[server] error: model '{name}': {why}",
    "give_up_stderr": "[server] error: {why}",
    "give_up_default": "start failed",
    "no_model": "no model passed its checks",
    "config_error": "--config: {e}",
    "crash": "the model checks crashed",
}


def build():
    """The whole goldens document."""
    doc = build_entries()
    doc.update(build_runs())
    doc["texts"] = dict(TEXTS)
    return doc


def render(obj) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False) + "\n"


def summarize(doc) -> str:
    entries = "; ".join(f"{row['alias'] or '-'}/{row['model'] or '-'} -> {row['entry']}" for row in doc["entries"])
    runs = ", ".join(f"{r['name']}: {r['frames'][-1]['rc']}" for r in doc["runs"])
    return f"{len(doc['entries'])} entries ({entries}); runs {runs}"


def main() -> int:
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    ap = argparse.ArgumentParser(description="Golden fixtures for the start-up registration pass")
    ap.add_argument(
        "--check",
        action="store_true",
        help="compare the file on disk against a fresh generation and write nothing",
    )
    args = ap.parse_args()

    text = render(build())
    doc = json.loads(text)
    print(f"{GOLDENS.relative_to(REPO_ROOT)}: {summarize(doc)}")

    if args.check:
        bad = []
        try:
            got = GOLDENS.read_text(encoding="utf-8")
        except OSError:
            got = None
        if got != text:
            bad.append((GOLDENS, "differs"))
        if OUT_DIR.is_dir():
            for extra in sorted(OUT_DIR.iterdir()):
                if extra not in (GOLDENS,) and extra not in KNOWN:
                    bad.append((extra, "unexpected"))
        if bad:
            for path, why in bad:
                print(f"{why}: {path.relative_to(REPO_ROOT)}")
            return 1
        print("check ok: the file matches a fresh generation, nothing extra in the folder")
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    GOLDENS.write_text(text, encoding="utf-8")
    print(f"wrote {GOLDENS.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())