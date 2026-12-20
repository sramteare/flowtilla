#!/usr/bin/env python3
"""Golden fixtures for the per-model chat defaults (lane E, Prep 1 R1).

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the basalt @ 0db0a4faa checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one.

Usage:
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/chat_defaults_fixtures.py [--check]

Lane E writes the Rust `startup::chat_defaults()` / `startup::sampling_params()` against these
files; nothing here is Rust. The tool writes `goldens.json` and one config file per case into
`crates/flowtilla-server/tests/data/chat_defaults/`:

    goldens.json          {"rows": [...]} - one row per case, in this key order:
                              name                the case's name
                              argv                the launch words the command line gives
                              pack_sampling       the model pack's own sampling metadata: the
                                                  `cfg["sampling"]` block the merge reads its
                                                  first side from, spelled the way the pack's GGUF
                                                  `general.sampling.*` keys land in it
                                                  (underscores, raw JSON) - NOT the `--config`
                                                  file's options
                              sampling_defaults   the merged dict the Python answers
                              props_params        the `/props` params the Python answers
                              service             the per-model service fields the launch words give
    configs/<name>.json   the `--config` file the row's words are read against: the model entry
                          and nothing else. The pack's metadata is not the config file's
                          (`serve/engine/modelfile.py` 56-59, 109), so no option of a row reaches
                          this file - a row's launch words are its `argv` alone.

Every file is written with `json.dump`'s parameters `indent=1, ensure_ascii=False,
allow_nan=False` and NO key sorting: the key order of `sampling_defaults` and `props_params` is
the Python's own dict order and is part of the contract.

What runs (the REAL functions, imported from the reference tree, never copied):

  serve.config.sampling_defaults_from_config   basalt @ 0db0a4faa `serve/config.py` 607-628, the
                          pack's `sampling` block as defaults: a null value and a `top_k` of 0
                          (no top-k cut) leave their key out, a value outside `SAMPLING_KEYS`' `ok`
                          refuses the start.
  serve.config.parse_settings / build_parser   basalt @ 0db0a4faa `serve/config.py` 407-417:
                          `a.sampling_launch`, the model's own launch flags - every key the parse
                          gives a value for, a `top_k` of 0 among them.
  the merge                                   basalt @ 0db0a4faa `serve/server.py` 440:
                          `sampling_defaults = {**sampling_defaults_from_config(cfg),
                          **a.sampling_launch}` - the launch flags over the pack's.

The one thing NOT imported is the `/props` mapping: `serve/handler.py` 962-966 builds it inside
the request handler, over a live `svc`, so its nine lines are run here verbatim (the rename
table `repetition_penalty` -> `repeat_penalty` and `penalty_last_n` -> `repeat_last_n`, the nine
keys it keeps, and `n_predict = -1`).

The reference script's `merge` and `effort` sections (`Service.with_defaults`,
`Service.thinking_kwargs`, `serve/service.py` 368-378 and 1391-1403) are NOT generated here:
this step ports `chat_defaults` and `sampling_params` alone, and a golden the test never reads
is a golden nobody checks.

Regenerate, never edit by hand:
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/chat_defaults_fixtures.py

Check the files on disk against a fresh generation (exit 1 and name each differing file, and
each file the folder holds that generation would not write, by a path relative to the repo
root, otherwise): the same command with `--check`.
"""

import argparse
import json
import os
import sys
from pathlib import Path

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/chat_defaults_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the basalt @ 0db0a4faa checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/chat_defaults_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
if not ROOT.is_dir():
    sys.exit(f"{REFERENCE}={ROOT} is not a directory: it must name the Python reference tree")
sys.path.insert(0, str(ROOT))

from serve.config import build_parser, parse_settings, sampling_defaults_from_config  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "crates/flowtilla-server/tests/data/chat_defaults"

MODEL = "m.basalt"

# The cases: (name, the launch words, the pack's own sampling metadata). The pack's block is the
# first side of the merge and the launch words are `a.sampling_launch`'s, so a case's name says
# which side it exercises. Every key a case names is one `SAMPLING_KEYS` knows: the Python leaves
# an unknown one out of the defaults, so a case carrying one would test nothing.
CASES = [
    ("none", [], {}),
    ("cli_temp_seed", ["--temperature", "0.7", "--seed", "42"], {}),
    ("pack_only", [], {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}),
    ("launch_beats_pack", ["--temperature", "0.2"], {"temperature": 0.6, "top_k": 40}),
    ("top_k_zero_dropped", [], {"top_k": 0, "min_p": 0.05}),
    (
        "penalties",
        ["--repetition-penalty", "1.1", "--penalty-last-n", "64"],
        {"frequency_penalty": 0.3},
    ),
    # A launch `top_k` of 0 is no top-k cut either, but the launch side drops nothing
    # (`serve/config.py:416`), so the 0 stands - over an empty pack and over one that cut a
    # `top_k` of its own.
    ("launch_top_k_zero_kept", ["--top-k", "0"], {}),
    ("launch_top_k_zero_beats_pack", ["--top-k", "0"], {"top_k": 20}),
    # The Qwen pack's own defaults, as its GGUF `general.sampling.*` keys name them.
    ("qwen_pack_defaults", [], {"temperature": 1.0, "top_k": 20, "top_p": 0.95}),
    # The merge's insertion order: the pack's keys first in the pack's own order, a launch key
    # overriding IN PLACE and a new one appended (`serve/server.py:440`). A fixed field order
    # would put `temperature` first and miss that `top_p` stands where the pack put it.
    (
        "order_pack_then_launch",
        ["--repetition-penalty", "1.1", "--temperature", "0.5"],
        {"top_p": 0.95, "temperature": 1.0, "top_k": 20},
    ),
    # A seed above i64 is valid (serve/config.py 540: -2**63 <= seed < 2**64) and so is the lowest.
    ("seed_above_i64", ["--seed", "18446744073709551615"], {}),
    ("seed_lowest", ["--seed", "-9223372036854775808"], {}),
    # Whole numbers where a float field stands: the launch line's and the pack's.
    ("whole_numbers", ["--temperature", "1", "--penalty-last-n", "64"], {"top_p": 1, "top_k": 20}),
    # The other service fields at non-default values.
    ("effort_and_budget", ["--reasoning-effort", "high", "--reasoning-budget-tokens", "2048"], {}),
    ("no_grammar", ["--no-grammar"], {}),
    ("grammar_last_wins", ["--no-grammar", "--grammar"], {}),
    ("room_and_loop", ["--answer-room", "512", "--thinking-loop-tokens", "0"], {}),
    ("room_auto_big_loop", ["--answer-room", "auto", "--thinking-loop-tokens", "100000"], {}),
    # The effort word is lower-cased before it is checked (`type=str.lower`).
    ("effort_uppercase", ["--reasoning-effort", "XHIGH"], {}),
    # Values Python takes and the engine's types cannot carry: the Rust REFUSES the start (rust_differs).
    ("room_above_u32", ["--answer-room", "5000000000"], {}),
    ("budget_above_u32", ["--reasoning-budget-tokens", "5000000000"], {}),
    ("loop_above_u32", ["--thinking-loop-tokens", "5000000000"], {}),
]

# `serve/handler.py` 962-966, verbatim: the `/props` params of a model's sampling defaults.
PROP_NAMES = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
PROP_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
    "penalty_last_n",
)


def props_params(defaults):
    names = PROP_NAMES
    p = {names.get(k, k): v for k, v in defaults.items() if k in PROP_KEYS}
    p["n_predict"] = -1
    return p


def merged(argv, pack_sampling):
    """basalt @ 0db0a4faa `serve/server.py` 440: the launch flags over the pack's own."""
    a = parse_settings(build_parser(), argv)[0]
    return {**sampling_defaults_from_config({"sampling": pack_sampling}), **a.sampling_launch}


def service_fields(argv):
    """basalt @ 0db0a4faa `serve/server.py` 509-512: the per-model service fields the launch words give."""
    a = parse_settings(build_parser(), argv)[0]
    return {
        "reasoning_effort": a.reasoning_effort,
        "reasoning_budget_tokens": a.reasoning_budget_tokens or 0,
        "grammar": bool(a.grammar),
        "answer_room": a.answer_room,
        "thinking_loop_tokens": a.thinking_loop_tokens,
    }


# Launch words the Python refuses: the goldens hold its own text.
REFUSALS = [
    ("refuse_effort_bogus", ["--reasoning-effort", "bogus"]),
    ("refuse_effort_uppercase_bogus", ["--reasoning-effort", "HIGHEST"]),
    # argparse validates EVERY occurrence, not only the last.
    ("refuse_effort_first_bogus", ["--reasoning-effort", "bogus", "--reasoning-effort", "high"]),
    ("refuse_effort_last_bogus", ["--reasoning-effort", "high", "--reasoning-effort", "bogus"]),
]


def refusal_text(argv):
    """What the real Python's argument parser says when it refuses these words (the text after `error: `)."""
    import contextlib
    import io

    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            parse_settings(build_parser(), argv)
    except SystemExit:
        return err.getvalue().strip().splitlines()[-1].split("error: ", 1)[1]
    raise SystemExit(f"the Python accepted {argv}: not a refusal")


def entry_file():
    """The `--config` file a row's words are read against: the model entry, and no option - the
    pack's sampling metadata is the pack's, not the config file's."""
    return {"version": 2, "models": [{"model": MODEL}]}


def render(obj):
    return json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False, sort_keys=False) + "\n"


def build_files():
    files = {}
    rows = []
    for name, argv, pack_sampling in CASES:
        defaults = merged(argv, pack_sampling)
        rows.append(
            {
                "name": name,
                "argv": argv,
                "pack_sampling": pack_sampling,
                "sampling_defaults": defaults,
                "props_params": props_params(defaults),
                "service": service_fields(argv),
            }
        )
        files[f"configs/{name}.json"] = render(entry_file())
    refusals = []
    for name, argv in REFUSALS:
        refusals.append({"name": name, "argv": argv, "error": refusal_text(argv)})
        files[f"configs/{name}.json"] = render(entry_file())
    files["goldens.json"] = render({"rows": rows, "refusals": refusals})
    return files


def summarize(row):
    defaults = row["sampling_defaults"]
    props = row["props_params"]
    return (
        f"{len(defaults)} sampling default(s) {{{', '.join(defaults)}}}; "
        f"props {{{', '.join(props)}}}"
    )


def on_disk():
    """Every file the folder holds, by the path relative to `OUT`."""
    found = {}
    if OUT.is_dir():
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                found[str(path.relative_to(OUT))] = path
    return found


def main() -> int:
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    ap = argparse.ArgumentParser(description="Golden fixtures for the per-model chat defaults (Prep 1 R1).")
    ap.add_argument("--check", action="store_true",
                    help="compare the files on disk against a fresh generation, write nothing")
    args = ap.parse_args()

    files = build_files()
    for row in json.loads(files["goldens.json"])["rows"]:
        print(f"{row['name']}: {summarize(row)}")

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
        for rel, path in on_disk().items():
            if rel not in files:
                bad.append((path, "unexpected"))
        if bad:
            for path, why in bad:
                print(f"{why}: {path.relative_to(REPO_ROOT)}")
            return 1
        print(f"check ok: {len(files)} files match a fresh generation, nothing extra in the folder")
        return 0

    for rel, text in files.items():
        path = OUT / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(f"wrote {len(files)} files into {OUT.name}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
