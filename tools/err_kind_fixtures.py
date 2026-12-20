#!/usr/bin/env python3
"""Golden fixtures: `serve.engine.process_lines.request_err` (Basalt v0.10.0).

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the basalt @ v0.10.0 checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one. The real function is called, never copied:
`serve.engine.process_lines.request_err` (serve/engine/process_lines.py 150-167,
Basalt v0.10.0).

Usage:
    $BASALT_REF/.venv/bin/python -I tools/err_kind_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file (exit 1 on a
difference); regenerate, never edit by hand.

Writes crates/flowtilla-engine/tests/data/basalt_err_kind/cases.json:

    {"header": {generated_by, command, basalt_commit}, "cases": [...], "room_error": [...],
     "chained": [...]}

A `chained` case is `request_err(err, PromptText(None, "x").explain(err))` - the
text-prompt call sites (process.py 1915, 2136): `shown` is `explain`'s return,
always a string. Covering a `context_kv_room` without a `prompt` field (explain
declines, so `shown` is the bare message and the `kv_room_error` wrapper must
not apply), one with a `prompt` field, an explained `context_overflow`, one
with a `slot` field, and a plain message.

A case is one `request_err(err, shown)` call:

    {"name", "err", "shown", "class", "text", ...}

`class` is `type(exc).__name__` exactly as raised: `KvRoomRefused`, `ContextOverflow`,
`ValueError` (the plain REQUEST_ERRS arm) or `EngineError`. `text` is `str(exc)` verbatim.
A `ContextOverflow` case also carries `prompt`, `context`, `max_new` (null when the
exception has none) and `anthropic_text()`.

Covering: the KV_ROOM line of serve/tests/test_engine_err_status.py, with and without
`shown` and with a `slot=` field; `context_overflow` with prompt/context/max_new, with a
`slot=` field, missing `max_new`, with `shown`; `context_no_room` with prompt/context, with a
`slot=` field, without fields, with `shown`; every `REQUEST_ERRS` prefix; an engine
failure text; an unknown code; and a coded word with no `: ` separator.

A `room_error` case is one `room_error(n, ctx)` call (serve/prompt.py 16-20, raised
directly at process_batch.py 319 for a slot with no room): `{"name", "n", "context",
"prompt", "max_new", "text", "anthropic_text"}` - `max_new` is null, as the exception
has none. Covering (5, 13) (the admission test's slot), (5200, 4096) (prompt over
context) and (4088, 4096) (room 0 under the slack).

The reference output is recorded exactly as produced - nothing filtered, mapped or invented.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/err_kind_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the basalt @ v0.10.0 checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/err_kind_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
sys.path.insert(0, str(ROOT))

from serve.engine.process_lines import REQUEST_ERRS, request_err  # noqa: E402
from serve.prompt import ContextOverflow, PromptText, room_error  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-engine/tests/data/basalt_err_kind/cases.json"
REL_SCRIPT = "tools/err_kind_fixtures.py"

# The KV_ROOM line of serve/tests/test_engine_err_status.py 24-26 (verbatim).
KV_WHY = ("elastic KV: 700416 cells of KV (+8017 MiB) would take the expert cache below the 452 slots the next prompt "
          "chunk needs (9734 now, 112 MiB free above the reserve)")
KV_ROOM = f"context_kv_room prompt=700000: prompt (700000 tokens) exceeds the context the KV pool has room for ({KV_WHY})"
FAILED = "verify: a device wait timed out (mid chain: kind 2, line 69, block 3); the window is discarded; restart the engine"


def make_case(name: str, err: str, shown: str | None = None) -> dict:
    """One `request_err` call: the class raised, its text, and a ContextOverflow's counts."""
    case = {"name": name, "err": err, "shown": shown}
    # request_err RETURNS the exception (its callers raise it); every outcome
    # is a ValueError subclass, never a raise out of the function itself.
    exc = request_err(err, shown)
    case["class"] = type(exc).__name__
    case["text"] = str(exc)
    if isinstance(exc, ContextOverflow):
        case["prompt"] = exc.prompt
        case["context"] = exc.context
        case["max_new"] = exc.max_new
        case["anthropic_text"] = exc.anthropic_text()
    return case


def cases() -> list:
    over = "context_overflow prompt=100 max_new=200 context=256: the prompt does not fit"
    no_room = "context_no_room prompt=5200 context=4096: the prompt cannot fit"
    out = [
        # The KV_ROOM line of test_engine_err_status.py: a KvRoomRefused, worded by kv_room_error.
        make_case("kv_room_line", KV_ROOM),
        make_case("kv_room_shown", KV_ROOM, "shown kv text"),
        # A `slot=` field does not spoil the kv_room arm (unlike explain's overflow guard).
        make_case(
            "kv_room_with_slot",
            "context_kv_room slot=2 prompt=700000: prompt (700000 tokens) exceeds the context the KV pool has room for",
        ),
        # No ": " separator: split_err refuses the coded form, the whole text stands.
        make_case("kv_room_no_separator", "context_kv_room prompt=700000"),
        # context_overflow with all fields: a ContextOverflow over the message (or `shown`).
        make_case("overflow_all_fields", over),
        make_case("overflow_all_fields_shown", over, "shown overflow text"),
        make_case("overflow_with_slot", over.replace("context=256", "context=256 slot=2")),
        # Missing `max_new`: the coded arm refuses, the message falls through to REQUEST_ERRS.
        make_case("overflow_missing_max_new", "context_overflow prompt=100 context=256: the prompt does not fit"),
        make_case(
            "overflow_missing_max_new_shown",
            "context_overflow prompt=100 context=256: the prompt does not fit",
            "shown missing-max_new text",
        ),
        make_case("overflow_missing_prompt", "context_overflow max_new=200 context=256: the prompt does not fit"),
        # context_no_room with fields: a ContextOverflow with no max_new.
        make_case("no_room_with_fields", no_room),
        make_case("no_room_with_fields_shown", no_room, "shown no-room text"),
        make_case("no_room_with_slot", no_room.replace("context=4096", "context=4096 slot=1")),
        make_case("no_room_missing_context", "context_no_room prompt=5200: the prompt cannot fit"),
        # No fields at all: one word in the head, split_err refuses the coded form.
        make_case("no_room_without_fields", "context_no_room: the prompt cannot fit"),
        # An engine failure text: EngineError.
        make_case("engine_failure", FAILED),
        # An unknown code: split_err refuses it, the whole text stands.
        make_case("unknown_code", "context_something prompt=1: boom"),
    ]
    # Every REQUEST_ERRS prefix: the plain ValueError arm, text = the message.
    for i, prefix in enumerate(REQUEST_ERRS):
        out.append(make_case(f"request_prefix_{i}", f"{prefix}explains why"))
    return out


def room_error_case(name: str, n: int, ctx: int) -> dict:
    """One `room_error` call: the exception's text and counts, as raised directly."""
    exc = room_error(n, ctx)
    return {
        "name": name,
        "n": n,
        "context": ctx,
        "prompt": exc.prompt,
        "max_new": exc.max_new,
        "text": str(exc),
        "anthropic_text": exc.anthropic_text(),
    }


def room_error_cases() -> list:
    return [
        room_error_case("room_error_admit_slot", 5, 13),
        room_error_case("room_error_prompt_over_context", 5200, 4096),
        room_error_case("room_error_room_zero", 4088, 4096),
    ]


def make_chained(name: str, err: str) -> dict:
    """One chained call: `explain` first (its `shown` always stands), then `request_err`."""
    shown = PromptText(None, "x").explain(err)
    case = {"name": name, "err": err, "shown": shown}
    exc = request_err(err, shown)
    case["class"] = type(exc).__name__
    case["text"] = str(exc)
    if isinstance(exc, ContextOverflow):
        case["prompt"] = exc.prompt
        case["context"] = exc.context
        case["max_new"] = exc.max_new
        case["anthropic_text"] = exc.anthropic_text()
    return case


def chained_cases() -> list:
    return [
        # explain declines (no `prompt` field): `shown` is the bare message,
        # so `request_err`'s kv_room arm answers it verbatim, no wrapper.
        make_chained(
            "kv_room_missing_prompt",
            "context_kv_room slot=2: prompt (700000 tokens) exceeds the context",
        ),
        make_chained("kv_room_no_fields", "context_kv_room: the kv pool is full"),
        # explain rewrites: the wrapper over the engine's message stands.
        make_chained(
            "kv_room_with_prompt",
            "context_kv_room prompt=700000: prompt (700000 tokens) exceeds the context the KV pool has room for",
        ),
        make_chained(
            "overflow_all_fields",
            "context_overflow prompt=100 max_new=200 context=256: the prompt does not fit",
        ),
        # explain declines on the `slot` field: the bare message stands.
        make_chained(
            "overflow_with_slot",
            "context_overflow slot=2 prompt=100 max_new=200 context=256: the prompt does not fit",
        ),
        make_chained("plain_message", "the sampler exploded"),
    ]


def header() -> dict:
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return {
        "generated_by": REL_SCRIPT,
        "command": "$BASALT_REF/.venv/bin/python -I tools/err_kind_fixtures.py [--check]",
        "basalt_commit": commit,
    }


def render() -> str:
    return json.dumps(
        {
            "header": header(),
            "cases": cases(),
            "room_error": room_error_cases(),
            "chained": chained_cases(),
        },
        indent=1,
        sort_keys=True,
    ) + "\n"


def main():
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    text = render()

    if args.check:
        if OUT.read_bytes() != text.encode("utf-8"):
            print("DIFFERS: " + str(OUT))
            sys.exit(1)
        print("check ok: " + str(OUT))
        return

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    data = json.loads(text)
    from collections import Counter

    counts = Counter(c["class"] for c in data["cases"])
    print(
        f"wrote {OUT} with {len(data['cases'])} cases: {dict(sorted(counts.items()))} "
        f"and {len(data['room_error'])} room_error cases "
        f"and {len(data['chained'])} chained cases"
    )


if __name__ == "__main__":
    main()
