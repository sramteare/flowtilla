#!/usr/bin/env python3
"""Golden fixtures: Python's text-prompt `settle` and `explain` (lane D, S).

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the basalt @ v0.10.0 checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one. The real functions are called, never copied:
`serve.prompt.PromptText.settle` / `.explain` and `serve.prompt.CTX_SLACK`
(basalt @ v0.10.0, serve/prompt.py 13, 100-112, 151-164).

Usage:
    $BASALT_REF/.venv/bin/python -I tools/text_prompt_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file (exit 1 on a
difference); regenerate, never edit by hand.

Writes crates/flowtilla-engine/tests/data/basalt_text_prompt/cases.json:

    {"header": {generated_by, command, basalt_commit}, "settle": [...], "explain": [...]}

A settle case is one `PromptText(None, "x", clip=clip).settle(n, max_new, ctx)` call:

    {"name", "n", "max_new", "ctx", "clip", "max_new_out"}   on success, the returned cap
    {"name", "n", "max_new", "ctx", "clip", "error", "prompt", "context", "max_new_exc",
     "anthropic_text"}                                        on refusal, `str(exc)` verbatim plus the
    `ContextOverflow` counts (`max_new_exc` is null for `room_error`, the clip arm, and the
    asked `max_new` for `overflow_error`) and `anthropic_text()`.

covering both clip values and every boundary: room exactly 1, room 0 and a negative room;
`max_new` equal to the room, the room plus one and the room minus one; the unset-style
`max_new = ctx - CTX_SLACK` with clip; and an overflow whose room is negative, so the
message says "at most 0".

An explain case is one `PromptText(None, "x").explain(err)` call over a fresh object (its
`.n` starts None):

    {"name", "err", "shown", "n_after"}

`shown` is what the object would show and `n_after` the `.n` it holds afterwards (null when
the branch did not set it). Covering: `context_overflow` with all fields, with a `slot`
field, with an extra field and missing `max_new` or `prompt`; `context_no_room` with fields,
with an extra field and missing `context`; `context_kv_room` with a `prompt` field, with a
`slot` field, and missing `prompt`; a plain message; a coded word with a non-digit
value; and negative field values (the engine's `signed_digits` form).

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
        f"tools/text_prompt_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the basalt @ v0.10.0 checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/text_prompt_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
sys.path.insert(0, str(ROOT))

from serve.prompt import CTX_SLACK, ContextOverflow, PromptText  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-engine/tests/data/basalt_text_prompt/cases.json"
REL_SCRIPT = "tools/text_prompt_fixtures.py"

# ---------------------------------------------------------------- the settle cases


def settle_case(name: str, n: int, max_new: int, ctx: int, clip: bool) -> dict:
    """One `settle` call: the returned cap, or the refusal's text and `ContextOverflow` counts."""
    case = {"name": name, "n": n, "max_new": max_new, "ctx": ctx, "clip": clip}
    try:
        case["max_new_out"] = PromptText(None, "x", clip=clip).settle(n, max_new, ctx)
    except ContextOverflow as exc:
        case["error"] = str(exc)
        # `settle` only raises `room_error` / `overflow_error`: both are
        # `ContextOverflow`, so the counts and `anthropic_text()` ride along.
        case["prompt"] = exc.prompt
        case["context"] = exc.context
        case["max_new_exc"] = exc.max_new
        case["anthropic_text"] = exc.anthropic_text()
    return case


def settle_cases() -> list:
    ctx = 4096
    cases = [
        # clip: room exactly 1 - the cap is cut to it, and a smaller cap stays.
        settle_case("clip_room_1_max_5", ctx - 9, 5, ctx, True),
        settle_case("clip_room_1_max_1", ctx - 9, 1, ctx, True),
        settle_case("clip_room_1_max_0", ctx - 9, 0, ctx, True),
        # clip: room 0 and a negative room - no room to answer at all.
        settle_case("clip_room_0_max_5", ctx - 8, 5, ctx, True),
        settle_case("clip_room_0_max_1", ctx - 8, 1, ctx, True),
        settle_case("clip_room_negative_max_5", ctx - 7, 5, ctx, True),
        # clip: a cap under the room is untouched, and the unset-style cap is cut to the room.
        settle_case("clip_max_under_room", 10, 4, ctx, True),
        settle_case("clip_unset_style", 100, ctx - CTX_SLACK, ctx, True),
        # clip: the same boundaries at a small context, so CTX_SLACK is the 8 and not the ctx.
        settle_case("clip_room_1_ctx_100", 91, 2, 100, True),
        settle_case("clip_room_0_ctx_100", 92, 1, 100, True),
        # no clip: room exactly 1 - equal passes, one over overflows, zero passes.
        settle_case("noclip_room_1_max_1", ctx - 9, 1, ctx, False),
        settle_case("noclip_room_1_max_2", ctx - 9, 2, ctx, False),
        settle_case("noclip_room_1_max_0", ctx - 9, 0, ctx, False),
        # no clip: room 0 - anything over it overflows, zero passes.
        settle_case("noclip_room_0_max_1", ctx - 8, 1, ctx, False),
        settle_case("noclip_room_0_max_0", ctx - 8, 0, ctx, False),
        # no clip: a negative room.
        settle_case("noclip_room_negative_max_1", ctx - 7, 1, ctx, False),
        # no clip: max_new equal to the room, the room plus one and the room minus one.
        settle_case("noclip_max_eq_room", ctx - 18, 10, ctx, False),
        settle_case("noclip_max_room_plus_1", ctx - 18, 11, ctx, False),
        settle_case("noclip_max_room_minus_1", ctx - 18, 9, ctx, False),
        # no clip: the unset-style cap overflows when the room is smaller than it.
        settle_case("noclip_unset_style", 100, ctx - CTX_SLACK, ctx, False),
        # no clip: an overflow whose room is negative, so "at most 0" here.
        settle_case("overflow_negative_room", 5000, 10, ctx, False),
        # no clip: the small context's equal and over cases.
        settle_case("noclip_max_eq_room_ctx_100", 82, 10, 100, False),
        settle_case("noclip_room_1_ctx_100", 91, 2, 100, False),
    ]
    return cases


# ---------------------------------------------------------------- the explain cases


def explain_case(name: str, err: str) -> dict:
    """One `explain` call over a fresh object: the shown text and the `.n` afterwards."""
    prompt = PromptText(None, "x")
    return {"name": name, "err": err, "shown": prompt.explain(err), "n_after": prompt.n}


def explain_cases() -> list:
    over = "context_overflow prompt=100 max_new=200 context=256: the prompt does not fit"
    cases = [
        # context_overflow with all fields: the server's overflow message, and `.n` set.
        explain_case("overflow_all_fields", over),
        # ... an extra field does not spoil it ("slot" is the only forbidden one).
        explain_case("overflow_extra_field", over.replace("context=256", "context=256 check=1")),
        # context_overflow with a `slot` field: the engine's own message stands.
        explain_case(
            "overflow_with_slot",
            "context_overflow slot=2 prompt=100 max_new=200 context=256: the prompt does not fit",
        ),
        # context_overflow missing `max_new` or `prompt`: the engine's own message stands.
        explain_case(
            "overflow_missing_max_new",
            "context_overflow prompt=100 context=256: the prompt does not fit",
        ),
        explain_case(
            "overflow_missing_prompt",
            "context_overflow max_new=200 context=256: the prompt does not fit",
        ),
        # context_overflow whose room is negative: "at most 0" in the server's message.
        explain_case(
            "overflow_negative_room",
            "context_overflow prompt=100 max_new=200 context=100: the prompt does not fit",
        ),
        # a negative field value: the engine's signed form, taken as it is.
        explain_case(
            "overflow_negative_prompt",
            "context_overflow prompt=-5 max_new=200 context=256: the prompt does not fit",
        ),
        # context_no_room with fields: the server's room message, and `.n` set.
        explain_case(
            "no_room_with_fields",
            "context_no_room prompt=5200 context=4096: the prompt cannot fit",
        ),
        # ... an extra field does not spoil it here either.
        explain_case(
            "no_room_extra_field",
            "context_no_room prompt=5200 context=4096 slot=1: the prompt cannot fit",
        ),
        # context_no_room missing `context`: the engine's own message stands.
        explain_case("no_room_missing_context", "context_no_room prompt=5200: the prompt cannot fit"),
        # context_kv_room with a `prompt` field: the server's kv_room_error wording, and `.n` set.
        explain_case(
            "kv_room_with_prompt",
            "context_kv_room prompt=700000: prompt (700000 tokens) exceeds the context the KV pool has room for",
        ),
        # ... a `slot` field does not spoil it (only `prompt` is required).
        explain_case(
            "kv_room_with_slot",
            "context_kv_room slot=2 prompt=700000: prompt (700000 tokens) exceeds the context the KV pool has room for",
        ),
        # context_kv_room missing `prompt`: the engine's own message stands.
        explain_case("kv_room_missing_prompt", "context_kv_room slot=2: prompt (700000 tokens) exceeds the context"),
        # a plain message: shown as the engine worded it, `.n` untouched.
        explain_case("plain_message", "the sampler exploded"),
        # a coded word with a non-digit value: `split_err` refuses it, the whole text stands.
        explain_case("coded_non_digit_value", "context_overflow prompt=abc max_new=200 context=256: boom"),
    ]
    return cases


# ---------------------------------------------------------------- the file


def header() -> dict:
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return {
        "generated_by": REL_SCRIPT,
        "command": "$BASALT_REF/.venv/bin/python -I tools/text_prompt_fixtures.py [--check]",
        "basalt_commit": commit,
    }


def render() -> str:
    return json.dumps(
        {"header": header(), "settle": settle_cases(), "explain": explain_cases()},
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
    refused = [c["name"] for c in data["settle"] if "error" in c]
    print(
        f"wrote {OUT} with {len(data['settle'])} settle cases ({len(refused)} refused) "
        f"and {len(data['explain'])} explain cases"
    )


if __name__ == "__main__":
    main()