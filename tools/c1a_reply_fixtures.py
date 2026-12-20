#!/usr/bin/env python3
"""Golden fixtures: the continuation's `reply=` and the prompt's ids on a REAL BPE (lane D, C1a 3b-2b2).

Python continues a reply at `base_len = len(prompt.ids())` (`basalt @ 0db0a4faa, serve/service.py`
2257-2260): the second pass's `reply=` is that number and its prompt starts with those ids. The
session's rendered-prompt tests (`crates/flowtilla-engine/tests/data/le1b_r2/rendered_ids.rs`) run on
`fake_bpe`, a byte-per-character tokenizer, so there `reply=` equals the byte count and proves nothing
about tokenization. This tool pins `reply=` and the ids against Python's own `PromptText.ids()`
(serve/prompt.py 45-53) on a REAL BPE: the tiny Qwen4 tokenizer dir
`crates/flowtilla-server/tests/data/lc5b_tok/` (byte alphabet 0..255, the six type-3 specials
256..261, one merge `a b`).

Usage:
    $BASALT_REF/.venv/bin/python -I tools/c1a_reply_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file (exit 1 on a difference);
regenerate, never edit by hand.

Writes crates/flowtilla-engine/tests/data/le1b_r2/reply_golden.json:

    {"header": {generated_by, command, basalt_commit, tokenizer_dir}, "cases": [...]}

One case per request below, each through `tools/le4_fixtures.py`'s own `case(svc, "openai", name, req)`
(loaded with `runpy.run_path(..., run_name="le4")`, never edited): the OpenAI route's translation, then
`Service.prepare`'s TEXT path over the Qwen4 dialect and the lc5b tokenizer. Record per case: "name",
"request_wire" (`json.dumps(req)`, as le4 records it), "text" (body + tail - what the engine is handed),
"header_words" (`PromptText.header_words()`, the ` plain=`/` cut=` words of the PROMPT line), "ids"
(`PromptText.ids()`) and "base_len" (`len(ids)`, the `reply=` of the continuation).

A case the reference itself refuses records `{"refused": "<the exception text>"}` instead - le4's
`case` catches only `ValueError`, so a refusal the tokenizer raises (a `KeyError`) is caught here and
recorded as the case's own.
"""

import argparse
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/c1a_reply_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the basalt @ 0db0a4faa checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/c1a_reply_fixtures.py"
    )

REL_SCRIPT = "tools/c1a_reply_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/c1a_reply_fixtures.py [--check]"
TOKENIZER_DIR = "crates/flowtilla-server/tests/data/lc5b_tok"
OUT = REPO / "crates/flowtilla-engine/tests/data/le1b_r2/reply_golden.json"

# le4, as a module: `make_service_from_raw` and `case` are its own, unedited.
le4 = runpy.run_path(str(REPO / "tools/le4_fixtures.py"), run_name="le4")
SECTIONS = le4["SECTIONS"]

# The cap `messages_req` sends (`rendered_ids.rs` 78-85, the fixture's `MAX_NEW`), thinking on.
MAX_NEW = 256

# The six type-3 specials of the dir, in id order (vocab.json 256..261): what a real BPE gives a
# special as ONE id, where the byte tokenizer gives it one id per UTF-8 byte.
SPECIALS = ("<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>")


def cases():
    """The two requests, as wire dicts (the order the client sent them with)."""
    return [
        # What `messages_req` sends: one user turn of "Hello", the request's own cap, thinking on.
        ("hello_thinking", {"model": "basalt",
                            "messages": [{"role": "user", "content": "Hello"}],
                            "max_tokens": MAX_NEW}),
        # The `a b` merge and special text inside a user turn (plain spans).
        ("merge_and_specials", {"model": "basalt",
                                "messages": [{"role": "user",
                                              "content": "aab ab <think>x</think> b"}],
                                "max_tokens": MAX_NEW}),
    ]


def raw():
    """The tokenizer sections of `TOKENIZER_DIR`, by the names le4's `SECTIONS` carry."""
    out = {}
    for section in SECTIONS:
        path = REPO / TOKENIZER_DIR / Path(section).name
        if path.is_file():
            out[section] = path.read_bytes()
    return out


def header():
    commit = subprocess.run(["git", "-C", os.environ[REFERENCE], "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    return {"generated_by": REL_SCRIPT,
            "command": COMMAND,
            "basalt_commit": commit,
            "tokenizer_dir": TOKENIZER_DIR}


def render():
    """The corpus, as the file's bytes."""
    svc, _ = le4["make_service_from_raw"](TOKENIZER_DIR, raw())
    out = []
    for name, req in cases():
        wire = json.dumps(req)
        try:
            case = le4["case"](svc, "openai", name, req)
        except Exception as exc:                       # the reference's own refusal, whatever it raises
            out.append({"name": name, "request_wire": wire, "refused": f"{type(exc).__name__}: {exc}"})
            continue
        assert "refused" not in case, case
        out.append({"name": name, "request_wire": wire, "text": case["text"],
                    "header_words": case["header_words"], "ids": case["ids"],
                    "base_len": len(case["ids"])})
    return json.dumps({"header": header(), "cases": out}, indent=1, sort_keys=True) + "\n"


def byte_ids(text):
    """One id per UTF-8 byte, specials and all: what `fake_bpe` would answer for `text`."""
    return list(text.encode("utf-8"))


def report(text):
    """What the corpus shows: each case's `base_len` beside its byte count, and the specials that
    make the two differ - a real BPE gives a special ONE id and a merge one id per merged piece."""
    for case in json.loads(text)["cases"]:
        name = case["name"]
        if "refused" in case:
            print(f"{name}: REFUSED by the reference - {case['refused']}")
            continue
        ids, data = case["ids"], case["text"].encode("utf-8")
        merged = [i for i in ids if i >= 256]
        print(f"{name}: base_len={case['base_len']} nbytes={len(data)} "
              f"ids_differ_from_utf8={ids != byte_ids(case['text'])}")
        print(f"  specials as single ids (>=256): {merged} "
              f"({', '.join(f'{s}={256 + k}' for k, s in enumerate(SPECIALS) if s in case['text'])})")
        print(f"  header_words={case['header_words']!r}")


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
    print(f"wrote {OUT}")
    report(text)


if __name__ == "__main__":
    main()