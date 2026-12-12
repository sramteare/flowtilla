#!/usr/bin/env python3
# TM10b-1 G1a-r1: the golden generator for the
# engine view's conversation figures. It calls the REAL Python parser
# (`serve.engine.process.conversation_facts`) on the four CONV lines the stub
# `view_engine.py` prints - read from the stub's own `print("CONV ...")` calls,
# so golden and stub cannot drift - and applies the engine's merge and totals
# exactly as `serve/engine/process.py` 532-541 does.
#
# TM10b-1 G1a-r2 adds `"info_seed"`: the REAL
# `serve.engine.process.ProcessEngine(engine_bin, [], lazy=True).info` of a
# freshly constructed engine - the `version` seed `__init__` writes right
# after `self.info = {}` (process.py 322, 330-333), NOT `{}`. Recorded
# exactly as Python gives it.
#
# Run it with the reference tree's own interpreter, the reference taken ONLY
# from $BASALT_REF (no default, no home path):
#
#   BASALT_REF=<reference tree> <reference tree>/.venv/bin/python -I gen.py
#
# `--check` regenerates in memory and exits non-zero when golden.json differs.
import json
import math
import os
import re
import sys
import tempfile

REF = os.environ.get("BASALT_REF")
if not REF:
    sys.exit("BASALT_REF is unset: point it at the reference tree (basalt @ 0db0a4faa, the one carrying serve/ and .venv/)")

HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN = os.path.join(HERE, "golden.json")
STUB = os.path.join(HERE, "view_engine.py")

sys.path.insert(0, REF)

# The real parser, the reference's public entry point (process.py 91-102).
from serve.engine.process import ProcessEngine, conversation_facts


def stub_conv_lines():
    """The `CONV ` lines the stub prints, in order, from its own source."""
    with open(STUB, encoding="utf-8") as handle:
        stub = handle.read()
    lines = re.findall(r'print\("(CONV [^"]*)"', stub)
    if len(lines) != 4:
        sys.exit(f"the stub prints {len(lines)} CONV lines, expected exactly 4: the golden and the stub have drifted")
    return lines


def nonfinite_kind(value):
    """`"inf"`, `"-inf"`, `"nan"`, or None for a finite float."""
    if value != value:
        return "nan"
    if value == math.inf:
        return "inf"
    if value == -math.inf:
        return "-inf"
    return None


def scrub(value, pointer, nonfinite):
    """A JSON copy of `value` with every non-finite float as `null` in its
    place; each one recorded as `[pointer, kind]`. The pointer is an RFC 6901
    pointer into golden.json itself (0-based array indices), so `/steps/3/
    conversation/cache_ms` names the fourth step's `cache_ms`."""
    if isinstance(value, float):
        kind = nonfinite_kind(value)
        if kind is not None:
            nonfinite.append([pointer, kind])
            return None
        return value
    if isinstance(value, dict):
        return {key: scrub(item, f"{pointer}/{key}", nonfinite) for key, item in value.items()}
    if isinstance(value, list):
        return [scrub(item, f"{pointer}/{index}", nonfinite) for index, item in enumerate(value)]
    return value


def info_seed():
    """The REAL `ProcessEngine.info` of a freshly constructed engine, before
    any INFO word: `self.info = {}` then the BUILD.json `version` seed
    (basalt @ 0db0a4faa serve/engine/process.py 322, 330-333) - `null` where
    the engine's folder has no BUILD.json. The engine_bin path is BUILT under
    a temp folder at run time (nothing is written: the constructor only READS
    `<engine_bin's folder>/BUILD.json`, and a missing file fails that read the
    same way whether or not the folder exists); only the     map is recorded, so
    no local path ever reaches golden.json. `lazy=True` makes the constructor
    return right after the seed (process.py 334-335): no process, no files."""
    engine_bin = os.path.join(tempfile.gettempdir(), "basalt_tm10b_info_seed", "engine")
    return ProcessEngine(engine_bin, [], lazy=True).info


def build():
    """The golden document's text, key order Python's dicts give it."""
    lines = stub_conv_lines()
    conversation = {}
    conversation_totals = None
    nonfinite = []
    steps = []
    for index, line in enumerate(lines):
        facts = conversation_facts(line)
        # The merge and the totals, translated VERBATIM from basalt @
        # 0db0a4faa serve/engine/process.py 534-541 (the block 532-541 minus
        # its two guards, which here are the loop itself). That merge is inline
        # in the engine's pump thread, with no callable entry point, so these
        # lines are translated by hand; nothing else is re-implemented - the
        # parser above IS the reference's own `conversation_facts`.
        conversation = {**conversation, **facts}
        if "restored" in facts:
            ct = dict(conversation_totals or {"restores": 0, "restored_tokens": 0, "restored_ms": 0.0})
            ct["restores"] += 1
            ct["restored_tokens"] += int(facts["restored"])
            ct["restored_ms"] += float(facts.get("restored_ms") or 0.0)
            conversation_totals = ct
        steps.append({
            "line": line,
            "conversation": scrub(conversation, f"/steps/{index}/conversation", nonfinite),
            "conversation_totals": scrub(conversation_totals, f"/steps/{index}/conversation_totals", nonfinite),
        })
    doc = {
        "source": "basalt @ 0db0a4faa serve/engine/process.py 91-102, 322, 330-333, 532-541",
        "info_seed": info_seed(),
        "steps": steps,
        "nonfinite": nonfinite,
    }
    return json.dumps(doc, indent=2) + "\n"


def main():
    text = build()
    if "--check" in sys.argv[1:]:
        try:
            with open(GOLDEN, encoding="utf-8") as handle:
                on_disk = handle.read()
        except OSError as err:
            sys.exit(f"golden.json is missing, cannot check: {err}")
        if on_disk != text:
            sys.exit("golden.json differs from what the real Python produces: run gen.py (no --check) to rewrite it")
        print("golden.json matches")
        return
    with open(GOLDEN, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(f"wrote {GOLDEN}")


if __name__ == "__main__":
    main()