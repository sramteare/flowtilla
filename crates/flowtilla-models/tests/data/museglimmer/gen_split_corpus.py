#!/usr/bin/env python3
"""Generate the split-only parity corpus for the `museglimmer` pre-tokenizer.

The `museglimmer` pre of BASALT's `tools/tokenizer.py` is `INKLING2_PATTERNS`
(the one regex of the checkpoint's `tokenizer.json`, OpenAI's o200k split;
llama.cpp maps it to `LLAMA_VOCAB_PRE_TYPE_GPT4O`) with `ignore_merges` on
(it is in `IGNORE_MERGES`). This corpus pins the SPLIT alone - no pack is
needed: `split_corpus.json` records `PRE_PATTERNS["museglimmer"][0]` and the
pieces `regex.finditer` cuts from every text below. `tests/museglimmer_tokenizer.rs`
asserts the Rust `MUSEGLIMMER_PATTERN` equals the recorded pattern and cuts the
same pieces (and tiles every text with them).

The reference tree comes ONLY from the environment:

    $BASALT_REF/.venv/bin/python -I <this file>            # write split_corpus.json
    $BASALT_REF/.venv/bin/python -I <this file> --check    # exit 0 when it is up to date
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

_REF = os.environ.get("BASALT_REF")
if not _REF:
    print(f"usage: BASALT_REF=<Basalt checkout> .venv/bin/python -I {Path(__file__).name} [--check]", file=sys.stderr)
    sys.exit(2)
REF = Path(_REF)
sys.path.insert(0, str(REF / "tools"))

import regex  # noqa: E402
import tokenizer  # noqa: E402

OUT = Path(__file__).resolve().with_name("split_corpus.json")

GENERATED_BY = "crates/flowtilla-models/tests/data/museglimmer/gen_split_corpus.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I crates/flowtilla-models/tests/data/museglimmer/gen_split_corpus.py"

# The texts the Rust test pins the split on. Every non-ASCII character is an
# explicit escape, so the exact code points stay visible: U+00A0 (no-break
# space), U+0301 (combining acute on the "e"), the title-case letters U+01C5,
# U+01C8, U+01CA, the emoji U+1F642 and U+1F600.
TEXTS = [
    "",
    "Hello world",
    "  leading and trailing  ",
    "line1\nline2\r\n\r\nline3",
    "I'm we'll they'D THEY'RE",
    "1234567 89",
    "na\u00efve caf\u00e9 \u2014 \u6771\u4eac \U0001f642",
    "tabs\tand\u00a0nbsp",
    "CamelCaseWordsAndALLCAPS",
    "a/b/c\n/d",
    "\U0001f600\U0001f600\U0001f600abc",
    "x = foo(bar[1], 'baz')  # note\n\n\n",
    "\u01c5ungla \u01c8 \u01ca",
    "e\u0301clair",
    "   \n  \t\n",
    "$$$***///\n",
    # The tail of the fourth alternative: a punctuation run that swallows the
    # newline AND the slash after it (["ok", ".\n/", "path"]); a pattern
    # without the "/" in "[\r\n/]*" splits it as ["ok", ".\n", "/path"].
    "ok.\n/path",
]


def basalt_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(REF), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"cannot read the BASALT_REF commit ({REF}): {exc}", file=sys.stderr)
        sys.exit(2)
    return out.stdout.strip()


def corpus() -> dict:
    pattern = tokenizer.PRE_PATTERNS["museglimmer"][0]
    return {
        "header": {
            "generated_by": GENERATED_BY,
            "command": COMMAND,
            "basalt_commit": basalt_commit(),
        },
        "pattern": pattern,
        "cases": [
            {"text": text, "pieces": [m.group() for m in regex.finditer(pattern, text)]}
            for text in TEXTS
        ],
    }


def main() -> int:
    want = json.dumps(corpus(), indent=1, ensure_ascii=False) + "\n"
    if "--check" in sys.argv[1:]:
        have = OUT.read_text(encoding="utf-8") if OUT.exists() else None
        if have != want:
            print(f"{OUT.name}: not up to date with the reference; regenerate it", file=sys.stderr)
            return 1
        print(f"{OUT.name}: up to date ({len(TEXTS)} cases)")
        return 0
    OUT.write_text(want, encoding="utf-8")
    print(f"wrote {OUT} ({len(TEXTS)} cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())