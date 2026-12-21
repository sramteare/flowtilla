#!/usr/bin/env python3
"""Generate the split and tiny-vocabulary encode parity corpus for the
`mistral5` and `tekken` pre-tokenizers.

Both pres of BASALT's `tools/tokenizer.py` are the same one regex,
`MISTRAL5_PATTERNS` (Tekken v15): the GPT-4o letter classes, digits in
right-aligned runs of three, and both names are in `IGNORE_MERGES` (a piece
that is a vocabulary entry is that token). This corpus pins the SPLIT of
`mistral5` and, on a tiny vocabulary, the `encode` ids of `mistral5`,
`tekken` and - as the `ignore_merges`-off contrast - `qwen35`:
`split_corpus.json` records `PRE_PATTERNS["mistral5"][0]`, the pieces
`Tokenizer._split` cuts from every text below, and the `encode_cases` ids.
`tests/mistral5_split.rs` asserts the Rust `MISTRAL5_PATTERN` equals the
recorded pattern and cuts the same pieces (and tiles every text with
them), that `Bpe::from_parts` under both names splits the same way, and
that its `encode` ids match every `encode_cases` row.

The reference tree comes ONLY from the environment:

    $BASALT_REF/.venv/bin/python -I tools/mistral5_split_fixtures.py            # write split_corpus.json
    $BASALT_REF/.venv/bin/python -I tools/mistral5_split_fixtures.py --check    # exit 0 when it is up to date
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
import importlib.util as _pin_importlib
sys.dont_write_bytecode = True
_pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
_pin_mod = _pin_importlib.module_from_spec(_pin_spec)
_pin_spec.loader.exec_module(_pin_mod)
_pin_mod.require_pin(__file__)

_REF = os.environ.get("BASALT_REF")
if not _REF:
    print(f"usage: BASALT_REF=<Basalt checkout> .venv/bin/python -I {Path(__file__).name} [--check]", file=sys.stderr)
    sys.exit(2)
REF = Path(_REF)
sys.path.insert(0, str(REF / "tools"))

import tokenizer  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "crates/flowtilla-models/tests/data/mistral5/split_corpus.json"

GENERATED_BY = "tools/mistral5_split_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/mistral5_split_fixtures.py"

# The texts the Rust test pins the split on. Every non-ASCII or control
# character is an explicit escape, so the exact code points stay visible:
# U+00A0 (no-break space), U+0301 (combining acute on the "e"), the
# title-case letters U+01C5, U+01C8, U+01CA, U+2028 (line separator) and
# U+2029 (paragraph separator), the emoji U+1F642 and U+1F600.
TEXTS = [
    "",
    # Digit runs of length 1-7, and a run followed by a short run.
    "1",
    "12",
    "123",
    "1234",
    "12345",
    "123456",
    "1234567",
    "1234567 89",
    "3.14159",
    "Hello World's",
    "I'm we'll THEY'RE",
    "CamelCaseWordsAndALLCAPS",
    "HELLOworld",
    "na\u00efve caf\u00e9 \u2014 \u6771\u4eac \U0001f642",
    "e\u0301clair",
    "\u01c5ungla \u01c8 \u01ca",
    "tabs\tand\u00a0nbsp",
    "line1\nline2\r\n\r\nline3",
    "   \n  \t\n",
    "  leading and trailing  ",
    "ok.\n/path",
    "a/b/c\n/d",
    "$$$***///\n",
    "x = foo(bar[1], 'baz')  # note\n\n\n",
    "\u0000\u0001\u007f ctl",
    "\u001c\u001d\u001e\u001f sep",
    "\u0085nel\u2028ls\u2029ps",
    "\u000b\u000c vt ff",
    "\u0663\u0664\u0665\u0666 arabic digits",
    "\u00b2\u00b3\u00bd fractions",
    "\u2160\u2161\u2162 roman",
    "\U0001f600\U0001f600abc",
]

ENCODE_TEXTS = ["123", "1234567", "ab", "abcd", "a1234b", "12 345"]
ENCODE_PRES = ["mistral5", "tekken", "qwen35"]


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
    assert tokenizer.PRE_PATTERNS["tekken"] is tokenizer.PRE_PATTERNS["mistral5"]
    assert "mistral5" in tokenizer.IGNORE_MERGES
    assert "tekken" in tokenizer.IGNORE_MERGES
    pattern = tokenizer.PRE_PATTERNS["mistral5"][0]
    splitter = tokenizer.Tokenizer(["a"], [], pre="mistral5")
    cases = [
        {"text": text, "pieces": splitter._split(text)}
        for text in TEXTS
    ]
    byte_to_unicode = tokenizer.bytes_to_unicode()
    tokens = [byte_to_unicode[b] for b in range(256)]
    tokens += ["123", "ab", "bc", "abcd"]
    encode_cases = []
    for pre in ENCODE_PRES:
        encode_tok = tokenizer.Tokenizer(tokens, ["b c"], pre=pre)
        for text in ENCODE_TEXTS:
            encode_cases.append({"pre": pre, "text": text, "ids": encode_tok.encode(text)})
    return {
        "header": {
            "generated_by": GENERATED_BY,
            "command": COMMAND,
            "basalt_commit": basalt_commit(),
        },
        "pattern": pattern,
        "cases": cases,
        "encode_cases": encode_cases,
    }


def main() -> int:
    want = json.dumps(corpus(), indent=1, ensure_ascii=False) + "\n"
    if "--check" in sys.argv[1:]:
        have = OUT.read_text(encoding="utf-8") if OUT.exists() else None
        if have != want:
            print(f"{OUT.name}: not up to date with the reference; regenerate it", file=sys.stderr)
            return 1
        print(f"{OUT.name}: up to date ({len(TEXTS)} cases, {len(ENCODE_PRES) * len(ENCODE_TEXTS)} encode cases)")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(want, encoding="utf-8")
    print(f"wrote {OUT} ({len(TEXTS)} cases, {len(ENCODE_PRES) * len(ENCODE_TEXTS)} encode cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
