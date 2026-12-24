#!/usr/bin/env python3
"""Generate the Hy4-flash split and tiny-vocabulary encode parity corpus.

The reference tree comes ONLY from the environment:

    $BASALT_REF/.venv/bin/python -I tools/hy4flash_split_fixtures.py
    $BASALT_REF/.venv/bin/python -I tools/hy4flash_split_fixtures.py --check
"""
from __future__ import annotations

import importlib.util as _pin_importlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
_pin_spec = _pin_importlib.spec_from_file_location(
    "goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py"
)
_pin_mod = _pin_importlib.module_from_spec(_pin_spec)
_pin_spec.loader.exec_module(_pin_mod)
_pin_mod.require_pin(__file__)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mistral5_split_fixtures import (  # noqa: E402
    ENCODE_TEXTS,
    TEXTS,
    basalt_commit,
    tokenizer,
)

OUT = (
    Path(__file__).resolve().parents[1]
    / "crates/flowtilla-models/tests/data/hy4flash/split_corpus.json"
)

GENERATED_BY = "tools/hy4flash_split_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/hy4flash_split_fixtures.py"
ENCODE_PRES = ["hy_v4", "joyai-llm", "glm4"]
EXTRA_TEXTS = [
    "価は1234567円！Hello, 世界…",
    "日本語ひらがなカタカナabc1234567HELLO, ！あア",
    "世界你好",
    "abc123def",
    "a\u0001\u0001b",
    "wait... what?! (really) [yes] {ok} -- done",
    "don't stopbelievin' it",
    "12345678901",
    "$var #tag @user",
]
SPLIT_TEXTS = TEXTS + EXTRA_TEXTS
ENCODE_CORPUS_TEXTS = ENCODE_TEXTS + ["価は123円"]


def corpus() -> dict:
    assert tokenizer.PRE_PATTERNS["hy_v4"] is tokenizer.PRE_PATTERNS["joyai-llm"]
    assert "hy_v4" not in tokenizer.IGNORE_MERGES
    assert tokenizer.PRE_SOURCES["hy_v4"] == "HY_V4"
    splitter = tokenizer.Tokenizer(["a"], [], pre="hy_v4")
    cases = [
        {"text": text, "pieces": splitter._split(text)}
        for text in SPLIT_TEXTS
    ]
    byte_to_unicode = tokenizer.bytes_to_unicode()
    tokens = [byte_to_unicode[b] for b in range(256)]
    tokens += ["123", "ab", "bc", "abcd"]
    encode_cases = []
    for pre in ENCODE_PRES:
        encode_tok = tokenizer.Tokenizer(tokens, ["b c"], pre=pre)
        for text in ENCODE_CORPUS_TEXTS:
            encode_cases.append({"pre": pre, "text": text, "ids": encode_tok.encode(text)})
    return {
        "header": {
            "generated_by": GENERATED_BY,
            "command": COMMAND,
            "basalt_commit": basalt_commit(),
        },
        "patterns": tokenizer.PRE_PATTERNS["hy_v4"],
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
        print(f"{OUT.name}: up to date ({len(SPLIT_TEXTS)} cases, {len(ENCODE_PRES) * len(ENCODE_CORPUS_TEXTS)} encode cases)")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(want, encoding="utf-8")
    print(f"wrote {OUT} ({len(SPLIT_TEXTS)} cases, {len(ENCODE_PRES) * len(ENCODE_CORPUS_TEXTS)} encode cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
