"""Golden fixtures for the SentencePiece path of the Python tokenizer (pre "gemma4").

Synthetic vocabularies only (no Gemma 4 pack exists here): byte-fallback tokens <0xNN> (type 6), control (3) and
user-defined (4) literals, one-character entries and merges. Each vocabulary is written as the four tokenizer
section texts a pack carries and loaded with serve.server.tokenizer_of, as the router does.

    $BASALT_REF/.venv/bin/python -I tools/spm_tokenizer_fixtures.py
    $BASALT_REF/.venv/bin/python -I tools/spm_tokenizer_fixtures.py --check
"""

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

REFERENCE = "BASALT_REF"
ROOT = Path(os.environ[REFERENCE])
TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from serve.server import tokenizer_of
import serve.models.gemma4 as G4
import tokenizer as ST
sys.path.insert(0, str(TOOLS_DIR))
from mistral5_tokenizer_fixtures import dumps

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-models/tests/data/gemma4/spm_corpus.json"
GENERATED_BY = "tools/spm_tokenizer_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/spm_tokenizer_fixtures.py"


def basalt_commit() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def spell(text: str) -> str:
    return "".join(ST.BYTE_TO_UNICODE[b] for b in text.encode("utf-8"))


def byte_tokens():
    return [f"<0x{b:02X}>" for b in range(256)], [6] * 256


def sections(tokens, merges, types, pre="gemma4") -> dict:
    return {
        "vocab.json": json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False),
        "merges.txt": "\n".join(merges),
        "token_type.json": json.dumps(types),
        "tokenizer.json": json.dumps({"model": "gpt2", "pre": pre}, ensure_ascii=False),
    }


def load(secs: dict):
    return tokenizer_of({k: v.encode("utf-8") for k, v in secs.items()})


def basalt_test_vocab():
    tokens = ["<pad>", "<|turn>"] + byte_tokens()[0]
    types = [3, 3] + byte_tokens()[1]
    for t in (" ", "a", "b", "é", "ab", " a", " ab"):
        tokens.append(spell(t))
        types.append(1)
    merges = [f"{spell(' ')} {spell('a')}", f"{spell(' a')} {spell('b')}", f"{spell('a')} {spell('b')}"]
    return tokens, merges, types


def pack_vocab():
    tokens = ["<pad>", "<eos>", "<bos>", "<|turn>", "<turn|>", "<|tool_response>", "<mask>"]
    types = [3, 3, 3, 3, 3, 3, 4]
    bt, bty = byte_tokens()
    tokens += bt
    types += bty
    singles = [" ", "a", "b", "c", "d", "e", "\n", "é", "中", "\u2581"]  # one-character entries, type 1
    for t in singles:
        tokens.append(spell(t))
        types.append(1)
    tokens.append(spell("z")); types.append(5)        # a one-character entry of type 5 (UNUSED): still a start symbol
    tokens.append(spell("q")); types.append(3)        # a one-character CONTROL entry: never a start symbol
    for t in ("ab", "bc", " a", " ab", "de"):
        tokens.append(spell(t))
        types.append(1)
    tokens.append(spell("y")); types.append(2)          # a one-character entry of type 2 (UNKNOWN): still a start symbol
    tokens.append("\u00fc"); types.append(1)            # "ü" NOT spelled in the byte alphabet: byte 0xFC alone is no character, never a start symbol
    tokens.append("a<0xC3>"); types.append(1)           # the join of a character and a byte-fallback symbol
    tokens.append("<0xC3><0xA4>"); types.append(1)      # the join of two byte-fallback symbols ("ä")
    merges = [
        f"{spell('b')} {spell('c')}",
        f"{spell('a')} {spell('b')}",
        f"{spell(' ')} {spell('a')}",
        f"{spell(' a')} {spell('b')}",
        f"{spell('d')} {spell('e')}",
        f"{spell('c')} {spell('d')}",
        "a <0xC3>",
        "<0xC3> <0xA4>",
    ]
    return tokens, merges, types


def dup_bytes_vocab():
    """The pack vocabulary plus a second type-6 token for byte 0x41: the later one wins for encoding."""
    tokens, merges, types = pack_vocab()
    tokens = tokens + ["<0x41dup>"]
    types = types + [6]
    return tokens, merges, types


def refused_vocabs():
    result = []

    tokens, merges, types = pack_vocab()
    tokens = tokens.copy()
    merges = merges.copy()
    types = types.copy()
    types[tokens.index("<0xFF>")] = 1
    result.append(("no_byte_fallback_for_0xff", tokens, merges, types))

    tokens, merges, types = pack_vocab()
    tokens = tokens.copy()
    merges = merges.copy()
    types = types.copy()
    tokens[tokens.index("<0x41>")] = "<0xZZ>"
    result.append(("bad_byte_token_spelling", tokens, merges, types))

    tokens, merges, types = pack_vocab()
    tokens = tokens.copy()
    merges = merges.copy()
    types = types.copy()
    types.pop()
    result.append(("types_shorter_than_tokens", tokens, merges, types))

    tokens, merges, types = pack_vocab()
    tokens = tokens.copy()
    merges = merges.copy()
    types = types.copy()
    types.append(6)
    result.append(("types_beyond_tokens", tokens, merges, types))

    return result


BASALT_TEST_CASES = list(dict.fromkeys([
    (" ab", False),
    ("aé ab", False),
    ("▁ab", False),
    (" ab", False),
    ("ü", False),
    ("a ü ab", False),
    ("ab<|turn>ab", True),
    ("ab<|turn>ab", False),
]))

PACK_CASES = [
    ("abc", False),                  # merge ranks decide: "b c" (rank 0) before "a b" (rank 1)
    ("ab c", False),
    (" a", False),
    ("a ", False),
    ("  a  ", False),
    ("a   b", False),
    (" ab ab", False),
    ("", False),
    ("\u2581a\u2581b", False),
    ("\u2581", False),
    ("a\u2581\u2581b", False),
    ("a\nb", False),
    ("a\tb", False),
    ("\n\n", False),
    ("é中", False),
    ("ü", False),
    ("Ünïcödé", False),
    ("\U0001F600", False),
    ("a\U0001F600b", False),
    ("de cde", False),
    ("z", False),
    ("zq", False),
    ("q", True),
    ("ab<|turn>ab", True),
    ("ab<|turn>ab", False),
    ("<mask>ab", False),
    ("<eos>", True),
    ("<eos>", False),
    ("<|turn>a b<turn|>", True),
    ("ab " * 40, False),             # over 64 start symbols: the heap merge path
    ("abcde" * 20, False),
    ("y", False),
    ("aü", False),                  # "a <0xC3>" merges a character with a byte-fallback symbol
    ("ä", False),                   # "<0xC3> <0xA4>" merges two byte-fallback symbols
    ("bä ü", False),
    ("ab" * 32, False),             # exactly 64 start symbols: the short merge path
    ("ab" * 32 + "a", False),       # 65 start symbols: the heap merge path
    ("cd", False),                   # Python raises: the join "cd" is outside the vocabulary
]

DUP_CASES = [("A", False), ("BAB", False)]

DECODE_IDS = [
    ("pack", ["<0xC3>"]),
    ("pack", ["<0xC3>", "<0xBC>"]),
    ("pack", ["<0xF0>", "<0x9F>", "<0x98>", "<0x80>"]),
    ("pack", ["<eos>"]),
    ("pack", ["<mask>"]),
    ("pack", [spell("\u2581")]),
    ("pack", [spell("a"), "<0x20>", spell("é")]),
    ("pack", ["<0xBC>", spell("a")]),
    ("pack", [spell("y")]),
    ("pack", ["\u00fc"]),
    ("pack", ["a<0xC3>", "<0xBC>"]),
    ("pack", ["<0xC3><0xA4>"]),
    ("dup_bytes", ["<0x41>"]),
    ("dup_bytes", ["<0x41dup>"]),
]


CUT_CASES = [
    ("aé ab", False, [2], []),
    ("ab ab", False, [1, 3], []),
    ("é中ab", False, [1], []),
    ("ab<|turn>ab", True, [], [[2, 9]]),    # the literal inside a plain span stays ordinary text
    ("ab<|turn>ab", True, [1, 10], []),
    ("ab" * 40, False, [33], []),
]


def corpus() -> dict:
    vocabs = {"basalt_test": basalt_test_vocab(), "pack": pack_vocab(), "dup_bytes": dup_bytes_vocab()}
    out_vocabs = {}
    toks = {}
    for name, (tokens, merges, types) in vocabs.items():
        secs = sections(tokens, merges, types)
        tk = load(secs)
        assert tk.sentencepiece and tk.pre == "gemma4"
        out_vocabs[name] = {"sections": secs}
        toks[name] = tk

    encode_cases = []
    for vname, cases in (("basalt_test", BASALT_TEST_CASES), ("pack", PACK_CASES), ("dup_bytes", DUP_CASES)):
        tk = toks[vname]
        for text, ps in cases:
            row = {"vocab": vname, "text": text, "parse_special": ps}
            try:
                ids = tk.encode(text, parse_special=ps)
            except Exception as exc:          # the recorded refusal
                row["error"] = type(exc).__name__
            else:
                row["ids"] = ids
                row["tokens"] = [tk.tokens[i] for i in ids]
                row["decoded"] = tk.decode(ids)
            encode_cases.append(row)

    decode_cases = []
    for vname, names in DECODE_IDS:
        tk = toks[vname]
        ids = [tk.ids[n] for n in names]
        decode_cases.append({"vocab": vname, "ids": ids, "text": tk.decode(ids)})

    cut_cases = []
    for text, ps, cuts, plain in CUT_CASES:
        tk = toks["pack"]
        ids = tk.encode(text, parse_special=ps, plain=[tuple(p) for p in plain], cuts=cuts)
        cut_cases.append({"vocab": "pack", "text": text, "parse_special": ps, "cuts": cuts, "plain": plain, "ids": ids})

    refusals = []
    for name, tokens, merges, types in refused_vocabs():
        secs = sections(tokens, merges, types)
        try:
            load(secs)
        except Exception as exc:
            refusals.append({"name": name, "sections": secs, "error": type(exc).__name__})
        else:
            raise AssertionError(f"{name}: Python accepted it")

    stop_texts = list(G4.Gemma4.stop_texts)
    kit = {
        "vocab": "pack",
        "stop_texts": stop_texts,
        "stop_ids": [i for t in stop_texts for i in toks["pack"].encode(t, parse_special=True)],
    }
    return {
        "header": {
            "generated_by": GENERATED_BY,
            "command": COMMAND,
            "basalt_commit": basalt_commit(),
        },
        "vocabularies": out_vocabs,
        "encode_cases": encode_cases,
        "decode_cases": decode_cases,
        "cut_cases": cut_cases,
        "refusals": refusals,
        "kit": kit,
    }


def main() -> int:
    want = dumps(corpus())
    data = json.loads(want)
    n_enc = len(data["encode_cases"])
    n_dec = len(data["decode_cases"])
    n_cut = len(data["cut_cases"])
    n_ref = len(data["refusals"])
    if "--check" in sys.argv[1:]:
        have = OUT.read_text(encoding="utf-8") if OUT.exists() else None
        if have != want:
            print(f"{OUT.name}: not up to date with the reference; regenerate it", file=sys.stderr)
            return 1
        print(f"{OUT.name}: up to date ({n_enc} encode cases, {n_dec} decode cases, {n_cut} cut cases, {n_ref} refusals)")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(want, encoding="utf-8")
    print(f"wrote {OUT} ({n_enc} encode cases, {n_dec} decode cases, {n_cut} cut cases, {n_ref} refusals)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
