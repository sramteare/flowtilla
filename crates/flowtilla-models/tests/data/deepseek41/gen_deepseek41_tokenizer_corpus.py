#!/usr/bin/env python3
"""Generate the DeepSeek-V4.1 (`pre = "joyai-llm"`) tokenizer parity corpora.

Calls the basalt-live Python reference (Tokenizer via serve.server.tokenizer_of
on the pack, serve.prompt.PromptText) to produce every expected id. The pack's
`tokenizer/tokenizer.json` must name pre "joyai-llm": the three JOYAI_PATTERNS
regexes applied IN TURN, each one splitting only the pieces the previous left
(basalt @ 0db0a4faa tools/tokenizer.py 47-53,79) - digit runs of up to three,
then CJK/hiragana/kana runs, then the letter/punctuation/whitespace regex -
with ignore_merges OFF (tools/tokenizer.py:82-84,124), so a whole-vocabulary
piece still goes through the ranked merges. Unlike the MF1b qwen35 corpus this
one has no neighbouring pre to compare against, so instead of ids alone every
case ALSO records Python's own `Tokenizer._split` pieces of the text: step (b)
of the port compares the SPLIT itself, not only the ids. Never re-implements
the tokenizer logic and never stores the vocabulary, the merges or any pack
section in the repo (hashes only; the text, pieces and id cases only).

Run:
  BASALT/.venv/bin/python -I crates/flowtilla-models/tests/data/deepseek41/gen_deepseek41_tokenizer_corpus.py \
      --basalt BASALT --pack PACK [--check]
"""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REL_SCRIPT = "crates/flowtilla-models/tests/data/deepseek41/gen_deepseek41_tokenizer_corpus.py"

SECTIONS = [
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/token_type.json",
    "tokenizer/tokenizer.json",
]

SOURCES = [
    "tools/model_file.py:277-320",
    "serve/server.py:351-366",
    "tools/tokenizer.py:47-53",
    "tools/tokenizer.py:79",
    "tools/tokenizer.py:82-84,124",
    "tools/tokenizer.py:237-254",
    "tools/tokenizer.py:256-281",
    "tools/tokenizer.py:294-341",
    "tools/tokenizer.py:365-366",
    "serve/prompt.py:30-96",
]

# the case's expected values: the three-regex _split (237-254), encode through
# it (294-341) and decode (365-366).
SRC_ENCODE = "tools/tokenizer.py:237-254,294-341,365-366"
SRC_PLAIN_CUT = "serve/prompt.py:30-96,tools/tokenizer.py:294-341"

RNG_SEED = 20261210

# the round-trip corpus of tools/tokenizer.py:429-433, verbatim; the last entry is "x" * 5000
ROUND_TRIP = json.loads(
    r'''["", "Hello, world!", "  leading and trailing  ", "a\n\n\nb",'''
    r''' "def f(x):\n\treturn x  # comment\n", "\u4f60\u597d\uff0c\u4e16\u754c",'''
    r''' "\u0645\u0631\u062d\u0628\u0627", "\ud83d\ude00\ud83d\ude80\ud83c\uddfa\ud83c\uddf8",'''
    r''' "e\u0301\u0301 combining", "\u0000\u0001\u007f control",'''
    r''' "\u00a0non-breaking\u00a0space", "1234567890", "MixedCASE_and-dashes",'''
    r''' "\r\n\r\n", "\u2028\u2029"]'''
) + ["x" * 5000]


def json_line(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"


def jsonl_text(header, cases):
    return json_line({"header": header}) + "".join(json_line(c) for c in cases)


def err_str(exc):
    return "%s: %s" % (type(exc).__name__, exc)


def literals_from(tok):
    """The pack's lowest-id CONTROL literals, sorted by id: (begin, end) for the
    plain-cut cases and the trio also used in the random alphabets. DeepSeek's
    specials spell their pipes as U+FF5C and their spaces as U+2581."""
    trio = [lit for lit, _ in sorted(tok.special_tokens.items(), key=lambda kv: kv[1])[:3]]
    assert all(tok.token_types[tok.special_tokens[lit]] == 3 for lit in trio), trio
    return trio[:2], trio


def tokenizer_meta(gen):
    tjson = json.loads(gen.raw["tokenizer/tokenizer.json"].decode("utf-8"))
    if tjson.get("pre", "qwen35") != "joyai-llm":
        # The whole corpus pins the joyai-llm three-regex split; a pack naming
        # another pre is not the thing this port step covers.
        raise SystemExit("pack tokenizer.json names pre %r, expected 'joyai-llm': STOP"
                         % tjson.get("pre"))
    return {"pre": tjson["pre"]}


# ---------------------------------------------------------------- tokenizer_corpus

def build_tokenizer_corpus(gen):
    tok = gen.tok
    cases = []
    seen = set()

    def add(name, text, parse_special):
        assert name not in seen, name
        seen.add(name)
        ids = tok.encode(text, parse_special=parse_special)
        cases.append({
            "name": name,
            "source": SRC_ENCODE,
            "text": text,
            "pieces": tok._split(text),
            "parse_special": parse_special,
            "ids": ids,
            "round_trip": tok.decode(ids) == text,
        })

    def add_pair(name, text):
        add(name + "|ps0", text, False)
        add(name + "|ps1", text, True)

    for i, text in enumerate(ROUND_TRIP):
        add_pair("rt%02d" % i, text)

    # neither regex 1 nor regex 2 matches anywhere in these texts: no digit
    # (\p{N}) at all, no CJK (U+4E00-U+9FA5), hiragana (U+3040-U+309F) or
    # katakana (U+30A0-U+30FF) - regex 3 alone splits them.
    miss_texts = [
        "letters, commas and punctuation only - no digits, no CJK, no kana",
        "\u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac \u0422\u0435\u043a\u0441\u0442 "
        "\u05e2\u05d1\u05e8\u05d9\u05ea \u0639\u0631\u0628\u064a",
        "!!! ??? --- ... *** &&& @#$%",
        "\n\t \u00a0 whitespace, tabs and NBSP only\n",
        "e\u0301\u0302\u0303 accents and \u00df ligatures, \u2013 dashes",
    ]
    for i, text in enumerate(miss_texts):
        add_pair("ms%02d" % i, text)

    # digit runs: regex 1 takes \p{N}{1,3} greedily, so the 7-run splits 3+3+1
    # and the 4-run 3+1.
    digit_texts = [
        "1", "12", "123", "1234", "1234567", "9876543", "12345678901", "0",
        "12,345.678", "abc1234567def",
    ]
    for i, text in enumerate(digit_texts):
        add_pair("dg%02d" % i, text)

    # the spec's mixed-script example and friends: CJK, hiragana, katakana,
    # Latin, punctuation and symbols in one line.
    mixed_texts = [
        "\u4ef7\u683c\u662f1234567\u5186\uff01Hello, \u4e16\u754c\u2026",
        "\u3053\u3093\u306b\u3061\u306f\u4e16\u754c 1234567 hello! \u4f60\u597d",
        "\u30ab\u30bf\u30ab\u30ca\u3068\u3072\u3089\u304c\u306aAbc123!?,\u6f22\u5b57",
        "\u4fa1\u683cprice\u4fa1\u984d2026\u5e743\u67084\u65e5",
        "Mixed CJK\u6f22\u5b57kana\u304b\u306adigits 9876543 punct!@#$%^",
    ]
    for i, text in enumerate(mixed_texts):
        add_pair("mx%02d" % i, text)

    ws_texts = [
        "\n", "\n\n\n", "\r\n\r\n", " ", "  ", "   ", "\t\t", " \n \n ",
        "a  b   c", "a  \nb", "a b", "  word", "line1\nline2\n\n\nline3",
        "trailing \nmore", "space \u00a0 nl\nend",
    ]
    for i, text in enumerate(ws_texts):
        add_pair("ws%02d" % i, text)

    emoji_texts = [
        "\U0001f600\U0001f680\U0001f1fa\U0001f1f8",
        "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466 "
        "\U0001f44b\U0001f3fd \u2764\ufe0f",
        "\U0001f1f8\U0001f1f8\U0001f1ef\U0001f1f5 flags",
        "\U0001f600\U0001f600 \U0001f525abc",
    ]
    for i, text in enumerate(emoji_texts):
        add_pair("em%02d" % i, text)

    comb_texts = [
        "e\u0301\u0301 combining",
        "\u00e9\u0302\u0301\u0177",
        "nai\u0308ve cafe\u0301",
        "a\u0301\u0302\u0303b",
        "\u0301abc",
        "\u0e01\u0e48\u0e01\u0e49 thai",
    ]
    for i, text in enumerate(comb_texts):
        add_pair("cb%02d" % i, text)

    script_texts = [
        "\u4f60\u597d\u4e16\u754c",
        "\u3053\u3093\u306b\u3061\u306f\u4e16\u754c",
        "\ud55c\uae00 \ud14c\uc2a4\ud2b8",
        "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645",
        "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e",
        "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e04\u0e23\u0e31\u0e1a",
        "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466 \U0001f44b\U0001f3fd \u2764\ufe0f",
        "\U0001f1f8\U0001f1f8\U0001f1ef\U0001f1f5 flags",
        "\ufeffbom",
        "a\u200bb",
    ]
    for i, text in enumerate(script_texts):
        add_pair("scr%02d" % i, text)

    code_texts = [
        "def f(x):\n    return x + 1  # add\n",
        "fn main() {\n    println!(\"hi\");\n}\n",
        "{\"a\": [1, 2.5], \"b\": null, \"c\": \"x\\ny\"}",
    ]
    for i, text in enumerate(code_texts):
        add_pair("code%d" % i, text)

    alt_texts = [
        "it's fine", "I'm here", "don't go", "we'll see", "they're here",
        "he'd left", "she's up", "what're you", "we've met", "let's go",
        "\u00e9x", "\u00e9\u0302\u0301\u0177", "na\u00efve caf\u00e9",
        "3x4=12", "9", "100", "hello, world!!?? -- yes...",
        "a!!!\r\n", "a!!!\r\n\r\nb", "   \n\n  \ntext", "trailing \nmore",
        "a  \nb", " ", "  ", "a b", "  word",
    ]
    for i, text in enumerate(alt_texts):
        add_pair("alt%02d" % i, text)

    rng = random.Random(RNG_SEED)
    letters = "abcdefghijklmnopqrstuvwxyz"
    add_pair("heap64", "a" * 64)
    add_pair("heap65", "a" * 65)
    add_pair("long_ab", "ab" * 3000)
    add_pair("long_rand2000", "".join(rng.choice(letters) for _ in range(2000)))

    alphabet = (
        ["a", "z", "Q", " ", "\n", "\r", "\t", ",", ".", "!", "?", "'", "-",
         "0", "5", "9", "\u00e9", "\u00df", "\u4f60", "\u597d", "\u3042",
         "\u304b", "\u30a2", "\uff5c", "\u2581", "\u2026", "\u00a0", "\u0301",
         "\U0001f44d", "\U0001f3fd", "\u200d", "\ufeff", "\u200b"]
        + gen.literals3
    )
    for i in range(300):
        n = rng.randint(1, 80)
        add_pair("rnd%03d" % i, "".join(rng.choice(alphabet) for _ in range(n)))
    return cases


# ---------------------------------------------------------------- plain_cut_corpus

def build_plain_cut_corpus(gen):
    from serve.prompt import PromptText

    tok = gen.tok
    begin, end = gen.literals
    cases = []
    seen = set()

    def add(name, text, plain=None, cuts=None):
        assert name not in seen, name
        seen.add(name)
        case = {"name": name, "source": SRC_PLAIN_CUT, "text": text}
        if plain is not None:
            case["plain"] = [list(p) for p in plain]
        if cuts is not None:
            case["cuts"] = list(cuts)
        try:
            pt = PromptText(tok, text, plain=plain if plain is not None else [],
                            cuts=cuts if cuts is not None else [])
            case["plain_bytes"] = [list(x) for x in pt.byte_spans()]
            case["cuts_bytes"] = list(pt.byte_cuts())
            case["header_words"] = pt.header_words()
            case["ids"] = pt.ids()
        except Exception as exc:
            for k in ("plain_bytes", "cuts_bytes", "header_words", "ids"):
                case.pop(k, None)
            case["error"] = err_str(exc)
        cases.append(case)

    # the same shapes as MF1b's pc_special_* cases, the spans computed from the
    # literals' own lengths (DeepSeek's CONTROL literals are longer than Qwen's):
    # the whole literal inside a plain span, a span past it, and a span ending
    # / starting inside it.
    in_span = "ab" + end + "cd"
    out_span = "ab" + begin + "cd"
    le, lb = len(end), len(begin)
    add("pc_special_inside", in_span, plain=[[0, 2 + le]])
    add("pc_special_outside", out_span, plain=[[2 + lb, 4 + lb]])
    add("pc_special_edge_ends_in", in_span, plain=[[0, 2 + le // 2]])
    add("pc_special_edge_starts_in", in_span, plain=[[2 + le // 2, 4 + le]])
    add("pc_spans_overlap", "hello world again", plain=[[0, 7], [4, 12]])
    add("pc_spans_adjacent", "hello world", plain=[[0, 5], [6, 11]])
    add("pc_spans_unsorted", "hello world", plain=[[6, 11], [0, 5]])
    add("pc_span_empty", "hello", plain=[[2, 2]])
    add("pc_cut_in_word", "hello world", cuts=[3])
    add("pc_cut_zero", "hello", cuts=[0])
    add("pc_cut_len", "hello", cuts=[5])
    add("pc_cuts_repeated", "hello world", cuts=[3, 3])
    add("pc_cuts_unsorted", "hello world", cuts=[8, 2])
    add("pc_multibyte_spans", "\u00e9moji \u4f60\u597d tail", plain=[[1, 3], [7, 9]])
    add("pc_multibyte_cuts", "\u00e9moji \u4f60\u597d tail", cuts=[1, 7])
    add("pc_span_negative", "hello", plain=[[-2, 3]])
    add("pc_span_past_end", "hello", plain=[[2, 99]])
    add("pc_cut_negative", "hello world", cuts=[-2])
    add("pc_cut_past_end", "hello world", cuts=[99])
    add("pc_none", "plain text check")

    rng = random.Random(RNG_SEED)
    alphabet = ["a", "z", " ", "\n", "\r", ",", "'", "0", "\u00e9", "\u4f60",
                "\u3042", "\u30a2", "\U0001f44d", "\u200d", "\u200b", "\u00a0",
                "\u0301", begin, end]
    for i in range(150):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 60)))
        L = len(text)
        plain = [[rng.randint(0, L), rng.randint(0, L)] for _ in range(rng.randint(0, 3))]
        cuts = [rng.randint(0, L) for _ in range(rng.randint(0, 4))]
        add("pcr%03d" % i, text, plain, cuts)
    return cases


# ---------------------------------------------------------------- main

class Gen:
    def __init__(self, basalt, pack, raw, tok, literals, literals3):
        self.basalt = basalt
        self.pack = pack
        self.raw = raw
        self.tok = tok          # the pack's own tokenizer (pre "joyai-llm")
        self.literals = literals      # its two lowest-id CONTROL literals
        self.literals3 = literals3    # its three lowest-id CONTROL literals
        self.commit = subprocess.run(
            ["git", "-C", basalt, "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True).stdout.strip()

    def header(self):
        return {
            "generated_by": REL_SCRIPT,
            "command": "BASALT/.venv/bin/python -I " + REL_SCRIPT + " --basalt BASALT --pack PACK",
            "basalt_commit": self.commit,
            "pack": os.path.basename(self.pack),
            "tokenizer_sha256": {os.path.basename(s): hashlib.sha256(self.raw[s]).hexdigest()
                                 for s in SECTIONS},
            "sources": SOURCES,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basalt", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, args.basalt)
    sys.path.insert(0, os.path.join(args.basalt, "tools"))
    from tools.model_file import ModelFile
    from serve.server import tokenizer_of

    mf = ModelFile(args.pack)
    raw = {s: mf.read(s) for s in SECTIONS}
    tok = tokenizer_of({os.path.basename(s): raw[s] for s in SECTIONS})

    meta_fields = tokenizer_meta(Gen(args.basalt, args.pack, raw, tok, (), ()))
    literals, literals3 = literals_from(tok)
    gen = Gen(args.basalt, args.pack, raw, tok, literals, literals3)
    meta = dict(gen.header())
    meta.update(meta_fields)

    outputs = {
        "tokenizer_meta.json": json.dumps(meta, ensure_ascii=False, indent=1) + "\n",
        "tokenizer_corpus.jsonl": jsonl_text(gen.header(), build_tokenizer_corpus(gen)),
        "plain_cut_corpus.jsonl": jsonl_text(gen.header(), build_plain_cut_corpus(gen)),
    }

    if args.check:
        bad = False
        for fn, want in outputs.items():
            with open(os.path.join(HERE, fn), "rb") as fh:
                if fh.read() != want.encode("utf-8"):
                    bad = True
                    print("DIFFERS: " + fn)
        if bad:
            sys.exit(1)
        print("check ok: all files match")
        return

    for fn, text in outputs.items():
        with open(os.path.join(HERE, fn), "w", encoding="utf-8") as fh:
            fh.write(text)
        print("%s: %d bytes" % (fn, os.path.getsize(os.path.join(HERE, fn))))
    for fn in ("tokenizer_corpus.jsonl", "plain_cut_corpus.jsonl"):
        with open(os.path.join(HERE, fn), encoding="utf-8") as fh:
            print("%s: %d cases" % (fn, sum(1 for _ in fh) - 1))


if __name__ == "__main__":
    main()
