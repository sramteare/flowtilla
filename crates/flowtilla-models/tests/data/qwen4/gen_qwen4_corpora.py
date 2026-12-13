#!/usr/bin/env python3
"""Generate the Qwen4-35B-A3B tokenizer and chat-encoding corpora.

Calls the basalt-live Python reference (Tokenizer via serve.server.tokenizer_of,
serve.prompt.PromptText, serve.models.qwen4.Qwen4Template, Qwen4ChatEncoder,
tools/qwen4_golden.RENDER) to produce every expected value. Never re-implements
their logic and never stores the vocabulary in the repo (hashes only).

Run (the reference tree comes from the BASALT_REF environment variable, a
basalt-live checkout with its own .venv; there is no default path):
  BASALT/.venv/bin/python -I crates/flowtilla-models/tests/data/qwen4/gen_qwen4_corpora.py \
      --pack PACK [--out DIR] [--check]

--out DIR writes the four files into DIR (default: this script's directory);
--check compares the files in --out byte for byte instead of writing them.
`tokenizer/chat_template.jinja` is OPTIONAL: the sections read are the ones
the pack carries (the template only feeds the header's hashes and sizes).
"""

import argparse
import hashlib
import importlib.util
import json
import os
import random
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REL_SCRIPT = "crates/flowtilla-models/tests/data/qwen4/gen_qwen4_corpora.py"

# The sections the corpora are built from. `tokenizer/chat_template.jinja` is
# OPTIONAL: packs may carry no template (it only feeds the header's hashes
# and sizes); the sections actually read are the ones the pack carries.
SECTIONS = [
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/token_type.json",
    "tokenizer/tokenizer.json",
    "tokenizer/chat_template.jinja",
]

SOURCES = [
    "tools/model_file.py:277-320",
    "serve/server.py:351-366",
    "tools/tokenizer.py:103-160",
    "tools/tokenizer.py:180-200",
    "tools/tokenizer.py:237-345",
    "tools/tokenizer.py:365-370",
    "tools/tokenizer.py:425-435",
    "serve/prompt.py:30-96",
    "serve/models/qwen4.py:23-58",
    "serve/models/qwen4_encoding.py:44-104",
    "serve/models/qwen4_encoding.py:189-253",
    "tools/qwen4_golden.py:1-100",
]

SRC_ENCODE = "tools/tokenizer.py:337,365"
SRC_PLAIN_CUT = "serve/prompt.py:30-96,tools/tokenizer.py:294-341"
SRC_ENCODING = "serve/models/qwen4.py:35-58,serve/models/qwen4_encoding.py:189-253"

RNG_SEED = 20261207

# the round-trip corpus of tools/tokenizer.py:429-433, verbatim; the last entry is "x" * 5000
ROUND_TRIP = json.loads(
    r'''["", "Hello, world!", "  leading and trailing  ", "a\n\n\nb",'''
    r''' "def f(x):\n\treturn x  # comment\n", "\u4f60\u597d\uff0c\u4e16\u754c",'''
    r''' "\u0645\u0631\u062d\u0628\u0627", "\ud83d\ude00\ud83d\ude80\ud83c\uddfa\ud83c\uddf8",'''
    r''' "e\u0301\u0301 combining", "\u0000\u0001\u007f control",'''
    r''' "\u00a0non-breaking\u00a0space", "1234567890", "MixedCASE_and-dashes",'''
    r''' "\r\n\r\n", "\u2028\u2029"]'''
) + ["x" * 5000]

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


def json_line(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"


def jsonl_text(header, cases):
    return json_line({"header": header}) + "".join(json_line(c) for c in cases)


def err_str(exc):
    return "%s: %s" % (type(exc).__name__, exc)


def deep_copy(obj):
    return json.loads(json.dumps(obj))


NAME_CH = {"<": "less", ">": "greater", "|": "pipe", "/": "slash"}


def clean_name(text):
    out = "".join(NAME_CH[c] if c in NAME_CH else c for c in text)
    return re.sub(r"[^A-Za-z0-9]+", "_", out).strip("_")


def tokenizer_meta(gen):
    tok = gen.tok
    tjson = json.loads(gen.raw["tokenizer/tokenizer.json"].decode("utf-8"))
    parse_only, always = [], []
    for lit, i in sorted(tok.special_tokens.items(), key=lambda kv: kv[1]):
        entry = {"literal": lit, "id": i, "type": tok.token_types[i]}
        (parse_only if tok.token_types[i] == 3 else always).append(entry)
    return {
        "section_bytes": {os.path.basename(s): len(gen.raw[s]) for s in gen.sections},
        "vocab_size": len(tok.tokens),
        "n_merges": len(gen.raw["tokenizer/merges.txt"].decode("utf-8").split("\n")),
        "pre": tjson["pre"],
        "special_ids": tjson["special_ids"],
        "pre_pattern": tjson["pre_pattern"],
        "pre_pattern_source": tjson["pre_pattern_source"],
        "specials": {"parse_special_only": parse_only, "always": always},
    }, [e["literal"] for e in parse_only + always]


# ---------------------------------------------------------------- tokenizer_corpus

def build_tokenizer_corpus(gen):
    tok = gen.tok
    specials = gen.specials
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
            "parse_special": parse_special,
            "ids": ids,
            "round_trip": tok.decode(ids) == text,
        })

    def add_pair(name, text):
        add(name + "|ps0", text, False)
        add(name + "|ps1", text, True)

    for i, text in enumerate(ROUND_TRIP):
        add_pair("rt%02d" % i, text)

    for s in specials:
        tag = "sp_" + clean_name(s)
        add_pair(tag + "_alone", s)
        add_pair(tag + "_adjacent", s + s)
        add_pair(tag + "_inword", "ab" + s + "cd")
        add_pair(tag + "_broken_head", s[:-1])
        add_pair(tag + "_broken_tail", s[1:])
        add_pair(tag + "_spaces", "x " + s + " y")
        add_pair(tag + "_newlines", "x\n" + s + "\ny")
    for a, b in zip(specials, specials[1:]):
        add_pair("spm_" + clean_name(a) + "__" + clean_name(b), a + b)

    alt_texts = [
        "it's fine", "I'm here", "don't go", "we'll see", "they're here",
        "he'd left", "she's up", "what're you", "we've met", "let's go",
        "e\u0301x", "e\u0301\u0301y\u0301", "na\u00efve caf\u00e9",
        "3x4=12", "9", "100", "hello, world!!?? -- yes...",
        "a!!!\r\n", "a!!!\r\n\r\nb", "   \n\n  \ntext", "trailing \nmore",
        "a  \nb", " ", "  ", "a b", "  word",
    ]
    for i, text in enumerate(alt_texts):
        add_pair("alt%02d" % i, text)

    script_texts = [
        "\u4f60\u597d\u4e16\u754c",
        "\u3053\u3093\u306b\u3061\u306f\u4e16\u754c",
        "\ud55c\uae00 \ud14c\uc2a4\ud2b8",
        "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645",
        "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e",
        "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e42\u0e23\u0e07",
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

    rng = random.Random(RNG_SEED)
    letters = "abcdefghijklmnopqrstuvwxyz"
    add_pair("heap64", "a" * 64)
    add_pair("heap65", "a" * 65)
    add_pair("long_ab", "ab" * 3000)
    add_pair("long_rand2000", "".join(rng.choice(letters) for _ in range(2000)))

    alphabet = (
        ["a", "z", "Q", " ", "\n", "\r", "\t", ",", ".", "!", "?", "'", "-",
         "0", "9", "\u00e9", "\u00df", "\u4f60", "\u597d", "\u0645", "\u0928",
         "\u0e20", "\uac00", "\U0001f44d", "\U0001f3fd", "\u200d",
         "\ufeff", "\u200b", "\U0001f1f8\U0001f1ea"]
        + specials
    )
    for i in range(300):
        n = rng.randint(1, 80)
        add_pair("rnd%03d" % i, "".join(rng.choice(alphabet) for _ in range(n)))
    return cases


# ---------------------------------------------------------------- plain_cut_corpus

def build_plain_cut_corpus(gen):
    from serve.prompt import PromptText

    tok = gen.tok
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

    in_span = "ab" + IM_END + "cd"
    out_span = "ab" + IM_START + "cd"
    add("pc_special_inside", in_span, plain=[[0, 12]])
    add("pc_special_outside", out_span, plain=[[12, 14]])
    add("pc_special_edge_ends_in", in_span, plain=[[0, 7]])
    add("pc_special_edge_starts_in", in_span, plain=[[5, 14]])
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
                "\u0645", "\u0e20", "\uac00", "\U0001f44d", "\u200d", "\u200b",
                IM_START, IM_END]
    for i in range(150):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 60)))
        L = len(text)
        plain = [[rng.randint(0, L), rng.randint(0, L)] for _ in range(rng.randint(0, 3))]
        cuts = [rng.randint(0, L) for _ in range(rng.randint(0, 4))]
        add("pcr%03d" % i, text, plain, cuts)
    return cases


# ---------------------------------------------------------------- encoding_corpus

def build_encoding_corpus(gen):
    from serve.prompt import PromptText
    from serve.models.qwen4 import Qwen4Template
    from serve.models.qwen4_encoding import Qwen4ChatEncoder

    spec = importlib.util.spec_from_file_location(
        "qwen4_golden_ref", os.path.join(gen.basalt, "tools", "qwen4_golden.py"))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load qwen4_golden.py")
    golden = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(golden)     # module level only: main() is guarded

    tpl = Qwen4Template()
    encoder = Qwen4ChatEncoder()
    cases = []
    seen = set()

    def add(name, messages, tools, kwargs):
        assert name not in seen, name
        seen.add(name)
        case = {"name": name, "source": SRC_ENCODING,
                "messages": deep_copy(messages), "tools": deep_copy(tools),
                "kwargs": dict(kwargs)}
        try:
            segments = encoder.encode(deep_copy(messages), deep_copy(tools), **kwargs)
            prompt, plain, cuts = tpl.render_spans(deep_copy(messages),
                                                   deep_copy(tools), **kwargs)
            pt = PromptText(gen.tok, prompt, plain=plain, cuts=cuts)
            case["segments"] = [[s.text, s.allow_special, s.tag] for s in segments]
            case["prompt"] = prompt
            case["plain"] = [list(p) for p in plain]
            case["cuts"] = list(cuts)
            case["plain_bytes"] = [list(x) for x in pt.byte_spans()]
            case["cuts_bytes"] = list(pt.byte_cuts())
            case["header_words"] = pt.header_words()
            case["ids"] = pt.ids()
        except Exception as exc:
            for k in ("segments", "prompt", "plain", "cuts", "plain_bytes",
                      "cuts_bytes", "header_words", "ids"):
                case.pop(k, None)
            case["error"] = err_str(exc)
        cases.append(case)

    for i, (name, request, ref_kwargs, gen_prompt) in enumerate(golden.RENDER):
        kwargs = dict(ref_kwargs)
        kwargs["add_generation_prompt"] = gen_prompt
        add("g%02d_%s" % (i, clean_name(name)), request["messages"],
            request.get("tools"), kwargs)

    one_user = next(r["messages"] for (_n, r, _k, _g) in golden.RENDER
                    if len(r["messages"]) == 1 and r["messages"][0]["role"] == "user")
    n = 0
    for effort in (None, "off", "low", "high", "xhigh"):
        for thinking in (None, False, True):
            add("xx%02d" % n, one_user, None,
                {"add_generation_prompt": True, "reasoning_effort": effort,
                 "enable_thinking": thinking})
            n += 1

    multi = next(r["messages"] for (_n, r, _k, _g) in golden.RENDER
                 if len(r["messages"]) > 2)
    add("preserve_thinking_false", multi, None,
        {"add_generation_prompt": True, "preserve_thinking": False})

    args_json_string = golden.call("c1", "get_weather", json.dumps("hello"))
    args_not_json = golden.call("c1", "get_weather", "not json {{")
    add("tool_args_json_string",
        [dict(golden.USER),
         {"role": "assistant", "content": "", "tool_calls": [args_json_string]},
         {"role": "tool", "tool_call_id": "c1", "content": "ok"}],
        [golden.WEATHER], {"add_generation_prompt": True})
    add("tool_args_not_json",
        [dict(golden.USER),
         {"role": "assistant", "content": "", "tool_calls": [args_not_json]},
         {"role": "tool", "tool_call_id": "c1", "content": "ok"}],
        [golden.WEATHER], {"add_generation_prompt": True})
    add("tool_id_unmatched",
        [dict(golden.USER),
         {"role": "assistant", "content": "",
          "tool_calls": [golden.call("c1", "get_weather", {"city": "Paris"})]},
         {"role": "tool", "tool_call_id": "zz", "content": "ok"}],
        [golden.WEATHER], {"add_generation_prompt": True})
    add("role_unsupported", [{"role": "wizard", "content": "hi"}], None,
        {"add_generation_prompt": True})
    add("messages_empty", [], None, {"add_generation_prompt": True})
    return cases


# ---------------------------------------------------------------- main

class Gen:
    def __init__(self, basalt, pack, raw, sections, tok, specials):
        self.basalt = basalt
        self.pack = pack
        self.raw = raw
        self.sections = sections
        self.tok = tok
        self.specials = specials
        self.commit = subprocess.run(
            ["git", "-C", basalt, "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True).stdout.strip()

    def header(self):
        return {
            "generated_by": REL_SCRIPT,
            # Frozen: the committed goldens carry this exact string, and the
            # first pack's jsonl files must stay byte-identical; the current
            # invocation is documented in the README instead.
            "command": "BASALT/.venv/bin/python -I " + REL_SCRIPT + " --basalt BASALT --pack PACK",
            "basalt_commit": self.commit,
            "pack": os.path.basename(self.pack),
            "tokenizer_sha256": {os.path.basename(s): hashlib.sha256(self.raw[s]).hexdigest()
                                 for s in self.sections},
            "sources": SOURCES,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    basalt = os.environ.get("BASALT_REF")
    if not basalt:
        sys.exit("BASALT_REF is not set: point it at the basalt-live checkout")

    sys.path.insert(0, basalt)
    sys.path.insert(0, os.path.join(basalt, "tools"))
    from tools.model_file import ModelFile
    from serve.server import tokenizer_of

    mf = ModelFile(args.pack)
    sections = [s for s in SECTIONS if s in mf.sections]
    raw = {s: mf.read(s) for s in sections}
    tok = tokenizer_of({os.path.basename(s): raw[s] for s in sections})

    meta_fields, specials = tokenizer_meta(Gen(basalt, args.pack, raw, sections, tok, []))
    gen = Gen(basalt, args.pack, raw, sections, tok, specials)
    meta = dict(gen.header())
    meta.update(meta_fields)

    tok_cases = build_tokenizer_corpus(gen)
    pc_cases = build_plain_cut_corpus(gen)
    enc_cases = build_encoding_corpus(gen)
    meta["counts"] = {
        "tokenizer_corpus": len(tok_cases),
        "plain_cut_corpus": len(pc_cases),
        "encoding_corpus": len(enc_cases),
    }

    outputs = {
        "tokenizer_meta.json": json.dumps(meta, ensure_ascii=False, indent=1) + "\n",
        "tokenizer_corpus.jsonl": jsonl_text(gen.header(), tok_cases),
        "plain_cut_corpus.jsonl": jsonl_text(gen.header(), pc_cases),
        "encoding_corpus.jsonl": jsonl_text(gen.header(), enc_cases),
    }

    out = args.out
    if args.check:
        bad = False
        for fn, want in outputs.items():
            try:
                with open(os.path.join(out, fn), "rb") as fh:
                    got = fh.read()
            except OSError:
                got = None
            if got != want.encode("utf-8"):
                bad = True
                print("DIFFERS: " + fn)
        if bad:
            sys.exit(1)
        print("check ok: all files match")
        return

    os.makedirs(out, exist_ok=True)
    for fn, text in outputs.items():
        path = os.path.join(out, fn)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        print("%s: %d bytes" % (fn, os.path.getsize(path)))
    for fn in ("tokenizer_corpus.jsonl", "plain_cut_corpus.jsonl", "encoding_corpus.jsonl"):
        with open(os.path.join(out, fn), encoding="utf-8") as fh:
            print("%s: %d cases" % (fn, sum(1 for _ in fh) - 1))


if __name__ == "__main__":
    main()
