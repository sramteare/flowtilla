#!/usr/bin/env python3
"""Record the incremental-detokenizer corpus for `flowtilla-engine`'s `shaping::detok`.

The LA7 run 5 ports BASALT's `Detokenizer` of serve/util/text.py (T52-84):
the incremental path (token bytes through CPython's incremental UTF-8 decoder
with errors="replace"), the re-decode path (`ByteTokenizer`, T36-40) and the
mark flush. This script RECORDS the corpus from the REAL Python objects; the
generator never re-implements them.

Three kinds of session are recorded:

- utf8 sessions (about 300, one fixed RNG seed): byte streams built from a
  pool - valid ASCII, 2/3/4-byte characters, every invalid class (overlongs
  C0/C1 and E0/F0 80.., surrogates ED A0.., past U+10FFFF F4 90../F5..FF,
  stray continuation bytes, truncated sequences) and random bytes - chunked
  at random BYTE positions, mid-character included. Each chunk goes through
  one `codecs.getincrementaldecoder("utf-8")(errors="replace")`; every
  decode's output and `getstate()[0] != b""` after it are recorded, then the
  stream ends with the `decode(b"", final=True)` call (recorded like a
  chunk).
- redecode sessions: the REAL `serve.util.text.ByteTokenizer` and
  `Detokenizer` (no `token_bytes`, so the re-decode path), fed random id
  streams of byte ids and its specials, with a marks map of 2 control ids.
  Each push's output and pending() after it are recorded.
- inc sessions: the REAL `Detokenizer` over a tiny stub class with
  `token_bytes` (a fixed table of id -> bytes, split multi-byte pieces
  included) and `decode`, plus a marks map of 2 ids that are NOT in the table
  (the mark branch never reads token_bytes, so the table would KeyError). The
  Rust test mirrors the same table as a `ShapeTok` stub.

Usage:
    BASALT/.venv/bin/python -I \
        crates/flowtilla-engine/tests/data/shaping_la7/gen_detok_corpus.py \
        --basalt BASALT [--check]

--check regenerates in memory and compares byte for byte with the file on
disk; it exits 1 on any difference. Generation is deterministic: one fixed
seed, nothing sorted, one RNG stream consumed in a fixed order.
"""
from __future__ import annotations

import argparse
import codecs
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REL_SCRIPT = "crates/flowtilla-engine/tests/data/shaping_la7/gen_detok_corpus.py"
OUT_FILE = "detok_corpus.jsonl"
RNG_SEED = 20261207
N_UTF8 = 300
N_REDECODE = 150
N_INC = 150

FORMAT_TEXT = (
    "line 1 is {\"header\": {...}}; then one session per line. A utf8 session is "
    "{\"kind\": \"utf8\", \"chunks\": [[byte, ...], ...], \"outs\": [str, ...], "
    "\"pending\": [bool, ...]}: feed the chunks in order to ONE "
    "codecs.getincrementaldecoder(\"utf-8\")(errors=\"replace\"); the LAST chunk is the empty "
    "list, decoded with final=True; \"outs\" is each decode's output and \"pending\" is "
    "getstate()[0] != b\"\" after it. A redecode session is {\"kind\": \"redecode\", \"ids\": "
    "[int, ...], \"marks\": {id: str, ...}, \"pushes\": [str, ...], \"pending\": [bool, ...]}: "
    "the real serve.util.text.ByteTokenizer and Detokenizer (no token_bytes, so the re-decode "
    "path); push the ids in order with the marks map, \"pushes\" is each push's output and "
    "\"pending\" is pending() after it. An inc session is {\"kind\": \"inc\", \"ids\": [...], "
    "\"marks\": {...}, \"pushes\": [...], \"pending\": [...]}: the same, over the stub "
    "tokenizer whose token_bytes is the fixed STUB_TABLE of the generator (split multi-byte "
    "pieces included), so the incremental path; its marks ids are not in the table. Byte "
    "lists are unsigned bytes; texts count CHARS."
)

# (a) the utf-8 fragment pool: valid characters, one entry per invalid class
# the port must follow, truncated sequences and broken continuations.
FRAG_POOL = [
    b"a", b"hi ", b"Z~",                              # ASCII
    b"\xc3\xa9", b"\xc2\xa0",                         # valid 2-byte
    b"\xe4\xb8\xad", b"\xe2\x82\xac",                 # valid 3-byte
    b"\xed\x9f\xbf",                                 # U+D7FF, the last BMP char
    b"\xf0\x9f\x98\x80", b"\xf4\x8f\xbf\xbf",         # valid 4-byte, U+10FFFF
    b"\xc0\x80", b"\xc1\xbf",                         # overlong 2-byte lead
    b"\xe0\x80\x80",                                 # overlong 3-byte
    b"\xed\xa0\x80", b"\xed\xbf\xbf",                 # surrogate
    b"\xf0\x80\x80\x80",                             # overlong 4-byte
    b"\xf4\x90\x80\x80",                             # past U+10FFFF
    b"\xf5\x80\x80\x80", b"\xf8\x80\x80", b"\xfe", b"\xff",  # F5..FF leads
    b"\x80", b"\xbf",                                 # stray continuation bytes
    b"\xe4\xb8", b"\xf0\x9f\x98", b"\xc3",            # truncated, valid prefix
    b"\xe2\x82\x28", b"\xf0\x9f\x28\x80",             # broken continuation
    b"\xe0\xa0\x80", b"\xed\x9f\xbf\xe4",             # valid + split tail
]

# (b) the id pool for the ByteTokenizer: ASCII, bytes that build and break
# multi-byte characters, and every special id.
REDECODE_IDS = [ord(c) for c in "hi \n"] + [0xE4, 0xB8, 0xAD, 0xC3, 0xA9,
                                            0xF0, 0x9F, 0x98, 0x80, 0xFF, 0x80] + list(range(256, 263))

# (c) the stub token_bytes table: whole characters AND pieces that split a
# multi-byte character across tokens. The Rust test mirrors this table.
STUB_TABLE = {
    0: b"hi", 1: b"\xe4\xb8", 2: b"\xad", 3: "中".encode(),
    4: b"\xf0\x9f\x98", 5: b"\x80", 6: "😀".encode(), 7: "é".encode(),
    8: b"\xe2\x82", 9: b"\xff", 10: b"A", 11: b"\xed\xa0",
    12: b"\xe4", 13: b" ", 14: b"\x80\x80", 15: b"\xf0",
}
STUB_IDS = sorted(STUB_TABLE) + [20, 21]            # 20/21 are mark ids only
STUB_MARKS = {20: "<|mark20|>", 21: "<|mark21|>"}


class StubTok:
    """A tokenizer WITH token_bytes for the (c) sessions (the shape the real
    BPE of tools/tokenizer.py:343 presents to the Detokenizer)."""

    def __init__(self, table):
        self.table = table

    def token_bytes(self, t):
        return self.table[t]

    def decode(self, ids, errors="replace"):
        raw = b"".join(self.table[t] for t in ids)
        return raw.decode("utf-8", errors=errors)


def json_line(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"


def jsonl_text(header, cases):
    return json_line({"header": header}) + "".join(json_line(c) for c in cases)


def build_stream(rng):
    parts = [rng.choice(FRAG_POOL) for _ in range(rng.randint(1, 5))]
    stream = b"".join(parts)
    for _ in range(rng.randint(0, 3)):              # random bytes anywhere
        pos = rng.randrange(len(stream) + 1)
        stream = stream[:pos] + bytes([rng.randrange(256)]) + stream[pos:]
    return stream


def utf8_sessions(rng):
    """(a) incremental-decoder sessions; the last decode is final=True."""
    sessions = []
    for _ in range(N_UTF8):
        stream = build_stream(rng)
        chunks, pos = [], 0
        while pos < len(stream):
            step = rng.choice([1, 1, 2, 3, 5, 8])
            chunks.append(stream[pos:pos + step])
            pos += step
        chunks.append(b"")                           # decode(b"", final=True)
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        outs, pendings = [], []
        for n, chunk in enumerate(chunks):
            outs.append(dec.decode(chunk, final=(n == len(chunks) - 1)))
            pendings.append(dec.getstate()[0] != b"")
        sessions.append({"kind": "utf8", "chunks": [list(c) for c in chunks],
                         "outs": outs, "pending": pendings})
    return sessions


def detok_session(rng, detok_cls, tok, id_pool, mark_id_pool, mark_texts, n_max):
    """One Detokenizer session: a marks map of 2 ids, an id stream, every
    push's output and the pending() after it."""
    marks = {i: mark_texts[i] for i in sorted(rng.sample(mark_id_pool, 2))}
    d = detok_cls(tok, marks)
    ids, pushes, pendings = [], [], []
    for _ in range(rng.randint(1, n_max)):
        t = rng.choice(id_pool)
        ids.append(t)
        pushes.append(d.push(t))
        pendings.append(d.pending())
    return {"ids": ids, "marks": {str(k): v for k, v in marks.items()},
            "pushes": pushes, "pending": pendings}


def redecode_sessions(rng, detok_cls, tok_cls):
    """(b) Detokenizer sessions over the real ByteTokenizer (re-decode path)."""
    special_texts = {i: tok_cls.SPECIALS[i - 256] for i in range(256, 263)}
    sessions = []
    for _ in range(N_REDECODE):
        s = detok_session(rng, detok_cls, tok_cls(), REDECODE_IDS, list(range(256, 263)),
                          special_texts, 16)
        s["kind"] = "redecode"
        sessions.append(s)
    return sessions


def inc_sessions(rng, detok_cls):
    """(c) Detokenizer sessions over the stub tokenizer (inc path)."""
    sessions = []
    for _ in range(N_INC):
        s = detok_session(rng, detok_cls, StubTok(STUB_TABLE), STUB_IDS,
                          sorted(STUB_MARKS), STUB_MARKS, 16)
        s["kind"] = "inc"
        sessions.append(s)
    return sessions


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="gen_detok_corpus.py",
                                 description="record the detokenizer golden corpus from BASALT")
    ap.add_argument("--basalt", required=True)
    ap.add_argument("--check", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    sys.dont_write_bytecode = True
    basalt = os.path.abspath(args.basalt)
    sys.path.insert(0, basalt)
    from serve.util.text import ByteTokenizer, Detokenizer

    rng = random.Random(RNG_SEED)
    utf8 = utf8_sessions(rng)
    redecode = redecode_sessions(rng, Detokenizer, ByteTokenizer)
    inc = inc_sessions(rng, Detokenizer)

    commit = subprocess.run(["git", "-C", basalt, "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    header = {
        "generated_by": REL_SCRIPT,
        "command": "BASALT/.venv/bin/python -I " + REL_SCRIPT + " --basalt BASALT",
        "basalt_commit": commit,
        "sources": ["serve/util/text.py:10-40 (ByteTokenizer, decode T36-40)",
                    "serve/util/text.py:52-84 (Detokenizer: __init__ T57-59, pending T62-65, push T68-84)",
                    "tools/tokenizer.py:343 (token_bytes, the inc path)",
                    "CPython codecs.getincrementaldecoder(\"utf-8\") with errors=\"replace\""],
        "rng_seed": RNG_SEED,
        "utf8_sessions": len(utf8),
        "redecode_sessions": len(redecode),
        "inc_sessions": len(inc),
        "format": FORMAT_TEXT,
    }
    text = jsonl_text(header, utf8 + redecode + inc)

    if args.check:
        p = os.path.join(HERE, OUT_FILE)
        try:
            with open(p, "rb") as fh:
                same = fh.read() == text.encode("utf-8")
        except FileNotFoundError:
            same = False
        if not same:
            print("DIFFERS: " + OUT_FILE)
            return 1
        print("check ok: all files match")
    else:
        with open(os.path.join(HERE, OUT_FILE), "w", encoding="utf-8") as fh:
            fh.write(text)
        print("wrote " + OUT_FILE)
    decodes = sum(len(s["chunks"]) for s in utf8)
    held = sum(1 for s in utf8 for p in s["pending"] if p)
    pushes = sum(len(s["pushes"]) for s in redecode + inc)
    print("utf8 sessions: %d, decodes: %d, pending after a decode: %d" % (len(utf8), decodes, held))
    print("redecode sessions: %d, pushes: %d" % (len(redecode), sum(len(s["pushes"]) for s in redecode)))
    print("inc sessions: %d, pushes: %d, pushes total: %d" % (len(inc), sum(len(s["pushes"]) for s in inc), pushes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
