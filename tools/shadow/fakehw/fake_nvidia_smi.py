#!/usr/bin/env python3
"""The SH1 shadow's fake nvidia-smi (docs/cutover/shadow.md §1, SH1).

The Python router calls the real `nvidia-smi` for numbered vision cards
(serve/engine/vision.py `gpu_card_name`: `nvidia-smi -i N --query-gpu=name
--format=csv,noheader`), and the driver scripts the other queries the shadow
makes; this script stands in for the tool on the PATH, reading the same
fake-hardware state the fake NVML library reads (SHADOW_HW_STATE, the wrapper's
schema - tools/shadow/wrapper/README.md).

Supported forms (anything else exits 2 with a message - never fake data):

    nvidia-smi -i N --query-gpu=name --format=csv,noheader
    nvidia-smi --query-gpu=index,memory.free --format=csv[,noheader[,nounits]]
    nvidia-smi --query-gpu=index --format=csv,noheader

`-i N` picks one card: N is the card's `smi` number (digits, as nvidia-smi
numbers cards) or its `token`. There is no position fallback here - a card the
state gives no `smi` cannot be picked by its position (position answers the
`index` field only). The query fields are `index`, `name`, `uuid`,
`memory.free`, `memory.used`, `memory.total`; `--format=csv` with the optional
`noheader` and `nounits` flags as the real tool spells them. `index` answers
the card's `smi` number (its position when the state names no `smi`); the
memory fields answer MiB, ` MiB`-suffixed unless `nounits` is given.

The memory figures are the fake NVML's, computed the same way: free =
total_mib - the outside and engines entries whose `cards` name the card (by the
card's smi number or token), clamped at 0 on the wire (an over-committed card
answers 0, where wrapper/state.py::card_free_mib says negative); used =
total - free. The fake NVML library, this script and state.py are pinned to
agree by tools/shadow/fakehw/test_fakehw.py.

Exit codes: 0 on success, 2 on a usage error, an unknown query or card, or a
missing/unreadable state file (the message goes to stderr). A state file that
does not fit the schema - a non-list `cards`, a non-object card or entry, a
non-integer or out-of-range `total_mib`/`mib`/`pid`, a string holding a NUL or
a lone surrogate, an `smi` number or claim word outside signed 64-bit, an
over-long string - is refused the same way: exit 2 with the reason, never a
traceback and never fabricated figures. Python 3 standard library only.
"""
import json
import os
import sys
from typing import NoReturn

FIELDS = ("index", "name", "uuid", "memory.free", "memory.used", "memory.total")
MEMORY_FIELDS = ("memory.free", "memory.used", "memory.total")

# the schema bounds the fake NVML library enforces, so the two fakes refuse the
# same documents: a MiB figure shifted by 20 stays inside unsigned long long,
# a pid stays inside the wire's u32, and no string is longer than the library's
# fixed buffers (over-bound strings are refused, never truncated)
STR_MAX_BYTES = 255
MIB_MAX = 1 << 40
PID_MAX = 0xFFFFFFFF
# the library reads every figure with strtoll, so an `smi` number or a claim
# word outside signed 64-bit is refused there too, and here
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1


def fail(message: str) -> NoReturn:
    """A loud refusal: the message on stderr, exit 2, no fake data."""
    print(f"nvidia-smi (fake): {message}", file=sys.stderr)
    raise SystemExit(2)


def read_state():
    """The fake-hardware state document, or a refusal."""
    path = os.environ.get("SHADOW_HW_STATE")
    if not path:
        fail("SHADOW_HW_STATE is not set")
    try:
        with open(path, "rb") as f:
            data = json.loads(f.read().decode("utf-8"))
    except OSError as e:
        fail(f"cannot read the state file at {path}: {e}")
    except (ValueError, UnicodeDecodeError):
        fail(f"{path} is not a valid fake-hardware state JSON document")
    if not isinstance(data, dict):
        fail(f"{path} is not a fake-hardware state JSON object")
    return data


def _is_int(value):
    """A JSON integer, and not a boolean (Python's `isinstance(True, int)`)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _check_str(value, where):
    if not isinstance(value, str):
        fail(f"the state's {where} is not a string")
    if "\0" in value:
        fail(f"the state's {where} contains a NUL, which the library refuses")
    try:
        size = len(value.encode("utf-8"))
    except UnicodeEncodeError:
        fail(f"the state's {where} holds a lone surrogate, which the library refuses")
    if size > STR_MAX_BYTES:
        fail(f"the state's {where} is longer than {STR_MAX_BYTES} bytes")


def validate_state(state):
    """The schema the fake NVML library enforces, checked before any figure is
    answered: every refusal is a loud exit 2, never a traceback or a made-up
    number."""
    cards = state.get("cards", [])
    if not isinstance(cards, list):
        fail("the state's cards is not a list")
    for i, card in enumerate(cards):
        where = f"cards[{i}]"
        if not isinstance(card, dict):
            fail(f"the state's {where} is not an object")
        if "total_mib" in card:
            value = card["total_mib"]
            if not _is_int(value) or not 0 <= value <= MIB_MAX:
                fail(f"the state's {where}.total_mib is not an integer within 0..{MIB_MAX}")
        if "smi" in card:
            value = card["smi"]
            if not (_is_int(value) or isinstance(value, str)):
                fail(f"the state's {where}.smi is neither an integer nor a string")
            if isinstance(value, str):
                _check_str(value, f"{where}.smi")
            elif not INT64_MIN <= value <= INT64_MAX:
                fail(f"the state's {where}.smi is outside signed 64-bit, which the library's strtoll refuses")
        for key in ("token", "name"):
            if key in card:
                _check_str(card[key], f"{where}.{key}")
    for key in ("outside", "engines"):
        entries = state.get(key, [])
        if not isinstance(entries, list):
            fail(f"the state's {key} is not a list")
        for i, entry in enumerate(entries):
            where = f"{key}[{i}]"
            if not isinstance(entry, dict):
                fail(f"the state's {where} is not an object")
            if "pid" in entry:
                value = entry["pid"]
                if not _is_int(value) or not 0 <= value <= PID_MAX:
                    fail(f"the state's {where}.pid is not an integer within 0..{PID_MAX}")
            if "mib" in entry:
                value = entry["mib"]
                if not _is_int(value) or not 0 <= value <= MIB_MAX:
                    fail(f"the state's {where}.mib is not an integer within 0..{MIB_MAX}")
            if "cards" in entry:
                words = entry["cards"]
                if not isinstance(words, list):
                    fail(f"the state's {where}.cards is not a list")
                for word in words:
                    if not (_is_int(word) or isinstance(word, str)):
                        fail(f"the state's {where}.cards holds a value that is neither an integer nor a string")
                    if isinstance(word, str):
                        _check_str(word, f"{where}.cards word")
                    elif not INT64_MIN <= word <= INT64_MAX:
                        fail(f"the state's {where}.cards word is outside signed 64-bit, which the library's strtoll refuses")


def card_words(card):
    """The words that name this card in the one vocabulary: its `smi` (when
    the state has one) and its `token`."""
    words = []
    if "smi" in card:
        words.append(card["smi"])
    if "token" in card:
        words.append(card["token"])
    return words


def card_named_by(card, word):
    """Does the word name the card? Exact membership, as state.py does it: an
    int word is the smi number, a string word the smi (when a string) or the
    token."""
    return any(word == named for named in card_words(card))


def entry_claims(entry, card):
    """Does an outside/engines entry hold memory on the card? Any of the
    entry's `cards` words names it."""
    cards = entry.get("cards", [])
    return any(word in cards for word in card_words(card))


def card_mib(state, card):
    """(total, free, used) in MiB, the fake NVML's figures: total as the state
    has it, free = total - outside - engines clamped at 0, used = total -
    free."""
    total = card.get("total_mib", 0)
    held = 0
    for key in ("outside", "engines"):
        for entry in state.get(key, []):
            if entry_claims(entry, card):
                held += entry.get("mib", 0)
    free = max(0, total - held)
    return total, free, total - free


def card_name(position, card):
    """The card's name: the state's `name` when it has one, else the
    deterministic fake the NVML library answers."""
    name = card.get("name")
    if name:
        return name
    return f"Fake GPU {position}"


def card_index_value(position, card):
    """What `--query-gpu=index` answers: the card's smi number, its position
    when the state names no smi."""
    smi = card.get("smi")
    return position if smi is None else smi


def parse_format(text):
    """The --format words: csv first, then noheader/nounits in any order."""
    words = [w.strip() for w in text.split(",")]
    if not words or words[0] != "csv":
        fail(f"unsupported --format {text!r}: only csv (with optional noheader/nounits) is supported")
    noheader = "noheader" in words[1:]
    nounits = "nounits" in words[1:]
    for word in words[1:]:
        if word not in ("noheader", "nounits"):
            fail(f"unsupported --format word {word!r}")
    return noheader, nounits


def parse_query(text):
    """The --query-gpu fields; an unknown field is a refusal, not fake data."""
    fields = [f.strip() for f in text.split(",")]
    for field in fields:
        if field not in FIELDS:
            fail(f"unknown query field {field!r}: supported fields are {', '.join(FIELDS)}")
    return fields


def select_card(state, selector):
    """The card `-i` names: by smi number when the word is digits, by token
    otherwise; a refusal when no card matches."""
    word = int(selector) if selector.isdigit() else selector
    cards = state.get("cards", [])
    for card in cards:
        if card_named_by(card, word):
            return card
    fail(f"no card {selector!r} in the fake-hardware state")


def field_value(field, position, card, mib, nounits):
    total, free, used = mib
    if field == "index":
        return str(card_index_value(position, card))
    if field == "name":
        return card_name(position, card)
    if field == "uuid":
        return str(card.get("token", ""))
    value = {"memory.free": free, "memory.used": used, "memory.total": total}[field]
    return f"{value} MiB" if not nounits else str(value)


def header_for(field):
    return f"{field} [MiB]" if field in MEMORY_FIELDS else field


def main(argv):
    selector = None
    query = None
    fmt = None
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "-i":
            if i + 1 >= len(argv):
                fail("-i needs a card number")
            selector = argv[i + 1]
            i += 2
        elif arg.startswith("-i") and len(arg) > 2:
            selector = arg[2:]
            i += 1
        elif arg == "--query-gpu":
            if i + 1 >= len(argv):
                fail("--query-gpu needs a field list")
            query = argv[i + 1]
            i += 2
        elif arg.startswith("--query-gpu="):
            query = arg.split("=", 1)[1]
            i += 1
        elif arg == "--format":
            if i + 1 >= len(argv):
                fail("--format needs a format")
            fmt = argv[i + 1]
            i += 2
        elif arg.startswith("--format="):
            fmt = arg.split("=", 1)[1]
            i += 1
        else:
            fail(f"unrecognised argument {arg!r}: this fake supports -i, --query-gpu and --format only")
    if query is None:
        fail("--query-gpu is required")
    if fmt is None:
        fail("--format=csv is required")
    fields = parse_query(query)
    noheader, nounits = parse_format(fmt)
    state = read_state()
    validate_state(state)
    cards = state.get("cards", [])
    selected = list(enumerate(cards))
    if selector is not None:
        card = select_card(state, selector)
        selected = [(position, c) for position, c in enumerate(cards) if c is card]
    if not noheader:
        print(", ".join(header_for(field) for field in fields))
    for position, card in selected:
        mib = card_mib(state, card)
        print(", ".join(field_value(field, position, card, mib, nounits) for field in fields))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))