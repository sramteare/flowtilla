#!/usr/bin/env python3
"""Golden fixtures: Basalt v0.10.0's PMATCH `:turn` read (`_meet`) and the slot pick that uses it (`pick_slot`).

The Python reference tree comes from the environment and nowhere else: `$BASALT_REF` must name the Basalt v0.10.0 @
a4cfc94f7 checkout (the one with `.venv/bin/python`). The real `EngineSlots._meet` and `EngineSlots.pick_slot`
(serve/engine/process_slots.py) run unbound on a `types.SimpleNamespace` stub; nothing is re-implemented here.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/pmatch_turn_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the files on disk (exit 1 naming the differing
file); regenerate, never edit by hand.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(f"tools/pmatch_turn_fixtures.py needs {REFERENCE}: the Basalt v0.10.0 @ a4cfc94f7 checkout")
sys.path.insert(0, os.environ[REFERENCE])

from serve.engine.errors import EngineError  # noqa: E402
from serve.engine.process_slots import EngineSlots  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-engine/tests/data/basalt_pmatch_turn"
HEADER = {
    "source": "Basalt v0.10.0 @ a4cfc94f7, serve/engine/process_slots.py",
    "command": "$BASALT_REF/.venv/bin/python -I tools/pmatch_turn_fixtures.py",
}

# ------------------------------------------------------------------------------------------------ _meet ----

MEET_BUSY = [False, True, False, False]
MEET_HELD = [9, 9, 9, 9]
MEET_LINES = [
    ("plain pairs (an old engine)", "PMATCH 7 3:4 5:6 0:0 2:2"),
    ("turn entries mixed with plain ones", "PMATCH 7 3:4:turn 5:6 0:0 2:2:turn"),
    ("every entry a turn", "PMATCH 7 3:4:turn 5:6:turn 1:1:turn 2:2:turn"),
    ("a turn on the busy slot: held stays", "PMATCH 7 0:0 5:6:turn 0:0 0:0"),
    ("fewer entries than slots", "PMATCH 7 3:4:turn"),
    ("no entries", "PMATCH 7"),
    ("entries past the batch are not read", "PMATCH 7 1:1 2:2 3:3 4:4 5:5:turn"),
    ("a malformed word past the batch is not read", "PMATCH 7 1:1 2:2 3:3 4:4 x"),
    ("negative and signed numbers", "PMATCH 7 -1:4:turn +2:3 0:0 0:0"),
    ("refused: unknown third word", "PMATCH 7 3:4:x 5:6 0:0 0:0"),
    ("refused: turn with one number", "PMATCH 7 3:turn 5:6 0:0 0:0"),
    ("refused: turn twice", "PMATCH 7 3:4:turn:turn 5:6 0:0 0:0"),
    ("refused: turn alone", "PMATCH 7 :turn 5:6 0:0 0:0"),
    ("refused: turn without its colon", "PMATCH 7 3:4turn 5:6 0:0 0:0"),
    ("refused: upper-case TURN", "PMATCH 7 3:4:TURN 5:6 0:0 0:0"),
    ("refused: one number", "PMATCH 7 3 5:6 0:0 0:0"),
    ("refused: not numbers", "PMATCH 7 a:b 5:6 0:0 0:0"),
    ("refused: three numbers", "PMATCH 7 3:4:5 5:6 0:0 0:0"),
    ("refused: a malformed later entry", "PMATCH 7 3:4:turn 5:6 x 0:0"),
]


def meet_case(name, line):
    stub = SimpleNamespace(batch=4, slot_busy=list(MEET_BUSY), slot_held=list(MEET_HELD))
    stub._send = lambda _cmd: None
    stub._drain_control = lambda _tag, born=None: line
    stub.exit_code = lambda: None
    row = {"name": name, "line": line, "batch": 4, "busy": MEET_BUSY, "held_before": MEET_HELD}
    try:
        meet, turns = EngineSlots._meet(stub, 7, 0)
        row.update(meet=meet, turns=sorted(turns), held_after=stub.slot_held)
    except EngineError as e:
        row.update(error=str(e), held_after=stub.slot_held)
    return row


# -------------------------------------------------------------------------------------------- pick_slot ----

F = [False] * 4
U = [0.0, 1.0, 2.0, 3.0]
NO = [None] * 4


def pick(name, busy, held, own, meet, size, ses, turns, pin=False, used=U, canc=F, prefer=None):
    stub = SimpleNamespace(
        slot_order=[0, 1, 2, 3],
        slot_busy=list(busy),
        slot_held=list(held),
        slot_used=list(used),
        slot_cancelled=list(canc),
        slot_owner={b: o for b, o in enumerate(own) if o is not None},
    )
    want = EngineSlots.pick_slot(stub, list(meet), size, ses, pin, set(turns), prefer)
    return {"name": name, "busy": busy, "held": held, "used": used, "cancelled": canc, "owner": own,
            "meet": meet, "size": size, "session": ses, "pin": pin, "turns": sorted(turns),
            "prefer": prefer, "want": want}


def pick_rows():
    a0, a0a1 = ["A", None, None, None], ["A", "A", None, None]
    b0, all_b = ["B", None, None, None], ["B"] * 4
    h500 = [500, 0, 0, 0]
    m300 = [300, 0, 0, 0]
    return [
        # held_prefix: `own_turn` lets a partial match count when the slot is this session's and marked turn
        pick("own turn: the session's slot continues", F, h500, a0, m300, 1000, "A", {0}),
        pick("same slot without turn: an unowned slot", F, h500, a0, m300, 1000, "A", set()),
        pick("turn but no session", F, h500, NO, m300, 1000, None, {0}),
        pick("turn on another session's slot", F, h500, b0, m300, 1000, "A", {0}),
        pick("turn on that slot for its own session", F, h500, b0, m300, 1000, "B", {0}),
        pick("turn on an unowned slot", F, h500, NO, m300, 1000, "A", {0}),
        pick("turn but the match is the whole prompt", F, [1000, 0, 0, 0], a0, [1000, 0, 0, 0], 1000, "A", {0}),
        pick("turn but the match is past the prompt", F, [1500, 0, 0, 0], a0, [1200, 0, 0, 0], 1000, "A", {0}),
        pick("turn but no match", F, h500, a0, [0, 0, 0, 0], 1000, "A", {0}),
        pick("turn and a full match anyway", F, [300, 0, 0, 0], a0, m300, 1000, "A", {0}),
        pick("two own turns: the longer", F, [500, 800, 0, 0], a0a1, [300, 600, 0, 0], 1000, "A", {0, 1}),
        pick("two own slots, turn on the shorter only", F, [500, 800, 0, 0], a0a1, [300, 600, 0, 0], 1000, "A", {0}),
        pick("two own slots, turn on the longer only", F, [500, 800, 0, 0], a0a1, [300, 600, 0, 0], 1000, "A", {1}),
        pick("own turn vs own full continuation (longer)", F, [500, 400, 0, 0], a0a1, [300, 400, 0, 0], 1000, "A",
             {0}),
        pick("own turn vs unowned shared head", F, [3000, 2000, 0, 0], a0, [1500, 1800, 0, 0], 4000, "A", {0}),
        pick("same without turn", F, [3000, 2000, 0, 0], a0, [1500, 1800, 0, 0], 4000, "A", set()),
        pick("own turn vs unowned full continuation", F, [500, 200, 0, 0], a0, [300, 200, 0, 0], 1000, "A", {0}),
        pick("turn on a busy own slot", [True, False, False, False], h500, a0, m300, 1000, "A", {0}),
        pick("pinned, own turn", F, h500, a0, m300, 1000, "A", {0}, pin=True),
        pick("pinned, own slot busy", [True, False, False, False], h500, a0, m300, 1000, "A", {0}, pin=True),
        pick("all slots another session's, turn", F, [500, 9, 9, 9], all_b, m300, 1000, "A", {0}),
        pick("all slots this session's, turn", F, [500, 9, 9, 9], all_b, m300, 1000, "B", {0}),
        pick("all slots this session's, no turn", F, [500, 9, 9, 9], all_b, m300, 1000, "B", set()),
        pick("turn index past the slots", F, h500, a0, m300, 1000, "A", {7}),
        pick("turn on a cancelled own slot", F, h500, a0, m300, 1000, "A", {0}, canc=[True, False, False, False]),
        pick("nothing free", [True] * 4, h500, a0, m300, 1000, "A", {0}),
        # prefer: the slot this request's last pass ended in (slot_hint), after held prefix and
        # shared head, before the least recently used fallback; in `mine`, `hinted` only.
        # held > meet on every slot, so no held prefix and no shared head: prefer vs LRU alone
        pick("prefer wins over LRU, unowned pool", F, [900, 900, 900, 900], NO, [0, 300, 0, 0], 1000, None, set(),
             prefer=1),
        pick("prefer wins over LRU, this session's slots", F, [0, 500, 0, 0], a0a1, [0, 300, 0, 0], 1000, "A", set(),
             prefer=1),
        pick("held prefix beats prefer", F, [300, 0, 0, 0], NO, [300, 200, 0, 0], 1000, None, set(), prefer=1),
        pick("shared head beats prefer", F, [3000, 900, 0, 0], NO, [2000, 300, 0, 0], 4000, None, set(), prefer=1),
        pick("prefer owned by another session is ignored", F, [900, 900, 900, 900], [None, "B", None, None],
             [0, 300, 0, 0], 1000, "A", set(), prefer=1),
        pick("prefer with no match is ignored", F, [0, 0, 0, 0], NO, [0, 0, 0, 0], 1000, None, set(), prefer=1),
        pick("prefer busy is not in the pool", [False, True, False, False], [900, 900, 900, 900], NO,
             [0, 300, 0, 0], 1000, None, set(), prefer=1),
        pick("prefer past the slots is not in the pool", F, [900, 900, 900, 900], NO, [0, 300, 0, 0], 1000, None,
             set(), prefer=7),
        pick("prefer in mine, no unowned start: hinted", F, [0, 500, 0, 0], [None, "A", None, None],
             [0, 300, 0, 0], 1000, "A", set(), prefer=1),
        pick("prefer in mine, unowned held prefix beats hinted", F, [100, 500, 0, 0], [None, "A", None, None],
             [100, 300, 0, 0], 1000, "A", set(), prefer=1),
        pick("prefer in mine, another own slot has held prefix", F, [300, 500, 0, 0], a0a1,
             [300, 200, 0, 0], 1000, "A", set(), prefer=1),
    ]


# --------------------------------------------------------------------------------------- slot_choice_note ----


def note(name, busy, held, own, meet, size, ses, slot, turns=()):
    stub = SimpleNamespace(
        slot_busy=list(busy),
        slot_held=list(held),
        slot_owner={b: o for b, o in enumerate(own) if o is not None},
    )
    want = EngineSlots.slot_choice_note(stub, slot, list(meet), size, ses, set(turns))
    return {"name": name, "busy": busy, "held": held, "owner": own, "meet": meet, "size": size,
            "session": ses, "slot": slot, "turns": sorted(turns), "want": want}


def note_rows():
    return [
        note("busy best: it is busy", [False, True, False, False], [0, 3000, 0, 0], NO, [100, 2000, 0, 0], 5000, None, 0),
        note("parts from it, no turn checkpoint", F, [0, 3000, 0, 0], NO, [100, 2000, 0, 0], 5000, None, 0),
        note("holds less ranks first: m >= held", F, [0, 1500, 0, 0], NO, [100, 2000, 0, 0], 5000, None, 0),
        note("own turn takes the third branch", F, [0, 3000, 0, 0], NO, [100, 2000, 0, 0], 5000, None, 0, {1}),
        note("empty meet", F, [0, 0, 0, 0], NO, [], 5000, None, 0),
        note("no eligible slot", F, [0, 3000, 0, 0], ["B"] * 4, [100, 2000, 0, 0], 5000, "A", 0),
        note("best is the chosen slot", F, [0, 3000, 0, 0], NO, [100, 2000, 0, 0], 5000, None, 1),
        note("below SHARED_HEAD_MIN", F, [0, 3000, 0, 0], NO, [100, 1023, 0, 0], 5000, None, 0),
        note("at SHARED_HEAD_MIN", F, [0, 2000, 0, 0], NO, [100, 1024, 0, 0], 5000, None, 0),
        note("m <= meet[slot] (tie, first max)", F, [0, 0, 0, 0], NO, [2000, 2000, 0, 0], 5000, None, 1),
        note("tie for best: first max is named", F, [0, 3000, 3000, 0], NO, [100, 2000, 2000, 0], 5000, None, 0),
        note("another session's slot ignored", F, [0, 9999, 3000, 0], [None, "B", None, None],
             [100, 3000, 2000, 0], 5000, "A", 0),
        note("the session's own slot is eligible", F, [0, 3000, 0, 0], [None, "A", None, None],
             [100, 2000, 0, 0], 5000, "A", 0),
    ]


# -------------------------------------------------------------------------------------- slot_hint ----


def hint(name, stamps, gen, epoch, busy):
    stub = SimpleNamespace(gen=gen, slot_epoch=list(epoch), slot_busy=list(busy))
    want = EngineSlots.slot_hint(stub, stamps)
    return {"name": name, "stamps": stamps, "gen": gen, "epoch": epoch, "busy": busy, "want": want}


def hint_rows():
    return [
        hint("same gen, epoch and free", {"last_slot": (1, 5, 2)}, 5, [0, 2, 0, 0], F),
        hint("gen changed", {"last_slot": (1, 5, 2)}, 6, [0, 2, 0, 0], F),
        hint("epoch changed", {"last_slot": (1, 5, 2)}, 5, [0, 3, 0, 0], F),
        hint("busy", {"last_slot": (1, 5, 2)}, 5, [0, 2, 0, 0], [False, True, False, False]),
        hint("out of range", {"last_slot": (7, 5, 0)}, 5, [0, 2, 0, 0], F),
        hint("negative slot", {"last_slot": (-1, 5, 0)}, 5, [0, 2, 0, 0], F),
        hint("no stamp", {}, 5, [0, 2, 0, 0], F),
        hint("no stamps dict", None, 5, [0, 2, 0, 0], F),
        hint("slot past a shorter epoch table", {"last_slot": (3, 5, 0)}, 5, [0, 2], F),
    ]


# ------------------------------------------------------------------------------------- stamp_slot ----


def stamp(name, stamps, slot, gen, epoch):
    given = dict(stamps) if stamps is not None else None
    stub = SimpleNamespace(gen=gen, slot_epoch=list(epoch))
    if stamps is not None:
        EngineSlots.stamp_slot(stub, stamps, slot)
    return {"name": name, "stamps": given, "slot": slot, "gen": gen, "epoch": epoch,
            "want": stamps}


def stamp_rows():
    return [
        stamp("stamps the slot's gen and epoch", {}, 2, 5, [1, 2, 3, 4]),
        stamp("stamps slot 0", {}, 0, 0, [0, 0, 0, 0]),
        stamp("overwrites a previous stamp", {"last_slot": (1, 4, 1)}, 3, 5, [1, 2, 3, 4]),
    ]


def render(rows):
    return json.dumps({**HEADER, "cases": rows}, indent=1, sort_keys=True) + "\n"


def main():
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    files = {
        OUT / "meet.json": render([meet_case(n, ln) for n, ln in MEET_LINES]),
        OUT / "pick_slot.json": render(pick_rows()),
        OUT / "slot_choice_note.json": render(note_rows()),
        OUT / "slot_hint.json": render(hint_rows()),
        OUT / "stamp_slot.json": render(stamp_rows()),
    }
    bad = False
    for path, text in files.items():
        if args.check:
            if not path.exists() or path.read_text() != text:
                print(f"differs: {path.relative_to(REPO)}")
                bad = True
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            print(f"wrote {path.relative_to(REPO)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
