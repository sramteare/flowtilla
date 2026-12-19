#!/usr/bin/env python3
"""TM13 (lane F), round 2: layer 1 of the tool gate's telemetry rows.

Runs `llm-stats`' OWN parsing over the TM10 corpus pairs the Rust test
`crates/flowtilla-server/tests/tool_gate_telemetry.rs` writes - one entry
per (case, model): `{case, model, python, flowtilla, nonfinite}`, both sides
the parsed `/metrics` block of one model with their non-finite floats left
as `null` holes and the holes listed as `[pointer, "NaN"|"Infinity"|
"-Infinity"]` entries under `nonfinite` - and compares the five families the
tm13-fields survey lists, field by field:

| family    | the tool's call                                   | what it parses |
| --------- | ------------------------------------------------- | -------------- |
| `counters`| `basalt_counters(side)` (llm-stats ls:128-150)    | the llama.cpp counter names `totals`/`live` map onto |
| `records` | every element of `side["requests"]` whole, each beside the tool's own `slot_last(rec)` line (ls:849-889) | the whole record dict over the union of both sides' keys, plus the slot line the tool renders from it |
| `load`    | `resident_load({model: side})` (llm-stats ls:204-217) | the `(active, queued)` pair the Load line shows |
| `live`    | the whole `side["live"]` block                     | the fields the tool reads for the Live line (ls:1309-1370) |
| `engine`  | the whole `side["engine"]` dict, beside `maya_figures(eng, m)` (ls:745-812) called the way ls:1428 calls it | every engine key over the union of both sides' keys, plus Maya's nine figures |

The comparison is type-aware (`eq` below), the way the tool sees values: a
bool equals only the same bool, two numbers equal when their values are
(`0 == 0.0`), two NaNs are equal and an infinity only the same-signed
infinity. A key one side lacks is never equal to the other side's value -
absent is not null, not even as a JSON `null` - and rides in a diff as the
token `"<absent>"`. A function the tool lacks is an error entry, not a crash.
One JSON object goes to stdout: `{"pairs": N, "diffs": [...], "errors": [...]}`;
every diff names case, model, family and field with both values (a non-finite
value rides as its `"NaN"`/`"Infinity"`/`"-Infinity"` token, since JSON cannot
hold it).

The tool is loaded through the sibling gate's `load_tool` (imported from
`tests/tool_gate/drive.py`, never copied or edited), from the tools dir at
run time only, with no bytecode written.

usage: python3 -I drive_pairs.py --tools-dir DIR --pairs FILE
"""

import argparse
import json
import math
import os
import sys

# The sibling gate's driver holds `load_tool`; its directory goes on sys.path
# here (`python3 -I` does not put the script's own dir there). Set before the
# import: no bytecode is written beside it either.
sys.dont_write_bytecode = True
sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tool_gate"),
)

from drive import load_tool  # noqa: E402  (sys.path is set up above)

# The five families: everything the tool may read from a `/metrics` block
# (the tm13-fields survey §1) plus the tool's own outputs over it. The
# records and engine families compare the WHOLE record / engine dicts over
# the union of both sides' keys - a key only one side has is a diff naming
# that key - so no key list can drop a key the tool reads (rec_owner
# ls:833-847, slot_last ls:849-889, total_sample ls:1024-1140) or one the
# corpus happens to carry; `slot_last` and `maya_figures` run the tool's own
# code over each side.
FAMILIES = ("counters", "records", "load", "live", "engine")

# The pairs file's tokens for the non-finite floats, restored to the Python
# values they stand for.
KINDS = {"NaN": float("nan"), "Infinity": float("inf"), "-Infinity": float("-inf")}


def unescape(segment):
    """One RFC 6901 pointer segment: `~1` is `/`, `~0` is `~`."""
    return segment.replace("~1", "/").replace("~0", "~")


def restore(side, entries, where):
    """Put the non-finite values back at their `null` holes: one
    `[pointer, kind]` entry per value, the kind one of the three tokens."""
    for entry in entries:
        if not isinstance(entry, list) or len(entry) != 2:
            raise ValueError(f"{where}: a nonfinite entry is not a [pointer, kind] pair: {entry!r}")
        pointer, kind = entry
        if not isinstance(pointer, str) or not pointer.startswith("/"):
            raise ValueError(f"{where}: the nonfinite pointer is not an RFC 6901 pointer: {pointer!r}")
        if kind not in KINDS:
            raise ValueError(f"{where}: unknown float kind {kind!r} at {pointer}")
        parts = [unescape(part) for part in pointer.split("/") if part]
        if not parts:
            raise ValueError(f"{where}: the nonfinite pointer is empty: {pointer!r}")
        node = side
        for part in parts[:-1]:
            # a numeric segment indexes a list (`/hardware/gpus/0/power`),
            # a string segment a dict, as the pointer's shape says
            node = node[int(part)] if isinstance(node, list) else node[part]
        last = parts[-1]
        if isinstance(node, list):
            node[int(last)] = KINDS[kind]
        else:
            node[last] = KINDS[kind]


def call(mod, name, *args):
    """The tool's own function: the recorded error of a missing one, as
    `tests/tool_gate/drive.py` records it."""
    fn = getattr(mod, name, None)
    if not callable(fn):
        return {"error": f"AttributeError: llm-stats defines no callable '{name}'"}
    return fn(*args)


def is_error(value):
    return isinstance(value, dict) and set(value.keys()) == {"error"}


def tool_call(mod, name, *args):
    """The tool's own function, raising when it is missing or when it raises:
    the family's error entry names it, as `call`'s recorded error does for
    the top-level functions."""
    fn = getattr(mod, name, None)
    if not callable(fn):
        raise AttributeError(f"llm-stats defines no callable '{name}'")
    return fn(*args)


def normalize(side):
    """The /metrics body the way the tool normalises it before
    `maya_figures` (llm-stats ls:169-175): dict blocks kept, `requests` a
    list, `totals` a dict; a body that is not a dict is None."""
    if not isinstance(side, dict):
        return None
    e, l, r, t = side.get("engine"), side.get("live"), side.get("requests"), side.get("totals")
    return {
        "engine": e if isinstance(e, dict) else {},
        "live": l if isinstance(l, dict) else {},
        "requests": r if isinstance(r, list) else [],
        "totals": t if isinstance(t, dict) else {},
    }


def project_records(mod, side):
    """Every element of `side["requests"]` whole, each beside the tool's own
    `slot_last` line for it (llm-stats ls:849-889); a body whose `requests`
    is not a list carries no rows, as the tool's own `isinstance(list)` gates
    read it. `slot_last` missing or raising is the family's error entry, as
    the tool functions' errors are."""
    requests = side.get("requests") if isinstance(side, dict) else None
    requests = requests if isinstance(requests, list) else []
    return {"rows": list(requests), "lines": [tool_call(mod, "slot_last", record) for record in requests]}


def project_live(side):
    """The whole `live` block: the tool reads it for the Live line and its
    neighbours (ls:1309-1370), on top of the `queued`/`slots.active` the
    counters and load families already read (ls:149-150, 211-216)."""
    lv = side.get("live") if isinstance(side, dict) else None
    return lv if isinstance(lv, dict) else {}


def project_engine(mod, side):
    """The whole `engine` dict, beside the tool's own Maya figures for the
    block: `maya_figures(eng, m)` called the way the tool calls it at
    ls:1428 - `eng` the body normalised as ls:169-175 does, `m` the
    Prometheus counters, of which the corpus carries none, so `{}` (the
    empty counters `prom_metrics` yields when no line matches, ls:119-126).
    `maya_figures` missing or raising is the family's error entry."""
    eng = side.get("engine") if isinstance(side, dict) else None
    return {
        "engine": eng if isinstance(eng, dict) else {},
        "figures": tool_call(mod, "maya_figures", normalize(side), {}),
    }


def project_load(result):
    if isinstance(result, tuple) and len(result) == 2:
        return {"active": result[0], "queued": result[1]}
    return {"error": f"TypeError: resident_load() returned {type(result).__name__}, not (active, queued)"}


def families(mod, side, model):
    """The five families, each computed with the tool's own functions; a
    family that raises carries its recorded error, and the run continues."""
    out = {}
    for name, compute in (
        ("counters", lambda: call(mod, "basalt_counters", side)),
        ("records", lambda: project_records(mod, side)),
        ("load", lambda: project_load(call(mod, "resident_load", {model: side}))),
        ("live", lambda: project_live(side)),
        ("engine", lambda: project_engine(mod, side)),
    ):
        try:
            out[name] = compute()
        except Exception as e:
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    return out


def is_num(v):
    # finite int/float only: no bool, NaN or Infinity (JSON 1e309) reaching num() or ":.1f";
    # abs(v) < 1e18 first so isfinite never sees a huge int (OverflowError on a 400-digit JSON number)
    return isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) < 1e18 and math.isfinite(v)


def is_number(v):
    """Any int or float that is not a bool - the values the tool's numbers
    cover; the tool's own `is_num` (llm-stats ls:572-575) is the finite
    subset of them, and eq() uses it as such."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


MISSING = object()   # a key one side does not have; never equal to anything, None included


def field(side, key):
    return side[key] if key in side else MISSING


def eq(a, b):
    """Type-aware equality, the way the tool sees values: a bool equals only
    the same bool; two numbers (int or float, not bool) equal when their
    values are - `0 == 0.0` as the tool sees them; two NaNs are equal, and an
    infinity equals only the same-signed infinity; None equals only None, a
    string only an equal string; lists and tuples compare element by element
    and length; dicts compare key by key over the union of keys, recursively
    with the same rules, a key one side lacking being MISSING - never equal
    to anything, the other side's None included; anything else is not
    equal."""
    if a is MISSING or b is MISSING:
        return False
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if is_number(a) and is_number(b):
        if is_num(a) and is_num(b):
            return a == b
        a_nan = isinstance(a, float) and math.isnan(a)
        b_nan = isinstance(b, float) and math.isnan(b)
        if a_nan or b_nan:
            return a_nan and b_nan
        return a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return all(eq(field(a, key), field(b, key)) for key in set(a) | set(b))
    return False


def token(value):
    """A non-finite float as the pairs file's token, so the driver's JSON
    output stays JSON; a key one side lacks as `"<absent>"`."""
    if value is MISSING:
        return "<absent>"
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {key: token(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [token(item) for item in value]
    return value


def compare(family, py, ft, case, model, diffs):
    """One family's field-by-field comparison; every differing field is a
    diff entry naming case, model, family and field with both values. The
    whole-dict families compare over the union of both sides' keys, so a key
    only one side has is a diff naming that key, the absent side as
    `"<absent>"` - absent is never null."""
    def add(field, a, b):
        diffs.append(
            {"case": case, "model": model, "family": family,
             "field": field, "python": token(a), "flowtilla": token(b)}
        )

    if family == "records":
        if len(py["rows"]) != len(ft["rows"]):
            add("length", len(py["rows"]), len(ft["rows"]))
        for index, (a, b) in enumerate(zip(py["rows"], ft["rows"])):
            if isinstance(a, dict) and isinstance(b, dict):
                for key in sorted(set(a) | set(b)):
                    if not eq(field(a, key), field(b, key)):
                        add(f"{index}.{key}", field(a, key), field(b, key))
            elif not eq(a, b):
                add(str(index), a, b)
        for index, (a, b) in enumerate(zip(py["lines"], ft["lines"])):
            if not eq(a, b):
                add(f"{index}.slot_last", a, b)
        return
    if family == "engine":
        for key in sorted(set(py["engine"]) | set(ft["engine"])):
            if not eq(field(py["engine"], key), field(ft["engine"], key)):
                add(key, field(py["engine"], key), field(ft["engine"], key))
        if not eq(py["figures"], ft["figures"]):
            add("maya_figures", py["figures"], ft["figures"])
        return
    if family in ("counters", "live"):
        keys = sorted(set(py) | set(ft))
    elif family == "load":
        keys = ("active", "queued")
    else:
        raise ValueError(f"compare: unknown family {family!r}")
    for key in keys:
        if not eq(field(py, key), field(ft, key)):
            add(key, field(py, key), field(ft, key))


def main():
    ap = argparse.ArgumentParser(
        description="run llm-stats' own parsing over the TM13 corpus pairs")
    ap.add_argument("--tools-dir", required=True,
                    help="the directory holding llm-stats")
    ap.add_argument("--pairs", required=True,
                    help="the pairs file the Rust test writes")
    args = ap.parse_args()
    sys.dont_write_bytecode = True

    out = {"pairs": 0, "diffs": [], "errors": []}
    try:
        with open(args.pairs, encoding="utf-8") as handle:
            pairs = json.load(handle)
    except Exception as e:
        out["errors"].append(f"pairs: {type(e).__name__}: {e}")
        print(json.dumps(out))
        return 1
    if not isinstance(pairs, list):
        out["errors"].append("the pairs file holds no list")
        print(json.dumps(out))
        return 1
    try:
        mod = load_tool(os.path.join(args.tools_dir, "llm-stats"))
    except Exception as e:
        out["errors"].append(f"load_tool: {type(e).__name__}: {e}")
        print(json.dumps(out))
        return 1

    for entry in pairs:
        case = entry.get("case") if isinstance(entry, dict) else None
        model = entry.get("model") if isinstance(entry, dict) else None
        at = f"{case}/{model}"
        try:
            py_side = entry["python"]
            ft_side = entry["flowtilla"]
            nonfinite = entry["nonfinite"]
            restore(py_side, nonfinite["python"], f"{at}: python")
            restore(ft_side, nonfinite["flowtilla"], f"{at}: flowtilla")
        except Exception as e:
            out["errors"].append(f"{at}: {type(e).__name__}: {e}")
            continue
        py = families(mod, py_side, model)
        ft = families(mod, ft_side, model)
        broken = False
        for family in FAMILIES:
            for side_name, value in (("python", py[family]), ("flowtilla", ft[family])):
                if is_error(value):
                    out["errors"].append(f"{at}/{family} ({side_name}): {value['error']}")
                    broken = True
        if broken:
            continue
        for family in FAMILIES:
            compare(family, py[family], ft[family], case, model, out["diffs"])

    out["pairs"] = len(pairs)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())