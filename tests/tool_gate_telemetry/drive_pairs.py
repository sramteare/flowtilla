#!/usr/bin/env python3
"""TM13 round 1 (lane F): layer 1 of the tool gate's telemetry rows.

Runs `llm-stats`' OWN parsing over the TM10 corpus pairs the Rust test
`crates/flowtilla-server/tests/tool_gate_telemetry.rs` writes - one entry
per (case, model): `{case, model, python, flowtilla, nonfinite}`, both sides
the parsed `/metrics` block of one model with their non-finite floats left
as `null` holes and the holes listed as `[pointer, "NaN"|"Infinity"|
"-Infinity"]` entries under `nonfinite` - and compares the four families
the tm13-fields survey lists, field by field:

| family    | the tool's call                                   | what it parses |
| --------- | ------------------------------------------------- | -------------- |
| `counters`| `basalt_counters(side)` (llm-stats ls:128-150)    | the llama.cpp counter names `totals`/`live` map onto |
| `records` | the projection of `side["requests"]` on the keys the tool reads from a record | rec_owner ls:833-847 (`time`, `slot`), slot_last ls:849-889 (`prompt_tokens`, `reused`, `ttft_s`, `output_tokens`, `decode_tok_s`, `drafts_offered`, `drafts_accepted`), total_sample ls:1024-1140 (`duration_s`, `prompt_ms`) |
| `load`    | `resident_load({model: side})` (llm-stats ls:204-217) | the `(active, queued)` pair the Load line shows |
| `engine`  | the engine keys the survey lists (ls:1265-1283, 1503-1507, 1540-1549) | `model`, `version`, `quant`, `kv`, `expert_total`, `slot_cards` |

The comparison is plain Python equality per field, so `0 == 0.0` as the tool
sees them; two NaNs compare equal (Python's own `==` says they do not). A
function the tool lacks is an error entry, not a crash. One JSON object goes
to stdout: `{"pairs": N, "diffs": [...], "errors": [...]}`; every diff names
case, model, family and field with both values (a non-finite value rides as
its `"NaN"`/`"Infinity"`/`"-Infinity"` token, since JSON cannot hold it).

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

# The record keys `llm-stats` reads from a finished record, with the reader
# lines from the tm13-fields survey §1 (the tool's rec_owner / slot_last /
# total_sample): `time` (rec_owner ls:841-843, total_sample ls:1041),
# `slot` (rec_owner ls:846, total_sample ls:1041-1045), `prompt_tokens`
# (slot_last ls:859-866, total_sample ls:1071-1073), `reused` (slot_last
# ls:859, 864-865, total_sample ls:1071), `output_tokens` (slot_last
# ls:874-878, total_sample ls:1065-1067), `ttft_s` (slot_last ls:867-872,
# total_sample ls:1048), `duration_s` (total_sample ls:1048-1050),
# `prompt_ms` (total_sample ls:1053, 1070-1074), `decode_tok_s` (slot_last
# ls:879-883), `drafts_offered` and `drafts_accepted` (slot_last ls:884-887).
RECORD_KEYS = (
    "time",
    "slot",
    "prompt_tokens",
    "reused",
    "output_tokens",
    "ttft_s",
    "duration_s",
    "prompt_ms",
    "decode_tok_s",
    "drafts_offered",
    "drafts_accepted",
)

# The engine keys the survey lists: `model` (ls:1265-1267), `version`
# (ls:1279), `quant` and `kv` (ls:1283), `expert_total` (ls:1503-1507),
# `slot_cards` (ls:1540-1549).
ENGINE_KEYS = ("model", "version", "quant", "kv", "expert_total", "slot_cards")

FAMILIES = ("counters", "records", "load", "engine")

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


def project_records(side):
    """Every element of `side["requests"]` projected on the keys
    `llm-stats` reads from a record; a body whose `requests` is not a list
    carries no rows, as the tool's own `isinstance(list)` gates read it."""
    requests = side.get("requests") if isinstance(side, dict) else None
    requests = requests if isinstance(requests, list) else []
    rows = []
    for record in requests:
        if isinstance(record, dict):
            rows.append({key: record.get(key) for key in RECORD_KEYS})
        else:
            rows.append(record)
    return rows


def project_engine(side):
    eng = side.get("engine") if isinstance(side, dict) else None
    eng = eng if isinstance(eng, dict) else {}
    return {key: eng.get(key) for key in ENGINE_KEYS}


def project_load(result):
    if isinstance(result, tuple) and len(result) == 2:
        return {"active": result[0], "queued": result[1]}
    return {"error": f"TypeError: resident_load() returned {type(result).__name__}, not (active, queued)"}


def families(mod, side, model):
    """The four families, each computed with the tool's own functions; a
    family that raises carries its recorded error, and the run continues."""
    out = {}
    for name, compute in (
        ("counters", lambda: call(mod, "basalt_counters", side)),
        ("records", lambda: project_records(side)),
        ("load", lambda: project_load(call(mod, "resident_load", {model: side}))),
        ("engine", lambda: project_engine(side)),
    ):
        try:
            out[name] = compute()
        except Exception as e:
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    return out


def eq(a, b):
    """Plain Python equality, so `0 == 0.0` as the tool sees them; two NaNs
    compare equal, which Python's own `==` says they do not."""
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def token(value):
    """A non-finite float as the pairs file's token, so the driver's JSON
    output stays JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {key: token(item) for key, item in value.items()}
    if isinstance(value, list):
        return [token(item) for item in value]
    return value


def compare(family, py, ft, case, model, diffs):
    """One family's field-by-field comparison; every differing field is a
    diff entry naming case, model, family and field with both values."""
    def add(field, a, b):
        diffs.append(
            {"case": case, "model": model, "family": family,
             "field": field, "python": token(a), "flowtilla": token(b)}
        )

    if family == "records":
        if len(py) != len(ft):
            add("length", len(py), len(ft))
        for index, (a, b) in enumerate(zip(py, ft)):
            if isinstance(a, dict) and isinstance(b, dict):
                for key in RECORD_KEYS:
                    if not eq(a.get(key), b.get(key)):
                        add(f"{index}.{key}", a.get(key), b.get(key))
            elif not eq(a, b):
                add(str(index), a, b)
        return
    if family == "counters":
        keys = sorted(set(py) | set(ft))
    elif family == "load":
        keys = ("active", "queued")
    else:
        keys = ENGINE_KEYS
    for key in keys:
        if not eq(py.get(key), ft.get(key)):
            add(key, py.get(key), ft.get(key))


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