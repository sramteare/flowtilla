#!/usr/bin/env python3
"""Golden fixtures for the Prometheus text renderer (lane F, TM3).

The Python reference tree is taken from the environment and nowhere else:
$BASALT_REF must name the basalt @ 0db0a4faa checkout (the one with
serve/prometheus.py). There is no default path - the tool refuses to guess
one.

Usage:
    BASALT_REF=<basalt tree> python3 -I crates/flowtilla-server/tests/data/prom_tm3/gen.py

Writes next to this file (relative to it, never absolute):
    cases/<name>.json  {"entries": [[metrics, snapshot], ...], "expected": "<text>"}
                       One file per case. `expected` is exactly what
                       serve.prometheus.render_prometheus returned for the
                       entries, recorded as produced - never filtered or mapped.
    wants.json         {"cases": [{"accept": <str|null>, "format": <str|null>,
                                   "expected": <bool>}, ...],
                       "content_type": <str>}
                       `expected` is exactly what serve.prometheus.
                       wants_prometheus returned; `content_type` is exactly
                       serve.prometheus.CONTENT_TYPE, which a test pins the
                       Rust const against.

The snapshots are built by calling the real PromStats().record(...) and
snapshot(), then - exactly as Service.prom_snapshot does it
(serve/service.py 1253-1263) - `snap.update(console.prom_totals())` and
`snap["conversation_totals"] = dict(ct)` on the returned dict, using the
shapes serve/engine/console.py 262-268 gives. The generator calls the
reference's public entry points - PromStats, record, snapshot,
render_prometheus, wants_prometheus - and nothing else; it never touches
private state or helpers.

The three snapshot-side families (basalt_expert_lookups_total,
basalt_draft_position_offered/accepted_total and the three
basalt_conversation_cache_restore*_total counters) are covered by the
snapshot_families* cases: their values enter the snapshot dict the way the
real router puts them there, so the goldens pin both the rendering and the
exact output position of each family.

The NaN/+-Inf cases store "NaN"/"Infinity"/"-Infinity" as JSON strings:
serde_json does not parse Python's bare NaN/Infinity tokens, and Python's
float(str) coercion (which the renderer applies, serve/prometheus.py 334)
accepts those strings, so the rendered text is identical to a native
NaN/+-Inf while the case file stays valid JSON.
"""
import json
import os
import sys

REF = os.environ.get("BASALT_REF")
if not REF:
    sys.exit("BASALT_REF must name the basalt @ 0db0a4faa tree "
             "(the one with serve/prometheus.py); there is no default path")

sys.path.insert(0, REF)

# The reference's public entry points, in the order a real /metrics request
# makes them (serve/handler.py 519-530): build the per-service snapshot with
# PromStats.record/snapshot, then render the (metrics, snapshot) pairs.
# CONTENT_TYPE is the exposition header the handler sends with the text.
from serve.prometheus import CONTENT_TYPE, PromStats, render_prometheus, wants_prometheus

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.path.join(HERE, "cases")

# The Accept headers a stock Prometheus scraper sends, verbatim from the brief.
# UNVERIFIED against the Prometheus source: no Prometheus source was available
# to check.
PROM_2X_ACCEPT = (
    "application/openmetrics-text;version=1.0.0,"
    "application/openmetrics-text;version=0.0.1;q=0.75,"
    "text/plain;version=0.0.4;q=0.5,*/*;q=0.1"
)
PROM_3X_ACCEPT = (
    "application/openmetrics-text;version=1.0.0;escaping=allow-utf-8,"
    "application/openmetrics-text;version=0.0.1;q=0.9,"
    "text/plain;version=1.0.0;escaping=allow-utf-8;q=0.8,"
    "text/plain;version=0.0.4;q=0.7,*/*;q=0.1"
)


def rec(finish, ttft_s=None, duration_s=None, decode_ms=None, output_tokens=0,
        drafts_offered=None, drafts_accepted=None):
    """One PromStats.record(...) call, keyword for keyword."""
    return {
        "finish": finish,
        "ttft_s": ttft_s,
        "duration_s": duration_s,
        "decode_ms": decode_ms,
        "output_tokens": output_tokens,
        "drafts_offered": drafts_offered,
        "drafts_accepted": drafts_accepted,
    }


def stats(*records):
    """A real snapshot: PromStats() fed through record(...), nothing else."""
    p = PromStats()
    for r in records:
        p.record(**r)
    return p.snapshot()


def snapshot_with(*records, expert_lookups=None, accept_pos=None,
                  conversation_totals=None):
    """A real snapshot plus the console-injected keys, built exactly as
    Service.prom_snapshot builds them (serve/service.py 1253-1263):
    PromStats().record(...).snapshot(), then snap.update(console.prom_totals())
    - whose shape serve/engine/console.py 262-268 gives: expert_lookups is a
    tier->int dict or None, accept_pos a list of (accepted, offered) pairs or
    None - and snap["conversation_totals"] = dict(ct) when the engine has one.
    """
    snap = stats(*records)
    snap.update({"expert_lookups": expert_lookups, "accept_pos": accept_pos})
    if conversation_totals is not None:
        snap["conversation_totals"] = dict(conversation_totals)
    return snap


CASES_BUILD = {}


def case(name, entries):
    CASES_BUILD[name] = entries


# ---- the required cases -----------------------------------------------------------------

# An empty metrics dict: every `or {}` default, model "default", empty histograms.
case("empty_metrics", [({}, stats())])

# No entries at all: render joins nothing, so the text is the bare newline.
case("no_entries", [])

# One model, idle, nothing recorded (the shape serve/tests/test_prometheus.py
# test_the_refused_parking_counter uses for "no data").
case("one_model_idle", [(
    {"engine": {"model": "TestModel", "max_context": 4096},
     "live": {"state": "idle"},
     "totals": {}},
    stats(),
)])

# One model with totals; finished reasons recorded out of order (length, stop,
# abort, then "" -> "unknown"); all three histograms observed exactly ON their
# bucket bounds and once above the last bound (ttft 100 > 60, e2e 100000 > 300),
# so the +Inf bucket count differs from counts[len-2].
case("one_model_totals", [(
    {"engine": {"model": "TestModel", "max_context": 4096},
     "live": {"state": "generating", "tok_s": 12.5, "prefill_tok_s_mean": 340.25,
              "queued": 2, "slots": {"active": 1}},
     "totals": {"prompt": 1024, "reused": 256, "written": 512,
                "prompt_ms": 1000000.25, "decode_ms": 1234.5}},
    stats(
        # tpot: 2.0ms / 1 token = 0.002s = TPOT_BUCKETS[0] exactly
        rec("length", ttft_s=0.01, duration_s=0.1, decode_ms=2.0, output_tokens=1,
            drafts_offered=100, drafts_accepted=90),
        # tpot: 1000ms / 1 token = 1.0s = TPOT_BUCKETS[-1] exactly
        rec("stop", ttft_s=0.5, duration_s=300.0, decode_ms=1000.0, output_tokens=1),
        # tpot: 500ms / 2 tokens = 0.25s = TPOT_BUCKETS[6] exactly; ttft above
        # every bound; e2e above every bound
        rec("abort", ttft_s=100.0, duration_s=100000.0, decode_ms=500.0, output_tokens=2),
        # finish "" -> reason "unknown" (serve/prometheus.py 61); no observations
        rec("", ttft_s=None, duration_s=None, decode_ms=None, output_tokens=0),
    ),
)])

# Two entries (a pool / multi-model scrape): the host+GPU hardware families must
# appear ONCE (hw_emitted), the per-model GPU families (expert slots, vram parts)
# per entry; entry A's families come first.
case("two_entries_hw_once", [
    ({"engine": {"model": "ModelA", "max_context": 4096},
      "live": {"state": "idle"},
      "totals": {},
      "hardware": {"gpus": [{"name": "RTX 5080", "mem_used": 100, "mem_total": 16000,
                             "util": 50.0, "temp": 61.0, "power": 120.5,
                             "expert_slots": 4,
                             "vram_parts": {"experts": 1000, "kv": 2000, "other": 300}}],
                   "ram_used": 10000, "ram_total": 64000}},
     stats(rec("stop", ttft_s=0.05, duration_s=1.0, decode_ms=10.0, output_tokens=1))),
    ({"engine": {"model": "ModelB", "max_context": 8192},
      "live": {"state": "idle"},
      "totals": {},
      "hardware": {"gpus": [{"name": "RTX 5090", "mem_used": 200, "mem_total": 32000,
                             "util": 25.0, "temp": 55.0, "power": 220.0}],
                   "ram_used": 20000, "ram_total": 64000}},
     stats()),
])

# The hw_emitted rule's other face: the flag is consumed by the FIRST entry
# even when that entry carries no hardware dict at all, so entry 1's host and
# GPU memory families never render - only entry 1's per-model GPU families do.
case("hw_first_entry_empty", [
    ({"engine": {"model": "A", "max_context": 4096},
      "live": {"state": "idle"},
      "totals": {}},
     stats()),
    ({"engine": {"model": "B", "max_context": 4096},
      "live": {"state": "idle"},
      "totals": {},
      "hardware": {"gpus": [{"name": "RTX 5080", "mem_used": 100, "mem_total": 16000,
                             "expert_slots": 4}],
                   "ram_used": 10000, "ram_total": 64000}},
     stats()),
])

# GPUs with some fields None/missing and names missing or empty: the name falls
# back to hardware_static.gpus[i].name, then to "gpu<i>"; expert_slots 0 and
# ram_used 0 are NOT None, so they are emitted as 0; a vram_parts part that is
# None is skipped; a numeric name goes through str().
case("gpus_partial", [(
    {"engine": {"model": "M", "max_context": 4096},
     "live": {"state": "idle"},
     "totals": {},
     "hardware": {"gpus": [
         {"mem_used": 10, "mem_total": 20},                                    # -> static "RTX 5080"
         {"name": "", "mem_total": 30},                                        # -> no static[1] -> "gpu1"
         {"expert_slots": 0, "vram_parts": {"experts": 5, "kv": None, "other": 7}},  # -> "gpu2"
         {"name": 7, "mem_used": 1},                                           # -> str(7) = "7"
     ],
       "ram_used": 0},
     "hardware_static": {"gpus": [{"name": "RTX 5080"}]}},
    stats(),
)])

# util 0, NaN and +Inf in a float field. 0 passes the `is not None` gate and
# renders "0"; the NaN and +Inf travel as strings because JSON has no NaN/Inf
# literals (see the module docstring): float("NaN")/100 -> "NaN",
# float("Infinity")/100 -> "+Inf".
case("util_specials", [(
    {"engine": {"model": "M", "max_context": 4096},
     "live": {"state": "idle"},
     "totals": {},
     "hardware": {"gpus": [{"name": "zero", "util": 0},
                           {"name": "nan", "util": "NaN"},
                           {"name": "inf", "util": "Infinity"}]}},
    stats(),
)])

# -Inf in float fields read with `float(live.get(..) or 0.0)`: the string
# forms "-Infinity" and "-inf" (JSON has no -Inf literal; see the module
# docstring), both rendering "-Inf".
case("float_specials_neg_inf", [(
    {"engine": {"model": "M", "max_context": 4096},
     "live": {"state": "idle", "tok_s": "-Infinity", "prefill_tok_s_mean": "-inf"},
     "totals": {}},
    stats(),
)])

# str() of a non-string: the model name is a dict and a GPU name a list, so
# the label values are Python's repr of them (single quotes, True/None, the
# float 2.5 as repr). serde_json's preserve_order keeps the dict's key order,
# which is Python's insertion order.
case("repr_names", [(
    {"engine": {"model": {"k": "v", "n": 3}, "max_context": 4096},
     "live": {"state": "idle"},
     "totals": {},
     "hardware": {"gpus": [{"name": ["a", 1, True, None, 2.5],
                            "expert_slots": 2, "mem_used": 100}]}},
    stats(),
)])

# Integers beyond i64: u64::MAX (serde_json keeps its exact digits) and 2**70.
# 2**70 is beyond u64, so serde_json (arbitrary_precision off) hands the
# renderer an f64: Python's int() prints the exact integer, Rust prints the
# f64's own digits (prom.rs's module doc, under rust_differs). The two agree
# only because 2**70 is exactly representable as an f64, so the corpus carries
# no counter that is not - one would render differently on the two sides.
case("huge_counters", [(
    {"engine": {"model": "M", "max_context": 4096},
     "live": {"state": "idle", "queued": 18446744073709551615,
              "slots": {"active": 18446744073709551615}},
     "totals": {"prompt": 1180591620717411303424, "reused": 1, "written": 2}},
    stats(),
)])

# ram_parts in two entries: the larger experts count wins (strictly greater),
# and the winning entry's None parts are skipped.
case("ram_parts_two", [
    ({"engine": {"model": "A", "max_context": 4096},
      "live": {"state": "idle"}, "totals": {},
      "hardware": {"ram_parts": {"experts": 100, "page_cache": 50, "other": 10}}},
     stats()),
    ({"engine": {"model": "B", "max_context": 4096},
      "live": {"state": "idle"}, "totals": {},
      "hardware": {"ram_parts": {"experts": 500, "page_cache": 20, "other": None}}},
     stats()),
])

# Equal experts counts: the tie keeps the FIRST entry's ram_parts (the rule is
# strictly greater).
case("ram_parts_tie", [
    ({"engine": {"model": "A", "max_context": 4096},
      "live": {"state": "idle"}, "totals": {},
      "hardware": {"ram_parts": {"experts": 300, "page_cache": 7, "other": 1}}},
     stats()),
    ({"engine": {"model": "B", "max_context": 4096},
      "live": {"state": "idle"}, "totals": {},
      "hardware": {"ram_parts": {"experts": 300, "page_cache": 8, "other": 2}}},
     stats()),
])

# The comparison at the limit of f64: 2**53 and 2**53+1 are the SAME f64, but
# Python compares the integers exactly, so the SECOND entry (2**53+1) wins -
# an f64 comparison would call it a tie and keep the first.
case("ram_parts_beyond_f64", [
    ({"engine": {"model": "A", "max_context": 4096},
      "live": {"state": "idle"}, "totals": {},
      "hardware": {"ram_parts": {"experts": 9007199254740992, "page_cache": 1, "other": 2}}},
     stats()),
    ({"engine": {"model": "B", "max_context": 4096},
      "live": {"state": "idle"}, "totals": {},
      "hardware": {"ram_parts": {"experts": 9007199254740993, "page_cache": 3, "other": 4}}},
     stats()),
])

# Label values with a backslash, a double quote and a newline: the model name
# (every model_name label) and a finish reason (the finished_reason label).
case("label_escaping", [(
    {"engine": {"model": 'a"b\\c\nd', "max_context": 4096},
     "live": {"state": "idle"},
     "totals": {}},
    stats(rec('a"b\\c'), rec("stop")),
)])

# ---- one case per data-gated family block that the real router feeds from the
# ---- METRICS dict (serve/prometheus.py 200-320).

# basalt_experts_spilled / basalt_experts_spilled_bytes / basalt_experts:
# a dict spill (the real shape from engine info) and a partial dict without
# "bytes" (that family then stays out).
case("spill_experts", [
    ({"engine": {"model": "TestModel", "max_context": 4096,
                 "spill": {"experts": 34, "total": 3072, "bytes": 193273528},
                 "expert_total": 3072},
      "live": {"state": "idle"}, "totals": {}},
     stats()),
    ({"engine": {"model": "Part", "max_context": 4096, "spill": {"experts": 2}},
      "live": {"state": "idle"}, "totals": {}},
     stats()),
])

# basalt_conversation_cache_parked / _bytes / _evictions_total /
# basalt_conversation_parking_refused_total (the real engine conversation dict).
case("conversation_cache", [(
    {"engine": {"model": "M", "max_context": 4096},
     "live": {"state": "idle"},
     "totals": {},
     "conversation": {"parked": 6, "bytes": 13314398618, "evictions": 3, "refused": 942}},
    stats(),
)])

# basalt_decode_gaps_over_bar_total / basalt_decode_gap_last_ms /
# basalt_decode_gap_max_ms / basalt_engine_decode_busy_seconds_total /
# basalt_engine_decode_tokens_total: the real console gaps() dict, including
# the keys the renderer ignores (v, enabled, bar_ms, last, engine_start) and a
# slot whose 9.0 renders as "9" (repr then the ".0" drop).
case("decode_gaps", [(
    {"engine": {"model": "M", "max_context": 4096},
     "live": {"state": "idle"},
     "totals": {},
     "gaps": {"v": 1, "enabled": True, "bar_ms": 50.0,
              "counts": {"window_gpu": 3, "cpu_offload": 1, "kv": 7, "emit": 0,
                         "idle": 2, "command": 0, "other": 0},
              "gap_max_ms": 12.5,
              "last": [{"slot": 2, "card": None, "t": 999.0, "gap_ms": 60.0,
                        "cause": "window_gpu", "site": "decode_window"}],
              "slots": {"0": 12.5, "2": 9.0},
              "decode_busy_s": 3.25, "decode_tokens": 812,
              "engine_start": 996.0}},
    stats(),
)])

# ---- the three snapshot-side families, built the way Service.prom_snapshot
# ---- builds them (see snapshot_with). The values are the ones the reference's
# ---- own tests inject (serve/tests/test_prometheus.py 343 for
# ---- conversation_totals, 367-368 for expert_lookups and accept_pos), and
# ---- 362-363 is its "no restore totals emit none of these" assertion, which
# ---- the _accept_pos_none and _missing_restore_ms cases pin as well. Each
# ---- accept_pos pair is (accepted, offered) and the positions are 1-based.

# All three present, plus the metrics-side conversation dict, so the golden
# pins the exact output position of every family: the expert-lookup tiers and
# the draft-position counters right after the engine facts, the three restore
# counters right after the conversation-cache families and before the gaps.
case("snapshot_families", [(
    {"engine": {"model": "M", "max_context": 4096},
     "live": {"state": "idle"},
     "totals": {},
     "conversation": {"parked": 6, "bytes": 13314398618, "evictions": 3, "refused": 942}},
    snapshot_with(
        rec("stop", ttft_s=0.05, duration_s=1.0, decode_ms=10.0, output_tokens=1,
            drafts_offered=9, drafts_accepted=7),
        expert_lookups={"vram": 800, "peer": 100, "ram": 80, "ssd": 20},
        accept_pos=[[90, 100], [60, 100], [20, 80]],
        conversation_totals={"restores": 2, "restored_tokens": 200000, "restored_ms": 1250.5},
    ),
)])

# One expert-lookup tier None (the console's _expert_totals has no entry for
# that tier): that tier's sample stays out, the other three still render.
case("snapshot_families_tier_none", [(
    {"engine": {"model": "M", "max_context": 4096},
     "live": {"state": "idle"},
     "totals": {}},
    snapshot_with(
        expert_lookups={"vram": 800, "peer": None, "ram": 80, "ssd": 20},
        accept_pos=[[90, 100], [60, 100]],
        conversation_totals={"restores": 2, "restored_tokens": 200000, "restored_ms": 1250.5},
    ),
)])

# A key that is not one of the four tiers: the reference loops over
# ("vram", "peer", "ram", "ssd") and reads only those (basalt @ 0db0a4faa
# serve/prometheus.py 241-247), so "x" is never looked at and a list value
# there cannot raise - only the vram sample renders.
case("snapshot_families_extra_tier", [(
    {"engine": {"model": "M", "max_context": 4096},
     "live": {"state": "idle"},
     "totals": {}},
    snapshot_with(
        expert_lookups={"vram": 1, "x": [1]},
    ),
)])

# accept_pos None (the console had no draft positions): neither draft-position
# family renders at all, the other two snapshot families still do.
case("snapshot_families_accept_pos_none", [(
    {"engine": {"model": "M", "max_context": 4096},
     "live": {"state": "idle"},
     "totals": {}},
    snapshot_with(
        expert_lookups={"vram": 800, "peer": 100, "ram": 80, "ssd": 20},
        accept_pos=None,
        conversation_totals={"restores": 2, "restored_tokens": 200000, "restored_ms": 1250.5},
    ),
)])

# conversation_totals without restored_ms: the restore-seconds counter still
# renders, as float(None or 0.0) / 1000.0 = 0.
case("snapshot_families_missing_restore_ms", [(
    {"engine": {"model": "M", "max_context": 4096},
     "live": {"state": "idle"},
     "totals": {}},
    snapshot_with(
        expert_lookups={"vram": 800, "peer": 100, "ram": 80, "ssd": 20},
        accept_pos=[[90, 100]],
        conversation_totals={"restores": 1, "restored_tokens": 5000},
    ),
)])

# ---- the wants_prometheus matrix (expected values from the real function) ----

WANTS_CASES = [
    (None, None),                                                     # no header
    ("*/*", None),
    ("text/plain", None),
    ("application/json", None),
    ("text/plain;q=0.5, application/json", None),
    ("application/json;q=0.5, text/plain;q=0.5", None),               # tie -> Prometheus
    ("application/openmetrics-text; version=1.0.0", None),
    ("text/plain;q=0", None),                                         # q=0 skipped
    ("text/plain;q=abc", None),                                       # bad q -> 0.0
    ("TEXT/PLAIN", None),                                             # uppercase MIME
    ("text/plain;q=1_0", None),                                       # float("1_0") = 10.0
    ("text/plain;q= 0.5", None),                                      # float(" 0.5") = 0.5
    ("text/plain;q=nan", None),                                       # q = nan: not skipped, max keeps -1.0
    ("text/plain;q=+0.5", None),                                      # float("+0.5") = 0.5
    (None, "prometheus"),
    (None, "prom"),
    (None, "openmetrics"),
    (None, "PROM"),
    (None, "json"),
    ("application/json", "prometheus"),                               # query wins over Accept
    (PROM_2X_ACCEPT, None),
    (PROM_3X_ACCEPT, None),
]


def main():
    os.makedirs(CASES, exist_ok=True)
    for name in sorted(CASES_BUILD):
        entries = CASES_BUILD[name]
        expected = render_prometheus(entries)
        payload = {"entries": [list(e) for e in entries], "expected": expected}
        path = os.path.join(CASES, name + ".json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1, sort_keys=False)
            f.write("\n")
        print(f"wrote {os.path.relpath(path, HERE)} ({len(expected)} bytes of text)")

    wants = {"cases": [{"accept": accept, "format": fmt,
                        "expected": wants_prometheus(accept, fmt)}
                       for accept, fmt in WANTS_CASES],
             "content_type": CONTENT_TYPE}
    path = os.path.join(HERE, "wants.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(wants, f, indent=1)
        f.write("\n")
    print(f"wrote {os.path.relpath(path, HERE)} ({len(wants['cases'])} cases)")


if __name__ == "__main__":
    main()