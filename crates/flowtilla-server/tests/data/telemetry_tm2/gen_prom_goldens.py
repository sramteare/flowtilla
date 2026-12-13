#!/usr/bin/env python3
"""Generate the TM2 telemetry golden file by CALLING the Python reference.

Every expected value comes from a call into serve.prometheus of the reference
tree named by BASALT_REF: Histogram.observe/Histogram.snapshot for the bucket
cases, PromStats.record/PromStats.snapshot for the per-model cases, in the
order a real request makes them. Nothing here re-implements, filters or edits
the reference's numbers; the file is written next to this script and read by
crates/flowtilla-server/tests/telemetry_tm2.rs.

The golden records Python's own snapshot shapes exactly: a Histogram snapshot
is the four-element array [buckets, counts, sum, count] (prometheus.py 37-38)
and a PromStats snapshot is the dict prometheus.py 68-76 returns. Non-finite
values appear only in the case inputs (never in a Python output) and are
written as the strings "NaN", "Infinity", "-Infinity": JSON has no token for
them, and serde_json refuses the bare tokens Python's json would emit.

Usage:
  BASALT_REF=/path/to/basalt python3 -I <this script> [--check]

--check regenerates in memory and fails when the file on disk differs.
"""

from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(HERE, "prom_goldens.json")

# The values every histogram family observes. They cover what the Rust side
# must treat exactly as prometheus.py 27-35 does: 0, a bound exactly, values
# below the first bound, above the last, and the skipped ones (NaN, +Inf,
# -Inf, negative).
HISTOGRAM_CASES = [
    (
        "ttft",
        [
            0.0,
            0.01,
            0.025,
            0.5,
            1.0,
            60.0,
            0.001,
            100.0,
            float("nan"),
            float("inf"),
            float("-inf"),
            -1.0,
            -0.5,
        ],
    ),
    (
        "e2e",
        [
            0.1,
            0.25,
            5.0,
            300.0,
            301.0,
            0.05,
            float("inf"),
            float("nan"),
            -1.0,
        ],
    ),
    (
        "tpot",
        [
            0.002,
            0.005,
            0.01,
            1.0,
            0.001,
            2.0,
            0.0,
            float("-inf"),
            float("nan"),
            -1.0,
        ],
    ),
]

# The PromStats.record cases: the empty finish that counts as "unknown"
# (prometheus.py 55), the tpot rule's edges (61-62), the falsy drafts skip
# (63-66) and the None latencies (57-60).
RECORD_CASES = [
    {
        "note": "the empty finish counts as unknown, in first-seen order",
        "calls": [
            {
                "finish": "",
                "ttft_s": 0.5,
                "duration_s": 1.0,
                "decode_ms": 10.0,
                "output_tokens": 20,
                "drafts_offered": None,
                "drafts_accepted": None,
            },
            {
                "finish": "stop",
                "ttft_s": 0.02,
                "duration_s": 2.0,
                "decode_ms": 30.0,
                "output_tokens": 10,
                "drafts_offered": None,
                "drafts_accepted": None,
            },
            {
                "finish": "",
                "ttft_s": None,
                "duration_s": None,
                "decode_ms": 0.0,
                "output_tokens": 5,
                "drafts_offered": None,
                "drafts_accepted": None,
            },
        ],
    },
    {
        "note": "the tpot rule observes nothing at output_tokens 0, decode_ms 0, None or below",
        "calls": [
            {
                "finish": "stop",
                "ttft_s": None,
                "duration_s": None,
                "decode_ms": 5.0,
                "output_tokens": 0,
                "drafts_offered": None,
                "drafts_accepted": None,
            },
            {
                "finish": "stop",
                "ttft_s": None,
                "duration_s": None,
                "decode_ms": 0.0,
                "output_tokens": 5,
                "drafts_offered": None,
                "drafts_accepted": None,
            },
            {
                "finish": "stop",
                "ttft_s": None,
                "duration_s": None,
                "decode_ms": None,
                "output_tokens": 5,
                "drafts_offered": None,
                "drafts_accepted": None,
            },
            {
                "finish": "stop",
                "ttft_s": None,
                "duration_s": None,
                "decode_ms": -3.0,
                "output_tokens": 5,
                "drafts_offered": None,
                "drafts_accepted": None,
            },
            {
                "finish": "stop",
                "ttft_s": None,
                "duration_s": None,
                "decode_ms": 8.0,
                "output_tokens": 4,
                "drafts_offered": None,
                "drafts_accepted": None,
            },
        ],
    },
    {
        "note": "the falsy drafts counters skip, and None latencies observe nothing",
        "calls": [
            {
                "finish": "length",
                "ttft_s": None,
                "duration_s": None,
                "decode_ms": None,
                "output_tokens": 0,
                "drafts_offered": 3,
                "drafts_accepted": 1,
            },
            {
                "finish": "length",
                "ttft_s": None,
                "duration_s": None,
                "decode_ms": None,
                "output_tokens": 0,
                "drafts_offered": 0,
                "drafts_accepted": None,
            },
        ],
    },
    {
        "note": "a negative ttft is skipped, a zero duration is observed, and one second per token lands on the last tpot bound",
        "calls": [
            {
                "finish": "error",
                "ttft_s": -1.0,
                "duration_s": 0.0,
                "decode_ms": 1000.0,
                "output_tokens": 1,
                "drafts_offered": None,
                "drafts_accepted": None,
            },
        ],
    },
]


def reference_prometheus():
    """The reference module, imported from the tree BASALT_REF names."""
    ref = os.environ.get("BASALT_REF")
    if not ref:
        sys.exit(
            "BASALT_REF must name the basalt reference tree (the one holding "
            "serve/); the generator never guesses a path"
        )
    sys.path.insert(0, ref)
    from serve import prometheus

    return prometheus


def encode_input(value):
    """One case input: the float as JSON carries it, or the string for the
    non-finite ones JSON cannot carry."""
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    return value


def build(prometheus):
    """The golden document: every value from a call into the reference."""
    histograms = []
    for family, values in HISTOGRAM_CASES:
        buckets = getattr(prometheus, f"{family.upper()}_BUCKETS")
        hist = prometheus.Histogram(buckets)
        for value in values:
            hist.observe(value)
        out_buckets, counts, total, count = hist.snapshot()
        histograms.append(
            {
                "family": family,
                "values": [encode_input(value) for value in values],
                "expected": [list(out_buckets), counts, total, count],
            }
        )

    records = []
    for case in RECORD_CASES:
        stats = prometheus.PromStats()
        for call in case["calls"]:
            stats.record(
                finish=call["finish"],
                ttft_s=call["ttft_s"],
                duration_s=call["duration_s"],
                decode_ms=call["decode_ms"],
                output_tokens=call["output_tokens"],
                drafts_offered=call["drafts_offered"],
                drafts_accepted=call["drafts_accepted"],
            )
        records.append(
            {
                "note": case["note"],
                "calls": case["calls"],
                "expected": stats.snapshot(),
            }
        )

    return {
        "source": (
            "basalt @ 0db0a4faa serve/prometheus.py 12-14 (buckets), "
            "18-38 (Histogram), 41-76 (PromStats)"
        ),
        "histograms": histograms,
        "records": records,
    }


def render(document):
    return json.dumps(document, indent=1, ensure_ascii=False) + "\n"


def main():
    prometheus = reference_prometheus()
    text = render(build(prometheus))
    if "--check" in sys.argv:
        current = None
        if os.path.exists(OUT_PATH):
            with open(OUT_PATH) as handle:
                current = handle.read()
        if current != text:
            sys.exit(
                "prom_goldens.json differs from what the reference produces; "
                "regenerate it"
            )
        print("prom_goldens.json matches the reference")
        return
    with open(OUT_PATH, "w") as handle:
        handle.write(text)
    print(f"wrote {os.path.relpath(OUT_PATH)}")


if __name__ == "__main__":
    main()
