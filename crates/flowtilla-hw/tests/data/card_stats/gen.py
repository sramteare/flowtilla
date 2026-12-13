#!/usr/bin/env python3
"""Goldens for the host readings (TM1 round 3 item 1, round 5 items 7 and 8).

Runs psutil's own `calculate_avail_vmem` (psutil 7.2.2
psutil/_pslinux.py 243-303) and the public `psutil.virtual_memory`
(psutil 7.2.2 psutil/_pslinux.py 306-430) over the fixture meminfo/zoneinfo
texts under `host/second/`, and records the outputs to
`host/avail_vmem_golden.tsv`. Never edit the golden by hand.

Runs the public `psutil.cpu_percent` (psutil 7.2.2 psutil/__init__.py
1789-1840) over pairs of fixture `stat` texts under `host/second/` - primed
by a first call on the first sample, then measured on the second, as the
telemetry sampler's two reads do - and records the percents to
`host/cpu_percent_golden.tsv`.

`psutil.PROCFS_PATH` is patched to a per-case directory holding the fixture's
`meminfo` (and `zoneinfo` when the case has one) or `stat` - psutil's
documented knob, `get_procfs_path` returning `psutil.PROCFS_PATH` (psutil 7.2.2
psutil/_common.py 752-754). `_pslinux.PAGESIZE` is patched to 4096 so the
goldens do not depend on the machine's page size; the Rust side fixes its
`PAGE_SIZE` constant to 4096 as well. `_pslinux.CLOCK_TICKS` is not patched:
it is `os.sysconf("SC_CLK_TCK")` (psutil 7.2.2 psutil/_pslinux.py 75), 100 on
Linux, and the CPU goldens assert it is 100, the value the Rust side fixes to.

The reference tree comes from the BASALT_REF env var only (no default); the
venv under it provides psutil. Run with the venv's interpreter:

    BASALT_REF=<basalt tree> <basalt tree>/.venv/bin/python -I gen.py
"""

import os
import shutil
import sys
from pathlib import Path

ref = os.environ.get("BASALT_REF")
if not ref:
    sys.exit("BASALT_REF must point at the reference tree; no default path")

here = Path(__file__).resolve().parent
for site in sorted((Path(ref) / ".venv" / "lib").glob("python*/site-packages")):
    sys.path.insert(0, str(site))
try:
    import psutil
    from psutil import _pslinux
except ImportError as err:  # pragma: no cover - environment problem
    sys.exit(f"psutil not importable from {ref}'s venv: {err}")

PAGE_SIZE = 4096
_pslinux.PAGESIZE = PAGE_SIZE

# (case, meminfo fixture under host/second/, zoneinfo fixture or None).
CASES = [
    ("pagecache_beats_negative_free", "meminfo_avail", "zoneinfo"),
    ("negative_clamps_to_zero", "meminfo_neg", "zoneinfo"),
    ("missing_zoneinfo_falls_back", "meminfo_avail", None),
    ("missing_sreclaimable_falls_back", "meminfo_noslab", "zoneinfo"),
    # Round 5 item 8: the watermark path with SReclaimable > 0, so the slab
    # adjustment of `calculate_avail_vmem` (psutil 7.2.2 psutil/_pslinux.py
    # 302) is part of the answer; the two SReclaimable-0 cases above are not
    # sensitive to it.
    ("slab_counts_on_the_watermark", "meminfo_slab", "zoneinfo"),
]

# Round 5 item 7: `cpu_percent` at a large base (every field 98765430, the
# psutil CPU times of _pslinux.py 512 are `float(x) / CLOCK_TICKS` before the
# delta, so the two samples' conversions each round), where the float delta
# lands on the other side of the `round(x, 1)` tie than the exact ticks:
# busy 1 / idle 399 is 0.3 for psutil where exact ticks give 0.25 -> 0.2, and
# busy 3 / idle 397 is 0.7 where they give 0.75 -> 0.8. (case, first stat
# fixture, second stat fixture).
CPU_CASES = [
    ("big_base_busy1_idle399", "stat_float_first", "stat_float_busy1"),
    ("big_base_busy3_idle397", "stat_float_first", "stat_float_busy3"),
]

# Item 5: the values Python's `round(x, 1)` must agree with (psutil 7.2.2
# psutil/__init__.py 1840 `round(busy_perc, 1)`). `round1` is private, and
# `0.35` is not reachable as `busy / (busy + idle) * 100` for integers - no
# `busy` up to 20000 has an `idle` whose product is the exact double (the
# rounding window around `busy * 100 / 0.35` holds no integer) - so the
# goldens record the pairs Python's own `round` answers for the literals
# and the unit test in card_stats.rs calls `round1` with them directly.
ROUND_TARGETS = [0.25, 0.35, 0.15, 2.675]


def parse_meminfo(text):
    """`virtual_memory`'s own parse (psutil 7.2.2 psutil/_pslinux.py 316-319)."""
    mems = {}
    for line in text.splitlines():
        fields = line.split()
        if fields:
            mems[fields[0].encode()] = int(fields[1]) * 1024
    return mems


def main():
    # Scratch under the workspace root's git-ignored `target/`, never under a
    # crate's own `target/` (which git does not ignore).
    work = here.parents[4] / "target" / "gen-proc"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    lines = [
        "# golden: psutil 7.2.2 calculate_avail_vmem + virtual_memory,",
        f"# PAGESIZE patched to {PAGE_SIZE}; PROCFS_PATH patched per case.",
        "# root: tests/data/card_stats (the meminfo/zoneinfo paths are",
        "# relative to it; '-' means the file is not part of the case).",
        "# case\tmeminfo\tzoneinfo\tavail_raw\tavail_clamped\tused\ttotal\tcached",
    ]
    for name, meminfo, zoneinfo in CASES:
        case_dir = work / name
        case_dir.mkdir()
        shutil.copy(here / "host" / "second" / meminfo, case_dir / "meminfo")
        if zoneinfo is not None:
            shutil.copy(here / "host" / "second" / zoneinfo, case_dir / "zoneinfo")

        psutil.PROCFS_PATH = str(case_dir)
        assert (case_dir / "meminfo").exists()
        assert (case_dir / "zoneinfo").exists() == (zoneinfo is not None)

        text = (case_dir / "meminfo").read_text()
        mems = parse_meminfo(text)
        avail_raw = _pslinux.calculate_avail_vmem(mems)

        vm = psutil.virtual_memory()

        lines.append(
            "\t".join(
                str(value)
                for value in (
                    name,
                    f"host/second/{meminfo}",
                    f"host/second/{zoneinfo}" if zoneinfo is not None else "-",
                    avail_raw,
                    vm.available,
                    vm.used,
                    vm.total,
                    vm.cached,
                )
            )
        )

    out = here / "host" / "avail_vmem_golden.tsv"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(CASES)} cases to {out.relative_to(here.parent.parent.parent)}")

    # Round 5 item 7: the cpu percent goldens. The Rust side fixes its
    # CLOCK_TICKS to 100; psutil took it from `os.sysconf("SC_CLK_TCK")`
    # (psutil 7.2.2 psutil/_pslinux.py 75) at import - assert they agree.
    assert _pslinux.CLOCK_TICKS == 100, f"SC_CLK_TCK is {_pslinux.CLOCK_TICKS}, not 100"
    cpu_lines = [
        "# golden: psutil 7.2.2 cpu_percent, PROCFS_PATH patched per sample,",
        f"# CLOCK_TICKS {int(_pslinux.CLOCK_TICKS)}.",
        "# root: tests/data/card_stats (the stat paths are relative to it).",
        "# case\tfirst_stat\tsecond_stat\tcpu_percent",
    ]
    for name, first, second in CPU_CASES:
        d1, d2 = work / (name + ".first"), work / (name + ".second")
        d1.mkdir()
        d2.mkdir()
        shutil.copy(here / "host" / "second" / first, d1 / "stat")
        shutil.copy(here / "host" / "second" / second, d2 / "stat")
        psutil.PROCFS_PATH = str(d1)
        psutil.cpu_percent()  # the priming read, as the sampler's first read
        psutil.PROCFS_PATH = str(d2)
        percent = psutil.cpu_percent()
        cpu_lines.append("\t".join((name, f"host/second/{first}", f"host/second/{second}", repr(percent))))
    out = here / "host" / "cpu_percent_golden.tsv"
    out.write_text("\n".join(cpu_lines) + "\n")
    print(f"wrote {len(CPU_CASES)} cases to {out.relative_to(here.parent.parent.parent)}")

    round_lines = [
        "# golden: Python's round(x, 1) (psutil 7.2.2 psutil/__init__.py 1840",
        "# `round(busy_perc, 1)`), recorded from this venv's Python, by repr.",
        "# root: tests/data/card_stats.",
        "# target\trounded",
    ]
    for target in ROUND_TARGETS:
        round_lines.append(f"{target!r}\t{round(target, 1)!r}")
    out = here / "host" / "round_golden.tsv"
    out.write_text("\n".join(round_lines) + "\n")
    print(f"wrote {len(ROUND_TARGETS)} cases to {out.relative_to(here.parent.parent.parent)}")


if __name__ == "__main__":
    main()