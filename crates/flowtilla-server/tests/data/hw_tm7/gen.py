#!/usr/bin/env python3
"""Golden fixtures for the hardware sampler (lane E, TM7).

The Python reference tree is taken from the environment and nowhere else:
$BASALT_REF must name the basalt @ 0db0a4faa checkout (the one with
serve/util/telemetry.py). There is no default path - the tool refuses to guess
one.

Usage:
    BASALT_REF=<basalt tree> python3 -I crates/flowtilla-server/tests/data/hw_tm7/gen.py [--check]

Writes next to this file (relative to it, never absolute):
    goldens/NN-<name>.json
        {"name": <str>,
         "ticks":  [the dict sample() returned, per tick, as Python built it],
         "static": telemetry.static,
         "expected": [snapshot() after each record]}
        One file per case. `expected` is exactly what serve.util.telemetry.
        Telemetry.snapshot() returned for the ticks, recorded as produced -
        never filtered or mapped. NaN/+-Inf never appear (json.dumps runs with
        allow_nan=False, so a stray NaN would raise rather than be written).

--check regenerates every case in memory and compares it byte for byte with
the file on disk; it exits 1 on any difference or missing file and writes
nothing.

The generator drives only the reference's public entry points -
Telemetry(extra=..., gpu_indices=..., gpu_factory=...), .sample(), .record(s),
.snapshot() - and never touches private state or helpers. The environment is
made deterministic before each case is constructed:

  * sys.modules["psutil"] is a small fake of the generator's own
    (cpu_percent(interval=None, percpu=False), virtual_memory() with
    total/available/cached, disk_io_counters() with read_bytes,
    cpu_count(logical=False)), fed from the case script's per-tick figures;
  * telemetry.time.monotonic is a scripted clock - the per-tick "clock" value,
    so Telemetry._disk() sees the seconds the case script gives it
    (basalt @ 0db0a4faa serve/util/telemetry.py 306-322);
  * telemetry._cpu_name returns "Test CPU" (telemetry.py 212-221);
  * telemetry.os.cpu_count returns 8 (telemetry.py 293);
  * telemetry.threading.Thread is a stub whose start() does nothing, so the
    reference's background _loop (telemetry.py 302-303, 350-352) never races
    the script.

The per-case fake gpu reader answers ok(), read() (the case's dict, or raises
for an unreadable card), name(), bus_id(), driver_version(), cuda_version() -
the surface Telemetry.__init__ and sample() use (telemetry.py 279-296,
326-331).

Every figure the Rust side models as a float is a Python float here, and every
figure it models as an integer is a Python int, so the goldens' int/float
distinction (which serde_json's preserve_order Map and Number keep) is exactly
the one `HwState` rebuilds from `CardStats`/`HostStats`/`Extra`.
"""
import json
import os
import sys
import types

REF = os.environ.get("BASALT_REF")
if not REF:
    sys.exit("BASALT_REF must name the basalt @ 0db0a4faa tree "
             "(the one with serve/util/telemetry.py); there is no default path")

sys.path.insert(0, REF)

from serve.util import telemetry  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
GOLDENS = os.path.join(HERE, "goldens")
CHECK = "--check" in sys.argv[1:]

# The deterministic environment's fixed figures.
CPU_NAME = "Test CPU"
THREADS = 8

# The sentinel a card's read() raises for on a tick it cannot be read.
RAISE = "raise"

# The current tick's figures, read by the fake psutil, the scripted clock and
# the fake gpu readers. Set per tick before sample() is called.
CURRENT = {"host": None, "extra": None, "tick": 0}


class FakeGpu:
    """One card reader: the surface Telemetry uses (basalt @ 0db0a4faa
    serve/util/telemetry.py 279-296, 326-331). read() answers the case's dict
    for the current tick, or raises for a card that cannot be read."""

    def __init__(self, spec):
        self.spec = spec

    def ok(self):
        return bool(self.spec["ok"])

    def read(self):
        reading = self.spec["reads"][CURRENT["tick"]]
        if reading is RAISE:
            raise RuntimeError("card is unreadable on this tick")
        return dict(reading)

    def name(self):
        return self.spec["name"]

    def bus_id(self):
        return self.spec["bus"]

    def driver_version(self):
        return self.spec.get("driver")

    def cuda_version(self):
        return self.spec.get("cuda")


def fake_psutil(cores):
    """The psutil stub: the four calls Telemetry makes (basalt @ 0db0a4faa
    serve/util/telemetry.py 292, 306-322, 334-345), fed from CURRENT["host"]."""
    mod = types.ModuleType("psutil")

    def cpu_percent(interval=None, percpu=False):
        host = CURRENT["host"]
        if percpu:
            return [float(x) for x in host["cpu_cores"]]
        return float(host["cpu"])

    def virtual_memory():
        vm = CURRENT["host"]["vm"]
        return types.SimpleNamespace(total=vm["total"], available=vm["available"],
                                     cached=vm["cached"])

    def disk_io_counters():
        return types.SimpleNamespace(read_bytes=CURRENT["host"]["read_bytes"])

    def cpu_count(logical=True):
        return cores

    mod.cpu_percent = cpu_percent
    mod.virtual_memory = virtual_memory
    mod.disk_io_counters = disk_io_counters
    mod.cpu_count = cpu_count
    return mod


class ThreadStub:
    """threading.Thread stand-in: start() does nothing, so Telemetry's
    background _loop never runs and the script drives sampling alone."""

    def __init__(self, target=None, daemon=None, *args, **kwargs):
        self.target = target

    def start(self):
        pass


def install_environment(cores):
    """Patch the module attributes Telemetry reads; return the originals so
    restore_environment can put them back."""
    original = {"psutil": sys.modules.get("psutil")}
    sys.modules["psutil"] = fake_psutil(cores)
    original["monotonic"] = telemetry.time.monotonic
    telemetry.time.monotonic = lambda: float(CURRENT["host"]["clock"])
    original["_cpu_name"] = telemetry._cpu_name
    telemetry._cpu_name = lambda: CPU_NAME
    original["os_cpu_count"] = telemetry.os.cpu_count
    telemetry.os.cpu_count = lambda: THREADS
    original["Thread"] = telemetry.threading.Thread
    telemetry.threading.Thread = ThreadStub
    return original


def restore_environment(original):
    if original["psutil"] is None:
        sys.modules.pop("psutil", None)
    else:
        sys.modules["psutil"] = original["psutil"]
    telemetry.time.monotonic = original["monotonic"]
    telemetry._cpu_name = original["_cpu_name"]
    telemetry.os.cpu_count = original["os_cpu_count"]
    telemetry.threading.Thread = original["Thread"]


def gpu_read(**overrides):
    """One card read(): a GPU_KEYS dict (basalt @ 0db0a4faa
    serve/util/telemetry.py 256-257), integer figures as Python ints and
    float figures as Python floats, so the golden's types match the Rust
    CardStats fields the sampler fills them from."""
    base = {"util": 0, "mem_used": 0, "mem_total": 0, "temp": 0,
            "power": 0.0, "power_limit": 0.0, "pcie_gen": 0, "pcie_gen_max": 0,
            "pcie_width": 0, "pcie_rx_mb": 0.0, "pcie_tx_mb": 0.0,
            "sm_clock": 0, "mem_clock": 0, "throttle": None}
    base.update(overrides)
    return base


def host_tick(clock, read_bytes, cpu, cpu_cores, vm, extra=None):
    """One tick's host figures and (optionally) the extra() dict. The extra
    dict's key order is tok_s, prefill_tok_s_mean, slot_tok_s - the order the
    Rust Extra struct's fields are emitted in."""
    tick = {"clock": float(clock), "read_bytes": int(read_bytes),
            "cpu": float(cpu), "cpu_cores": [float(x) for x in cpu_cores],
            "vm": {"total": int(vm[0]), "available": int(vm[1]),
                   "cached": int(vm[2])}}
    if extra is not None:
        tick["extra"] = extra
    return tick


def run_case(name, cores, gpu_indices, cards, ticks, with_extra):
    """Drive one Telemetry through its public entry points and return the
    golden dict. cards maps each index to its spec; ticks are the per-tick
    host figures; with_extra selects Telemetry(extra=<the tick's dict>) over
    Telemetry(extra=None)."""
    original = install_environment(cores)
    try:
        tel = telemetry.Telemetry(
            extra=(lambda: CURRENT["extra"]) if with_extra else None,
            gpu_indices=gpu_indices,
            gpu_factory=lambda index: FakeGpu(cards[index]),
        )
        static = dict(tel.static)
        out_ticks = []
        out_expected = []
        for i, tick in enumerate(ticks):
            CURRENT["tick"] = i
            CURRENT["host"] = tick
            CURRENT["extra"] = tick.get("extra", {})
            s = tel.sample()
            out_ticks.append(s)
            tel.record(s)
            out_expected.append(tel.snapshot())
        return {"name": name, "ticks": out_ticks, "static": static,
                "expected": out_expected}
    finally:
        restore_environment(original)


# ------------------------------------------------------------------------------------------------ the cases

VM = (34359738368, 8589934592, 4294967296)  # total, available, cached (bytes)
CORES = [10.5, 20.25, 5.0, 15.125]

# (01) two cards, three ticks: the floats that need _r2 ride in extra (tok_s,
# prefill_tok_s_mean) and in the per-card power series; the integer figures
# (util, temp, the pcie figures, the clocks, the RAM) pass through _r2 whole.
CASE_01 = run_case(
    "two-cards-r2", 4, [0, 1],
    {
        0: {"ok": True, "name": "Test GPU 0", "bus": "0000:01:00.0",
            "driver": "550.54.14", "cuda": "12.4",
            "reads": [
                gpu_read(util=55, mem_used=1073741824, mem_total=8589934592,
                         temp=45, power=250.126, power_limit=300.0, pcie_gen=4,
                         pcie_gen_max=4, pcie_width=16, pcie_rx_mb=12.5,
                         pcie_tx_mb=7.25, sm_clock=1500, mem_clock=7001,
                         throttle=""),
                gpu_read(util=77, mem_used=2147483648, mem_total=8589934592,
                         temp=60, power=251.5, power_limit=300.0, pcie_gen=4,
                         pcie_gen_max=4, pcie_width=16, pcie_rx_mb=20.125,
                         pcie_tx_mb=9.5, sm_clock=1800, mem_clock=7001,
                         throttle="power cap"),
                gpu_read(util=33, mem_used=536870912, mem_total=8589934592,
                         temp=38, power=120.25, power_limit=300.0, pcie_gen=1,
                         pcie_gen_max=4, pcie_width=16, pcie_rx_mb=3.5,
                         pcie_tx_mb=1.25, sm_clock=405, mem_clock=405,
                         throttle=None),
            ]},
        1: {"ok": True, "name": "Test GPU 1", "bus": "0000:02:00.0",
            "driver": "550.54.15", "cuda": "12.4",
            "reads": [
                gpu_read(util=40, mem_used=3221225472, mem_total=8589934592,
                         temp=50, power=180.5, power_limit=300.0, pcie_gen=4,
                         pcie_gen_max=4, pcie_width=16, pcie_rx_mb=8.5,
                         pcie_tx_mb=4.125, sm_clock=1200, mem_clock=6001,
                         throttle=""),
                gpu_read(util=65, mem_used=4294967296, mem_total=8589934592,
                         temp=62, power=195.75, power_limit=300.0, pcie_gen=4,
                         pcie_gen_max=4, pcie_width=16, pcie_rx_mb=15.5,
                         pcie_tx_mb=6.5, sm_clock=1500, mem_clock=6001,
                         throttle="thermal"),
                gpu_read(util=20, mem_used=1073741824, mem_total=8589934592,
                         temp=41, power=95.5, power_limit=300.0, pcie_gen=1,
                         pcie_gen_max=4, pcie_width=8, pcie_rx_mb=2.5,
                         pcie_tx_mb=0.75, sm_clock=405, mem_clock=405,
                         throttle=None),
            ]},
    },
    [
        host_tick(0.0, 0, 37.5, CORES, VM,
                  extra={"tok_s": 2.675, "prefill_tok_s_mean": 3.14159}),
        host_tick(1.0, 1572864, 42.25, CORES, VM,
                  extra={"tok_s": 0.125, "prefill_tok_s_mean": None}),
        host_tick(2.0, 3145728, 12.5, CORES, VM,
                  extra={"tok_s": 1.005, "prefill_tok_s_mean": 12.5}),
    ],
    with_extra=True,
)

# (02) 61 ticks: every ring rolls at HISTORY=60, so after the 61st record the
# oldest reading is gone and the first value left is the 2nd tick's.
CASE_02_TICKS = []
for _t in range(61):
    CASE_02_TICKS.append(host_tick(
        float(_t), _t * (_t + 1) // 2 * 1572864, 10.0 + 0.5 * _t, CORES, VM,
        extra={"tok_s": float(_t), "prefill_tok_s_mean": float(_t) + 0.5}))
CASE_02 = run_case(
    "roll-60", 4, [0],
    {
        0: {"ok": True, "name": "Test GPU 0", "bus": "0000:01:00.0",
            "driver": "550.54.14", "cuda": "12.4",
            "reads": [
                gpu_read(util=_t, temp=40 + _t % 30, power=250.0 + 0.5 * _t,
                         power_limit=300.0, mem_used=1073741824,
                         mem_total=8589934592, pcie_gen=4, pcie_gen_max=4,
                         pcie_width=16, pcie_rx_mb=5.0, pcie_tx_mb=2.5,
                         sm_clock=1500, mem_clock=7001, throttle="")
                for _t in range(61)
            ]},
    },
    CASE_02_TICKS,
    with_extra=True,
)

# (03) card 1's read() raises on tick 2: that card's figures are None for the
# tick (its series rings take None), card 0 is untouched.
CASE_03 = run_case(
    "unreadable-card", 4, [0, 1],
    {
        0: {"ok": True, "name": "Test GPU 0", "bus": "0000:01:00.0",
            "driver": "550.54.14", "cuda": "12.4",
            "reads": [
                gpu_read(util=55, mem_used=1073741824, mem_total=8589934592,
                         temp=45, power=250.5, power_limit=300.0, pcie_gen=4,
                         pcie_gen_max=4, pcie_width=16, pcie_rx_mb=12.5,
                         pcie_tx_mb=7.25, sm_clock=1500, mem_clock=7001,
                         throttle=""),
                gpu_read(util=61, mem_used=1610612736, mem_total=8589934592,
                         temp=52, power=260.25, power_limit=300.0, pcie_gen=4,
                         pcie_gen_max=4, pcie_width=16, pcie_rx_mb=18.0,
                         pcie_tx_mb=8.5, sm_clock=1700, mem_clock=7001,
                         throttle=""),
                gpu_read(util=48, mem_used=1073741824, mem_total=8589934592,
                         temp=47, power=245.75, power_limit=300.0, pcie_gen=4,
                         pcie_gen_max=4, pcie_width=16, pcie_rx_mb=11.0,
                         pcie_tx_mb=6.0, sm_clock=1600, mem_clock=7001,
                         throttle=""),
            ]},
        1: {"ok": True, "name": "Test GPU 1", "bus": "0000:02:00.0",
            "driver": "550.54.15", "cuda": "12.4",
            "reads": [
                gpu_read(util=30, mem_used=2147483648, mem_total=8589934592,
                         temp=44, power=150.5, power_limit=300.0, pcie_gen=4,
                         pcie_gen_max=4, pcie_width=16, pcie_rx_mb=6.5,
                         pcie_tx_mb=3.25, sm_clock=1300, mem_clock=6001,
                         throttle=""),
                RAISE,
                gpu_read(util=35, mem_used=2684354560, mem_total=8589934592,
                         temp=49, power=160.25, power_limit=300.0, pcie_gen=4,
                         pcie_gen_max=4, pcie_width=16, pcie_rx_mb=7.0,
                         pcie_tx_mb=3.75, sm_clock=1400, mem_clock=6001,
                         throttle=""),
            ]},
    },
    [
        host_tick(0.0, 0, 25.0, CORES, VM,
                  extra={"tok_s": 8.25, "prefill_tok_s_mean": 9.5}),
        host_tick(1.0, 2097152, 30.5, CORES, VM,
                  extra={"tok_s": 9.125, "prefill_tok_s_mean": 10.25}),
        host_tick(2.0, 4194304, 28.75, CORES, VM,
                  extra={"tok_s": 8.75, "prefill_tok_s_mean": 9.875}),
    ],
    with_extra=True,
)

# (04) no cards: ok() is False for every index, so the static block lists no
# card and driver/cuda are None; the host keys are still there.
CASE_04 = run_case(
    "no-cards", 4, [0, 1],
    {
        0: {"ok": False, "name": None, "bus": None, "reads": [gpu_read(), gpu_read()]},
        1: {"ok": False, "name": None, "bus": None, "reads": [gpu_read(), gpu_read()]},
    },
    [
        host_tick(0.0, 0, 15.5, CORES, VM, extra={"tok_s": 4.5, "prefill_tok_s_mean": 5.25}),
        host_tick(1.0, 1048576, 18.25, CORES, VM, extra={"tok_s": 5.0, "prefill_tok_s_mean": 6.5}),
    ],
    with_extra=True,
)

# (05) slot_tok_s rows of lengths 2, 3 and 1, and one tick without the key:
# the row is pushed only when the key is present, and snapshot() pads the
# shorter rows with None when it lays the series out column by column.
CASE_05 = run_case(
    "slot-rows", 4, [0],
    {
        0: {"ok": True, "name": "Test GPU 0", "bus": "0000:01:00.0",
            "driver": "550.54.14", "cuda": "12.4",
            "reads": [
                gpu_read(util=50, temp=45, power=200.5, power_limit=300.0,
                         mem_used=1073741824, mem_total=8589934592, pcie_gen=4,
                         pcie_gen_max=4, pcie_width=16, pcie_rx_mb=5.0,
                         pcie_tx_mb=2.5, sm_clock=1500, mem_clock=7001,
                         throttle=""),
                gpu_read(util=58, temp=48, power=210.25, power_limit=300.0,
                         mem_used=1610612736, mem_total=8589934592, pcie_gen=4,
                         pcie_gen_max=4, pcie_width=16, pcie_rx_mb=6.0,
                         pcie_tx_mb=3.0, sm_clock=1600, mem_clock=7001,
                         throttle=""),
                gpu_read(util=62, temp=51, power=220.75, power_limit=300.0,
                         mem_used=2147483648, mem_total=8589934592, pcie_gen=4,
                         pcie_gen_max=4, pcie_width=16, pcie_rx_mb=7.5,
                         pcie_tx_mb=3.5, sm_clock=1700, mem_clock=7001,
                         throttle=""),
                gpu_read(util=44, temp=43, power=190.5, power_limit=300.0,
                         mem_used=536870912, mem_total=8589934592, pcie_gen=4,
                         pcie_gen_max=4, pcie_width=16, pcie_rx_mb=4.5,
                         pcie_tx_mb=2.0, sm_clock=1400, mem_clock=7001,
                         throttle=""),
            ]},
    },
    [
        host_tick(0.0, 0, 40.0, CORES, VM,
                  extra={"tok_s": 10.0, "slot_tok_s": [1.5, 2.25]}),
        host_tick(1.0, 1572864, 44.5, CORES, VM,
                  extra={"tok_s": 11.0, "slot_tok_s": [3.125, 0.125, 7.777]}),
        host_tick(2.0, 3145728, 39.25, CORES, VM,
                  extra={"tok_s": 12.0}),
        host_tick(3.0, 4718592, 41.75, CORES, VM,
                  extra={"tok_s": 13.0, "slot_tok_s": [9.999]}),
    ],
    with_extra=True,
)

# (06) extra=None: no tok_s/prefill_tok_s_mean/slot_tok_s key ever enters the
# sample, so every SERIES ring takes None and the slot series stays empty.
CASE_06 = run_case(
    "no-extra", 4, [0],
    {
        0: {"ok": True, "name": "Test GPU 0", "bus": "0000:01:00.0",
            "driver": "550.54.14", "cuda": "12.4",
            "reads": [
                gpu_read(util=50, temp=45, power=200.5, power_limit=300.0,
                         mem_used=1073741824, mem_total=8589934592, pcie_gen=4,
                         pcie_gen_max=4, pcie_width=16, pcie_rx_mb=5.0,
                         pcie_tx_mb=2.5, sm_clock=1500, mem_clock=7001,
                         throttle=""),
                gpu_read(util=52, temp=46, power=205.25, power_limit=300.0,
                         mem_used=1342177280, mem_total=8589934592, pcie_gen=4,
                         pcie_gen_max=4, pcie_width=16, pcie_rx_mb=5.5,
                         pcie_tx_mb=2.75, sm_clock=1550, mem_clock=7001,
                         throttle=""),
                gpu_read(util=49, temp=44, power=198.75, power_limit=300.0,
                         mem_used=939524096, mem_total=8589934592, pcie_gen=4,
                         pcie_gen_max=4, pcie_width=16, pcie_rx_mb=4.75,
                         pcie_tx_mb=2.25, sm_clock=1450, mem_clock=7001,
                         throttle=""),
            ]},
    },
    [
        host_tick(0.0, 0, 20.0, CORES, VM),
        host_tick(1.0, 1048576, 22.5, CORES, VM),
        host_tick(2.0, 2097152, 21.25, CORES, VM),
    ],
    with_extra=False,
)

CASES = [CASE_01, CASE_02, CASE_03, CASE_04, CASE_05, CASE_06]


def main():
    os.makedirs(GOLDENS, exist_ok=True)
    problems = []
    for num, case in enumerate(CASES, start=1):
        fname = "{:02d}-{}.json".format(num, case["name"])
        path = os.path.join(GOLDENS, fname)
        blob = json.dumps(case, allow_nan=False) + "\n"
        if CHECK:
            if not os.path.exists(path):
                problems.append("{}: missing".format(fname))
            elif open(path, encoding="utf-8").read() != blob:
                problems.append("{}: differs from what the reference produces".format(fname))
            else:
                print("{}: ok ({} ticks)".format(fname, len(case["ticks"])))
        else:
            with open(path, "w", encoding="utf-8") as fp:
                fp.write(blob)
            print("{}: wrote {} ticks".format(fname, len(case["ticks"])))
    if problems:
        for problem in problems:
            print("CHECK FAILED:", problem)
        sys.exit(1)


if __name__ == "__main__":
    main()