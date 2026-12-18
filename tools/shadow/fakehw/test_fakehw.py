#!/usr/bin/env python3
"""Tests for the SH1 fake-hardware runtime slice (tools/shadow/fakehw).

Deterministic and bounded: the fake NVML library is compiled once into scratch
under logs/tmp/sh1-fakehw/ (git-ignored, never /tmp), loaded with ctypes, and
read against the fake-hardware state the tests write; the fake nvidia-smi and
the bwrap /proc/meminfo mount are subprocessed with timeouts; no GPU, no live
engine, no network. The free-MiB reference is the wrapper's own
tools/shadow/wrapper/state.py::card_free_mib (imported read-only): the fake
NVML library, the fake nvidia-smi and state.py are pinned to agree on the same
state document. Scratch is removed when the module finishes.

Run:  python3 -m unittest -v tools/shadow/fakehw/test_fakehw.py
"""
import ctypes
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import unittest
import unittest.mock as mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
WRAPPER = HERE.parent / "wrapper"

import runtime                      # noqa: E402  (the slice's own helper, under test)


def _load_module(name, path):
    """A module loaded from an explicit file under a unique name: the wrapper's
    state.py is the free-MiB reference these tests pin the fakes against, and a
    plain `import state` could collide with another module of that name."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


hw_state = _load_module("shadow_hw_state", WRAPPER / "state.py")

SCRATCH = HERE.parents[2] / "logs" / "tmp" / "sh1-fakehw"
SMI_TIMEOUT_S = 30
BWRAP_TIMEOUT_S = 60
SUBPROC_TIMEOUT_S = 30

TOKEN0 = "GPU-fake-00000000-0000-0000-0000-000000000000"
TOKEN1 = "GPU-fake-11111111-1111-1111-1111-111111111111"

SUCCESS, UNINITIALIZED, INVALID_ARGUMENT, NOT_SUPPORTED = 0, 1, 2, 3
NOT_FOUND, INSUFFICIENT_SIZE, UNKNOWN = 6, 7, 999


class Mem(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong),
                ("used", ctypes.c_ulonglong)]


class MemV2(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint), ("total", ctypes.c_ulonglong),
                ("reserved", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong),
                ("used", ctypes.c_ulonglong)]


# NVML_STRUCT_VERSION(Memory, 2), as both routers send it (telemetry.py's MemV2
# construction; nvml-wrapper's memory_info)
MEMINFO_V2_VERSION = ctypes.sizeof(MemV2) | (2 << 24)


class ProcInfo(ctypes.Structure):
    """nvmlProcessInfo_v2_t / _v3's array element (vram.py's _ProcInfo)."""
    _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong),
                ("gpu_instance", ctypes.c_uint), ("compute_instance", ctypes.c_uint)]


class ProcInfoV1(ctypes.Structure):
    """nvmlProcessInfo_v1_t: the legacy form's element."""
    _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong)]


class Pci(ctypes.Structure):
    """nvmlPciInfo_t (telemetry.py's Pci)."""
    _fields_ = [("bus_id_legacy", ctypes.c_char * 16), ("domain", ctypes.c_uint),
                ("bus", ctypes.c_uint), ("device", ctypes.c_uint),
                ("pci_device_id", ctypes.c_uint), ("pci_subsystem_id", ctypes.c_uint),
                ("bus_id", ctypes.c_char * 32)]


class Util(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


NOT_AVAILABLE_INSTANCE = 0xFFFFFFFF


def fake_state(**over):
    """A two-card fake-hardware state the tests step from (the wrapper's
    README's example shape)."""
    st = {"v": 1,
          "cards": [{"index": 0, "total_mib": 8192, "smi": 0, "token": TOKEN0},
                    {"index": 1, "total_mib": 16384, "smi": 1, "token": TOKEN1, "name": "Fake A100"}],
          "outside": [], "engines": [], "engine_claim_mib": 0}
    st.update(over)
    return st


def write_state(path, st):
    """The state document at `path`, whole (the library re-reads it per call)."""
    Path(path).write_text(json.dumps(st, indent=1) + "\n", encoding="utf-8")


def meminfo_mib(text, field):
    """serve/service.py's meminfo_mib over a /proc/meminfo document: the field
    in MiB, None where there is no such field."""
    for line in text.splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1]) >> 10
    return None


class NvmlTest(unittest.TestCase):
    """The shared fixture: the library compiled once, the state file, the env."""

    @classmethod
    def setUpClass(cls):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        cls.fake = runtime.build_fake_hardware(SCRATCH / "hw")
        cls.state_path = SCRATCH / "state.json"
        write_state(cls.state_path, fake_state())   # init reads the state, so it must be there
        cls._saved_env = os.environ.get("SHADOW_HW_STATE")
        os.environ["SHADOW_HW_STATE"] = str(cls.state_path)
        cls.lib = ctypes.CDLL(str(cls.fake.nvml))
        assert cls.lib.nvmlInit_v2() == SUCCESS

    @classmethod
    def tearDownClass(cls):
        if cls._saved_env is None:
            os.environ.pop("SHADOW_HW_STATE", None)
        else:
            os.environ["SHADOW_HW_STATE"] = cls._saved_env

    def setUp(self):
        write_state(self.state_path, fake_state())

    def handle(self, index):
        h = ctypes.c_void_p()
        rc = self.lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index), ctypes.byref(h))
        self.assertEqual(rc, SUCCESS, f"handle for index {index}")
        self.assertNotEqual(h.value, None)
        return h

    def memory(self, index):
        """(total, free, used) in bytes from the v1 call."""
        m = Mem()
        rc = self.lib.nvmlDeviceGetMemoryInfo(self.handle(index), ctypes.byref(m))
        self.assertEqual(rc, SUCCESS)
        return m.total, m.free, m.used

    def memory_v2(self, index, version=MEMINFO_V2_VERSION):
        m = MemV2(version=version)
        rc = self.lib.nvmlDeviceGetMemoryInfo_v2(self.handle(index), ctypes.byref(m))
        self.assertEqual(rc, SUCCESS)
        return m


class TestCardsAndHandles(NvmlTest):
    def test_card_count(self):
        n = ctypes.c_uint()
        self.assertEqual(self.lib.nvmlDeviceGetCount_v2(ctypes.byref(n)), SUCCESS)
        self.assertEqual(n.value, 2)
        n2 = ctypes.c_uint()
        self.assertEqual(self.lib.nvmlDeviceGetCount(ctypes.byref(n2)), SUCCESS)
        self.assertEqual(n2.value, 2)
        self.assertEqual(self.lib.nvmlDeviceGetCount_v2(None), INVALID_ARGUMENT)

    def test_handles(self):
        h0, h1 = self.handle(0), self.handle(1)
        self.assertNotEqual(h0.value, h1.value)
        hl = ctypes.c_void_p()
        self.assertEqual(self.lib.nvmlDeviceGetHandleByIndex(ctypes.c_uint(1), ctypes.byref(hl)), SUCCESS)
        self.assertEqual(hl.value, h1.value)

    def test_invalid_index_and_handle(self):
        for index in (2, 3, 99, 0xFFFFFFFF):
            h = ctypes.c_void_p()
            self.assertEqual(self.lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index), ctypes.byref(h)),
                             INVALID_ARGUMENT, f"index {index}")
        m = Mem()
        self.assertEqual(self.lib.nvmlDeviceGetMemoryInfo(None, ctypes.byref(m)), INVALID_ARGUMENT)
        self.assertEqual(self.lib.nvmlDeviceGetMemoryInfo(ctypes.c_void_p(0xdead), ctypes.byref(m)),
                         INVALID_ARGUMENT)
        self.assertEqual(self.lib.nvmlDeviceGetMemoryInfo(self.handle(0), None), INVALID_ARGUMENT)


class TestMemoryMath(NvmlTest):
    """The free/used/total figures, against the wrapper's own card_free_mib."""

    def test_outside_and_engine_claims_are_subtracted(self):
        write_state(self.state_path, fake_state(
            outside=[{"pid": 999, "cards": [0], "mib": 512}],
            engines=[{"pid": 1234, "child_pid": 1235, "cards": [1], "mib": 4096,
                      "argv": ["--serve"], "started": "2026-12-17T00:00:00.000Z"}]))
        st = hw_state.read_state(str(self.state_path))
        for index, total_mib in ((0, 8192), (1, 16384)):
            total, free, used = self.memory(index)
            reference = hw_state.card_free_mib(st, index)
            self.assertEqual(total, total_mib << 20)
            self.assertEqual(free, reference << 20,
                             f"card {index}: fake free {free >> 20} != card_free_mib {reference}")
            self.assertEqual(used, total - free)
            self.assertEqual(used >> 20, total_mib - reference)

    def test_v2_agrees_and_checks_the_version(self):
        write_state(self.state_path, fake_state(
            outside=[{"pid": 999, "cards": [0], "mib": 512}]))
        st = hw_state.read_state(str(self.state_path))
        m = self.memory_v2(0)
        self.assertEqual(m.version, MEMINFO_V2_VERSION)
        self.assertEqual(m.reserved, 0)
        total, free, used = self.memory(0)
        self.assertEqual((m.total, m.free, m.used), (total, free, used))
        self.assertEqual(free, hw_state.card_free_mib(st, 0) << 20)
        # the accepted value is exactly sizeof(nvmlMemory_v2_t) | (2 << 24):
        # a wrong major, a wrong size under the right major, and size-only all
        # are refused
        for bad in (0,
                    1, 1 << 24, 3 << 24,                        # wrong major
                    0x02000000,                                 # major 2, size 0
                    MEMINFO_V2_VERSION - 8, MEMINFO_V2_VERSION + 8,   # major 2, wrong size
                    MEMINFO_V2_VERSION & ~0xFF000000):          # size only, no major
            m = MemV2(version=bad)
            self.assertEqual(self.lib.nvmlDeviceGetMemoryInfo_v2(self.handle(0), ctypes.byref(m)),
                             INVALID_ARGUMENT, f"version {bad:#x}")

    def test_over_commitment_clamps_free_at_zero(self):
        # card_free_mib says negative; the wire fields are unsigned, so the
        # fake answers free 0 and used = total (documented deviation).
        write_state(self.state_path, fake_state(
            outside=[{"pid": 999, "cards": [0], "mib": 99999}]))
        st = hw_state.read_state(str(self.state_path))
        self.assertLess(hw_state.card_free_mib(st, 0), 0)
        total, free, used = self.memory(0)
        self.assertEqual(free, 0)
        self.assertEqual(used, total)

    def test_vocabulary_by_smi_and_by_token(self):
        # the one vocabulary, per the wrapper README: an entry's cards name the
        # card by its smi number (int words) or its token (string words)
        write_state(self.state_path, fake_state(
            outside=[{"pid": 999, "cards": [TOKEN0], "mib": 512}],
            engines=[{"pid": 1234, "child_pid": 1235, "cards": [TOKEN1], "mib": 4096}]))
        st = hw_state.read_state(str(self.state_path))
        for index, word in ((0, TOKEN0), (1, TOKEN1)):
            total, free, used = self.memory(index)
            self.assertEqual(free, hw_state.card_free_mib(st, word) << 20,
                             f"card {index} by token")
        # an entry whose word names the card through either of its identities
        # counts it (the schema's one-vocabulary contract keeps the two readings
        # equal; this pins the library's side of it)
        write_state(self.state_path, fake_state(
            engines=[{"pid": 1234, "child_pid": 1235, "cards": [TOKEN1], "mib": 4096}]))
        total, free, used = self.memory(1)
        self.assertEqual(free, (16384 - 4096) << 20)
        total, free, used = self.memory(0)
        self.assertEqual(free, 8192 << 20)

    def test_dynamic_rewrite_is_seen_without_reload(self):
        total, free, _ = self.memory(0)
        self.assertEqual(free, 8192 << 20)
        write_state(self.state_path, fake_state(
            outside=[{"pid": 999, "cards": [0], "mib": 3072}]))
        total2, free2, used2 = self.memory(0)          # same library, no reload
        self.assertEqual((total2, free2, used2), (total, (8192 - 3072) << 20, 3072 << 20))
        # a card the rewritten state no longer has: its old handle is invalid
        h1 = self.handle(1)
        write_state(self.state_path, fake_state(cards=fake_state()["cards"][:1]))
        m = Mem()
        self.assertEqual(self.lib.nvmlDeviceGetMemoryInfo(h1, ctypes.byref(m)), INVALID_ARGUMENT)
        self.assertEqual(self.lib.nvmlDeviceGetMemoryInfo(self.handle(0), ctypes.byref(m)), SUCCESS)


class TestProcessList(NvmlTest):
    def test_pids_and_bytes(self):
        write_state(self.state_path, fake_state(
            outside=[{"pid": 999, "cards": [0], "mib": 512},
                     {"pid": 888, "cards": [0, 1], "mib": 256}],
            engines=[{"pid": 1234, "child_pid": 1235, "cards": [1], "mib": 4096}]))
        n = ctypes.c_uint(64)
        arr = (ProcInfo * 64)()
        rc = self.lib.nvmlDeviceGetComputeRunningProcesses_v3(self.handle(0), ctypes.byref(n), arr)
        self.assertEqual(rc, SUCCESS)
        rows = [(arr[i].pid, arr[i].used) for i in range(n.value)]
        self.assertEqual(rows, [(999, 512 << 20), (888, 256 << 20)])   # outside first, file order
        for i in range(n.value):
            self.assertEqual(arr[i].gpu_instance, NOT_AVAILABLE_INSTANCE)
            self.assertEqual(arr[i].compute_instance, NOT_AVAILABLE_INSTANCE)
        rc = self.lib.nvmlDeviceGetComputeRunningProcesses_v3(self.handle(1), ctypes.byref(n), arr)
        self.assertEqual(rc, SUCCESS)
        rows = [(arr[i].pid, arr[i].used) for i in range(n.value)]
        # the engine's pid is the wrapper's (the pid the router matches), not the fake's
        self.assertEqual(rows, [(888, 256 << 20), (1234, 4096 << 20)])

    def test_v1_and_v2_forms(self):
        write_state(self.state_path, fake_state(
            outside=[{"pid": 999, "cards": [1], "mib": 512}]))
        h = self.handle(1)
        n = ctypes.c_uint(64)
        arr2 = (ProcInfo * 64)()
        self.assertEqual(self.lib.nvmlDeviceGetComputeRunningProcesses_v2(h, ctypes.byref(n), arr2), SUCCESS)
        self.assertEqual([(arr2[i].pid, arr2[i].used) for i in range(n.value)], [(999, 512 << 20)])
        n = ctypes.c_uint(64)
        arr1 = (ProcInfoV1 * 64)()
        self.assertEqual(self.lib.nvmlDeviceGetComputeRunningProcesses(h, ctypes.byref(n), arr1), SUCCESS)
        self.assertEqual([(arr1[i].pid, arr1[i].used) for i in range(n.value)], [(999, 512 << 20)])

    def test_capacity_and_count_query(self):
        write_state(self.state_path, fake_state(
            outside=[{"pid": 999, "cards": [0], "mib": 512},
                     {"pid": 888, "cards": [0], "mib": 256}]))
        h = self.handle(0)
        n = ctypes.c_uint(1)
        rc = self.lib.nvmlDeviceGetComputeRunningProcesses_v3(h, ctypes.byref(n), (ProcInfo * 1)())
        self.assertEqual(rc, INSUFFICIENT_SIZE)
        self.assertEqual(n.value, 2)                    # the needed count, written back
        n = ctypes.c_uint(0)
        rc = self.lib.nvmlDeviceGetComputeRunningProcesses_v3(h, ctypes.byref(n), None)
        self.assertEqual(rc, INSUFFICIENT_SIZE)         # the count query (nvml-wrapper's)
        self.assertEqual(n.value, 2)
        # a card nothing holds: the count query answers 0 with success
        n = ctypes.c_uint(64)
        arr = (ProcInfo * 64)()
        rc = self.lib.nvmlDeviceGetComputeRunningProcesses_v3(self.handle(1), ctypes.byref(n), arr)
        self.assertEqual(rc, SUCCESS)
        self.assertEqual(n.value, 0)
        n = ctypes.c_uint(9)
        rc = self.lib.nvmlDeviceGetComputeRunningProcesses_v3(self.handle(1), ctypes.byref(n), None)
        self.assertEqual(rc, SUCCESS)
        self.assertEqual(n.value, 0)
        self.assertEqual(self.lib.nvmlDeviceGetComputeRunningProcesses_v3(h, None, arr), INVALID_ARGUMENT)


class TestIdentityAndPci(NvmlTest):
    def test_uuid_and_name(self):
        buf = ctypes.create_string_buffer(96)
        self.assertEqual(self.lib.nvmlDeviceGetUUID(self.handle(0), buf, 96), SUCCESS)
        self.assertEqual(buf.value.decode(), TOKEN0)
        self.assertEqual(self.lib.nvmlDeviceGetUUID(self.handle(1), buf, 96), SUCCESS)
        self.assertEqual(buf.value.decode(), TOKEN1)
        self.assertEqual(self.lib.nvmlDeviceGetName(self.handle(1), buf, 96), SUCCESS)
        self.assertEqual(buf.value.decode(), "Fake A100")          # the state's name
        self.assertEqual(self.lib.nvmlDeviceGetName(self.handle(0), buf, 96), SUCCESS)
        self.assertEqual(buf.value.decode(), "Fake GPU 0")         # the deterministic fake
        small = ctypes.create_string_buffer(4)
        self.assertEqual(self.lib.nvmlDeviceGetUUID(self.handle(0), small, 4), INSUFFICIENT_SIZE)

    def test_pci_info(self):
        for fn in ("nvmlDeviceGetPciInfo_v3", "nvmlDeviceGetPciInfo_v2", "nvmlDeviceGetPciInfo"):
            p = Pci()
            self.assertEqual(getattr(self.lib, fn)(self.handle(1), ctypes.byref(p)), SUCCESS, fn)
            self.assertEqual((p.domain, p.bus, p.device), (0, 0x11, 0))
            self.assertEqual(p.bus_id.decode(), "00000000:11:00.0")
            self.assertEqual(p.bus_id_legacy.decode(), "0000:11:00.0")
            self.assertEqual(p.pci_device_id, 0x1001)
            # the format Basalt's bus_id() and the hw crate's static block build from the fields
            self.assertEqual(f"{p.domain:04x}:{p.bus:02x}:{p.device:02x}.0", "0000:11:00.0")
        p0, p1 = Pci(), Pci()
        self.assertEqual(self.lib.nvmlDeviceGetPciInfo_v3(self.handle(0), ctypes.byref(p0)), SUCCESS)
        self.assertEqual(self.lib.nvmlDeviceGetPciInfo_v3(self.handle(1), ctypes.byref(p1)), SUCCESS)
        self.assertLess((p0.domain, p0.bus, p0.device), (p1.domain, p1.bus, p1.device))

    def test_handle_by_uuid_and_pci_bus_id(self):
        h1 = self.handle(1)
        h = ctypes.c_void_p()
        self.assertEqual(self.lib.nvmlDeviceGetHandleByUUID(TOKEN1.encode(), ctypes.byref(h)), SUCCESS)
        self.assertEqual(h.value, h1.value)
        self.assertEqual(self.lib.nvmlDeviceGetHandleByUUID(b"GPU-fake-nope", ctypes.byref(h)), NOT_FOUND)
        self.assertEqual(self.lib.nvmlDeviceGetHandleByPciBusId_v2(b"00000000:11:00.0", ctypes.byref(h)), SUCCESS)
        self.assertEqual(h.value, h1.value)
        self.assertEqual(self.lib.nvmlDeviceGetHandleByPciBusId_v2(b"0000:10:00.0", ctypes.byref(h)), SUCCESS)
        self.assertEqual(h.value, self.handle(0).value)
        self.assertEqual(self.lib.nvmlDeviceGetHandleByPciBusId_v2(b"00000000:99:00.0", ctypes.byref(h)), NOT_FOUND)
        self.assertEqual(self.lib.nvmlDeviceGetHandleByUUID(None, ctypes.byref(h)), INVALID_ARGUMENT)

    def test_uuid_without_token_is_not_supported(self):
        # a card the state gives no token (or an empty one) has no identity to
        # answer: NOT_SUPPORTED, so Flowtilla's kept-card identity falls back
        # to the PCI bus id instead of binding an empty UUID
        write_state(self.state_path, fake_state(cards=[
            {"index": 0, "total_mib": 8192, "smi": 0, "token": TOKEN0},
            {"index": 1, "total_mib": 16384, "smi": 1},
            {"index": 2, "total_mib": 4096, "smi": 2, "token": ""}]))
        buf = ctypes.create_string_buffer(96)
        self.assertEqual(self.lib.nvmlDeviceGetUUID(self.handle(1), buf, 96), NOT_SUPPORTED)
        self.assertEqual(self.lib.nvmlDeviceGetUUID(self.handle(2), buf, 96), NOT_SUPPORTED)
        self.assertEqual(self.lib.nvmlDeviceGetUUID(self.handle(0), buf, 96), SUCCESS)
        self.assertEqual(buf.value.decode(), TOKEN0)
        # the empty token is never a match for a lookup either
        h = ctypes.c_void_p()
        self.assertEqual(self.lib.nvmlDeviceGetHandleByUUID(b"", ctypes.byref(h)), NOT_FOUND)


class TestFixedReadings(NvmlTest):
    """The deterministic non-memory readings: one fake, both routers see it."""

    def test_readings(self):
        h = self.handle(0)
        u = Util()
        self.assertEqual(self.lib.nvmlDeviceGetUtilizationRates(h, ctypes.byref(u)), SUCCESS)
        self.assertEqual((u.gpu, u.memory), (0, 0))
        t = ctypes.c_uint()
        self.assertEqual(self.lib.nvmlDeviceGetTemperature(h, ctypes.c_uint(0), ctypes.byref(t)), SUCCESS)
        self.assertEqual(t.value, 33)
        self.assertEqual(self.lib.nvmlDeviceGetTemperature(h, ctypes.c_uint(1), ctypes.byref(t)), NOT_SUPPORTED)
        for fn, want in (("nvmlDeviceGetPowerUsage", 42000),
                         ("nvmlDeviceGetEnforcedPowerLimit", 350000),
                         ("nvmlDeviceGetCurrPcieLinkGeneration", 1),
                         ("nvmlDeviceGetMaxPcieLinkGeneration", 4),
                         ("nvmlDeviceGetCurrPcieLinkWidth", 16)):
            v = ctypes.c_uint()
            self.assertEqual(getattr(self.lib, fn)(h, ctypes.byref(v)), SUCCESS, fn)
            self.assertEqual(v.value, want, fn)
        for counter in (0, 1):                       # TX, RX: idle
            v = ctypes.c_uint()
            self.assertEqual(self.lib.nvmlDeviceGetPcieThroughput(h, ctypes.c_uint(counter), ctypes.byref(v)),
                             SUCCESS)
            self.assertEqual(v.value, 0)
        self.assertEqual(self.lib.nvmlDeviceGetPcieThroughput(h, ctypes.c_uint(2), ctypes.byref(v)),
                         NOT_SUPPORTED)
        for clock_type, want in ((1, 1500), (2, 6000)):     # SM, MEM
            v = ctypes.c_uint()
            self.assertEqual(self.lib.nvmlDeviceGetClockInfo(h, ctypes.c_uint(clock_type), ctypes.byref(v)),
                             SUCCESS)
            self.assertEqual(v.value, want)
        v = ctypes.c_uint()
        self.assertEqual(self.lib.nvmlDeviceGetClockInfo(h, ctypes.c_uint(0), ctypes.byref(v)), NOT_SUPPORTED)
        for fn in ("nvmlDeviceGetCurrentClocksEventReasons", "nvmlDeviceGetCurrentClocksThrottleReasons"):
            bits = ctypes.c_ulonglong()
            self.assertEqual(getattr(self.lib, fn)(h, ctypes.byref(bits)), SUCCESS, fn)
            self.assertEqual(bits.value, 0)
        drv = ctypes.create_string_buffer(96)
        self.assertEqual(self.lib.nvmlSystemGetDriverVersion(drv, 96), SUCCESS)
        self.assertEqual(drv.value.decode(), "570.86.16")
        cuda = ctypes.c_int()
        self.assertEqual(self.lib.nvmlSystemGetCudaDriverVersion_v2(ctypes.byref(cuda)), SUCCESS)
        self.assertEqual(cuda.value, 12080)                 # "12.8" as both routers format it
        # the legacy symbol takes the same int* (nvml-wrapper-sys 0.10's
        # bindings declare it so; telemetry.py calls it with byref(c))
        cuda_legacy = ctypes.c_int()
        self.assertEqual(self.lib.nvmlSystemGetCudaDriverVersion(ctypes.byref(cuda_legacy)), SUCCESS)
        self.assertEqual(cuda_legacy.value, 12080)
        self.assertEqual(self.lib.nvmlSystemGetCudaDriverVersion(None), INVALID_ARGUMENT)


class TestStateFailure(NvmlTest):
    """A missing or invalid state fails loudly, once on stderr, no crash - in
    a subprocess, so the library's once-per-process flags start fresh."""

    SCRIPT = """
import ctypes, os, sys
lib = ctypes.CDLL(sys.argv[1])
mode = sys.argv[2]
good, bad = sys.argv[3], sys.argv[4]
if mode == "init-bad":
    os.environ["SHADOW_HW_STATE"] = bad
    code = lib.nvmlInit_v2()
    n = ctypes.c_uint()
    after = lib.nvmlDeviceGetCount_v2(ctypes.byref(n))
    sys.stdout.write(f"{code} {after}")
else:
    os.environ["SHADOW_HW_STATE"] = good
    assert lib.nvmlInit_v2() == 0
    os.environ["SHADOW_HW_STATE"] = bad
    n = ctypes.c_uint()
    first = lib.nvmlDeviceGetCount_v2(ctypes.byref(n))
    second = lib.nvmlDeviceGetCount_v2(ctypes.byref(n))
    sys.stdout.write(f"{first} {second}")
"""

    def run_script(self, mode, bad_path):
        proc = subprocess.run(
            [sys.executable, "-c", self.SCRIPT, str(self.fake.nvml), mode, str(self.state_path), bad_path],
            capture_output=True, text=True, timeout=SUBPROC_TIMEOUT_S)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc

    def test_missing_state_after_init(self):
        missing = str(SCRATCH / "no-such-state.json")
        proc = self.run_script("reads-bad", missing)
        self.assertEqual(proc.stdout.split(), [str(UNKNOWN), str(UNKNOWN)])
        lines = [line for line in proc.stderr.splitlines() if line.strip()]
        self.assertEqual(len(lines), 1, f"one terse line, once: {proc.stderr!r}")
        self.assertIn("fake-nvml", lines[0])
        self.assertIn(missing, lines[0])

    def test_init_fails_and_then_calls_are_uninitialized(self):
        missing = str(SCRATCH / "no-such-state.json")
        proc = self.run_script("init-bad", missing)
        self.assertEqual(proc.stdout.split(), [str(UNKNOWN), str(UNINITIALIZED)])
        self.assertEqual(len([line for line in proc.stderr.splitlines() if line.strip()]), 1)

    def test_invalid_json_state(self):
        bad = SCRATCH / "invalid.json"
        bad.write_text("{not json", encoding="utf-8")
        proc = self.run_script("reads-bad", str(bad))
        self.assertEqual(proc.stdout.split(), [str(UNKNOWN), str(UNKNOWN)])
        self.assertEqual(len([line for line in proc.stderr.splitlines() if line.strip()]), 1)


def _doc(total="8192", pid="999", mib="512", token='"GPU-fake-t"', smi="0", cards="[0]", name=None):
    """A one-card state document with the substituted fields."""
    name_field = ', "name": ' + name if name is not None else ""
    return ('{"v": 1, "cards": [{"index": 0, "total_mib": ' + total +
            ', "smi": ' + smi + ', "token": ' + token + name_field + '}],'
            ' "outside": [{"pid": ' + pid + ', "cards": ' + cards + ', "mib": ' + mib + '}],'
            ' "engines": []}').encode("ascii")


class TestStrictState(NvmlTest):
    """The strict JSON and schema reading (MEDIUM 3): a malformed document -
    a number the JSON grammar refuses, a figure out of the schema's bounds, a
    NUL byte (raw or `\u0000`-escaped), a lone surrogate - fails the call with
    NVML_ERROR_UNKNOWN and never answers a fabricated figure."""

    def assert_refused(self, document):
        write_state(self.state_path, fake_state())   # a valid state: this handle is valid
        h = self.handle(0)
        self.state_path.write_bytes(document)
        n = ctypes.c_uint()
        self.assertEqual(self.lib.nvmlDeviceGetCount_v2(ctypes.byref(n)), UNKNOWN)
        m = Mem()
        self.assertEqual(self.lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(m)), UNKNOWN)
        cnt = ctypes.c_uint(4)
        arr = (ProcInfo * 4)()
        self.assertEqual(self.lib.nvmlDeviceGetComputeRunningProcesses_v3(h, ctypes.byref(cnt), arr),
                         UNKNOWN)

    def test_malformed_numbers_are_refused(self):
        cases = [
            ("leading-zero total_mib", _doc(total="01")),
            ("plus-signed total_mib", _doc(total="+1")),
            ("fraction without digits", _doc(total="1.")),
            ("exponent without digits", _doc(total="1e")),
            ("bare minus", _doc(total="-")),
            ("trailing garbage after a number", _doc(total="1x")),
            ("float total_mib", _doc(total="1.5")),
        ]
        for why, document in cases:
            with self.subTest(why):
                self.assert_refused(document)

    def test_out_of_bound_figures_are_refused(self):
        cases = [
            ("negative total_mib", _doc(total="-1")),
            ("total_mib beyond the bound", _doc(total=str(2**40 + 1))),
            ("total_mib beyond int64", _doc(total="9223372036854775808")),
            ("negative mib", _doc(mib="-5")),
            ("mib beyond the bound", _doc(mib=str(2**40 + 1))),
            ("mib huge", _doc(mib=str(2**62))),
            ("negative pid", _doc(pid="-1")),
            ("pid beyond the wire range", _doc(pid="4294967296")),
            ("pid beyond int64", _doc(pid="9223372036854775808")),
            ("smi beyond int64", _doc(smi="9223372036854775808")),
            ("claim word beyond int64", _doc(cards='[9223372036854775808]')),
        ]
        for why, document in cases:
            with self.subTest(why):
                self.assert_refused(document)

    def test_nul_byte_and_lone_surrogates_are_refused(self):
        self.assert_refused(b'{"v": 1, "cards": \x00 []}')
        self.assert_refused(_doc(token='"GPU-\\ud800"'))     # lone high surrogate
        self.assert_refused(_doc(token='"GPU-\\udc00"'))     # lone low surrogate

    def test_escaped_nul_strings_are_refused(self):
        # a \u0000 escape decodes to an embedded NUL: refused at parse time,
        # never truncated into by the strlen-based copy - a string over the
        # 255-byte bound with an early NUL would otherwise slip through it
        cases = [
            ("token", _doc(token='"a\\u0000b"')),
            ("claim word", _doc(cards='["a\\u0000b"]')),
            ("name", _doc(name='"a\\u0000b"')),
            ("over-long token with an early NUL", _doc(token='"a\\u0000' + "b" * 300 + '"')),
        ]
        for why, document in cases:
            with self.subTest(why):
                self.assert_refused(document)

    def test_bound_values_are_accepted(self):
        # the bounds are inclusive: 2^40 MiB shifts by 20 into 2^60 bytes,
        # inside the unsigned wire fields
        write_state(self.state_path, {"v": 1,
                                      "cards": [{"index": 0, "total_mib": 2**40,
                                                 "smi": 0, "token": TOKEN0}],
                                      "outside": [], "engines": []})
        total, free, used = self.memory(0)
        self.assertEqual(total, (2**40) << 20)
        self.assertEqual(free, total)
        self.assertEqual(used, 0)

    def test_many_max_claims_over_commit_without_overflow(self):
        # 20000 claims at the bound: the held sum stays inside long long (and
        # the saturating guard makes overflow unreachable however large the
        # state grows), the card is over-committed, free answers 0
        claims = [{"pid": 1000 + i, "cards": [0], "mib": 2**40} for i in range(20000)]
        write_state(self.state_path, fake_state(outside=claims))
        total, free, used = self.memory(0)
        self.assertEqual(free, 0)
        self.assertEqual(used, total)
        self.assertEqual(total, 8192 << 20)


class TestUninitialized(NvmlTest):
    def test_calls_before_init(self):
        proc = subprocess.run(
            [sys.executable, "-c",
             "import ctypes, sys;"
             "lib = ctypes.CDLL(sys.argv[1]);"
             "n = ctypes.c_uint();"
             "print(lib.nvmlDeviceGetCount_v2(ctypes.byref(n)))",
             str(self.fake.nvml)],
            capture_output=True, text=True, timeout=SUBPROC_TIMEOUT_S)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), str(UNINITIALIZED))


class TestFakeNvidiaSmi(unittest.TestCase):
    """The fake nvidia-smi as a subprocess, over the same state."""

    @classmethod
    def setUpClass(cls):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        cls.fake = runtime.build_fake_hardware(SCRATCH / "hw")
        cls.state_path = SCRATCH / "state.json"
        cls.fixture = fake_state(
            outside=[{"pid": 999, "cards": [0], "mib": 512}],
            engines=[{"pid": 1234, "child_pid": 1235, "cards": [TOKEN1], "mib": 4096}])
        write_state(cls.state_path, cls.fixture)
        cls.env = runtime.router_env(cls.fake, cls.state_path,
                                     base_env={"PATH": "/usr/bin:/bin", "HOME": str(SCRATCH)})

    def setUp(self):
        # every test starts from the class fixture, whatever the previous one did
        write_state(self.state_path, self.fixture)

    def smi(self, *args, env=None, expect=0):
        proc = subprocess.run([str(self.fake.smi), *args], capture_output=True, text=True,
                              env=env if env is not None else self.env, timeout=SMI_TIMEOUT_S)
        if expect is not None:
            self.assertEqual(proc.returncode, expect, f"{args}: {proc.stderr}")
        return proc

    def test_name_query_the_vision_form(self):
        proc = self.smi("-i", "0", "--query-gpu=name", "--format=csv,noheader")
        self.assertEqual(proc.stdout, "Fake GPU 0\n")
        proc = self.smi("-i", "1", "--query-gpu=name", "--format=csv,noheader")
        self.assertEqual(proc.stdout, "Fake A100\n")

    def test_all_fields_match_the_fake_nvml(self):
        proc = self.smi("--query-gpu=index,name,uuid,memory.free,memory.used,memory.total",
                        "--format=csv,noheader,nounits")
        rows = [line.split(", ") for line in proc.stdout.splitlines()]
        self.assertEqual(len(rows), 2)
        st = hw_state.read_state(str(self.state_path))
        self.assertEqual(rows[0], ["0", "Fake GPU 0", TOKEN0,
                                   str(hw_state.card_free_mib(st, 0)), "512", "8192"])
        self.assertEqual(rows[1], ["1", "Fake A100", TOKEN1,
                                   str(hw_state.card_free_mib(st, TOKEN1)), "4096", "16384"])

    def test_index_query_and_csv_with_header_and_units(self):
        proc = self.smi("--query-gpu=index", "--format=csv,noheader")
        self.assertEqual(proc.stdout, "0\n1\n")
        proc = self.smi("--query-gpu=index,memory.free", "--format=csv")
        self.assertEqual(proc.stdout.splitlines()[0], "index, memory.free [MiB]")
        self.assertEqual(proc.stdout.splitlines()[1], "0, 7680 MiB")
        proc = self.smi("--query-gpu=index,memory.free", "--format=csv,noheader")
        self.assertEqual(proc.stdout.splitlines()[0], "0, 7680 MiB")   # units stay without nounits
        proc = self.smi("--query-gpu=index,memory.free", "--format=csv,noheader,nounits")
        self.assertEqual(proc.stdout.splitlines()[0], "0, 7680")

    def test_select_by_token(self):
        proc = self.smi("-i", TOKEN1, "--query-gpu=index,name", "--format=csv,noheader")
        self.assertEqual(proc.stdout, "1, Fake A100\n")

    def test_selection_by_string_smi_and_position_fallback(self):
        write_state(self.state_path, fake_state(cards=[
            {"index": 0, "total_mib": 8192, "smi": "alpha", "token": TOKEN0},
            {"index": 1, "total_mib": 16384, "token": TOKEN1}]))    # no smi: index answers its position
        proc = self.smi("-i", "alpha", "--query-gpu=index,name", "--format=csv,noheader")
        self.assertEqual(proc.stdout, "alpha, Fake GPU 0\n")
        # a digit word matches a digit smi only - == semantics, as state.py's find_card
        proc = self.smi("-i", "0", "--query-gpu=name", "--format=csv,noheader", expect=2)
        self.assertEqual(proc.stdout, "")
        # no position fallback for -i: card 1 sits at position 1 but has no smi
        # and its token is not the digit word, so -i 1 matches no card
        proc = self.smi("-i", "1", "--query-gpu=name", "--format=csv,noheader", expect=2)
        self.assertEqual(proc.stdout, "")
        proc = self.smi("--query-gpu=index", "--format=csv,noheader")
        self.assertEqual(proc.stdout, "alpha\n1\n")

    def test_malformed_schema_is_refused(self):
        cases = [
            ("cards is not a list", {"cards": 5}),
            ("card is not an object", {"cards": [5]}),
            ("outside is not a list", {"outside": 5}),
            ("engines entry is not an object", {"engines": [5]}),
            ("mib is not an integer", {"outside": [{"pid": 1, "cards": [0], "mib": "512"}]}),
            ("mib is negative", {"outside": [{"pid": 1, "cards": [0], "mib": -5}]}),
            ("mib is beyond the bound", {"outside": [{"pid": 1, "cards": [0], "mib": 2**62}]}),
            ("total_mib is negative", {"cards": [{"index": 0, "total_mib": -1, "smi": 0, "token": TOKEN0}]}),
            ("total_mib is a float", {"cards": [{"index": 0, "total_mib": 1.5, "smi": 0, "token": TOKEN0}]}),
            ("pid is negative", {"outside": [{"pid": -1, "cards": [0], "mib": 1}]}),
            ("token is too long", {"cards": [{"index": 0, "total_mib": 1, "smi": 0, "token": "x" * 256}]}),
            ("cards word is a float", {"outside": [{"pid": 1, "cards": [0.5], "mib": 1}]}),
            ("smi is a float", {"cards": [{"index": 0, "total_mib": 1, "smi": 0.5, "token": TOKEN0}]}),
            ("token holds a NUL", {"cards": [{"index": 0, "total_mib": 1, "smi": 0, "token": "a\x00b"}]}),
            ("name holds a NUL", {"cards": [{"index": 0, "total_mib": 1, "smi": 0, "token": TOKEN0,
                                             "name": "a\x00b"}]}),
            ("claim word holds a NUL", {"outside": [{"pid": 1, "cards": ["a\x00b"], "mib": 1}]}),
            ("token is a lone surrogate", {"cards": [{"index": 0, "total_mib": 1, "smi": 0,
                                                      "token": "a\ud800b"}]}),
            ("smi is beyond int64", {"cards": [{"index": 0, "total_mib": 1, "smi": 2**63,
                                                "token": TOKEN0}]}),
            ("claim word is beyond int64", {"outside": [{"pid": 1, "cards": [2**64], "mib": 1}]}),
        ]
        path = SCRATCH / "smi-schema.json"
        for why, over in cases:
            with self.subTest(why):
                write_state(path, fake_state(**over))
                env = runtime.router_env(self.fake, path, base_env={"PATH": "/usr/bin:/bin"})
                proc = subprocess.run([str(self.fake.smi), "--query-gpu=index,memory.free",
                                       "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True, env=env, timeout=SMI_TIMEOUT_S)
                self.assertEqual(proc.returncode, 2, f"{why}: {proc.stdout!r}")
                self.assertEqual(proc.stdout, "")
                self.assertNotIn("Traceback", proc.stderr)
                self.assertIn("nvidia-smi (fake)", proc.stderr)

    def test_resolves_on_path(self):
        # the bare name, found through the PATH router_env prepended
        proc = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                              capture_output=True, text=True, env=self.env, timeout=SMI_TIMEOUT_S)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, "0\n1\n")

    def test_unknown_query_fails_without_fake_data(self):
        proc = self.smi("--query-gpu=bogus", "--format=csv,noheader", expect=2)
        self.assertEqual(proc.stdout, "")
        self.assertIn("bogus", proc.stderr)
        proc = self.smi("--query-gpu=name,bogus", "--format=csv,noheader", expect=2)
        self.assertEqual(proc.stdout, "")
        proc = self.smi("--query-gpu=name", "--format=tsv", expect=2)
        self.assertIn("csv", proc.stderr)
        proc = self.smi("--query-gpu=name", expect=2)
        self.assertIn("--format", proc.stderr)
        proc = self.smi("-i", "5", "--query-gpu=name", "--format=csv,noheader", expect=2)
        self.assertEqual(proc.stdout, "")
        proc = self.smi("--query-gpu=name", "--format=csv,noheader",
                        env=runtime.router_env(self.fake, SCRATCH / "no-such.json",
                                               base_env={"PATH": "/usr/bin:/bin"}),
                        expect=2)
        self.assertIn("no-such.json", proc.stderr)

    def test_state_file_missing_env(self):
        env = dict(self.env)
        env.pop("SHADOW_HW_STATE")
        proc = self.smi("--query-gpu=index", "--format=csv,noheader", env=env, expect=2)
        self.assertIn("SHADOW_HW_STATE", proc.stderr)


class TestMeminfoAndBwrap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        cls.dir = SCRATCH / "meminfo"
        cls.dir.mkdir(exist_ok=True)

    def test_write_meminfo(self):
        path = self.dir / "meminfo"
        runtime.write_meminfo(path, {"MemTotal": 16785408, "MemFree": 8388608, "MemAvailable": 4194304})
        text = path.read_text(encoding="ascii")
        # the reference reader: service.py's meminfo_mib (kB shifted by 10)
        self.assertEqual(meminfo_mib(text, "MemTotal"), 16785408 >> 10)
        self.assertEqual(meminfo_mib(text, "MemAvailable"), 4194304 >> 10)
        for field in runtime.MEMINFO_FIELDS:
            self.assertIn(field + ":", text)
        with self.assertRaises(ValueError):
            runtime.write_meminfo(path, {"MemTotal": 1})
        # a field the state's ram names is written as it is; the rest read 0
        runtime.write_meminfo(path, {"MemTotal": 1, "MemFree": 0, "MemAvailable": 0, "Cached": 77})
        text = path.read_text(encoding="ascii")
        self.assertEqual(meminfo_mib(text, "Cached"), 77 >> 10)
        self.assertEqual(meminfo_mib(text, "SwapTotal"), 0)

    def test_write_meminfo_failure_leaves_no_temp_and_the_old_document(self):
        path = self.dir / "atomic"
        runtime.write_meminfo(path, {"MemTotal": 16785408, "MemFree": 0, "MemAvailable": 0})
        before = sorted(p.name for p in self.dir.iterdir())
        with mock.patch("os.replace", side_effect=OSError("nope")):
            with self.assertRaises(OSError):
                runtime.write_meminfo(path, {"MemTotal": 2, "MemFree": 0, "MemAvailable": 0})
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), before)   # no temp left behind
        # the old document is whole, not half-written
        self.assertEqual(meminfo_mib(path.read_text(), "MemTotal"), 16785408 >> 10)

    def test_write_meminfo_does_not_follow_a_preexisting_temp_symlink(self):
        path = self.dir / "sym"
        decoy = self.dir / "decoy"
        decoy.write_text("keep\n")
        os.symlink(decoy, path.with_name(f".{path.name}.tmp"))   # the old fixed temp name
        runtime.write_meminfo(path, {"MemTotal": 4096, "MemFree": 0, "MemAvailable": 0})
        self.assertEqual(decoy.read_text(), "keep\n")            # the symlink was not followed
        self.assertEqual(meminfo_mib(path.read_text(), "MemTotal"), 4)

    def test_write_meminfo_concurrent_writers(self):
        path = self.dir / "concurrent"
        errors = []

        def writer(tag):
            try:
                for _ in range(5):
                    runtime.write_meminfo(path, {"MemTotal": 1000 + tag, "MemFree": 0,
                                                 "MemAvailable": 0})
            except Exception as e:                               # noqa: BLE001 - the test reports it
                errors.append(e)

        threads = [threading.Thread(target=writer, args=(t,)) for t in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        self.assertEqual(errors, [])
        # whatever won the last replace, the document is whole
        text = path.read_text()
        self.assertIsNotNone(meminfo_mib(text, "MemTotal"))
        self.assertIn("MemAvailable:", text)

    @unittest.skipIf(shutil.which("bwrap") is None, "bwrap is not installed here")
    def test_bwrap_sees_the_fake_meminfo(self):
        path = self.dir / "mounted"
        runtime.write_meminfo(path, {"MemTotal": 16785408, "MemFree": 8388608, "MemAvailable": 4194304})
        cmd = runtime.meminfo_bwrap(["cat", "/proc/meminfo"], path)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=BWRAP_TIMEOUT_S)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        # the reference reader over the namespace's /proc/meminfo: the fake
        # figures, not the host's
        self.assertEqual(meminfo_mib(proc.stdout, "MemAvailable"), 4194304 >> 10)
        self.assertEqual(meminfo_mib(proc.stdout, "MemTotal"), 16785408 >> 10)
        # a field the fake wrote as 0 reads as 0 inside, not the host's figure
        self.assertEqual(meminfo_mib(proc.stdout, "SwapTotal"), 0)

    def test_meminfo_bwrap_without_bwrap_fails_clearly(self):
        with mock.patch("shutil.which", return_value=None):
            with self.assertRaises(RuntimeError) as ctx:
                runtime.meminfo_bwrap(["true"], self.dir / "meminfo")
        self.assertIn("bwrap", str(ctx.exception))
        self.assertIn("bubblewrap", str(ctx.exception))

    def test_bwrap_prefix_shape(self):
        if shutil.which("bwrap") is None:
            self.skipTest("bwrap is not installed here")
        cmd = runtime.meminfo_bwrap(["python3", "-m", "serve"], self.dir / "meminfo",
                                    extra_args=["--die-with-parent"])
        self.assertEqual(cmd[:6], ["bwrap", "--bind", "/", "/", "--ro-bind", str(self.dir / "meminfo")])
        self.assertEqual(cmd[6:8], ["/proc/meminfo", "--die-with-parent"])
        self.assertEqual(cmd[8:], ["--", "python3", "-m", "serve"])


class TestRouterEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        cls.dir = SCRATCH / "router-env"
        cls.fake = runtime.build_fake_hardware(cls.dir)

    def test_paths_added_env_kept(self):
        base = {"FOO": "bar", "PATH": "/usr/bin:/bin", "LD_LIBRARY_PATH": "/opt/libs",
                "HOME": "/srv/shadow-test-home"}
        env = runtime.router_env(self.fake, SCRATCH / "state.json", base_env=base)
        self.assertEqual(env["FOO"], "bar")
        self.assertEqual(env["HOME"], "/srv/shadow-test-home")
        self.assertEqual(env["PATH"], f"{self.dir}{os.pathsep}/usr/bin:/bin")
        self.assertEqual(env["LD_LIBRARY_PATH"], f"{self.dir}{os.pathsep}/opt/libs")
        self.assertEqual(env["SHADOW_HW_STATE"], str(SCRATCH / "state.json"))
        self.assertEqual(base, {"FOO": "bar", "PATH": "/usr/bin:/bin", "LD_LIBRARY_PATH": "/opt/libs",
                                "HOME": "/srv/shadow-test-home"})          # the input is not mutated

    def test_missing_path_variables_are_created_and_idempotent(self):
        env = runtime.router_env(self.fake, "state", base_env={})
        self.assertEqual(env["PATH"], str(self.dir))
        self.assertEqual(env["LD_LIBRARY_PATH"], str(self.dir))
        again = runtime.router_env(self.fake, "state", base_env=env)
        self.assertEqual(again["PATH"], str(self.dir))              # no duplicate prefix
        self.assertEqual(again["LD_LIBRARY_PATH"], str(self.dir))

    def test_accepts_a_bare_directory(self):
        env = runtime.router_env(self.dir, "state", base_env={})
        self.assertEqual(env["LD_LIBRARY_PATH"], str(self.dir))


class TestBuildAndStage(unittest.TestCase):
    def test_build_locate_and_stage(self):
        out = SCRATCH / "build-check"
        built = runtime.build.build_fake_nvml(out)
        self.assertTrue(built.lib_path.is_file())
        self.assertTrue(built.so_path.is_symlink())
        cuda = out / "libcuda.so.1"
        self.assertTrue(cuda.is_file(), "the fake CUDA checkpoint driver is staged")
        import ctypes
        driver = ctypes.CDLL(str(cuda))
        self.assertEqual(driver.cuInit(0), 0)
        driver.cuCheckpointProcessLock.argtypes = [ctypes.c_int, ctypes.c_void_p]
        self.assertEqual(driver.cuCheckpointProcessLock(os.getpid(), None), 0)
        again = runtime.build.build_fake_nvml(out)                  # reused, not older than the source
        self.assertEqual(again, built)
        found = runtime.build.locate_fake_nvml(out)
        self.assertEqual(found, built)
        self.assertIsNone(runtime.build.locate_fake_nvml(SCRATCH / "nowhere"))
        fake = runtime.build_fake_hardware(out)
        self.assertEqual(fake.nvml, built.lib_path)
        self.assertTrue(os.access(fake.smi, os.X_OK))
        proc = subprocess.run([str(fake.smi)], capture_output=True, text=True, timeout=SMI_TIMEOUT_S)
        self.assertEqual(proc.returncode, 2)                        # it runs, and refuses bare usage

    def test_compiler_failure_is_reported(self):
        with self.assertRaises(runtime.build.BuildError) as ctx:
            runtime.build.build_fake_nvml(SCRATCH / "bad-cc", cc="no-such-compiler-sh1-fakehw")
        self.assertIn("no-such-compiler-sh1-fakehw", str(ctx.exception))

    def test_dangling_alias_is_not_a_reuse(self):
        out = SCRATCH / "alias-check"
        built = runtime.build.build_fake_nvml(out)
        (out / "libnvidia-ml.so").unlink()
        os.symlink("nowhere.so", out / "libnvidia-ml.so")        # dangling alias
        self.assertIsNone(runtime.build.locate_fake_nvml(out))   # locate refuses it too
        self.assertIsNone(runtime.locate_fake_hardware(out))
        (out / "libnvidia-ml.so").unlink()
        os.symlink(runtime.build.STAMP, out / "libnvidia-ml.so")  # repointed at another file
        self.assertIsNone(runtime.build.locate_fake_nvml(out))
        again = runtime.build.build_fake_nvml(out)
        self.assertEqual(again, built)
        self.assertTrue((out / "libnvidia-ml.so").resolve() == built.lib_path.resolve())

    def test_compiler_change_invalidates_the_build(self):
        out = SCRATCH / "stamp-check"
        runtime.build.build_fake_nvml(out, cc="cc")
        stamp = (out / runtime.build.STAMP).read_text()
        self.assertIn("-std=c11", stamp)
        runtime.build.build_fake_nvml(out, cc="/usr/bin/cc")     # a different command: rebuild
        self.assertNotEqual((out / runtime.build.STAMP).read_text(), stamp)


def tearDownModule():
    """Scratch is cleaned after the module: logs/tmp/sh1-fakehw, never /tmp."""
    shutil.rmtree(SCRATCH, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()