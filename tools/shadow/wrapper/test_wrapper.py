#!/usr/bin/env python3
"""Tests for the shadow's engine wrapper (tools/shadow/wrapper/engine_bin.py)
and the fake-hardware state module (state.py), SH1.

Every test subprocesses the wrapper over a small scripted child
(fake_child.py), with bounded timeouts and no live engine or GPU: the probes
over stub_real.py, the serve runs over fake_child.py's scenarios, and one test
runs the wrapper over the actual conformance fake (fake_batch.py) end to end.
Scratch lives under logs/tmp/sh1-wrapper/ (git-ignored), never /tmp.

Run:  python3 -m unittest -v tools/shadow/wrapper/test_wrapper.py
"""
import hashlib
import json
import os
import select
import shutil
import signal
import socket
import subprocess
import sys
import time
import unittest
import unittest.mock as mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import state
import engine_bin

ENGINE_BIN = HERE / "engine_bin.py"
FAKE_CHILD = HERE / "fake_child.py"
STUB_REAL = HERE / "stub_real.py"
SCRATCH = HERE.parents[2] / "logs" / "tmp" / "sh1-wrapper"

TOKEN0 = "GPU-fake-00000000-0000-0000-0000-000000000000"
TOKEN1 = "GPU-fake-11111111-1111-1111-1111-111111111111"


def fake_state(**over):
    """A two-card fake-hardware state the tests step from."""
    st = {"v": 1,
          "cards": [{"index": 0, "total_mib": 8192, "smi": 0, "token": TOKEN0},
                    {"index": 1, "total_mib": 16384, "smi": 1, "token": TOKEN1}],
          "outside": [], "engines": [], "engine_claim_mib": 0}
    st.update(over)
    return st


class PipeReader:
    """Line reads off a pipe with select timeouts, on the raw fd: a
    BufferedReader would hide lines it already buffered from select."""

    def __init__(self, stream):
        self.fd = stream.fileno()
        self.buf = b""
        self.closed = False

    def read_line(self, timeout):
        """One line (`\\n` included) within `timeout`; None on timeout; b"" at
        EOF (a last partial line comes back first)."""
        deadline = time.monotonic() + timeout
        while True:
            at = self.buf.find(b"\n")
            if at >= 0:
                line, self.buf = self.buf[:at + 1], self.buf[at + 1:]
                return line
            if self.closed:
                return b""
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            r, _, _ = select.select([self.fd], [], [], left)
            if not r:
                continue
            chunk = os.read(self.fd, 65536)
            if not chunk:
                self.closed = True
                if self.buf:
                    line, self.buf = self.buf, b""
                    return line
                return b""
            self.buf += chunk


def read_lines(reader, count, timeout=5.0):
    out = []
    for _ in range(count):
        line = reader.read_line(timeout)
        if line is None:
            raise AssertionError(f"timed out after {timeout:g} s (got {out!r})")
        if line == b"":
            raise AssertionError(f"stdout closed after {out!r}")
        out.append(line)
    return out


def assert_quiet(reader, quiet_s=0.35):
    """Nothing arrives within `quiet_s` and the pipe stays open."""
    line = reader.read_line(quiet_s)
    if line is None:
        return
    if line == b"":
        raise AssertionError("the stdout stream closed while it should stay open")
    raise AssertionError(f"a line arrived when output had to be quiet: {line!r}")

def control(sock_path, message, timeout=5.0):
    """One control-socket exchange (the wrapper may not have bound yet)."""
    sock_path = os.fspath(sock_path)
    end = time.monotonic() + timeout
    while True:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.connect(sock_path)
            break
        except (ConnectionRefusedError, FileNotFoundError):
            s.close()
            if time.monotonic() > end:
                raise
            time.sleep(0.02)
    try:
        s.sendall(message.encode("utf-8") + b"\n")
        rf = s.makefile("rb")
        line = rf.readline()
        if not line:
            raise AssertionError("the control socket closed without an answer")
        return line.decode("utf-8").strip()
    finally:
        s.close()


def status_of(sock_path):
    reply = control(sock_path, "STATUS")
    head, _, body = reply.partition(" ")
    if head != "OK":
        raise AssertionError(f"STATUS answered {reply!r}")
    return json.loads(body)


def pid_gone(pid):
    """The pid is dead (a zombie counts: it was never reaped, it was killed)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            field = f.read().rsplit(b")", 1)[1].split()[0]
    except (OSError, IndexError):
        return True
    return field == b"Z"


class WrapperCase(unittest.TestCase):

    def setUp(self):
        # The control socket lives in the scratch dir, and an AF_UNIX path is
        # capped at 107 chars on Linux: the test name goes in as a short
        # deterministic tag (sha1 of it), not the name itself.
        name = self.id().split(".")[-1]
        self.scratch = SCRATCH / hashlib.sha1(name.encode("utf-8")).hexdigest()[:10]
        shutil.rmtree(self.scratch, ignore_errors=True)
        self.scratch.mkdir(parents=True)
        self.procs = []
        self.readers = {}
        self.state_path = self.scratch / "state.json"
        self.stream_path = self.scratch / "stream.bin"
        self.sock_path = self.scratch / "ctl.sock"

    def tearDown(self):
        for proc in self.procs:
            if proc.poll() is None:
                proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
        shutil.rmtree(self.scratch, ignore_errors=True)

    def env(self, cuda=None, real=None):
        env = dict(os.environ)
        env["SHADOW_HW_STATE"] = str(self.state_path)
        env["SHADOW_STREAM_FILE"] = str(self.stream_path)
        env["SHADOW_CONTROL_SOCK"] = str(self.sock_path)
        env["SHADOW_FAKE_ENGINE"] = str(FAKE_CHILD)
        env.pop("SHADOW_REAL_ENGINE", None)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.pop("STUB_FLAGS", None)
        env.pop("STUB_CODE", None)
        env.pop("FAKE_SCENARIO", None)
        if real is not None:
            env["SHADOW_REAL_ENGINE"] = str(real)
        if cuda is not None:
            env["CUDA_VISIBLE_DEVICES"] = cuda
        return env

    def spawn(self, args, cuda=None, real=None, state_data=None, env_extra=None):
        env = self.env(cuda=cuda, real=real)
        if env_extra:
            env.update(env_extra)
        if state_data is not None:
            self.write_state(state_data)
        proc = subprocess.Popen([sys.executable, str(ENGINE_BIN), *args], env=env,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.procs.append(proc)
        self.readers[proc] = PipeReader(proc.stdout)
        return proc

    def reader(self, proc):
        return self.readers[proc]

    def run_probe(self, args, cuda=None, real=None, env_extra=None):
        env = self.env(cuda=cuda, real=real)
        if env_extra:
            env.update(env_extra)
        return subprocess.run([sys.executable, str(ENGINE_BIN), *args], env=env,
                              capture_output=True, timeout=60)

    def write_state(self, data):
        self.state_path.write_text(json.dumps(data) + "\n", encoding="utf-8")

    def read_state_file(self):
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def wait_for_entry(self, want=1, timeout=5.0):
        """The state once `want` engine entries are in it (a corrupted write
        fails the test: readers only ever see a whole document)."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                st = self.read_state_file()
            except FileNotFoundError:
                st = None
            if st is not None and len(st.get("engines", [])) >= want:
                return st
            time.sleep(0.02)
        raise AssertionError(f"the wrapper did not register ({want} entries) within {timeout:g} s")

    @staticmethod
    def write_stdin(proc, text):
        proc.stdin.write(text.encode("utf-8"))
        proc.stdin.flush()

    @staticmethod
    def close_stdin(proc):
        try:
            proc.stdin.close()
        except OSError:
            pass

    @staticmethod
    def stderr_of(proc):
        err = proc.stderr
        return err.read().decode("utf-8", "replace") if err is not None else ""

    @staticmethod
    def facts(line):
        return {kv.partition("=")[0]: kv.partition("=")[2] for kv in line.decode().split()[1:]}


class ListFlags(WrapperCase):

    def test_relays_the_real_flags(self):
        proc = self.run_probe(["--list-flags"], real=STUB_REAL,
                              env_extra={"STUB_FLAGS": "--serve --model --kv int8 --gpu-plan"})
        self.assertEqual(proc.returncode, 0, proc.stderr.decode())
        self.assertEqual(proc.stdout.decode(), "--serve --model --kv int8 --gpu-plan\n")

    def test_relays_a_failure_whole(self):
        proc = self.run_probe(["--list-flags"], real=STUB_REAL,
                              env_extra={"STUB_FLAGS": "", "STUB_CODE": "2"})
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(proc.stdout, b"")

    def test_needs_the_real_binary(self):
        proc = self.run_probe(["--list-flags"])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("SHADOW_REAL_ENGINE", proc.stderr.decode())


class GpuPlan(WrapperCase):

    BARE = ["--model", "/m.basalt", "--kv", "int8", "--gpu-plan"]

    def plan_run(self, argv, rules, state_over=None):
        st = fake_state(gpu_plan_rules=rules, **(state_over or {}))
        self.write_state(st)
        return self.run_probe(argv)

    def test_builds_the_plan_from_fake_state(self):
        proc = self.plan_run(self.BARE, [{"argv": self.BARE, "cards": [0], "spec": 4096,
                                          "notes": ["a note"], "warning": "a warning"}])
        self.assertEqual(proc.returncode, 0, proc.stderr.decode())
        plan = json.loads(proc.stdout.decode().strip().splitlines()[-1])
        self.assertEqual(plan["devices"], "0")
        self.assertEqual(plan["cards"], [{"smi": 0, "token": TOKEN0, "visible": 0}])
        self.assertEqual(plan["visible_count"], 2)
        self.assertEqual(plan["spec"], 4096)
        self.assertEqual(plan["notes"], ["a note"])
        self.assertEqual(plan["warning"], "a warning")
        self.assertEqual(plan["mode"], "")
        self.assertEqual(plan["shares"], "")
        self.assertEqual(plan["error"], "")

    def test_two_cards_mode_and_shares(self):
        argv = ["--model", "/m.basalt", "--gpu-plan", "--gpu", "1,0",
                "--gpu-mode", "peer", "--gpu-share", "3,1"]
        proc = self.plan_run(argv, [{"argv": argv, "cards": [1, 0], "mode": "peer", "shares": "3,1"}])
        self.assertEqual(proc.returncode, 0, proc.stderr.decode())
        plan = json.loads(proc.stdout.decode().strip().splitlines()[-1])
        self.assertEqual(plan["devices"], "1,0")
        self.assertEqual(plan["mode"], "peer")
        self.assertEqual(plan["shares"], "3,1")
        self.assertEqual([c["smi"] for c in plan["cards"]], [1, 0])
        self.assertEqual([c["visible"] for c in plan["cards"]], [0, 1])
        self.assertEqual([c["token"] for c in plan["cards"]], [TOKEN1, TOKEN0])

    def test_cards_derive_from_the_gpu_word(self):
        argv = ["--model", "/m.basalt", "--gpu-plan", "--gpu", "all"]
        proc = self.plan_run(argv, [{"argv": argv}])
        self.assertEqual(proc.returncode, 0, proc.stderr.decode())
        plan = json.loads(proc.stdout.decode().strip().splitlines()[-1])
        self.assertEqual(plan["devices"], "0,1")
        self.assertEqual(plan["visible_count"], 2)

    def test_a_gpu_word_that_names_no_card_fails(self):
        # A digit word resolves by smi (or token), never by a card's index:
        # --gpu 0 against a card whose smi is 7 names no card, so the plan
        # fails loudly instead of guessing at index 0.
        cards = [{"index": 0, "total_mib": 8192, "smi": 7, "token": "GPU-x"}]
        argv = ["--model", "/m.basalt", "--gpu-plan", "--gpu", "0"]
        proc = self.plan_run(argv, [{"argv": argv}], state_over={"cards": cards})
        self.assertEqual(proc.returncode, 2)
        self.assertIn("no card for", proc.stderr.decode())

    def test_no_rule_fails_loudly(self):
        proc = self.plan_run(self.BARE, [])
        self.assertEqual(proc.returncode, 3)
        self.assertIn("--gpu-plan", proc.stderr.decode())

    def test_the_argv_must_match_exactly(self):
        proc = self.plan_run(self.BARE + ["--gpu", "0"], [{"argv": self.BARE}])
        self.assertEqual(proc.returncode, 3)
        self.assertIn("--gpu", proc.stderr.decode())

    def test_a_rule_can_answer_an_error(self):
        proc = self.plan_run(self.BARE, [{"argv": self.BARE, "error": "no room on card 0"}])
        self.assertEqual(proc.returncode, 0)
        plan = json.loads(proc.stdout.decode().strip())
        self.assertEqual(plan["error"], "no room on card 0")

    def test_a_rule_can_answer_a_refused_flag(self):
        argv = ["--model", "/m.basalt", "--bogus", "--gpu-plan"]
        proc = self.plan_run(argv, [{"argv": argv, "code": 2, "no_plan": True,
                                     "stderr": "basalt: error: unknown argument: --bogus"}])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("unknown argument: --bogus", proc.stderr.decode())
        self.assertEqual(proc.stdout, b"")

    def test_needs_the_state(self):
        env = self.env()
        env.pop("SHADOW_HW_STATE")
        proc = subprocess.run([sys.executable, str(ENGINE_BIN), *self.BARE], env=env,
                              capture_output=True, timeout=60)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("SHADOW_HW_STATE", proc.stderr.decode())


class ServeBasics(WrapperCase):

    def test_stdin_is_recorded_and_relayed(self):
        got = self.scratch / "child-stdin.bin"
        proc = self.spawn(["log", str(got)])
        payload = b"STATS\nVRAM\nGEN 1 1,2\nSLEEP\nPROMPT 5\nhello\n"
        self.write_stdin(proc, payload.decode())
        self.close_stdin(proc)
        self.assertEqual(proc.wait(timeout=10), 0)
        self.assertEqual(self.stream_path.read_bytes(), payload)
        child_got = got.read_bytes()
        self.assertNotIn(b"VRAM", child_got)
        self.assertNotIn(b"SLEEP", child_got)
        self.assertIn(b"GEN 1 1,2\n", child_got)
        self.assertIn(b"PROMPT 5\nhello\n", child_got)

    def test_the_stream_record_is_mode_0600(self):
        # The record holds prompt bytes, so it is created and forced to 0600.
        proc = self.spawn(["talk"])
        read_lines(self.reader(proc), 2)
        self.close_stdin(proc)
        proc.wait(timeout=10)
        self.assertEqual(self.stream_path.stat().st_mode & 0o777, 0o600)

    def test_a_prompt_body_is_never_a_command(self):
        got = self.scratch / "child-stdin.bin"
        proc = self.spawn(["log", str(got)])
        self.write_stdin(proc, "PROMPT 9\nVRAM\nxxxx")
        self.write_stdin(proc, "VRAM\n")
        line = self.reader(proc).read_line(5)
        self.assertIsNotNone(line)
        self.assertTrue(line.startswith(b"VRAM "))
        self.close_stdin(proc)
        self.assertEqual(proc.wait(timeout=10), 0)
        self.assertEqual(got.read_bytes(), b"PROMPT 9\nVRAM\nxxxx")
        self.assertEqual(self.stream_path.read_bytes(), b"PROMPT 9\nVRAM\nxxxxVRAM\n")

    def test_stdout_is_relayed_and_the_child_status_comes_back(self):
        proc = self.spawn(["talk"])
        self.assertEqual(read_lines(self.reader(proc), 2), [b"hello\n", b"world\n"])
        self.close_stdin(proc)
        self.assertEqual(proc.wait(timeout=10), 0)

    def test_the_child_exit_code_is_the_wrappers(self):
        proc = self.spawn(["exit", "3"])
        self.close_stdin(proc)
        self.assertEqual(proc.wait(timeout=10), 3)
        self.assertEqual(self.read_state_file()["engines"], [])

    def test_a_signal_death_comes_back_as_128_plus_the_signal(self):
        proc = self.spawn(["die"])
        self.close_stdin(proc)
        self.assertEqual(proc.wait(timeout=10), 143)

    def test_sigterm_is_forwarded_to_the_child(self):
        proc = self.spawn(["sigterm"])
        read_lines(self.reader(proc), 2)
        proc.send_signal(signal.SIGTERM)
        self.assertEqual(proc.wait(timeout=10), 7)

    def test_a_sigkill_of_the_wrapper_kills_the_child(self):
        proc = self.spawn(["sleeper"])
        st = self.wait_for_entry()
        child_pid = st["engines"][0]["child_pid"]
        proc.kill()
        proc.wait(timeout=10)
        self.assertEqual(proc.returncode, -signal.SIGKILL)
        end = time.monotonic() + 5
        while time.monotonic() < end and not pid_gone(child_pid):
            time.sleep(0.05)
        else:
            if not pid_gone(child_pid):
                self.fail("the fake outlived a SIGKILL of the wrapper")

    def test_serving_needs_its_environment(self):
        env = self.env()
        env.pop("SHADOW_STREAM_FILE")
        proc = subprocess.run([sys.executable, str(ENGINE_BIN), "--serve"], env=env,
                              capture_output=True, timeout=60)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("SHADOW_STREAM_FILE", proc.stderr.decode())


class Registration(WrapperCase):

    def test_the_entry_names_the_wrapper_its_cards_and_the_claim(self):
        st0 = fake_state(engine_claim_mib=4096,
                         outside=[{"pid": 999, "cards": [0], "mib": 512}])
        proc = self.spawn(["--serve", "--model", "/m.basalt", "--max-running", "2"],
                          cuda="0", state_data=st0, env_extra={"FAKE_SCENARIO": "sleeper"})
        st = self.wait_for_entry()
        entry = st["engines"][0]
        self.assertEqual(entry["pid"], proc.pid)
        self.assertIsInstance(entry["child_pid"], int)
        self.assertEqual(entry["cards"], [0])
        self.assertEqual(entry["mib"], 4096)
        self.assertEqual(entry["argv"], ["--serve", "--model", "/m.basalt", "--max-running", "2"])
        proc.kill()
        proc.wait(timeout=10)

    def test_control_socket_is_private(self):
        proc = self.spawn(["sleeper"])
        self.wait_for_entry()
        self.assertEqual(os.stat(self.sock_path).st_mode & 0o777, 0o600)
        proc.kill()
        proc.wait(timeout=10)

    def test_the_entry_is_gone_when_the_wrapper_exits(self):
        proc = self.spawn(["talk"])
        read_lines(self.reader(proc), 2)
        self.close_stdin(proc)
        proc.wait(timeout=10)
        self.assertEqual(self.read_state_file()["engines"], [])

    def test_without_cuda_visible_devices_the_entry_claims_every_card(self):
        # No CUDA_VISIBLE_DEVICES: the engine may run on any card, so the entry
        # claims every card of the state (by smi) and the VRAM free math
        # subtracts the claim from them too - the two stay consistent.
        st0 = fake_state(engine_claim_mib=2048)
        proc = self.spawn(["--serve", "--model", "/m.basalt"], state_data=st0,
                          env_extra={"FAKE_SCENARIO": "sleeper"})
        st = self.wait_for_entry()
        entry = st["engines"][0]
        self.assertEqual(entry["cards"], [0, 1])
        self.assertEqual(entry["mib"], 2048)
        self.write_stdin(proc, "VRAM\n")
        line = self.reader(proc).read_line(5)
        self.assertIsNotNone(line, "no VRAM answer")
        self.assertEqual(self.facts(line)["vram_free_mib"], str(8192 - 2048))
        proc.kill()
        proc.wait(timeout=10)

    def test_two_wrappers_register_side_by_side(self):
        self.write_state(fake_state(engine_claim_mib=1024))
        procs = []
        try:
            for i in range(2):
                env = self.env(cuda="0")
                env["SHADOW_STREAM_FILE"] = str(self.scratch / f"stream{i}.bin")
                env["SHADOW_CONTROL_SOCK"] = str(self.scratch / f"ctl{i}.sock")
                proc = subprocess.Popen([sys.executable, str(ENGINE_BIN), "sleeper"], env=env,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE)
                procs.append(proc)
                self.procs.append(proc)
            st = self.wait_for_entry(want=2)
            self.assertEqual(len({e["pid"] for e in st["engines"]}), 2)
            self.assertIsInstance(self.read_state_file(), dict)
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.kill()


class StateUnit(unittest.TestCase):

    def test_free_mib_is_total_minus_outside_minus_registered(self):
        st = fake_state(outside=[{"pid": 999, "cards": [0], "mib": 512}])
        self.assertEqual(state.card_free_mib(st, 0), 8192 - 512)
        st["engines"] = [{"pid": 1, "cards": [0, 1], "mib": 4096}]
        self.assertEqual(state.card_free_mib(st, 0), 8192 - 512 - 4096)
        self.assertEqual(state.card_free_mib(st, 1), 16384 - 4096)
        self.assertEqual(state.card_free_mib(st, 7), 0)

    def test_visible_cards_reads_cuda_visible_devices(self):
        self.assertEqual(state.visible_cards({"CUDA_VISIBLE_DEVICES": "1,0"}), [1, 0])
        self.assertEqual(state.visible_cards({"CUDA_VISIBLE_DEVICES": "GPU-abc"}), ["GPU-abc"])
        self.assertEqual(state.visible_cards({"CUDA_VISIBLE_DEVICES": ""}), [])
        self.assertEqual(state.visible_cards({}), [])

    def test_register_and_unregister_under_the_lock(self):
        # register() prunes entries of dead pids, so the test uses two pids
        # that are alive: this process and a child it keeps.
        keep = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        path = SCRATCH / "state-unit" / "state.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            state.register(str(path), {"pid": keep.pid, "cards": [0], "mib": 1})
            state.register(str(path), {"pid": os.getpid(), "cards": [1], "mib": 2})
            st = state.read_state(str(path))
            self.assertEqual([e["pid"] for e in st["engines"]], [keep.pid, os.getpid()])
            state.unregister(str(path), keep.pid)
            st = state.read_state(str(path))
            self.assertEqual([e["pid"] for e in st["engines"]], [os.getpid()])
            state.unregister(str(path), keep.pid)  # gone already: not an error
            self.assertEqual(state.read_state(str(path))["engines"][0]["pid"], os.getpid())
        finally:
            keep.kill()
            keep.wait(timeout=5)
            shutil.rmtree(path.parent, ignore_errors=True)

    def test_register_prunes_a_dead_engine(self):
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait(timeout=5)
        path = SCRATCH / "state-unit-dead" / "state.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            state.register(str(path), {"pid": dead.pid, "cards": [0], "mib": 1})
            # a second registration prunes the first engine's dead entry
            state.register(str(path), {"pid": os.getpid(), "cards": [0], "mib": 2})
            st = state.read_state(str(path))
            self.assertEqual([e["pid"] for e in st["engines"]], [os.getpid()])
        finally:
            shutil.rmtree(path.parent, ignore_errors=True)

    def test_a_failed_atomic_write_leaves_no_temp_file(self):
        path = SCRATCH / "state-atomic-fail" / "state.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with mock.patch.object(state.os, "replace", side_effect=OSError("no replace")):
                with self.assertRaises(OSError):
                    state.write_atomic(str(path), {"v": 1})
            self.assertEqual(list(path.parent.iterdir()), [])
        finally:
            shutil.rmtree(path.parent, ignore_errors=True)

    def test_a_zombie_counts_as_gone(self):
        # A zombie has terminated (its VRAM is released), so _alive says gone
        # and prune_dead would drop its entry, even though it is not yet reaped.
        pid = os.fork()
        if pid == 0:
            os._exit(0)
        self.assertGreater(pid, 0)
        try:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                try:
                    with open(f"/proc/{pid}/stat", "rb") as f:
                        field = f.read().rsplit(b")", 1)[1].split()[0]
                except OSError:
                    field = b"Z"
                if field == b"Z":
                    break
                time.sleep(0.01)
            self.assertFalse(state._alive(pid))
        finally:
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                pass


class ScriptedAnswers(WrapperCase):

    def start_serving(self, state_over=None, cuda="0"):
        st = fake_state(engine_claim_mib=4096, **(state_over or {}))
        self.write_state(st)
        proc = self.spawn(["sleeper"], cuda=cuda)
        self.wait_for_entry()
        return proc

    def test_vram_answers_from_the_state(self):
        proc = self.start_serving({"vram": {"expert_slots": 7}})
        self.write_stdin(proc, "VRAM\n")
        line = self.reader(proc).read_line(5)
        self.assertIsNotNone(line, "no VRAM answer")
        self.assertTrue(line.startswith(b"VRAM "))
        facts = self.facts(line)
        self.assertEqual(facts["expert_slots"], "7")
        # free = 8192 total - nothing outside - the 4096 the engine claims
        self.assertEqual(facts["vram_free_mib"], str(8192 - 4096))
        self.close_stdin(proc)
        proc.wait(timeout=10)

    def test_vram_with_a_reserve_and_a_scripted_free_figure(self):
        proc = self.start_serving({"vram": {"expert_slots": 7, "vram_free_mib": 555}})
        self.write_stdin(proc, "VRAM 1024\n")
        line = self.reader(proc).read_line(5)
        self.assertIsNotNone(line, "no VRAM answer")
        self.assertEqual(self.facts(line)["vram_free_mib"], "555")
        self.close_stdin(proc)
        proc.wait(timeout=10)

    def test_sleep_gives_the_vram_back_and_wake_takes_it(self):
        proc = self.start_serving()
        self.write_stdin(proc, "SLEEP\n")
        line = self.reader(proc).read_line(5)
        self.assertIsNotNone(line, "no SLEEP answer")
        facts = self.facts(line)
        self.assertEqual(facts["expert_slots"], "0")
        self.assertEqual(facts["vram_free_mib"], "8192")
        entry = self.read_state_file()["engines"][0]
        self.assertEqual(entry["mib"], 0)
        self.assertEqual(entry["before_mib"], 4096)
        self.write_stdin(proc, "WAKE\n")
        line = self.reader(proc).read_line(5)
        self.assertIsNotNone(line, "no WAKE answer")
        facts = self.facts(line)
        self.assertEqual(facts["vram_free_mib"], str(8192 - 4096))
        entry = self.read_state_file()["engines"][0]
        self.assertEqual(entry["mib"], 4096)
        self.assertNotIn("before_mib", entry)
        self.close_stdin(proc)
        proc.wait(timeout=10)

    def test_repeated_sleep_still_wakes_the_original_vram(self):
        proc = self.start_serving()
        self.write_stdin(proc, "SLEEP\n")
        first = self.reader(proc).read_line(5)
        self.assertIsNotNone(first, "no first SLEEP answer")
        self.write_stdin(proc, "SLEEP\n")
        second = self.reader(proc).read_line(5)
        self.assertIsNotNone(second, "no second SLEEP answer")
        self.assertEqual(self.facts(second)["vram_free_mib"], "8192")
        entry = self.read_state_file()["engines"][0]
        self.assertEqual(entry["mib"], 0)
        self.assertEqual(entry["before_mib"], 4096)
        self.write_stdin(proc, "WAKE\n")
        line = self.reader(proc).read_line(5)
        self.assertIsNotNone(line, "no WAKE answer")
        self.assertEqual(self.facts(line)["vram_free_mib"], str(8192 - 4096))
        self.assertEqual(self.read_state_file()["engines"][0]["mib"], 4096)
        self.close_stdin(proc)
        proc.wait(timeout=10)

    def test_trace_answers_from_the_state(self):
        dump = self.scratch / "dump.bin"
        proc = self.start_serving({"trace": {"path": str(dump)}})
        self.write_stdin(proc, "TRACE\n")
        line = self.reader(proc).read_line(5)
        self.assertEqual(line, f"TRACE path={dump}\n".encode("utf-8"))
        self.close_stdin(proc)
        proc.wait(timeout=10)

    def test_trace_refuses_when_nothing_is_scripted(self):
        proc = self.start_serving()
        self.write_stdin(proc, "TRACE\n")
        line = self.reader(proc).read_line(5)
        self.assertIsNotNone(line, "no TRACE answer")
        self.assertTrue(line.startswith(b"TRACE ERR "))
        self.close_stdin(proc)
        proc.wait(timeout=10)

    def test_enc_is_refused_loudly_and_never_reaches_the_fake(self):
        got = self.scratch / "child-stdin.bin"
        proc = self.spawn(["log", str(got)])
        self.write_stdin(proc, "ENC /img.png /out.npz\n")
        line = self.reader(proc).read_line(5)
        self.assertIsNotNone(line, "no ENC refusal")
        self.assertTrue(line.startswith(b"ENC ERR "))
        self.close_stdin(proc)
        proc.wait(timeout=10)
        self.assertIn("ENC", self.stderr_of(proc))
        self.assertNotIn(b"ENC", got.read_bytes())


class Holds(WrapperCase):

    def test_batch_holds_by_slot_and_releases(self):
        proc = self.spawn(["batch"])
        reader = self.reader(proc)
        lines = read_lines(reader, 3)
        self.assertTrue(lines[0].startswith(b"INFO "))
        self.assertTrue(lines[1].startswith(b"READY "))
        self.assertEqual(lines[2], b"BT 0 101\n")
        self.write_stdin(proc, "GO\n")
        self.assertEqual(reader.read_line(5), b"BWAIT 1\n")
        self.assertEqual(reader.read_line(5), b"BADM 1 0\n")
        assert_quiet(reader)
        st = status_of(self.sock_path)
        self.assertEqual(st["mode"], "batch")
        self.assertEqual(st["slots"], {"0": 3})
        self.assertEqual(control(self.sock_path, "RELEASE 0"), "OK")
        self.assertEqual(read_lines(reader, 3),
                         [b"BT 0 102\n", b"BT 0 103\n", b"BDONE 0 3 stop 60.0\n"])
        assert_quiet(reader)
        self.close_stdin(proc)
        self.assertEqual(proc.wait(timeout=10), 0)

    def test_release_before_the_first_bt_keeps_the_prefix_with_its_token(self):
        # A BP and a continuing BADM that arrive before the first BT are a
        # pre-token prefix, not a held slot: status does not call it held, a
        # premature RELEASE is a no-op, and the prefix goes out only with BT.
        proc = self.spawn(["bpfirst"])
        reader = self.reader(proc)
        read_lines(reader, 2)
        deadline = time.monotonic() + 5
        st = None
        while time.monotonic() < deadline:
            st = status_of(self.sock_path)
            if st.get("pending_slots") == {"0": 2}:
                break
            time.sleep(0.01)
        self.assertEqual(st["pending_slots"], {"0": 2})
        self.assertEqual(st["slots"], {})
        self.assertEqual(control(self.sock_path, "RELEASE 0"), "OK")
        assert_quiet(reader)
        self.write_stdin(proc, "GO\n")
        self.assertEqual(read_lines(reader, 3),
                         [b"BADM 0 1\n", b"BP 0 201 -0.25\n", b"BT 0 201\n"])
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            st = status_of(self.sock_path)
            if st["slots"].get("0") == 2:
                break
            time.sleep(0.01)
        self.assertEqual(st["slots"], {"0": 2})
        self.assertEqual(control(self.sock_path, "RELEASE 0"), "OK")
        self.assertEqual(read_lines(reader, 2),
                         [b"BT 0 202\n", b"BDONE 0 2 stop 4.0\n"])
        self.close_stdin(proc)
        self.assertEqual(proc.wait(timeout=10), 0)

    def test_a_released_slot_holds_again_for_the_next_request(self):
        proc = self.spawn(["batch"])
        reader = self.reader(proc)
        read_lines(reader, 3)
        self.write_stdin(proc, "GO\n")
        reader.read_line(5)
        reader.read_line(5)
        assert_quiet(reader)
        self.assertEqual(control(self.sock_path, "RELEASE 0"), "OK")
        read_lines(reader, 3)
        st = status_of(self.sock_path)
        self.assertEqual(st["slots"], {})
        self.close_stdin(proc)
        proc.wait(timeout=10)

    def test_solo_holds_from_the_first_token_and_releases(self):
        proc = self.spawn(["solo"])
        reader = self.reader(proc)
        lines = read_lines(reader, 3)
        self.assertEqual(lines[2], b"T 101\n")
        self.write_stdin(proc, "GO\n")
        assert_quiet(reader)
        st = status_of(self.sock_path)
        self.assertEqual(st["mode"], "solo")
        self.assertTrue(st["solo_held"])
        self.assertEqual(st["solo_held_lines"], 2)
        self.assertEqual(control(self.sock_path, "RELEASE"), "OK")
        self.assertEqual(read_lines(reader, 2),
                         [b"T 102\n", b"DONE 2 5 1.0 40.0 stop 0 0 0\n"])
        self.close_stdin(proc)
        self.assertEqual(proc.wait(timeout=10), 0)

    def test_bstop_reaches_the_fake_while_its_slot_is_held(self):
        proc = self.spawn(["bstop"])
        reader = self.reader(proc)
        read_lines(reader, 3)
        self.write_stdin(proc, "BSTOP 0\n")
        self.assertEqual(reader.read_line(5), b"PP 5 10 2.0 100.0\n")
        self.write_stdin(proc, "QUIT\n")
        assert_quiet(reader)
        st = status_of(self.sock_path)
        self.assertEqual(st["slots"], {"0": 1})
        self.assertEqual(control(self.sock_path, "RELEASE 0"), "OK")
        self.assertEqual(reader.read_line(5), b"BDONE 0 1 cancel 10.0\n")
        self.close_stdin(proc)
        self.assertEqual(proc.wait(timeout=10), 0)

    def test_a_side_command_is_answered_while_a_request_is_held(self):
        proc = self.spawn(["batch"])
        reader = self.reader(proc)
        read_lines(reader, 3)
        self.write_stdin(proc, "GO\n")
        reader.read_line(5)
        reader.read_line(5)
        assert_quiet(reader)
        self.write_stdin(proc, "TRACE\n")
        line = reader.read_line(5)
        self.assertIsNotNone(line, "TRACE was not answered while the slot was held")
        self.assertTrue(line.startswith(b"TRACE ERR "))
        assert_quiet(reader)
        self.close_stdin(proc)
        proc.wait(timeout=10)

    def test_batch_bp_rides_ahead_of_its_bt_atomically(self):
        # Regression for the logprobs order: BP rides ahead of BT, so the hold
        # must arm on the BT (the token), carrying the BADM and the BP group
        # with it - never forwarding a BP alone, and never a BADM before the
        # first token.
        proc = self.spawn(["batchlp"])
        reader = self.reader(proc)
        read_lines(reader, 2)
        self.write_stdin(proc, "GO\n")
        got = read_lines(reader, 6)
        self.assertEqual(got[0], b"T 300\n")
        self.assertTrue(got[1].startswith(b"DONE "))
        self.assertEqual(got[2], b"BADM 0 1\n")
        self.assertTrue(got[3].startswith(b"BP 0 201"))
        self.assertTrue(got[4].startswith(b"BP 0 202"))
        self.assertEqual(got[5], b"BT 0 201 202\n")
        assert_quiet(reader)
        st = status_of(self.sock_path)
        self.assertEqual(st["slots"], {"0": 3})
        self.assertEqual(control(self.sock_path, "RELEASE 0"), "OK")
        self.assertEqual(read_lines(reader, 3),
                         [b"BP 0 203 -0.25\n", b"BT 0 203\n", b"BDONE 0 3 stop 60.0\n"])
        self.close_stdin(proc)
        self.assertEqual(proc.wait(timeout=10), 0)

    def test_err_does_not_clear_another_slots_hold(self):
        # Regression: an ERR names no slot, so it ends only a solo run; a batch
        # slot's held lines survive it.
        proc = self.spawn(["errhold"])
        reader = self.reader(proc)
        read_lines(reader, 2)
        self.write_stdin(proc, "GO\n")
        self.assertEqual(reader.read_line(5), b"BT 1 301\n")
        self.assertTrue(reader.read_line(5).startswith(b"ERR "))
        assert_quiet(reader)
        st = status_of(self.sock_path)
        self.assertEqual(st["slots"], {"1": 4})
        self.assertEqual(control(self.sock_path, "RELEASE 1"), "OK")
        self.assertEqual(read_lines(reader, 4),
                         [b"BT 1 302\n", b"BT 1 303\n", b"BT 1 304\n", b"BDONE 1 4 stop 40.0\n"])
        self.close_stdin(proc)
        self.assertEqual(proc.wait(timeout=10), 0)

    def test_release_flush_never_reorders_against_the_pump(self):
        # Regression for the flush race: a release flushes its held lines under
        # the same lock the stdout pump forwards through, so a burst released
        # while the child keeps emitting still comes out in exact order.
        n = 8000
        pause = 0.0001
        proc = self.spawn(["stress", str(n), str(pause)])
        reader = self.reader(proc)
        read_lines(reader, 2)
        self.write_stdin(proc, "GO\n")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if status_of(self.sock_path)["slots"].get("0", 0) >= n // 2:
                break
            time.sleep(0.002)
        self.assertEqual(control(self.sock_path, "RELEASE 0"), "OK")
        seq = []
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            line = reader.read_line(5)
            if not line:
                break
            seq.append(line)
            if line.startswith(b"BDONE"):
                break
        expected = [f"BT 0 {i}\n".encode() for i in range(1, n + 1)]
        expected.append(f"BDONE 0 {n} stop 100.0\n".encode())
        self.assertEqual(seq, expected)
        self.close_stdin(proc)
        proc.wait(timeout=10)


class DeathEvent(WrapperCase):

    def test_the_kill_event_exits_with_the_fake_status(self):
        proc = self.spawn(["sleeper"])
        self.wait_for_entry()
        self.assertEqual(control(self.sock_path, "KILL"), "OK killing SIGKILL")
        self.assertEqual(proc.wait(timeout=10), 137)
        self.assertEqual(self.read_state_file()["engines"], [])

    def test_the_kill_event_takes_a_named_signal(self):
        proc = self.spawn(["sigterm"])
        read_lines(self.reader(proc), 2)
        self.assertEqual(control(self.sock_path, "KILL TERM"), "OK killing SIGTERM")
        self.assertEqual(proc.wait(timeout=10), 7)

    def test_an_unknown_control_command_is_refused(self):
        proc = self.spawn(["sleeper"])
        self.wait_for_entry()
        self.assertEqual(control(self.sock_path, "NONSENSE"), "ERR unknown control command")
        proc.kill()
        proc.wait(timeout=10)

    def test_kill_with_extra_args_is_refused_and_kills_nothing(self):
        proc = self.spawn(["sleeper"])
        st = self.wait_for_entry()
        child_pid = st["engines"][0]["child_pid"]
        self.assertEqual(control(self.sock_path, "KILL TERM junk"),
                         "ERR KILL takes KILL or KILL <signal>")
        self.assertIsNone(proc.poll(), "the wrapper died on a bad KILL")
        self.assertFalse(pid_gone(child_pid), "the fake died on a bad KILL")
        proc.kill()
        proc.wait(timeout=10)

    def test_kill_with_an_unknown_signal_is_refused_and_kills_nothing(self):
        proc = self.spawn(["sleeper"])
        st = self.wait_for_entry()
        child_pid = st["engines"][0]["child_pid"]
        self.assertEqual(control(self.sock_path, "KILL junk"),
                         "ERR KILL takes KILL, TERM, INT or a signal number")
        self.assertIsNone(proc.poll(), "the wrapper died on a bad KILL")
        self.assertFalse(pid_gone(child_pid), "the fake died on a bad KILL")
        proc.kill()
        proc.wait(timeout=10)

    def test_kill_takes_a_signal_number(self):
        proc = self.spawn(["sigterm"])
        read_lines(self.reader(proc), 2)
        self.assertEqual(control(self.sock_path, "KILL 15"), "OK killing SIGTERM")
        self.assertEqual(proc.wait(timeout=10), 7)


class SplitterUnit(unittest.TestCase):
    def test_gent_body_bytes_are_not_commands(self):
        # A GENT body may contain protocol words; the byte-counted body is
        # forwarded whole, and only the command after it is answered.
        splitter = engine_bin.Splitter()
        body = b"VRAM 0\nSTOP\n"
        header = b"GENT 8 temp=0.7 " + str(len(body)).encode() + b"\n"
        out = splitter.feed(header + body + b"VRAM\n")
        self.assertEqual([(seg, forward) for seg, forward in out],
                         [(header, True), (body, True), (b"VRAM\n", False)])


class RealFake(WrapperCase):
    """The wrapper over the actual conformance fake (its default path), end to
    end: the words a router passes go through and the fake's answers come
    back, byte for byte."""

    def spawn_default(self, args):
        env = self.env()
        env.pop("SHADOW_FAKE_ENGINE")
        proc = subprocess.Popen([sys.executable, str(ENGINE_BIN), *args], env=env,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.procs.append(proc)
        self.readers[proc] = PipeReader(proc.stdout)
        return proc

    def test_a_solo_run_answers(self):
        proc = self.spawn_default(["--serve", "--model", "/m.basalt"])
        reader = self.reader(proc)
        lines = read_lines(reader, 2)
        self.assertTrue(lines[0].startswith(b"INFO engine="))
        self.assertTrue(lines[1].startswith(b"READY 4096 stop"))
        self.write_stdin(proc, "GEN 3 104,101,108\n")
        # The first token goes through; the rest of the run waits for the
        # driver's release, exactly as in the shadow.
        first = reader.read_line(5)
        self.assertIsNotNone(first, "no first token")
        self.assertTrue(first.startswith(b"T "))
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if status_of(self.sock_path).get("solo_held_lines", 0) >= 3:
                break
            time.sleep(0.02)
        self.assertEqual(control(self.sock_path, "RELEASE"), "OK")
        tokens = []
        while True:
            line = reader.read_line(5)
            self.assertIsNotNone(line, "the run never ended")
            if line.startswith(b"DONE"):
                break
            tokens.append(line)
        self.assertEqual(tokens, [b"T 107\n", b"T 44\n"])
        self.assertEqual(line, b"DONE 3 3 5.0 60.0 length 0 0 0\n")
        self.close_stdin(proc)
        self.assertEqual(proc.wait(timeout=10), 0)

    def test_held_prompts_and_matches_pass_through(self):
        proc = self.spawn_default(["--serve", "--model", "/m.basalt", "--max-running", "0"])
        read_lines(self.reader(proc), 2)
        self.write_stdin(proc, "PROMPT 5\nhello\n")
        self.assertEqual(self.reader(proc).read_line(5), b"PROMPT 1 5\n")
        self.write_stdin(proc, "PMATCH 1\n")
        self.assertEqual(self.reader(proc).read_line(5), b"PMATCH 1\n")
        self.write_stdin(proc, "PFREE 1\n")
        self.write_stdin(proc, "QUIT\n")
        self.close_stdin(proc)
        self.assertEqual(proc.wait(timeout=10), 0)


if __name__ == "__main__":
    unittest.main()