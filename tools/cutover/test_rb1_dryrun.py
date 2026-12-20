#!/usr/bin/env python3
"""Tests for the RB1 dry-run harness (tools/cutover/rb1_dryrun.py).

Stdlib only, plain unittest. The end-to-end tests run the harness as a
subprocess - its own scratch state dir under the repository's ignored
logs/tmp, its own free loopback port - and judge the run by its exit code
and its output:

- the happy path (with a short soak) must pass every step, restore the
  baseline models through the forced rollback, and leave no pid, port or
  file behind;
- a planted failure (a stub "flowtilla" that refuses to boot) must exit
  non-zero and still leave nothing behind;
- SIGTERM during the soak must run the cleanup (own trees ended, scratch
  removed, port free) and exit non-zero.

The unit tests import the harness and pin its two safety rules without a
server: the reference tree's venv python is selected from the tree itself,
and the engine sweep finds and ends processes by this run's marker only - a
process spawned after any snapshot is found too, and an unrelated pid is
never signalled.

The end-to-end tests need a flowtilla binary: $FLOWTILLA_BIN or the
repository's target/release/flowtilla; without one they skip (the planted-
failure and the unit tests need no binary). Run with:
  python3 tools/cutover/test_rb1_dryrun.py
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
HARNESS = HERE / "rb1_dryrun.py"
STUB_SOURCE = (
    "#!/usr/bin/env python3\n"
    "import sys\n"
    "sys.stderr.write('stub: refused\\n')\n"
    "sys.exit(1)\n"
)
EXPECTED_STEPS = [
    "scratch", "ports", "python-start", "baseline", "precheck-strays",
    "stop-python", "flowtilla-start", "health", "chat", "soak",
    "plant-trigger", "trigger-detected", "rollback-stop-flowtilla",
    "rollback-python-start", "rollback-models", "rollback-chat", "cleanup",
]


def find_flowtilla() -> Path | None:
    given = os.environ.get("FLOWTILLA_BIN")
    if given:
        path = Path(given)
        return path if path.exists() else None
    candidate = REPO / "target" / "release" / "flowtilla"
    return candidate if candidate.exists() else None


def harness_env() -> dict:
    env = dict(os.environ)
    env.pop("BASALT_REF", None)
    return env


def port_free(port: int) -> bool:
    probe = socket.socket()
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        probe.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        probe.close()


def harness_module():
    """Import the harness as a module for the unit tests, without leaving a
    __pycache__ dir in the repository."""
    sys.dont_write_bytecode = True
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import rb1_dryrun
    return rb1_dryrun


_names = itertools.count(1)


class DryRunTest(unittest.TestCase):
    def setUp(self):
        self.parent = REPO / "logs" / "tmp"
        self.parent.mkdir(parents=True, exist_ok=True)
        self.state = self.parent / f"rb1-test-{os.getpid()}-{next(_names)}"
        self.addCleanup(lambda: shutil.rmtree(self.state, ignore_errors=True))

    def tmp_dir(self, name: str) -> Path:
        path = self.parent / f"rb1-test-{name}-{os.getpid()}-{next(_names)}"
        path.mkdir(parents=True)
        self.addCleanup(lambda: shutil.rmtree(path, ignore_errors=True))
        return path

    def run_harness(self, extra: list[str]) -> tuple[int, dict]:
        cmd = [sys.executable, str(HARNESS), "--json",
               "--state-dir", str(self.state), *extra]
        proc = subprocess.run(cmd, check=False, capture_output=True,
                              text=True, timeout=240, env=harness_env())
        try:
            doc = json.loads(proc.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            self.fail(f"the harness printed no JSON document: {proc.stdout!r} "
                      f"{proc.stderr!r}")
        return proc.returncode, doc

    def assert_nothing_left(self, doc: dict):
        port = doc.get("port")
        self.assertTrue(port and port_free(port),
                        f"port {port} is still bound after the run")
        for name in ("python", "flowtilla"):
            pid = doc.get("pids", {}).get(name)
            self.assertFalse(pid is not None and pid_alive(pid),
                             f"the {name} pid {pid} is still alive after the run")
        for pid in doc.get("pids", {}).get("engine", []):
            self.assertFalse(pid_alive(pid),
                             f"the engine pid {pid} is still alive after the run")
        self.assertFalse(self.state.exists(),
                         "the scratch state dir is still there")

    def test_happy_path(self):
        binary = find_flowtilla()
        if binary is None:
            self.skipTest("no flowtilla binary ($FLOWTILLA_BIN or "
                          "target/release/flowtilla)")
        rc, doc = self.run_harness(["--flowtilla", str(binary),
                                    "--soak-secs", "1"])
        self.assertEqual(rc, 0, f"the harness exited {rc}: {doc}")
        self.assertTrue(doc["ok"])
        self.assertEqual([row["step"] for row in doc["steps"]], EXPECTED_STEPS)
        self.assertTrue(all(row["result"] == "PASS" for row in doc["steps"]),
                        f"not every step passed: {doc['steps']}")
        self.assertTrue(doc["models_restored"],
                        "the rollback did not restore the baseline models")
        self.assertTrue(doc["pids"]["engine"],
                        "no engine pid was recorded")
        self.assertIn("stand-in", doc["python"]["kind"])
        self.assert_nothing_left(doc)

    def test_planted_failure_exits_nonzero(self):
        stub_dir = self.tmp_dir("stub")
        stub = stub_dir / "stub-flowtilla"
        stub.write_text(STUB_SOURCE, encoding="utf-8")
        stub.chmod(0o755)
        rc, doc = self.run_harness(["--flowtilla", str(stub)])
        self.assertNotEqual(rc, 0, "the planted failure did not fail the run")
        self.assertFalse(doc["ok"])
        steps = {row["step"]: row["result"] for row in doc["steps"]}
        self.assertEqual(steps.get("health"), "FAIL",
                         f"the health step should fail on the stub: {doc['steps']}")
        self.assertFalse(doc["models_restored"])
        self.assert_nothing_left(doc)

    def test_interrupt_cleans_up(self):
        binary = find_flowtilla()
        if binary is None:
            self.skipTest("no flowtilla binary ($FLOWTILLA_BIN or "
                          "target/release/flowtilla)")
        proc = subprocess.Popen(
            [sys.executable, str(HARNESS), "--state-dir", str(self.state),
             "--flowtilla", str(binary), "--soak-secs", "120"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            env=harness_env())
        out_pipe = proc.stdout
        assert out_pipe is not None
        port = None
        reached = False
        seen: list[str] = []
        rest = ""
        deadline = time.monotonic() + 90
        try:
            while time.monotonic() < deadline:
                line = out_pipe.readline()
                if not line:
                    break
                seen.append(line)
                if line.startswith("rb1: port "):
                    port = int(line.split()[-1])
                if line.startswith("PASS chat"):
                    reached = True
                    break
            self.assertTrue(reached,
                            f"the run never reached its chat step: {''.join(seen)!r}")
            proc.send_signal(signal.SIGTERM)
            rest = out_pipe.read()
            rc = proc.wait(timeout=90)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=30)
        out = "".join(seen) + rest
        self.assertNotEqual(rc, 0, "the interrupt did not fail the run")
        self.assertIn("interrupt", out)
        self.assertIn("cleanup", out)
        self.assertIn("not ok", out)
        self.assertTrue(port and port_free(port),
                        f"port {port} is still bound after the interrupt")
        self.assertFalse(self.state.exists(),
                         "the scratch dir survived the interrupt")


class UnitTest(unittest.TestCase):
    def test_ref_python_selection(self):
        rb = harness_module()
        root = REPO / "logs" / "tmp" / f"rb1-test-ref-{os.getpid()}-{next(_names)}"
        (root / ".venv" / "bin").mkdir(parents=True)
        py = root / ".venv" / "bin" / "python"
        py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        bare = REPO / "logs" / "tmp" / f"rb1-test-refbare-{os.getpid()}-{next(_names)}"
        bare.mkdir(parents=True)
        try:
            # the tree's own venv python is selected, never the harness's
            self.assertEqual(rb.ref_python(root), py)
            # a tree without one is refused by the caller with a clear error
            self.assertIsNone(rb.ref_python(bare))
        finally:
            shutil.rmtree(root, ignore_errors=True)
            shutil.rmtree(bare, ignore_errors=True)

    def test_engine_sweep_is_marker_only(self):
        rb = harness_module()
        root = REPO / "logs" / "tmp" / f"rb1-test-marker-{os.getpid()}-{next(_names)}"
        root.mkdir(parents=True)
        # A marker path no real process carries: only a process started with
        # it in its argv matches.
        marker = str(root / "fake_engine.py")
        sleeper = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(300)", marker])
        bystander = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(300)"])
        try:
            # A process spawned after any snapshot is found by the marker
            # alone: the sweep re-enumerates, it does not trust a record.
            deadline = time.monotonic() + 10
            while sleeper.pid not in rb.marker_pids(marker):
                if time.monotonic() >= deadline:
                    self.fail("the marker sweep never saw the sleeper")
                time.sleep(0.05)
            ok, why = rb.end_marker_processes(marker)
            self.assertTrue(ok, why)
            sleeper.wait(timeout=10)
            self.assertNotIn(sleeper.pid, rb.marker_pids(marker))
            # The unrelated pid was never signalled: it is still alive.
            self.assertIsNone(bystander.poll())
        finally:
            for child in (sleeper, bystander):
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=10)
            shutil.rmtree(root, ignore_errors=True)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


if __name__ == "__main__":
    unittest.main(verbosity=2)