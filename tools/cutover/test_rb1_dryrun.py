#!/usr/bin/env python3
"""Tests for the RB1 dry-run harness (tools/cutover/rb1_dryrun.py).

Stdlib only, plain unittest. Each test runs the harness end to end on the
fakes as a subprocess - its own scratch state dir under the repository's
ignored logs/tmp, its own free loopback port - and judges the run by its exit
code and its --json document:

- the happy path must pass every step, restore the baseline models through the
  forced rollback, and leave no pid, port or file behind;
- a planted failure (a stub "flowtilla" that refuses to boot) must exit
  non-zero and still leave nothing behind.

The happy path needs a flowtilla binary: $FLOWTILLA_BIN or the repository's
target/release/flowtilla; without one it skips (the planted-failure test needs
no binary). Run with:  python3 tools/cutover/test_rb1_dryrun.py
"""

from __future__ import annotations

import itertools
import json
import os
import socket
import subprocess
import sys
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
    "stop-python", "flowtilla-start", "health", "chat", "plant-trigger",
    "trigger-detected", "rollback-stop-flowtilla", "rollback-python-start",
    "rollback-models", "rollback-chat", "cleanup",
]


def find_flowtilla() -> Path | None:
    given = os.environ.get("FLOWTILLA_BIN")
    if given:
        path = Path(given)
        return path if path.exists() else None
    candidate = REPO / "target" / "release" / "flowtilla"
    return candidate if candidate.exists() else None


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


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False
    except OSError:
        return False


_names = itertools.count(1)


class DryRunTest(unittest.TestCase):
    def setUp(self):
        self.parent = REPO / "logs" / "tmp"
        self.parent.mkdir(parents=True, exist_ok=True)
        self.state = self.parent / f"rb1-test-{os.getpid()}-{next(_names)}"
        self.addCleanup(lambda: subprocess.run(
            ["rm", "-rf", str(self.state)], check=False))

    def run_harness(self, extra: list[str]) -> tuple[int, dict]:
        cmd = [sys.executable, str(HARNESS), "--json",
               "--state-dir", str(self.state), *extra]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=240)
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
            self.assertFalse(pid and pid_alive(pid),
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
        rc, doc = self.run_harness(["--flowtilla", str(binary)])
        self.assertEqual(rc, 0, f"the harness exited {rc}: {doc}")
        self.assertTrue(doc["ok"])
        steps = {row["step"]: row["result"] for row in doc["steps"]}
        self.assertEqual([row["step"] for row in doc["steps"]], EXPECTED_STEPS)
        self.assertTrue(all(result == "PASS" for result in steps.values()),
                        f"not every step passed: {doc['steps']}")
        self.assertTrue(doc["models_restored"],
                        "the rollback did not restore the baseline models")
        self.assertIn("stand-in", doc["python"]["kind"])
        self.assert_nothing_left(doc)

    def test_planted_failure_exits_nonzero(self):
        stub_dir = self.parent / f"rb1-test-stub-{os.getpid()}-{next(_names)}"
        stub_dir.mkdir(exist_ok=True)
        self.addCleanup(lambda: subprocess.run(
            ["rm", "-rf", str(stub_dir)], check=False))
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


if __name__ == "__main__":
    unittest.main(verbosity=2)