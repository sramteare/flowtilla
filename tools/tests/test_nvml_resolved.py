#!/usr/bin/env python3
"""Tests for tools/nvml_resolved.sh (the nvml tripwire)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRIPWIRE = ROOT / "tools" / "nvml_resolved.sh"
BASH = shutil.which("bash") or "/bin/bash"


def run_tripwire(env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [BASH, str(TRIPWIRE)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )


class NvmlResolvedTest(unittest.TestCase):
    def test_baseline_passes(self) -> None:
        proc = run_tripwire()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("PASS", proc.stdout)

    def test_missing_cargo_fails_with_exit_2(self) -> None:
        (ROOT / "logs" / "tmp").mkdir(parents=True, exist_ok=True)
        empty = Path(tempfile.mkdtemp(prefix="nvml-nopath-", dir=ROOT / "logs" / "tmp"))
        try:
            proc = run_tripwire({"PATH": str(empty)})
            self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
            self.assertIn("FAIL cargo tree failed", proc.stdout)
        finally:
            shutil.rmtree(empty, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()