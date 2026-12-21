#!/usr/bin/env python3
"""Check the golden fixtures for the "combined" console metrics.

Skips when BASALT_REF is unset; otherwise regenerates in memory with
`tools/metrics_combined_fixtures.py --check` (using $BASALT_REF/.venv/bin/python -I)
and asserts it passes.

Run: BASALT_REF=... python3 -m unittest tools.tests.test_metrics_combined_fixtures -v
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "tools" / "metrics_combined_fixtures.py"


@unittest.skipUnless(os.environ.get("BASALT_REF"),
                     "BASALT_REF is not set: combined-fixtures check needs the Python reference")
class TestMetricsCombinedFixtures(unittest.TestCase):
    def test_check_passes(self):
        python = Path(os.environ["BASALT_REF"]) / ".venv" / "bin" / "python"
        proc = subprocess.run(
            [str(python), "-I", str(TOOL), "--check"],
            capture_output=True, text=True, env=dict(os.environ))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("check ok", proc.stdout)


if __name__ == "__main__":
    unittest.main()
