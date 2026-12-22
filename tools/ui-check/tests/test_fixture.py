from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tools" / "ui-check"))
import fixture

TMP_BASE = REPO_ROOT / "logs" / "tmp"


class FixtureTests(unittest.TestCase):
    def setUp(self):
        TMP_BASE.mkdir(parents=True, exist_ok=True)
        self.out_dir = Path(tempfile.mkdtemp(dir=TMP_BASE))
        self.paths = fixture.write_fixture(self.out_dir)

    def tearDown(self):
        shutil.rmtree(self.out_dir)

    def test_pack_header_and_sections(self):
        data = Path(self.paths["pack"]).read_bytes()
        self.assertEqual(data[:8], b"BASALTMF")
        version, count = struct.unpack_from("<II", data, 8)
        total_size = struct.unpack_from("<Q", data, 16)[0]
        self.assertEqual(version, 2)
        self.assertEqual(count, 5)
        self.assertEqual(total_size, len(data))

        names = []
        offsets = []
        bodies = []
        for index in range(count):
            entry = 64 + index * 128
            name = data[entry : entry + 64].split(b"\0", 1)[0].decode("utf-8")
            offset, size = struct.unpack_from("<QQ", data, entry + 64)
            digest = data[entry + 80 : entry + 112]
            body = data[offset : offset + size]
            self.assertEqual(len(body), size)
            self.assertEqual(hashlib.sha256(body).digest(), digest)
            names.append(name)
            offsets.append(offset)
            bodies.append(body)

        self.assertEqual(offsets[0], 65536)
        self.assertEqual(
            names,
            [
                "meta",
                "tokenizer/vocab.json",
                "tokenizer/merges.txt",
                "tokenizer/token_type.json",
                "tokenizer/tokenizer.json",
            ],
        )
        self.assertEqual(json.loads(bodies[0])["name"], "ui-alpha")

    def test_engine_bin_lists_flags(self):
        result = subprocess.run(
            [self.paths["engine_bin"], "--list-flags"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), 22)
        self.assertIn("--serve", lines)
        self.assertIn("--gpu-plan", lines)

    def test_config_and_events(self):
        config = json.loads(Path(self.paths["config"]).read_text(encoding="utf-8"))
        self.assertEqual(
            [model["alias"] for model in config["models"]], ["ui-alpha", "ui-beta"]
        )
        for model in config["models"]:
            self.assertEqual(model["model"], self.paths["pack"])

        alpha, beta = config["models"]
        self.assertEqual(
            alpha["placements"][0], {"gpu": [0, 1], "gpu-mode": "split"}
        )
        self.assertEqual(beta["placements"][0], {"gpu": 1})
        self.assertEqual(alpha["vram-budget-mib"], 40000)
        self.assertEqual(beta["vram-budget-mib"], 40000)

        lines = Path(self.paths["events"]).read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 3)
        for line in lines:
            self.assertEqual(json.loads(line)["event"], "note")

    def test_fake_hardware_staged(self):
        self.assertTrue(Path(self.paths["hw_dir"], "libnvidia-ml.so.1").exists())
        self.assertTrue(
            os.access(Path(self.paths["hw_dir"], "nvidia-smi"), os.X_OK)
        )
        state = json.loads(Path(self.paths["hw_state"]).read_text(encoding="utf-8"))
        self.assertEqual(len(state["cards"]), 2)
        for card in state["cards"]:
            self.assertEqual(card["total_mib"], 98304)


if __name__ == "__main__":
    unittest.main()
