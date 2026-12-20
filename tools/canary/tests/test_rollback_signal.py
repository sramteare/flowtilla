"""Tests for tools/canary/rollback_signal.py against a fake HTTP server."""

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "tools" / "canary" / "rollback_signal.py"


def signal(model="model-a", reason="boot_failed", detail="version gate refused it", engine_bin: str | None = "/opt/engine/basalt"):
    return {"model": model, "reason": reason, "detail": detail, "engine_bin": engine_bin}


class FakeMetrics:
    """A /metrics server answering `payloads` in order (the last one repeats)."""

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.requests = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 - http.server naming
                if self.path != "/metrics":
                    self.send_response(404)
                    self.end_headers()
                    return
                index = min(outer.requests, len(outer.payloads) - 1)
                outer.requests += 1
                body = json.dumps(outer.payloads[index]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):  # noqa: A002 - http.server naming
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        return False


def run_tool(url, *args):
    return subprocess.run(
        [sys.executable, str(TOOL), "--url", url, *args],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


class RollbackSignalTests(unittest.TestCase):
    def test_no_signals_exits_0(self):
        with FakeMetrics([{"rollback_signals": []}]) as server:
            result = run_tool(server.url)
        self.assertEqual(result.returncode, 0, result)
        self.assertEqual(result.stdout, "")

    def test_boot_failed_exits_1_and_prints_the_line(self):
        with FakeMetrics([{"rollback_signals": [signal()]}]) as server:
            result = run_tool(server.url)
        self.assertEqual(result.returncode, 1, result)
        self.assertEqual(
            result.stdout,
            "SIGNAL model-a boot_failed: version gate refused it (engine /opt/engine/basalt)\n",
        )

    def test_null_engine_bin_prints_null(self):
        with FakeMetrics([{"rollback_signals": [signal(engine_bin=None)]}]) as server:
            result = run_tool(server.url)
        self.assertEqual(result.returncode, 1, result)
        self.assertIn("(engine null)", result.stdout)

    def test_model_filter_ignores_other_models(self):
        payload = {"rollback_signals": [signal(), signal(model="model-b", reason="not_understood",
                                                          detail="malformed 1, unknown_word 0")]}
        with FakeMetrics([payload]) as server:
            result = run_tool(server.url, "--model", "model-b")
        self.assertEqual(result.returncode, 1, result)
        self.assertEqual(result.stdout, "SIGNAL model-b not_understood: malformed 1, unknown_word 0 (engine /opt/engine/basalt)\n")
        with FakeMetrics([payload]) as server:
            result = run_tool(server.url, "--model", "model-c")
        self.assertEqual(result.returncode, 0, result)
        self.assertEqual(result.stdout, "")

    def test_missing_key_exits_2(self):
        with FakeMetrics([{"models": []}]) as server:
            result = run_tool(server.url)
        self.assertEqual(result.returncode, 2, result)

    def test_unreachable_exits_2(self):
        with FakeMetrics([{"rollback_signals": []}]) as server:
            url = server.url
        # The server is closed now; nothing answers on its port.
        result = run_tool(url)
        self.assertEqual(result.returncode, 2, result)

    def test_watch_sees_a_signal_appearing_after_two_polls(self):
        payloads = [
            {"rollback_signals": []},
            {"rollback_signals": []},
            {"rollback_signals": [signal()]},
        ]
        with FakeMetrics(payloads) as server:
            result = run_tool(server.url, "--watch", "0.05", "--timeout", "5")
            self.assertGreaterEqual(server.requests, 3)
        self.assertEqual(result.returncode, 1, result)
        self.assertIn("SIGNAL model-a boot_failed", result.stdout)

    def test_watch_times_out_with_no_signal(self):
        with FakeMetrics([{"rollback_signals": []}]) as server:
            result = run_tool(server.url, "--watch", "0.05", "--timeout", "0.2")
        self.assertEqual(result.returncode, 0, result)

    def test_scratch_dirs_live_under_logs_tmp(self):
        # The suite's scratch convention: temp dirs under logs/tmp/, never /tmp.
        logs_tmp = ROOT / "logs" / "tmp"
        logs_tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=logs_tmp) as scratch:
            self.assertTrue(Path(scratch).is_relative_to(logs_tmp))


if __name__ == "__main__":
    unittest.main()
