"""Tests for tools/canary/rollback_signal.py against a fake HTTP server."""

import json
import socket
import subprocess
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "tools" / "canary" / "rollback_signal.py"


def signal(model="model-a", reason="boot_failed", detail="version gate refused it", engine_bin: str | None = "/opt/engine/basalt"):
    return {"model": model, "reason": reason, "detail": detail, "engine_bin": engine_bin}


class FakeMetrics:
    """A server answering `payloads` in order (the last one repeats).

    By default only /metrics answers and /v1/rollback_signals 404s (an
    older router, so the tool falls back). With `serve_primary`, the
    /v1 route answers instead; `serve_metrics=False` makes /metrics 404
    so only the primary route can succeed."""

    def __init__(self, payloads, serve_primary=False, serve_metrics=True, port=0):
        self.payloads = list(payloads)
        self.requests = 0
        self.serve_primary = serve_primary
        self.serve_metrics = serve_metrics
        self.port = port
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 - http.server naming
                if (self.path == "/v1/rollback_signals" and not outer.serve_primary) or (
                    self.path == "/metrics" and not outer.serve_metrics
                ) or self.path not in ("/metrics", "/v1/rollback_signals"):
                    self.send_response(404)
                    self.end_headers()
                    return
                index = min(outer.requests, len(outer.payloads) - 1)
                outer.requests += 1
                if outer.payloads[index] is None:
                    self.send_response(500)
                    self.end_headers()
                    return
                body = json.dumps(outer.payloads[index]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):  # noqa: A002 - http.server naming
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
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

    def test_primary_route_answers_without_metrics(self):
        with FakeMetrics([{"rollback_signals": [signal()]}], serve_primary=True, serve_metrics=False) as server:
            result = run_tool(server.url)
        self.assertEqual(result.returncode, 1, result)
        self.assertIn("SIGNAL model-a boot_failed", result.stdout)

    def test_fallback_to_metrics_on_404(self):
        with FakeMetrics([{"rollback_signals": [signal()]}], serve_primary=False, serve_metrics=True) as server:
            result = run_tool(server.url)
        self.assertEqual(result.returncode, 1, result)
        self.assertIn("SIGNAL model-a boot_failed", result.stdout)

    def test_nan_and_infinity_rejected(self):
        for args in (("--watch", "nan"), ("--watch", "inf"), ("--watch", "-inf"),
                     ("--watch", "0.1", "--timeout", "inf"), ("--watch", "0"), ("--watch", "-1")):
            result = run_tool("http://127.0.0.1:1", *args)
            self.assertEqual(result.returncode, 2, (args, result))

    def test_timeout_without_watch_is_an_error(self):
        result = run_tool("http://127.0.0.1:1", "--timeout", "1")
        self.assertEqual(result.returncode, 2, result)
        self.assertIn("usage", result.stderr.lower())

    def test_malformed_entry_exits_2(self):
        bad_payloads = [
            {"rollback_signals": [{"model": "model-a"}]},
            {"rollback_signals": [{"model": 1, "reason": "boot_failed", "detail": "x", "engine_bin": None}]},
            {"rollback_signals": [{"model": "model-a", "reason": "boot_failed", "detail": "x", "engine_bin": 3}]},
            {"rollback_signals": ["not-a-dict"]},
            {"rollback_signals": "not-a-list"},
        ]
        for payload in bad_payloads:
            with FakeMetrics([payload]) as server:
                result = run_tool(server.url)
            self.assertEqual(result.returncode, 2, (payload, result))
            self.assertNotIn("Traceback", result.stderr)

    def test_watch_over_a_closed_port_that_opens_later(self):
        # Reserve a port, close it, then serve on it after a delay.
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        url = f"http://127.0.0.1:{port}"

        def serve_later():
            time.sleep(0.3)
            with FakeMetrics([{"rollback_signals": [signal()]}], serve_primary=True, port=port) as server:
                # Keep the server up while the tool polls: block on the
                # request count reaching 1, then shut down.
                deadline = time.monotonic() + 10
                while server.requests < 1 and time.monotonic() < deadline:
                    time.sleep(0.02)
                # Stay up briefly so the tool's read completes.
                time.sleep(0.2)

        thread = threading.Thread(target=serve_later, daemon=True)
        thread.start()
        started = time.monotonic()
        result = run_tool(url, "--watch", "0.05", "--timeout", "5")
        self.assertEqual(result.returncode, 1, result)
        self.assertIn("SIGNAL model-a boot_failed", result.stdout)
        self.assertGreaterEqual(time.monotonic() - started, 0.25)

    def test_watch_dead_port_after_a_good_read_exits_2_within_three_polls(self):
        with FakeMetrics([{"rollback_signals": []}], serve_primary=True) as server:
            proc = subprocess.Popen(
                [sys.executable, str(TOOL), "--url", server.url, "--watch", "0.05", "--timeout", "10"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            deadline = time.monotonic() + 5
            while server.requests < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertGreaterEqual(server.requests, 1)
            # Kill the server: the next polls get connection refused.
            server.server.shutdown()
            server.server.server_close()
            started = time.monotonic()
            try:
                stdout, stderr = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                stdout, stderr = proc.communicate()
                self.fail("watcher kept polling a dead port instead of exiting 2")
            elapsed = time.monotonic() - started
        self.assertEqual(proc.returncode, 2, (stdout, stderr))
        self.assertLess(elapsed, 2.0, "exit 2 should come within ~3 polls, not the 10 s deadline")
        combined = stdout + stderr
        self.assertIn("the router stopped answering after 1 good reads", combined)
        self.assertIn("it may have crashed: check the router's unit", combined)

    def test_watch_one_transient_failure_between_good_reads_still_exits_0(self):
        payloads = [
            {"rollback_signals": []},
            None,
            {"rollback_signals": []},
        ]
        with FakeMetrics(payloads) as server:
            result = run_tool(server.url, "--watch", "0.05", "--timeout", "0.3")
            self.assertGreaterEqual(server.requests, 3)
        self.assertEqual(result.returncode, 0, result)

    def test_watch_no_read_ever_succeeds_exits_2_at_the_deadline(self):
        with FakeMetrics([{"rollback_signals": []}]) as server:
            url = server.url
        started = time.monotonic()
        result = run_tool(url, "--watch", "0.05", "--timeout", "0.4")
        elapsed = time.monotonic() - started
        self.assertEqual(result.returncode, 2, result)
        self.assertGreaterEqual(elapsed, 0.4)
        self.assertLess(elapsed, 1.4, "the deadline is not overrun")


if __name__ == "__main__":
    unittest.main()
