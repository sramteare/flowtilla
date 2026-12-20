"""Tests for tools/canary/rollback_alert.sh against a fake HTTP server.

The fake server answers /v1/rollback_signals with a fixed payload; a
fake notify-send on PATH records its arguments. All scratch lives under
the worktree's logs/tmp/.
"""

import json
import os
import shutil
import subprocess
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "tools" / "canary" / "rollback_alert.sh"
SCRATCH = ROOT / "logs" / "tmp" / "rollback_alert_test"


def entry(model="model-a", reason="boot_failed", detail="version gate refused it", engine_bin="/opt/engine/basalt"):
    return {"model": model, "reason": reason, "detail": detail, "engine_bin": engine_bin}


class FakeSignals:
    """A server answering /v1/rollback_signals with `status` and `payload`."""

    def __init__(self, payload, status=200):
        self.payload = payload
        self.status = status
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 - http.server naming
                if self.path != "/v1/rollback_signals" or outer.status != 200:
                    self.send_response(outer.status)
                    self.end_headers()
                    return
                body = json.dumps(outer.payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args, **kwargs):  # keep test output clean
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


class RollbackAlertTest(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(SCRATCH, ignore_errors=True)
        self.dir = SCRATCH
        self.dir.mkdir(parents=True)
        self.questions = self.dir / "questions.md"
        self.questions.write_text("# Questions\n")
        self.notify_record = self.dir / "notify.args"
        bin_dir = self.dir / "bin"
        bin_dir.mkdir()
        fake_notify = bin_dir / "notify-send"
        fake_notify.write_text(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" >> '" + str(self.notify_record) + "'\n"
        )
        fake_notify.chmod(0o755)
        self.env = dict(os.environ)
        self.env["PATH"] = str(bin_dir) + os.pathsep + self.env.get("PATH", "")
        self.server = None

    def tearDown(self):
        if self.server is not None:
            self.server.stop()

    def run_alert(self, payload, timeout, status=200, questions=None, env=None):
        self.server = FakeSignals(payload, status=status)
        return subprocess.run(
            ["bash", str(SCRIPT), self.server.url(), "model-a", str(questions or self.questions), timeout],
            env=env or self.env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def run_alert_dead(self, timeout, env=None, questions=None):
        # A port that answered, then closed: connection refused.
        server = FakeSignals({"rollback_signals": []})
        url = server.url()
        server.stop()
        return subprocess.run(
            ["bash", str(SCRIPT), url, "model-a", str(questions or self.questions), timeout],
            env=env or self.env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def clean_env(self, bin_dir):
        """PATH with the tools the script needs, but no notify-send."""
        import os as _os
        bin_dir.mkdir(exist_ok=True)
        for tool in ("bash", "python3", "date", "dirname", "mkdir", "tr"):
            src = shutil.which(tool)
            assert src, tool
            link = bin_dir / tool
            if link.exists() or link.is_symlink():
                link.unlink()
            link.symlink_to(src)
        env = dict(_os.environ)
        env["PATH"] = str(bin_dir)
        return env

    def test_signal_appends_a_line_and_notifies(self):
        result = self.run_alert({"rollback_signals": [entry()]}, "10")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("SIGNAL model-a boot_failed:", result.stdout)
        lines = self.questions.read_text().splitlines()
        self.assertEqual(len(lines), 2, lines)
        self.assertTrue(lines[1].startswith("- "), lines)
        self.assertIn("rollback signal for model-a:", lines[1])
        self.assertIn("SIGNAL model-a boot_failed: version gate refused it", lines[1])
        self.assertTrue(self.notify_record.exists(), "notify-send was called")
        args = self.notify_record.read_text().splitlines()
        self.assertIn("-u", args)
        self.assertIn("critical", args)
        self.assertIn("rollback signal for model-a", args)

    def test_no_signal_appends_nothing_and_does_not_notify(self):
        result = self.run_alert({"rollback_signals": []}, "2")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.questions.read_text(), "# Questions\n")
        self.assertFalse(self.notify_record.exists())

    def test_unreadable_signals_exit_2_appends_and_notifies(self):
        result = self.run_alert({"rollback_signals": []}, "1", status=500)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        lines = self.questions.read_text().splitlines()
        self.assertEqual(len(lines), 2, lines)
        self.assertTrue(lines[1].startswith("- "), lines)
        self.assertIn("rollback watch for model-a could not read the router's signals:", lines[1])
        self.assertIn("treat as a failed promotion until checked", lines[1])
        self.assertTrue(self.notify_record.exists(), "notify-send was called")
        args = self.notify_record.read_text().splitlines()
        self.assertIn("-u", args)
        self.assertIn("critical", args)

    def test_exit_2_dead_port_appends_and_notifies(self):
        result = self.run_alert_dead("2")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        lines = self.questions.read_text().splitlines()
        self.assertEqual(len(lines), 2, lines)
        self.assertIn("rollback watch for model-a could not read the router's signals:", lines[1])
        self.assertIn("treat as a failed promotion until checked", lines[1])
        self.assertTrue(self.notify_record.exists())
        self.assertIn("critical", self.notify_record.read_text().splitlines())

    def test_exit_2_malformed_body_appends(self):
        result = self.run_alert({"rollback_signals": [{"model": "model-a"}]}, "10")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        lines = self.questions.read_text().splitlines()
        self.assertEqual(len(lines), 2, lines)
        self.assertIn("could not read the router's signals:", lines[1])
        self.assertIn("malformed", lines[1].lower())

    def test_exit_2_without_notify_send_still_appends(self):
        env = self.clean_env(self.dir / "clean-bin")
        result = self.run_alert_dead("2", env=env)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        lines = self.questions.read_text().splitlines()
        self.assertEqual(len(lines), 2, lines)
        self.assertIn("could not read the router's signals:", lines[1])
        self.assertNotIn("notify-send", result.stderr.lower())

    def test_exit_2_creates_missing_questions_directory(self):
        questions = self.dir / "nested" / "deeper" / "questions.md"
        self.assertFalse(questions.parent.exists())
        result = self.run_alert_dead("2", questions=questions)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertTrue(questions.exists())
        self.assertIn("could not read the router's signals:", questions.read_text())

    def test_append_failure_warns_but_keeps_exit_code(self):
        # The questions "file" is a directory: mkdir -p of its dirname
        # succeeds, the append fails, exit 2 must still pass through.
        questions_dir = self.dir / "as-a-directory"
        questions_dir.mkdir()
        result = self.run_alert_dead("2", questions=questions_dir)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("warning", result.stderr.lower())


if __name__ == "__main__":
    unittest.main()
