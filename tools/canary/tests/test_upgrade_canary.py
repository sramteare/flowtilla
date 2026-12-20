#!/usr/bin/env python3
import json, os, re, signal, subprocess, sys, tempfile, threading, time, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
SCRIPT = ROOT / "tools" / "canary" / "upgrade_canary.py"
FAKE = ROOT / "tools" / "canary" / "fake_flowtilla.py"
TMP_PARENT = ROOT / "logs" / "tmp"

def free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

class FakeRouter:
    """Copied pattern from test_canary.py (not imported)."""
    def __init__(self):
        self.reservations = {}
        self.calls = []
        self.reserve_status: int | None = None
        self.lock = threading.Lock()
        outer = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass
            def do_GET(self):
                with outer.lock:
                    outer.calls.append(("GET", "/v1/cards", None))
                body = outer.cards_json()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                try:
                    payload = json.loads(self.rfile.read(length) or b"{}")
                except Exception:
                    payload = {}
                with outer.lock:
                    outer.calls.append(("POST", "/v1/cards", payload))
                if "reserve" in payload:
                    if outer.reserve_status:
                        self.send_response(outer.reserve_status)
                        self.end_headers()
                        return
                    card = int(payload["reserve"][0])
                    with outer.lock:
                        outer.reservations[card] = {"holder": payload.get("holder"),
                                                    "pid": payload.get("pid")}
                    self.send_response(200)
                    self.end_headers()
                    return
                if "release" in payload:
                    with outer.lock:
                        outer.reservations.pop(int(payload["release"][0]), None)
                    self.send_response(200)
                    self.end_headers()
                    return
                self.send_response(400)
                self.end_headers()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=lambda: self.httpd.serve_forever(poll_interval=0.05), daemon=True)
    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"
    def cards_json(self):
        cards = []
        for n in range(4):
            res = self.reservations.get(n)
            cards.append({"card": n, "reserved_by": None if res is None else res["holder"],
                          "residents": [] if res is None else [res["holder"]], "free_mib": 97000})
        return json.dumps({"cards": cards}).encode()
    def start(self):
        self.thread.start()
    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()
    def reserves(self):
        with self.lock:
            return [c for c in self.calls if c[0] == "POST" and "reserve" in (c[2] or {})]
    def releases(self):
        with self.lock:
            return [c for c in self.calls if c[0] == "POST" and "release" in (c[2] or {})]

class UpgradeCanaryTest(unittest.TestCase):
    def setUp(self):
        TMP_PARENT.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix="upgrade-canary-", dir=str(TMP_PARENT))
        self.dir = Path(self.tmp.name)
        self.router = FakeRouter()
        self.router.start()
        self.addCleanup(self.router.stop)
        self.addCleanup(self.tmp.cleanup)
        self.pack = self.dir / "pack.bin"
        self.pack.write_bytes(b"fake pack")
        self.out = self.dir / "out"
    def knobs(self, name, **kw):
        path = self.dir / name
        data = {"decode_tok_s": 200, "ttft_ms": 10, "drop_tool_call": False,
                "vision": True, "finish": "length", "never_ready": False, "usage_chunk": True}
        data.update(kw)
        path.write_text(json.dumps(data), encoding="utf-8")
        return path
    def args(self, cur, cand, extra=()):
        return [sys.executable, str(SCRIPT), "--dry-run", "--router", self.router.url,
                "--card", "0", "--flowtilla", str(FAKE), "--current-engine", str(cur),
                "--candidate-engine", str(cand), "--pack", str(self.pack), "--alias", "test-alias",
                "--port", str(free_port()), "--out", str(self.out),
                "--ready-timeout", "10", "--runs", "3", *extra]
    def run_canary(self, cur, cand, extra=()):
        proc = subprocess.run(self.args(cur, cand, extra), capture_output=True, text=True, timeout=50)
        return proc
    def report_md(self):
        return (self.out / "report.md").read_text(encoding="utf-8")
    def report_json(self):
        return json.loads((self.out / "report.json").read_text(encoding="utf-8"))
    def assert_check(self, check, result):
        rows = [ln for ln in self.report_md().splitlines() if ln.startswith(f"| {check} |")]
        self.assertTrue(rows, self.report_md())
        self.assertIn(f"| {result} |", rows[0], rows[0])
        self.assertTrue(any(c["check"] == check and c["result"] == result
                            for c in self.report_json()["checks"]), self.report_json())
    def test_identical_engines_pass(self):
        proc = self.run_canary(self.knobs("cur.json"), self.knobs("cand.json"))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("Overall: PASS", self.report_md())
        self.assertEqual(self.report_json()["overall"], "PASS")
        self.assertEqual(len(self.router.reserves()), 1)
        self.assertEqual(len(self.router.releases()), 1)
    def test_decode_30_percent_slower_fails(self):
        proc = self.run_canary(self.knobs("cur.json"), self.knobs("cand.json", decode_tok_s=140))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("perf:decode", "FAIL")
    def test_candidate_drops_tool_call_fails(self):
        proc = self.run_canary(self.knobs("cur.json"), self.knobs("cand.json", drop_tool_call=True))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("tool", "FAIL")
    def test_finish_stop_where_current_length_fails(self):
        proc = self.run_canary(self.knobs("cur.json"), self.knobs("cand.json", finish="stop"))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("compare:1", "FAIL")
    def test_event_shape_differs_fails(self):
        proc = self.run_canary(self.knobs("cur.json"), self.knobs("cand.json", usage_chunk=False))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("compare:1", "FAIL")
        self.assertIn("event shape", self.report_md())
    def test_candidate_never_ready_releases(self):
        proc = self.run_canary(self.knobs("cur.json"), self.knobs("cand.json", never_ready=True),
                               extra=("--ready-timeout", "3"))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("start:candidate", "FAIL")
        self.assertEqual(len(self.router.releases()), 1)
    def test_threshold_9_percent_passes(self):
        proc = self.run_canary(self.knobs("cur.json"), self.knobs("cand.json", decode_tok_s=182),
                               extra=("--threshold", "10"))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
    def test_threshold_11_percent_fails(self):
        proc = self.run_canary(self.knobs("cur.json"), self.knobs("cand.json", decode_tok_s=178),
                               extra=("--threshold", "10"))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("perf:decode", "FAIL")
    def test_vision_auto_non_vision_skips_image(self):
        proc = self.run_canary(self.knobs("cur.json", vision=False),
                               self.knobs("cand.json", vision=False))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assert_check("image", "SKIP")
    def test_router_refuses_reservation_exit_2(self):
        self.router.reserve_status = 409
        proc = self.run_canary(self.knobs("cur.json"), self.knobs("cand.json"))
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertEqual(len(self.router.reserves()), 1)
        self.assertEqual(len(self.router.releases()), 0)
        self.assertFalse((self.out / "config-candidate.json").exists())
    def test_sigterm_during_candidate(self):
        proc = subprocess.Popen(self.args(self.knobs("cur.json"), self.knobs("cand.json")),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            # Wait until candidate phase: candidate config written.
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and not (self.out / "config-candidate.json").exists():
                time.sleep(0.1)
            self.assertTrue((self.out / "config-candidate.json").exists())
            time.sleep(0.5)
            proc.send_signal(signal.SIGTERM)
            out, _ = proc.communicate(timeout=20)
            self.assertNotEqual(proc.returncode, 0)
            # Card released.
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and not self.router.releases():
                time.sleep(0.1)
            self.assertTrue(self.router.releases(), out)
            # No candidate fake flowtilla left: scan /proc for a python process
            # whose argv names this run's candidate config (pgrep -f would match
            # any outer shell whose command line mentions the fake).
            time.sleep(0.3)
            alive = []
            for entry in Path("/proc").iterdir():
                if not entry.name.isdigit():
                    continue
                try:
                    argv = (entry / "cmdline").read_bytes().split(b"\0")
                except Exception:
                    continue
                if any(a.decode(errors="replace").endswith("fake_flowtilla.py") for a in argv) \
                        and any("config-candidate.json" in a.decode(errors="replace") for a in argv):
                    alive.append(entry.name)
            self.assertEqual(alive, [], out)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate(timeout=5)
    def test_no_home_paths_in_new_files(self):
        home_needle = "/" + "home" + "/"
        tilde_needle = "~" + "/"
        for path in [SCRIPT, FAKE, Path(__file__), ROOT / "tools" / "canary" / "UPGRADE.md"]:
            text = path.read_text(encoding="utf-8")
            self.assertNotIn(home_needle, text, path.name)
            self.assertNotIn(tilde_needle, text, path.name)

if __name__ == "__main__":
    unittest.main()
