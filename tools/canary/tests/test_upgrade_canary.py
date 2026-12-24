#!/usr/bin/env python3
import importlib.util, json, os, re, signal, subprocess, sys, tempfile, threading, time, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "upgrade_canary_mod", Path(__file__).resolve().parent.parent / "upgrade_canary.py")
assert _spec is not None and _spec.loader is not None
UC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(UC)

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
        self.release_status: int | None = None
        self.free_mib = 97000
        self.forget_after_gets: int | None = None
        self.get_count = 0
        self._forgotten = False
        self.lock = threading.Lock()
        outer = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass
            def do_GET(self):
                with outer.lock:
                    outer.calls.append(("GET", "/v1/cards", None))
                    outer.get_count += 1
                    if outer.forget_after_gets and not outer._forgotten \
                            and outer.get_count >= outer.forget_after_gets:
                        outer._forgotten = True
                        outer.reservations.clear()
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
                    if outer.release_status:
                        self.send_response(outer.release_status)
                        self.end_headers()
                        return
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
                          "residents": [] if res is None else [res["holder"]], "free_mib": self.free_mib})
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
    def knobs(self, name, fast=False, **kw):
        path = self.dir / name
        data = {"decode_tok_s": 200, "ttft_ms": 200, "decode_scale": 1.0,
                "drop_tool_call": False, "vision": True, "finish": "length",
                "never_ready": False, "usage_chunk": True,
                "props_missing": False, "no_modalities": False, "no_finish": False,
                 "perf_no_usage": False, "perf_fail_first": False,
                 "spawn_stubborn_child": False, "hang_health": False, "no_wire_tap": False, "tool_thinks": 0}
        if fast:
            data.update({"ttft_ms": 100, "decode_tok_s": 400})
        data.update(kw)
        path.write_text(json.dumps(data), encoding="utf-8")
        return path
    def make_canary(self, extra=()):
        # Build a Canary without running it, for unit-level probe tests.
        args = UC.parse_args(["--dry-run", "--router", self.router.url,
                              "--card", "0", "--flowtilla", str(FAKE),
                              "--current-engine", str(self.knobs("u-cur.json", fast=True)),
                              "--candidate-engine", str(self.knobs("u-cand.json", fast=True)),
                              "--pack", str(self.pack), "--alias", "test-alias",
                              "--port", str(free_port()), "--out", str(self.out),
                              "--ready-timeout", "5", "--runs", "3", *extra])
        return UC.Canary(args)
    def args(self, cur, cand, extra=()):
        extra = tuple(extra)
        # Non-perf tests must not fail on wall-clock jitter: default to a
        # threshold that cannot trip on realistic noise, unless the caller
        # explicitly gave --threshold (in either --threshold V or
        # --threshold=V form).
        if not any(tok == "--threshold" or tok.startswith("--threshold=")
                   for tok in extra):
            extra = (*extra, "--threshold", "1000")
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
        for check in ("conversation", "tool", "image", "compare:1", "compare:2",
                      "compare:3", "compare:4", "perf:decode", "perf:prefill",
                      "perf:ttft", "release"):
            self.assert_check(check, "PASS")
    def test_decode_30_percent_slower_fails(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True), self.knobs("cand.json", fast=True, decode_tok_s=140),
                               extra=("--threshold", "10"))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("perf:decode", "FAIL")
    def test_default_threshold_1000_and_explicit_threshold_preserved(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True), self.knobs("cand.json", fast=True))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(self.report_json()["args"]["threshold"], 1000.0)
        # Fresh out dir so the second run's report is not confused with the first.
        self.out = self.dir / "out-explicit-threshold"
        proc = self.run_canary(self.knobs("cur-explicit.json", fast=True),
                               self.knobs("cand-explicit.json", fast=True),
                               extra=("--threshold", "10"))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(self.report_json()["args"]["threshold"], 10.0)
    def test_candidate_drops_tool_call_fails(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True), self.knobs("cand.json", fast=True, drop_tool_call=True))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("tool", "FAIL")

    def test_a_thinking_model_calls_the_tool_within_the_tool_budget(self):
        # DeepSeek reasons about 57 tokens before its get_weather call: the tool probe's own budget
        # (512) covers it, where the old 32 ended at `length` with no call.
        proc = self.run_canary(self.knobs("cur.json", fast=True, tool_thinks=57),
                               self.knobs("cand.json", fast=True, tool_thinks=57))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assert_check("tool", "PASS")
    def test_a_tool_probe_length_stop_names_the_finish_reason(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True),
                               self.knobs("cand.json", fast=True, tool_thinks=1000))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("tool", "FAIL")
        self.assertIn("finish_reason length: the reply used all 512 max_tokens before any tool call",
                      proc.stdout)
        detail = self.report_json()
        self.assertIn("finish_reason", json.dumps(detail))
    def test_finish_stop_where_current_length_fails(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True), self.knobs("cand.json", fast=True, finish="stop"))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("compare:1", "FAIL")
    def test_event_shape_differs_fails(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True), self.knobs("cand.json", fast=True, usage_chunk=False))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("compare:1", "FAIL")
        self.assertIn("event shape", self.report_md())
    def test_candidate_never_ready_releases(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True), self.knobs("cand.json", never_ready=True),
                               extra=("--ready-timeout", "3"))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("start:candidate", "FAIL")
        self.assertEqual(len(self.router.releases()), 1)
        # Item 12: start failure makes comparison rows FAIL, not SKIP.
        for check in ("conversation", "tool", "image", "compare:1", "perf:decode"):
            self.assert_check(check, "FAIL")
        self.assertIn("not reached on candidate", self.report_md())
    def test_decode_well_under_threshold_passes(self):
        proc = self.run_canary(self.knobs("cur.json"), self.knobs("cand.json", decode_scale=1.05),
                               extra=("--threshold", "10"))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assert_check("perf:decode", "PASS")
        data = self.report_json()
        row = [c for c in data["checks"] if c["check"] == "perf:decode"][0]
        self.assertRegex(row["note"], r"change -\d+\.\d+% \(threshold 10\.0%\)")
        cur = data["engines"]["current"]["probes"]["perf"]["median"]["decode_tok_s"]
        cand = data["engines"]["candidate"]["probes"]["perf"]["median"]["decode_tok_s"]
        change = (cand - cur) / cur * 100.0
        self.assertTrue(-8.0 < change < -2.0, f"decode change {change}% from {cur} to {cand}")
    def test_decode_well_over_threshold_fails(self):
        proc = self.run_canary(self.knobs("cur.json"), self.knobs("cand.json", decode_scale=1.25),
                               extra=("--threshold", "10"))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("perf:decode", "FAIL")
        data = self.report_json()
        row = [c for c in data["checks"] if c["check"] == "perf:decode"][0]
        self.assertRegex(row["note"], r"change -\d+\.\d+% \(threshold 10\.0%\)")
        cur = data["engines"]["current"]["probes"]["perf"]["median"]["decode_tok_s"]
        cand = data["engines"]["candidate"]["probes"]["perf"]["median"]["decode_tok_s"]
        change = (cand - cur) / cur * 100.0
        self.assertLess(change, -15.0, f"decode change {change}% from {cur} to {cand}")
    def test_vision_auto_non_vision_fails_when_dynamic_asked(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True, vision=False),
                               self.knobs("cand.json", fast=True, vision=False))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("vision:current", "FAIL")
        self.assert_check("vision:candidate", "FAIL")
        self.assertIn("vision was asked (--model-vision dynamic, written as dynamic) but the model reports no vision", self.report_md())
    def test_router_refuses_reservation_exit_2(self):
        self.router.reserve_status = 409
        proc = self.run_canary(self.knobs("cur.json", fast=True), self.knobs("cand.json", fast=True))
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertEqual(len(self.router.reserves()), 1)
        self.assertEqual(len(self.router.releases()), 0)
        self.assertFalse((self.out / "config-candidate.json").exists())
    def test_sigterm_during_candidate(self):
        proc = subprocess.Popen(self.args(self.knobs("cur.json", fast=True), self.knobs("cand.json", fast=True)),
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
            self.assertEqual(proc.returncode, 143, out)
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
    # --- Item 1: fragmented streaming tool calls ---
    def test_check_tool_answer_fragmented(self):
        args = json.dumps({"city": "Paris"})
        events = [(0.0, {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "c1", "type": "function",
             "function": {"name": "get_weather", "arguments": ""}}]}}]}),
                  (0.1, {"choices": [{"delta": {"tool_calls": [
                      {"index": 0, "function": {"arguments": args[:4]}}]}}]}),
                  (0.2, {"choices": [{"delta": {"tool_calls": [
                      {"index": 0, "function": {"arguments": args[4:]}}]}}]}),
                  (0.3, "DONE")]
        ok, why, found = UC.check_tool_answer(None, events)
        self.assertTrue(ok, why)
        self.assertEqual(found, {"city": "Paris"})
    # --- Item 2: /metrics loaded rule + generated config ---
    def test_metrics_loaded_rule(self):
        good = {"models": [{"id": "test-alias", "status": {"value": "loaded"}}]}
        self.assertTrue(UC.metrics_loaded(good, "test-alias"))
        self.assertFalse(UC.metrics_loaded({"models": [{"id": "test-alias", "status": {"value": "loading"}}]}, "test-alias"))
        self.assertFalse(UC.metrics_loaded({"models": [{"id": "other", "status": {"value": "loaded"}}]}, "test-alias"))
        self.assertFalse(UC.metrics_loaded({"models": [{"name": "test-alias", "value": "loaded"}]}, "test-alias"))
        self.assertFalse(UC.metrics_loaded({"models": []}, "test-alias"))
        self.assertFalse(UC.metrics_loaded("not json", "test-alias"))
    def test_generated_config_server_and_cache_min(self):
        canary = self.make_canary()
        self.out.mkdir(parents=True, exist_ok=True)
        path = canary.write_config("current", self.knobs("cfg.json", fast=True))
        cfg = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["server"], {"model-cache-mib": 0})
        self.assertEqual(cfg["models"][0]["conversation-cache-min-tokens"], 1024)
    # --- Item 4: failed release fails the run ---
    def test_release_refused_fails(self):
        self.router.release_status = 500
        proc = self.run_canary(self.knobs("cur.json", fast=True), self.knobs("cand.json", fast=True),
                               extra=("--release-retry", "1"))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("release", "FAIL")
        self.assertTrue(self.router.releases())
    # --- Item 5: re-reserve after router restart ---
    def test_rereserve_mid_run(self):
        # GETs: 1 clear-wait, then 5 probe steps for current; forget on the
        # perf-step GET so the next probe step must re-reserve.
        self.router.forget_after_gets = 6
        proc = self.run_canary(self.knobs("cur.json", fast=True), self.knobs("cand.json", fast=True))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("re-reserved after a router restart", proc.stdout)
        self.assertEqual(len(self.router.reserves()), 2)
        self.assertEqual(len(self.router.releases()), 1)
    # --- Item 6: low free_mib never clears ---
    def test_clear_low_free_mib_exit_2(self):
        self.router.free_mib = 1000
        proc = self.run_canary(self.knobs("cur.json", fast=True), self.knobs("cand.json", fast=True),
                               extra=("--clear-timeout", "2", "--min-free-mib", "80000"))
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertEqual(len(self.router.releases()), 1)
        self.assertFalse((self.out / "config-current.json").exists())
    # --- Item 7: stubborn child is group-killed ---
    def test_stubborn_child_killed(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True, spawn_stubborn_child=True),
                               self.knobs("cand.json", fast=True))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        time.sleep(0.5)
        alive = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                cmdline = (entry / "cmdline").read_bytes().decode(errors="replace")
                stat = (entry / "stat").read_bytes().decode(errors="replace")
            except Exception:
                continue
            if "STUBBORN_CANARY_CHILD" in cmdline:
                alive.append((entry.name, cmdline, stat.rsplit(")", 1)[-1].split()))
        self.assertEqual(alive, [])
    # --- Item 8: perf prompts have unique nonce lines ---
    def test_perf_prompts_unique_nonce(self):
        canary = self.make_canary()
        prompts = []
        orig = UC.http_stream
        def fake_stream(url, body, headers=None, timeout=300):
            prompts.append(body["messages"][0]["content"])
            base = time.monotonic()
            events = [(base + 0.1, {"choices": [{"delta": {"content": "x "}}]}),
                      (base + 0.2, {"choices": [{"delta": {"content": "y "}}]}),
                      (base + 0.2, {"choices": [{"delta": {}, "finish_reason": "length"}]}),
                      (base + 0.2, {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 10}}),
                      (base + 0.2, "DONE")]
            return 200, events
        canary.engines["current"] = {"probes": {}}
        try:
            UC.http_stream = fake_stream
            # ensure_reserved would hit the router; it succeeds (reserved_by None triggers a reserve)
            canary.probe_perf("current", canary.engines["current"])
        finally:
            UC.http_stream = orig
        self.assertEqual(len(prompts), 3)
        first_lines = [p.splitlines()[0] for p in prompts]
        self.assertTrue(all(l.startswith("Unique nonce: ") for l in first_lines), first_lines)
        self.assertEqual(len(set(first_lines)), 3)
    # --- Item 9a: /props missing / no modalities, vision auto -> FAIL ---
    def test_vision_auto_props_missing_fails(self):
        for kw in ({"props_missing": True}, {"no_modalities": True}):
            with self.subTest(**kw):
                # Fresh out dir per subTest to avoid stale reports.
                self.out = self.dir / ("out-" + ("missing" if kw.get("props_missing") else "nomod"))
                proc = self.run_canary(self.knobs("cur.json", fast=True, **kw),
                                       self.knobs("cand.json", fast=True, **kw))
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                self.assert_check("vision:current", "FAIL")
                self.assertIn("cannot tell whether the model reads images (/props missing)", self.report_md())
    # --- Item 9b: missing finish_reason -> compare FAIL ---
    def test_compare_no_finish_fails(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True),
                               self.knobs("cand.json", fast=True, no_finish=True))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("compare:1", "FAIL")
    # --- Item 9c: perf fewer timed runs than --runs ---
    def test_perf_fail_first_fails_with_count(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True),
                               self.knobs("cand.json", fast=True, perf_fail_first=True))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("FAIL perf:candidate", proc.stdout)
        self.assertIn("2/3 timed runs", proc.stdout)
        self.assert_check("perf:decode", "FAIL")
        self.assertIn("not reached on candidate", self.report_md())
    def test_perf_no_usage_no_median_fails(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True),
                               self.knobs("cand.json", fast=True, perf_no_usage=True))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("perf:decode", "FAIL")
        self.assertIn("not reached on candidate", self.report_md())
    # --- Item 9d: compare row counts differ ---
    def test_compare_row_count_mismatch_fails(self):
        canary = self.make_canary()
        row = {"prompt": "p", "prompt_tokens": 5, "completion_tokens": 2,
               "finish_reason": "length", "event_shape": ["role", "content"]}
        canary.engines = {"current": {"probes": {"compare": {"status": "PASS", "prompts": [row, row]}}},
                          "candidate": {"probes": {"compare": {"status": "PASS", "prompts": [row]}}}}
        canary.compare_prompts()
        self.assertTrue(any(c["check"] == "compare:1" and c["result"] == "FAIL"
                            and "row count differs" in c["note"] for c in canary.checks), canary.checks)
    # --- Item 10: first conversation turn is long enough ---
    def test_conversation_first_turn_long(self):
        canary = self.make_canary()
        canary.engines["current"] = {"probes": {}}
        captured = []
        orig = UC.http_req
        def fake_req(method, url, body=None, timeout=300, headers=None):
            if method == "POST" and isinstance(body, dict) and "messages" in body:
                captured.append([dict(m) for m in body["messages"]])
            return 200, {"choices": [{"message": {"content": "ok"}}],
                         "usage": {"prompt_tokens": 2000, "completion_tokens": 2,
                                   "prompt_tokens_details": {"cached_tokens": 100}}}
        try:
            UC.http_req = fake_req
            canary.probe_conversation("current", canary.engines["current"])
        finally:
            UC.http_req = orig
        self.assertTrue(captured)
        first = captured[0][0]["content"]
        self.assertGreaterEqual(len(first) // 4, 1500, len(first))
    # --- Item 11: SIGTERM while polling /health ---
    def test_sigterm_while_polling_health(self):
        proc = subprocess.Popen(self.args(self.knobs("cur.json", fast=True, hang_health=True),
                                          self.knobs("cand.json", fast=True),
                                          extra=("--ready-timeout", "30")),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            time.sleep(1.0)
            proc.send_signal(signal.SIGTERM)
            out, _ = proc.communicate(timeout=10)
            self.assertEqual(proc.returncode, 143, out)
            self.assertEqual(len(self.router.releases()), 1)
            self.assertTrue((self.out / "report.md").exists())
            self.assertTrue((self.out / "report.json").exists())
            row = [c for c in self.report_json()["checks"] if c["check"] == "interrupted"]
            self.assertTrue(row and row[0]["result"] == "FAIL" and "start:current" in row[0]["note"],
                            self.report_json())
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate(timeout=5)
    # --- Item 13: invalid timings rejected, decode formula ---
    def test_perf_invalid_timings_rejected(self):
        canary = self.make_canary()
        canary.engines["current"] = {"probes": {}}
        orig = UC.http_stream
        def bad_stream(url, body, headers=None, timeout=300):
            # first == last, ct == 1
            events = [(1.0, {"choices": [{"delta": {"content": "x "}}]}),
                      (1.0, {"choices": [{"delta": {}, "finish_reason": "length"}]}),
                      (1.0, {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 1}}),
                      (1.0, "DONE")]
            return 200, events
        try:
            UC.http_stream = bad_stream
            canary.probe_perf("current", canary.engines["current"])
        finally:
            UC.http_stream = orig
        probe = canary.engines["current"]["probes"]["perf"]
        self.assertEqual(probe["status"], "FAIL")
        self.assertNotIn("median", probe)
    def test_perf_decode_formula(self):
        canary = self.make_canary()
        canary.engines["current"] = {"probes": {}}
        orig = UC.http_stream
        def good_stream(url, body, headers=None, timeout=300):
            base = time.monotonic()
            events = [(base + 1.0, {"choices": [{"delta": {"content": "x "}}]}),
                      (base + 2.0, {"choices": [{"delta": {"content": "y "}}]}),
                      (base + 2.0, {"choices": [{"delta": {}, "finish_reason": "length"}]}),
                      (base + 2.0, {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 11}}),
                      (base + 2.0, "DONE")]
            return 200, events
        try:
            UC.http_stream = good_stream
            canary.probe_perf("current", canary.engines["current"])
        finally:
            UC.http_stream = orig
        med = canary.engines["current"]["probes"]["perf"]["median"]
        self.assertAlmostEqual(med["decode_tok_s"], 10.0)  # (11-1) / (2.0-1.0)
    # --- Item 14: unexpected exception writes report, exit 2 ---
    def test_unexpected_exception_report_exit_2(self):
        canary = self.make_canary()
        orig = UC.Canary.reserve
        def boom(self):
            raise RuntimeError("boom-unexpected")
        try:
            UC.Canary.reserve = boom
            rc = UC.main(["--dry-run", "--router", self.router.url, "--card", "0",
                          "--flowtilla", str(FAKE), "--current-engine", str(self.knobs("x-cur.json", fast=True)),
                          "--candidate-engine", str(self.knobs("x-cand.json", fast=True)),
                          "--pack", str(self.pack), "--alias", "test-alias",
                          "--port", str(free_port()), "--out", str(self.out),
                          "--ready-timeout", "5"])
        finally:
            UC.Canary.reserve = orig
        self.assertEqual(rc, 2)
        data = self.report_json()
        self.assertIn("Traceback", data.get("traceback", ""))
        self.assertIn("boom-unexpected", data.get("traceback", ""))
    def test_http_stream_returns_real_status(self):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass
            def do_POST(self):
                self.send_response(503)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            code, events = UC.http_stream(f"http://127.0.0.1:{httpd.server_address[1]}/x", {})
            self.assertEqual(code, 503)
            self.assertIsNone(events)
        finally:
            httpd.shutdown()
            httpd.server_close()
    # --- E10: --model-vision ---
    def test_default_dynamic_image_pass_and_vision_compared(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True), self.knobs("cand.json", fast=True))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assert_check("image", "PASS")
        self.assert_check("vision", "PASS")
        cfg = json.loads((self.out / "config-current.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["models"][0]["vision"], "dynamic")
    def test_model_vision_off_image_skip_overall_pass(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True), self.knobs("cand.json", fast=True),
                               extra=("--model-vision", "off"))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assert_check("image", "SKIP")
        self.assertIn("| vision | - | - | SKIP | vision off |", self.report_md())
        self.assert_check("vision", "SKIP")
        cfg = json.loads((self.out / "config-current.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["models"][0]["vision"], "off")
    def test_model_vision_on_writes_dynamic_and_image_pass(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True), self.knobs("cand.json", fast=True),
                               extra=("--model-vision", "on"))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assert_check("image", "PASS")
        cfg = json.loads((self.out / "config-current.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["models"][0]["vision"], "dynamic")
    def test_candidate_no_vision_while_dynamic_asked_fails(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True),
                               self.knobs("cand.json", fast=True, vision=False))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("vision:candidate", "FAIL")
        row = [c for c in self.report_json()["checks"] if c["check"] == "vision:candidate"][0]
        self.assertEqual(row["note"], "vision was asked (--model-vision dynamic, written as dynamic) but the model reports no vision")
    def test_generated_config_vision_as_asked(self):
        for asked, written in (("dynamic", "dynamic"), ("off", "off"), ("on", "dynamic")):
            with self.subTest(asked=asked):
                canary = self.make_canary(extra=("--model-vision", asked))
                self.out.mkdir(parents=True, exist_ok=True)
                path = canary.write_config("current", self.knobs(f"cfg-{asked}.json", fast=True))
                cfg = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(cfg["models"][0]["vision"], written)
    # --- E10 fix round 1: one rule for --vision / --model-vision ---
    def test_vision_on_model_vision_off_rejected(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True), self.knobs("cand.json", fast=True),
                               extra=("--vision", "on", "--model-vision", "off"))
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("--vision", proc.stderr)
        self.assertIn("--model-vision", proc.stderr)
    def test_vision_off_model_vision_dynamic_rejected(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True), self.knobs("cand.json", fast=True),
                               extra=("--vision", "off", "--model-vision", "dynamic"))
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("--vision", proc.stderr)
        self.assertIn("--model-vision", proc.stderr)
    def test_vision_off_model_vision_on_rejected_parse_args(self):
        import contextlib, io
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            UC.parse_args(["--dry-run", "--router", self.router.url, "--card", "0",
                           "--flowtilla", str(FAKE),
                           "--current-engine", str(self.knobs("p-cur.json", fast=True)),
                           "--candidate-engine", str(self.knobs("p-cand.json", fast=True)),
                           "--pack", str(self.pack), "--alias", "test-alias",
                           "--port", str(free_port()), "--out", str(self.out),
                           "--vision", "off", "--model-vision", "on"])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("--vision", err.getvalue())
        self.assertIn("--model-vision", err.getvalue())
    def test_vision_off_alone_writes_off_skip_pass(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True), self.knobs("cand.json", fast=True),
                               extra=("--vision", "off"))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("Overall: PASS", self.report_md())
        cfg = json.loads((self.out / "config-current.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["models"][0]["vision"], "off")
        self.assert_check("image", "SKIP")
        self.assert_check("vision", "SKIP")
    def test_model_vision_on_fail_note_names_asked_and_written(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True, vision=False),
                               self.knobs("cand.json", fast=True, vision=False),
                               extra=("--model-vision", "on"))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("vision:current", "FAIL")
        row = [c for c in self.report_json()["checks"] if c["check"] == "vision:current"][0]
        self.assertEqual(row["note"], "vision was asked (--model-vision on, written as dynamic) but the model reports no vision")
    def test_props_missing_default_cannot_tell_note(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True, props_missing=True),
                               self.knobs("cand.json", fast=True, props_missing=True))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("vision:current", "FAIL")
        self.assert_check("vision:candidate", "FAIL")
        for eng in ("current", "candidate"):
            row = [c for c in self.report_json()["checks"] if c["check"] == f"vision:{eng}"][0]
            self.assertEqual(row["note"], "cannot tell whether the model reads images (/props missing)")
    def test_never_ready_vision_cannot_tell_note(self):
        proc = self.run_canary(self.knobs("cur.json", fast=True),
                               self.knobs("cand.json", fast=True, never_ready=True),
                               extra=("--ready-timeout", "3"))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("vision:candidate", "FAIL")
        row = [c for c in self.report_json()["checks"] if c["check"] == "vision:candidate"][0]
        self.assertEqual(row["note"], "cannot tell whether the model reads images (/props missing)")
    def _fake_load_knobs(self, config_vision, knob_data):
        _spec = importlib.util.spec_from_file_location(
            "fake_flowtilla_mod", FAKE)
        assert _spec is not None and _spec.loader is not None
        mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(mod)
        knob = self.dir / "fake-knob.json"
        knob.write_text(json.dumps(knob_data), encoding="utf-8")
        cfg = self.dir / "fake-config.json"
        cfg.write_text(json.dumps({"models": [{"alias": "test-alias",
                                               "engine-bin": str(knob),
                                               "vision": config_vision}]}), encoding="utf-8")
        return mod.load_knobs(str(cfg))
    def test_fake_config_off_beats_true_knob(self):
        self.assertIs(self._fake_load_knobs("off", {"vision": True})["vision"], False)
    def test_fake_config_dynamic_no_vision_knob_true(self):
        self.assertIs(self._fake_load_knobs("dynamic", {})["vision"], True)
    def test_fake_knob_vision_false_forces_off(self):
        self.assertIs(self._fake_load_knobs("dynamic", {"vision": False})["vision"], False)
    # --- Wire tap ---
    def test_wire_tap_writes_distinct_absolute_keys(self):
        canary = self.make_canary(extra=("--wire-tap",))
        self.out.mkdir(parents=True, exist_ok=True)
        seen = {}
        for name in ("current", "candidate"):
            path = canary.write_config(name, self.knobs(f"wire-{name}.json", fast=True))
            cfg = json.loads(path.read_text(encoding="utf-8"))
            seen[name] = cfg["models"][0].get("wire-tap")
            self.assertTrue(Path(seen[name]).is_absolute(), seen[name])
            self.assertEqual(Path(seen[name]), self.out.resolve() / "wire" / name)
        self.assertNotEqual(seen["current"], seen["candidate"])
    def test_no_wire_tap_key_without_flag(self):
        canary = self.make_canary()
        self.out.mkdir(parents=True, exist_ok=True)
        for name in ("current", "candidate"):
            path = canary.write_config(name, self.knobs(f"nowire-{name}.json", fast=True))
            cfg = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("wire-tap", cfg["models"][0])
    def test_wire_tap_pass_and_report_lists_relative_paths(self):
        proc = self.run_canary(self.knobs("w-cur.json", fast=True), self.knobs("w-cand.json", fast=True),
                               extra=("--wire-tap",))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assert_check("wire:current", "PASS")
        self.assert_check("wire:candidate", "PASS")
        cfg = json.loads((self.out / "config-current.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["models"][0]["wire-tap"], str(self.out.resolve() / "wire" / "current"))
        files = sorted(p.relative_to(self.out).as_posix() for p in (self.out / "wire").rglob("*.wire"))
        self.assertEqual(len(files), 2, files)
        for rel in files:
            self.assertTrue(rel.startswith("wire/"), rel)
            text = (self.out / rel).read_text(encoding="utf-8")
            self.assertTrue(text.splitlines()[0].startswith("# flowtilla wire tap v1"), text)
            self.assertIn("< READY 4096 stop", text)
            self.assertIn(rel, self.report_md())
            self.assertIn(rel, self.report_json().get("wire_transcripts", []), self.report_json())
        wire_section = self.report_md().split("Wire transcripts:", 1)[1]
        wire_lines = [ln for ln in wire_section.splitlines() if ln.startswith("- ")]
        self.assertTrue(wire_lines, self.report_md())
        self.assertEqual(len(wire_lines), len(files), wire_lines)
        for ln in wire_lines:
            rel = ln[2:]
            self.assertIn(rel, files, ln)
            self.assertFalse(Path(rel).is_absolute(), ln)
            self.assertNotIn(str(self.out), ln)
            self.assertNotIn(str(self.out.resolve()), ln)
        self.assertNotIn(str(self.out), self.report_md())
        self.assertNotIn(str(self.out.resolve()), self.report_md())
    def test_wire_tap_off_no_wire_rows(self):
        proc = self.run_canary(self.knobs("wo-cur.json", fast=True), self.knobs("wo-cand.json", fast=True))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertFalse(any(c["check"].startswith("wire:") for c in self.report_json()["checks"]), self.report_json())
        self.assertNotIn("| wire:", self.report_md())
        self.assertFalse((self.out / "wire").exists())
    def test_wire_tap_fail_when_fake_writes_none(self):
        proc = self.run_canary(self.knobs("wf-cur.json", fast=True),
                               self.knobs("wf-cand.json", fast=True, no_wire_tap=True),
                               extra=("--wire-tap",))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("wire:current", "PASS")
        self.assert_check("wire:candidate", "FAIL")
        row = [c for c in self.report_json()["checks"] if c["check"] == "wire:candidate"][0]
        self.assertEqual(row["note"], "no transcript written")
    def test_wire_check_bad_header_and_missing_fail(self):
        canary = self.make_canary(extra=("--wire-tap",))
        self.out.mkdir(parents=True, exist_ok=True)
        folder = self.out / "wire" / "current"
        folder.mkdir(parents=True)
        (folder / "bad.wire").write_text("not a header\n< READY 4096 stop\n", encoding="utf-8")
        canary.check_wire("current")
        self.assertEqual(canary.checks[-1], {"check": "wire:current", "current": "-", "candidate": "-",
                                             "result": "FAIL", "note": "transcript header not recognised"})
        canary.check_wire("candidate")  # missing folder
        self.assertEqual(canary.checks[-1]["result"], "FAIL")
        self.assertEqual(canary.checks[-1]["note"], "no transcript written")
    def test_wire_check_off_records_nothing(self):
        canary = self.make_canary()
        canary.check_wire("current")
        self.assertFalse(any(c["check"].startswith("wire:") for c in canary.checks))
    def test_wire_tap_off_report_keys_pre_feature(self):
        proc = self.run_canary(self.knobs("offk-cur.json", fast=True), self.knobs("offk-cand.json", fast=True))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        data = self.report_json()
        self.assertEqual(set(data), {"overall", "args", "checks", "engines"})
        self.assertEqual(set(data["args"]), {
            "card", "router", "holder", "flowtilla", "current_engine", "candidate_engine",
            "pack", "alias", "port", "threshold", "runs", "vision", "model_vision",
            "dry_run", "skip_smoke", "request_timeout", "clear_timeout", "min_free_mib",
            "smoke_timeout", "release_retry"})
        self.assertNotIn("wire_tap", data["args"])
        self.assertNotIn("wire_transcripts", data)
        self.assertNotIn("Wire transcripts:", self.report_md())
    def test_wire_tap_on_report_keys_and_no_duplicate_wire_rows(self):
        proc = self.run_canary(self.knobs("onk-cur.json", fast=True), self.knobs("onk-cand.json", fast=True),
                               extra=("--wire-tap",))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        data = self.report_json()
        self.assertIn("wire_transcripts", data)
        self.assertTrue(data["args"]["wire_tap"])
        for eng in ("current", "candidate"):
            rows = [c for c in data["checks"] if c["check"] == f"wire:{eng}"]
            self.assertEqual(len(rows), 1, rows)
            self.assertEqual(rows[0]["result"], "PASS")
    def test_wire_tap_write_config_clears_only_own_wire_folder(self):
        canary = self.make_canary(extra=("--wire-tap",))
        base = self.out / "wire" / "current"
        (base / "test-alias").mkdir(parents=True)
        (base / "test-alias" / "0.wire").write_text("# flowtilla wire tap v1\nstale\n", encoding="utf-8")
        (base / "deep" / "sub").mkdir(parents=True)
        (base / "deep" / "sub" / "1.wire").write_text("# flowtilla wire tap v1\nstale\n", encoding="utf-8")
        (base / "keep.txt").write_text("keep", encoding="utf-8")
        other = self.out / "wire" / "candidate" / "test-alias"
        other.mkdir(parents=True)
        (other / "0.wire").write_text("# flowtilla wire tap v1\nother\n", encoding="utf-8")
        outside = self.out / "outside.wire"
        outside.write_text("# flowtilla wire tap v1\noutside\n", encoding="utf-8")
        canary.write_config("current", self.knobs("clear-cur.json", fast=True))
        self.assertEqual(list(base.rglob("*.wire")), [])
        self.assertFalse((base / "test-alias").exists())
        self.assertFalse((base / "deep").exists())
        self.assertTrue((base / "keep.txt").is_file())
        self.assertTrue((other / "0.wire").is_file())
        self.assertTrue(outside.is_file())
    def test_wire_tap_stale_transcript_does_not_pass(self):
        stale = self.out / "wire" / "candidate" / "test-alias"
        stale.mkdir(parents=True)
        (stale / "0.wire").write_text("# flowtilla wire tap v1\n< READY 4096 stop\n", encoding="utf-8")
        proc = self.run_canary(self.knobs("st-cur.json", fast=True),
                               self.knobs("st-cand.json", fast=True, no_wire_tap=True),
                               extra=("--wire-tap",))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assert_check("wire:current", "PASS")
        self.assert_check("wire:candidate", "FAIL")
        row = [c for c in self.report_json()["checks"] if c["check"] == "wire:candidate"][0]
        self.assertEqual(row["note"], "no transcript written")
    def test_wire_tap_setup_error_before_any_engine_both_did_not_run(self):
        self.router.reserve_status = 409
        proc = self.run_canary(self.knobs("se-cur.json", fast=True), self.knobs("se-cand.json", fast=True),
                               extra=("--wire-tap",))
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        for eng in ("current", "candidate"):
            rows = [c for c in self.report_json()["checks"] if c["check"] == f"wire:{eng}"]
            self.assertEqual(len(rows), 1, rows)
            self.assertEqual(rows[0]["result"], "FAIL")
            self.assertEqual(rows[0]["note"], "engine did not run")
    def test_wire_tap_current_probe_setup_error_candidate_did_not_run(self):
        canary = self.make_canary(extra=("--wire-tap",))
        orig_wait, orig_probe = UC.Canary.wait_ready, UC.Canary.probe_engine
        UC.Canary.wait_ready = lambda self, name: True
        def boom(self, name, result):
            raise UC.SetupError("probe boom")
        UC.Canary.probe_engine = boom
        try:
            with self.assertRaises(UC.SetupError):
                canary.run()
        finally:
            UC.Canary.wait_ready, UC.Canary.probe_engine = orig_wait, orig_probe
        for eng in ("current", "candidate"):
            rows = [c for c in canary.checks if c["check"] == f"wire:{eng}"]
            self.assertEqual(len(rows), 1, rows)
        cur = [c for c in canary.checks if c["check"] == "wire:current"][0]
        self.assertNotEqual(cur["note"], "engine did not run")
        cand = [c for c in canary.checks if c["check"] == "wire:candidate"][0]
        self.assertEqual(cand["result"], "FAIL")
        self.assertEqual(cand["note"], "engine did not run")
    def test_wire_tap_write_config_failure_both_did_not_run(self):
        canary = self.make_canary(extra=("--wire-tap",))
        orig = UC.Canary.write_config
        def boom(self, name, engine):
            raise UC.SetupError("write_config boom")
        UC.Canary.write_config = boom
        try:
            with self.assertRaises(UC.SetupError):
                canary.run()
        finally:
            UC.Canary.write_config = orig
        for eng in ("current", "candidate"):
            rows = [c for c in canary.checks if c["check"] == f"wire:{eng}"]
            self.assertEqual(len(rows), 1, rows)
            self.assertEqual(rows[0]["note"], "engine did not run")
    def test_check_wire_header_exactness(self):
        cases = [
            ("# flowtilla wire tap v1\n", "PASS", None),
            ("# flowtilla wire tap v1 extra\n", "PASS", None),
            ("# flowtilla wire tap v1", "PASS", None),
            ("# flowtilla wire tap v1X\n", "FAIL", "transcript header not recognised"),
            ("# flowtilla wire tap v1\tfoo\n", "FAIL", "transcript header not recognised"),
            ("", "FAIL", "transcript header not recognised"),
        ]
        for idx, (first, result, note) in enumerate(cases):
            with self.subTest(first=first):
                self.out = self.dir / f"out-hdr-{idx}"
                canary = self.make_canary(extra=("--wire-tap",))
                folder = self.out / "wire" / "current"
                folder.mkdir(parents=True)
                (folder / "0.wire").write_text(first + ("body\n" if first.endswith("\n") else ""), encoding="utf-8")
                canary.check_wire("current")
                self.assertEqual(canary.checks[-1]["result"], result, canary.checks)
                if note:
                    self.assertEqual(canary.checks[-1]["note"], note)
    def test_check_wire_valid_among_bad_passes(self):
        canary = self.make_canary(extra=("--wire-tap",))
        folder = self.out / "wire" / "current"
        folder.mkdir(parents=True)
        (folder / "bad.wire").write_text("nope\n", encoding="utf-8")
        (folder / "good.wire").write_text("# flowtilla wire tap v1\n", encoding="utf-8")
        canary.check_wire("current")
        self.assertEqual(canary.checks[-1]["result"], "PASS")
    def test_check_wire_oserror_fails_with_error_text_and_does_not_raise(self):
        import builtins
        canary = self.make_canary(extra=("--wire-tap",))
        folder = self.out / "wire" / "current"
        folder.mkdir(parents=True)
        (folder / "0.wire").write_text("# flowtilla wire tap v1\n", encoding="utf-8")
        orig_open = builtins.open
        def raising_open(path, *a, **kw):
            if str(path).endswith(".wire"):
                raise OSError("simulated open failure")
            return orig_open(path, *a, **kw)
        builtins.open = raising_open
        try:
            canary.check_wire("current")
        finally:
            builtins.open = orig_open
        self.assertEqual(canary.checks[-1]["result"], "FAIL")
        self.assertEqual(canary.checks[-1]["note"], "simulated open failure")
    def test_upgrade_md_wire_capture_check_and_layout(self):
        text = (ROOT / "tools" / "canary" / "UPGRADE.md").read_text(encoding="utf-8")
        expected = ("find <out>/wire -type f -name '*.wire' -exec grep -n "
                    "-e \"/h\"\"ome/\" -e \"/U\"\"sers/\" -e \"/r\"\"oot/\" -e \"~\"\"/\" {} +")
        self.assertIn(expected, text)
        self.assertIn("<out>/wire/<engine>/<alias>/<generation>.wire", text)
        self.assertIn("scan by eye", text)
        self.assertIn("hostnames", text)
        self.assertIn("user names", text)
        self.assertIn("tokens", text)
        self.assertIn("No matches", text)
    def test_no_home_paths_in_new_files(self):
        home_needle = "/" + "home" + "/"
        tilde_needle = "~" + "/"
        for path in [SCRIPT, FAKE, Path(__file__), ROOT / "tools" / "canary" / "UPGRADE.md"]:
            text = path.read_text(encoding="utf-8")
            self.assertNotIn(home_needle, text, path.name)
            self.assertNotIn(tilde_needle, text, path.name)

if __name__ == "__main__":
    unittest.main()
