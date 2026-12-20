#!/usr/bin/env python3
"""Tests for the lane-D canary supervisor (tools/canary/canary.sh) and its
restart wrapper (tools/canary/start.sh).

Stdlib only. A fake router (ThreadingHTTPServer) serves GET/POST /v1/cards
with reserve/release bookkeeping, a forget() that drops reservations (a
router restart) and a calls log with timestamps. A stub flowtilla (a Python
file written into a temp dir) serves /health and /v1/models and exits 0 on
SIGTERM. Each run-mode test uses --interval 1, a free stub port, a temp state
dir and CANARY_MEMINFO pointing at a file with a large MemAvailable, waits
with a deadline and kills the supervisor in tearDown.
"""

from __future__ import annotations

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
CANARY_SH = os.environ.get("CANARY_SH", str(HERE.parent / "canary.sh"))
START_SH = os.environ.get("START_SH", str(HERE.parent / "start.sh"))

STUB_SOURCE = r"""#!/usr/bin/env python3
import json
import os
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
config_path = ""
port = 0
exit_delay = float(os.environ.get("CANARY_STUB_EXIT_DELAY") or 0)
for i in range(len(args) - 1):
    if args[i] == "--config":
        config_path = args[i + 1]
    elif args[i] == "--port":
        port = int(args[i + 1])
    elif args[i] == "--exit-delay":
        exit_delay = float(args[i + 1])

alias = "unknown"
try:
    with open(config_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    alias = cfg["models"][0]["alias"]
except Exception:
    pass

start_file = os.environ.get("CANARY_STUB_START_FILE")
if start_file:
    try:
        with open(start_file, "w", encoding="utf-8") as fh:
            fh.write(repr(time.monotonic()))
    except Exception:
        pass

pid_file = os.environ.get("CANARY_STUB_PID_FILE")
if pid_file:
    try:
        with open(pid_file, "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()))
    except Exception:
        pass


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/health":
            if os.environ.get("CANARY_STUB_SICK"):
                body = b"sick"
                code = 503
            else:
                body = b"ok"
                code = 200
        elif self.path == "/v1/models":
            body = json.dumps({"data": [{"id": alias, "object": "model"}]}).encode()
            code = 200
        else:
            body = b"{}"
            code = 404
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def on_term(*a):
    if exit_delay:
        time.sleep(exit_delay)
    exit_file = os.environ.get("CANARY_STUB_EXIT_FILE")
    if exit_file:
        try:
            with open(exit_file, "w", encoding="utf-8") as fh:
                fh.write(repr(time.monotonic()))
        except Exception:
            pass
    sys.exit(0)


signal.signal(signal.SIGTERM, on_term)
ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeRouter:
    """A fake cards router: GET /v1/cards and POST /v1/cards (reserve/release).

    Cards 0..3 are always listed with reserved_by, residents and free_mib
    (default 97000). set_card() overrides a card's residents and free_mib;
    drop_residents_after() clears a card's residents list after that many
    seconds (applied on the first GET past the deadline, recording the drop
    time). reserve records holder, pid and the time; release records the
    time and, with release_delay set, sleeps that long before answering.
    forget() drops all reservations, simulating a router restart. calls logs
    every request with a monotonic timestamp.
    """

    def __init__(self):
        self.reservations = {}
        self.release_times = {}
        self.calls = []
        self.release_delay = 0.0
        self.release_status = 200
        self.card_state = {}
        self.reserve_status = None
        self.hide_reserved = False
        self.reserve_delay = 0.0
        self.reserve_refused_delay = 0.0
        self.lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                with outer.lock:
                    outer.calls.append(("GET", "/v1/cards", None, time.monotonic()))
                    body = outer.cards_json()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length)
                try:
                    payload = json.loads(raw)
                except Exception:
                    payload = {}
                with outer.lock:
                    outer.calls.append(("POST", "/v1/cards", payload, time.monotonic()))
                if self.path != "/v1/cards":
                    self.send_response(404)
                    self.end_headers()
                    return
                if "reserve" in payload:
                    card = int(payload["reserve"][0])
                    if outer.reserve_status:
                        if (
                            400 <= outer.reserve_status < 500
                            and outer.reserve_refused_delay
                        ):
                            time.sleep(outer.reserve_refused_delay)
                        self.send_response(outer.reserve_status)
                        self.end_headers()
                        return
                    holder = payload.get("holder")
                    with outer.lock:
                        res = outer.reservations.get(card)
                        if res is not None and res["holder"] != holder:
                            code = 409
                        else:
                            outer.reservations[card] = {
                                "holder": holder,
                                "pid": payload.get("pid"),
                                "time": time.monotonic(),
                            }
                            code = 200
                    if outer.reserve_delay:
                        time.sleep(outer.reserve_delay)
                    if code == 409 and outer.reserve_refused_delay:
                        time.sleep(outer.reserve_refused_delay)
                    self.send_response(code)
                    self.end_headers()
                    return
                if "release" in payload:
                    card = int(payload["release"][0])
                    delay = outer.release_delay
                    if delay:
                        time.sleep(delay)
                    with outer.lock:
                        outer.reservations.pop(card, None)
                        outer.release_times[card] = time.monotonic()
                    self.send_response(outer.release_status)
                    self.end_headers()
                    return
                self.send_response(400)
                self.end_headers()

        self.handler_cls = Handler
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def set_card(self, card, residents, free_mib=97000):
        with self.lock:
            self.card_state[card] = {"residents": list(residents), "free_mib": free_mib}

    def drop_residents_after(self, card, seconds):
        with self.lock:
            st = self.card_state.setdefault(card, {"residents": [], "free_mib": 97000})
            st["drop_at"] = time.monotonic() + seconds
            st["dropped"] = False
            st["drop_time"] = None

    def drop_time(self, card):
        with self.lock:
            st = self.card_state.get(card)
            return None if st is None else st.get("drop_time")

    def cards_json(self):
        cards = []
        now = time.monotonic()
        for n in range(4):
            res = self.reservations.get(n)
            residents = [] if res is None else [res["holder"]]
            free_mib = 97000
            st = self.card_state.get(n)
            if st is not None:
                residents = st["residents"]
                free_mib = st["free_mib"]
                drop_at = st.get("drop_at")
                if drop_at is not None and not st.get("dropped") and now >= drop_at:
                    st["residents"] = []
                    st["free_mib"] = 97000
                    st["dropped"] = True
                    st["drop_time"] = now
            cards.append(
                {
                    "card": n,
                    "reserved_by": None
                    if (res is None or self.hide_reserved)
                    else res["holder"],
                    "residents": residents,
                    "free_mib": free_mib,
                }
            )
        return json.dumps({"cards": cards}).encode()

    def start(self):
        self.thread.start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def forget(self):
        with self.lock:
            self.reservations = {}

    def reserves(self):
        with self.lock:
            return [
                c for c in self.calls if c[0] == "POST" and "reserve" in (c[2] or {})
            ]

    def releases(self):
        with self.lock:
            return [
                c for c in self.calls if c[0] == "POST" and "release" in (c[2] or {})
            ]


class CanaryTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="canary-test-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.state = self.root / "xdg" / "flowtilla-canary"
        self.router = FakeRouter()
        self.router.start()
        self.addCleanup(self.router.stop)
        self.stub_port = free_port()
        self.stub = self.root / "stub_flowtilla.py"
        self.stub.write_text(STUB_SOURCE, encoding="utf-8")
        self.stub.chmod(0o755)
        self.engine = self.root / "engine.bin"
        self.engine.write_bytes(b"stub engine")
        self.engine.chmod(0o755)
        self.pack = self.root / "pack.bin"
        self.pack.write_bytes(b"pack")
        self.meminfo = self.root / "meminfo"
        self.meminfo.write_text(
            "MemTotal:       262144000 kB\n"
            "MemFree:        200000000 kB\n"
            "MemAvailable:   250000000 kB\n",
            encoding="utf-8",
        )
        self.sup: subprocess.Popen | None = None
        self.log_path = self.root / "canary.log"
        self.log_file = self.log_path.open("w", encoding="utf-8")
        self.stub_pid: int | None = None

    def tearDown(self):
        if self.sup is not None and self.sup.poll() is None:
            self.sup.send_signal(signal.SIGTERM)
            try:
                self.sup.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.sup.kill()
                self.sup.wait(timeout=5)
        if self.stub_pid is not None:
            try:
                os.kill(self.stub_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            for _ in range(20):
                try:
                    os.kill(self.stub_pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.05)
        if self.log_file is not None:
            self.log_file.close()

    def base_args(self, extra=()):
        return [
            CANARY_SH,
            "--card",
            "2",
            "--port",
            str(self.stub_port),
            "--router",
            self.router.url,
            "--flowtilla",
            str(self.stub),
            "--engine-bin",
            str(self.engine),
            "--pack",
            str(self.pack),
            "--alias",
            "canary-model",
            "--state-dir",
            str(self.state),
            "--interval",
            "1",
            "--ready-timeout",
            "8",
            "--stop-timeout",
            "5",
            "--release-retry",
            "3",
            *extra,
        ]

    def start_supervisor(self, extra=(), env_extra=None):
        env = dict(os.environ)
        env["CANARY_MEMINFO"] = str(self.meminfo)
        if env_extra:
            env.update(env_extra)
        self.sup = subprocess.Popen(
            self.base_args(extra),
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
            env=env,
        )
        return self.sup

    def wait_for(self, fn, timeout=20.0, interval=0.1):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if fn():
                return True
            time.sleep(interval)
        return fn()

    def read_log(self):
        try:
            self.log_file.flush()
        except ValueError:
            pass
        try:
            return self.log_path.read_text(encoding="utf-8")
        except OSError:
            return ""

    def wait_exit(self, timeout=15.0):
        assert self.sup is not None
        try:
            return self.sup.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None

    def log_has_ready(self):
        return any("ready" in ln for ln in self.read_log().splitlines())

    def wait_ready(self, timeout=15.0):
        def cond():
            if self.log_has_ready():
                return True
            return self.sup is not None and self.sup.poll() is not None

        self.wait_for(cond, timeout=timeout)
        return self.log_has_ready()

    def find_stub_pid(self):
        out = subprocess.run(
            ["ps", "-eo", "pid,args"], capture_output=True, text=True, check=True
        ).stdout
        for line in out.splitlines():
            if str(self.stub) in line and "--config" in line:
                return int(line.split()[0])
        return None


class TestChecks(CanaryTestBase):
    def run_check(self, extra=(), env_extra=None):
        env = dict(os.environ)
        env["CANARY_MEMINFO"] = str(self.meminfo)
        if env_extra:
            env.update(env_extra)
        proc = subprocess.run(
            self.base_args(["--check", *extra]),
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )
        return proc

    def test_check_passes(self):
        proc = self.run_check()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        for name in ("port", "engine", "pack", "flowtilla", "template", "ram", "card"):
            self.assertIn(f"PASS {name}", proc.stdout)
        self.assertNotIn("FAIL", proc.stdout)

    def test_check_fails_when_port_busy(self):
        busy = socket.socket()
        busy.bind(("127.0.0.1", self.stub_port))
        busy.listen(1)
        self.addCleanup(busy.close)
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("FAIL port", proc.stdout)

    def test_check_fails_on_missing_engine(self):
        missing = self.root / "missing.bin"
        proc = self.run_check(["--engine-bin", str(missing)])
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("FAIL engine", proc.stdout)

    def test_check_fails_ram_below_floor(self):
        self.meminfo.write_text(
            "MemTotal:       262144000 kB\n"
            "MemFree:          1000000 kB\n"
            "MemAvailable:     500000 kB\n",
            encoding="utf-8",
        )
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("FAIL ram", proc.stdout)


class TestRun(CanaryTestBase):
    def test_run_reserves_and_renders(self):
        self.start_supervisor()
        assert self.sup is not None
        self.assertTrue(self.wait_ready(), self.read_log())
        reserves = self.router.reserves()
        self.assertTrue(reserves, self.router.calls)
        payload = reserves[0][2]
        self.assertEqual(payload["holder"], "flowtilla-canary")
        self.assertEqual(payload["reserve"], [2])
        self.assertEqual(payload["pid"], self.sup.pid)
        cfg = json.loads((self.state / "canary.json").read_text(encoding="utf-8"))
        self.assertEqual(str(cfg["models"][0]["gpu"]), "2")
        self.assertEqual(cfg["models"][0]["alias"], "canary-model")
        self.assertNotIn("@", (self.state / "canary.json").read_text(encoding="utf-8"))
        self.assertNotIn("placements", cfg)
        self.assertNotIn("tokenizer", cfg["models"][0])
        self.assertEqual(
            cfg["models"][0]["conversation-cache-dir"],
            str(self.state / "conversations"),
        )
        self.assertTrue((self.state / "conversations").is_dir())
        conn = http.client.HTTPConnection("127.0.0.1", self.stub_port, timeout=5)
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        data = json.loads(resp.read())
        conn.close()
        self.assertEqual(resp.status, 200)
        self.assertEqual(data["data"][0]["id"], "canary-model")
        self.assertEqual(self.sup.poll(), None)

    def test_rereserve_after_router_restart(self):
        self.start_supervisor()
        self.assertTrue(self.wait_ready(), self.read_log())
        self.router.forget()
        self.assertTrue(
            self.wait_for(
                lambda: "re-reserved after a router restart" in self.read_log(),
                timeout=30,
            ),
            self.read_log(),
        )
        rs = self.router.reserves()
        self.assertGreaterEqual(len(rs), 2, self.router.calls)
        second = rs[1]
        self.assertIn("re-reserved after a router restart", self.read_log())
        self.assertEqual(second[2]["reserve"], [2])
        self.assertEqual(second[2]["holder"], "flowtilla-canary")
        self.assertEqual(second[2]["pid"], self.sup.pid)

    def test_unreserved_card_is_not_released(self):
        self.router.reservations[2] = {"holder": "incumbent", "pid": 1, "time": 0.0}
        self.router.hide_reserved = True
        self.router.reserve_status = 409
        self.start_supervisor(extra=["--interval", "10", "--ready-timeout", "30"])
        self.assertTrue(
            self.wait_for(
                lambda: "reserve refused (HTTP 409)" in self.read_log(), timeout=20
            ),
            self.read_log(),
        )
        self.sup.send_signal(signal.SIGTERM)
        self.assertIsNotNone(self.wait_exit(timeout=20), self.read_log())
        self.assertEqual(self.router.releases(), [], self.router.calls)
        self.assertEqual(self.router.reservations[2]["holder"], "incumbent")

    def test_unreserved_card_is_not_released_slow_refusal(self):
        # Same as test_unreserved_card_is_not_released, but the 409 reply is
        # delayed 2s: the log-line wait (not router.reserves()) guarantees
        # SIGTERM lands in the sleep after RESERVE_PENDING was cleared.
        self.router.reservations[2] = {"holder": "incumbent", "pid": 1, "time": 0.0}
        self.router.hide_reserved = True
        self.router.reserve_status = 409
        self.router.reserve_refused_delay = 2.0
        self.start_supervisor(extra=["--interval", "10", "--ready-timeout", "30"])
        self.assertTrue(
            self.wait_for(
                lambda: "reserve refused (HTTP 409)" in self.read_log(), timeout=20
            ),
            self.read_log(),
        )
        self.sup.send_signal(signal.SIGTERM)
        self.assertIsNotNone(self.wait_exit(timeout=20), self.read_log())
        self.assertEqual(self.router.releases(), [], self.router.calls)
        self.assertEqual(self.router.reservations[2]["holder"], "incumbent")

    def test_sigterm_during_reserve_releases(self):
        # The router commits the reservation, but its 200 is slow: the supervisor's trap runs only
        # after that request returns, with the reply not yet read. The hold must still be released.
        self.router.reserve_delay = 3.0
        self.start_supervisor(extra=["--ready-timeout", "30"])
        self.assertTrue(
            self.wait_for(lambda: 2 in self.router.reservations, timeout=15),
            self.router.calls,
        )
        self.sup.send_signal(signal.SIGTERM)
        self.assertIsNotNone(self.wait_exit(timeout=20), self.read_log())
        self.assertTrue(self.router.releases(), self.router.calls)
        self.assertNotIn(2, self.router.reservations)

    def test_one_release_when_sigterm_arrives_mid_release(self):
        self.start_supervisor()
        self.assertTrue(self.wait_ready(), self.read_log())
        stub = self.find_stub_pid()
        self.assertIsNotNone(stub)
        self.router.release_delay = 3.0
        os.kill(stub, signal.SIGKILL)
        self.assertTrue(
            self.wait_for(lambda: self.router.releases(), timeout=15), self.router.calls
        )
        self.sup.send_signal(signal.SIGTERM)
        self.assertIsNotNone(self.wait_exit(timeout=20), self.read_log())
        self.assertEqual(len(self.router.releases()), 1, self.router.calls)

    def test_sigterm_mid_release_that_fails_exits_nonzero(self):
        # The release POST in flight when SIGTERM arrives answers 500, so the
        # supervisor must not report success: it retries (the stub still answers
        # 500) and exits non-zero with the card unreleased.
        self.start_supervisor()
        self.assertTrue(self.wait_ready(), self.read_log())
        stub = self.find_stub_pid()
        self.assertIsNotNone(stub)
        self.router.release_delay = 3.0
        self.router.release_status = 500
        os.kill(stub, signal.SIGKILL)
        self.assertTrue(
            self.wait_for(lambda: self.router.releases(), timeout=15), self.router.calls
        )
        self.sup.send_signal(signal.SIGTERM)
        code = self.wait_exit(timeout=25)
        self.assertIsNotNone(code, self.read_log())
        self.assertNotEqual(code, 0, self.read_log())
        self.assertIn("failed to release card 2", self.read_log())

    def test_sigterm_during_spawn_leaves_no_flowtilla(self):
        self.start_supervisor(env_extra={"CANARY_TEST_SPAWN_DELAY": "3"})
        self.assertTrue(
            self.wait_for(lambda: self.find_stub_pid() is not None, timeout=20),
            self.read_log(),
        )
        stub = self.find_stub_pid()
        self.sup.send_signal(signal.SIGTERM)
        self.assertIsNotNone(self.wait_exit(timeout=20), self.read_log())
        self.assertTrue(
            self.wait_for(lambda: self.find_stub_pid() is None, timeout=8),
            "flowtilla was left running",
        )

    def test_sigterm_releases(self):
        self.router.release_delay = 1.5
        exit_file = self.root / "stub_exit.txt"
        self.start_supervisor(
            env_extra={
                "CANARY_STUB_EXIT_FILE": str(exit_file),
                "CANARY_STUB_EXIT_DELAY": "1",
            }
        )
        self.assertTrue(self.wait_ready(), self.read_log())
        self.stub_pid = self.find_stub_pid()
        self.assertIsNotNone(self.stub_pid)
        stub_pid = self.stub_pid
        assert stub_pid is not None
        t_before = time.monotonic()
        assert self.sup is not None
        self.sup.send_signal(signal.SIGTERM)
        code = self.wait_exit(timeout=25)
        t_exit = time.monotonic()
        self.assertEqual(code, 0, self.read_log())
        releases = self.router.releases()
        self.assertTrue(releases, self.router.calls)
        answer_time = self.router.release_times[2]
        self.assertGreaterEqual(t_exit, answer_time)
        self.assertGreater(answer_time, t_before)
        self.assertTrue(exit_file.exists(), self.read_log())
        stub_exit = float(exit_file.read_text(encoding="utf-8"))
        self.assertGreaterEqual(answer_time, stub_exit)
        self.assertIn("released card 2", self.read_log())
        gone = False
        for _ in range(20):
            try:
                os.kill(stub_pid, 0)
            except ProcessLookupError:
                gone = True
                break
            time.sleep(0.05)
        self.assertTrue(gone, "the stub process is still alive")

    def test_stub_killed_releases_and_exits_1(self):
        self.start_supervisor()
        self.assertTrue(self.wait_ready(), self.read_log())
        self.stub_pid = self.find_stub_pid()
        self.assertIsNotNone(self.stub_pid)
        os.kill(self.stub_pid or 0, signal.SIGKILL)
        code = self.wait_exit(timeout=25)
        self.assertEqual(code, 1, self.read_log())
        self.assertIn("flowtilla exited", self.read_log())
        self.assertTrue(self.router.releases(), self.router.calls)

    def test_not_ready_stops_before_release(self):
        exit_file = self.root / "stub_exit.txt"
        pid_file = self.root / "stub_pid.txt"
        self.start_supervisor(
            extra=["--ready-timeout", "3"],
            env_extra={
                "CANARY_STUB_SICK": "1",
                "CANARY_STUB_EXIT_FILE": str(exit_file),
                "CANARY_STUB_EXIT_DELAY": "1",
                "CANARY_STUB_PID_FILE": str(pid_file),
            },
        )
        self.assertTrue(self.wait_for(pid_file.exists, timeout=10), self.read_log())
        stub_pid = int(pid_file.read_text(encoding="utf-8"))
        code = self.wait_exit(timeout=20)
        self.assertEqual(code, 1, self.read_log())
        self.assertIn("was not ready", self.read_log())
        gone = False
        for _ in range(40):
            try:
                os.kill(stub_pid, 0)
            except ProcessLookupError:
                gone = True
                break
            time.sleep(0.05)
        self.assertTrue(gone, "the stub process is still alive")
        self.assertTrue(exit_file.exists(), self.read_log())
        stub_exit = float(exit_file.read_text(encoding="utf-8"))
        self.assertIn(2, self.router.release_times)
        self.assertGreaterEqual(self.router.release_times[2], stub_exit)

    def test_router_answering_late(self):
        late = FakeRouter()
        self.addCleanup(late.stop)

        def start_later():
            time.sleep(2)
            late.start()

        threading.Thread(target=start_later, daemon=True).start()
        self.start_supervisor(extra=["--router", late.url])
        self.assertTrue(self.wait_ready(timeout=20), self.read_log())
        self.assertTrue(late.reserves(), late.calls)
        self.assertEqual(late.reserves()[0][2]["holder"], "flowtilla-canary")

    def test_waits_for_card_clear(self):
        self.router.set_card(2, ["other-model"], free_mib=1000)
        self.router.drop_residents_after(2, 2)
        start_file = self.root / "stub_start.txt"
        self.start_supervisor(
            extra=["--clear-timeout", "20"],
            env_extra={"CANARY_STUB_START_FILE": str(start_file)},
        )
        self.assertTrue(self.wait_ready(timeout=30), self.read_log())
        lines = self.read_log().splitlines()
        clear_idx = next(
            i for i, ln in enumerate(lines) if ln.endswith(" canary: card clear")
        )
        ready_idx = next(
            i for i, ln in enumerate(lines) if ln.endswith(" canary: ready")
        )
        self.assertLess(clear_idx, ready_idx)
        drop_time = self.router.drop_time(2)
        assert drop_time is not None
        self.assertTrue(start_file.exists(), self.read_log())
        stub_start = float(start_file.read_text(encoding="utf-8"))
        self.assertGreaterEqual(stub_start, drop_time)

    def test_card_not_clear_gives_up(self):
        self.router.set_card(2, ["other-model"], free_mib=1000)
        start_file = self.root / "stub_start.txt"
        self.start_supervisor(
            extra=["--clear-timeout", "3"],
            env_extra={"CANARY_STUB_START_FILE": str(start_file)},
        )
        code = self.wait_exit(timeout=30)
        self.assertEqual(code, 1, self.read_log())
        self.assertIn("card not clear", self.read_log())
        self.assertTrue(self.router.releases(), self.router.calls)
        self.assertFalse(start_file.exists())

    def test_residents_guard_alone(self):
        self.router.set_card(2, ["other-model"], free_mib=97000)
        start_file = self.root / "stub_start.txt"
        self.start_supervisor(
            extra=["--clear-timeout", "3"],
            env_extra={"CANARY_STUB_START_FILE": str(start_file)},
        )
        self.assertEqual(self.wait_exit(timeout=30), 1, self.read_log())
        self.assertIn("card not clear", self.read_log())
        self.assertFalse(start_file.exists())

    def test_free_vram_guard_alone(self):
        self.router.set_card(2, [], free_mib=1000)
        start_file = self.root / "stub_start.txt"
        self.start_supervisor(
            extra=["--clear-timeout", "3"],
            env_extra={"CANARY_STUB_START_FILE": str(start_file)},
        )
        self.assertEqual(self.wait_exit(timeout=30), 1, self.read_log())
        self.assertIn("card not clear", self.read_log())
        self.assertFalse(start_file.exists())


class TestStartSh(CanaryTestBase):
    def run_start(self, args, env_extra=None):
        env = dict(os.environ)
        env["CANARY_DRY_RUN"] = "1"
        env["XDG_STATE_HOME"] = str(self.root / "xdg")
        if env_extra:
            env.update(env_extra)
        proc = subprocess.run(
            [START_SH, *args], capture_output=True, text=True, env=env, timeout=60
        )
        return proc

    def store(self, card="2", extra=()):
        self.state.mkdir(parents=True, exist_ok=True)
        (self.state / "card").write_text(card + "\n", encoding="utf-8")
        line = " ".join(
            [
                CANARY_SH,
                "--card",
                card,
                "--port",
                str(self.stub_port),
                "--router",
                self.router.url,
                "--flowtilla",
                str(self.stub),
                "--engine-bin",
                str(self.engine),
                "--pack",
                str(self.pack),
                "--alias",
                "canary-model",
                "--state-dir",
                str(self.state),
                "--interval",
                "1",
                *extra,
            ]
        )
        (self.state / "args").write_text(line + "\n", encoding="utf-8")

    def test_start_dry_run_prints_command(self):
        self.router.reservations[2] = {
            "holder": "flowtilla-canary",
            "pid": 1,
            "time": 0.0,
        }
        self.store()
        proc = self.run_start([])
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("canary.sh", proc.stdout)
        self.assertIn("--card", proc.stdout)
        self.assertRegex(proc.stdout, r"--card\s+2\b")
        self.assertIn(self.router.url, proc.stdout)
        self.assertTrue(proc.stdout.rstrip().endswith("started"), proc.stdout)

    def full_canary_args(self):
        return [
            "--card",
            "2",
            "--port",
            str(self.stub_port),
            "--router",
            self.router.url,
            "--flowtilla",
            str(self.stub),
            "--engine-bin",
            str(self.engine),
            "--pack",
            str(self.pack),
            "--alias",
            "canary-model",
            "--state-dir",
            str(self.state),
            "--interval",
            "1",
        ]

    def test_start_with_args_stores_full_args(self):
        proc = self.run_start(self.full_canary_args())
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        stored = (self.state / "args").read_text(encoding="utf-8")
        self.assertTrue(stored.startswith(CANARY_SH), stored)
        for token in (
            "--card",
            "--router",
            "--flowtilla",
            "--engine-bin",
            "--pack",
            "--alias",
            "--state-dir",
        ):
            self.assertIn(token, stored)
        self.assertRegex(stored, r"--card\s+2\b")
        self.assertIn(str(self.engine), stored)
        self.assertIn(str(self.stub), stored)
        self.assertIn(str(self.pack), stored)
        self.assertIn(self.router.url, stored)

    def test_supervisor_stores_full_args(self):
        self.start_supervisor()
        self.assertTrue(self.wait_ready(), self.read_log())
        stored = (self.state / "args").read_text(encoding="utf-8").strip()
        self.assertTrue(stored.startswith(CANARY_SH), stored)
        for token in (
            "--card",
            "--port",
            "--router",
            "--flowtilla",
            "--engine-bin",
            "--pack",
            "--alias",
            "--state-dir",
        ):
            self.assertIn(token, stored)
        self.assertIn(str(self.engine), stored)
        self.assertIn(str(self.stub), stored)
        self.assertIn(str(self.pack), stored)

    def test_no_arg_restart_reuses_full_args(self):
        self.start_supervisor()
        self.assertTrue(self.wait_ready(), self.read_log())
        # A throwaway unit name: a live canary's flowtilla-canary unit would
        # make start.sh answer `already running` before reusing the stored args.
        proc = self.run_start([], env_extra={"CANARY_UNIT": "canary-args-test"})
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertRegex(proc.stdout, r"--card\s+2\b")
        self.assertIn(str(self.engine), proc.stdout)
        self.assertIn(str(self.stub), proc.stdout)
        self.assertIn(str(self.pack), proc.stdout)
        self.assertIn(self.router.url, proc.stdout)
        self.assertIn("canary-model", proc.stdout)
        self.assertIn("--state-dir", proc.stdout)
        self.assertTrue(proc.stdout.rstrip().endswith("started"), proc.stdout)

    def test_start_allows_other_residents(self):
        self.router.reservations[2] = {
            "holder": "flowtilla-canary",
            "pid": 1,
            "time": 0.0,
        }
        self.router.set_card(2, ["flowtilla-canary", "other-model"])
        self.store()
        proc = self.run_start([])
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("canary.sh", proc.stdout)
        self.assertRegex(proc.stdout, r"--card\s+2\b")
        self.assertTrue(proc.stdout.rstrip().endswith("started"), proc.stdout)

    def test_start_does_not_wait_for_flowtilla(self):
        self.router.reservations[2] = {
            "holder": "flowtilla-canary",
            "pid": 1,
            "time": 0.0,
        }
        self.store()
        t0 = time.monotonic()
        # CANARY_RUNNER=true bypasses the default runner, so a `--wait` there is invisible to this
        # test: test_start_default_runner_argv_and_no_wait is the guard for the default runner.
        proc = self.run_start(
            [], env_extra={"CANARY_DRY_RUN": "0", "CANARY_RUNNER": "true"}
        )
        elapsed = time.monotonic() - t0
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertLess(elapsed, 8.0)
        self.assertTrue(proc.stdout.rstrip().endswith("started"), proc.stdout)

    def test_start_default_runner_argv_and_no_wait(self):
        self.router.reservations[2] = {
            "holder": "flowtilla-canary",
            "pid": 1,
            "time": 0.0,
        }
        self.store()
        bindir = self.root / "bin"
        bindir.mkdir()
        argv_file = self.root / "runner_argv.txt"
        (bindir / "systemd-run").write_text(
            '#!/bin/sh\nprintf "%s\\n" "$*" > "' + str(argv_file) + '"\nexit 0\n',
            encoding="utf-8",
        )
        (bindir / "systemctl").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        (bindir / "systemd-run").chmod(0o755)
        (bindir / "systemctl").chmod(0o755)
        env = {
            "CANARY_DRY_RUN": "0",
            "PATH": str(bindir) + os.pathsep + os.environ.get("PATH", ""),
        }
        t0 = time.monotonic()
        proc = self.run_start([], env_extra=env)
        elapsed = time.monotonic() - t0
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertLess(elapsed, 8.0)
        self.assertTrue(proc.stdout.rstrip().endswith("started"), proc.stdout)
        argv = argv_file.read_text(encoding="utf-8")
        self.assertIn("--collect", argv)
        self.assertIn("--unit=flowtilla-canary", argv)
        self.assertNotIn("--wait", argv)
        self.assertIn("canary.sh", argv)

    def test_start_refuses_other_holder(self):
        self.router.reservations[2] = {"holder": "someone-else", "pid": 1, "time": 0.0}
        self.store()
        proc = self.run_start([])
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("someone-else", proc.stdout + proc.stderr)

    def test_start_without_stored_args_exits_2(self):
        proc = self.run_start([])
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)

    def test_start_sh_runner_failure(self):
        self.router.reservations[2] = {
            "holder": "flowtilla-canary",
            "pid": 1,
            "time": 0.0,
        }
        self.store()
        proc = self.run_start(
            [], env_extra={"CANARY_DRY_RUN": "0", "CANARY_RUNNER": "false"}
        )
        self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertNotIn("started", proc.stdout + proc.stderr)
        self.assertIn("start failed", proc.stdout + proc.stderr)

    def test_start_sh_unit_reaches_runner(self):
        self.router.reservations[2] = {
            "holder": "flowtilla-canary",
            "pid": 1,
            "time": 0.0,
        }
        self.store()
        proc = self.run_start(["--unit", "myunit"], env_extra={"CANARY_RUNNER": ""})
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("--unit=myunit", proc.stdout)


class TestOptionParsing(unittest.TestCase):
    def test_tokenizer_option_is_gone(self):
        proc = subprocess.run(
            [CANARY_SH, "--check", "--tokenizer", "x"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)

    def test_missing_option_value_exits_2(self):
        proc = subprocess.run(
            [CANARY_SH, "--check", "--card"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("needs a value", proc.stderr)
        proc = subprocess.run(
            [START_SH, "--card"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("needs a value", proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
